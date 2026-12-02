# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One packed call's token window on one rank of its sequence-parallel group.

Every rank of an SP group receives the same DP shard and plan, so each holds the whole call. The forward and the
post-processors run on this rank's contiguous window of it, the call padded at its end to a multiple of the group
size; the posts' per-token outputs are then all-gathered back to the whole call, and the loss runs on the whole call
as it does at SP=1. Without request ``labels`` (windowed like any per-token tensor), the posts read the whole call's
next tokens, windowed like ``input_ids`` (:data:`NEXT_TOKEN_LABELS`), so a window's last token still predicts the
token that sits on the next rank.

Each rank's loss is then the whole call's, with the whole loss's gradient for every window. The gather's backward
keeps this rank's window of it, so each rank's backward reaches the model through its own tokens only, and ZeRO's sum
over the SP group counts every token once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from arctic_platform.common.packing.windows import token_window

NEXT_TOKEN_LABELS = "next_token_labels"
"""Context key: the next token at each of the window's positions, read off the whole call (``[1, window]``)."""

# Per-row context values; a call whose rows each hold one token would otherwise read them as per-token.
_PER_ROW_KEYS = frozenset({"cu_seqlens", "response_lens", "sequence_offsets"})
_IGNORE_INDEX = -100


def _pad_value(key: str, pad_token_id: int) -> float:
    if key in ("input_ids", NEXT_TOKEN_LABELS):
        return pad_token_id
    if key == "labels":
        return _IGNORE_INDEX
    # Positions restart at 0 on every pad token, so each reads as its own one-token segment.
    return 0


class _GatherWindows(torch.autograd.Function):
    """All-gather the group's ``[1, window, ...]`` windows along dim 1; the backward keeps this rank's window.

    Every rank computes the same loss from the gathered value, so each already holds the whole gradient and
    exchanges nothing.
    """

    @staticmethod
    def forward(ctx, group, tensor):
        ctx.start, ctx.width = dist.get_rank(group=group) * int(tensor.shape[1]), int(tensor.shape[1])
        tensor = tensor.contiguous()
        parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, tensor, group=group)
        return torch.cat(parts, dim=1)

    @staticmethod
    def backward(ctx, grad):
        return None, grad.narrow(1, ctx.start, ctx.width)


@dataclass(frozen=True)
class SequenceWindow:
    """Rank ``rank`` of ``size``'s window of a call of ``tokens`` packed tokens."""

    group: Any
    size: int
    rank: int
    tokens: int

    @classmethod
    def of_group(cls, group, tokens: int) -> "SequenceWindow":
        return cls(group, dist.get_world_size(group), dist.get_rank(group=group), int(tokens))

    def __post_init__(self):
        if self.size < 2:
            raise ValueError(f"a sequence window needs an SP group of at least 2 ranks, got {self.size}")
        if self.tokens < 1:
            raise ValueError(f"a sequence window needs a call with tokens, got {self.tokens}")
        token_window(self.padded_tokens, self.size, self.rank)

    @property
    def padded_tokens(self) -> int:
        return -(-self.tokens // self.size) * self.size

    @property
    def window_tokens(self) -> int:
        return self.padded_tokens // self.size

    def cut(self, value: torch.Tensor, axis: int, pad_value: float) -> torch.Tensor:
        """``value``'s ``tokens``-long ``axis``, padded to ``padded_tokens`` with ``pad_value``, cut to this window."""
        if int(value.shape[axis]) != self.tokens:
            raise ValueError(f"axis {axis} of a {tuple(value.shape)} value is not the call's {self.tokens} tokens")
        pad = self.padded_tokens - self.tokens
        if pad:
            shape = list(value.shape)
            shape[axis] = pad
            value = torch.cat([value, value.new_full(shape, pad_value)], dim=axis)
        start, end = token_window(self.padded_tokens, self.size, self.rank)
        return value.narrow(axis, start, end - start).contiguous()

    def model_batch(self, batch: dict, pad_token_id: int, cu_seqlens: torch.Tensor) -> dict:
        """The call's model batch with its ``[1, tokens, ...]`` tensors cut to this window, and its varlen boundaries.

        ``cu_seqlens`` are the call's segments; the padding is one more (:meth:`varlen_kwargs`).
        """
        windowed = {
            key: self.cut(value, 1, _pad_value(key, pad_token_id)) if self._is_call(value, axis=1) else value
            for key, value in batch.items()
        }
        if windowed.get("action_masks") is not None:
            windowed["action_masks"] = self.action_masks(windowed["action_masks"])
        windowed.update(self.varlen_kwargs(cu_seqlens))
        return windowed

    def action_masks(self, masks: dict) -> dict | None:
        """The call's vocabulary ``action_masks`` projected onto this window, or ``None`` if none falls in it.

        The call's mask is in target coordinates over its packed tokens: constraint ``p`` applies to the logit at
        source ``p - 1``, which can be the previous window's last token. So it goes to the window holding that
        source, as ``p - start``; the ranks' projections reassemble into the call's mask.
        """
        from arctic_platform.model.implementations.gpu.action_masks import action_mask_entries
        from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries
        from arctic_platform.model.implementations.gpu.action_masks import normalize_action_masks

        masks = normalize_action_masks(masks)
        if masks["seq_len"] != self.tokens + 1:
            raise ValueError(f"action_masks span {masks['seq_len']} targets, not the call's {self.tokens + 1}")
        start, end = token_window(self.padded_tokens, self.size, self.rank)
        return action_masks_from_entries(
            seq_len=self.window_tokens + 1,
            vocab_size=masks["vocab_size"],
            entries=[
                (position - start, mode, ids)
                for position, mode, ids in action_mask_entries(masks)
                if start <= position - 1 < end
            ],
        )

    def varlen_kwargs(self, cu_seqlens: torch.Tensor) -> dict:
        """Flash varlen boundaries of the padded call, for the core attention that sees it whole after the all-to-all.

        Without them a call holding one unpadded row reads as unpacked, and the dense flash kernel splits its KV by
        a heuristic over the heads each rank holds, so its output changes with the SP degree; varlen's does not.
        """
        cu_seqlens = cu_seqlens.reshape(-1).to(torch.int32)
        if int(cu_seqlens[-1]) != self.tokens:
            raise ValueError(f"cu_seqlens ends at {int(cu_seqlens[-1])}, not at the call's {self.tokens} tokens")
        if self.padded_tokens > self.tokens:
            cu_seqlens = torch.cat([cu_seqlens, cu_seqlens.new_tensor([self.padded_tokens])])
        max_length = int(cu_seqlens.diff().max())
        return {
            "cu_seq_lens_q": cu_seqlens,
            "cu_seq_lens_k": cu_seqlens,
            "max_length_q": max_length,
            "max_length_k": max_length,
        }

    def context(self, context: dict, input_ids: torch.Tensor, pad_token_id: int) -> dict:
        """The call's context with its ``[tokens, ...]`` tensors cut to this window, and :data:`NEXT_TOKEN_LABELS`.

        The labels shift the whole call's ``input_ids`` as the posts' own roll does at SP=1, so every position,
        including the call's last, predicts the same token at both degrees.
        """
        windowed = {
            key: (
                self.cut(value, 0, _pad_value(key, pad_token_id))
                if key not in _PER_ROW_KEYS and self._is_call(value, axis=0)
                else value
            )
            for key, value in context.items()
        }
        if windowed.get("action_masks") is not None:
            windowed["action_masks"] = self.action_masks(windowed["action_masks"])
        labels = torch.roll(input_ids.reshape(-1), shifts=-1, dims=0)
        windowed[NEXT_TOKEN_LABELS] = self.cut(labels, 0, pad_token_id).unsqueeze(0)
        return windowed

    def gather(self, value: torch.Tensor) -> torch.Tensor:
        """A ``[1, window, ...]`` or ``[window, ...]`` per-token output, gathered over the group to the whole call."""
        if value.ndim >= 2 and value.shape[0] == 1 and value.shape[1] == self.window_tokens:
            return _GatherWindows.apply(self.group, value)[:, : self.tokens]
        if value.ndim >= 1 and value.shape[0] == self.window_tokens:
            return _GatherWindows.apply(self.group, value.unsqueeze(0))[0, : self.tokens]
        raise ValueError(
            f"a {tuple(value.shape)} output has no {self.window_tokens}-token window axis to gather; under sequence "
            "parallelism a post-processor's tensor outputs must be per-token"
        )

    def _is_call(self, value: Any, *, axis: int) -> bool:
        return (
            torch.is_tensor(value)
            and value.ndim > axis
            and int(value.shape[axis]) == self.tokens
            and (axis == 0 or int(value.shape[0]) == 1)
        )


def assemble_windows(windows: list[torch.Tensor], tokens: int, axis: int = 0) -> torch.Tensor:
    """What :meth:`SequenceWindow.gather` returns, from every rank's window in rank order."""
    return torch.cat(windows, dim=axis).narrow(axis, 0, tokens)


def packed_rows(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A ``[B, S]`` batch's valid tokens packed row after row, and each token's position within its row."""
    valid = attention_mask.bool()
    return input_ids[valid], (valid.long().cumsum(-1) - 1)[valid]


def unpack_rows(packed: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """:func:`packed_rows`'s inverse for a per-token value: ``[B, S]``, zero at padding."""
    valid = attention_mask.bool()
    rows = packed.new_zeros(valid.shape)
    rows[valid] = packed
    return rows


@torch.no_grad()
def sequence_parallel_log_probs(engine, input_ids: torch.Tensor, attention_mask: torch.Tensor, group) -> torch.Tensor:
    """``compute_log_probs`` under sequence parallelism: the shard's rows packed into one call, windowed, gathered.

    Every rank of ``group`` holds the same ``[B, S]`` shard. Returns ``[B, S - 1]`` as at SP=1: cell ``j`` is the
    log-prob of ``input_ids[:, j + 1]`` given its row's tokens up to ``j``, a pad token included. A cell whose own
    token is padding holds zero, where SP=1 runs the model on the pad token. Positions restart at each row's first
    valid token; SP=1 counts them from the row's first cell, left padding included, which shifts every rotary angle
    of the row equally and so changes only rounding.
    """
    valid = attention_mask.bool()
    tokens, positions = packed_rows(input_ids, attention_mask)
    window = SequenceWindow.of_group(group, tokens.numel())
    next_tokens = torch.cat([input_ids[:, 1:], input_ids[:, -1:]], dim=1)[valid]
    labels = window.cut(next_tokens, 0, 0)
    row_lengths = valid.sum(-1)
    cu_seqlens = torch.cat([row_lengths.new_zeros(1), row_lengths[row_lengths > 0].cumsum(0)])
    logits = engine(
        input_ids=window.cut(tokens, 0, 0).unsqueeze(0),
        position_ids=window.cut(positions, 0, 0).unsqueeze(0),
        use_cache=False,
        **window.varlen_kwargs(cu_seqlens),
    ).logits
    token_log_probs = torch.log_softmax(logits[0], dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return unpack_rows(window.gather(token_log_probs), attention_mask)[:, :-1]
