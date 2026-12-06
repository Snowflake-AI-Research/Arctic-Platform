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

"""The on-prem server's model-call plan: every DP shard's packed calls for one request, planned together.

``_split_batch`` cuts the request into DP shards, then :func:`plan_request_calls` plans each shard's calls with
:func:`~arctic_platform.common.packing.plan_calls`, so every worker runs the same number of calls, and attaches them
to the shard under :data:`CALL_PLAN_KEY`. The worker runs them with ``execute_calls``.

A call's token budget is the job's ``mb_spec.max_tokens_per_mb``, else the request's ``max_token_len_per_gpu``,
else none: each shard then gets ``gradient_accumulation_steps`` token-balanced calls, as many as the worker made
before planning existed. With ``prefix_sharing`` on, rows of one prompt group store their common prompt once per
call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from typing import Sequence

import torch

from arctic_platform.common.loss_frame import TOKEN_ALIGNED
from arctic_platform.common.loss_frame import loss_frame
from arctic_platform.common.packing import PlannedCall
from arctic_platform.common.packing import plan_calls
from arctic_platform.common.packing import shared_lengths
from arctic_platform.common.packing.layout import is_loss_weight_key

CALL_PLAN_KEY = "_arctic_platform_model_calls"


@dataclass(frozen=True)
class CallPlanSettings:
    """What a job's workers report once at load for the server to plan its requests' calls."""

    gradient_accumulation_steps: int = 1
    max_tokens_per_mb: Optional[int] = None
    prefix_sharing: bool = False
    # A shared root's length must be a multiple of ``prefix_chunk`` (GatedDeltaNet) and at least ``min_shared``.
    prefix_chunk: Optional[int] = None
    min_shared: int = 1


def call_budget(settings: CallPlanSettings, meta: dict) -> tuple[Optional[int], int]:
    """``(max_tokens_per_mb, min_calls)`` for one request; a ``None`` budget plans ``min_calls`` calls."""
    for budget in (settings.max_tokens_per_mb, meta.get("max_token_len_per_gpu")):
        if budget is not None:
            if int(budget) <= 0:
                raise ValueError(f"a model call's token budget must be positive, got {budget}")
            return int(budget), 0
    return None, max(1, int(settings.gradient_accumulation_steps))


def _valid_mask(batch: dict) -> torch.Tensor:
    mask = batch.get("attention_mask")
    if not torch.is_tensor(mask) or mask.ndim != 2:
        raise ValueError("planning model calls needs a [B, S] attention_mask on the batch")
    return mask.bool()


def first_weighted_positions(batch: dict, frame: Optional[str] = None) -> Optional[list[int]]:
    """Each row's first position, in valid-token order, whose output a loss or caller reads; ``None`` if unknown.

    That is the first nonzero cell of any loss mask (:func:`is_loss_weight_key`). A ``predict_next`` mask marks the
    logit that is read; a ``token_aligned`` mask marks the token that logit scores, one position later, so the read
    position is one before the mask's. With no declared ``frame`` (:mod:`~arctic_platform.common.loss_frame`) the
    masks are read as ``predict_next`` and, with verl's left-padded ``prompts``, the row's last prompt token (it
    predicts the first response token) counts too. A row with neither reads nothing before its end.
    """
    valid = _valid_mask(batch)
    order = valid.long().cumsum(-1) - 1
    lengths = valid.sum(-1)
    first = None
    for key in sorted(key for key in batch if is_loss_weight_key(key)):
        weights = batch[key]
        if torch.is_tensor(weights) and tuple(weights.shape) == tuple(valid.shape):
            weighted = weights.bool() & valid
            at = torch.where(weighted, order, lengths[:, None]).min(-1).values
            if frame == TOKEN_ALIGNED:
                # A row with no weighted cell keeps its length; the first token has no logit before it.
                at = torch.where(at < lengths, (at - 1).clamp(min=0), at)
            first = at if first is None else torch.minimum(first, at)
    prompts = batch.get("prompts")
    if (
        frame is None
        and torch.is_tensor(prompts)
        and prompts.ndim == 2
        and int(prompts.shape[1]) <= int(valid.shape[1])
    ):
        at = (valid[:, : int(prompts.shape[1])].sum(-1) - 1).clamp(min=0)
        first = at if first is None else torch.minimum(first, at)
    return None if first is None else [int(value) for value in first.tolist()]


def prompt_groups(batch: dict) -> Optional[list[list[int]]]:
    """Rows per ``prompt_group_ids`` value, else per identical ``prompts`` row, in first-seen order; ``None`` if
    the batch has neither."""
    ids = batch.get("prompt_group_ids")
    if torch.is_tensor(ids) and ids.ndim == 1:
        keys = [int(value) for value in ids.tolist()]
    else:
        prompts = batch.get("prompts")
        if not torch.is_tensor(prompts) or prompts.ndim != 2:
            return None
        keys = [tuple(row) for row in prompts.tolist()]
    grouped: dict = {}
    for row, key in enumerate(keys):
        grouped.setdefault(key, []).append(row)
    return list(grouped.values())


def _common_prefix(tokens: Sequence[torch.Tensor]) -> int:
    """How many leading tokens every row agrees on; a token's trailing dims (e.g. its expert ids) must all match."""
    length = min(int(row.shape[0]) for row in tokens)
    first = tokens[0][:length]
    for row in tokens[1:]:
        if length == 0:
            return 0
        differs = (row[:length] != first).reshape(length, -1).any(-1).nonzero()
        if differs.numel():
            length = int(differs[0])
            first = first[:length]
    return length


def _per_token(batch: dict, key: str, valid: torch.Tensor) -> Optional[torch.Tensor]:
    value = batch.get(key)
    if torch.is_tensor(value) and tuple(value.shape[:2]) == tuple(valid.shape):
        return value
    return None


def shard_sharing(
    batch: dict, settings: CallPlanSettings, frame: Optional[str] = None
) -> tuple[Optional[list[list[int]]], Optional[list[int]]]:
    """One shard's ``(prompt_groups, shared)`` for :func:`plan_calls`, or ``(None, None)`` to share nothing.

    A group shares the valid tokens before its earliest read position, cut to the tokens all its rows agree on and
    to one short of its shortest row, so every row keeps a continuation, then rounded down to
    ``settings.prefix_chunk``; below ``settings.min_shared`` it shares nothing. All-pad rows take no part: they leave
    the group's sharing to the rows that have tokens. Rows must agree on ``position_ids`` and replayed
    ``routed_experts`` too, since the root is one row's: the worker refuses a shared prefix whose positions differ
    and unshares one whose routes differ, which would pack more than the plan billed.
    """
    groups = prompt_groups(batch)
    first = first_weighted_positions(batch, frame)
    input_ids = batch.get("input_ids")
    if groups is None or first is None or not torch.is_tensor(input_ids):
        return None, None
    valid = _valid_mask(batch)
    lengths = [int(n) for n in valid.sum(-1).tolist()]
    per_token = [input_ids] + [
        value
        for value in (_per_token(batch, key, valid) for key in ("position_ids", "routed_experts"))
        if value is not None
    ]
    reads = list(first)
    live_groups = []
    for rows in groups:
        live = [row for row in rows if lengths[row] > 0]
        live_groups.append(live)
        if len(live) < 2:
            continue
        agreed = min(_common_prefix([value[row][valid[row]] for row in live]) for value in per_token)
        cap = min(agreed, min(lengths[row] for row in live) - 1)
        for row in live:
            reads[row] = min(reads[row], cap)
    shared = shared_lengths(reads, live_groups, chunk=settings.prefix_chunk, min_shared=settings.min_shared)
    return groups, shared


def require_unpacked_request(meta: dict) -> None:
    """Refuse a request that arrives already packed: its model calls are planned and packed from ``[B, S]`` rows."""
    if "cu_seqlens" in meta:
        raise ValueError(
            "a planned request sends [B, S] rows with an attention_mask and the server packs its model calls; "
            "a pre-packed batch (cu_seqlens on meta) is not accepted"
        )


def plan_request_calls(shards: Sequence[dict], meta: dict, settings: CallPlanSettings) -> list[list[PlannedCall]]:
    """Every shard's call schedule for one request; ``shards`` are the per-worker ``[B, S]`` batches."""
    require_unpacked_request(meta)
    lengths = [[int(n) for n in _valid_mask(shard).sum(-1).tolist()] for shard in shards]
    budget, min_calls = call_budget(settings, meta)
    groups = shared = None
    if settings.prefix_sharing:
        frame = loss_frame(meta)
        sharing = [shard_sharing(shard, settings, frame) for shard in shards]
        groups = [shard_groups for shard_groups, _ in sharing]
        shared = [shard_shared for _, shard_shared in sharing]
    return plan_calls(lengths, budget, shard_prompt_groups=groups, shard_shared=shared, min_calls=min_calls)


def request_prompt_group_ids(batch: dict) -> Optional[torch.Tensor]:
    """``[B]`` prompt-group ids for the DP cut to keep groups whole, or ``None`` when the batch names no groups."""
    groups = prompt_groups(batch)
    if groups is None:
        return None
    ids = torch.empty(sum(len(rows) for rows in groups), dtype=torch.long)
    for index, rows in enumerate(groups):
        ids[torch.as_tensor(rows, dtype=torch.long)] = index
    return ids
