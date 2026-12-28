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
else none: each shard then gets ``gradient_accumulation_steps`` token-balanced calls. A client that sends
``max_token_len_per_gpu`` on every request therefore never reaches that count. With ``prefix_sharing`` on, rows of
one prompt group store their common prompt once per call.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Optional
from typing import Sequence

import torch

from arctic_platform.common.packing import IGNORE_INDEX
from arctic_platform.common.packing import PlannedCall
from arctic_platform.common.packing import plan_calls
from arctic_platform.common.packing import shared_lengths
from arctic_platform.common.packing.groups import shard_valid_lengths
from arctic_platform.common.packing.groups import token_validity_mask
from arctic_platform.common.packing.layout import SHARED_PREFIX_AGREEMENT_KEYS
from arctic_platform.common.packing.layout import carried_media_keys
from arctic_platform.common.packing.layout import is_loss_weight_key
from arctic_platform.common.packing.plan import positive_token_count
from arctic_platform.common.training_batch import effective_request_tensor
from arctic_platform.common.utils.balanced_batch import id_groups

CALL_PLAN_KEY = "_arctic_platform_model_calls"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CallPlanSettings:
    """What a job's workers report once at load for the server to plan its requests' calls."""

    gradient_accumulation_steps: int = 1
    max_tokens_per_mb: Optional[int] = None
    prefix_sharing: bool = False
    # A shared root's length must be a multiple of ``prefix_chunk`` (GatedDeltaNet) and at least ``min_shared``.
    prefix_chunk: Optional[int] = None
    min_shared: int = 1

    def __post_init__(self):
        if not isinstance(self.prefix_sharing, bool):
            raise ValueError(f"prefix_sharing must be a bool, got {self.prefix_sharing!r}")
        object.__setattr__(
            self,
            "gradient_accumulation_steps",
            positive_token_count(self.gradient_accumulation_steps, "gradient_accumulation_steps"),
        )
        if self.prefix_chunk is not None:
            object.__setattr__(self, "prefix_chunk", positive_token_count(self.prefix_chunk, "prefix_chunk"))
        if self.max_tokens_per_mb is not None:
            object.__setattr__(
                self, "max_tokens_per_mb", positive_token_count(self.max_tokens_per_mb, "max_tokens_per_mb")
            )
            if self.gradient_accumulation_steps > 1 and self._first_time(
                ("job", self.gradient_accumulation_steps, self.max_tokens_per_mb)
            ):
                logger.warning(
                    f"gradient_accumulation_steps={self.gradient_accumulation_steps} is not used: "
                    f"mb_spec.max_tokens_per_mb={self.max_tokens_per_mb} sizes every request's calls instead"
                )
        object.__setattr__(self, "min_shared", positive_token_count(self.min_shared, "min_shared"))

    @staticmethod
    def _first_time(key: tuple) -> bool:
        """True once per process per ``key``, so settings built again for each request do not repeat a warning."""
        if key in _WARNED_ACCUMULATION:
            return False
        _WARNED_ACCUMULATION.add(key)
        return True


def settings_for_loss(settings: Optional[CallPlanSettings], loss_object) -> Optional[CallPlanSettings]:
    """``settings`` for a request run with ``loss_object``: a loss that runs its own model calls (SFT) never shares.

    Those calls run the plain HF forward with no :class:`PackedLayout`, and the planner would otherwise share the
    prompt of any row group whose ``labels`` score only a suffix.
    """
    if settings is None or not settings.prefix_sharing:
        return settings
    if loss_object is not None and loss_object.model_call_runner() is not None:
        return dataclasses.replace(settings, prefix_sharing=False)
    return settings


def call_budget(settings: CallPlanSettings, meta: dict) -> tuple[Optional[int], int]:
    """``(max_tokens_per_mb, min_calls)`` for one request; a ``None`` budget plans ``min_calls`` calls.

    The budget is a whole packed call's unique tokens. Planned calls run on one rank; sequence parallelism, which
    splits a call across ranks, does not divide or scale it.
    """
    if settings.max_tokens_per_mb is not None:
        return settings.max_tokens_per_mb, 0
    budget = meta.get("max_token_len_per_gpu")
    if budget is None:
        return None, settings.gradient_accumulation_steps
    budget = positive_token_count(budget, "max_token_len_per_gpu")
    if settings.gradient_accumulation_steps > 1:
        _warn_accumulation_ignored(settings.gradient_accumulation_steps, budget)
    return budget, 0


_WARNED_ACCUMULATION: set[tuple] = set()
_WARNED_SHARING_OFF: set[str] = set()


def _warn_accumulation_ignored(gradient_accumulation_steps: int, budget: int) -> None:
    """Once per ``gradient_accumulation_steps`` per process (the budget is request data, so it is not a key)."""
    if not CallPlanSettings._first_time(("request", gradient_accumulation_steps)):
        return
    logger.warning(
        f"gradient_accumulation_steps={gradient_accumulation_steps} is not used: the request sends "
        f"max_token_len_per_gpu={budget}, which sizes its calls instead; set mb_spec.max_tokens_per_mb to choose "
        "the budget, or stop sending max_token_len_per_gpu to plan gradient_accumulation_steps calls"
    )


def first_weighted_positions(batch: dict) -> Optional[list[int]]:
    """Each row's first position, in valid-token order, whose output a loss or caller reads; ``None`` if unknown.

    That is the first cell of any ``[B, S, ...]`` loss mask (:func:`is_loss_weight_key`) with a nonzero entry, which
    is in the predict-next frame;
    one before the first scored ``labels`` cell, which is right whether the labels are shifted (logit ``t - 1``
    scores ``labels[t]``) or already aligned to their logit, where it shares one token less than it could; and, with
    verl's left-padded ``prompts``, the row's last prompt token (it predicts the first response token). The prompts
    count only where they are the leading columns of ``input_ids``, as verl sends them; on a row whose tokens are
    left-aligned instead (its prompt starts at column 0 and the padding is gone) the prompt's end is unknown, so the
    row reads from its first token. A row with none of them reads nothing before its end. A batch with none of them
    at all gives ``None``, and shares nothing.
    """
    batch = _flat(batch)
    valid = token_validity_mask(batch).bool()
    order = valid.long().cumsum(-1) - 1
    lengths = valid.sum(-1)
    first = None
    for key in sorted(key for key in batch if is_loss_weight_key(key)):
        weights = batch[key]
        if torch.is_tensor(weights) and tuple(weights.shape[:2]) == tuple(valid.shape):
            weighted = weights.bool().reshape(*valid.shape, -1).any(-1) & valid
            at = torch.where(weighted, order, lengths[:, None]).min(-1).values
            first = at if first is None else torch.minimum(first, at)
    labels = batch.get("labels")
    if torch.is_tensor(labels) and tuple(labels.shape) == tuple(valid.shape):
        scored = (labels != IGNORE_INDEX) & valid
        at = (torch.where(scored, order, lengths[:, None]).min(-1).values - 1).clamp(min=0)
        first = at if first is None else torch.minimum(first, at)
    prompts, input_ids = _prompts(batch), batch.get("input_ids")
    if prompts is not None and torch.is_tensor(input_ids) and int(prompts.shape[1]) <= int(valid.shape[1]):
        head = valid[:, : int(prompts.shape[1])]
        leading = ((input_ids[:, : int(prompts.shape[1])] == prompts) | ~head).all(-1)
        if not bool(leading.all()):
            _warn_once(
                "a row's verl prompts are not the leading columns of its input_ids, so it reads from its first "
                "token and its prompt group shares nothing"
            )
        at = torch.where(leading, (head.sum(-1) - 1).clamp(min=0), torch.zeros_like(lengths))
        first = at if first is None else torch.minimum(first, at)
    return None if first is None else [int(value) for value in first.tolist()]


def _flat(batch: dict) -> dict:
    """``batch`` with an RL request's nested ``context`` tensors beside its top-level ones.

    Row lengths read through ``context`` (:func:`token_validity_mask`), so every other signal the plan reads must too,
    or the plan would size rows from one placement and share them on another; :func:`plan_request_calls` flattens
    each shard once, so its lengths and its sharing read the same tensors. Each key takes the value the
    worker consumes (:func:`effective_request_tensor`): the top-level one, unless that is missing or not a tensor
    where the context holds one.
    """
    context = batch.get("context")
    if not isinstance(context, dict):
        return batch
    flat = {key: value for key, value in batch.items() if key != "context"}
    for key in context:
        if key != "context":
            flat[key] = effective_request_tensor(batch, key)[0]
    return flat


def _prompts(batch: dict) -> Optional[torch.Tensor]:
    """verl's left-padded ``[B, P]`` prompts; ``None`` when absent, zero-width (TRL sends ``[B, 0]``) or not one per
    row of ``input_ids``."""
    prompts, input_ids = batch.get("prompts"), batch.get("input_ids")
    if torch.is_tensor(prompts) and prompts.ndim == 2 and int(prompts.shape[1]) > 0:
        if torch.is_tensor(input_ids) and int(input_ids.shape[0]) != int(prompts.shape[0]):
            return None
        return prompts
    return None


def batch_prompt_groups(batch: dict) -> Optional[list[list[int]]]:
    """Rows per ``prompt_group_ids`` value (one id per row, as the DP cut reads them), else per identical ``prompts``
    row, in first-seen order; ``None`` if the batch has neither.

    verl's ``prompts`` are the first ``prompt_len`` columns of ``input_ids``, so this groups a verl batch as
    :func:`~arctic_platform.common.utils.balanced_batch.prompt_groups` does.
    """
    batch = _flat(batch)
    prompts = _prompts(batch)
    if prompts is None:
        # The ids must be one per row of the batch; with no ``input_ids`` to count rows by, they are taken as they are.
        ids, input_ids = batch.get("prompt_group_ids"), batch.get("input_ids")
        if torch.is_tensor(input_ids) and input_ids.ndim >= 2:
            rows = int(input_ids.shape[0])
        else:
            rows = int(ids.shape[0]) if torch.is_tensor(ids) and ids.ndim == 1 else 0
        return id_groups(ids, rows)
    by_ids = id_groups(batch.get("prompt_group_ids"), int(prompts.shape[0]))
    if by_ids is not None:
        return by_ids
    grouped: dict = {}
    for row, key in enumerate(tuple(row) for row in prompts.tolist()):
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


def _warn_once(message: str) -> None:
    """Log ``message`` once per process: planning runs on every request."""
    if message not in _WARNED_SHARING_OFF:
        _WARNED_SHARING_OFF.add(message)
        logger.warning(message)


def _sharing_off(reason: str) -> tuple[None, None]:
    """``(None, None)``, saying once per reason per process why a job with ``prefix_sharing`` on shares nothing."""
    _warn_once(f"prefix_sharing is on but a request shard shares nothing: {reason}")
    return None, None


def shard_sharing(batch: dict, settings: CallPlanSettings) -> tuple[Optional[list[list[int]]], Optional[list[int]]]:
    """One shard's ``(prompt_groups, shared)`` for :func:`plan_calls`, or ``(None, None)`` to share nothing.

    A group shares the valid tokens before its earliest read position, cut to the tokens all its rows agree on and
    to one short of its shortest row, so every row keeps a continuation, then rounded down to
    ``settings.prefix_chunk``; below ``settings.min_shared`` it shares nothing. All-pad rows take no part: they leave
    the group's sharing to the rows that have tokens. Rows must agree on ``position_ids``, ``inputs_embeds``
    and ``routed_experts`` too, since the root is one row's: the packer refuses a shared prefix whose positions or
    embeddings differ and unshares one whose routes differ, which would pack more than the plan billed. Only keys the
    shard carries are checked; replayed routes reach the worker after the plan is made, so the executor that runs
    the plan must refuse a call that packs more tokens than its plan billed rather than run it over the budget.

    A shard with media leaves or ``position_ids`` that are not ``[B, S]`` (multi-axis M-RoPE) shares nothing: a
    shared root would belong to several rows' images, and no packer shares multi-axis positions.
    """
    batch = _flat(batch)
    valid = token_validity_mask(batch).bool()
    positions = batch.get("position_ids")
    if carried_media_keys(batch):
        return _sharing_off("the shard carries media leaves")
    if torch.is_tensor(positions) and tuple(positions.shape) != tuple(valid.shape):
        return _sharing_off("the shard's position_ids are not [B, S] (multi-axis M-RoPE or packed)")
    groups = batch_prompt_groups(batch)
    first = first_weighted_positions(batch)
    input_ids = batch.get("input_ids")
    if groups is None:
        return _sharing_off("the batch names no prompt groups (prompt_group_ids or verl prompts)")
    if first is None:
        return _sharing_off("the batch has no loss mask, labels or verl prompts to say where its loss reads")
    if not torch.is_tensor(input_ids):
        return _sharing_off("the batch has no input_ids")
    lengths = shard_valid_lengths(batch)
    per_token = [input_ids] + [
        value for value in (_per_token(batch, key, valid) for key in SHARED_PREFIX_AGREEMENT_KEYS) if value is not None
    ]
    reads = list(first)
    for rows in groups:
        live = [row for row in rows if lengths[row] > 0]
        if len(live) < 2:
            continue
        agreed = min(_common_prefix([value[row][valid[row]] for row in live]) for value in per_token)
        for row in live:
            reads[row] = min(reads[row], agreed)
    shared = shared_lengths(
        reads, groups, chunk=settings.prefix_chunk, min_shared=settings.min_shared, row_lengths=lengths
    )
    return groups, shared


def require_unpacked_request(meta: dict) -> None:
    """Refuse a request that arrives already packed: its model calls are planned and packed from ``[B, S]`` rows."""
    if "cu_seqlens" in meta:
        raise ValueError(
            "a planned request sends [B, S] rows with an attention_mask or position_ids and the server packs its "
            "model calls; "
            "a pre-packed batch (cu_seqlens on meta) is not accepted"
        )


def plan_request_calls(shards: Sequence[dict], meta: dict, settings: CallPlanSettings) -> list[list[PlannedCall]]:
    """Every shard's call schedule for one request; ``shards`` are the per-worker ``[B, S]`` batches."""
    require_unpacked_request(meta)
    shards = [_flat(shard) for shard in shards]
    lengths = [shard_valid_lengths(shard) for shard in shards]
    budget, min_calls = call_budget(settings, meta)
    groups = shared = None
    if settings.prefix_sharing:
        sharing = [shard_sharing(shard, settings) for shard in shards]
        groups = [shard_groups for shard_groups, _ in sharing]
        shared = [shard_shared for _, shard_shared in sharing]
    return plan_calls(lengths, budget, shard_prompt_groups=groups, shard_shared=shared, min_calls=min_calls)


def request_prompt_group_ids(batch: dict) -> Optional[torch.Tensor]:
    """``[B]`` prompt-group ids for the DP cut to keep groups whole, or ``None`` when the batch names no groups."""
    groups = batch_prompt_groups(batch)
    if groups is None:
        return None
    ids = torch.empty(sum(len(rows) for rows in groups), dtype=torch.long)
    for index, rows in enumerate(groups):
        ids[torch.as_tensor(rows, dtype=torch.long)] = index
    return ids
