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

"""Run one shard's planned model calls: one packed call each, accumulating into the caller's single ``step()``.

Every call, sharing or not, gets a :class:`PackedLayout`, and its forward, loss and backward run inside one
:func:`using_layout`, so a backward (and an activation-checkpoint recompute) still sees the layout that its forward
packed with. Accumulation is unmanaged: the last call is the gradient-accumulation boundary on every rank, and the
caller steps once. A padding call repeats an earlier call with its loss scaled to zero, so it adds no gradient but
enters every collective its peers do.

A loss that declares no packed reduction keeps the worker's rule from before planning: every call backpropagates its
loss unscaled, the reported loss is the calls' mean, and metrics combine as microbatches do. That is right for a
fixed call count and for a loss that divides by the request's token count itself (``verl_grpo``, ``trl_grpo``,
which declare ``NORMALIZES_BY_REQUEST_TOKENS``). Any other such loss is refused when a token budget cuts the calls,
since its gradient would then grow with a call count that changes from step to step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import Sequence

import torch
import torch.distributed as dist

from arctic_platform.common.packing import PackedLayout
from arctic_platform.common.packing import PlannedCall
from arctic_platform.common.packing import pack_with_layout
from arctic_platform.common.packing import select_rows
from arctic_platform.common.packing import using_layout
from arctic_platform.common.packing.groups import batch_input_ids
from arctic_platform.common.utils.batch import combine_metric_microbatches
from arctic_platform.common.utils.batch import refuse_action_masks
from arctic_platform.rl.utils.batch import detensorize

from .base_loss import NORMALIZES_BY_REQUEST_TOKENS
from .base_loss import BaseLoss
from .base_loss import resolve_loss
from .functional import whole_sequence_loss
from .packed_reduction import PackedLossReduction
from .packed_reduction import apply_packed_loss_reduction
from .packed_reduction import combine_packed_losses
from .packed_reduction import combine_packed_metrics
from .packed_reduction import resolve_packed_loss_reduction
from .pipeline import _ENGINE_FWD_KEYS
from .pipeline import run_pipeline
from .pipeline import validate_packed_call
from .sequence_window import SequenceWindow


@dataclass(frozen=True)
class PackedCall:
    """One planned call, packed: the layout, the call's batch (model inputs and per-row data, as the unpadding path
    leaves them), and the context the posts and loss read."""

    layout: PackedLayout
    model_batch: dict
    context: dict


def _model(engine) -> torch.nn.Module:
    return getattr(engine, "module", engine)


def _routing_counters(model: torch.nn.Module) -> list[torch.Tensor]:
    """The MoE layers' ``tokens_per_expert``, which every forward adds to and the expert-bias update reads."""
    counters = (getattr(module, "tokens_per_expert", None) for module in model.modules())
    return [counter for counter in counters if torch.is_tensor(counter)]


def _squeezed(value: Any) -> Any:
    if torch.is_tensor(value) and value.ndim >= 2 and value.shape[0] == 1:
        return value.squeeze(0)
    return value


def _response_windows(selected: dict, layout: PackedLayout) -> dict:
    """verl's ``response_lens`` and ``sequence_offsets`` (each row's packed end) for a call's rows.

    A row's response is its last valid cells, which a shared prefix never reaches, so it ends where the row does.
    """
    mask = selected["attention_mask"].bool()
    ends = layout.row_index.to(mask.device).masked_fill(~mask, -1).max(-1).values + 1
    return {
        "response_lens": mask[:, int(selected["prompts"].shape[1]) :].sum(-1),
        "sequence_offsets": ends,
    }


def pack_call(batch: dict, meta: dict, call: PlannedCall, device: torch.device | str) -> PackedCall:
    """Select ``call``'s rows from the shard ``batch`` and pack them with their layout.

    The layout shares the call's planned groups. Its positions replace the batch's, and ``cu_seqlens`` are its
    attention segments; under sharing those are not loss rows, which is why sharing is token-mean only until the
    loss PR. A batch without ``routed_experts`` declares that this call replays no routes.
    """
    input_ids = batch_input_ids(batch)
    if input_ids is None or "attention_mask" not in batch:
        raise ValueError("a planned call needs [B, S] input_ids and attention_mask on the shard batch")
    n_rows = int(input_ids.shape[0])
    rows = torch.as_tensor(call.rows, dtype=torch.long)
    selected = select_rows(batch, rows, n_rows)
    groups, shared = call.local_groups()
    routed = selected.get("routed_experts")
    layout = PackedLayout.build(
        selected["attention_mask"],
        groups,
        shared,
        position_ids=selected.get("position_ids"),
        input_ids=selected["input_ids"] if call.has_sharing else None,
        routed_experts=routed if torch.is_tensor(routed) else None,
        router_replay=None if torch.is_tensor(routed) else False,
    )
    packed = pack_with_layout(selected, layout)
    packed["position_ids"] = packed["position_ids"].to(device)
    model_batch = {key: value for key, value in packed.items() if key not in _ENGINE_FWD_KEYS or key in batch}
    model_batch["position_ids"] = packed["position_ids"]
    model_batch.setdefault("use_cache", False)
    context = {**meta, **{key: _squeezed(value) for key, value in packed.items()}}
    if torch.is_tensor(selected.get("prompts")):
        windows = _response_windows(selected, layout)
        model_batch.update(windows)
        context.update(windows)
    context["cu_seqlens"] = layout.cu_seqlens.to(device)
    context["packed_loss_scale_factor"] = layout.packed_loss_scale_factor
    return PackedCall(layout=layout.to(device), model_batch=model_batch, context=context)


def _scatter_rows(
    outputs: dict[str, list[tuple[tuple[int, ...], torch.Tensor]]], n_rows: int, pad_value: float
) -> dict:
    """Put each call's ``[rows, S, ...]`` outputs back at their shard rows."""
    batch = {}
    for key, pieces in outputs.items():
        _, first = pieces[0]
        out = first.new_full((n_rows, *first.shape[1:]), pad_value)
        for rows, value in pieces:
            out[torch.as_tensor(rows, dtype=torch.long, device=out.device)] = value
        batch[key] = out
    return batch


def execute_calls(
    engine,
    batch: dict,
    meta: dict,
    processing: dict,
    calls: Sequence[PlannedCall],
    *,
    backward: bool,
    device: torch.device | str,
    loss_object: BaseLoss | None = None,
    return_tensors: bool = False,
    on_backward_start: Callable[[], None] | None = None,
    pad_value: float | None = None,
    budgeted: bool = False,
    sequence_group=None,
) -> dict:
    """Run a shard's scheduled calls and return its outputs in shard row order.

    ``calls`` is this shard's :func:`~arctic_platform.common.packing.plan_calls` schedule, padding included; every
    rank of a request passes the same number. ``on_backward_start`` runs just before each backward: a failure before
    it (validation, a forward out-of-memory) leaves the accumulation cycle intact, one after it does not.
    ``budgeted`` says a token budget cut the calls, so their count follows the batch rather than a fixed setting.

    ``sequence_group`` is this rank's sequence-parallel group when it has more than one rank: every rank of it holds
    the same shard and calls, runs its window of each call (:class:`SequenceWindow`), and returns the whole shard's
    outputs, loss and metrics; each rank's backward reaches the model through its own window only, and ZeRO sums the
    group's gradients. Calls that share prefixes are refused there.

    Returns ``{"batch", "metrics"}`` and, when a loss ran, ``"avg_loss"``. ``batch`` holds the per-token outputs the
    posts and the loss leave, as ``[B, S, ...]`` with ``pad_value`` (``meta["pad_token_id"]`` by default, as the
    unpadding path answers) at pad cells.
    """
    if not calls:
        raise ValueError("execute_calls needs at least one call; plan_calls schedules none only for an empty shard")
    input_ids = batch_input_ids(batch)
    if input_ids is None:
        raise ValueError("execute_calls needs [B, S] input_ids on the shard batch")
    n_rows = int(input_ids.shape[0])
    if pad_value is None:
        pad_value = float(meta.get("pad_token_id", 0) or 0)
    loss_fn_name = processing.get("loss_fn")
    if loss_object is None and loss_fn_name is not None:
        loss_object = resolve_loss(loss_fn_name)
    if backward and loss_fn_name is None:
        raise ValueError("processing requires 'loss_fn' for a backward pass")

    sequence_size = dist.get_world_size(sequence_group) if sequence_group is not None else 1
    if sequence_size > 1 and any(call.has_sharing for call in calls):
        raise ValueError("prefix-sharing calls under sequence parallelism are not supported yet; set sp_size=1")
    if sequence_size > 1:
        refuse_action_masks(batch, meta)
    packed: dict[int, PackedCall] = {}
    for call in calls:
        if call.source_index not in packed:
            packed[call.source_index] = pack_call(batch, meta, call, device)
    if sorted(packed) != list(range(len(packed))):
        raise ValueError(f"a schedule's real calls must be its first ones, got sources {sorted(packed)}")
    reduction: PackedLossReduction | None = None
    if loss_object is not None:
        loss_object.model_call_count_callback([len(calls)], processing.get("config") or {})
        with whole_sequence_loss(sequence_size > 1):
            reduction = resolve_packed_loss_reduction(
                processing,
                [packed[index].context for index in range(len(packed))],
                require_declared=False,
                loss_object=loss_object,
            )
            if reduction is None and budgeted and NORMALIZES_BY_REQUEST_TOKENS not in loss_object.capabilities:
                raise ValueError(
                    f"loss_fn {loss_fn_name!r} declares no packed reduction, so its gradient would scale with the "
                    f"{len(packed)} model calls a token budget cut this shard into; register it with "
                    "packed_loss_reduction=, or declare NORMALIZES_BY_REQUEST_TOKENS if it divides by a "
                    "request-wide token count, or drop the token budget"
                )
            for index in range(len(packed)):
                validate_packed_call(packed[index].model_batch, packed[index].context, processing, loss_object)

    model = _model(engine)
    counters = _routing_counters(model)
    losses: list[float] = []
    metrics: list[dict] = []
    outputs: dict[str, list[tuple[tuple[int, ...], torch.Tensor]]] = {}
    for call in calls:
        call_batch = packed[call.source_index]
        if backward and hasattr(engine, "set_gradient_accumulation_boundary"):
            engine.set_gradient_accumulation_boundary(call.is_boundary)
        # A padding call's forward counts routes a second time; its counts must not reach the expert-bias update.
        saved_counts = [counter.clone() for counter in counters] if call.is_padding else []
        window = None
        if sequence_size > 1:
            window = SequenceWindow.of_group(sequence_group, call_batch.layout.num_tokens)
        with using_layout(model, call_batch.layout):
            result = run_pipeline(
                engine,
                (),
                dict(call_batch.model_batch),
                dict(call_batch.context),
                processing,
                str(device),
                backward="loss_only" if backward else False,
                return_tensors=True,
                validate_loss_callback=False,
                loss_object=loss_object,
                sequence_window=window,
            )
            if backward:
                if call.is_padding:
                    scale = 0.0
                else:
                    scale = 1.0 if reduction is None else reduction.loss_scales[call.source_index]
                if on_backward_start is not None:
                    on_backward_start()
                apply_packed_loss_reduction(engine, result.pop("loss_tensor"), scale, backward=True)
        if call.is_padding:
            with torch.no_grad():
                for counter, saved in zip(counters, saved_counts):
                    counter.copy_(saved)
            continue
        if "avg_loss" in result:
            losses.append(result["avg_loss"])
            metrics.append(result.get("metrics") or {})
        for key, value in (result.get("batch") or {}).items():
            if not torch.is_tensor(value) or value.ndim == 0:
                continue
            rows = call_batch.layout.unpack(value.detach(), pad_value=pad_value)
            outputs.setdefault(key, []).append((call.rows, rows))

    out_batch = _scatter_rows(outputs, n_rows, pad_value) if outputs else {}
    if not return_tensors:
        out_batch = detensorize(out_batch)
    result = {"batch": out_batch, "metrics": {}}
    if losses and reduction is not None:
        result["avg_loss"] = combine_packed_losses(losses, reduction)
        result["metrics"] = combine_packed_metrics(metrics, reduction.reporting_weights)
    elif losses:
        result["avg_loss"] = sum(losses) / len(losses)
        result["metrics"] = combine_metric_microbatches(metrics)
    return result
