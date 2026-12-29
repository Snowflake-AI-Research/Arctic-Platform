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
fixed call count. A loss that divides by the request's token count itself (``verl_grpo``, ``trl_grpo``, which declare
``NORMALIZES_BY_REQUEST_TOKENS``) reports each call's share of the request's loss, so its reported loss is their sum,
however many calls a token budget cuts. Any other such loss is refused when a token budget cuts the calls, since its
gradient would then grow with a call count that changes from step to step, and on an unbudgeted shard that runs padding
calls, since its rows would weigh unevenly against a fuller shard's.

Refusals that depend on one shard's data are agreed across ranks (:func:`agree_no_failure`): before the first
forward, and after each call's forward and loss, so a rank that refuses never leaves its peers in a collective.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import Sequence

import torch
import torch.distributed as dist

from arctic_platform.common.packing import PackedLayout
from arctic_platform.common.packing import PlannedCall
from arctic_platform.common.packing import pack_with_layout
from arctic_platform.common.packing import registered_media_keys
from arctic_platform.common.packing import select_media_rows
from arctic_platform.common.packing import select_rows
from arctic_platform.common.packing import using_layout
from arctic_platform.common.packing.groups import batch_input_ids
from arctic_platform.common.utils.batch import combine_metric_microbatches
from arctic_platform.rl.utils.batch import detensorize

from .base_loss import NORMALIZES_BY_REQUEST_TOKENS
from .base_loss import BaseLoss
from .base_loss import resolve_loss
from .functional import whole_sequence_loss
from .media import has_media
from .media import media_with_row_ids
from .media import packed_media_kwargs
from .media import split_engine_media
from .packed_reduction import PackedLossReduction
from .packed_reduction import apply_packed_loss_reduction
from .packed_reduction import combine_packed_losses
from .packed_reduction import combine_packed_metrics
from .packed_reduction import resolve_packed_loss_reduction
from .pipeline import _ENGINE_FWD_KEYS
from .pipeline import _row_boundary_kwargs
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


def _to_device(value: Any, device: torch.device | str) -> Any:
    return value.to(device) if torch.is_tensor(value) else value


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


def _take_row_action_masks(batch: dict, meta: dict, calls: Sequence[PlannedCall], n_rows: int) -> list | None:
    """Pop the request's row-aligned ``action_masks`` off ``batch``, refusing masks no call would apply.

    The list is the shard's, one entry per row (``None`` for an unconstrained row); each call packs its own rows'
    entries (:func:`_call_action_masks`). Only the chunked LM head applies them, when ``dss_compute_logprobs`` asks
    it for log-probs; any other forward drops them and the loss trains on unconstrained denominators.
    """
    if meta.get("action_masks") is not None:
        raise ValueError(
            "action_masks are a model input: send them next to input_ids (kwargs), not on meta/context, so they "
            "are split with their rows"
        )
    row_masks = batch.pop("action_masks", None)
    if row_masks is None:
        return None
    if not isinstance(row_masks, list):
        raise ValueError(f"action_masks must be a row-aligned list, got {type(row_masks).__name__}")
    if len(row_masks) != n_rows:
        raise ValueError(f"action_masks has {len(row_masks)} entries for {n_rows} rows")
    from arctic_platform.model.implementations.gpu.action_masks import constrains_any_row

    if not constrains_any_row(row_masks):
        return None
    if not batch.get("dss_compute_logprobs"):
        raise ValueError(
            "vocabulary action_masks are applied only by the chunked LM head; send dss_compute_logprobs=True and "
            "load the model with patches.lm_head.token_chunk_size, or the masks would be ignored"
        )
    if any(call.has_sharing for call in calls):
        raise ValueError("vocabulary action_masks under prefix sharing are not supported yet; turn prefix sharing off")
    return row_masks


def _call_action_masks(row_masks: list, call: PlannedCall, attention_mask: torch.Tensor, layout: PackedLayout):
    """One mask over the call's packed tokens, from its rows' entries of the request's row-aligned list.

    A row's position ``p`` constrains the logit at its ``p - 1``-th valid token, which predicts its ``p``-th; packed,
    that is target ``row_index`` of the ``p - 1``-th token plus one. Position 0 has no source in its row and is
    dropped, as the head drops it on an unpacked row.
    """
    from arctic_platform.model.implementations.gpu.action_masks import action_mask_entries
    from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries
    from arctic_platform.model.implementations.gpu.action_masks import normalize_action_masks

    valid = attention_mask.bool().cpu()
    row_index = layout.row_index.cpu()
    vocab_size = None
    entries = []
    for local, row in enumerate(call.rows):
        masks = normalize_action_masks(row_masks[row], context=f"action_masks[{row}]")
        if masks is None:
            continue
        if vocab_size is not None and masks["vocab_size"] != vocab_size:
            raise ValueError("action_masks rows disagree on vocab_size")
        vocab_size = masks["vocab_size"]
        tokens = row_index[local][valid[local]].tolist()
        if masks["positions"] and masks["positions"][-1] >= len(tokens):
            raise ValueError(
                f"action_masks[{row}] constrains position {masks['positions'][-1]}, past the row's {len(tokens)} "
                "valid tokens; positions index the row's unpadded sequence"
            )
        entries.extend(
            (tokens[position - 1] + 1, mode, ids) for position, mode, ids in action_mask_entries(masks) if position
        )
    if vocab_size is None:
        return None
    return action_masks_from_entries(seq_len=layout.num_tokens + 1, vocab_size=vocab_size, entries=entries)


def pack_call(
    batch: dict,
    meta: dict,
    call: PlannedCall,
    device: torch.device | str,
    *,
    row_action_masks: list | None = None,
    loss: bool = False,
    label_shift: int = 0,
    engine=None,
    media: dict | None = None,
    media_spec: tuple | None = None,
) -> PackedCall:
    """Select ``call``'s rows from the shard ``batch`` and pack them with their layout.

    The layout shares the call's planned groups; a call that would pack more tokens than its plan billed (a shared
    group whose replayed routes disagree is unshared by the layout) is refused. Its positions replace the batch's,
    and ``cu_seqlens`` are its attention segments; under sharing those are not loss rows, which is why a loss that
    totals per sequence refuses a sharing layout. A batch without ``routed_experts`` declares that this call replays
    no routes. ``row_action_masks`` is the shard's row-aligned ``action_masks``, taken off ``batch``
    (:func:`_take_row_action_masks`); the call's model batch and context get its rows' entries as one mask over the
    packed call. ``loss`` and ``label_shift`` go to :func:`pack_with_layout`: RL ``labels`` are aligned to the logit
    that scores them (``compute_logprobs``).

    ``media`` is the shard's row-owned media (:func:`~.media.split_engine_media`, taken off ``batch``, with its row
    ids) and ``media_spec`` the spec that places it. The call takes the media its rows own and the spec's M-RoPE
    ``position_ids`` over the packed call, which replace the layout's. A sharing call refuses media: a shared root
    belongs to several rows. With ``engine``, a call of several rows also gets the varlen row boundaries a model
    that reads them asks for (``_takes_packed_row_boundaries``).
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
    if layout.num_tokens > call.tokens:
        raise ValueError(
            f"a planned call packs {layout.num_tokens} tokens but its plan billed {call.tokens}: a shared group's "
            "replayed routed_experts disagree on its prefix, so it was unshared and would run over the token budget; "
            "turn prefix_sharing off for jobs whose replayed routes differ within a prompt group"
        )
    packed = pack_with_layout(selected, layout, label_shift=label_shift, loss=loss)
    # The shard can stay on the host while the model runs on ``device``.
    packed["position_ids"] = packed["position_ids"].to(device)
    model_batch = {key: value for key, value in packed.items() if key not in _ENGINE_FWD_KEYS or key in batch}
    model_batch["position_ids"] = packed["position_ids"]
    model_batch.setdefault("use_cache", False)
    if has_media(media or {}):
        if call.has_sharing:
            raise ValueError("media under prefix sharing is not supported yet; turn prefix sharing off")
        spec, spatial_merge_size = media_spec
        rows_media = select_media_rows(media, rows, n_rows, spec=spec, spatial_merge_size=spatial_merge_size)
        media_kwargs = packed_media_kwargs(
            rows_media, packed.get("mm_token_type_ids"), layout.cu_seqlens.cpu(), spec, spatial_merge_size
        )
        model_batch.update({key: _to_device(value, device) for key, value in media_kwargs.items()})
    if engine is not None and not call.has_sharing:
        model_batch.update(_row_boundary_kwargs(engine, layout.cu_seqlens, device))
    context = {**meta, **{key: _squeezed(value) for key, value in packed.items()}}
    if torch.is_tensor(selected.get("prompts")):
        windows = _response_windows(selected, layout)
        model_batch.update(windows)
        context.update(windows)
    context["cu_seqlens"] = layout.cu_seqlens.to(device)
    context["packed_loss_scale_factor"] = int(selected["attention_mask"].shape[1])
    if row_action_masks is not None:
        masks = _call_action_masks(row_action_masks, call, selected["attention_mask"], layout)
        if masks is not None:
            model_batch["action_masks"] = masks
            context["action_masks"] = masks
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


def reports_call_shares(loss_object: BaseLoss | None) -> bool:
    """Whether a loss reports each call's share of the request's loss, so the request's loss is their sum.

    A loss that divides by the request's token count itself does (``NORMALIZES_BY_REQUEST_TOKENS``); any other
    reports a mean over the calls.
    """
    return loss_object is not None and NORMALIZES_BY_REQUEST_TOKENS in loss_object.capabilities


def sum_loss_metric(metrics: dict, total: float) -> None:
    """Make an unpaired ``loss`` metric (``trl_grpo``'s) the summed ``total``, in place.

    The server reports it in place of ``avg_loss``; averaging each call's share would shrink it by the call count.
    """
    if "loss" in metrics and "loss.sum" not in metrics:
        metrics["loss"] = total


def _entered(engine, layout: PackedLayout | None):
    """``using_layout`` on the engine's model for ``layout``, or a no-op context for a call with none."""
    return contextlib.nullcontext() if layout is None else using_layout(_model(engine), layout)


def agree_no_failure(error: Exception | None, device: torch.device | str) -> None:
    """Raise ``error`` on every rank if any rank holds one, so ranks refuse a request together or not at all.

    A refusal that depends on one shard's data (replayed routes that unshare a group, a loss that rejects a sharing
    layout, a reduction a short shard lacks) would otherwise leave that rank out of the collectives its peers enter.
    Every rank calls this the same number of times: once before the first forward and once per scheduled call, which
    :func:`~arctic_platform.common.packing.plan_calls` makes equal on every shard.
    """
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        failed = torch.tensor(0 if error is None else 1, dtype=torch.int32, device=device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item() and error is None:
            raise RuntimeError("another rank refused this request; see that rank's error")
    if error is not None:
        raise error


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
    refusal: str | None = None,
) -> dict:
    """Run a shard's scheduled calls and return its outputs in shard row order.

    ``calls`` is this shard's :func:`~arctic_platform.common.packing.plan_calls` schedule, padding included; every
    rank of a request passes the same number. ``on_backward_start`` runs just before each backward: a failure before
    it (validation, a forward out-of-memory) leaves the accumulation cycle intact, one after it does not.
    ``budgeted`` says a token budget cut the calls, so their count follows the batch rather than a fixed setting.
    ``refusal`` is a reason this rank cannot run the request (its engine holds partial gradients); it is raised with
    the pre-forward refusals, so the ranks refuse together.

    ``sequence_group`` is this rank's sequence-parallel group when it has more than one rank: every rank of it holds
    the same shard and calls, runs its window of each call (:class:`SequenceWindow`), and returns the whole shard's
    outputs, loss and metrics; each rank's backward reaches the model through its own window only, and ZeRO sums the
    group's gradients. Calls that share prefixes are refused there.

    Returns ``{"batch", "metrics"}`` and, when a loss ran, ``"avg_loss"``. ``batch`` holds the per-token outputs the
    posts and the loss leave, as ``[B, S, ...]`` with ``pad_value`` (``meta["pad_token_id"]`` by default, as the
    unpadding path answers) at pad cells.
    """
    # Everything that can refuse this shard before its first forward runs here, and the ranks then agree on whether any
    # did: a rank that refused alone would leave its peers inside the forward's and the boundary's collectives.
    error: Exception | None = None
    try:
        if refusal is not None:
            raise RuntimeError(refusal)
        if not calls:
            raise ValueError(
                "execute_calls needs at least one call; plan_calls schedules none only for an empty shard"
            )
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
        batch = dict(batch)
        row_masks = _take_row_action_masks(batch, meta, calls, n_rows)
        # Media leaves count patches and items, not rows or tokens: each call takes the media its rows own.
        batch, media, media_spec = split_engine_media(engine, batch)
        if has_media(media):
            media = media_with_row_ids(media, n_rows, *media_spec)
        elif sent := sorted(key for key in registered_media_keys() if batch.get(key) is not None):
            model_type = getattr(getattr(_model(engine), "config", None), "model_type", None)
            raise ValueError(
                f"model_type {model_type!r} has no media spec, so packed calls cannot tell which row owns {sent}: "
                "give the model type a media spec (register_media_spec), or run the request unpacked"
            )
        packed: dict[int, PackedCall] = {}
        for call in calls:
            if call.source_index not in packed:
                packed[call.source_index] = pack_call(
                    batch,
                    meta,
                    call,
                    device,
                    row_action_masks=row_masks,
                    loss=loss_object is not None,
                    engine=engine,
                    media=media,
                    media_spec=media_spec,
                )
        if sorted(packed) != list(range(len(packed))):
            raise ValueError(f"a schedule's real calls must be its first ones, got sources {sorted(packed)}")
        if loss_object is None:
            # Entering a layout refuses a model that cannot run it (a mixer that cannot continue this shard's shared
            # roots, a missing router-replay decision, ...); that must be agreed on before any rank's forward. With a
            # loss, the validation below enters each layout.
            for index in range(len(packed)):
                with _entered(engine, packed[index].layout):
                    pass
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
                if (
                    reduction is None
                    and backward
                    and budgeted
                    and NORMALIZES_BY_REQUEST_TOKENS not in loss_object.capabilities
                ):
                    raise ValueError(
                        f"loss_fn {loss_fn_name!r} declares no packed reduction, so its gradient would scale with the"
                        f" {len(packed)} model calls a token budget cut this shard into; register it with"
                        " packed_loss_reduction=, or declare NORMALIZES_BY_REQUEST_TOKENS if it divides by a"
                        " request-wide token count, or drop the token budget"
                    )
                if (
                    not loss_object.declares_packed_reduction()
                    and backward
                    and not budgeted
                    and NORMALIZES_BY_REQUEST_TOKENS not in loss_object.capabilities
                    and any(call.is_padding for call in calls)
                ):
                    raise ValueError(
                        f"loss_fn {loss_fn_name!r} declares no packed reduction, and this shard has fewer rows with "
                        "tokens than gradient_accumulation_steps, so it runs padding calls: its gradient would weigh "
                        "its rows unevenly against a fuller shard's. Send at least one row per gradient-accumulation "
                        "step to every rank, register the loss with packed_loss_reduction=, or declare "
                        "NORMALIZES_BY_REQUEST_TOKENS"
                    )
                for index in range(len(packed)):
                    # Inside the call's layout, so a loss that refuses a sharing layout from its validation
                    # (rather than from its body, after the forward) is agreed on with the other pre-forward
                    # refusals.
                    with _entered(engine, packed[index].layout):
                        validate_packed_call(
                            packed[index].model_batch, packed[index].context, processing, loss_object
                        )
    except Exception as exc:
        error = exc
    agree_no_failure(error, device)

    model = _model(engine)
    counters = _routing_counters(model)
    losses: list[float] = []
    metrics: list[dict] = []
    outputs: dict[str, list[tuple[tuple[int, ...], torch.Tensor]]] = {}
    for call in calls:
        call_batch = packed[call.source_index]
        # A padding call's forward counts routes a second time; its counts must not reach the expert-bias update.
        saved_counts = [counter.clone() for counter in counters] if call.is_padding else []
        window = None
        if sequence_size > 1:
            window = SequenceWindow.of_group(sequence_group, call_batch.layout.num_tokens)
        with using_layout(model, call_batch.layout):
            error = None
            try:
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
            except Exception as exc:
                error = exc
            # A loss can still refuse a call after its forward (a reduction a sharing layout does not support), on
            # the ranks whose call shares; the others must not go on into the backward's collectives without it.
            agree_no_failure(error, device)
            if backward:
                if call.is_padding:
                    scale = 0.0
                else:
                    scale = 1.0 if reduction is None else reduction.loss_scales[call.source_index]
                if on_backward_start is not None:
                    on_backward_start()
                # Set only once the call is past every refusal: a failure before the backward must leave the flag as
                # the last step left it, or the next ``step()`` would see a non-boundary and skip the update.
                if hasattr(engine, "set_gradient_accumulation_boundary"):
                    engine.set_gradient_accumulation_boundary(call.is_boundary)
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
        # A loss that divides by the request's token count reports each call's share of it; the request's loss is
        # their sum, however many calls a token budget cut. Any other loss reports the calls' mean.
        shares = reports_call_shares(loss_object)
        result["avg_loss"] = sum(losses) if shares else sum(losses) / len(losses)
        result["metrics"] = combine_metric_microbatches(metrics)
        if shares:
            sum_loss_metric(result["metrics"], result["avg_loss"])
    return result
