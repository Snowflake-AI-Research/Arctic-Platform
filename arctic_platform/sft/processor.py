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

"""SFT processors — separate from the GRPO pipeline.

SFT requests run through the planned calls of ``execute_calls`` like RL requests. Besides their loss callbacks, only
the model call differs: the SFT losses' ``model_call_runner`` runs each packed call through ``run_sft_pipeline``, on
the plain HF causal-LM surface, instead of ``run_pipeline``.

``sft`` hands ``labels`` to the HF causal-LM and reads ``outputs.loss`` (HF does the shift + CE with
``ignore_index=-100``); its packed reduction weights each call's token mean by the call's share of the request's
targets, so the gradient is the request's token mean however the calls are cut. ``sft_ce`` divides a CE sum by the
request's target count itself.

Before sharding, the server's batching callback (:func:`sft_batching_callback`) turns the request into ``[B, S]``
rows of one document each: it concatenates a list of microbatches, cuts sample-packed rows where their
``position_ids`` restart, masks each row's first label (no row predicts its first token, packed or not), and stamps
the request's target count.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch

from arctic_platform.common.packing import IGNORE_INDEX
from arctic_platform.common.packing.layout import is_loss_weight_key
from arctic_platform.common.registry import LOSS_FNS
from arctic_platform.common.registry import NORMALIZES_BY_REQUEST_TOKENS
from arctic_platform.common.registry import REFUSES_ACTION_MASKS
from arctic_platform.common.registry import _resolve_fn
from arctic_platform.common.registry import declare_loss_capabilities
from arctic_platform.common.registry import register_loss_fn
from arctic_platform.common.utils.batch import detensorize
from arctic_platform.common.utils.batch import unpack_batch
from arctic_platform.common.utils.debug import pr0
from arctic_platform.common.utils.debug import see_memory_usage
from arctic_platform.common.utils.tiled_logits import TiledLogProbEntropy
from arctic_platform.common.utils.tiled_logits import chunked_logprobs_entropy_from_hidden
from arctic_platform.common.utils.tiled_logits import deepspeed_lm_head_compute_params
from arctic_platform.common.utils.tiled_logits import logits_chunk_rows
from arctic_platform.common.utils.tiled_logits import logprobs_entropy_from_flat_logits
from arctic_platform.common.utils.tiled_logits import tiled_logprobs_entropy_from_hidden
from arctic_platform.debug.training import maybe_begin_router_replay_call
from arctic_platform.debug.training import maybe_cleanup_router_replay_on_failure
from arctic_platform.debug.training import maybe_complete_router_replay_call

# Valid ``logits_optimization`` modes for sft_ce. ``none`` keeps the classic
# full-logits path (``sft_ce_loss``); ``compute`` / ``memory`` compute the CE
# from hidden states without materializing the full ``[B, S, V]`` logits.
SFT_CE_LOGITS_OPTIMIZATIONS = {"none", "compute", "memory"}
# The batching callback pads every document to the request's longest, so a sample-packed request grows by about its
# documents per row on the server, through Ray and into each rank's host-to-device copy (the model calls pack only
# real tokens). It is refused past both bounds: MAX_PADDED_GROWTH times the cells it arrived as, and
# PADDED_CELLS_FLOOR cells (512 MiB per int64 tensor), so small requests may grow freely.
MAX_PADDED_GROWTH = 8
PADDED_CELLS_FLOOR = 1 << 26


def _require_labels(batch: dict, who: str) -> torch.Tensor:
    """Return ``batch['labels']`` or raise a clear error (not a bare KeyError)."""
    labels = batch.get("labels")
    if labels is None:
        raise ValueError(f"{who} requires batch['labels'] ([B, S] with -100 on ignored positions)")
    return labels


def _document_starts(cells: torch.Tensor, positions: torch.Tensor | None, segments: torch.Tensor) -> list[int]:
    """Where one row's documents start, as offsets into its valid ``cells``: the first cell, every
    ``position_ids`` restart, and every change of a segment-id ``attention_mask``."""
    if cells.numel() == 0:
        return []
    starts = torch.zeros(cells.numel(), dtype=torch.bool)
    starts[0] = True
    if positions is not None:
        starts[1:] |= positions[1:] == 0
    starts[1:] |= segments[1:] != segments[:-1]
    return starts.nonzero().squeeze(-1).tolist()


def _row_tensors(microbatch: dict) -> list[str]:
    """The keys of ``microbatch``'s tensors that become each document's, sorted."""
    keys = []
    for key, value in microbatch.items():
        if key in ("attention_mask", "position_ids") or value is None:
            continue
        if is_loss_weight_key(key) or key == "prompts":
            raise ValueError(
                f"an SFT request trains on its labels and must not carry {key!r}, a loss-weight key; a [B, S] one "
                "lets the planner share prompt prefixes across rows, and SFT calls do not share"
            )
        if not torch.is_tensor(value):
            raise ValueError(
                f"an SFT request's batch value {key!r} is a {type(value).__name__}, not a tensor; "
                "send per-request settings on meta"
            )
        keys.append(key)
    return sorted(keys)


def _request_documents(microbatch: dict) -> list[list[dict]]:
    """Per row of ``microbatch``, one dict of 1-D tensors per document, each document's first label masked. A row
    without valid tokens has none."""
    input_ids = microbatch.get("input_ids")
    labels = _require_labels(microbatch, "an SFT request")
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or tuple(labels.shape) != tuple(input_ids.shape):
        raise ValueError(
            "an SFT request needs [B, S] input_ids and labels of the same shape, got input_ids "
            f"{tuple(input_ids.shape) if torch.is_tensor(input_ids) else type(input_ids).__name__} and labels "
            f"{tuple(labels.shape)}"
        )
    n_rows, width = input_ids.shape
    mask = microbatch.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(input_ids)
    elif tuple(mask.shape) != (n_rows, width):
        raise ValueError(
            f"an SFT request's attention_mask must be [B, S] = {(n_rows, width)}, got {tuple(mask.shape)}"
        )
    positions = microbatch.get("position_ids")
    if positions is not None and tuple(positions.shape) != (n_rows, width):
        raise ValueError(
            f"an SFT request's position_ids must be [B, S] = {(n_rows, width)}, got {tuple(positions.shape)}"
        )
    padded_targets = (labels != IGNORE_INDEX) & (mask == 0)
    if bool(padded_targets.any()):
        row, column = (int(index) for index in padded_targets.nonzero()[0])
        raise ValueError(
            f"an SFT request has {int(padded_targets.sum())} labels on cells its attention_mask marks as padding, "
            f"the first at row {row}, column {column}; set them to -100"
        )
    per_token, per_row = {}, {}
    for key in _row_tensors(microbatch):
        value = microbatch[key]
        if value.ndim >= 2 and tuple(value.shape[:2]) == (n_rows, width):
            per_token[key] = value
        elif value.ndim == 1 and int(value.shape[0]) == n_rows:
            per_row[key] = value
        else:
            raise ValueError(
                f"an SFT request's {key!r} is neither [B, S, ...] nor [B] with B, S = {n_rows}, {width}: "
                f"{tuple(value.shape)}"
            )
    rows = []
    for row in range(n_rows):
        documents = []
        cells = (mask[row] != 0).nonzero().squeeze(-1)
        row_positions = None if positions is None else positions[row, cells]
        starts = _document_starts(cells, row_positions, mask[row, cells])
        for begin, end in zip(starts, starts[1:] + [int(cells.numel())]):
            index = cells[begin:end]
            if row_positions is not None and not torch.equal(
                row_positions[begin:end],
                torch.arange(end - begin, dtype=row_positions.dtype, device=row_positions.device),
            ):
                raise ValueError(
                    f"an SFT document's position_ids must count 0, 1, ... from its first token; row {row}'s "
                    f"document at column {int(index[0])} has {row_positions[begin:end][:4].tolist()}..."
                )
            document = {key: value[row, index] for key, value in per_token.items()}
            document.update({key: value[row] for key, value in per_row.items()})
            document["labels"] = document["labels"].clone()
            document["labels"][0] = IGNORE_INDEX
            documents.append(document)
        rows.append(documents)
    return rows


def _stack_documents(documents: list[dict], pad_token_id: int) -> dict:
    """Right-padded ``[B, S]`` rows, one per document, with their ``attention_mask``."""
    width = max(int(document["input_ids"].numel()) for document in documents)
    batch: dict = {}
    for key in documents[0]:
        first = documents[0][key]
        if first.ndim == 0:
            batch[key] = torch.stack([document[key] for document in documents])
            continue
        fill = IGNORE_INDEX if key == "labels" else pad_token_id if key == "input_ids" else 0
        out = first.new_full((len(documents), width, *first.shape[1:]), fill)
        for row, document in enumerate(documents):
            out[row, : document[key].shape[0]] = document[key]
        batch[key] = out
    lengths = torch.tensor([int(document["input_ids"].numel()) for document in documents])
    batch["attention_mask"] = (torch.arange(width)[None, :] < lengths[:, None]).long()
    return batch


def _require_bounded_padding(documents: list[dict], microbatches: list[dict]) -> None:
    """Refuse a request whose documents, each padded to the longest, would outgrow it past both bounds."""
    width = max(int(document["input_ids"].numel()) for document in documents)
    padded = len(documents) * width
    arrived = sum(int(microbatch["input_ids"].numel()) for microbatch in microbatches)
    if padded > MAX_PADDED_GROWTH * arrived and padded > PADDED_CELLS_FLOOR:
        raise ValueError(
            f"an SFT request's {len(documents)} documents would travel as rows padded to its longest document, "
            f"{len(documents)} x {width} = {padded} cells, {padded / arrived:.1f}x the {arrived} it arrived as "
            f"(the limit is {MAX_PADDED_GROWTH}x past {PADDED_CELLS_FLOOR} cells); send fewer documents per request "
            "or keep the long documents in their own requests"
        )


def sft_batching_callback(request: dict) -> None:
    """Make an SFT request one ``[B, S]`` row per document, before it is sharded and its calls planned.

    A list of microbatches is concatenated: the planner, not the client's split, decides the model calls. A
    sample-packed row is cut where its ``position_ids`` restart (or its segment-id ``attention_mask`` changes), so
    packing keeps its documents apart; the target from one document's last token to the next document's first is
    dropped. Every row's first label is masked, which the unpacked model never predicts and a packed call would
    predict from the previous row. A document without targets adds nothing to the loss and is dropped, except that a
    row without targets keeps its first document, so every row with tokens keeps one: the request has at least as
    many rows as it arrived with, less its all-pad rows, which are dropped. ``meta["global_num_tokens"]`` becomes the
    request's target count, which may be 0.
    """
    if "batch" not in request and "kwargs" not in request:
        raise ValueError(
            "an SFT request runs on the Arctic Platform server, which plans its model calls, and needs its tensors "
            f"under 'batch' (with 'meta') or 'kwargs' (with 'context'); got keys {sorted(request)}"
        )
    _, batch, meta, _ = unpack_batch(request)
    meta = dict(meta)
    if meta.get("zorro_train_enable") is True:
        raise ValueError(
            "an SFT request runs only as planned calls, which zorro_train_enable turns off; got"
            " zorro_train_enable=True"
        )
    if meta.get("labels_are_shifted"):
        raise ValueError(
            "an SFT request's labels must follow the HuggingFace convention (labels[s] is the token at s), which "
            f"the server masks and shifts itself; got labels_are_shifted={meta['labels_are_shifted']!r}"
        )
    microbatches = batch if isinstance(batch, list) else [batch]
    if not microbatches or not all(isinstance(microbatch, dict) for microbatch in microbatches):
        raise ValueError(
            "an SFT request's batch must be a dict of [B, S] tensors or a non-empty list of them, got "
            f"{type(batch).__name__}"
            + (f" of {sorted({type(microbatch).__name__ for microbatch in batch})}" if isinstance(batch, list) else "")
        )
    keys = [_row_tensors(microbatch) for microbatch in microbatches]
    for index, microbatch_keys in enumerate(keys):
        if microbatch_keys != keys[0]:
            raise ValueError(
                f"an SFT request's microbatches carry different tensors: microbatch 0 has {keys[0]}, microbatch "
                f"{index} has {microbatch_keys}"
            )
    documents = []
    for microbatch in microbatches:
        for row in _request_documents(microbatch):
            trained = [document for document in row if bool((document["labels"] != IGNORE_INDEX).any())]
            documents.extend(trained or row[:1])
    if not documents:
        rows = sum(int(microbatch["input_ids"].shape[0]) for microbatch in microbatches)
        raise ValueError(f"an SFT request has no valid tokens in any of its {rows} rows")
    _require_bounded_padding(documents, microbatches)
    pad_token_id = int(meta.get("pad_token_id", 0) or 0)
    batch = _stack_documents(documents, pad_token_id)
    for key in ("sample_packing", "gas_microbatches"):
        meta.pop(key, None)
    meta["global_num_tokens"] = int((batch["labels"] != IGNORE_INDEX).sum())
    batch_key, meta_key = ("kwargs", "context") if "kwargs" in request else ("batch", "meta")
    request[batch_key], request[meta_key] = batch, meta


def _call_targets(context: dict) -> int:
    labels = _require_labels(context, "an SFT call")
    return int((labels != IGNORE_INDEX).sum())


def _request_target_count(context: dict) -> int:
    total = context.get("global_num_tokens")
    if total is None:
        raise ValueError(
            "an SFT call needs meta['global_num_tokens'], the request's target count that sft_batching_callback"
            " stamps before sharding; got meta keys"
            f" {sorted(key for key in context if not torch.is_tensor(context[key]))}"
        )
    return int(total)


def _validate_sft_call(context: dict, config: dict) -> None:
    """An SFT call needs ``dp_size`` and the request's target count, at least the call's own targets, and a packed
    one each row's first label masked, or the call trains across rows."""
    total = _request_target_count(context)
    _sft_dp_size(context.get("dp_size"), total)
    targets = _call_targets(context) if context.get("labels") is not None else 0
    if targets > total:
        raise ValueError(
            f"an SFT call has {targets} targets but its request's global_num_tokens is {total}; the "
            "request count must cover every call's targets"
        )
    cu_seqlens = context.get("cu_seqlens")
    if cu_seqlens is None:
        return
    labels = _require_labels(context, "an SFT call").reshape(-1)
    starts = cu_seqlens[:-1].to(labels.device, torch.long)
    starts = starts[starts < labels.numel()]
    unmasked = int((labels[starts] != IGNORE_INDEX).sum())
    if unmasked:
        raise ValueError(
            f"a packed SFT call has an unmasked label at the first token of {unmasked} of its {starts.numel()} rows, "
            "which would train one row on the previous row's last token; send SFT requests through "
            "sft_batching_callback"
        )


def _sft_dp_size(dp_size, global_num_tokens) -> int:
    from arctic_platform.rl.processors.functional import _resolve_dp_size

    if dp_size is None:
        raise ValueError(
            f"an SFT call with global_num_tokens={global_num_tokens} needs the request's dp_size, which the server "
            "stamps; without it the gradient would shrink by the data-parallel factor"
        )
    return _resolve_dp_size(dp_size, global_num_tokens)


def _sft_packed_reduction(microbatches, config: dict, loss_fn_name: str):
    """Scale each call's token mean by its share of the request's targets (``× dp_size``, which DP averaging
    undoes), so the gradient is the request's token mean. A request without targets scales every call to 0."""
    from arctic_platform.rl.processors.packed_reduction import PackedLossReduction

    targets = [_call_targets(microbatch) for microbatch in microbatches]
    total = _request_target_count(microbatches[0])
    dp_size = _sft_dp_size(microbatches[0].get("dp_size"), total)
    return PackedLossReduction(
        loss_scales=tuple(n * dp_size / total if total else 0.0 for n in targets),
        reporting_weights=tuple(float(n) for n in targets) if sum(targets) else (1.0,) * len(targets),
        loss_is_additive=False,
    )


def _sft_call_runner(forward: str):
    """An SFT loss's ``model_call_runner``: one planned call on the plain HF causal-LM surface, with ``forward``
    fixed by the loss rather than its name. An SFT call takes no positional model args and returns no per-token
    tensors, and ``execute_calls`` has already validated it."""

    def run(
        engine, args, batch, meta, processing, device, *, backward, return_tensors, validate_loss_callback, loss_object
    ) -> dict:
        return run_sft_pipeline(
            engine, batch, meta, processing, device, backward=backward, loss_object=loss_object, forward=forward
        )

    return run


_run_sft_call = _sft_call_runner("labels")
_run_sft_ce_call = _sft_call_runner("logits")


def _paired_loss_metrics(loss_sum: float, tokens: float) -> dict:
    """``loss.sum`` / ``loss.tokens`` pair → global token-mean via ``combine_metric_*``."""
    return {"loss.sum": float(loss_sum), "loss.tokens": float(tokens)}


@register_loss_fn(
    "sft",
    batching_callback=sft_batching_callback,
    validation_callback=_validate_sft_call,
    packed_loss_reduction=_sft_packed_reduction,
    model_call_runner=_run_sft_call,
)
@declare_loss_capabilities(REFUSES_ACTION_MASKS)
def sft_loss(
    model_outputs: dict,
    batch: dict,
    meta: dict,
    config: dict,
    device: str,
) -> tuple[torch.Tensor, dict]:
    """HF causal-LM CE loss (ArcticTraining SFT parity).

    Expected ``model_outputs``: ``loss`` — scalar from ``AutoModelForCausalLM``.
    Expected ``batch``: ``labels`` ``[B, S]`` with ``-100`` on ignored positions.

    Emits paired ``loss.sum`` / ``loss.tokens`` so ``combine_packed_metrics``
    (across model calls) and ``combine_metric_shards`` (across DP ranks)
    produce a global token-mean.
    """
    loss = model_outputs["loss"]
    if loss is None:
        raise ValueError("SFT loss is None — model returned no loss (check that labels are present and not all -100)")

    labels = _require_labels(batch, "sft loss")
    # HF CE targets are labels[:, 1:], ignore_index=-100.
    n_valid = int((labels[:, 1:] != -100).sum().item())
    if n_valid == 0:
        # HF CE is NaN when every target is ignore_index, unless run_sft_pipeline passed num_items_in_batch=1: then the
        # model's zero stays on the graph, so the call's backward enters the same collectives as its peers'.
        if bool(torch.isfinite(loss)):
            loss = loss * 0.0
        elif loss.requires_grad:
            raise ValueError(
                f"the model returned a loss of {float(loss.detach())} for a call without targets; a model trained "
                "with sft must honor num_items_in_batch, or a zero-target call's backward leaves its peers' "
                "collectives"
            )
        else:
            loss = torch.zeros_like(loss)
    # Reconstruct Σ CE from HF's token-mean so cross-rank aggregation stays exact.
    loss_sum = float(loss.detach().float().item()) * n_valid
    return loss, _paired_loss_metrics(loss_sum, n_valid)


# Loss fns that need raw logits (rather than HF's scalar ``outputs.loss``).
LOGIT_LOSS_FNS = {"sft_ce"}

SFT_LOSS_FNS = {"sft", "sft_ce"}


def refuse_action_masks(batch: dict, meta: dict) -> None:
    """Refuse vocabulary ``action_masks`` that constrain a position: :func:`run_sft_pipeline` does not apply them."""
    from arctic_platform.model.implementations.gpu.action_masks import constrains_any_row

    if constrains_any_row(batch.get("action_masks")) or constrains_any_row(meta.get("action_masks")):
        raise ValueError("run_sft_pipeline does not apply vocabulary action_masks, so the loss would ignore them")


@register_loss_fn(
    "sft_ce",
    batching_callback=sft_batching_callback,
    validation_callback=_validate_sft_call,
    model_call_runner=_run_sft_ce_call,
)
@declare_loss_capabilities(NORMALIZES_BY_REQUEST_TOKENS, REFUSES_ACTION_MASKS)
def sft_ce_loss(
    model_outputs: dict,
    batch: dict,
    meta: dict,
    config: dict,
    device: str,
) -> tuple[torch.Tensor, dict]:
    """Explicit CE from logits (fp32 upcast). Scaled via ``_scale_ce_sum`` / ``meta``."""
    logits = model_outputs.get("logits")
    if logits is None:
        raise ValueError("sft_ce requires logits — run_sft_pipeline must capture them for this loss_fn")

    labels = _require_labels(batch, "sft_ce loss").to(logits.device)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    vocab = shift_logits.size(-1)

    # Compute CE through the shared logprobs core rather than F.cross_entropy so
    # the full-logits ``none`` path is numerically identical to the ``compute`` /
    # ``memory`` hidden-state paths (which also go through this core). The two
    # kernels agree on the forward loss but their *backward* diverges at large
    # vocab (~1.5% on the lm-head grad), which otherwise desyncs the three modes'
    # training curves after the first step. Mirror sft_ce_sum_from_hidden's -100
    # masking: clamp ignored targets to a safe gather index, then zero them out.
    valid = shift_labels != -100
    safe_labels = shift_labels.clamp_min(0)
    flat_logits = shift_logits.reshape(-1, vocab).float()
    logprobs, _ = logprobs_entropy_from_flat_logits(flat_logits, safe_labels.reshape(-1), False)
    ce_sum = -(logprobs * valid.reshape(-1).to(logprobs.dtype)).sum()
    n_valid = int(valid.sum().item())

    loss = _scale_ce_sum(ce_sum, n_valid, meta)
    return loss, _paired_loss_metrics(float(ce_sum.detach().float().item()), n_valid)


def _scale_ce_sum(ce_sum: torch.Tensor, n_valid: int, meta: dict) -> torch.Tensor:
    """Token-mean CE. With ``meta["global_num_tokens"]``: ``ce_sum / T_global * dp_size``
    so DP all-reduce (which averages) reconstructs the global mean, and 0 for a request without targets; else
    per-shard."""
    global_tokens = meta.get("global_num_tokens")
    if global_tokens is None:
        return ce_sum / float(max(n_valid, 1))
    if n_valid > global_tokens:
        raise ValueError(
            f"an sft_ce call has {n_valid} targets but its request's global_num_tokens is {global_tokens}; the "
            "request count must cover every call's targets"
        )
    dp_size = _sft_dp_size(meta.get("dp_size"), global_tokens)
    return ce_sum / float(global_tokens) * dp_size if global_tokens else ce_sum * 0.0


def sft_ce_sum_from_hidden(
    model,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    *,
    mode: str,
    peak_mem_gib: float = 4.0,
) -> tuple[torch.Tensor, int]:
    """Summed causal-LM CE over valid targets, computed from the last hidden
    states without ever materializing the full ``[B, S, V]`` logits.

    Applies the next-token shift here: ``hidden[:, :-1]`` predicts
    ``labels[:, 1:]``. Ignored positions (``labels == -100``) are given a safe
    clamped index for the gather in the shared kernel, then zeroed out of the
    sum so their gradient contribution is exactly zero.

    Modes (reusing the shared primitives in ``common.utils.tiled_logits``):
      * ``compute`` -> :func:`chunked_logprobs_entropy_from_hidden`: manifests
        the full logits once, chunks the softmax follow-up under ``peak_mem_gib``.
      * ``memory``  -> :class:`TiledLogProbEntropy`: tiles the hidden states,
        projects per tile under ``no_grad``, replays in backward — the full
        logits are never manifested. Requires a DeepSpeed engine (tied lm-head /
        embedding grad bookkeeping).

    CE math runs in fp32 (``logits_compute_in_fp32``) for parity with the
    full-logits ``sft_ce_loss`` path. Returns ``(ce_sum, num_valid_tokens)``.
    """
    if mode not in ("compute", "memory"):
        raise ValueError(f"sft_ce_sum_from_hidden: mode must be 'compute' or 'memory', got {mode!r}")

    shift_hidden = hidden[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    valid = shift_labels != -100
    safe_labels = shift_labels.clamp_min(0)

    if mode == "compute":
        logprobs, _ = chunked_logprobs_entropy_from_hidden(
            model,
            shift_hidden,
            safe_labels,
            temperature=1.0,
            calculate_entropy=False,
            peak_mem_gib=peak_mem_gib,
            logits_compute_in_fp32=True,
        )
    else:  # memory
        flat_hidden = shift_hidden.reshape(-1, shift_hidden.shape[-1])
        flat_labels = safe_labels.reshape(-1)
        num_rows = flat_hidden.shape[0]
        chunk_rows = logits_chunk_rows(model.config.vocab_size, peak_mem_gib)
        num_shards = max(1, -(num_rows // -chunk_rows))  # ceil division
        head_weight = getattr(getattr(model, "lm_head", None), "weight", None)
        if hasattr(head_weight, "ds_id") and torch.distributed.is_available() and torch.distributed.is_initialized():
            # ZeRO-3 gathers the lm_head once per tile, and planned calls differ in length across ranks.
            shard_count = torch.tensor(num_shards, dtype=torch.int64, device=flat_hidden.device)
            torch.distributed.all_reduce(shard_count, op=torch.distributed.ReduceOp.MAX)
            num_shards = int(shard_count.item())
        # TiledLogProbEntropy runs exactly num_shards tiles; torch.chunk returns fewer for an uneven split.
        padded_rows = max(num_shards, -(num_rows // -num_shards) * num_shards)
        if padded_rows != num_rows:
            flat_hidden = torch.cat(
                (flat_hidden, flat_hidden.new_zeros(padded_rows - num_rows, flat_hidden.shape[-1]))
            )
            flat_labels = torch.cat((flat_labels, flat_labels.new_zeros(padded_rows - num_rows)))
        # Bind fp32 CE so it flows through the (replayed) tiled forward, matching the compute/none paths.
        # DeepSpeed must see exactly one lm_head.weight reduction after every tiled shard has accumulated.
        tiled_fn = partial(tiled_logprobs_entropy_from_hidden, logits_compute_in_fp32=True)
        compute_params, defer_compute_params_to_outer_graph = deepspeed_lm_head_compute_params(model)
        logprobs, _ = TiledLogProbEntropy.apply(
            tiled_fn,
            model,
            flat_hidden,
            flat_labels,
            1.0,  # temperature
            False,  # calculate_entropy
            num_shards,
            compute_params,
            defer_compute_params_to_outer_graph,
        )
        logprobs = logprobs[:num_rows].view(*safe_labels.shape)

    ce_sum = -(logprobs * valid.to(logprobs.dtype)).sum()
    n_valid = int(valid.sum().item())
    return ce_sum, n_valid


def _batch_is_packed(batch: dict, meta: dict) -> bool:
    """True when a direct caller's batch carries Axolotl-style sample packing.

    HF FA2 derives varlen ``cu_seqlens`` from ``position_ids`` that reset to 0
    at each packed-document boundary (``_is_packed_sequence``). Prefer an
    explicit ``meta['sample_packing']`` flag; fall back to detecting a reset
    inside ``position_ids``. A planned call carries ``cu_seqlens`` instead, and
    the batching callback drops the flag.
    """
    if meta.get("sample_packing"):
        return True
    pos = batch.get("position_ids")
    if pos is None or not torch.is_tensor(pos) or pos.numel() < 2:
        return False
    # A reset to 0 after the first token marks a pack boundary.
    flat = pos.reshape(-1)
    return bool(((flat[1:] == 0) & (flat[:-1] != 0)).any().item())


def _build_sft_model_kwargs(batch: dict, meta: dict, labels: torch.Tensor, need_logits: bool) -> dict[str, Any]:
    """Build HF causal-LM kwargs, honoring packed vs dense batches.

    Packed (a planned call, with ``cu_seqlens`` from its layout, or a direct
    caller's sample-packed batch, whose ``position_ids`` mark its documents):
      * Pass ``position_ids``.
      * Omit a synthetic/all-ones ``attention_mask`` — HF casts segment-id
        masks to bool anyway and uses ``position_ids`` for boundaries.

    Dense (unpacked):
      * Pass ``attention_mask`` when present (skip pad in attention scores;
        still rectangular compute unless a future unpad path is added).
    """
    model_kwargs: dict[str, Any] = {
        "input_ids": batch["input_ids"],
        "use_cache": False,
    }
    packed = "cu_seqlens" in meta or _batch_is_packed(batch, meta)
    if "position_ids" in batch and batch["position_ids"] is not None:
        model_kwargs["position_ids"] = batch["position_ids"]
    if not packed and "attention_mask" in batch and batch["attention_mask"] is not None:
        model_kwargs["attention_mask"] = batch["attention_mask"]
    elif packed and "attention_mask" in batch and batch["attention_mask"] is not None:
        # Optional: forward a real mask when the client kept one (e.g. segment
        # ids or bool pad). HF FA2 will bool-cast it; boundaries still come
        # from position_ids. Skipping an all-ones mask avoids dense leakage
        # if a buggy client synthesized one — detect via all-ones check.
        attn = batch["attention_mask"]
        if not bool(torch.all(attn != 0).item()):
            model_kwargs["attention_mask"] = attn
    if not need_logits:
        model_kwargs["labels"] = labels
    return model_kwargs


def _refuse_media(batch: dict) -> None:
    """Refuse a batch with media leaves: this pipeline gives the model text inputs only."""
    from arctic_platform.common.packing import MEDIA_BYTES_KEYS
    from arctic_platform.common.packing import MediaBatchError
    from arctic_platform.common.packing import registered_media_keys

    media_keys = registered_media_keys() | set(MEDIA_BYTES_KEYS.values())
    keys = sorted(key for key in batch if key in media_keys and batch[key] is not None)
    if keys:
        raise MediaBatchError(
            f"run_sft_pipeline gives the model text inputs only, so media leaves {keys} would be dropped and their"
            " placeholder tokens trained as text"
        )


@maybe_cleanup_router_replay_on_failure(runtime=True)
def run_sft_pipeline(
    engine,
    batch: dict,
    meta: dict,
    processing: dict,
    device: str,
    *,
    backward: bool | str = True,
    loss_object: Any = None,
    forward: str | None = None,
) -> dict:
    """Forward (+ optional loss/backward) for one SFT model call.

    ``forward`` is ``"labels"`` (labels into the model, as ``sft``) or ``"logits"`` (as ``sft_ce``); a direct
    caller may omit it to pick by ``processing["loss_fn"]``. With labels, or with full logits
    (``logits_optimization`` ``none``), the loss is ``loss_object``'s when given, else the one registered under
    ``processing["loss_fn"]``. With ``logits_optimization`` ``compute`` / ``memory``, this function computes the CE
    from hidden states itself and calls no loss, so it refuses a ``loss_object`` other than ``sft_ce``'s own.

    ``execute_calls`` passes a packed call (``cu_seqlens`` on ``meta``): ``input_ids``, ``labels`` and per-row
    ``position_ids`` as ``[1, T]``, no ``attention_mask``, so HF FA2 / SDPA keep each row apart. A dense ``[B, S]``
    batch passes ``attention_mask`` instead; only a direct caller sends one, since planned calls are always packed.
    No GRPO packing/unpad pipeline — SFT stays on the plain HF causal-LM surface. ``backward="loss_only"`` returns
    the loss tensor as ``"loss_tensor"`` for the caller's scaled backward.
    A batch with media leaves is refused (``MediaBatchError``): the model gets text inputs only.
    """
    from arctic_platform import sft_profile

    _refuse_media(batch)
    see_memory_usage("run_sft_pipeline start", force=True)
    loss_fn_name = processing.get("loss_fn", "sft")
    config = processing.get("config", {}) or {}
    if forward is None:
        forward = "logits" if loss_fn_name in LOGIT_LOSS_FNS else "labels"
    if forward not in ("labels", "logits"):
        raise ValueError(f"run_sft_pipeline's forward must be 'labels' or 'logits', got {forward!r}")

    # sft_ce can trade the full [B, S, V] logits for a hidden-state CE that runs
    # in token chunks (``compute``) or tiles that never manifest the full logits
    # (``memory``). ``none`` keeps the classic full-logits path (``sft_ce_loss``).
    logits_opt = str(config.get("logits_optimization", "none") or "none")
    if logits_opt not in SFT_CE_LOGITS_OPTIMIZATIONS:
        raise ValueError(
            f"logits_optimization must be one of {sorted(SFT_CE_LOGITS_OPTIMIZATIONS)}, got {logits_opt!r}"
        )
    peak_mem_gib = float(config.get("logits_optimization_peak_mem_size_in_gib", 4) or 4)
    hidden_ce = forward == "logits" and logits_opt in ("compute", "memory")
    if hidden_ce and loss_object is not None and not loss_object.is_legacy_adapter_for(sft_ce_loss):
        raise ValueError(
            f"logits_optimization={logits_opt!r} computes sft_ce's CE from hidden states and would skip "
            f"{type(loss_object).__name__}.loss; use logits_optimization 'none' with this loss"
        )

    # ``need_logits`` = keep the full logits tensor for the loss (only the classic
    # sft_ce path). ``omit_labels`` also drops HF's own CE when we compute it.
    need_logits = forward == "logits" and not hidden_ce
    omit_labels = need_logits or hidden_ce

    refuse_action_masks(batch, meta)
    labels = _require_labels(batch, "run_sft_pipeline (SFT wire batch)")
    model_kwargs = _build_sft_model_kwargs(batch, meta, labels, omit_labels)
    if hidden_ce:
        # Request last-layer hidden states (post-final-norm) and keep only the
        # last token's logits so HF doesn't project the whole sequence to vocab.
        model_kwargs["output_hidden_states"] = True
        model_kwargs["logits_to_keep"] = 1
    if "labels" in model_kwargs and not bool((labels[:, 1:] != IGNORE_INDEX).any()):
        # The model's token-mean CE is 0/0 without targets; dividing by 1 keeps its zero on the graph.
        model_kwargs["num_items_in_batch"] = 1
    packed = "cu_seqlens" in meta or _batch_is_packed(batch, meta)
    pr0(
        f"run_sft_pipeline: {model_kwargs['input_ids'].shape=} {backward=} "
        f"{loss_fn_name=} {forward=} {packed=} {logits_opt=} keys={sorted(model_kwargs)}"
    )

    def _cuda_sync() -> None:
        if sft_profile.enabled() and torch.cuda.is_available():
            torch.cuda.synchronize()

    _cuda_sync()
    maybe_begin_router_replay_call(engine, model_kwargs, backward=backward)
    with sft_profile.timed("fwd"):
        if backward is False:
            engine.eval()
            with torch.no_grad():
                outputs = engine(**model_kwargs)
        else:
            engine.train()
            outputs = engine(**model_kwargs)
        _cuda_sync()

    if hidden_ce:
        # Tiled / chunked CE straight from hidden states — the full logits are
        # never materialized (memory) or never fully softmaxed at once (compute).
        hf_model = getattr(engine, "module", engine)
        hidden = outputs.hidden_states[-1]
        with sft_profile.timed("loss"):
            ce_sum, n_valid = sft_ce_sum_from_hidden(
                hf_model, hidden, labels.to(hidden.device), mode=logits_opt, peak_mem_gib=peak_mem_gib
            )
            loss = _scale_ce_sum(ce_sum, n_valid, meta)
        metrics = _paired_loss_metrics(float(ce_sum.detach().float().item()), n_valid)
    else:
        model_outputs: dict[str, Any] = {}
        if hasattr(outputs, "loss") and outputs.loss is not None:
            model_outputs["loss"] = outputs.loss
        if need_logits:
            # Consumed locally by the loss_fn only; never placed on the wire response.
            model_outputs["logits"] = outputs.logits

        fn = loss_object.loss if loss_object is not None else _resolve_fn(LOSS_FNS, loss_fn_name)
        loss, metrics = fn(model_outputs, batch, meta, config, device)

    if backward is True:
        # Match the GRPO GRAD-FIX: loss is already a mean, do not let DeepSpeed
        # divide by gas again.
        _cuda_sync()
        with sft_profile.timed("bwd"):
            engine.backward(loss, scale_wrt_gas=False)
            _cuda_sync()
        maybe_complete_router_replay_call(engine)

    result = {
        "avg_loss": loss.detach().cpu().item(),
        "metrics": detensorize(metrics),
        "batch": {},
    }
    if backward == "loss_only":
        result["loss_tensor"] = loss
    see_memory_usage("run_sft_pipeline end", force=True)
    return result
