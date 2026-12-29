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

"""Composable processing pipeline for RL training forward passes.

Processors are registered by name into two phase-specific registries
and looked up at runtime from the ``processing`` dict embedded in each batch.

Phases
------
- **Post-forward** ``(model_outputs, batch, meta, device) -> dict``
  Return a dict of *new* keys to add to model_outputs (e.g. logprobs from logits).
  Do NOT return the full model_outputs — only what the processor computed.
  This keeps the wire response compact (no raw logits sent over HTTP).
- **Loss function** ``(model_outputs, batch, meta, config, device) -> (loss, metrics)``
  Compute a scalar loss and an arbitrary metrics dict.

Batch layout
------------
When the processing pipeline is active the batch dict should contain::

    {
        "args": (),
        "batch": { ... },      # passed to model.forward()
        "meta": { ... },     # extra data for post-processors / loss
        "processing": {
            "post": ["name1", "name2"],
            "loss_fn": "name",
            "config": { ... },
        },
    }

To add a new processor, decorate a function with ``@register_post_processor``
or ``@register_loss_fn``.  The name you pass becomes the string that clients
use in the ``processing`` dict.  Alternatively, pass a full dotted-path string
(e.g. ``"mypackage.module.my_loss_fn"``) -- the registry will import it on
first use.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

import torch
import torch.nn.functional as F

# Shared registries live in arctic_platform.common.registry (used by RL + SFT).
from arctic_platform.common.registry import LOSS_FNS  # noqa: F401  # re-exported
from arctic_platform.common.registry import POST_PROCESSORS
from arctic_platform.common.registry import _resolve_fn
from arctic_platform.common.registry import register_loss_fn  # noqa: F401  # re-exported
from arctic_platform.common.registry import register_post_processor
from arctic_platform.common.utils.batch import BATCH_DIM_CONTEXT_KEYS
from arctic_platform.common.utils.batch import META_FWD_SCALAR_KEYS
from arctic_platform.common.utils.batch import _reject_meta_fwd_scalars_on_batch
from arctic_platform.common.utils.tiled_logits import logprobs_entropy_from_flat_logits
from arctic_platform.debug.training import maybe_begin_router_replay_call
from arctic_platform.debug.training import maybe_cleanup_router_replay_on_failure
from arctic_platform.debug.training import maybe_complete_router_replay_call
from arctic_platform.rl.utils.batch import detensorize
from arctic_platform.rl.utils.batch import log_dp_shard_tokens
from arctic_platform.rl.utils.debug import ProfilerContext
from arctic_platform.rl.utils.debug import pr0
from arctic_platform.rl.utils.debug import see_memory_usage

from .base_loss import REQUIRES_PADDED_ROWS
from .base_loss import BaseLoss
from .base_loss import resolve_loss
from .media import check_prepacked_media
from .media import has_media
from .media import microbatch_media_kwargs
from .media import split_engine_media
from .media import split_packing_input
from .media import unpadded_media_kwargs
from .microbatch import DEFAULT_MAX_TOKENS_PER_MB
from .packed_reduction import apply_packed_loss_reduction
from .packed_reduction import combine_packed_losses
from .packed_reduction import combine_packed_metrics
from .packed_reduction import metric_is_summed  # noqa: F401  # re-exported
from .packed_reduction import resolve_packed_loss_reduction
from .packing import packed_row_boundaries

try:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

    FLASH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = True
except ImportError:
    FLASH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = False

# Model-forward keys only. Loss tensors live in batch/meta and must not reach engine().
# Posts and losses still receive the full batch/meta dicts.
# mm_token_type_ids is read to build position_ids, not forwarded to the engine.
_ENGINE_FWD_KEYS = frozenset(
    {
        "input_ids",
        "position_ids",
        "attention_mask",
        "use_cache",
        "labels",
        "inputs_embeds",
        "past_key_values",
        "logits_to_keep",
        "action_masks",
        "routed_experts",
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
        # An SP window of a spec whose items may cross windows (Inkling 2): how many of its first item's tokens sit
        # before the window (``window_offset_key``). Without it the model takes the item's rows from its first.
        "image_window_token_offset",
        "video_window_token_offset",
        "dss_compute_logprobs",
        # Packed/varlen flash-attn aliases (``cu_seqlens`` itself stays blocked).
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        # Packed-row ids: without them a hybrid model's GatedDeltaNet convolution runs across packed rows.
        "seq_idx",
    }
)
# Blocked even if listed in ``fwd_meta_keys``. ``labels`` stays on the allowlist
# because the model may consume it. ``cu_seqlens`` cannot be re-enabled this way;
# varlen forwards use the packed ``cu_seq_lens_q`` / ``cu_seq_lens_k`` aliases.
_ENGINE_FWD_BLOCKED_KEYS = (
    BATCH_DIM_CONTEXT_KEYS
    | {
        "actor_config",
        "dp_size",
        "batch_num_tokens",
        "global_batch_size",
        "fwd_meta_keys",
        "pad_token_id",
        "max_prompt_len",
        "cu_seqlens",
        "sequence_offsets",
        "response_lens",
        "prompts",
        "processing",
    }
) - _ENGINE_FWD_KEYS


def _fwd_meta_key_missing_from_batch(key: str, batch: dict, meta: dict) -> bool:
    """True when ``fwd_meta_keys`` names a model input that is not on ``batch``.

    ``temperature`` and ``calculate_entropy`` are forwarded from ``meta`` by
    ``_engine_forward_kwargs``, so naming them here is not a drop.
    """
    return key not in _ENGINE_FWD_BLOCKED_KEYS and key not in META_FWD_SCALAR_KEYS and key in meta and key not in batch


def _as_temperature_scalar(value) -> float:
    """One finite real temperature. Rejects bools and per-token tensors."""
    if isinstance(value, bool):
        raise ValueError("meta['temperature'] must be a real scalar, not bool")
    if torch.is_tensor(value):
        if value.dtype == torch.bool or torch.is_complex(value) or value.numel() != 1:
            raise ValueError(
                "meta['temperature'] must be one scalar; got "
                f"dtype {value.dtype} shape {tuple(value.shape)}. "
                "Per-token temperature is not supported at the batch/meta boundary"
            )
        number = float(value.detach().to(dtype=torch.float64).reshape(()).item())
    elif isinstance(value, Real):
        number = float(value)
    else:
        raise ValueError(f"meta['temperature'] must be one scalar; got {type(value).__name__}")
    if not math.isfinite(number):
        raise ValueError("meta['temperature'] must be finite")
    return number


def _as_entropy_flag(value) -> bool:
    """``calculate_entropy`` is a bool. A 1-element 0/1 tensor is accepted."""
    if isinstance(value, bool):
        return value
    if torch.is_tensor(value) and value.numel() == 1 and (value.dtype == torch.bool or not value.is_floating_point()):
        item = value.detach().reshape(()).item()
        if item in (0, 1, False, True):
            return bool(item)
    raise ValueError(f"meta['calculate_entropy'] must be a bool; got {type(value).__name__}")


def _normalize_meta_fwd_scalars(batch: dict, meta: dict) -> dict:
    """Reject forward scalars on ``batch`` and store one Python value on ``meta``."""
    _reject_meta_fwd_scalars_on_batch(batch, "run_pipeline")
    meta = dict(meta)
    if "temperature" in meta:
        if meta["temperature"] is None:
            del meta["temperature"]
        else:
            meta["temperature"] = _as_temperature_scalar(meta["temperature"])
    if "calculate_entropy" in meta:
        if meta["calculate_entropy"] is None:
            del meta["calculate_entropy"]
        else:
            meta["calculate_entropy"] = _as_entropy_flag(meta["calculate_entropy"])
    return meta


def _engine_forward_kwargs(batch: dict, meta: dict) -> dict:
    """Return allowlisted model inputs from ``batch``, plus the two meta scalars.

    ``meta['fwd_meta_keys']`` cannot add engine kwargs. A general fallback over
    every allowlisted key would forward an unsharded per-token tensor that
    ``meta`` replicated to every rank. Only ``META_FWD_SCALAR_KEYS`` are read
    from ``meta``, and ``run_pipeline`` has already required each to be one value.
    """
    extra = meta.get("fwd_meta_keys")
    if extra is None:
        extra = ()
    elif isinstance(extra, str):
        extra = (extra,)
    dropped = [key for key in extra if _fwd_meta_key_missing_from_batch(key, batch, meta)]
    if dropped:
        raise ValueError(
            f"fwd_meta_keys {dropped!r} are present on meta but not on batch; engine kwargs are batch-only"
        )
    kwargs = {key: batch[key] for key in _ENGINE_FWD_KEYS if key in batch}
    kwargs.update({key: meta[key] for key in META_FWD_SCALAR_KEYS if key in meta})
    return kwargs


_LOAD_CHUNKED_HEAD = (
    "load the model with the chunked LM head, set in the job's ds_worker_config: fused_lm_head_token_chunk_size with "
    "fused_lm_head_vocab_chunk_size for a dense model, or model_options.lm_head.token_chunk_size with "
    "model_options.lm_head.cross_entropy=False for an expert-parallel MoE model"
)
_MASKS_ON_META = (
    "action_masks are a model input: send them next to input_ids (kwargs), not on meta/context, so they reach the "
    "model and are split with their rows"
)


def check_request_action_masks(
    request: dict, *, loss_object: object | None, applies_action_masks: bool, sequence_parallel: bool = False
) -> None:
    """Refuse a request's vocabulary ``action_masks`` before the server splits it across workers.

    Each worker call sees only its rank's microbatch, so a refusal there can come after another rank or an earlier
    microbatch has run its forward and backward, and a list of the wrong length is cut onto the wrong rows. For
    direct ``run_pipeline`` callers the worker repeats the placement, flag, labels, row-count, ``seq_len`` and
    ``vocab_size`` checks, and the head refuses a rejected label; a loss that refuses masks does so only when it
    runs, after the forward, so this check asks the loss up front.

    A request whose masks constrain no position has them removed, so no worker or loss sees them; a masked request
    keeps every microbatch's list. A ``loss_object`` with the ``REFUSES_ACTION_MASKS`` capability refuses them, as
    the SFT losses do; ``applies_action_masks`` says the job's model has a chunked LM head, the only head that
    applies them. ``sequence_parallel`` says the job runs sequence-parallel (``sp_size > 1``), whose token-partitioned
    route does not take them.
    """
    from arctic_platform.common.utils.batch import unpack_batch
    from arctic_platform.model.implementations.gpu.action_masks import normalized_masks_constrain
    from arctic_platform.rl.processors.base_loss import REFUSES_ACTION_MASKS

    # Normalize every mask once, here: plain Python lists, so the checks below, the split, and each worker's packing
    # read tensor contents into Python once per row on the server, not several times per row. Checks run on staged
    # copies of the bags, and the request itself is rewritten only once they pass, so a refusal leaves it untouched.
    staged_request = dict(request)
    bags = []
    for name in ("kwargs", "batch", "context", "meta"):
        if name not in request:
            continue
        value = request[name]
        staged = []
        for bag in value if isinstance(value, list) else [value]:
            if isinstance(bag, dict) and "action_masks" in bag:
                copy = dict(bag)
                _normalize_bag_action_masks(copy)
                bags.append((name, bag, copy, normalized_masks_constrain(copy["action_masks"])))
                bag = copy
            staged.append(bag)
        staged_request[name] = staged if isinstance(value, list) else staged[0]
    if not any(constrains for _, _, _, constrains in bags):
        for _, bag, _, _ in bags:
            bag.pop("action_masks", None)
        return
    if not any(constrains for name, _, _, constrains in bags if name in ("kwargs", "batch")):
        raise ValueError(_MASKS_ON_META)
    if loss_object is not None and loss_object.has_capability(REFUSES_ACTION_MASKS):
        raise ValueError(f"{loss_object.name} does not support vocabulary action_masks")
    if sequence_parallel:
        raise ValueError(
            "vocabulary action_masks are not supported with sequence parallelism (sp_size > 1): its token-partitioned "
            "route does not apply them"
        )
    if not applies_action_masks:
        raise ValueError(
            "the job's model has no chunked LM head, so nothing would apply the vocabulary action_masks; "
            f"{_LOAD_CHUNKED_HEAD}"
        )
    _, batch, meta, _ = unpack_batch(staged_request)
    for part in batch if isinstance(batch, list) else [batch]:
        part = dict(part)
        # Unconstrained microbatches too: each call of a masked request runs the chunked head.
        _check_action_masks(part, meta, pack=False, masked_request=True)
        masks = part.get("action_masks")
        if isinstance(masks, list) and "attention_mask" in part:
            _check_row_action_masks(masks, torch.as_tensor(part["attention_mask"]).bool(), labels=part.get("labels"))
    for _, bag, staged_bag, _ in bags:
        bag["action_masks"] = staged_bag["action_masks"]


def _normalize_bag_action_masks(bag: dict) -> None:
    """Replace a bag's ``action_masks`` with their normalized form, in place; the one place masks are normalized."""
    from arctic_platform.model.implementations.gpu.action_masks import normalize_row_action_masks

    if bag.get("action_masks") is not None:
        bag["action_masks"] = normalize_row_action_masks(bag["action_masks"])


def _check_action_masks(batch: dict, meta: dict, *, pack: bool, masked_request: bool = False) -> None:
    """Refuse vocabulary ``action_masks`` that the forward would drop or misplace.

    Only the chunked LM head applies them, when ``dss_compute_logprobs`` asks it for log-probs of the ``labels``;
    :func:`run_pipeline` refuses a forward that returns none. The flag is the request's, so every call of a masked
    request runs the same head: ``masked_request`` says another call of this request carries constraints, so this
    call needs the flag and labels even when its own rows are all unconstrained. A padded batch carries the masks
    as the request's row-aligned list, which the unpadded path packs into its call (:func:`_pack_row_action_masks`);
    an already packed call carries one mapping over its tokens. Masks that constrain no position are dropped from
    ``batch``. Masks on ``meta`` alone would reach the loss but not the model.

    ``batch`` and ``meta`` hold normalized masks (:func:`_normalize_bag_action_masks`).
    """
    from arctic_platform.model.implementations.gpu.action_masks import normalized_masks_constrain

    masks = batch.get("action_masks")
    constrains = normalized_masks_constrain(masks)
    if not constrains:
        if normalized_masks_constrain(meta.get("action_masks")):
            raise ValueError(_MASKS_ON_META)
        batch.pop("action_masks", None)
        if not masked_request:
            return
    if not batch.get("dss_compute_logprobs"):
        raise ValueError(
            "vocabulary action_masks are applied only by the chunked LM head; send dss_compute_logprobs=True on "
            f"every microbatch of the request, and {_LOAD_CHUNKED_HEAD}"
        )
    if batch.get("labels") is None:
        raise ValueError(
            "vocabulary action_masks need labels on every microbatch of the request: the chunked LM head scores "
            "each next-token label"
        )
    if not constrains:
        return
    if meta.get("zorro_train_enable", False):
        raise ValueError("vocabulary action_masks are not supported with zorro_train_enable")
    if "cu_seqlens" in meta:
        if not isinstance(masks, Mapping):
            raise ValueError(
                "an already packed call (cu_seqlens on meta) needs action_masks as one mapping over its tokens, "
                f"not a {type(masks).__name__}"
            )
    elif pack:
        raise ValueError("run_pipeline(pack=True) does not split action_masks by microbatch; use pack=False")
    elif not isinstance(masks, list):
        raise ValueError(f"action_masks must be a row-aligned list on a padded batch, got {type(masks).__name__}")


def _check_row_action_masks(
    row_masks: list, attention_mask_2d_bool: torch.Tensor, *, labels: object | None = None
) -> list[int]:
    """Refuse a row-aligned ``action_masks`` list that does not match the batch's rows; return their valid lengths.

    ``row_masks`` holds normalized masks (:func:`_normalize_bag_action_masks`). A row's mask indexes the row's
    unpadded sequence, so its ``seq_len`` is the row's valid-token count. Given the batch's ``labels``, also refuse a
    label its mask rejects, which the chunked LM head refuses mid-forward.
    """
    lengths = [int(length) for length in attention_mask_2d_bool.sum(dim=-1).tolist()]
    if labels is not None:
        labels = torch.as_tensor(labels)
        # The head flattens labels to the hidden states' [B, S], so a [B, S, 1] label tensor is scored as [B, S].
        if labels.numel() != attention_mask_2d_bool.numel():
            raise ValueError(
                f"labels of shape {tuple(labels.shape)} do not cover the batch's "
                f"{tuple(attention_mask_2d_bool.shape)} positions, so the chunked LM head cannot score them"
            )
        labels = labels.reshape(attention_mask_2d_bool.shape)
    if len(row_masks) != len(lengths):
        raise ValueError(f"action_masks has {len(row_masks)} entries for {len(lengths)} rows")
    vocab_sizes = set()
    for row, (normalized, length) in enumerate(zip(row_masks, lengths, strict=True)):
        if normalized is None:
            continue
        if normalized["seq_len"] != length:
            raise ValueError(
                f"action_masks[{row}] has seq_len {normalized['seq_len']} for a row of {length} valid tokens; "
                "positions index the row's unpadded sequence"
            )
        vocab_sizes.add(normalized["vocab_size"])
        if labels is not None:
            _check_row_action_mask_labels(row, normalized, labels[row][attention_mask_2d_bool[row]])
    if len(vocab_sizes) > 1:
        raise ValueError(f"action_masks rows disagree on vocab_size: {sorted(vocab_sizes)}")
    return lengths


def _check_row_action_mask_labels(row: int, masks: dict, row_labels: torch.Tensor) -> None:
    """Refuse a label that row ``row``'s mask rejects; position ``p`` constrains the label scored at ``p - 1``."""
    labels = row_labels.tolist()
    offsets = masks["set_offsets"]
    token_sets: dict[int, set[int]] = {}
    for position, set_index in zip(masks["positions"], masks["set_indices"], strict=True):
        if position == 0 or labels[position - 1] == -100:
            continue
        if set_index not in token_sets:
            token_sets[set_index] = set(masks["token_ids"][offsets[set_index] : offsets[set_index + 1]])
        label = labels[position - 1]
        # The head also rejects, at a constrained position, every token at or past the mask's vocab_size.
        if label >= masks["vocab_size"] or (label in token_sets[set_index]) != masks["set_modes_allow"][set_index]:
            raise ValueError(f"action_masks[{row}] rejects label {label} at position {position}")


def _pack_row_action_masks(row_masks: list, attention_mask_2d_bool: torch.Tensor) -> dict | None:
    """One mask over the unpadded ``[1, T]`` call, from the request's row-aligned list of normalized masks.

    A row's positions index its own valid tokens, which unpadding lays out back to back in row order. A row's
    position 0 has no source logit in that row and is dropped, as the head drops it on an unpacked row.
    """
    from arctic_platform.model.implementations.gpu.action_masks import pack_window_row_action_masks

    lengths = _check_row_action_masks(row_masks, attention_mask_2d_bool)
    return pack_window_row_action_masks(row_masks, [torch.arange(length) for length in lengths], normalized=True)


def _require_loss_fn(processing: dict, *, backward: bool | str) -> str | None:
    """Require an explicit loss name whenever this call will compute a loss."""
    if "loss_fn" not in processing:
        if backward is False:
            return None
        raise ValueError("processing requires 'loss_fn' when backward is not False")
    loss_fn_name = processing["loss_fn"]
    if loss_fn_name is None and backward is not False:
        raise ValueError("processing['loss_fn'] is None but backward is not False")
    return loss_fn_name


def _engine_rank(engine) -> Any:
    return getattr(engine, "global_rank", 0)


def _row_boundary_kwargs(engine, cu_seqlens: torch.Tensor, device) -> dict:
    """``packed_row_boundaries`` of a call of more than one row, for a model that reads them; else nothing.

    A model whose layers carry state along the sequence (qwen4_exp's GatedDeltaNet) needs them to keep its packed
    rows apart, and says so with ``_takes_packed_row_boundaries``; another model may not take them.
    """
    if int(cu_seqlens.numel()) <= 2:
        return {}
    if not getattr(getattr(engine, "module", engine), "_takes_packed_row_boundaries", False):
        return {}
    return packed_row_boundaries(cu_seqlens, device)


# PROFILER_TYPE = "c"
# PROFILER_TYPE = "torch"
PROFILER_TYPE = "none"


ENABLE_TIMERS = False
if ENABLE_TIMERS:
    from arctic_platform.rl.utils.debug import SynchronizedWallClockTimerSimple

    timers = SynchronizedWallClockTimerSimple(wall_clock_breakdown=True)
else:
    from arctic_platform.rl.utils.debug import SynchronizedWallClockTimerSimpleDummy

    timers = SynchronizedWallClockTimerSimpleDummy(wall_clock_breakdown=True)


def padded_tensor_2d_to_unpadded_tensor_1d(tensor_2d, attention_mask_2d_bool):
    pr0(f"{tensor_2d.shape=}")
    pr0(f"{attention_mask_2d_bool.shape=}")
    return tensor_2d[attention_mask_2d_bool].unsqueeze(0)


def padded_tensor_2d_dict_to_unpadded_tensor_1d_dict(tensor_dict, attention_mask_2d_bool):
    for key, value in tensor_dict.items():
        if torch.is_tensor(value) and value.ndim >= 2 and value.shape[:2] == attention_mask_2d_bool.shape:
            new_value = padded_tensor_2d_to_unpadded_tensor_1d(value, attention_mask_2d_bool)
            pr0(f"padded->unpadded {key=} {value.shape=} -> {new_value.shape=} {value.sum()=} -> {new_value.sum()=}")
            # pr0(f"2d->1d: {value=}")
            # pr0(f"2d->1d: {new_value=}")

            tensor_dict[key] = new_value

        # else:
        #     pr0(f"2d->1d {key=} skipped")

    return tensor_dict


def unpadded_tensor_1d_to_padded_tensor_2d(tensor_1d, attention_mask_2d_bool, pad_value):
    num_tokens = int(attention_mask_2d_bool.sum().item())
    if tensor_1d.ndim >= 2 and tensor_1d.shape[:2] == (1, num_tokens):
        token_values = tensor_1d.squeeze(0)
    elif tensor_1d.ndim >= 1 and tensor_1d.shape[0] == num_tokens:
        token_values = tensor_1d
    else:
        raise ValueError(f"{tensor_1d.shape=} does not carry {num_tokens} unpadded token values")

    tensor_2d = torch.full(
        (*attention_mask_2d_bool.shape, *token_values.shape[1:]),
        fill_value=pad_value,
        dtype=tensor_1d.dtype,
        device=tensor_1d.device,
    )
    tensor_2d[attention_mask_2d_bool] = token_values
    return tensor_2d


def unpadded_tensor_1d_dict_to_padded_tensor_2d_dict(tensor_dict, attention_mask_2d_bool, pad_value):
    for key, value in tensor_dict.items():
        if torch.is_tensor(value):
            pr0(f"1d->2d {key=} {value.shape=}")
            tensor_dict[key] = unpadded_tensor_1d_to_padded_tensor_2d(value, attention_mask_2d_bool, pad_value)
    return tensor_dict


def padded_tensor_2d_full_to_unpadded_tensor_1d_response(tensor_2d, attention_mask_2d_bool, max_prompt_len):
    pr0(f"{tensor_2d.shape=}")
    pr0(f"{attention_mask_2d_bool.shape=}")

    tensor_2d_response = tensor_2d[:, max_prompt_len:]
    attention_mask_2d_bool_response = attention_mask_2d_bool[:, max_prompt_len:]

    pr0(f"{tensor_2d_response.shape=}")
    pr0(f"{attention_mask_2d_bool_response.shape=}")

    return tensor_2d_response[attention_mask_2d_bool_response].unsqueeze(0)


def unpadded_tensor_1d_response_to_padded_tensor_2d_full(tensor_1d, attention_mask_2d_bool, max_prompt_len):
    pr0(f"{tensor_1d.shape=}")

    attention_mask_2d_bool_response = attention_mask_2d_bool[:, max_prompt_len:]
    tensor_2d_response = unpadded_tensor_1d_to_padded_tensor_2d(
        tensor_1d,
        attention_mask_2d_bool_response,
        pad_value=0,
    )
    tensor_2d = torch.zeros(
        (
            *attention_mask_2d_bool.shape,
            *tensor_2d_response.shape[2:],
        ),
        dtype=tensor_1d.dtype,
        device=tensor_1d.device,
    )
    tensor_2d[:, max_prompt_len:] = tensor_2d_response

    pr0(f"{tensor_2d_response.shape=}")
    pr0(f"{attention_mask_2d_bool_response.shape=}")

    return tensor_2d


def unpadded_tensor_1d_response_dict_to_padded_tensor_2d_full_dict(
    tensor_dict, attention_mask_2d_bool, max_prompt_len
):
    for key, value in tensor_dict.items():
        if torch.is_tensor(value):
            # pr0(f"1d->2d {key=} {value.shape=}")
            tensor_dict[key] = unpadded_tensor_1d_response_to_padded_tensor_2d_full(
                value, attention_mask_2d_bool, max_prompt_len
            )
    return tensor_dict


def compute_packing_info_for_batch(tensor_dict):
    attention_mask = tensor_dict["attention_mask"]
    sequence_offsets = attention_mask.long().sum(dim=1)
    tensor_dict["sequence_offsets"] = sequence_offsets.cumsum(dim=0)

    prompt_ids = tensor_dict["prompts"]
    tensor_dict["response_lens"] = attention_mask[:, prompt_ids.shape[1] :].sum(dim=1)

    return tensor_dict


def dump_dict_payload(payload: dict, tag: str):
    return
    for k, v in payload.items():
        if isinstance(v, torch.Tensor):
            pr0(f"{tag}: {k=} {v.shape=} {v=}")
        else:
            pr0(f"{tag}: {k=} {v=}")


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

c = 0


@maybe_cleanup_router_replay_on_failure(runtime=True)
def run_pipeline(
    engine,
    args: tuple,
    batch: dict,
    meta: dict,
    processing: dict,
    device: str,
    *,
    backward: bool | str = True,
    pack: bool = True,
    max_tokens_per_mb: int = DEFAULT_MAX_TOKENS_PER_MB,
    return_tensors: bool = False,
    validate_loss_callback: bool = True,
    loss_object: BaseLoss | None = None,
) -> dict:
    global c
    """Execute forward, post-processors, and optionally loss + backward.

    Parameters
    ----------
    engine
        DeepSpeed engine to call for the forward pass.
    args
        Positional arguments passed directly to ``engine()``.
    batch
        Dict with tensors belonging to this microbatch
    meta
        Extra batch data - flags and some tensors that shouldn't have been sharded
        (labels, advantages, ...) available to the model, post-processors and loss functions
    processing
        Dict with keys ``loss_fn`` (required for backward passes),
        and optional ``post`` and ``config``.
    device
        Target device string (e.g. ``"cuda:0"``).
    backward
        If *True*, ``loss_fn`` is required and ``engine.backward(loss)``
        is called.  Set to *False* for forward-only (no-grad) passes.
        Set to ``"loss_only"`` to compute the loss in train mode and return
        the raw loss tensor (requires_grad=True) without calling backward —
        the caller is responsible for scaling and calling engine.backward().
    pack
        If *True* (default), automatically handle sequence packing for flash
        attention: splits the input into microbatches by token budget, packs
        each microbatch from ``[B_mb, S]`` to ``[1, T]``, runs the pipeline,
        then unpacks and concatenates the results.  The caller passes padded
        ``[B, S]`` tensors and receives ``[B, S]`` outputs — packing is
        fully transparent.  Requires ``attention_mask`` in ``batch``.
        Auto-detects already-packed input: ``cu_seqlens`` is added by
        ``pack_for_dss`` and is the definitive sign that packing already
        happened — skip to avoid double-packing. ``pack=True`` is therefore
        safe to pass unconditionally.
    max_tokens_per_mb
        Token budget per microbatch when ``pack=True``.  Sequences are
        grouped by a first-fit-decreasing algorithm so no microbatch
        exceeds this limit.
    validate_loss_callback
        Invoke the selected loss's public validation callback before model
        execution. Callers that repeat an already validated packed window
        solely to keep a distributed schedule aligned may set this to false.
    loss_object
        Optional pre-resolved objective shared with packed reduction and every
        callback in this worker execution. The pipeline resolves it when omitted.

    Returns
    -------
    dict
        ``{"avg_loss": float, "metrics": dict}`` when a loss function ran.
        A loss path also includes ``"batch"`` when the class-controlled output
        callback leaves model outputs to return. The base callback removes raw
        logits; class losses may additionally remove objective-only outputs or
        explicitly override that default when logits are part of their API.
        ``{"batch": dict, "metrics": {}}`` when no loss function (forward-
        only).  ``batch`` contains only what post-processors added — never
        raw logits.
        When ``backward="loss_only"``: same as loss path but also includes
        ``"loss_tensor"`` (undetached, caller handles backward).
    """
    if "cu_seqlens" in batch:
        raise ValueError("cu_seqlens is meta-only; do not put it on batch")
    if "media_job" in meta:
        raise ValueError(
            "media_job is the job's, not a call's: set it once when the engine is built"
            " (initialize_training_engine(media_job=True), or set_media_job(engine, True)), not on meta"
        )

    batch = dict(batch)
    # Normalize before packing. A 0-d temperature whose numel equals B*S is
    # otherwise treated as a token row and packed into a tensor.
    meta = _normalize_meta_fwd_scalars(batch, meta)
    # The one normalization of this call's masks; a request the server already checked arrives as plain lists.
    _normalize_bag_action_masks(batch)
    # ``meta`` is already this call's own copy.
    _normalize_bag_action_masks(meta)
    carries_action_masks = batch.get("action_masks") is not None
    _check_action_masks(batch, meta, pack=pack)

    loss_fn_name = _require_loss_fn(processing, backward=backward)
    if loss_object is None and loss_fn_name is not None:
        loss_object = resolve_loss(loss_fn_name)
    # An objective whose model takes padded [B, ...] rows (pi05_flow) gets the batch as sent: no pack, no unpad.
    padded_rows = loss_object is not None and loss_object.has_capability(REQUIRES_PADDED_ROWS)

    if pack and not padded_rows:
        # Auto-detect already-packed input: pack_for_dss adds cu_seqlens as the
        # definitive signal that packing already happened — skip to avoid
        # double-packing. Any other case (including missing attention_mask) falls
        # through to packing, which will fail fast with a clear assertion error.
        if "cu_seqlens" not in meta:
            return _run_pipeline_with_packing(
                engine,
                args,
                batch,
                meta,
                processing,
                device,
                backward=backward,
                max_tokens_per_mb=max_tokens_per_mb,
                validate_loss_callback=validate_loss_callback,
                loss_object=loss_object,
            )

    rank = _engine_rank(engine)
    tname_e2e = timers.start(f"run_pipeline e2e {rank}")
    see_memory_usage("before fwd", force=True)
    post_names = processing.get("post", [])
    config = processing.get("config", {})

    # Skip entropy computation when it cannot affect the loss (entropy_coeff == 0).
    # Entropy is expensive: it requires a full-vocab softmax. In the non-zorro path
    # it is built by ``compute_entropy_and_logprobs_post``; in the zorro path it is
    # computed inside the model forward, which reads ``calculate_entropy`` from
    # engine kwargs. Only override when ``actor_config`` explicitly carries an
    # ``entropy_coeff`` (i.e. the update_actor / loss path); the fwd-no-grad
    # ``compute_log_prob`` passes intentionally request entropy for logging and do
    # not send ``actor_config``, so they are left untouched. A fresh dict so the
    # shared per-call meta is not mutated across GAS microbatches.
    entropy_flag = meta.get("calculate_entropy")
    if entropy_flag:
        actor_config = meta.get("actor_config")
        if isinstance(actor_config, dict) and "entropy_coeff" in actor_config:
            try:
                entropy_used = float(actor_config["entropy_coeff"]) != 0.0
            except (TypeError, ValueError):
                entropy_used = bool(actor_config["entropy_coeff"])
            if not entropy_used:
                meta = {**meta, "calculate_entropy": False}

    # --- forward ---
    pack_with_unpad = not padded_rows  # XXX: make configurable?
    unpadded_media_rows = False
    already_packed = "cu_seqlens" in meta
    if already_packed:
        # Inner packing call and pack_for_dss already flattened sequences.
        # Unpad expects attention_mask / prompts that packed mb_kwargs omit.
        pack_with_unpad = False
        batch = check_prepacked_media(engine, batch, len(meta["cu_seqlens"]) - 1)

    # XXX: could the zorro parts be folded back into the model? this will also change when we start packing on the client side
    zorro_train_enable = meta.get("zorro_train_enable", False)
    # pr0(f"{zorro_train_enable=}")

    if (pack_with_unpad or zorro_train_enable) and "attention_mask" in batch and "prompts" in batch:
        batch = compute_packing_info_for_batch(batch)

    if zorro_train_enable:
        pack_with_unpad = False
        attention_mask_2d_bool = batch["attention_mask"].bool()
        max_prompt_len = meta["max_prompt_len"]

        non_model_input_keys = [k for k in batch.keys() if k not in ["input_ids", "position_ids", "attention_mask"]]
        for key in non_model_input_keys:
            if batch[key].shape == attention_mask_2d_bool.shape:
                batch[key] = padded_tensor_2d_full_to_unpadded_tensor_1d_response(
                    batch[key], attention_mask_2d_bool, max_prompt_len
                )

    # pr0(f"{pack_with_unpad=}")

    if pack_with_unpad:
        if "attention_mask" not in batch or "pad_token_id" not in meta:
            raise ValueError(
                "pack=False without cu_seqlens requires attention_mask in batch and "
                "pad_token_id in meta so the 2D batch can be unpadded; send cu_seqlens "
                "on meta if the input is already packed"
            )
        pad_token = meta["pad_token_id"]
        attention_mask_2d_bool = batch["attention_mask"].bool()
        if batch.get("action_masks") is not None:
            batch["action_masks"] = _pack_row_action_masks(batch["action_masks"], attention_mask_2d_bool)
        # Media leaves count patches and items, not tokens: keep them out of the shape-based flatten. With no media,
        # or a model with no media spec, media rides with the batch as before media specs.
        batch, media, media_spec = split_engine_media(engine, batch)
        batch = padded_tensor_2d_dict_to_unpadded_tensor_1d_dict(batch, attention_mask_2d_bool)
        if has_media(media):
            lens = attention_mask_2d_bool.sum(dim=1, dtype=torch.int32)
            cu_seqlens = F.pad(torch.cumsum(lens, dim=0, dtype=torch.int32), (1, 0))
            batch.update(unpadded_media_kwargs(media, media_spec, cu_seqlens, batch.get("mm_token_type_ids")))
            batch.update(_row_boundary_kwargs(engine, cu_seqlens, batch["input_ids"].device))
            # As on the packed path: with a cache, qwen4_exp's PLE ignores the row restarts in position_ids.
            batch.setdefault("use_cache", False)
            unpadded_media_rows = True

    log_dp_shard_tokens(
        rank,
        "run_pipeline after_unpad",
        batch,
        meta,
    )

    pr0(f"effective {batch['input_ids'].shape=}")
    prof_fwd = ProfilerContext(type=PROFILER_TYPE, name="FWD")
    tname = timers.start(f"pipe fwd {rank}")
    with prof_fwd():
        # Zorro reads calculate_entropy from engine kwargs. Loss tensors stay
        # on batch and meta for posts and losses.
        fwd_kwargs = _engine_forward_kwargs(batch, meta)
        if unpadded_media_rows:
            # The unpadded [1, N] mask is all ones. Passed on, it stops the model from reading the row restarts
            # in position_ids, and rows attend across each other; the packed path forwards no mask either.
            fwd_kwargs.pop("attention_mask", None)
        output_keys = ["logits", "logprobs", "entropy", "loss"]
        if loss_object is not None:
            context = {**meta, **batch}
            if validate_loss_callback:
                loss_object.validation_callback(context, config)
            loss_object.model_forward_callback(fwd_kwargs, context, config, output_keys)
        maybe_begin_router_replay_call(engine, fwd_kwargs, backward=backward)
        if backward is False:
            engine.eval()
            with torch.no_grad():
                outputs = engine(*args, **fwd_kwargs)
        else:
            engine.train()
            # backward=True or backward="loss_only": train mode, grads enabled
            outputs = engine(*args, **fwd_kwargs)

    timers.stop_and_print_elapsed(tname)

    see_memory_usage("after fwd", force=True)
    prof_fwd.report()

    model_outputs: dict[str, Any] = {}
    for key in output_keys:
        value = outputs.get(key) if isinstance(outputs, dict) else getattr(outputs, key, None)
        if value is not None:
            model_outputs[key] = value
    # A call whose rows are all unconstrained still checks: another call of the request applies masks.
    if carries_action_masks and fwd_kwargs.get("dss_compute_logprobs") and "logprobs" not in model_outputs:
        raise ValueError(
            f"the forward returned no log-probs, so nothing applied the vocabulary action_masks; {_LOAD_CHUNKED_HEAD}"
        )

    # --- post-forward ---
    prof_post_fwd = ProfilerContext(type=PROFILER_TYPE, name="POST-FWD")
    tname = timers.start(f"pipe post-fwd {rank}")
    post_process_outputs = dict()
    # Later posts in this call may read earlier posts' outputs. Copy so the
    # worker's shared GAS ``meta`` is not mutated.
    post_meta = {**meta}
    with prof_post_fwd():
        for name in post_names:
            # tname_post = timers.start(f"pipe post-fwd [{name}]")
            fn = _resolve_fn(POST_PROCESSORS, name)
            step_outputs = fn(model_outputs, batch, post_meta, device)
            post_process_outputs.update(**step_outputs)
            post_meta.update(**step_outputs)
            model_outputs.update(**step_outputs)
            # timers.stop_and_print_elapsed(tname_post)
    timers.stop_and_print_elapsed(tname)
    prof_post_fwd.report()

    pipeline_outputs = dict(
        batch=post_process_outputs,
        metrics=dict(),
    )
    see_memory_usage("after post-fwd", force=True)

    # --- loss + backward ---
    if loss_fn_name is not None:
        tname = timers.start(f"pipe loss {rank}")

        prof_loss = ProfilerContext(type=PROFILER_TYPE, name="LOSS")
        with prof_loss():
            loss, metrics = loss_object.loss(model_outputs, batch, post_meta, config, device)
        timers.stop_and_print_elapsed(tname)
        prof_loss.report()

        loss_object.output_callback(model_outputs)
        batch = dict(model_outputs)

        if backward is True:

            prof_bwd = ProfilerContext(type=PROFILER_TYPE, name="BWD")
            tname = timers.start(f"pipe bwd {rank}")
            with prof_bwd():

                # GRAD-FIX: Arctic's user-side loss is already normalized as
                # (sum_pg_micro / T_global * dp_size) — i.e., when SUMMED across
                # the gas microbatches it equals the desired global per-token
                # mean × dp_size. DeepSpeed's default `scale_wrt_gas=True` then
                # divides each microbatch loss by gas inside backward(), giving
                # gradients exactly gas× too small. This was the dominant factor
                # in the ~44× grad_norm vs VeRL gap (predicted 64×, observed
                # 43.9×, residual ~1.46× = pg_loss aggregation convention).
                # Pass `scale_wrt_gas=False` so DS leaves our pre-normalized
                # loss alone.
                engine.backward(loss, scale_wrt_gas=False)
                maybe_complete_router_replay_call(engine)

            timers.stop_and_print_elapsed(tname)
            prof_bwd.report()

        result = {
            "avg_loss": loss.detach().cpu().item(),
            "metrics": metrics,
        }
        if batch:
            result["batch"] = batch
        see_memory_usage("after bwd", force=True)

        if backward == "loss_only":
            result["loss_tensor"] = loss  # caller handles scaling + backward
        pipeline_outputs.update(**result)
        pipeline_outputs["metrics"].update(metrics)

    if zorro_train_enable:
        dump_dict_payload(pipeline_outputs["batch"], "zorro: post-fwd[before unpad_2_pad]")
        pipeline_outputs["batch"] = unpadded_tensor_1d_response_dict_to_padded_tensor_2d_full_dict(
            pipeline_outputs["batch"], attention_mask_2d_bool, max_prompt_len
        )
        dump_dict_payload(pipeline_outputs["batch"], "zorro: post-fwd[after unpad_2_pad]")

    if pack_with_unpad:
        dump_dict_payload(pipeline_outputs["batch"], "post-fwd[before unpad_2_pad]")
        pipeline_outputs["batch"] = unpadded_tensor_1d_dict_to_padded_tensor_2d_dict(
            pipeline_outputs["batch"], attention_mask_2d_bool, pad_token
        )
        dump_dict_payload(pipeline_outputs["batch"], "post-fwd[after unpad_2_pad]")

    # Consistency of metrics always being non-tensor
    pipeline_outputs["metrics"] = detensorize(pipeline_outputs["metrics"])

    if not return_tensors:
        dump_dict_payload(pipeline_outputs["batch"], "post-fwd[before detensorize]")
        pipeline_outputs["batch"] = detensorize(pipeline_outputs["batch"])
        dump_dict_payload(pipeline_outputs["batch"], "post-fwd[after detensorize]")

    timers.stop_and_print_elapsed(tname_e2e)

    return pipeline_outputs


def _run_pipeline_with_packing(
    engine,
    args: tuple,
    batch: dict,
    meta: dict,
    processing: dict,
    device: str,
    *,
    backward: bool | str,
    max_tokens_per_mb: int,
    validate_loss_callback: bool,
    loss_object: BaseLoss | None,
) -> dict:
    """Run the pipeline with automatic sequence packing/unpacking.

    Splits batch into microbatches, packs each to [1, T] for flash
    attention, runs the pipeline on each, then unpacks and concatenates.
    """
    from .microbatch import MicroBatchSpec
    from .microbatch import split_padded_tensor_dict_into_mb_list
    from .packing import pack_sequences
    from .packing import unpack_sequences

    # Combine for splitting — meta tensors are split the same way as batch;
    # media leaves are kept out, and each microbatch takes the media its rows own.
    n_rows = int(batch["attention_mask"].shape[0]) if "attention_mask" in batch else 0
    all_input, media, media_spec = split_packing_input(engine, batch, meta, n_rows)
    with_media = has_media(media)
    mb_spec = MicroBatchSpec(max_tokens_per_mb=max_tokens_per_mb)
    mb_list = split_padded_tensor_dict_into_mb_list(all_input, mb_spec)
    n_mbs = len(mb_list.mbs)
    mb_row_starts = [0]
    for mb in mb_list.mbs:
        mb_row_starts.append(mb_row_starts[-1] + int(mb["attention_mask"].shape[0]))
    if loss_object is not None:
        loss_object.model_call_count_callback([n_mbs], processing.get("config") or {})

    reduction = resolve_packed_loss_reduction(
        processing,
        mb_list.mbs,
        loss_object=loss_object,
    )
    captured_losses: list[float] = []
    captured_loss_tensors: list[torch.Tensor] = []
    captured_metrics: list[dict] = []
    collected_batch: dict[str, list[torch.Tensor]] = {}

    for i, mb in enumerate(mb_list.mbs):
        packed = pack_sequences(mb)
        pack_meta = packed.pop("_pack_meta")

        # 1D meta: packed tensors have shape [1, T] — squeeze for loss fns
        mb_1d = {
            k: v.squeeze(0) if torch.is_tensor(v) and v.ndim == 2 and v.shape[0] == 1 else v for k, v in packed.items()
        }
        mb_1d["packed_loss_scale_factor"] = pack_meta["S"]

        # Model receives packed [1, T] keys that were on the original batch.
        # A model input that exists only on meta must not reach the engine:
        # meta is replicated, so that tensor would be the unsharded full batch.
        # position_ids are regenerated by pack_sequences. use_cache defaults
        # off unless the caller put it on batch.
        if "use_cache" in batch and "use_cache" in packed:
            mb_kwargs = {"use_cache": packed["use_cache"]}
        else:
            mb_kwargs = {"use_cache": False}
        for key in _ENGINE_FWD_KEYS:
            if key in packed and key in batch:
                mb_kwargs[key] = packed[key]
        if "position_ids" in packed:
            mb_kwargs["position_ids"] = packed["position_ids"]
        mb_kwargs.update(_row_boundary_kwargs(engine, packed["cu_seqlens"], packed["input_ids"].device))
        if with_media:
            # Rows of this microbatch, in packed order, as indices into the original batch.
            rows = torch.as_tensor(mb_list.forward_indices[mb_row_starts[i] : mb_row_starts[i + 1]], dtype=torch.long)
            mb_kwargs.update(
                microbatch_media_kwargs(
                    media, media_spec, rows, n_rows, packed.get("mm_token_type_ids"), packed["cu_seqlens"]
                )
            )

        if backward is True and hasattr(engine, "set_gradient_accumulation_boundary"):
            engine.set_gradient_accumulation_boundary(i == n_mbs - 1)

        inner_backward = "loss_only" if backward is True else backward
        result = run_pipeline(
            engine,
            args,
            mb_kwargs,
            mb_1d,
            processing,
            device,
            backward=inner_backward,
            pack=False,
            return_tensors=True,
            validate_loss_callback=validate_loss_callback,
            loss_object=loss_object,
        )

        if "avg_loss" in result:
            captured_losses.append(result["avg_loss"])
            loss_tensor = result.pop("loss_tensor", None)
            if loss_tensor is not None:
                scaled = apply_packed_loss_reduction(
                    engine,
                    loss_tensor,
                    reduction.loss_scales[i],
                    backward=backward,
                )
                if scaled is not None:
                    captured_loss_tensors.append(scaled)
            captured_metrics.append(result.get("metrics") or {})

        for k, v in result.get("batch", {}).items():
            if torch.is_tensor(v):
                v_1d = v.squeeze(0) if v.ndim == 2 and v.shape[0] == 1 else v
                unpacked = unpack_sequences(v_1d, pack_meta)
                collected_batch.setdefault(k, []).append(unpacked)

    # Restore original sequence order if microbatches were reordered
    idx = None
    if mb_list.backward_indices is not None:
        idx = torch.tensor(mb_list.backward_indices, dtype=torch.long)

    def _concat(tensors: list[torch.Tensor]) -> torch.Tensor:
        cat = torch.cat(tensors, dim=0)
        return cat[idx] if idx is not None else cat

    batch_out = {k: _concat(v) for k, v in collected_batch.items()}

    if captured_losses:
        avg_loss = combine_packed_losses(captured_losses, reduction)
        averaged_metrics = combine_packed_metrics(captured_metrics, reduction.reporting_weights)
        result = {"avg_loss": avg_loss, "metrics": averaged_metrics}
        if batch_out:
            result["batch"] = detensorize(batch_out)
        if backward == "loss_only" and captured_loss_tensors:
            result["loss_tensor"] = sum(captured_loss_tensors)
        return result

    return {"batch": detensorize(batch_out), "metrics": {}}


# ---------------------------------------------------------------------------
# Built-in registered post-processors
# ---------------------------------------------------------------------------


@register_post_processor("identity")
def identity_post(model_outputs: dict, batch: dict, meta: dict, device: str) -> dict:
    """Pass-through — returns empty dict (nothing added)."""
    return {}


def logprobs_from_logits(logits, labels, inplace_backward=True):
    """
    Compute per-token log-probabilities for the given labels.

    Uses a Flash-Attention–based cross-entropy (if available) for efficient backward,
    otherwise falls back to a standard log-softmax+gather approach.

    See: https://github.com/pytorch/pytorch/issues/563#issuecomment-330103591

    Args:
        logits (Tensor): Model outputs of shape (..., vocab_size).
        labels (LongTensor): True class indices of shape matching logits[..., :-1].
        inplace_backward (bool): If True and Flash-Attn is available, perform backward in-place.

    Returns:
        Tensor: Log-probabilities of the target labels, shape logits.shape[:-1].
    """

    batch_dim = logits.shape[:-1]
    all_but_vocab_dim = logits.shape[-1]
    logits = logits.reshape(-1, all_but_vocab_dim)
    labels = labels.reshape(-1)
    fa_output = cross_entropy_loss(logits, labels, inplace_backward=inplace_backward)
    assert isinstance(
        fa_output, tuple
    ), "please make sure flash-attn>=2.4.3 where cross_entropy_loss returns Tuple[losses, z_losses]."
    output = -fa_output[0]
    return output.view(*batch_dim)


def chunked_logprobs_and_entropy_from_logits(logits, labels, calculate_entropy, peak_mem_gib=4.0):
    # Flatten to 2D for uniform chunked processing: [N, V] where N = B*S or T
    vocab_size = logits.shape[2]
    logits_2d = logits.reshape(-1, vocab_size)  # [N, V]
    labels_1d = labels.reshape(-1)  # [N]

    # Size each chunk so its [chunk_size, vocab] follow-up working set stays within the configured peak-memory
    # budget (arctic_rl.train.logits.optimization_peak_mem_size_in_gib). 4 bytes = fp32, the conservative accounting
    # for the logprob/entropy intermediates.
    budget_bytes = max(1, int(peak_mem_gib * 2**30))
    chunk_size = max(1, budget_bytes // max(1, vocab_size * 4))
    logprobs_chunks = []
    entropy_chunks = []
    for start in range(0, logits_2d.shape[0], chunk_size):
        end = min(start + chunk_size, logits_2d.shape[0])
        logits_chunk = logits_2d[start:end]
        labels_chunk = labels_1d[start:end]
        logprobs_chunk, entropy_chunk = fast_logprobs_and_entropy_from_logits(
            logits_chunk, labels_chunk, calculate_entropy
        )
        logprobs_chunks.append(logprobs_chunk)

        if calculate_entropy:
            entropy_chunks.append(entropy_chunk)

    # restore original shapes
    logprobs = torch.cat(logprobs_chunks).view_as(labels)

    if calculate_entropy:
        entropy = torch.cat(entropy_chunks).view_as(labels)
    else:
        entropy = None

    return logprobs, entropy


def fast_logprobs_and_entropy_from_logits(logits, labels, calculate_entropy):
    # Reshape to a flat ``[N, V]`` block and delegate to the shared core in
    # ``common.utils.tiled_logits`` (single source of truth for the fused
    # flash-attn CE kernel / logsumexp fallback), then restore batch dims.
    all_but_vocab_dim = logits.shape[:-1]
    vocab_dim = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_dim)
    flat_labels = labels.reshape(-1)

    logprobs, entropy = logprobs_entropy_from_flat_logits(flat_logits, flat_labels, calculate_entropy)
    logprobs = logprobs.view(*all_but_vocab_dim)
    if entropy is not None:
        entropy = entropy.view(*all_but_vocab_dim)

    return logprobs, entropy


@register_post_processor("ap_compute_logprobs")
@register_post_processor("compute_entropy_and_logprobs")
def compute_entropy_and_logprobs_post(model_outputs: dict, batch: dict, meta: dict, device: str) -> dict:
    """Compute per-token log-probs from logits using torch.roll convention.

    Processes logits in chunks along the token dimension to avoid OOM on
    large vocabularies (e.g. 150k+ tokens).  Returns only logprobs and maybe entropy — raw
    logits are never included in the wire response.
    """
    # tname_e2e = timers.start("compute_entropy_and_logprobs_post")
    see_memory_usage("compute_entropy_and_logprobs_post start", force=True)

    calculate_entropy = meta.get("calculate_entropy")
    pr0(f"{calculate_entropy=}")
    processor_outputs = dict()
    if "logits" in model_outputs:
        # tname = timers.start("a3")
        # timers.stop_and_print_elapsed(tname)

        logits = model_outputs["logits"]
        input_ids = batch.get("input_ids")

        input_ids = input_ids.to(logits.device)
        # Align input_ids shape with logits if they differ (e.g. 1D packed meta)
        if input_ids.ndim < logits.ndim:
            input_ids = input_ids.view(logits.shape[:-1])
        labels = torch.roll(input_ids, shifts=-1, dims=-1)

        # arctic_rl.train.logits.compute_in_fp32: upcast the logits to fp32 before the logprob/entropy math runs on
        # them (improves numerical precision; no-op if the logits are already fp32).
        if meta.get("logits_compute_in_fp32", False):
            logits = logits.float()

        # arctic_rl.train.logits.optimization picks the logprob/entropy compute strategy ("memory" (tiling ) is not available unless zorro is used because the non-zorro path already has full logits manifested):
        #   none    -> single fused call over the full logits (fastest; manifests
        #              the full-size follow-up intermediates, i.e. logits memory
        #              more than once).
        #   compute -> manifest the full logits once, but run the follow-up in
        #              chunks so the full-size intermediates are never materialized.
        logits_optimization = meta.get("logits_optimization", "none")
        peak_mem_gib = meta.get("logits_optimization_peak_mem_size_in_gib", 4)
        if logits_optimization == "compute":
            logprobs, entropy = chunked_logprobs_and_entropy_from_logits(
                logits, labels, calculate_entropy, peak_mem_gib=peak_mem_gib
            )
        elif logits_optimization == "none":
            logprobs, entropy = fast_logprobs_and_entropy_from_logits(logits, labels, calculate_entropy)
        elif logits_optimization == "memory":
            raise ValueError("arctic_rl.train.logits.optimization=memory requires zorro enabled")
        else:
            raise ValueError(
                f"Unknown arctic_rl.train.logits.optimization={logits_optimization!r}; "
                "expected one of: none, memory, compute"
            )

        model_outputs["logprobs"] = logprobs
        model_outputs["entropy"] = entropy

        processor_outputs["logprobs"] = logprobs
        if entropy is not None:
            processor_outputs["entropy"] = entropy

        # tname = timers.start("post-fwd: token_logprobs")
        # see_memory_usage("compute_entropy_and_logprobs_post 3", force=True)
        # timers.stop_and_print_elapsed(tname)

        # free memory asap (not sure if another post-fwd consumer wants it?)
        model_outputs.pop("logits")

    elif "logprobs" in model_outputs:
        # zorro already computes these in CausalLM returning it as model_outputs["logprobs"] and model_outputs["entropy"]
        processor_outputs["logprobs"] = model_outputs["logprobs"]
        entropy = model_outputs.get("entropy")
        if entropy is not None:
            processor_outputs["entropy"] = entropy

    # timers.stop_and_print_elapsed(tname_e2e)

    return processor_outputs


@register_post_processor("compute_entropy")
def compute_entropy_post(model_outputs: dict, batch: dict, meta: dict, device: str) -> dict:
    """Compute per-token entropy from logits."""
    processor_outputs = dict()
    if "entropy" in model_outputs:
        # zorro computes this already in CausalLM returning it as model_outputs["entropy"]
        processor_outputs["entropy"] = model_outputs["entropy"]
        # pr0(f"compute_entropy_post[zorro]: {processor_outputs['entropy'].shape=} {processor_outputs['entropy']=}")
    elif "logits" in model_outputs:
        logits = model_outputs["logits"]
        pd = torch.nn.functional.softmax(logits.float(), dim=-1)
        processor_outputs["entropy"] = torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)
        # pr0(f"compute_entropy_post[no-zorro]: {processor_outputs['entropy'].shape=} {processor_outputs['entropy']=}")
    return processor_outputs


@register_post_processor("apply_temperature")
def apply_temperature_post(model_outputs: dict, batch: dict, meta: dict, device: str) -> dict:
    """Apply temperature to logits."""
    see_memory_usage("apply_temperature_post start", force=True)
    if "logits" in model_outputs:
        temperature = meta.get("temperature", 1.0)
        logits = model_outputs["logits"]
        if temperature != 1.0:
            temperature = torch.tensor(temperature, device=logits.device)
            logits.div_(temperature.clamp(min=1e-8).unsqueeze(-1).to(logits.dtype))
        model_outputs["logits"] = logits
    elif "logprobs" in model_outputs:
        # zorro computes this already in patched CausalLM and we don't want to pass a huge logits tensor around
        pass

    see_memory_usage("apply_temperature_post end", force=True)
    return dict()
