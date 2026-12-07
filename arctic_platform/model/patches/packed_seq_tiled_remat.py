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
"""Packed-sequence tiled rematerialization of attention and linear-attention mixers.

The recompute runtime is ``deepspeed.runtime.activation_checkpointing.tiled_rematerialization`` from the
DeepSpeed build that contains that module. This patch is the caller: it derives packed boundaries from
``position_ids`` when the mixer is not given ``cu_seq_lens_q``, and it runs each mixer forward one tile of
whole samples at a time.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import types

import torch
import torch.nn as nn

from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.patch import register_patch

logger = logging.getLogger(__name__)

_FLASH_IMPLEMENTATIONS = ("flash_attention_2", "flash_attention_3", "flash_attention_4")
# Set on every function _make_tiled_forward returns, so a mixer that already runs tiled is recognised.
_TILED_MARK = "_arctic_tiled_remat"
_HF_PACKED_MAX_LEN_NAMES = ("max_length_q", "max_length_k", "max_seqlen_q", "max_seqlen_k")
_GDN_BOUNDARY_RESET_KERNELS = (
    ("torch_chunk_gated_delta_rule", "cu_seqlens", "recurrent state", "fla (flash-linear-attention)"),
    ("causal_conv1d_fn", "seq_idx", "short-conv state", "causal-conv1d"),
)

_logged_position_ids_fallback = False
_logged_captured_position_ids = False
_captured_position_ids = None


def _hf_kernel_applicable_params(fn):
    """Kwarg names a transformers kernel-fallback wrapper lets through, or None when ``fn`` is not one."""
    while callable(fn):
        try:
            nonlocals = inspect.getclosurevars(fn).nonlocals
        except TypeError:
            return None
        if "applicable_params" in nonlocals:
            return nonlocals["applicable_params"]
        fn = getattr(fn, "__wrapped__", None)
    return None


def _gdn_boundary_reset_gaps(mixer_cls):
    """Reasons ``mixer_cls`` would not reset linear-attention state at every packed boundary."""
    module = sys.modules.get(mixer_cls.__module__)
    gaps = []
    for func_name, reset_kwarg, state, package in _GDN_BOUNDARY_RESET_KERNELS:
        params = _hf_kernel_applicable_params(getattr(module, func_name, None))
        if params is None:
            gaps.append(
                f"{state}: no transformers kernel-fallback wrapper named {func_name} in "
                f"{mixer_cls.__module__}, so boundary resets cannot be verified"
            )
        elif reset_kwarg not in params:
            gaps.append(
                f"{state}: {func_name} resolved to an implementation that drops '{reset_kwarg}' (install {package})"
            )
    return gaps


def _seq_idx_from_cu_seqlens(cu_seqlens, dtype, output_size=None):
    # Without output_size, repeat_interleave over device lengths reads the total back to the host (one sync).
    lengths = cu_seqlens.diff().long()
    sample_ids = torch.arange(lengths.numel(), device=cu_seqlens.device, dtype=dtype)
    return torch.repeat_interleave(sample_ids, lengths, output_size=output_size)


_GDN_KERNEL_PARAMS = {}


def _transformers_wrapper_takes(fn, param) -> bool:
    """Whether a Transformers ``use_kernel_func_from_hub_with_fallback`` wrapper keeps ``param`` for its kernel.

    The wrapper does not expose what it keeps, so this reads its closure by name: ``applicable_params`` (the kwargs the
    fla kernel's own signature lists) and ``is_new_implementation`` (whether that kernel is the new one). A Transformers
    release that renames either makes this return False, so the host metadata is dropped and the run is slower, not
    wrong; the "does not take" warning in ``_gdn_kernel_takes`` names it.
    """
    try:
        nonlocals = inspect.getclosurevars(fn).nonlocals
    except (TypeError, ValueError):
        return False
    if not nonlocals.get("is_new_implementation", True):
        return False
    return param in nonlocals.get("applicable_params", ())


def _gdn_kernel_takes(mixer, param):
    """Whether this GatedDeltaNet mixer's chunk kernel accepts ``param`` (fla takes ``cu_seqlens_cpu`` and
    ``chunk_indices``; the PyTorch fallback neither).

    The kernel is the module global the Transformers forward calls, resolved at call time since loaders rebind it.
    Transformers' use_kernel_func_from_hub_with_fallback wraps the PyTorch reference under its signature, dispatches
    to fla, and keeps only the kwargs fla's own signature lists (``applicable_params`` in its closure).
    """
    cls = type(mixer)
    if "GatedDeltaNet" not in cls.__name__:
        return False
    kernel = getattr(sys.modules.get(cls.__module__), "torch_chunk_gated_delta_rule", None)
    key = (id(kernel), param)
    if key not in _GDN_KERNEL_PARAMS:
        takes = False
        fn = kernel
        while fn is not None and not takes:
            try:
                takes = param in inspect.signature(fn, follow_wrapped=False).parameters
            except (TypeError, ValueError):
                pass
            if not takes:
                takes = _transformers_wrapper_takes(fn, param)
            fn = getattr(fn, "__wrapped__", None) or getattr(fn, "func", None)
        _GDN_KERNEL_PARAMS[key] = takes
        (logger.info if takes else logger.warning)(
            "tiled_remat: %s chunk kernel %r (%s) %s %s",
            cls.__name__,
            getattr(kernel, "__qualname__", kernel),
            getattr(kernel, "__module__", "?"),
            "takes" if takes else "does not take",
            param,
        )
    return _GDN_KERNEL_PARAMS[key]


# fla's chunk_gated_delta_rule runs its varlen kernels on 64-token chunks.
_FLA_CHUNK_SIZE = 64


def _fla_chunk_indices(tile_cu_seqlens_cpu, device):
    """``fla.ops.utils.index.prepare_chunk_indices(cu_seqlens, 64)`` for one tile, computed on the host.

    DeepSpeed calls this once per tile per step (tile_kwargs_fn) and every GDN layer and pass then reuses the result,
    so fla neither rebuilds the indices per call nor copies them to the device from pageable memory.
    """
    lens = tile_cu_seqlens_cpu.diff().long()
    counts = (lens + _FLA_CHUNK_SIZE - 1) // _FLA_CHUNK_SIZE
    seg_id = torch.repeat_interleave(torch.arange(counts.numel()), counts)
    seg_start = torch.nn.functional.pad(counts.cumsum(0), (1, 0))[:-1]
    intra = torch.arange(seg_id.numel()) - seg_start[seg_id]
    indices = torch.stack([seg_id, intra], 1).to(tile_cu_seqlens_cpu.dtype)
    if device.type != "cpu":
        indices = indices.pin_memory().to(device, non_blocking=True)
    return {"chunk_indices": indices}


def _is_text_decoder_layer(mod):
    cls_name = type(mod).__name__
    if "Vision" in cls_name:
        return False
    if "DecoderLayer" in cls_name:
        return True
    has_mixer = hasattr(mod, "self_attn") or hasattr(mod, "linear_attn")
    return has_mixer and hasattr(mod, "mlp")


def _attn_implementation(model: nn.Module):
    config = getattr(model, "config", None)
    impl = getattr(config, "_attn_implementation", None)
    get_text_config = getattr(config, "get_text_config", None)
    if impl is None and callable(get_text_config):
        impl = getattr(get_text_config(), "_attn_implementation", None)
    return impl


def _install_top_level_position_ids_capture(model: nn.Module) -> None:
    """Record ``position_ids`` from the top-level forward for mixers the decoder does not pass them to."""
    if getattr(model, "_ap_position_ids_capture_installed", False):
        return

    def _capture(_module, _args, kwargs):
        global _captured_position_ids
        position_ids = kwargs.get("position_ids")
        if position_ids is not None:
            _captured_position_ids = position_ids
        return None

    model.register_forward_pre_hook(_capture, with_kwargs=True)
    model._ap_position_ids_capture_installed = True


def _squeeze_batch(value):
    if torch.is_tensor(value):
        if value.dim() >= 2 and value.shape[0] == 1:
            return value.squeeze(0), True
        return value, False
    if isinstance(value, tuple):
        items = [_squeeze_batch(item) for item in value]
        if items and all(squeezed for _, squeezed in items):
            return tuple(item for item, _ in items), True
        return value, False
    return value, False


def _require_tiled_remat_runtime():
    try:
        from deepspeed.runtime.activation_checkpointing.tiled_rematerialization import classify_packed_kwarg
        from deepspeed.runtime.activation_checkpointing.tiled_rematerialization import (
            packed_seq_tiled_rematerialize_compute,
        )
        from deepspeed.utils import z3_leaf_parameter
    except ImportError as exc:
        raise ImportError(
            "tiled_remat requires deepspeed.runtime.activation_checkpointing.tiled_rematerialization. "
            f"Original import error: {exc}"
        ) from exc
    return classify_packed_kwarg, packed_seq_tiled_rematerialize_compute, z3_leaf_parameter


def _bind_call_kwargs(fwd_sig, mixer, hidden_states, args, kwargs):
    bound = fwd_sig.bind_partial(mixer, hidden_states, *args, **kwargs)
    bound.apply_defaults()
    call_kw = {}
    for name, value in bound.arguments.items():
        if name in ("self", "hidden_states"):
            continue
        param = fwd_sig.parameters.get(name)
        if param is not None and param.kind == param.VAR_KEYWORD:
            call_kw.update(value or {})
        else:
            call_kw[name] = value
    return call_kw


def _take_packed_cu_seqlens(call_kw):
    cu_seqlens = call_kw.pop("cu_seq_lens_q", None)
    if cu_seqlens is None:
        return call_kw.pop("cu_seq_lens_k", None)
    call_kw.pop("cu_seq_lens_k", None)
    return cu_seqlens


def _drop_hf_max_len(call_kw):
    for meta_name in _HF_PACKED_MAX_LEN_NAMES:
        call_kw.pop(meta_name, None)


def _position_ids_for_mixer(hidden_states, call_kw):
    """Use ``position_ids`` on the call, or the top-level capture when the decoder did not pass them."""
    global _logged_captured_position_ids
    position_ids = call_kw.get("position_ids")
    if position_ids is not None or _captured_position_ids is None:
        return position_ids
    candidate = _captured_position_ids
    n_tokens = hidden_states.shape[1] if hidden_states.dim() == 3 else hidden_states.shape[0]
    described = int(candidate.reshape(-1).shape[0])
    if described != int(n_tokens):
        raise RuntimeError(
            "tiled_remat: captured position_ids describe "
            f"{described} tokens but the mixer forward was handed {int(n_tokens)}. "
            "The capture is from a different forward pass; this is only safe with one forward "
            "per backward (micro batch 1)."
        )
    if not _logged_captured_position_ids:
        logger.info("tiled_remat: using position_ids captured at the top-level forward")
        _logged_captured_position_ids = True
    return candidate


def _resolve_cu_seqlens(mixer_name, cu_seqlens, position_ids, prepare_fa_kwargs_from_position_ids):
    global _logged_position_ids_fallback
    if cu_seqlens is None and position_ids is not None:
        (cu_seq_lens_q, _), _ = prepare_fa_kwargs_from_position_ids(position_ids)
        cu_seqlens = cu_seq_lens_q
        if not _logged_position_ids_fallback:
            logger.info("tiled_remat: derived cu_seqlens from position_ids")
            _logged_position_ids_fallback = True
    if cu_seqlens is None:
        raise RuntimeError(
            f"tiled_remat: {mixer_name}.forward has no cu_seq_lens_q/cu_seq_lens_k and no "
            "position_ids. Packed batches are required."
        )
    return cu_seqlens


def _resolve_seq_idx(mixer_name, call_kw, cu_seqlens, position_ids, needs_seq_idx):
    seq_idx = call_kw.pop("seq_idx", None)
    if seq_idx is None and needs_seq_idx and position_ids is not None:
        seq_idx = _seq_idx_from_cu_seqlens(cu_seqlens, torch.int32, output_size=position_ids.numel()).reshape(
            position_ids.shape
        )
    if seq_idx is None and needs_seq_idx:
        raise RuntimeError(
            f"tiled_remat: {mixer_name}.forward needs seq_idx, or position_ids so it can be "
            "derived, otherwise the short conv slides across packed samples"
        )
    if seq_idx is None:
        return None
    expected_seq_idx = _seq_idx_from_cu_seqlens(cu_seqlens, seq_idx.dtype)
    if not torch.equal(seq_idx.reshape(-1), expected_seq_idx):
        raise RuntimeError("tiled_remat: seq_idx disagrees with cu_seq_lens_q")
    return seq_idx


def _hidden_without_batch(hidden_states):
    if hidden_states.dim() != 3:
        return False, hidden_states
    if hidden_states.shape[0] != 1:
        raise RuntimeError(f"tiled_remat requires micro batch 1, got hidden_states.shape={tuple(hidden_states.shape)}")
    return True, hidden_states.squeeze(0)


def _trainable_params(mixer, z3_leaf_parameter):
    params = [parameter for parameter in mixer.parameters() if parameter.requires_grad]
    zero3 = [parameter for parameter in params if hasattr(parameter, "ds_id")]
    if zero3 and not any(z3_leaf_parameter(parameter) for parameter in zero3):
        raise RuntimeError(
            "tiled_remat requires ZeRO-2. ZeRO-3 parameters on this mixer are not leaf modules, "
            "and tiling calls the mixer once per tile."
        )
    return params


def _is_cache_kwarg(name):
    if name == "cache_position":
        return False
    lowered = name.lower()
    cache_names = ("past_key_value", "past_key_values", "cache_params", "cache")
    return lowered in cache_names or "cache" in lowered


def _classify_call_kwarg(name, value, num_samples, classify_packed_kwarg):
    if _is_cache_kwarg(name):
        if value is not None and not isinstance(value, bool):
            raise TypeError(f"tiled_remat: {name} must be None in training, got {type(value).__name__}")
        return "pass", None, False
    squeezed_value, was_squeezed = _squeeze_batch(value)
    try:
        kind = classify_packed_kwarg(name, squeezed_value, num_samples)
    except TypeError:
        if value is None:
            return "pass", None, False
        raise
    return kind, squeezed_value, was_squeezed


def _split_call_kwargs(call_kw, num_samples, classify_packed_kwarg):
    squeezed_names = set()
    to_shard = {}
    to_pass = {}
    for name, value in call_kw.items():
        kind, squeezed_value, was_squeezed = _classify_call_kwarg(name, value, num_samples, classify_packed_kwarg)
        if was_squeezed:
            squeezed_names.add(name)
        if kind == "token":
            to_shard[name] = squeezed_value
        else:
            to_pass[name] = squeezed_value
    return squeezed_names, to_shard, to_pass


def _restore_batch_dim(value):
    if torch.is_tensor(value):
        return value.unsqueeze(0)
    return tuple(item.unsqueeze(0) for item in value)


def _mixer_tensor(mixer_name, out, orig_tuple_len):
    if torch.is_tensor(out):
        return out
    if isinstance(out, tuple) and out and torch.is_tensor(out[0]):
        extra = [item for item in out[1:] if item is not None]
        if extra:
            raise TypeError(f"tiled_remat: {mixer_name} returned extra outputs")
        orig_tuple_len[:] = [len(out)]
        return out[0]
    raise TypeError(f"tiled_remat: {mixer_name} returned {type(out)}")


def _run_one_tile(orig, mixer, hidden, kw, had_batch_dim, squeezed_names, seq_idx, orig_tuple_len):
    tile_cu_seqlens = kw.pop("cu_seqlens")
    tile_cu_seqlens_cpu = kw.pop("cu_seqlens_cpu", None)
    if tile_cu_seqlens_cpu is not None:
        # Host copy from DeepSpeed's tile plan: the max length and token count need no device sync.
        local_max = int(tile_cu_seqlens_cpu.diff().max())
        tile_tokens = int(tile_cu_seqlens_cpu[-1])
    else:
        local_max = int(tile_cu_seqlens.diff().max())
        tile_tokens = None
    for name in squeezed_names:
        if name not in kw:
            continue
        kw[name] = _restore_batch_dim(kw[name])
    kw["cu_seq_lens_q"] = tile_cu_seqlens
    kw["cu_seq_lens_k"] = tile_cu_seqlens
    kw["max_length_q"] = local_max
    kw["max_length_k"] = local_max
    if seq_idx is not None:
        tile_seq_idx = _seq_idx_from_cu_seqlens(tile_cu_seqlens, seq_idx.dtype, output_size=tile_tokens)
        kw["seq_idx"] = tile_seq_idx.reshape(*seq_idx.shape[:-1], -1)
    if tile_cu_seqlens_cpu is not None and _gdn_kernel_takes(mixer, "cu_seqlens_cpu"):
        kw["cu_seqlens_cpu"] = tile_cu_seqlens_cpu.long()
    hidden_in = hidden.unsqueeze(0) if had_batch_dim else hidden
    result = _mixer_tensor(type(mixer).__name__, orig(mixer, hidden_in, **kw), orig_tuple_len)
    return result.squeeze(0) if had_batch_dim else result


# Parameters of DeepSpeed's packed_seq_tiled_rematerialize_compute that this module passes. Released DeepSpeed does not
# have them yet, so install checks for them instead of letting the first forward fail or run without host metadata.
_REQUIRED_COMPUTE_PARAMS = ("pass_cu_seqlens_cpu", "tile_kwargs_fn")


def _require_compute_params(compute) -> None:
    parameters = inspect.signature(compute).parameters
    missing = [name for name in _REQUIRED_COMPUTE_PARAMS if name not in parameters]
    if missing:
        raise RuntimeError(
            "tiled_remat needs a DeepSpeed whose packed_seq_tiled_rematerialize_compute takes "
            f"{', '.join(missing)} (the sfc-gh-truwase/tiled-remat branch); the installed one does not"
        )


def _host_metadata_kwargs(mixer):
    kw = {"pass_cu_seqlens_cpu": True}
    if _gdn_kernel_takes(mixer, "chunk_indices"):
        kw["tile_kwargs_fn"] = _fla_chunk_indices
    return kw


def _make_tiled_forward(
    orig, fwd_sig, cls_budget, needs_seq_idx, prepare_fa, classify, compute, z3_leaf_parameter, tile_forward=False
):
    def tiled_forward(self, hidden_states, *args, **kwargs):
        call_kw = _bind_call_kwargs(fwd_sig, self, hidden_states, args, kwargs)
        cu_seqlens = _take_packed_cu_seqlens(call_kw)
        _drop_hf_max_len(call_kw)
        position_ids = _position_ids_for_mixer(hidden_states, call_kw)
        cu_seqlens = _resolve_cu_seqlens(type(self).__name__, cu_seqlens, position_ids, prepare_fa)
        num_samples = int(cu_seqlens.shape[0]) - 1
        seq_idx = _resolve_seq_idx(type(self).__name__, call_kw, cu_seqlens, position_ids, needs_seq_idx)
        had_batch_dim, hidden_states_2d = _hidden_without_batch(hidden_states)
        params = _trainable_params(self, z3_leaf_parameter)
        squeezed_names, to_shard, to_pass = _split_call_kwargs(call_kw, num_samples, classify)
        orig_tuple_len = []

        def _fn(hidden, **kw):
            return _run_one_tile(orig, self, hidden, kw, had_batch_dim, squeezed_names, seq_idx, orig_tuple_len)

        out2d = compute(
            _fn,
            hidden_states_2d,
            cu_seqlens,
            shards=None,
            token_budget=cls_budget,
            compute_params=params,
            kwargs_to_token_shard=to_shard,
            kwargs_to_pass=to_pass,
            tile_forward=tile_forward,
            **_host_metadata_kwargs(self),
        )
        out = out2d.unsqueeze(0) if had_batch_dim else out2d
        if not orig_tuple_len:
            return out
        return (out,) + (None,) * (orig_tuple_len[0] - 1)

    setattr(tiled_forward, _TILED_MARK, True)
    return tiled_forward


def _runs_tiled(mixer: nn.Module) -> bool:
    # An instance attribute shadows the class method, so the instance's own forward decides.
    instance_fwd = mixer.__dict__.get("forward")
    fwd = getattr(instance_fwd, "__func__", None) if instance_fwd is not None else type(mixer).forward
    return bool(getattr(fwd, _TILED_MARK, False))


def _zero_dropout(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
        dropout = getattr(module, "attention_dropout", None)
        if isinstance(dropout, float):
            module.attention_dropout = 0.0


def _text_mixers(model: nn.Module):
    mixers = []
    linear_attn_classes = set()
    for layer in model.modules():
        if not _is_text_decoder_layer(layer):
            continue
        mixer = getattr(layer, "self_attn", None)
        if mixer is None:
            mixer = getattr(layer, "linear_attn", None)
            if mixer is not None:
                linear_attn_classes.add(type(mixer))
        if mixer is not None:
            mixers.append(mixer)
    return mixers, linear_attn_classes


def _require_boundary_resets(linear_attn_classes) -> None:
    for cls in linear_attn_classes:
        gaps = _gdn_boundary_reset_gaps(cls)
        if gaps:
            raise RuntimeError(
                f"tiled_remat: {cls.__name__} does not reset at packed sample boundaries: " + "; ".join(gaps)
            )


def install_packed_seq_tiled_remat(model: nn.Module, token_budget: int, tile_forward: bool = False) -> list[type]:
    """Tile every text decoder's ``self_attn`` or ``linear_attn`` forward along the packed token axis.

    By default only the backward recompute runs tile by tile; the first, no-grad forward runs over the whole packed
    row. ``tile_forward`` tiles that forward too.
    """
    impl = _attn_implementation(model)
    if impl not in _FLASH_IMPLEMENTATIONS:
        raise ValueError(
            "tiled_remat requires flash attention "
            f"({', '.join(_FLASH_IMPLEMENTATIONS)}); model attention implementation is {impl!r}"
        )
    classify_packed_kwarg, packed_seq_tiled_rematerialize_compute, z3_leaf_parameter = _require_tiled_remat_runtime()
    from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

    _require_compute_params(packed_seq_tiled_rematerialize_compute)
    _zero_dropout(model)
    _install_top_level_position_ids_capture(model)
    mixers, linear_attn_classes = _text_mixers(model)
    _require_boundary_resets(linear_attn_classes)

    def _tile(orig, linear_attn):
        return _make_tiled_forward(
            orig,
            inspect.signature(orig),
            token_budget,
            linear_attn,
            prepare_fa_kwargs_from_position_ids,
            classify_packed_kwarg,
            packed_seq_tiled_rematerialize_compute,
            z3_leaf_parameter,
            tile_forward,
        )

    patched: list[type] = []
    tiled_instance_forwards: dict = {}
    for mixer in mixers:
        cls = type(mixer)
        instance_fwd = mixer.__dict__.get("forward")
        if instance_fwd is not None:
            # A forward set on the instance (fp32_parity's fp32-rope attention forward, for one) shadows the class
            # method, so patching cls.forward alone would leave this mixer untiled. Tile the instance's own function;
            # mixers that share one function share one tiled wrapper.
            inner = getattr(instance_fwd, "__func__", None)
            if inner is None or getattr(instance_fwd, "__self__", None) is not mixer:
                raise RuntimeError(
                    f"tiled_remat: {cls.__name__} has an instance-level forward that is not a method bound to it, "
                    "so it cannot be tiled"
                )
            if not getattr(inner, _TILED_MARK, False):
                if inner not in tiled_instance_forwards:
                    tiled_instance_forwards[inner] = _tile(inner, cls in linear_attn_classes)
                mixer.forward = types.MethodType(tiled_instance_forwards[inner], mixer)
            continue
        if cls in patched or getattr(cls.forward, _TILED_MARK, False):
            continue
        orig_fwd = cls.forward
        sig = inspect.signature(orig_fwd)

        cls.forward = _make_tiled_forward(
            orig_fwd,
            sig,
            token_budget,
            cls in linear_attn_classes,
            prepare_fa_kwargs_from_position_ids,
            classify_packed_kwarg,
            packed_seq_tiled_rematerialize_compute,
            z3_leaf_parameter,
            tile_forward,
        )
        patched.append(cls)

    if not mixers:
        raise RuntimeError("tiled_remat requested but no self_attn/linear_attn mixer modules found")
    # Count the mixers whose effective forward is tiled, not the modules of a patched class.
    n_modules = sum(1 for mixer in mixers if _runs_tiled(mixer))
    logger.info(
        "tiled_remat token_budget=%s tile_forward=%s classes=%s modules=%s instance_forwards=%s",
        token_budget,
        tile_forward,
        [cls.__name__ for cls in patched],
        n_modules,
        len(tiled_instance_forwards),
    )
    if n_modules != len(mixers):
        raise RuntimeError(f"tiled_remat: {len(mixers) - n_modules} of {len(mixers)} mixers would run untiled")
    _chunk_parity_norms(model, token_budget)
    # Batches are prepared before forward (prepare_packed_batch), so mixer calls read the plans instead of agreeing.
    # ARCTIC_TILED_REMAT_PRECOMPUTE_PLANS=0 keeps the per-call agreement, with no prepared batches (a control).
    if os.environ.get("ARCTIC_TILED_REMAT_PRECOMPUTE_PLANS", "1") != "0":
        from deepspeed.runtime.activation_checkpointing import tiled_rematerialization as runtime

        model._tiled_remat_plan_options = _plan_options(mixers, token_budget, tile_forward)
        runtime.enable_precomputed_packed_plans(True)
    return patched


def _chunk_parity_norms(model: nn.Module, token_budget: int) -> int:
    """Give fp32-parity fused norms the mixer token budget, so their fp32 backward does not span the whole row.

    Skipped when the Triton fused norm is requested (ARCTIC_FUSED_ADD_RMS_NORM=1): its backward allocates only its
    outputs, so there are no full-row fp32 temporaries to bound, and chunking only adds launches. On one H200,
    Qwen3.5-4B tiling at 229,376 tokens was 0.47 s faster per forward + backward unchunked with the same peak memory,
    and still fit at its 368,640-token wall. Inputs the fused kernel does not take (fp32, CPU) then run the eager
    formula over the whole row.
    """
    from arctic_platform.model.implementations.gpu import qwen3_5_dense_parity
    from arctic_platform.model.implementations.gpu.fused_add_rms_norm_triton import fused_norm_requested

    if fused_norm_requested():
        logger.info("tiled_remat: fp32-parity fused norms left unchunked (ARCTIC_FUSED_ADD_RMS_NORM=1)")
        return 0
    if not any(hasattr(m, qwen3_5_dense_parity._NORM_EPSILON_ATTRIBUTE) for m in model.modules()):
        return 0
    n_norms = qwen3_5_dense_parity.chunk_fused_norms(model, token_budget)
    logger.info("tiled_remat: fp32-parity fused norms chunked at %s tokens: %s", token_budget, n_norms)
    return n_norms


def _plan_options(mixers, token_budget, tile_forward):
    """The plan options the mixers' tiled forwards use, one per distinct (budget, tile_forward, tile_kwargs_fn)."""
    options = []
    for mixer in mixers:
        option = dict(
            token_budget=token_budget,
            tile_forward=bool(tile_forward),
            tile_kwargs_fn=_host_metadata_kwargs(mixer).get("tile_kwargs_fn"),
        )
        if option not in options:
            options.append(option)
    return options


def prepare_packed_batch(model, model_kwargs):
    """Prepare a packed micro-batch's tile plans on the calling thread and return the kwargs that carry them.

    Adds the boundary kwargs the packed-GDN pre-hook would add, so the model forward is unchanged, and builds the plans
    for those boundaries. The tile count is agreed here, once per batch, instead of by every mixer call. A model that did
    not install tiled remat is returned unchanged.
    """
    options = getattr(model, "_tiled_remat_plan_options", None)
    if not options:
        return model_kwargs
    if "cu_seq_lens_q" in model_kwargs:
        raise RuntimeError("prepare_packed_batch owns the boundary kwargs; the batch already carries cu_seq_lens_q")
    position_ids = model_kwargs.get("position_ids")
    if position_ids is None or position_ids.dim() != 2 or position_ids.shape[0] != 1:
        raise RuntimeError("tiled_remat needs packed position_ids of shape [1, seqlen] to prepare a batch")
    from deepspeed.runtime.activation_checkpointing import tiled_rematerialization as runtime
    from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

    (cu_q, cu_k), (max_q, max_k) = prepare_fa_kwargs_from_position_ids(position_ids)
    lengths = cu_q.diff().long()
    seq_idx = torch.repeat_interleave(torch.arange(lengths.numel(), device=cu_q.device, dtype=torch.int32), lengths)
    runtime.prepare_packed_tile_plans(cu_q, cu_q.device, options)
    return {
        **model_kwargs,
        "cu_seq_lens_q": cu_q,
        "cu_seq_lens_k": cu_k,
        "max_length_q": max_q,
        "max_length_k": max_k,
        "seq_idx": seq_idx.unsqueeze(0),
    }


@register_patch("tiled_remat")
def apply_tiled_remat(model: nn.Module, ctx: LoaderContext) -> None:
    settings = ctx.spec.patches.tiled_remat
    if settings is None:
        raise ValueError("tiled_remat patch requires patches.tiled_remat configuration")
    install_packed_seq_tiled_remat(model, settings.token_budget, tile_forward=settings.tile_forward)
