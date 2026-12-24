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

"""Rungs f (was a), c and e of the vision fix ladder, applied to the trainer's Transformers Qwen3-VL tower.

Rung f (the vLLM-exact position form; rung a stays the loader's table-dtype hook): vLLM 0.35.0's position-embedding resampling (``Qwen3_VisionTransformer.fast_pos_embed_interpolate``,
``vllm/model_executor/models/qwen3_vl.py:754``). With Triton importable (CUDA) vLLM runs the fused
``_bilinear_pos_embed_kernel`` (``:196``), else ``pos_embed_interpolate_native`` (``:313``). The two differ from
Transformers' ``get_vision_interpolation_indices_and_weights`` in the index math (vLLM: ``linspace`` /
``row * fp32(h_scale)`` in fp32 on the table's device), in the weights (vLLM: ``w11 = dh*dw, w10 = dh-w11,
w01 = dw-w11, w00 = 1-dh-w01`` in fp32, cast to the table dtype; Transformers: outer products of per-axis weights)
and in the sum. On CUDA rung f runs ``triton_port`` (``vision_pos_embed_triton``, the kernel itself, ported); the torch
forms in ``POS_EMBED_FORMS`` reproduce the rest; the trainer tower is given the chosen form's embeddings through
the ``interp_indices`` / ``interp_weights`` keywords Transformers' forward reads (identity indices, unit weights:
the product by 1 and the one-term sum are exact), so the tower's own ``hidden + pos`` add stays as it is.

Rung c (and rung e, which needs it): each trainer attention module runs vLLM's own ViT attention op for the backend
vLLM's tower picks (``get_vit_attn_backend``: FLASH_ATTN -> ``vit_flash_attn_wrapper`` with vLLM's fa_version,
TRITON_ATTN -> ``vit_triton_attn_wrapper``, TORCH_SDPA -> ``vit_torch_sdpa_wrapper``), with the tower's
``cu_seqlens``, ``1/sqrt(head_dim)`` scale and the tower dtype. Each call is counted, so the recorded backend is
the one that ran.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional

import torch


def _refusal(message: str) -> Exception:
    from arctic_platform.correctness.diagnostics.vision_parity import ProbeRefusal

    return ProbeRefusal(message)


# ------------------------------------------------------------------------------------------- rung a


def fma_exact(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``a * b + c`` rounded once to *dtype* (bf16 or fp32 operands): fp64 product exact, fp64 sum round-to-odd."""
    p = a.to(torch.float64) * b.to(torch.float64)
    q = c.to(torch.float64).expand_as(p)
    s = p + q
    bb = s - p
    err = (p - (s - bb)) + (q - bb)
    even = (s.view(torch.int64) & 1) == 0
    toward = torch.where(err > 0, torch.full_like(s, float("inf")), torch.full_like(s, float("-inf")))
    s = torch.where((err != 0) & even, torch.nextafter(s, toward), s)
    return s.to(dtype)


def _native(table: torch.Tensor, t: int, h: int, w: int, side: int, m: int, dtype: torch.dtype) -> torch.Tensor:
    """``pos_embed_interpolate_native`` (qwen3_vl.py:313-378), the same ops in the same order and dtypes."""
    hidden = table.shape[1]
    device = table.device
    h_idxs = torch.linspace(0, side - 1, h, dtype=torch.float32, device=device)
    w_idxs = torch.linspace(0, side - 1, w, dtype=torch.float32, device=device)
    h_floor = h_idxs.to(torch.long)
    w_floor = w_idxs.to(torch.long)
    h_ceil = torch.clamp(h_floor + 1, max=side - 1)
    w_ceil = torch.clamp(w_floor + 1, max=side - 1)
    dh = h_idxs - h_floor
    dw = w_idxs - w_floor
    dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
    h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
    h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")
    w11 = dh_grid * dw_grid
    w10 = dh_grid - w11
    w01 = dw_grid - w11
    w00 = 1 - dh_grid - w01
    h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
    w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
    indices = (h_grid * side + w_grid).reshape(4, -1)
    weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1).to(dtype=dtype)
    embeds = table[indices]
    embeds *= weights
    combined = embeds.sum(dim=0)
    combined = combined.reshape(h // m, m, w // m, m, hidden).permute(0, 2, 1, 3, 4).reshape(1, -1, hidden)
    return combined.expand(t, -1, -1).reshape(-1, hidden).to(dtype=dtype)


def _kernel_taps(table: torch.Tensor, h: int, w: int, side: int, m: int, dtype: torch.dtype, fused_weights=False):
    """The Triton kernel's per-output index math (qwen3_vl.py:208-243), output rows in spatial-merge order."""
    device = table.device
    spatial = torch.arange(h * w, device=device)
    blocks_w = w // m
    block, local = spatial // (m * m), spatial % (m * m)
    row = (block // blocks_w) * m + local // m
    col = (block % blocks_w) * m + local % m
    # Python computes the scales in fp64; the kernel takes them as fp32 scalars.
    h_scale = torch.tensor(float(side - 1) / float(h - 1) if h > 1 else 0.0, dtype=torch.float32, device=device)
    w_scale = torch.tensor(float(side - 1) / float(w - 1) if w > 1 else 0.0, dtype=torch.float32, device=device)
    h_frac = row.to(torch.float32) * h_scale
    w_frac = col.to(torch.float32) * w_scale
    hf = torch.floor(h_frac).to(torch.int32)
    wf = torch.floor(w_frac).to(torch.int32)
    hc = torch.clamp(hf + 1, max=side - 1)
    wc = torch.clamp(wf + 1, max=side - 1)
    dh = h_frac - hf.to(torch.float32)
    dw = w_frac - wf.to(torch.float32)
    w11 = dh * dw
    if fused_weights:  # NVPTX fuses aggressively: dh - dh*dw -> fma(-dh, dw, dh), one rounding
        w10 = fma_exact(-dh, dw, dh, torch.float32)
        w01 = fma_exact(-dh, dw, dw, torch.float32)
    else:
        w10 = dh - w11
        w01 = dw - w11
    w00 = (1.0 - dh) - w01
    idx = [(hf * side + wf), (hf * side + wc), (hc * side + wf), (hc * side + wc)]
    taps = [table[i.long()] for i in idx]
    weights = [x.to(dtype)[:, None] for x in (w00, w01, w10, w11)]
    return taps, weights


def _triton_unfused(table, t, h, w, side, m, dtype):
    """Kernel indices; ``w00*e00 + w01*e01 + w10*e10 + w11*e11`` with every product and add rounded to *dtype*."""
    taps, weights = _kernel_taps(table, h, w, side, m, dtype)
    val = (weights[0] * taps[0]).to(dtype)
    for k in range(1, 4):
        val = (val + (weights[k] * taps[k]).to(dtype)).to(dtype)
    return val.repeat(t, 1)


def _fused(table, t, h, w, side, m, dtype, fused_weights=False, first=0):
    """Kernel indices; the sum contracted to FMAs: ``fma(w_f, e_f, w_o*e_o)`` for the first pair (f = *first*, o the
    other), then ``fma(wk, ek, acc)``."""
    taps, weights = _kernel_taps(table, h, w, side, m, dtype, fused_weights)
    other = 1 - first
    val = fma_exact(weights[first], taps[first], (weights[other] * taps[other]).to(dtype), dtype)
    for k in (2, 3):
        val = fma_exact(weights[k], taps[k], val, dtype)
    return val.repeat(t, 1)


def _triton_fused(table, t, h, w, side, m, dtype):
    return _fused(table, t, h, w, side, m, dtype)


def _triton_fused_weights(table, t, h, w, side, m, dtype):
    return _fused(table, t, h, w, side, m, dtype, fused_weights=True)


def _triton_fused_weights_alt(table, t, h, w, side, m, dtype):
    return _fused(table, t, h, w, side, m, dtype, fused_weights=True, first=1)


def _triton_fp32_sum(table, t, h, w, side, m, dtype):
    """Kernel indices; products and sum in fp32 from the cast weights, rounded once to *dtype*."""
    taps, weights = _kernel_taps(table, h, w, side, m, dtype)
    val = sum(weights[k].float() * taps[k].float() for k in range(4))
    return val.to(dtype).repeat(t, 1)


# The forms vLLM's resampling may take. "native" is vLLM's eager reference (CPU, no Triton); the triton_* forms are
# the candidate reference forms of the fused kernel (whether Triton's bf16 ``a*b + c`` is contracted to FMAs is a
# compiler decision; only a CUDA run against the kernel itself tells which, see ``choose_cuda_form``).
POS_EMBED_FORMS: Dict[str, Callable[..., torch.Tensor]] = {
    "native": _native,
    "triton_fused": _triton_fused,
    "triton_fused_weights": _triton_fused_weights,
    "triton_fused_weights_alt": _triton_fused_weights_alt,
    "triton_unfused": _triton_unfused,
    "triton_fp32_sum": _triton_fp32_sum,
}


def vllm_pos_embeds(table: torch.Tensor, grids, side: int, m: int, form: str) -> torch.Tensor:
    """``fast_pos_embed_interpolate`` of vLLM in *form*, all grids concatenated, in the table's dtype and device."""
    if form == "triton_port":  # rung f on CUDA: the trainer runs the port of vLLM's own fused kernel
        from arctic_platform.correctness.diagnostics.vision_pos_embed_triton import triton_pos_embed_interpolate

        fn = triton_pos_embed_interpolate
    else:
        fn = POS_EMBED_FORMS[form]
    return torch.cat([fn(table, int(t), int(h), int(w), side, m, table.dtype) for t, h, w in grids], dim=0)


def sampler_pos_embed_kernel():
    """vLLM's resampling function as its tower picks it (``HAS_TRITON``), and the name of that path."""
    from vllm.model_executor.models import qwen3_vl

    if qwen3_vl.HAS_TRITON:
        return qwen3_vl.triton_pos_embed_interpolate, "triton:_bilinear_pos_embed_kernel"
    return qwen3_vl.pos_embed_interpolate_native, "native:pos_embed_interpolate_native"


def choose_cuda_form(table: torch.Tensor, grids, side: int, m: int) -> Dict[str, Any]:
    """Run vLLM's own resampling on the trainer's table; the first form in ``POS_EMBED_FORMS`` equal to it bitwise.

    Returns ``{"form", "kernel", "bitwise", "tried"}``; refuses rung f by name when no form reproduces the kernel.
    """
    kernel, name = sampler_pos_embed_kernel()
    reference = torch.cat([kernel(table, int(t), int(h), int(w), side, m, table.dtype) for t, h, w in grids], dim=0)
    tried: Dict[str, int] = {}
    for form in POS_EMBED_FORMS:
        ours = vllm_pos_embeds(table, grids, side, m, form)
        mismatches = int((ours.view(-1) != reference.view(-1)).sum()) if ours.shape == reference.shape else -1
        tried[form] = mismatches
        if mismatches == 0:
            return {"form": form, "kernel": name, "bitwise": True, "tried": tried}
    raise _refusal(
        f"rung f: vLLM's position resampling ({name}) is a fused kernel no reference form reproduces bitwise on "
        f"this device (mismatching elements per form: {tried})"
    )


def apply_vllm_pos_embed(visual, form: str) -> Dict[str, Any]:
    """Rung f: the tower's position embeddings become vLLM's (*form*), fed through ``interp_indices/weights``.

    Replaces the loader's table-dtype hook if present. The record's ``calls`` counts forwards that took this path.
    """
    for key, hook in list(visual._forward_pre_hooks.items()):
        if getattr(hook, "__name__", "") == "cast_interpolation_weights":
            del visual._forward_pre_hooks[key]
            visual._forward_pre_hooks_with_kwargs.pop(key, None)
    record: Dict[str, Any] = {"form": form, "calls": 0}
    side = int(visual.num_grid_per_side)
    m = int(visual.config.spatial_merge_size)

    def vllm_position_embeddings(module, args, kwargs):
        grid_thw = kwargs.get("grid_thw", args[1] if len(args) > 1 else None)
        table = module.pos_embed.weight
        pos = vllm_pos_embeds(table, grid_thw.tolist(), side, m, form)
        n = pos.shape[0]
        record["calls"] += 1
        record["last"] = pos.detach()
        indices = torch.arange(n, device=table.device)[:, None]
        weights = torch.ones(n, 1, dtype=table.dtype, device=table.device)
        embedding = module.pos_embed

        def lookup(idx, _pos=pos):
            del embedding.forward  # one call only: the next forward computes its own
            return _pos[idx]

        embedding.forward = lookup
        return args, {**kwargs, "interp_indices": indices, "interp_weights": weights}

    visual.register_forward_pre_hook(vllm_position_embeddings, with_kwargs=True)
    visual._probe_pos_embed = record
    return record


# ------------------------------------------------------------------------------------------- rung c / e


def sampler_vit_backend(head_dim: int, dtype: torch.dtype, device: str) -> str:
    """The ViT attention backend vLLM's tower picks for *head_dim* and *dtype* (``get_vit_attn_backend``)."""
    if device != "cuda":
        return "TORCH_SDPA"  # MMEncoderAttention.forward_cpu runs _forward_sdpa
    from vllm.config import set_current_vllm_config

    from arctic_platform.correctness.diagnostics import vision_parity_vllm
    from vllm.model_executor.models.vision import get_vit_attn_backend

    with set_current_vllm_config(vision_parity_vllm._vllm_config()):
        return get_vit_attn_backend(head_size=head_dim, dtype=dtype).name


# Rung e's IEEE-fp32 setting for Triton's tl.dot. vLLM's TRITON_ATTN prefill kernel calls ``tl.dot(q, k)`` and
# ``tl.dot(p, v, acc)`` with no ``input_precision`` (vllm/v1/attention/ops/triton_prefill_attention.py:232,262), and
# vLLM 0.35.0 sets no TRITON_F32_DEFAULT anywhere. Triton (3.9.0: triton/language/core.py:2282-2285) then takes
# ``knobs.language.fp32_default or ("tf32" if the target supports it ...)``, and ``knobs.language.fp32_default`` is
# the environment variable TRITON_F32_DEFAULT (triton/knobs.py:498, ``env_opt_str``: read from os.environ each time
# it is accessed, i.e. when a kernel is traced / compiled). TRITON_F32_DEFAULT=ieee therefore makes every fp32
# tl.dot without input_precision IEEE fp32, with no vLLM edit. The on-disk compile cache key includes libtriton's
# cache-invalidating env vars (triton/compiler/compiler.py:245-246); that TRITON_F32_DEFAULT is among them is
# inferred from its name in libtriton's string table, not verified. Triton's in-process JIT cache key
# (triton/runtime/jit.py:611-618: specialization + options) does not hold it, so it must be set before the kernel's
# first compile in the process (a real job: in the sampler's environment at launch).
TRITON_FP32_ENV = "TRITON_F32_DEFAULT"
TRITON_FP32_IEEE = "ieee"
TRITON_FP32_PRECISIONS = ("ieee", "tf32", "tf32x3")


def triton_fp32_default() -> Optional[str]:
    """What Triton's fp32 tl.dot default is in this process: ``TRITON_F32_DEFAULT`` (lower-cased), else None (TF32)."""
    value = os.environ.get(TRITON_FP32_ENV)
    return value.strip().lower() if value else None


@contextlib.contextmanager
def triton_ieee_fp32():
    """Rung e: ``TRITON_F32_DEFAULT=ieee`` for the block (restored after); yields the env a sampler job sets."""
    previous = os.environ.get(TRITON_FP32_ENV)
    os.environ[TRITON_FP32_ENV] = TRITON_FP32_IEEE
    try:
        yield {TRITON_FP32_ENV: TRITON_FP32_IEEE}
    finally:
        if previous is None:
            os.environ.pop(TRITON_FP32_ENV, None)
        else:
            os.environ[TRITON_FP32_ENV] = previous


def attention_precision(backend: Optional[str], dtype: torch.dtype, device: str) -> Optional[str]:
    """The precision of *backend*'s attention matmuls on *dtype*: ``bf16``, ``fp16``, ``fp32``, ``tf32`` or ``ieee``.

    A bf16 / fp16 tower runs its dtype. A fp32 tower is ``fp32`` through torch's SDPA / matmul (the trainer's under the
    shipped ``fp32_vision_precision``: TF32 off). Through vLLM's TRITON_ATTN on CUDA it is what Triton's tl.dot runs for fp32 with no
    ``input_precision`` (``triton_prefill_attention.py:232,262``): ``TRITON_F32_DEFAULT`` when set (``ieee`` under rung
    e, see ``TRITON_FP32_ENV``), else ``tf32`` (Triton's default on NVIDIA); the repo's ``allow_tf32 = False`` does not
    reach Triton. FLASH_ATTN has no fp32 path. None when the backend is unknown.
    """
    if backend is None:
        return None
    names = {torch.bfloat16: "bf16", torch.float16: "fp16"}
    if dtype in names:
        return names[dtype]
    if dtype != torch.float32:
        return None
    if backend == "TRITON_ATTN" and device == "cuda":
        chosen = triton_fp32_default()
        return chosen if chosen in TRITON_FP32_PRECISIONS else "tf32" if chosen is None else f"unknown ({chosen})"
    return "fp32" if backend in ("TORCH_SDPA", "sdpa", "eager", "TRITON_ATTN") else None


def vllm_attention_kernel(backend: str, head_dim: int) -> Callable[..., torch.Tensor]:
    """``(q, k, v [1, s, h, d], cu_seqlens int32, scale) -> [1, s, h, d]`` through vLLM's own op for *backend*."""
    from vllm.v1.attention.ops import vit_attn_wrappers as ops

    if backend == "FLASH_ATTN":
        from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

        fa_version = get_flash_attn_version(head_size=head_dim)

        def run(q, k, v, cu, scale):
            max_seqlen = (cu[1:] - cu[:-1]).max().to(device="cpu", dtype=torch.int32)
            return ops.vit_flash_attn_wrapper(q, k, v, 1, False, fa_version, scale, cu, max_seqlen)

        return run
    if backend == "TRITON_ATTN":

        def run(q, k, v, cu, scale):
            max_seqlen = (cu[1:] - cu[:-1]).max().to(device="cpu", dtype=torch.int32)
            return ops.vit_triton_attn_wrapper(q, k, v, 1, scale, cu, max_seqlen, cu[1:] - cu[:-1])

        return run
    if backend == "TORCH_SDPA":

        def run(q, k, v, cu, scale):
            return ops.vit_torch_sdpa_wrapper(q, k, v, scale, cu)

        return run
    raise _refusal(f"rung c: vLLM's ViT backend {backend} has no wrapper the trainer tower can call")


# Tests replace this to drive the pinned path without vLLM's CUDA ops.
KERNEL_FACTORY: Optional[Callable[[str, int], Callable[..., torch.Tensor]]] = None


def pin_attention(visual, backend: str) -> Dict[str, Any]:
    """Every trainer attention module runs vLLM's *backend* op: Transformers' qkv and rotary, vLLM's kernel, proj.

    The record counts calls per module, so ``attn_backend_trainer`` names what ran (``ran_backend``).
    """
    import sys

    record: Dict[str, Any] = {"backend": backend, "calls": 0, "modules": 0}
    attentions: List[Any] = [m for m in visual.modules() if type(m).__name__.endswith("VisionAttention")]
    if not attentions:
        raise _refusal(f"rung c: {type(visual).__name__} has no vision attention module to pin")
    head_dim = attentions[0].head_dim
    # The tower's own modeling module's rotary (Qwen3-VL, Qwen3.5, ... each define apply_rotary_pos_emb_vision).
    rotary = getattr(sys.modules.get(type(attentions[0]).__module__), "apply_rotary_pos_emb_vision", None)
    if rotary is None:
        raise _refusal(f"rung c: {type(attentions[0]).__module__} has no apply_rotary_pos_emb_vision to keep")
    kernel = (KERNEL_FACTORY or vllm_attention_kernel)(backend, head_dim)
    for attn in attentions:

        def forward(hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, _attn=attn, **_kw):
            seq = hidden_states.shape[0]
            q, k, v = _attn.qkv(hidden_states).reshape(seq, 3, _attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            cos, sin = position_embeddings
            # Looked up per call, so rung g (which swaps the module's rotary during a forward) composes with c.
            q, k = getattr(sys.modules.get(type(_attn).__module__), "apply_rotary_pos_emb_vision", rotary)(
                q, k, cos, sin
            )
            cu = cu_seqlens.to(torch.int32)
            out = kernel(q[None].contiguous(), k[None].contiguous(), v[None].contiguous(), cu, _attn.scaling)
            record["calls"] += 1
            # What the last call gave vLLM's op (one tower forward = one call per module, every image in it).
            record["last_call"] = {
                "cu_seqlens": cu.tolist(),
                "max_seqlen": int((cu[1:] - cu[:-1]).max()) if cu.numel() > 1 else 0,
                "qkv_shape": [1, *q.shape],
                "qkv_dtype": str(q.dtype).replace("torch.", ""),
                "scale": float(_attn.scaling),
            }
            return _attn.proj(out.reshape(seq, -1).contiguous())

        attn.forward = forward
        record["modules"] += 1
    visual._probe_attention = record
    return record


def ran_backend(visual) -> Optional[str]:
    """The pinned backend if every pinned attention module ran it in the last forward(s), else None."""
    record = getattr(visual, "_probe_attention", None)
    if record and record["calls"] >= record["modules"] > 0:
        return record["backend"]
    return None
