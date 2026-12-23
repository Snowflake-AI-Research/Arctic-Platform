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

"""Inkling-2's sampler forward reproduced on the trainer, bitwise, with vLLM's own kernels.

The sampler is vLLM's Inkling-2 under ``VLLM_BATCH_INVARIANT=1`` and
:mod:`arctic_platform.inference.vllm.inkling2_batch_invariance`, at tensor parallelism ``T`` (8) on Hopper, serving
MXFP8 routed experts. Each sampler rank holds ``1/T`` of the heads and experts; its attention and MoE outputs are bf16
partials that the all-reduce sums in rank order (``all_reduce_batch_invariant``). Here each rank's share runs in turn
and the partials go through the same fixed-order sum.

A sequence's prompt is prefilled as the sampler prefilled it (``prefill_chunk`` tokens at a time from its start, whole
when 0). Its sampled tokens were each decoded in a step of their own; the split-KV decode kernel gives every one of
them the same bits in a single launch over the caches the prefill and one more chunk wrote. Every other operation is
per token and gives a row the same bits at any row count. The LM head is fp32 (vLLM's Inkling-2 ``head_dtype``) over
the unpadded vocabulary, soft-capped, and the logprobs are vLLM's.
"""

from __future__ import annotations

import contextlib
import os
import types
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from arctic_platform.model.implementations.vllm_aligned.qwen3_5 import LOSS_MASK_KWARG
from arctic_platform.model.implementations.vllm_aligned.turn_plan import PLAN_KWARG

SUPPORTED_MODEL_TYPES = frozenset({"inkling2"})
SAMPLER_TENSOR_PARALLEL = 8
MXFP8_BLOCK = 32
_FP8_MAX = 448.0
_KV_PAGE = 256
_CONV_PAGE = 4


def _ops() -> SimpleNamespace:
    """vLLM's Inkling-2 kernels, with the batch-invariant sampler's kernel choices pinned."""
    from vllm.model_executor.determinism.batch_invariant import _fixed_order_sum_kernel
    from vllm.models.inkling2.nvidia.ops.attention import compute_log_scaling_tau
    from vllm.models.inkling2.nvidia.ops.attention import gate_sink
    from vllm.models.inkling2.nvidia.ops.attention import rel_decode_attention
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import MODE_OUT_LSE
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import rel_attention
    from vllm.models.inkling2.nvidia.ops.linear import linear
    from vllm.models.inkling2.nvidia.ops.moe import combine
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts
    from vllm.models.inkling2.nvidia.ops.norm import rms_norm
    from vllm.models.inkling2.nvidia.ops.sconv import attention_prologue
    from vllm.models.inkling2.nvidia.ops.sconv import shift_rel_proj
    from vllm.models.inkling2.nvidia.ops.sconv import short_conv

    from arctic_platform.inference.vllm import inkling2_batch_invariance as bi

    bi.pin_inkling2_kernels()
    return SimpleNamespace(
        _fixed_order_sum_kernel=_fixed_order_sum_kernel, compute_log_scaling_tau=compute_log_scaling_tau,
        gate_sink=gate_sink, rel_decode_attention=rel_decode_attention, MODE_OUT_LSE=MODE_OUT_LSE,
        rel_attention=rel_attention, linear=linear, combine=combine, HummingExperts=HummingExperts,
        select_experts=select_experts, rms_norm=rms_norm, attention_prologue=attention_prologue,
        shift_rel_proj=shift_rel_proj, short_conv=short_conv,
    )  # fmt: skip


@contextlib.contextmanager
def sampler_blas() -> Iterator[None]:
    """The sampler's GEMM setup while the aligned forward runs: vLLM's batch-invariant mode on Hopper prefers
    cuBLASLt with a one-byte workspace (no split-K, so a row's bits do not depend on the row count) and turns off
    reduced-precision reductions. The workspace size is read once, so it has to be in the environment from the start.
    """
    if os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1":
        raise RuntimeError(
            "the vLLM-aligned Inkling-2 forward needs CUBLASLT_WORKSPACE_SIZE=1 in the trainer's environment from its"
            " start, as the sampler runs its GEMMs (DSS sets it with ARCTIC_VLLM_ALIGNED_CUBLASLT=1 in"
            " vllm_aligned_env)"
        )
    matmul = torch.backends.cuda.matmul
    saved = (torch.backends.cuda.preferred_blas_library(), matmul.allow_bf16_reduced_precision_reduction,
             matmul.allow_fp16_reduced_precision_reduction)  # fmt: skip
    torch.backends.cuda.preferred_blas_library(backend="cublaslt")
    matmul.allow_bf16_reduced_precision_reduction = (False, False)
    matmul.allow_fp16_reduced_precision_reduction = (False, False)
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(backend=saved[0])
        matmul.allow_bf16_reduced_precision_reduction = saved[1]
        matmul.allow_fp16_reduced_precision_reduction = saved[2]


@dataclass(frozen=True)
class Inkling2Geometry:
    """The sampler's shapes: per-rank head counts, its tensor parallelism, and the model's constants."""

    tensor_parallel: int
    hidden: int
    num_layers: int
    local_layers: frozenset[int]
    layers_per_block: int
    heads: int
    kv_heads: int
    head_dim: int
    swa_heads: int
    swa_kv_heads: int
    swa_head_dim: int
    d_rel: int
    rel_extent: int
    window: int
    conv_width: int
    experts: int
    top_k: int
    intermediate: int
    route_scale: float
    gate_cap: float
    up_cap: float
    qk_clip: float
    rel_clip: float
    eps: float
    vocab: int
    logit_cap: float
    tau_floor: int | None
    tau_alpha: float
    prefill_chunk: int

    @classmethod
    def from_config(cls, config: Any, *, tensor_parallel: int = SAMPLER_TENSOR_PARALLEL,
                    prefill_chunk: int = 0) -> Inkling2Geometry:  # fmt: skip
        check_supported_config(config, tensor_parallel)
        tp = tensor_parallel
        return cls(
            tensor_parallel=tp,
            hidden=config.hidden_size,
            num_layers=config.num_hidden_layers,
            local_layers=frozenset(config.local_layer_ids),
            layers_per_block=config.n_layers_per_attn_res_block,
            heads=config.num_attention_heads // tp,
            kv_heads=config.num_key_value_heads // tp,
            head_dim=config.head_dim,
            swa_heads=config.swa_num_attention_heads // tp,
            swa_kv_heads=config.swa_num_key_value_heads // tp,
            swa_head_dim=config.swa_head_dim,
            d_rel=config.d_rel,
            rel_extent=config.rel_extent,
            window=config.sliding_window_size,
            conv_width=config.sconv_kernel_size,
            experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            intermediate=config.intermediate_size,
            route_scale=float(config.route_scale),
            gate_cap=float(config.mlp_gate_softcap),
            up_cap=float(config.mlp_up_softcap),
            qk_clip=float(config.qk_l2_clip_threshold),
            rel_clip=float(config.rel_l2_clip_threshold),
            eps=float(config.rms_norm_eps),
            vocab=config.unpadded_vocab_size or config.vocab_size,
            logit_cap=float(config.final_logit_softcapping),
            tau_floor=config.log_scaling_n_floor,
            tau_alpha=float(config.log_scaling_alpha),
            prefill_chunk=prefill_chunk,
        )

    def attention_shape(self, layer: int) -> tuple[int, int, int, int]:
        """``(heads, kv_heads, head_dim, rel_extent)`` of one sampler rank's attention in ``layer``."""
        if layer in self.local_layers:
            return self.swa_heads, self.swa_kv_heads, self.swa_head_dim, self.window
        return self.heads, self.kv_heads, self.head_dim, self.rel_extent


def check_supported_config(config: Any, tensor_parallel: int) -> None:
    """Refuse a config the reproduced forward does not cover."""
    model_type = getattr(config, "model_type", None)
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"the vLLM-aligned Inkling-2 forward covers {sorted(SUPPORTED_MODEL_TYPES)}, got {model_type!r}"
        )
    tp = tensor_parallel
    for name in ("num_attention_heads", "num_key_value_heads", "swa_num_attention_heads", "swa_num_key_value_heads",
                 "n_routed_experts"):  # fmt: skip
        if getattr(config, name) % tp:
            raise ValueError(f"{name}={getattr(config, name)} does not split across tensor parallelism {tp}")
    if config.n_shared_experts:
        raise ValueError("the vLLM-aligned Inkling-2 forward covers routed experts only")
    if tp > 1 and not config.attn_res_normalize_values:
        raise ValueError("vLLM's Inkling-2 at tensor parallelism above 1 needs attn_res_normalize_values")
    if getattr(config, "loop_config", None) is not None:
        raise ValueError("the vLLM-aligned Inkling-2 forward does not cover looped layers")


def encode_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 values and UE8M0 block scales (one per :data:`MXFP8_BLOCK` inputs along the last dimension) whose product
    is ``weight``, for weights decoded from MXFP8: each block takes the smallest power of two that fits its largest
    magnitude into E4M3, which recovers the checkpoint's values times a power of two, exactly."""
    blocks = weight.float().unflatten(-1, (-1, MXFP8_BLOCK))
    amax = blocks.abs().amax(-1, keepdim=True)
    exponent = torch.ceil(torch.log2(amax / _FP8_MAX)).clamp(-127, 127)
    exponent = torch.where(amax > 0, exponent, torch.full_like(exponent, -127))
    values = (blocks * torch.exp2(-exponent)).to(torch.float8_e4m3fn)
    if not torch.equal(values.float() * torch.exp2(exponent), blocks):
        raise ValueError(
            "routed expert weights are not MXFP8 values; the sampler serves the checkpoint's MXFP8 experts"
        )
    return values.flatten(-2), (exponent[..., 0] + 127).to(torch.uint8)


def humming_experts(w13: torch.Tensor, w2: torch.Tensor, geometry: Inkling2Geometry) -> Any:
    """vLLM's Hopper MXFP8 experts (``HummingExperts``, as ``process_weights_after_loading`` builds them) for the
    experts of ``w13`` ``[E, 2 * intermediate, hidden]`` (gate and up rows interleaved, the checkpoint's layout) and
    ``w2`` ``[E, hidden, intermediate]``."""
    ops = _ops()
    weights = {name: (*encode_mxfp8(w), None) for name, w in (("w13", w13), ("w2", w2))}
    shapes = ((2 * geometry.intermediate, geometry.hidden), (geometry.hidden, geometry.intermediate))
    return ops.HummingExperts(weights, shapes, False)


def fixed_order_sum(parts: list[torch.Tensor]) -> torch.Tensor:
    """The sum of the ranks' bf16 partials as ``all_reduce_batch_invariant`` takes it: fp32, in rank order."""
    import triton

    if len(parts) == 1:
        return parts[0]
    ops = _ops()
    gathered = torch.stack([p.reshape(-1) for p in parts])
    out = torch.empty_like(parts[0])
    numel = parts[0].numel()
    ops._fixed_order_sum_kernel[(triton.cdiv(numel, 1024),)](
        gathered, out.view(-1), numel, numel, WORLD_SIZE=len(parts), BLOCK_SIZE=1024,
        LARGE=gathered.numel() > 2**31,
    )  # fmt: skip
    return out


@dataclass
class RankAttention:
    """One sampler rank's attention weights in vLLM's layout."""

    qkvr: torch.Tensor
    split: list[int]
    wo_ud: torch.Tensor
    q_scale: torch.Tensor
    r_scale: torch.Tensor
    rel_proj: torch.Tensor
    k_conv: torch.Tensor
    v_conv: torch.Tensor
    k_proj: torch.Tensor | None = None
    v_proj: torch.Tensor | None = None
    # Served LoRA factors: per qkvr slice A and this rank's rows of B; wo_ud's A columns of this rank and B.
    qkvr_lora: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    wo_lora: tuple[torch.Tensor, torch.Tensor] | None = None


QKVR_PROJECTIONS = ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv")
LORA_TARGETS = frozenset({*QKVR_PROJECTIONS, "wo_ud"})


def rank_attention(weights: dict[str, torch.Tensor], layer: int, rank: int, geometry: Inkling2Geometry,
                   dtype: torch.dtype = torch.bfloat16,
                   lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None) -> RankAttention:  # fmt: skip
    """Sampler rank ``rank``'s attention of ``layer`` from the full weights (the checkpoint's names under ``attn.``):
    its rows of each projection in ``qkvr`` (padded to a multiple of 8 rows), its columns of ``wo_ud``, its heads'
    clip scales and its KV heads' convolution taps. ``lora`` maps projections (:data:`LORA_TARGETS`) to their full
    PEFT ``(A, B, scaling)``, sharded as vLLM's merged column-parallel and row-parallel LoRA layers shard them."""
    ops = _ops()
    local = layer in geometry.local_layers
    heads, kv_heads, head_dim, _ = geometry.attention_shape(layer)
    q_size, kv_size, r_size = heads * head_dim, kv_heads * head_dim, heads * geometry.d_rel

    def rows(name: str, size: int) -> torch.Tensor:
        return weights[name][rank * size : (rank + 1) * size].to(dtype)

    split = [q_size, r_size, q_size, heads, kv_size, kv_size]
    parts = [rows("wq_du.weight", q_size), rows("wr_du.weight", r_size), rows("gate_attn.weight", q_size),
             rows("attn_sink_proj.weight", heads), rows("wk_dv.weight", kv_size), rows("wv_dv.weight", kv_size)]  # fmt: skip
    pad = -sum(split) % 8
    if pad:
        split.append(pad)
        parts.append(parts[0].new_zeros(pad, parts[0].shape[1]))
    out = RankAttention(
        qkvr=torch.cat(parts).contiguous(),
        split=split,
        wo_ud=weights["wo_ud.weight"][:, rank * q_size : (rank + 1) * q_size].to(dtype).contiguous(),
        q_scale=rows("q_l2_clip.scale", heads).contiguous(),
        r_scale=rows("rel_l2_clip.scale", heads).contiguous(),
        rel_proj=ops.shift_rel_proj(weights["rel_logits_proj.proj"].to(dtype), local),
        k_conv=torch.empty(0),
        v_conv=torch.empty(0),
    )
    for name in ("k", "v"):
        if local:
            setattr(out, f"{name}_conv", rows(f"{name}_sconv.weight", kv_size).squeeze(1).contiguous())
        else:
            static = weights[f"{name}_sconv.static_w"][:, rank * kv_size : (rank + 1) * kv_size]
            setattr(out, f"{name}_conv", static.to(dtype).contiguous())
            setattr(
                out, f"{name}_proj", rows(f"{name}_sconv.weight_proj", kv_heads * geometry.conv_width).contiguous()
            )
    if lora:
        _shard_lora(out, lora, rank, split, dtype)
    return out


def _shard_lora(out: RankAttention, lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]], rank: int,
                split: list[int], dtype: torch.dtype) -> None:  # fmt: skip
    from arctic_platform.model.implementations.vllm_aligned.lora import _served

    unknown = set(lora) - LORA_TARGETS
    if unknown:
        raise ValueError(f"vLLM's Inkling-2 serves attention LoRA on {sorted(LORA_TARGETS)}, not {sorted(unknown)}")
    ranks = {a.shape[0] for a, _, _ in lora.values()}
    if len(ranks) != 1:
        raise NotImplementedError("vllm_aligned covers one LoRA rank across a layer's attention")
    r = ranks.pop()
    if any(name in lora for name in QKVR_PROJECTIONS):
        slices = []
        for name, size in zip(QKVR_PROJECTIONS, split[:6]):
            if name in lora:
                a, b = _served(*lora[name], dtype)
                slices.append((a, b[rank * size : (rank + 1) * size].contiguous()))
            else:
                hidden = out.qkvr.shape[1]
                slices.append((out.qkvr.new_zeros(r, hidden), out.qkvr.new_zeros(size, r)))
        out.qkvr_lora = slices
    if "wo_ud" in lora:
        a, b = _served(*lora["wo_ud"], dtype)
        width = out.wo_ud.shape[1]
        out.wo_lora = (a[:, rank * width : (rank + 1) * width].contiguous(), b)


def _lora_delta(x: torch.Tensor, served: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    """vLLM's ``add_linear_lora`` delta: the adapters' update into a zeroed bf16 buffer, one column block per slice."""
    from arctic_platform.model.implementations.vllm_aligned.lora import add_lora_kernel

    zeros = x.new_zeros(x.shape[0], sum(b.shape[0] for _, b in served))
    return add_lora_kernel(zeros, x.contiguous(), served)


@dataclass
class Span:
    """A packed sequence: rows ``[start, end)``, of which the first ``prefilled`` went through the sampler's prefill
    and the rest were decoded one at a time."""

    start: int
    end: int
    prefilled: int


class _SpanCaches:
    """One sampler rank's caches for one sequence in one layer: the conv state and the paged K/V."""

    def __init__(self, length: int, head_dim: int, device: torch.device) -> None:
        conv_blocks, pages = -(-length // _CONV_PAGE), -(-length // _KV_PAGE)
        # K and V take the first two head_dim-wide columns of a conv-state row.
        self.conv = torch.zeros(conv_blocks + 1, 1, _CONV_PAGE, 2 * head_dim, dtype=torch.bfloat16, device=device)
        kv = torch.zeros(pages + 1, _KV_PAGE, 2 * head_dim, dtype=torch.bfloat16, device=device)
        shape, stride = (pages + 1, _KV_PAGE, 1, head_dim), (_KV_PAGE * 2 * head_dim, 2 * head_dim, head_dim, 1)
        self.key, self.value = kv.as_strided(shape, stride), kv.as_strided(shape, stride, head_dim)
        self.pages = max(conv_blocks, pages)


def _block_table(rows: int, pages: int, device: torch.device) -> torch.Tensor:
    """Logical block ``j`` -> physical ``j + 1`` (vLLM's block 0 is its null block)."""
    return torch.arange(1, pages + 1, dtype=torch.int32, device=device)[None].expand(rows, -1).contiguous()


def _chunk_meta(positions: torch.Tensor, pages: int) -> SimpleNamespace:
    """A chunk of one sequence (positions ``positions``, ending the cached sequence), written to the caches."""
    tokens, device = positions.shape[0], positions.device
    zeros = torch.zeros(tokens, dtype=torch.int32, device=device)
    return SimpleNamespace(
        tokens=tokens, pos=positions, table=_block_table(1, pages, device), seq_idx=zeros, query_start=zeros,
        conv_slots=(positions // _CONV_PAGE + 1) * _CONV_PAGE + positions % _CONV_PAGE,
        kv_slots=(positions // _KV_PAGE + 1) * _KV_PAGE + positions % _KV_PAGE,
        cu=torch.tensor([0, tokens], dtype=torch.int32, device=device),
        seq_lens=(positions[-1:] + 1).to(torch.int32),
    )  # fmt: skip


def _decode_meta(positions: torch.Tensor, pages: int) -> SimpleNamespace:
    """Each of ``positions`` as a one-token decode request over the caches, writing nothing."""
    tokens, device = positions.shape[0], positions.device
    every = torch.arange(tokens, dtype=torch.int32, device=device)
    skip = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    return SimpleNamespace(
        tokens=tokens, pos=positions, table=_block_table(tokens, pages, device), seq_idx=every, query_start=every,
        conv_slots=skip, kv_slots=skip, cu=torch.arange(tokens + 1, dtype=torch.int32, device=device),
        seq_lens=(positions + 1).to(torch.int32),
    )  # fmt: skip


def _prologue(w: RankAttention, caches: _SpanCaches, meta: SimpleNamespace, q, rel, k, v, k_dyn, v_dyn, tau,
              geometry: Inkling2Geometry, layer: int) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    ops = _ops()
    heads, _, head_dim, extent = geometry.attention_shape(layer)
    tokens = meta.tokens
    q_out = q.new_empty(tokens, heads, head_dim)
    rel_out = q.new_empty(tokens + 128, heads, extent + 256)
    ops.attention_prologue(
        q.view(tokens, heads, head_dim), rel.view(tokens, heads, geometry.d_rel), k, v, w.q_scale, w.r_scale, tau,
        w.rel_proj, w.k_conv, w.v_conv, k_dyn, v_dyn, caches.conv, meta.pos, meta.table, meta.seq_idx,
        meta.conv_slots, meta.query_start, caches.key, caches.value, meta.kv_slots, q_out, rel_out, meta.cu,
        meta.seq_lens, clip_threshold=geometry.qk_clip, rel_threshold=geometry.rel_clip, norm_eps=geometry.eps,
    )  # fmt: skip
    return q_out, rel_out


def _project(w: RankAttention, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor,
             local: bool) -> list[torch.Tensor]:  # fmt: skip
    """``Inkling2Attention._project``: q, r, gate, sinks, k and v."""
    linear = _ops().linear
    lora = w.qkvr_lora
    if local:
        projected = linear(x_q, w.qkvr)
        if lora is not None:
            delta = _lora_delta(x_q, lora)
            projected[:, : delta.shape[1]] += delta
        return list(projected.split(w.split, dim=-1)[:6])
    q_side, kv_size = sum(w.split[:4]), w.split[4]
    q_side_splits = [*w.split[:4], -q_side % 8]
    projected = linear(x_q, w.qkvr[: sum(q_side_splits)])
    k = linear(x_k, w.qkvr[q_side : q_side + kv_size])
    v = linear(x_v, w.qkvr[q_side + kv_size : q_side + 2 * kv_size])
    if lora is not None:
        delta = _lora_delta(x_q, lora[:4])
        projected[:, : delta.shape[1]] += delta
        k += _lora_delta(x_k, lora[4:5])
        v += _lora_delta(x_v, lora[5:6])
    q, r, gate, sinks = projected.split(q_side_splits, dim=-1)[:4]
    return [q, r, gate, sinks, k, v]


def rank_attention_output(w: RankAttention, inputs: list[torch.Tensor], positions: torch.Tensor,
                          tau: torch.Tensor | None, spans: list[Span], geometry: Inkling2Geometry,
                          layer: int) -> torch.Tensor:  # fmt: skip
    """One sampler rank's bf16 attention partial ``[tokens, hidden]`` of ``layer`` for the packed ``spans``."""
    from arctic_platform.inference.vllm import inkling2_batch_invariance as bi

    ops = _ops()
    local = layer in geometry.local_layers
    heads, kv_heads, head_dim, extent = geometry.attention_shape(layer)
    x_q = inputs[0]
    x_k, x_v = (x_q, x_q) if local else (inputs[1], inputs[2])
    q, rel, gate, sinks, k, v = _project(w, x_q, x_k, x_v, local)
    k_dyn = v_dyn = None
    if not local:
        k_dyn = bi.dynamic_taps(SimpleNamespace(dynamic=True, weight_proj=w.k_proj), x_k)
        v_dyn = bi.dynamic_taps(SimpleNamespace(dynamic=True, weight_proj=w.v_proj), x_v)
    if tau is not None and local:
        tau = None
    output = gate.new_empty(gate.shape)
    scale = head_dim**-0.5
    for span in spans:
        caches = _SpanCaches(span.end - span.start, head_dim, x_q.device)

        def run(lo: int, hi: int, meta: SimpleNamespace) -> tuple[torch.Tensor, torch.Tensor]:
            rows = slice(span.start + lo, span.start + hi)
            k_taps = None if k_dyn is None else k_dyn[rows]
            v_taps = None if v_dyn is None else v_dyn[rows]
            return _prologue(w, caches, meta, q[rows], rel[rows], k[rows], v[rows], k_taps, v_taps,
                             None if tau is None else tau[rows], geometry, layer)  # fmt: skip

        pos = positions[span.start : span.end]
        chunk = geometry.prefill_chunk if geometry.prefill_chunk > 0 else max(span.prefilled, 1)
        for lo in range(0, span.prefilled, chunk):
            hi = min(lo + chunk, span.prefilled)
            meta = _chunk_meta(pos[lo:hi], caches.pages)
            q_out, rel_out = run(lo, hi, meta)
            out = torch.empty(hi - lo, heads, head_dim, dtype=torch.float32, device=x_q.device)
            lse = torch.empty(heads, hi - lo, dtype=torch.float32, device=x_q.device)
            ops.rel_attention(q_out, caches.key, caches.value, out, lse, rel_out, block_table=meta.table,
                              cache_seqlens=meta.seq_lens, cu_seqlens_q=meta.cu, max_query_len=hi - lo,
                              softmax_scale=scale, window=extent if local else 0, num_splits=1,
                              mode=ops.MODE_OUT_LSE)  # fmt: skip
            rows = slice(span.start + lo, span.start + hi)
            ops.gate_sink(out, gate[rows], lse.t(), sinks[rows], output[rows])
        lo, hi = span.prefilled, span.end - span.start
        if hi > lo:
            # The decoded tokens' K/V and conv state, as one chunk after the prompt; then their attention as
            # one-token decode requests reading those caches.
            run(lo, hi, _chunk_meta(pos[lo:hi], caches.pages))
            meta = _decode_meta(pos[lo:hi], caches.pages)
            q_out, rel_out = run(lo, hi, meta)
            rows = slice(span.start + lo, span.start + hi)
            splits = bi.decode_attention_splits(local, hi - lo, 1, heads, kv_heads, extent)
            ops.rel_decode_attention(q_out, caches.key, caches.value, rel_out, gate[rows], sinks[rows], output[rows],
                                     block_table=meta.table, cache_seqlens=meta.seq_lens, cu_seqlens_q=meta.cu,
                                     max_query_len=1, num_actual_tokens=hi - lo, softmax_scale=scale, is_local=local,
                                     num_splits=splits)  # fmt: skip
    out = ops.linear(output, w.wo_ud)
    if w.wo_lora is not None:
        out += _lora_delta(output, [w.wo_lora])
    return out


def conv_metadata(spans: list[Span], lo: int, hi: int, device: torch.device) -> SimpleNamespace:
    """The hidden-stream convolutions' metadata for the packed rows ``[lo, hi)``: each span's rows there as one request
    of one prefill over fresh caches. A span that began before ``lo`` sees zeros before ``lo``; only rows whose taps
    all lie in ``[lo, hi)`` or after their span's start come out as the sampler's."""
    rows = hi - lo
    seq_idx = torch.empty(rows, dtype=torch.int32, device=device)
    query_start = torch.empty_like(seq_idx)
    positions = torch.empty(rows, dtype=torch.int64, device=device)
    inside = [
        (i, max(span.start, lo), min(span.end, hi))
        for i, span in enumerate(spans)
        if span.start < hi and span.end > lo
    ]
    pages = max((-(-(b - a) // _CONV_PAGE) for _, a, b in inside), default=1)
    for k, (_, a, b) in enumerate(inside):
        seq_idx[a - lo : b - lo] = k
        query_start[a - lo : b - lo] = a - lo
        positions[a - lo : b - lo] = torch.arange(b - a, device=device)
    tables = torch.arange(len(inside), dtype=torch.int32, device=device)[:, None] * pages
    tables = tables + torch.arange(1, pages + 1, dtype=torch.int32, device=device)[None]
    block = tables[seq_idx.long(), torch.div(positions, _CONV_PAGE, rounding_mode="floor")]
    return SimpleNamespace(
        pos=positions, table=tables.contiguous(), seq_idx=seq_idx, query_start=query_start,
        slots=block.to(torch.int64) * _CONV_PAGE + positions % _CONV_PAGE, blocks=len(inside) * pages + 1,
    )  # fmt: skip


def hidden_conv(x: torch.Tensor, weight: torch.Tensor, meta: SimpleNamespace, addend: torch.Tensor | None = None,
                residual: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    """``Inkling2ShortConv.forward`` over the packed rows: the static conv of ``x`` (``weight`` ``[hidden, 1, W]``),
    plus ``residual + addend`` accumulated in fp32 when given."""
    ops = _ops()
    cache = x.new_zeros(meta.blocks, 1, _CONV_PAGE, x.shape[1])
    taps = weight.squeeze(1).to(x.dtype).contiguous()
    return ops.short_conv(x, taps, cache, meta.pos, meta.table, meta.seq_idx, meta.slots, meta.query_start, 0,
                          x.shape[1], addend, residual, None)  # fmt: skip


def moe_output(x: torch.Tensor, gate_weight: torch.Tensor, gate_bias: torch.Tensor, ranks: list[Any],
               geometry: Inkling2Geometry) -> torch.Tensor:  # fmt: skip
    """The routed experts' bf16 output for ``x``: each sampler rank's experts (``ranks``: its ``HummingExperts``)
    over its slots of each token's top-k, combined per rank, then summed in rank order."""
    ops = _ops()
    local = geometry.experts // geometry.tensor_parallel
    parts = []
    for rank, experts in enumerate(ranks):
        bounds = torch.tensor([rank * local, (rank + 1) * local], dtype=torch.int32, device=x.device)
        ids, gammas, src2dst = ops.select_experts(x, gate_weight, gate_bias, geometry.top_k, geometry.route_scale,
                                                  bounds)  # fmt: skip
        down = experts(x, ids, gammas, src2dst, geometry.experts, geometry.gate_cap, geometry.up_cap)
        parts.append(ops.combine(down, src2dst, geometry.top_k, x.dtype))
    return fixed_order_sum(parts)


def moe_output_ep(x: torch.Tensor, gate_weight: torch.Tensor, gate_bias: torch.Tensor, held: Any,
                  geometry: Inkling2Geometry, ep_group: Any = None) -> torch.Tensor:  # fmt: skip
    """:func:`moe_output` with the experts split contiguously over ``ep_group`` (``held``: this rank's
    ``HummingExperts``; all of them without a group). Each routed (token, slot) row runs on its expert's rank, which
    gives it the bits the sampler's rank gives it; the down projections come back and are combined per sampler rank,
    in slot order, then summed in rank order."""
    import torch.distributed as dist

    ops = _ops()
    tokens, top_k, device = x.shape[0], geometry.top_k, x.device
    every = torch.tensor([0, geometry.experts], dtype=torch.int32, device=device)
    ids, gammas, _ = ops.select_experts(x, gate_weight, gate_bias, top_k, geometry.route_scale, every)
    flat = ids.reshape(-1).long()
    ep = 1 if ep_group is None else dist.get_world_size(ep_group)
    per_rank = geometry.experts // ep
    owner = torch.div(flat, per_rank, rounding_mode="floor")
    slots = torch.argsort(owner, stable=True)
    rows, weights, local = (
        x[torch.div(slots, top_k, rounding_mode="floor")],
        gammas[slots],
        flat[slots] - owner[slots] * per_rank,
    )
    if ep > 1:
        send = torch.bincount(owner, minlength=ep)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ep_group)
        send_sizes, recv_sizes = send.tolist(), recv.tolist()

        def exchange(t: torch.Tensor) -> torch.Tensor:
            out = t.new_empty(sum(recv_sizes), *t.shape[1:])
            dist.all_to_all_single(out, t.contiguous(), recv_sizes, send_sizes, group=ep_group)
            return out

        rows, weights, local = exchange(rows), exchange(weights), exchange(local)
    count = rows.shape[0]
    down = rows.new_empty(count, x.shape[1])
    if count:
        down = held(rows, local.to(torch.int32)[:, None].contiguous(), weights.contiguous(),
                    torch.arange(count, dtype=torch.int32, device=device), geometry.experts, geometry.gate_cap,
                    geometry.up_cap)  # fmt: skip
    if ep > 1:
        back = down.new_empty(len(slots), x.shape[1])
        dist.all_to_all_single(back, down.contiguous(), send_sizes, recv_sizes, group=ep_group)
        down = back
    by_slot = x.new_empty(tokens * top_k, x.shape[1])
    by_slot[slots] = down
    group = geometry.experts // geometry.tensor_parallel
    index = torch.arange(tokens * top_k, dtype=torch.int32, device=device)
    sampler_rank = torch.div(flat, group, rounding_mode="floor")
    parts = [ops.combine(by_slot, torch.where(sampler_rank == r, index, -1), top_k, x.dtype)
             for r in range(geometry.tensor_parallel)]  # fmt: skip
    return fixed_order_sum(parts)


def attn_res(stack: torch.Tensor, last: torch.Tensor, addend: torch.Tensor | None, queries: torch.Tensor,
             norm_weight: torch.Tensor, geometry: Inkling2Geometry) -> torch.Tensor:  # fmt: skip
    """vLLM's block attention-residual mix (``Inkling2Model._mix``): ``queries`` are the fp32 pseudo-queries as vLLM
    loads them (scaled by ``hidden**-0.5``), ``norm_weight`` ``[queries, hidden]``."""
    from arctic_platform.inference.vllm import inkling2_batch_invariance as bi

    _ops()
    return bi.attn_res(stack, last, addend, queries, norm_weight, geometry.eps, True)


def served_query(query: torch.Tensor, geometry: Inkling2Geometry) -> torch.Tensor:
    """An attention-residual pseudo-query as vLLM holds it: fp32, ``[queries, hidden]``, times ``hidden**-0.5``."""
    return query.float().reshape(-1, geometry.hidden).clone().mul_(geometry.hidden**-0.5)


@dataclass
class LayerWeights:
    """One decoder layer's weights for :func:`decoder_layer`."""

    attention: list[RankAttention]
    attn_norm: torch.Tensor
    attn_query: torch.Tensor | None
    mlp_norm: torch.Tensor
    mlp_query: torch.Tensor
    attn_sconv: torch.Tensor
    mlp_sconv: torch.Tensor
    gate_weight: torch.Tensor
    gate_bias: torch.Tensor
    experts: list[Any]


@dataclass
class Sequence:
    """The packed rows one forward covers, and where this rank's rows sit in them.

    Under sequence parallelism a rank holds rows ``[lo, hi)`` of the ``length`` packed rows (equal shards, in rank
    order) and runs sampler ranks ``sampler_ranks`` of the attention over all of them."""

    spans: list[Span]
    positions: torch.Tensor
    tau: torch.Tensor | None
    lo: int
    hi: int
    halo: int
    conv_meta: SimpleNamespace
    sampler_ranks: range
    sp_group: Any = None
    ep_group: Any = None

    @classmethod
    def build(cls, spans: list[Span], positions: torch.Tensor, geometry: Inkling2Geometry, *, sp_group: Any = None,
              ep_group: Any = None) -> Sequence:  # fmt: skip
        """``positions`` cover every packed row (all shards)."""
        import torch.distributed as dist

        length = positions.shape[0]
        sp, rank = (1, 0) if sp_group is None else (dist.get_world_size(sp_group), dist.get_rank(sp_group))
        if geometry.tensor_parallel % sp or length % sp:
            raise ValueError(f"sequence parallelism {sp} must divide the sampler's tensor parallelism "
                             f"{geometry.tensor_parallel} and the {length} packed rows")  # fmt: skip
        shard, per_rank = length // sp, geometry.tensor_parallel // sp
        lo, hi = rank * shard, (rank + 1) * shard
        halo = min(geometry.conv_width - 1, lo)
        if sp > 1 and shard < geometry.conv_width - 1:
            raise ValueError(
                f"a {shard}-row shard is shorter than the convolutions' {geometry.conv_width - 1}-row halo"
            )
        return cls(
            spans=spans, positions=positions, tau=tau(positions, geometry), lo=lo, hi=hi, halo=halo,
            conv_meta=conv_metadata(spans, lo - halo, hi, positions.device),
            sampler_ranks=range(rank * per_rank, (rank + 1) * per_rank), sp_group=sp_group, ep_group=ep_group,
        )  # fmt: skip


def _group_size(group: Any) -> int:
    import torch.distributed as dist

    return 1 if group is None else dist.get_world_size(group)


def _gather_rows(x: torch.Tensor, group: Any) -> torch.Tensor:
    """Every sequence-parallel shard's rows of ``x`` (``[rows, ...]``), in rank order."""
    import torch.distributed as dist

    if _group_size(group) == 1:
        return x
    out = x.new_empty(x.shape[0] * _group_size(group), *x.shape[1:])
    dist.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


def _reduce_shard(parts: list[torch.Tensor], seq: Sequence) -> torch.Tensor:
    """This shard's rows of the fixed-order sum of all sampler ranks' partials, from this rank's ranks' partials
    (``parts``, over every row)."""
    import torch.distributed as dist

    sp = _group_size(seq.sp_group)
    if sp == 1:
        return fixed_order_sum(parts)
    shard = seq.hi - seq.lo
    local = torch.stack(parts)  # [ranks here, length, hidden]
    send = local.unflatten(1, (sp, shard)).transpose(0, 1).contiguous()  # [sp, ranks here, shard, hidden]
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=seq.sp_group)
    return fixed_order_sum(list(recv.flatten(0, 1)))


def _with_halo(x: torch.Tensor, seq: Sequence, width: int) -> torch.Tensor:
    """``x`` (this shard's rows) after the previous shard's last ``seq.halo`` rows; every rank shares its last
    ``width`` rows."""
    import torch.distributed as dist

    if _group_size(seq.sp_group) == 1:
        return x
    tails = x.new_empty(_group_size(seq.sp_group), width, *x.shape[1:])
    dist.all_gather_into_tensor(tails, x[-width:].contiguous(), group=seq.sp_group)
    if seq.halo == 0:
        return x
    return torch.cat((tails[dist.get_rank(seq.sp_group) - 1, width - seq.halo :], x))


def shard_conv(x: torch.Tensor, weight: torch.Tensor, seq: Sequence, addend: torch.Tensor | None = None,
               residual: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    """:func:`hidden_conv` over this shard's rows, its taps reaching into the previous shard."""
    halo = seq.halo

    def pad(t: torch.Tensor | None) -> torch.Tensor | None:
        return t if t is None or halo == 0 else torch.cat((t.new_zeros(halo, *t.shape[1:]), t))

    out = hidden_conv(_with_halo(x, seq, weight.shape[-1] - 1), weight, seq.conv_meta, pad(addend), pad(residual))
    return out[halo:]


def decoder_layer(stack: torch.Tensor, num_blocks: int, layer: int, weights: LayerWeights, seq: Sequence,
                  geometry: Inkling2Geometry) -> int:  # fmt: skip
    """``Inkling2Model.forward``'s layer on the plain all-reduce path, in place on the residual ``stack``
    ``[blocks + 1, shard rows, hidden]``; returns the completed block count. ``weights.attention`` holds the
    attention of ``seq.sampler_ranks``; ``weights.experts`` this rank's experts (all of them without
    ``seq.ep_group``)."""
    ops = _ops()
    partial = stack[num_blocks]
    if layer == 0:
        inputs = [ops.rms_norm(partial, weights.attn_norm[j], geometry.eps, torch.bfloat16)
                  for j in range(weights.attn_norm.shape[0])]  # fmt: skip
    else:
        assert weights.attn_query is not None
        inputs = list(attn_res(stack[:num_blocks], partial, None, weights.attn_query, weights.attn_norm, geometry))
    inputs = [_gather_rows(x.contiguous(), seq.sp_group) for x in inputs]
    parts = [rank_attention_output(w, inputs, seq.positions, seq.tau, seq.spans, geometry, layer)
             for w in weights.attention]  # fmt: skip
    del inputs
    attn_out = shard_conv(_reduce_shard(parts, seq), weights.attn_sconv, seq)
    first = layer % geometry.layers_per_block == 0
    if first:
        mlp_in = attn_res(stack[: num_blocks + 1], attn_out, None, weights.mlp_query, weights.mlp_norm, geometry)
    else:
        mlp_in = attn_res(stack[:num_blocks], partial, attn_out, weights.mlp_query, weights.mlp_norm, geometry)
    routed = moe_output_ep(mlp_in[0].contiguous(), weights.gate_weight, weights.gate_bias, weights.experts, geometry,
                           seq.ep_group)  # fmt: skip
    update = shard_conv(routed, weights.mlp_sconv, seq, attn_out, None if first else partial)
    stack[num_blocks + first].copy_(update)
    return num_blocks + first


def tau(positions: torch.Tensor, geometry: Inkling2Geometry) -> torch.Tensor | None:
    """The full layers' fp32 log-scaling of q and r (``Inkling2Model._log_scaling_tau``)."""
    if geometry.tau_floor is None:
        return None
    return _ops().compute_log_scaling_tau(positions, geometry.tau_floor, geometry.tau_alpha)


def embed(token_ids: torch.Tensor, embedding: torch.Tensor, norm_weight: torch.Tensor,
          geometry: Inkling2Geometry) -> torch.Tensor:  # fmt: skip
    """``embed_input_ids``: the embedding rows, RMS-normalized."""
    rows = torch.nn.functional.embedding(token_ids, embedding.to(torch.bfloat16))
    return _ops().rms_norm(rows, norm_weight.to(torch.bfloat16), geometry.eps)


def final_hidden(stack: torch.Tensor, num_blocks: int, output_query: torch.Tensor, norm_weight: torch.Tensor,
                 geometry: Inkling2Geometry) -> torch.Tensor:  # fmt: skip
    """The final mix through the final norm: the LM head's input."""
    return attn_res(stack[:num_blocks], stack[num_blocks], None, output_query, norm_weight, geometry)[0]


def head_logprobs(hidden: torch.Tensor, lm_head: torch.Tensor, labels: torch.Tensor, geometry: Inkling2Geometry, *,
                  temperature: float = 1.0, token_chunk_size: int = 1024) -> torch.Tensor:  # fmt: skip
    """The sampler's logprob of each ``labels`` token (valid ids): each rank's fp32 logits over its rows of the padded
    vocabulary (``lm_head``, all rows), gathered, cut to the unpadded vocabulary, soft-capped and divided by the
    temperature, then vLLM's log-softmax."""
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    shards = lm_head.to(torch.bfloat16).chunk(geometry.tensor_parallel)
    out = torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device)
    for start in range(0, hidden.shape[0], token_chunk_size):
        rows = hidden[start : start + token_chunk_size]
        logits = torch.cat([torch.mm(rows, shard.t(), out_dtype=torch.float32) for shard in shards], dim=-1)
        logits = logits[:, : geometry.vocab]
        logits.div_(geometry.logit_cap).tanh_().mul_(geometry.logit_cap)
        if temperature != 1.0:
            logits = logits / torch.tensor(temperature, dtype=torch.float32, device=logits.device)
        out[start : start + rows.shape[0]] = compute_token_logprobs(
            logits, labels[start : start + rows.shape[0], None]
        )[:, 0]
    return out


# The trainer's model (``Inkling2ForCausalLMPrimeRL``).


def _attention_tensors(attn: Any) -> dict[str, torch.Tensor]:
    """An ``Inkling2Attention``'s base weights under the checkpoint's names."""
    out = {f"{name}.weight": getattr(attn, name).weight
           for name in ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv", "wo_ud")}  # fmt: skip
    out.update({"q_l2_clip.scale": attn.q_l2_clip.scale, "rel_l2_clip.scale": attn.rel_l2_clip.scale,
                "rel_logits_proj.proj": attn.rel_logits_proj.proj})  # fmt: skip
    for name in ("k", "v"):
        conv = getattr(attn, f"{name}_sconv")
        if hasattr(conv, "static_w"):
            out[f"{name}_sconv.static_w"], out[f"{name}_sconv.weight_proj"] = conv.static_w, conv.weight_proj
        else:
            out[f"{name}_sconv.weight"] = conv.weight
    return out


def _attention_lora(attn: Any) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None:
    """The active PEFT LoRA ``(A, B, scaling)`` of each attention projection that has one."""
    from arctic_platform.model.implementations.vllm_aligned import lora

    found = {name: lora.adapter(getattr(attn, name)) for name in sorted(LORA_TARGETS)}
    return {name: factors for name, factors in found.items() if factors is not None} or None


def _held_experts(model: Any, index: int, mlp: Any, geometry: Inkling2Geometry) -> Any:
    """This rank's routed experts of layer ``index`` in vLLM's MXFP8 layout, rebuilt when their weights change."""
    from arctic_platform.model.implementations.moe.layers.moe import _maybe_to_local

    experts = mlp.experts
    w1, w2, w3 = (_maybe_to_local(experts.w1), _maybe_to_local(experts.w2), _maybe_to_local(experts.w3))
    key = tuple((w.data_ptr(), w._version) for w in (w1, w2, w3))
    cached = model._vllm_aligned_experts.get(index)
    if cached is None or cached[0] != key:
        w13 = torch.stack((w1, w3), dim=2).flatten(1, 2)
        cached = (key, humming_experts(w13.to(torch.bfloat16), w2.to(torch.bfloat16), geometry))
        model._vllm_aligned_experts[index] = cached
    return cached[1]


def _layer_weights(model: Any, index: int, seq: Sequence, geometry: Inkling2Geometry) -> LayerWeights:
    lm = model.model
    layer = lm.layers[index]
    tensors, lora = _attention_tensors(layer.attn), _attention_lora(layer.attn)
    norms = [layer.attn_norm] if layer.is_local else [layer.q_input_norm, layer.k_input_norm, layer.v_input_norm]
    queries = lm.attn_res
    return LayerWeights(
        attention=[rank_attention(tensors, index, rank, geometry, lora=lora) for rank in seq.sampler_ranks],
        attn_norm=torch.stack([norm.weight.to(torch.bfloat16) for norm in norms]),
        attn_query=None if index == 0 else served_query(queries.attn_queries[index - 1], geometry),
        mlp_norm=layer.mlp_norm.weight.to(torch.bfloat16)[None].contiguous(),
        mlp_query=served_query(queries.mlp_queries[index], geometry),
        attn_sconv=layer.attn_sconv.weight,
        mlp_sconv=layer.mlp_sconv.weight,
        gate_weight=layer.mlp.gate.weight.to(torch.bfloat16).contiguous(),
        gate_bias=layer.mlp.gate.bias.float().contiguous(),
        experts=_held_experts(model, index, layer.mlp, geometry),
    )


def sampler_hidden(model: Any, token_ids: torch.Tensor, seq: Sequence) -> torch.Tensor:
    """The final norm's output for this shard's ``token_ids``: the LM head's input as the sampler computes it."""
    g: Inkling2Geometry = model._vllm_aligned_geometry
    lm = model.model
    stack = token_ids.new_empty(-(-g.num_layers // g.layers_per_block) + 1, token_ids.shape[0], g.hidden,
                                dtype=torch.bfloat16)  # fmt: skip
    stack[0].copy_(embed(token_ids, lm.embed_tokens.weight, lm.embed_norm.weight, g))
    num_blocks = 0
    for index in range(g.num_layers):
        num_blocks = decoder_layer(stack, num_blocks, index, _layer_weights(model, index, seq, g), seq, g)
    return final_hidden(stack, num_blocks, served_query(lm.attn_res.output_query, g),
                        lm.norm.weight.to(torch.bfloat16)[None].contiguous(), g)  # fmt: skip


def sequence(model: Any, position_ids: torch.Tensor, trained: torch.Tensor) -> Sequence:
    """The packed rows of this forward from this shard's ``position_ids`` and ``trained`` positions, gathered over the
    sequence-parallel group."""
    from arctic_platform.model.implementations.vllm_aligned import ops
    from arctic_platform.model.implementations.vllm_aligned.qwen4_exp import sequence_spans

    g: Inkling2Geometry = model._vllm_aligned_geometry
    sp_group = model.model._sp_group
    positions = _gather_rows(position_ids.reshape(-1).to(torch.long), sp_group)
    trained = _gather_rows(trained.reshape(-1).to(torch.bool), sp_group)
    if int(positions[0]) != 0:
        raise ValueError("the vLLM-aligned Inkling-2 forward needs every packed sequence from its first token")
    layout = ops.PackedLayout.build(positions[None], block_size=16)
    bounds = layout.cu_seqlens.to(torch.long).tolist()
    spans = [Span(start, end, prefilled) for start, end, prefilled in sequence_spans(bounds, trained, g.prefill_chunk)]
    return Sequence.build(spans, positions, g, sp_group=sp_group, ep_group=model._vllm_aligned_ep_group)


def aligned_logprobs(model: Any, input_ids: torch.Tensor, position_ids: torch.Tensor, labels: torch.Tensor,
                     trained: torch.Tensor, *, temperature: float) -> torch.Tensor:  # fmt: skip
    """The sampler's logprob of each of this shard's ``labels`` tokens, ``[tokens]`` in fp32 (-100 scores 0), without
    a gradient."""
    with torch.no_grad(), sampler_blas():
        seq = sequence(model, position_ids, trained)
        hidden = sampler_hidden(model, input_ids.reshape(-1), seq)
        flat = labels.reshape(-1)
        logprobs = head_logprobs(hidden, model.lm_head.weight, flat.clamp(min=0), model._vllm_aligned_geometry,
                                 temperature=temperature, token_chunk_size=model._vllm_aligned_token_chunk_size)  # fmt: skip
        return torch.where(flat == -100, 0.0, logprobs)


def _check_adapters(model: Any) -> None:
    """The sampler serves Inkling-2 LoRA on the attention projections only (its MXFP8 experts take none)."""
    if getattr(model, "_vllm_aligned_adapters_checked", False):
        return
    for name, module in model.named_modules():
        if getattr(module, "lora_A", None) and (
            ".attn." not in f".{name}" or name.rsplit(".", 1)[-1] not in LORA_TARGETS
        ):
            raise ValueError(f"the vLLM-aligned Inkling-2 forward covers attention LoRA on {sorted(LORA_TARGETS)}; "
                             f"{name} has an adapter")  # fmt: skip
    model._vllm_aligned_adapters_checked = True


def _causal_lm_forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None,
                       use_cache=None, logits_to_keep=0, temperature=None, action_masks=None,
                       dss_compute_logprobs=False, group_token_ids=None, **kwargs):  # fmt: skip
    from arctic_platform.model.implementations.vllm_aligned import qwen3

    loss_mask = kwargs.pop(LOSS_MASK_KWARG, None)
    plan = kwargs.pop(PLAN_KWARG, None)
    if not dss_compute_logprobs:
        return self._vllm_aligned_stock_forward(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs,
        )  # fmt: skip
    if inputs_embeds is not None or action_masks is not None or group_token_ids is not None or plan is not None:
        raise ValueError(
            "the vLLM-aligned Inkling-2 logprobs take input_ids, without action_masks, group_token_ids or a plan"
        )
    if kwargs.get("pixel_values") is not None:
        raise ValueError("the vLLM-aligned Inkling-2 logprobs cover text only")
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        raise ValueError("the vLLM-aligned Inkling-2 logprobs score every position; logits_to_keep is not supported")
    if labels is None or input_ids is None or position_ids is None:
        raise ValueError("dss_compute_logprobs requires input_ids, position_ids and labels")
    _check_adapters(self)
    labels = labels.to(input_ids.device)
    trained = (loss_mask if loss_mask is not None else labels != -100).to(input_ids.device)
    temperature_value = qwen3._scalar_temperature(temperature)
    logprobs = aligned_logprobs(self, input_ids, position_ids, labels, trained, temperature=temperature_value)
    if torch.is_grad_enabled():
        out = self._vllm_aligned_stock_forward(input_ids=input_ids, attention_mask=attention_mask,
                                               position_ids=position_ids, labels=labels, temperature=temperature,
                                               dss_compute_logprobs=True, **kwargs)  # fmt: skip
        reference = out["logprobs"].reshape(-1).float()
        logprobs = logprobs + (reference - reference.detach())
    return {"logprobs": logprobs.view(input_ids.shape)}


def apply_vllm_aligned_inkling2(model: Any, *, token_chunk_size: int, prefill_chunk: int = 0,
                                tensor_parallel: int = SAMPLER_TENSOR_PARALLEL, ep_group: Any = None) -> None:  # fmt: skip
    """Make an ``Inkling2ForCausalLMPrimeRL``'s ``dss_compute_logprobs`` forward compute the batch-invariant vLLM
    sampler's logprobs (``tensor_parallel`` ranks, MXFP8 experts); their gradient is the stock model's,
    straight-through. Its sequence-parallel group (``model.model._sp_group``) splits the sampler ranks' attention,
    ``ep_group`` the routed experts (contiguous blocks per rank).

    ``prefill_chunk`` is the sampler's ``ARCTIC_PREFILL_CHUNK_ALIGN`` with ``max_num_batched_tokens`` set to it: prompts
    are then prefilled that many tokens at a time from the sequence start, as the sampler's chunked prefill cuts them.
    """
    from arctic_platform.model.implementations.vllm_aligned import ops

    if getattr(model, "model", None) is None or getattr(model, "lm_head", None) is None:
        raise ValueError("the vLLM-aligned forward needs a causal LM with .model and .lm_head")
    if token_chunk_size < 1:
        raise ValueError("token_chunk_size must be positive")
    if prefill_chunk < 0:
        raise ValueError("prefill_chunk must be non-negative")
    if model.lm_head.weight.shape[0] % tensor_parallel:
        raise ValueError(
            f"the {model.lm_head.weight.shape[0]}-row LM head does not split across {tensor_parallel} ranks"
        )
    ops.require_batch_invariant_env()
    model._vllm_aligned_geometry = Inkling2Geometry.from_config(model.config, tensor_parallel=tensor_parallel,
                                                                prefill_chunk=prefill_chunk)  # fmt: skip
    model._vllm_aligned_token_chunk_size = int(token_chunk_size)
    model._vllm_aligned_ep_group = ep_group
    model._vllm_aligned_experts = {}
    model._vllm_aligned_stock_forward = model.forward
    model._vllm_aligned_takes_loss_mask = True
    model.forward = types.MethodType(_causal_lm_forward, model)
    model._vllm_aligned = True
