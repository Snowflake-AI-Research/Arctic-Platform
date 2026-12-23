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

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

SUPPORTED_MODEL_TYPES = frozenset({"inkling2"})
SAMPLER_TENSOR_PARALLEL = 8
MXFP8_BLOCK = 32
_FP8_MAX = 448.0
_KV_PAGE = 256
_CONV_PAGE = 4
# Covers the attention prologue's K/V streams; the kernels read the cache through its strides.
_CONV_STATE_WIDTH = 16384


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
    return SimpleNamespace(**{k: v for k, v in locals().items()})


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
        raise ValueError(f"the vLLM-aligned Inkling-2 forward covers {sorted(SUPPORTED_MODEL_TYPES)}, got {model_type!r}")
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
        raise ValueError("routed expert weights are not MXFP8 values; the sampler serves the checkpoint's MXFP8 experts")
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


def rank_attention(weights: dict[str, torch.Tensor], layer: int, rank: int, geometry: Inkling2Geometry,
                   dtype: torch.dtype = torch.bfloat16) -> RankAttention:  # fmt: skip
    """Sampler rank ``rank``'s attention of ``layer`` from the full weights (the checkpoint's names under ``attn.``):
    its rows of each projection in ``qkvr`` (padded to a multiple of 8 rows), its columns of ``wo_ud``, its heads'
    clip scales and its KV heads' convolution taps."""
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
            setattr(out, f"{name}_proj", rows(f"{name}_sconv.weight_proj", kv_heads * geometry.conv_width).contiguous())
    return out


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
        self.conv = torch.zeros(conv_blocks + 1, 1, _CONV_PAGE, _CONV_STATE_WIDTH, dtype=torch.bfloat16, device=device)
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
    if local:
        return list(linear(x_q, w.qkvr).split(w.split, dim=-1)[:6])
    q_side, kv_size = sum(w.split[:4]), w.split[4]
    q_side_splits = [*w.split[:4], -q_side % 8]
    q, r, gate, sinks = linear(x_q, w.qkvr[: sum(q_side_splits)]).split(q_side_splits, dim=-1)[:4]
    k = linear(x_k, w.qkvr[q_side : q_side + kv_size])
    v = linear(x_v, w.qkvr[q_side + kv_size : q_side + 2 * kv_size])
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
            dyn = (None, None) if local else (k_dyn[rows], v_dyn[rows])
            return _prologue(w, caches, meta, q[rows], rel[rows], k[rows], v[rows], *dyn,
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
    return ops.linear(output, w.wo_ud)


def conv_metadata(positions: torch.Tensor, spans: list[Span]) -> SimpleNamespace:
    """The hidden-stream convolutions' metadata: every span as one request of one prefill over fresh caches."""
    device = positions.device
    seq_idx = torch.empty(positions.shape[0], dtype=torch.int32, device=device)
    query_start = torch.empty_like(seq_idx)
    pages = 0
    for i, span in enumerate(spans):
        seq_idx[span.start : span.end] = i
        query_start[span.start : span.end] = span.start
        pages = max(pages, -(-(span.end - span.start) // _CONV_PAGE))
    tables = torch.arange(len(spans), dtype=torch.int32, device=device)[:, None] * pages
    tables = tables + torch.arange(1, pages + 1, dtype=torch.int32, device=device)[None]
    block = tables[seq_idx.long(), torch.div(positions, _CONV_PAGE, rounding_mode="floor")]
    return SimpleNamespace(
        pos=positions, table=tables.contiguous(), seq_idx=seq_idx, query_start=query_start,
        slots=block.to(torch.int64) * _CONV_PAGE + positions % _CONV_PAGE, blocks=len(spans) * pages + 1,
    )  # fmt: skip


def hidden_conv(x: torch.Tensor, weight: torch.Tensor, meta: SimpleNamespace, addend: torch.Tensor | None = None,
                residual: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    """``Inkling2ShortConv.forward`` over the packed rows: the static conv of ``x`` (``weight`` ``[hidden, 1, W]``),
    plus ``residual + addend`` accumulated in fp32 when given."""
    ops = _ops()
    cache = x.new_zeros(meta.blocks, 1, _CONV_PAGE, _CONV_STATE_WIDTH)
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


def decoder_layer(stack: torch.Tensor, num_blocks: int, layer: int, weights: LayerWeights, positions: torch.Tensor,
                  tau: torch.Tensor | None, spans: list[Span], conv_meta: SimpleNamespace,
                  geometry: Inkling2Geometry) -> int:  # fmt: skip
    """``Inkling2Model.forward``'s layer on the plain all-reduce path, in place on the residual ``stack``
    ``[blocks + 1, tokens, hidden]``; returns the completed block count."""
    ops = _ops()
    partial = stack[num_blocks]
    if layer == 0:
        inputs = [ops.rms_norm(partial, weights.attn_norm[j], geometry.eps, torch.bfloat16)
                  for j in range(weights.attn_norm.shape[0])]  # fmt: skip
    else:
        assert weights.attn_query is not None
        inputs = list(attn_res(stack[:num_blocks], partial, None, weights.attn_query, weights.attn_norm, geometry))
    parts = [rank_attention_output(w, inputs, positions, tau, spans, geometry, layer) for w in weights.attention]
    attn_out = hidden_conv(fixed_order_sum(parts), weights.attn_sconv, conv_meta)
    first = layer % geometry.layers_per_block == 0
    if first:
        mlp_in = attn_res(stack[: num_blocks + 1], attn_out, None, weights.mlp_query, weights.mlp_norm, geometry)
    else:
        mlp_in = attn_res(stack[:num_blocks], partial, attn_out, weights.mlp_query, weights.mlp_norm, geometry)
    routed = moe_output(mlp_in[0].contiguous(), weights.gate_weight, weights.gate_bias, weights.experts, geometry)
    update = hidden_conv(routed, weights.mlp_sconv, conv_meta, attn_out, None if first else partial)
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
        out[start : start + rows.shape[0]] = compute_token_logprobs(logits, labels[start : start + rows.shape[0], None])[:, 0]
    return out
