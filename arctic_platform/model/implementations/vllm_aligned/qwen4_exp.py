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
"""The forward of vLLM's ``Qwen4ExpForConditionalGeneration`` at TP 1 under ``VLLM_BATCH_INVARIANT=1`` with
:mod:`arctic_platform.inference.vllm.qwen4_batch_invariance` (Qwen4-35B-A3B), for ``dss_compute_logprobs``.

The residual stream is ``hc_count`` streams of ``hidden_size``. Before each attention and MLP block, a gated residual
mixes them into the block's input: a grouped Gemma RMSNorm of each stream, a merged low-rank down and injection GEMM,
a SiLU, an up GEMM and a sigmoid-gated mean over the streams. After the block, its output goes back into every stream
with that stream's injection weight. vLLM defers each combine into the next block's norm (``hc_combine_norm``); this
module calls the same kernels in the same order. The attention blocks are GatedDeltaNet (Qwen3.5's, gated with a
sigmoid) and QSA (sparse attention over indexer-selected blocks); one layer adds a per-layer embedding of hashed
n-grams; the MLPs are Qwen3-Next sparse MoE blocks.

The logprobs are the sampler's values; their gradient is the stock model's (its own forward, straight-through).
"""

from __future__ import annotations

import inspect
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from arctic_platform.model.implementations.vllm_aligned import moe
from arctic_platform.model.implementations.vllm_aligned import ops
from arctic_platform.model.implementations.vllm_aligned import qwen3
from arctic_platform.model.implementations.vllm_aligned import qwen3_5
from arctic_platform.model.implementations.vllm_aligned.turn_plan import PLAN_KWARG

SUPPORTED_MODEL_TYPES = frozenset({"qwen4_moe_text"})
LOSS_MASK_KWARG = qwen3_5.LOSS_MASK_KWARG

# vLLM pads the merged down/injection weight to a multiple of 16 rows: the padding sets cuBLASLt's GEMM shape.
_DOWN_INJECT_ROW_MULTIPLE = 16


def _hc_ops() -> Any:
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return hc


def down_inject_weight(down: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
    """vLLM's merged ``input_mix_weight_down_block_inject``: the down rows, the injection rows, zero rows to a multiple
    of 16."""
    rows = down.shape[0] + inject.shape[0]
    pad = (-rows) % _DOWN_INJECT_ROW_MULTIPLE
    return torch.cat((down, inject, down.new_zeros(pad, down.shape[1])))


def _pre(xn: torch.Tensor, down: torch.Tensor, up: torch.Tensor, lowrank: int, hc_count: int):
    """The block input and injection logits from the normed streams ``xn``; ``down`` is the merged weight, or the plain
    down weight of a final mixer (no injection)."""
    hc = _hc_ops()
    projected = ops.linear(xn, down)
    if projected.shape[1] == lowrank:
        low, injection = projected, None
    else:
        low, injection, _ = projected.split((lowrank, hc_count, projected.shape[1] - lowrank - hc_count), dim=-1)
    gate = ops.linear(hc.hc_silu(low, hc_count), up)
    return hc.hc_gate_mix(xn, gate, hc_count), injection


def mix(hidden: torch.Tensor, norm: torch.Tensor, down: torch.Tensor, up: torch.Tensor, *, eps: float, lowrank: int,
        hc_count: int):  # fmt: skip
    """``GatedResidual.mix``: ``(hidden, block_input, injection)``."""
    xn = _hc_ops().grouped_gemma_rmsnorm(hidden, norm, eps, hc_count)
    return (hidden, *_pre(xn, down, up, lowrank, hc_count))


def combine_and_mix(hidden: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor | None,
                    norm: torch.Tensor, down: torch.Tensor, up: torch.Tensor, *, eps: float, lowrank: int,
                    hc_count: int):  # fmt: skip
    """``GatedResidual.combine_and_mix``: the pending combine fused with this module's norm, then its mix."""
    hidden, xn = _hc_ops().hc_combine_norm(hidden, block_output, injection, norm, eps, hc_count)
    return (hidden, *_pre(xn, down, up, lowrank, hc_count))


def combine(hidden: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor | None, hc_count: int):
    """``GatedResidual.combine``: every stream plus the block output times its injection weight."""
    return _hc_ops().hc_combine(hidden, block_output, injection, hc_count)


def ple(hidden: torch.Tensor, embeddings: torch.Tensor, kv_weight: torch.Tensor, norm_key: torch.Tensor,
        norm_query: torch.Tensor, norm_conv: torch.Tensor, eps: float, conv_weight: torch.Tensor,
        dilation: int) -> torch.Tensor:  # fmt: skip
    """vLLM's ``Qwen4ExpPLELayer`` over one sequence: ``hidden`` plus the per-layer embedding's output.

    ``embeddings`` are the token's hashed n-gram embedding rows (exact gathers), ``kv_weight`` vLLM's merged
    cat(key_proj, value_proj). The dilated short convolution runs as one prefill from a zero state.
    """
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv
    from vllm.models.qwen4_exp.common.ops.ple import ple_gate

    kv = ops.linear(embeddings, kv_weight)
    key, value = kv.split((norm_key.shape[0], kv.shape[1] - norm_key.shape[0]), dim=-1)
    gated, conv_input = ple_gate(key, value, hidden, norm_key, norm_query, norm_conv, eps)
    tokens, channels = conv_input.shape
    device = hidden.device
    # Slot 0 is vLLM's null block: the kernel skips the convolution of a request in it.
    conv_state = conv_input.new_zeros(2, channels, (conv_weight.shape[-1] - 1) * dilation)
    ple_conv(
        conv_input, gated, conv_state, conv_weight.squeeze(1).to(conv_input.dtype),
        torch.ones(1, dtype=torch.int32, device=device), hidden, mode="prefill", dilation=dilation,
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32, device=device),
        has_initial_states=torch.zeros(1, dtype=torch.bool, device=device),
    )  # fmt: skip
    return gated


def _qsa_ops() -> SimpleNamespace:
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401  (importing nvidia.qsa first is circular)
    from vllm.models.qwen4_exp.common.qsa_indexer import build_qsa_metadata
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import expand_qsa_block_indices
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_decode
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_prefill
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

    from arctic_platform.inference.vllm.qwen4_batch_invariance import pin_qsa_kernels

    pin_qsa_kernels()
    return SimpleNamespace(
        build_qsa_metadata=build_qsa_metadata, qsa_sparse_paged_attention=qsa_sparse_paged_attention,
        expand_qsa_block_indices=expand_qsa_block_indices, qsa_select_paged_decode=qsa_select_paged_decode,
        qsa_select_paged_prefill=qsa_select_paged_prefill, qsa_prepare=qsa_prepare,
    )  # fmt: skip


# One position per M-RoPE section, stored as int64 after a raw indexer key in its cache row.
_ROPE_POSITION_COLUMNS = 3 * torch.iinfo(torch.int64).bits // torch.finfo(torch.bfloat16).bits


@dataclass(frozen=True)
class QsaGeometry:
    num_heads: int
    num_kv_heads: int
    head_dim: int
    index_heads: int
    index_kv_heads: int
    index_head_dim: int
    compress_ratio: int
    token_topk: int
    eps: float
    mrope_section: tuple[int, int, int] | None
    # vLLM's K/V page; values do not depend on it, the pages only hold the row.
    page_size: int = 1088

    @property
    def q_size(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_kv_heads * self.head_dim


def qsa_projection_weight(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index_qk: torch.Tensor) -> torch.Tensor:
    """vLLM's fused ``qkv_proj``: query with its output gate, key, value, then the indexer's query and key (vLLM keeps
    the indexer projection separate only under a LoRA config)."""
    return torch.cat((q, k, v, index_qk))


def _qsa_metadata(qsa, query_start_loc, seq_lens, slots, block_table, *, storage_block_size, compress_ratio,
                  circular_buffer_size, work):  # fmt: skip
    num_tokens, device = slots.shape[0], slots.device
    num_reqs = query_start_loc.numel() - 1
    common = SimpleNamespace(num_actual_tokens=num_tokens, query_start_loc=query_start_loc, seq_lens=seq_lens,
                             slot_mapping=slots, block_table_tensor=block_table)  # fmt: skip
    k_work = None
    if work:
        rows = (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio
        k_work = torch.empty(rows, 2, dtype=torch.int32, device=device)
    token_to_req, logical_positions, visible_blocks, slot_mapping = qsa.build_qsa_metadata(
        common,
        torch.empty(num_tokens, dtype=torch.int32, device=device),
        torch.empty(num_tokens, dtype=torch.int64, device=device),
        torch.empty(num_tokens, dtype=torch.int32, device=device),
        torch.empty(num_tokens, dtype=torch.int64, device=device),
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        k_work_metadata_buffer=k_work,
        request_capacity=num_reqs if work else None,
    )
    return SimpleNamespace(token_to_req=token_to_req, logical_positions=logical_positions,
                           visible_blocks=visible_blocks, slot_mapping=slot_mapping, k_work=k_work)  # fmt: skip


def qsa_attention(hidden: torch.Tensor, positions: torch.Tensor, prompt_len: int, weight: torch.Tensor,
                  q_norm: torch.Tensor, k_norm: torch.Tensor, index_q_norm: torch.Tensor, index_k_norm: torch.Tensor,
                  o_proj: torch.Tensor, cos_sin_cache: torch.Tensor, geometry: QsaGeometry, *,
                  intermediates: dict | None = None) -> torch.Tensor:  # fmt: skip
    """vLLM's QSA layer over one sequence: its first ``prompt_len`` tokens prefilled, the rest decoded one at a time.

    ``positions`` is ``[3, tokens]`` (M-RoPE) or ``[tokens]``; ``weight`` is :func:`qsa_projection_weight`. The row
    is one request: a single ``qsa_prepare`` writes its K/V, raw indexer keys and compressed keys (vLLM writes them
    step by step, each a function of its own tokens); prompt tokens select through the prefill kernel, decoded
    tokens through the decode kernel, each as a one-token request, then one sparse attention call covers every row.
    """
    qsa, g = _qsa_ops(), geometry
    tokens, device = hidden.shape[0], hidden.device
    projected = ops.linear(hidden, weight)
    qkv, projected_qk = projected.split((2 * g.q_size + 2 * g.kv_size, projected.shape[1] - 2 * g.q_size - 2 * g.kv_size),
                                        dim=-1)  # fmt: skip
    projected_q, raw_keys = projected_qk.split((g.index_heads * g.index_head_dim, g.index_kv_heads * g.index_head_dim),
                                               dim=-1)  # fmt: skip
    pages = -(-tokens // g.page_size)
    block_table = torch.arange(pages, dtype=torch.int32, device=device)[None]
    query_start_loc = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([tokens], dtype=torch.int32, device=device)
    main_slots = torch.arange(tokens, dtype=torch.int64, device=device)
    raw = _qsa_metadata(qsa, query_start_loc, seq_lens, torch.full_like(main_slots, -1),
                        torch.zeros(1, 1, dtype=torch.int32, device=device), storage_block_size=g.compress_ratio,
                        compress_ratio=1, circular_buffer_size=g.compress_ratio, work=False)  # fmt: skip
    compressed = _qsa_metadata(qsa, query_start_loc, seq_lens, main_slots, block_table,
                               storage_block_size=g.page_size // g.compress_ratio, compress_ratio=g.compress_ratio,
                               circular_buffer_size=0, work=True)  # fmt: skip
    rope_columns = _ROPE_POSITION_COLUMNS if g.mrope_section else 0
    raw_cache = hidden.new_zeros(1, g.compress_ratio, g.index_kv_heads, g.index_head_dim + rope_columns)
    compressed_cache = hidden.new_zeros(pages, g.page_size // g.compress_ratio, g.index_kv_heads, g.index_head_dim)
    kv_cache = hidden.new_zeros(pages, g.page_size, g.num_kv_heads, 2 * g.head_dim)
    index_q = hidden.new_empty(tokens, g.index_heads, g.index_head_dim)
    query, gate = qsa.qsa_prepare(
        projected_q, raw_keys, positions, cos_sin_cache, index_q_norm, index_k_norm, g.eps, index_q, raw_cache,
        raw.slot_mapping, torch.zeros(1, 1, dtype=torch.int32, device=device), query_start_loc, raw.logical_positions,
        compressed_cache, compressed.slot_mapping, compressed.k_work, compress_ratio=g.compress_ratio,
        mrope_section=g.mrope_section, rope_pos_offset=g.index_head_dim if g.mrope_section else None, main_qkv=qkv,
        main_q_norm_weight=q_norm, main_k_norm_weight=k_norm, main_eps=g.eps, main_kv_cache=kv_cache,
        main_slot_mapping=main_slots, main_k_scale=1.0, main_v_scale=1.0,
    )  # fmt: skip
    visible = compressed.visible_blocks
    block_indices = torch.empty(tokens, g.token_topk // g.compress_ratio, dtype=torch.int32, device=device)
    if prompt_len:
        qsa.qsa_select_paged_prefill(
            index_q[:prompt_len], compressed_cache, block_table,
            torch.tensor([0, prompt_len], dtype=torch.int32, device=device), visible[:prompt_len], g.token_topk,
            g.compress_ratio, prompt_len, block_indices[:prompt_len], prompt_len,
        )  # fmt: skip
    if prompt_len < tokens:
        decoded = tokens - prompt_len
        qsa.qsa_select_paged_decode(
            index_q[prompt_len:], compressed_cache, block_table.expand(decoded, -1).contiguous(), visible[prompt_len:],
            g.token_topk, g.compress_ratio, 1, block_indices[prompt_len:],
        )  # fmt: skip
    selected = torch.empty(tokens, g.token_topk + g.compress_ratio, dtype=torch.int32, device=device)
    qsa.expand_qsa_block_indices(block_indices, compressed.logical_positions, visible, g.compress_ratio, g.token_topk,
                                 selected)  # fmt: skip
    out = query.new_empty(tokens, g.num_heads, g.head_dim)
    key_cache, value_cache = kv_cache.split(g.head_dim, dim=-1)
    qsa.qsa_sparse_paged_attention(query, key_cache, value_cache, selected, block_table,
                                   torch.zeros(tokens, dtype=torch.int32, device=device), True, out,
                                   output_gate=gate)  # fmt: skip
    if intermediates is not None:
        intermediates.update(qkv=qkv, projected_qk=projected_qk, query=query, gate=gate, selected=selected,
                             block_indices=block_indices, attention=out)  # fmt: skip
    return ops.linear(out.view(tokens, -1), o_proj)


def _text_config(model: Any) -> Any:
    config = model.config
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def _language_model(model: Any) -> Any:
    """The text backbone: ``model.model.language_model`` of the conditional-generation model, else ``model.model``."""
    return getattr(model.model, "language_model", model.model)


def check_supported_config(config: Any) -> None:
    if getattr(config, "model_type", None) not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"the vLLM-aligned Qwen4 forward covers {sorted(SUPPORTED_MODEL_TYPES)}")
    if not getattr(config, "hc_per_branch_norm", True):
        raise ValueError("the vLLM-aligned Qwen4 forward expects per-stream hyper-connection norms")
    if getattr(config, "indexer_kv_heads", 1) != 1:
        raise ValueError("the vLLM-aligned Qwen4 forward expects one QSA indexer key head")
    if getattr(config, "moe_backend", None):
        raise ValueError(
            "the vLLM-aligned Qwen4 forward covers the Qwen3-Next sparse MoE block, not a mega-MoE backend"
        )


@dataclass(frozen=True)
class Qwen4Geometry:
    hc_count: int
    hc_lowrank: int
    eps: float
    num_experts: int
    top_k: int
    norm_topk_prob: bool
    ngram_size: int
    rotary_dim: int
    rope_theta: float
    max_position: int
    conv_width: int
    prefill_chunk: int
    qsa: QsaGeometry

    @classmethod
    def from_config(cls, config: Any, *, prefill_chunk: int = 0) -> Qwen4Geometry:
        rope = dict(getattr(config, "rope_parameters", None) or {})
        mrope = rope.get("mrope_section")
        return cls(
            hc_count=config.hc_count, hc_lowrank=config.hc_lowrank, eps=config.rms_norm_eps,
            num_experts=config.num_experts, top_k=config.num_experts_per_tok,
            norm_topk_prob=bool(config.norm_topk_prob), ngram_size=config.ngram_size,
            rotary_dim=int(config.head_dim * rope.get("partial_rotary_factor", 1.0)),
            rope_theta=float(rope["rope_theta"]), max_position=config.max_position_embeddings,
            conv_width=config.linear_conv_kernel_dim, prefill_chunk=int(prefill_chunk),
            qsa=QsaGeometry(
                num_heads=config.num_attention_heads, num_kv_heads=config.num_key_value_heads, head_dim=config.head_dim,
                index_heads=config.indexer_n_heads, index_kv_heads=getattr(config, "indexer_kv_heads", 1),
                index_head_dim=config.indexer_head_dim, compress_ratio=config.indexer_compress_ratio,
                token_topk=config.indexer_budget, eps=config.rms_norm_eps,
                mrope_section=tuple(mrope) if mrope else None,
            ),
        )  # fmt: skip


def _gated_residual(module: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A gated residual's norm, down weight (merged with the injection's, as vLLM holds it) and up weight."""
    down = module.input_mix_weight_down.weight
    inject = getattr(module, "block_inject_weight", None)
    if inject is not None:
        down = down_inject_weight(down, inject.weight)
    return module.hc_norm.weight, down, module.input_mix_weight_up.weight


def _moe_block(mlp: Any, num_experts: int, ep_group: Any = None) -> Any:
    """The MoE block in transformers' layout for :func:`moe.sparse_moe_block`; the PrimeRL block's router, grouped
    experts (``w1`` gate, ``w3`` up, ``w2`` down, gathered over the expert-parallel group) and shared expert map onto
    it."""
    if not hasattr(mlp, "router"):
        return mlp
    experts, shared = mlp.experts, mlp.qwen_shared_expert
    w1, w2, w3 = (moe.full_experts(weight, num_experts, ep_group) for weight in (experts.w1, experts.w2, experts.w3))
    return SimpleNamespace(
        gate=mlp.router.gate,
        experts=SimpleNamespace(gate_up_proj=torch.cat((w1, w3), dim=1), down_proj=w2),
        shared_expert=SimpleNamespace(gate_proj=shared.w1, up_proj=shared.w3, down_proj=shared.w2),
        shared_expert_gate=mlp.shared_expert_gate,
    )


def sequence_spans(cu_seqlens: list[int], trained: torch.Tensor, prefill_chunk: int) -> list[tuple[int, int, int]]:
    """``(start, end, prefilled)`` of each packed sequence: its first ``prefilled`` tokens went through vLLM's prefill
    path and the rest were decoded one at a time.

    As :meth:`qwen3_5.GdnLayout.build`: the prompt runs through the first trained position, prefilled ``prefill_chunk``
    tokens at a time (whole when 0); a one-token last chunk has a one-token query, which vLLM runs as a decode step.
    """
    trained_positions = torch.nonzero(trained.reshape(-1).to(torch.bool), as_tuple=False).flatten().tolist()
    num_tokens = int(trained.numel())
    spans, cursor = [], 0
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        while cursor < len(trained_positions) and trained_positions[cursor] < start:
            cursor += 1
        first = trained_positions[cursor] if cursor < len(trained_positions) else num_tokens
        prompt_end = min(first + 1, end) - start
        chunk = prefill_chunk if prefill_chunk > 0 else max(prompt_end, 1)
        last_chunk = prompt_end - (max(prompt_end - 1, 0) // chunk) * chunk
        spans.append((start, end, prompt_end - 1 if last_chunk == 1 else prompt_end))
    return spans


def _cos_sin_cache(model: Any, geometry: Qwen4Geometry, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    cache = getattr(model, "_vllm_aligned_cos_sin_cache", None)
    if cache is None or cache.device != device or cache.dtype != dtype:
        cache = ops.rotary_cos_sin_cache(rotary_dim=geometry.rotary_dim, base=geometry.rope_theta,
                                         max_position=geometry.max_position, dtype=dtype, device=device)  # fmt: skip
        model._vllm_aligned_cos_sin_cache = cache
    return cache


def _ngram_embeddings(embedding: Any, token_ids: torch.Tensor, positions: torch.Tensor, spans) -> torch.Tensor:
    """Each token's hashed n-gram rows, its context starting at its sequence's start (vLLM pads it with EOS).

    The PrimeRL embedding keeps packed sequences apart by their positions; its table can be sharded across the
    expert-parallel ranks, whose lookups exchange rows, so every rank makes one lookup. transformers' embedding is
    looked up a sequence at a time.
    """
    if "position_ids" in inspect.signature(embedding.forward).parameters:
        return embedding(token_ids[None], None, position_ids=positions[None])[0]
    return torch.cat([embedding(token_ids[None, start:end], None)[0] for start, end, _ in spans])


def _ple(module: Any, hidden: torch.Tensor, token_ids: torch.Tensor, positions: torch.Tensor, spans,
         geometry: Qwen4Geometry) -> torch.Tensor:  # fmt: skip
    kv_weight = torch.cat((module.key_proj.weight, module.value_proj.weight))
    embeddings = _ngram_embeddings(module.ple_embedding, token_ids, positions, spans)
    out = []
    for start, end, _ in spans:
        out.append(ple(hidden[start:end], embeddings[start:end], kv_weight, module.norm_key.weight,
                       module.norm_query.weight, module.norm_conv.weight, geometry.eps, module.conv1d.weight,
                       geometry.ngram_size))  # fmt: skip
    return torch.cat(out)


def _qsa(attn: Any, hidden: torch.Tensor, positions: torch.Tensor, spans, cos_sin_cache: torch.Tensor,
         geometry: Qwen4Geometry) -> torch.Tensor:  # fmt: skip
    weight = qsa_projection_weight(attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
                                   attn.indexer.index_qk_proj.weight)  # fmt: skip
    out = []
    for start, end, prefilled in spans:
        rope_positions = positions[start:end]
        if geometry.qsa.mrope_section:
            rope_positions = rope_positions[None].expand(3, -1).contiguous()
        out.append(qsa_attention(hidden[start:end], rope_positions, prefilled, weight, attn.q_norm.weight,
                                 attn.k_norm.weight, attn.indexer.q_layernorm.weight, attn.indexer.k_layernorm.weight,
                                 attn.o_proj.weight, cos_sin_cache, geometry.qsa))  # fmt: skip
    return torch.cat(out)


def sampler_hidden(model: Any, token_ids: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor,
                   trained: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """The final mixer's output, the LM head's input, as vLLM computes it for the packed ``token_ids``."""
    g: Qwen4Geometry = model._vllm_aligned_geometry
    lm = _language_model(model)
    bounds = cu_seqlens.to(torch.long).tolist()
    spans = sequence_spans(bounds, trained, g.prefill_chunk)
    # The fields of qwen3_5's forward context its GatedDeltaNet reads.
    gdn: Any = SimpleNamespace(
        geometry=SimpleNamespace(tensor_parallel=1), sp_group=None, rebuild_only=False,
        gdn=qwen3_5.GdnLayout.build(cu_seqlens, trained, g.prefill_chunk, g.conv_width),
    )  # fmt: skip
    hc: dict[str, Any] = dict(eps=g.eps, lowrank=g.hc_lowrank, hc_count=g.hc_count)
    embedded = lm.embed_tokens(token_ids)
    cos_sin_cache = _cos_sin_cache(model, g, embedded.dtype, embedded.device)
    hidden = torch.cat([embedded] * g.hc_count, dim=-1)
    block_output = injection = None
    for layer in lm.layers:
        if getattr(layer, "ple", None) is not None:
            if block_output is not None:
                hidden = combine(hidden, block_output, injection, g.hc_count)
                block_output = injection = None
            hidden = _ple(layer.ple, hidden, token_ids, positions, spans, g)
        norm, down, up = _gated_residual(layer.attn_hyper_connection)
        if block_output is None:
            hidden, block_input, injection = mix(hidden, norm, down, up, **hc)
        else:
            hidden, block_input, injection = combine_and_mix(hidden, block_output, injection, norm, down, up, **hc)
        if layer.layer_type == "linear_attention":
            attention = qwen3_5._gated_delta_net(layer.linear_attn, block_input, gdn)
        else:
            attention = _qsa(layer.self_attn, block_input, positions, spans, cos_sin_cache, g)
        norm, down, up = _gated_residual(layer.mlp_hyper_connection)
        hidden, block_input, injection = combine_and_mix(hidden, attention, injection, norm, down, up, **hc)
        mlp = _moe_block(layer.mlp, g.num_experts, model._vllm_aligned_ep_group)
        block_output = moe.sparse_moe_block(mlp, block_input, g.top_k, g.norm_topk_prob, qwen3._dense_mlp)
        del mlp
    norm, down, up = _gated_residual(lm.hyper_connection_mixer)
    return combine_and_mix(hidden, block_output, injection, norm, down, up, **hc)[1]


def aligned_logprobs(model: Any, input_ids: torch.Tensor, position_ids: torch.Tensor, labels: torch.Tensor,
                     trained: torch.Tensor, *, cu_seqlens: torch.Tensor | None, temperature: float) -> torch.Tensor:  # fmt: skip
    """The sampler's logprob of each ``labels`` token, ``[tokens]`` in fp32 (-100 scores 0), without a gradient."""
    if position_ids.dim() == 3:
        position_ids = position_ids[0]
    layout = ops.PackedLayout.build(position_ids, block_size=16, cu_seqlens=cu_seqlens)
    with torch.no_grad():
        hidden = sampler_hidden(model, input_ids.reshape(-1), layout.positions, layout.cu_seqlens, trained.reshape(-1))
        return ops.lm_head_logprobs(
            hidden, model.lm_head.weight, labels.reshape(-1), temperature=temperature,
            token_chunk_size=model._vllm_aligned_token_chunk_size, fp32=model._vllm_aligned_lm_head_fp32,
        )  # fmt: skip


def _reference_logprobs(model: Any, input_ids, position_ids, labels, temperature, kwargs) -> torch.Tensor:
    """The stock model's logprobs, with their gradient: the PrimeRL model's own when its LM head computes them (a
    fused head), else from its logits; a transformers model's from its logits."""
    if getattr(model, "_vllm_aligned_stock_logprobs", False):
        out = model._vllm_aligned_stock_forward(input_ids=input_ids, position_ids=position_ids, labels=labels,
                                                temperature=temperature, dss_compute_logprobs=True, **kwargs)  # fmt: skip
        if out.get("logprobs") is not None:
            return out["logprobs"].reshape(-1).float()
        logits = out["logits"]
    else:
        logits = model._vllm_aligned_stock_forward(input_ids=input_ids, position_ids=position_ids, **kwargs).logits
    logprobs = torch.log_softmax(logits.reshape(-1, logits.shape[-1]).float() / temperature, dim=-1)
    flat = labels.reshape(-1)
    picked = logprobs.gather(1, flat.clamp(min=0)[:, None])[:, 0]
    return torch.where(flat == -100, 0.0, picked)


def _check_no_adapters(model: Any) -> None:
    """The aligned forward reads base weights only: refuse a PEFT-wrapped model rather than drop its adapters."""
    if getattr(model, "_vllm_aligned_adapters_checked", False):
        return
    if any(hasattr(module, "lora_A") for module in model.modules()):
        raise ValueError("the vLLM-aligned Qwen4 forward does not cover LoRA adapters")
    model._vllm_aligned_adapters_checked = True


def _causal_lm_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep: int | torch.Tensor = 0,
    temperature=None,
    action_masks=None,
    dss_compute_logprobs: bool = False,
    group_token_ids=None,
    **kwargs,
):
    loss_mask = kwargs.pop(LOSS_MASK_KWARG, None)
    plan = kwargs.pop(PLAN_KWARG, None)
    if not dss_compute_logprobs:
        return self._vllm_aligned_stock_forward(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs,
        )  # fmt: skip
    if inputs_embeds is not None or action_masks is not None or group_token_ids is not None or plan is not None:
        raise ValueError(
            "the vLLM-aligned Qwen4 logprobs take input_ids, without action_masks, group_token_ids or a plan"
        )
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        raise ValueError("the vLLM-aligned Qwen4 logprobs score every position; logits_to_keep is not supported")
    if labels is None or input_ids is None:
        raise ValueError("dss_compute_logprobs requires input_ids and labels")
    _check_no_adapters(self)
    if position_ids is None:
        position_ids = torch.arange(input_ids.shape[-1], device=input_ids.device).expand_as(input_ids)
    labels = labels.to(input_ids.device)
    trained = (loss_mask if loss_mask is not None else labels != -100).to(input_ids.device)
    temperature_value = qwen3._scalar_temperature(temperature)
    logprobs = aligned_logprobs(self, input_ids, position_ids, labels, trained, cu_seqlens=kwargs.get("cu_seq_lens_q"),
                                temperature=temperature_value)  # fmt: skip
    if torch.is_grad_enabled():
        reference = _reference_logprobs(self, input_ids, position_ids, labels, temperature_value, kwargs)
        logprobs = logprobs + (reference - reference.detach())
    return {"logprobs": logprobs.view(input_ids.shape)}


def apply_vllm_aligned_qwen4(model: Any, *, token_chunk_size: int, lm_head_fp32: bool = False,
                             prefill_chunk: int = 0, ep_group: Any = None) -> None:  # fmt: skip
    """Make a Qwen4-Exp model's ``dss_compute_logprobs`` forward compute the batch-invariant vLLM sampler's logprobs
    (tensor parallelism 1); their gradient is the stock model's, straight-through. With experts sharded over
    ``ep_group`` every rank gathers a layer's experts and runs all of its tokens' experts, as vLLM's one kernel does.

    ``lm_head_fp32`` computes fp32 logits as the sampler's batch-invariant fp32 LM head does. ``prefill_chunk`` is the
    sampler's ``ARCTIC_PREFILL_CHUNK_ALIGN`` with ``max_num_batched_tokens`` set to it: prompts are then prefilled that
    many tokens at a time from the sequence start, as the sampler's chunked prefill cuts them.
    """
    config = _text_config(model)
    check_supported_config(config)
    if getattr(model, "model", None) is None or getattr(model, "lm_head", None) is None:
        raise ValueError("the vLLM-aligned forward needs a causal LM with .model and .lm_head")
    if token_chunk_size < 1:
        raise ValueError("token_chunk_size must be positive")
    if prefill_chunk < 0:
        raise ValueError("prefill_chunk must be non-negative")
    ops.require_batch_invariant_env()
    qwen3_5._pin_gdn_kernels()
    model._vllm_aligned_geometry = Qwen4Geometry.from_config(config, prefill_chunk=prefill_chunk)
    model._vllm_aligned_token_chunk_size = int(token_chunk_size)
    model._vllm_aligned_lm_head_fp32 = bool(lm_head_fp32)
    model._vllm_aligned_ep_group = ep_group
    model._vllm_aligned_stock_forward = model.forward
    model._vllm_aligned_stock_logprobs = hasattr(type(model), "_decoder_prime_type")
    model._vllm_aligned_takes_loss_mask = True
    model.forward = types.MethodType(_causal_lm_forward, model)
    model._vllm_aligned = True
