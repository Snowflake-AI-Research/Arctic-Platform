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
:mod:`arctic_platform.inference.vllm.qwen4_batch_invariance` (Qwen4-35B-A3B). Work in progress: the
hyper-connections so far.

The residual stream is ``hc_count`` streams of ``hidden_size``. Before each attention and MLP block, a gated residual
mixes them into the block's input: a grouped Gemma RMSNorm of each stream, a merged low-rank down and injection GEMM,
a SiLU, an up GEMM and a sigmoid-gated mean over the streams. After the block, its output goes back into every stream
with that stream's injection weight. vLLM defers each combine into the next block's norm (``hc_combine_norm``); this
module calls the same kernels in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from arctic_platform.model.implementations.vllm_aligned import ops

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
