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

"""Opt-in: let vLLM's DeepSeek-V4.1 run under ``VLLM_BATCH_INVARIANT=1`` (Hopper).

vLLM refuses batch-invariant mode for the model's sliding-window and sparse MLA attention backends, and with its
backends allowed five choices still depend on the batch (vLLM's batch-invariant mode already turns off the
specialized decode kernels, the token-sharded fused projection and the fused MQA top-k):

* the mHC mixes. Up to 256 tokens they run the CuTe DSL kernels, whose result for a row changes with the row count;
  above, a Mega-mHC kernel or TileLang, whose pre-norm projection splits K by the token count (1, 4 or 16) and whose
  fused post + pre kernel picks its tiles by token count. Here every step runs TileLang, the separate post kernel and
  the projection with ``MHC_SPLITS`` K splits, with no mHC side stream (its overlap and the all-reduce it fuses come
  with the CuTe DSL kernels);
* the MXFP8 linear layers: an FP8 GEMV up to 24 rows, a BF16 GEMM on the load-time dequantized weights above. Here
  every row count takes the BF16 GEMM;
* the sparse indexer's top-k. Its kernels (cooperative, persistent or per-row, picked by row count) keep different
  entries among those tied at the k-th score (a repeated passage gives identical compressed keys), and emit the
  selected entries in another order, which the sparse attention accumulates them in. Here every top-k keeps the
  highest scores with ties to the lower position, in ascending position order (``stable_topk``; serving with the
  sampler kernels, vLLM's kernel followed by ``settle_topk_ties``, which gives the same entries);
* the decode attention (Hopper's sparse MLA) splits each token's keys over as many CTAs as fill the GPU for the
  step's number of tokens, then merges the partials. Here every token's keys take ``DECODE_SPLITS`` CTAs;
* the decoder's bounded replay: in an eager prefill step the layers after the last KV source layer run only on each
  request's trailing sliding-window rows (from a multiple of 128 tokens), so a prompt whose prefill the step's token
  budget cuts runs them on other row sets than when prefilled whole. Here they run on every row, as with LoRA.

:func:`pin_deepseek_v41_kernels` applies the kernel choices without the opt-in, for the trainer side to call.

With LoRA enabled vLLM asks the expert kernels for LoRA support even when ``lora_target_modules`` names no expert
module (so no MoE layer takes an adapter), and the batch-invariant MXFP4 expert kernels have none. Here an expert
layer counts as LoRA-free then, which LoRA on the attention projections only (the served configuration) needs.
"""

from __future__ import annotations

import os
from typing import Any

ENV_VAR = "ARCTIC_DEEPSEEK_V41_BATCH_INVARIANT"
# "0" keeps the kernels a trainer-side replica reproduces (vLLM's batch-invariant custom all-reduce, Triton router
# and grouped wo_a matmuls, the sorting top-k) instead of the faster batch-invariant ones the rescoring sampler takes.
SAMPLER_KERNELS_ENV_VAR = "ARCTIC_DEEPSEEK_V41_SAMPLER_KERNELS"
# The model's attention backends on Hopper: vLLM refuses batch invariance for the unvalidated ones.
BACKENDS = frozenset(
    {"CompressorBackend", "DEEPSEEK_SPARSE_SWA", "DEEPSEEK_V41_CANDIDATE_INDEXER", "DEEPSEEK_V41_INDEXER",
     "FLASHMLA_SPARSE_DSV41"}
)  # fmt: skip
# K splits of the mHC pre-norm projection at every token count; one of the counts vLLM compiles at startup.
MHC_SPLITS = 16
# CTAs per token of the decode sparse MLA: one finishes its row itself, with no partials to merge.
DECODE_SPLITS = 1
# The attention projections a DeepSeek-V4.1 adapter targets, as published and as vLLM names the modules.
ATTENTION_LORA_TARGETS = frozenset({"wq_a", "wkv", "wq_b", "wo_b"})
# LoRA target names that put an adapter on the routed experts.
EXPERT_LORA_TARGETS = frozenset({"experts", "w1", "w2", "w3", "gate_proj", "up_proj", "down_proj"})

_APPLIED = False


def deepseek_v41_batch_invariance_requested() -> bool:
    return os.environ.get(ENV_VAR, "0") == "1"


def stable_topk(logits: Any, row_starts: Any, row_ends: Any, topk_indices: Any, topk_tokens: int,
                row_chunk: int = 1024) -> None:  # fmt: skip
    """Row ``r``'s ``topk_tokens`` highest logits among columns ``[row_starts[r], row_ends[r])`` (``row_starts`` None:
    0), ties to the lower column, written to ``topk_indices[r]`` relative to the row start in ascending order, ``-1``
    past the row's length. Rows go ``row_chunk`` at a time, bounding the sort's workspace."""
    import torch

    rows, columns = logits.shape
    k = min(topk_tokens, columns)
    column = torch.arange(columns, device=logits.device)
    position = torch.arange(k, device=logits.device)
    lowest = torch.finfo(torch.float32).min
    top = torch.iinfo(torch.int64).max
    for lo in range(0, rows, row_chunk):
        hi = min(rows, lo + row_chunk)
        ends = row_ends[lo:hi].long()[:, None]
        starts = torch.zeros_like(ends) if row_starts is None else row_starts[lo:hi].long()[:, None]
        valid = (column >= starts) & (column < ends)
        # A valid -inf (a masked candidate) still ranks above every column outside the row.
        scores = logits[lo:hi].float().clamp(min=lowest).masked_fill(~valid, float("-inf"))
        chosen = torch.sort(scores, dim=1, descending=True, stable=True).indices[:, :k]
        chosen = torch.where(position < ends - starts, chosen, top).sort(dim=1).values
        out = topk_indices[lo:hi]
        out.fill_(-1)
        out[:, :k] = torch.where(chosen == top, -1, chosen - starts).to(out.dtype)


_TIE_KERNEL: dict[str, Any] = {}


def _tie_kernel() -> Any:
    if "kernel" in _TIE_KERNEL:
        return _TIE_KERNEL["kernel"]
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(logits, logits_stride, starts, ends, indices, indices_stride, width, HAS_STARTS: tl.constexpr,
               K: tl.constexpr, PADDED_K: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
        row = tl.program_id(0)
        start = tl.load(starts + row).to(tl.int64) if HAS_STARTS else 0
        end = tl.minimum(tl.load(ends + row).to(tl.int64), width)
        lowest = -3.4028234663852886e38
        row_logits = logits + row * logits_stride
        row_indices = indices + row * indices_stride
        slot = tl.arange(0, PADDED_K)
        chosen = tl.load(row_indices + slot, mask=slot < K, other=-1)
        # Bounds hold for any exact top-k; they keep warm-up runs on unwritten buffers in range.
        picked = (chosen >= 0) & (chosen < end - start)
        value = tl.load(row_logits + start + chosen, mask=picked, other=float("inf")).to(tl.float32)
        value = tl.maximum(value, lowest)
        threshold = tl.min(tl.where(picked, value, float("inf")), axis=0)
        room = tl.sum((picked & (value == threshold)).to(tl.int32), axis=0)
        kept = 0
        tied_seen = 0
        for lo in range(start, end, BLOCK):
            column = lo + tl.arange(0, BLOCK)
            inside = column < end
            x = tl.maximum(tl.load(row_logits + column, mask=inside, other=float("-inf")).to(tl.float32), lowest)
            tied = inside & (x == threshold)
            keep = (inside & (x > threshold)) | (tied & (tied_seen + tl.cumsum(tied.to(tl.int32), axis=0) <= room))
            position = kept + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            tl.store(row_indices + position, (column - start).to(tl.int32), mask=keep & (position < K))
            kept += tl.sum(keep.to(tl.int32), axis=0)
            tied_seen += tl.sum(tied.to(tl.int32), axis=0)
        tl.store(row_indices + slot, tl.full((PADDED_K,), -1, tl.int32), mask=(slot < K) & (slot >= kept))

    _TIE_KERNEL["kernel"] = kernel
    return kernel


def settle_topk_ties(logits: Any, row_starts: Any, row_ends: Any, topk_indices: Any, topk_tokens: int) -> None:
    """Turn any exact top-k in ``topk_indices`` (row-relative, ``-1`` past the row's length, in any order, ties at the
    k-th score kept arbitrarily) into ``stable_topk``'s: the same threshold, ties to the lower column, ascending.

    The k-th score and how many of the chosen sit at it do not depend on which tied entries a kernel kept, so one pass
    over each row in column order rebuilds the set without sorting."""
    import triton

    rows, width = logits.shape
    if rows == 0:
        return
    assert logits.stride(1) == 1 and topk_indices.stride(1) == 1 and topk_indices.dtype.itemsize == 4
    k = min(topk_tokens, topk_indices.shape[1])
    _tie_kernel()[(rows,)](
        logits, logits.stride(0), row_ends if row_starts is None else row_starts, row_ends, topk_indices,
        topk_indices.stride(0), width, HAS_STARTS=row_starts is not None, K=k, PADDED_K=triton.next_power_of_2(k),
        BLOCK=1024, num_warps=4,
    )  # fmt: skip


# vLLM's top-k methods, kept when the patch replaces them.
_STOCK_TOPK: dict[str, Any] = {}


def _forward_prefill(self: Any, logits: Any, row_starts: Any, row_ends: Any, topk_indices: Any,
                     topk_tokens: int) -> None:  # fmt: skip
    """``SparseIndexerTopk.forward_prefill`` on ``stable_topk`` (serving DeepSeek-V4.1 with the sampler kernels: vLLM's
    kernel, then ``settle_topk_ties``)."""
    if _SERVING["deepseek_v41"] and _SAMPLER_KERNELS["on"]:
        _STOCK_TOPK["prefill"](self, logits, row_starts, row_ends, topk_indices, topk_tokens)
        settle_topk_ties(logits, row_starts, row_ends, topk_indices, topk_tokens)
        return
    stable_topk(logits, row_starts, row_ends, topk_indices, topk_tokens)


def _forward_decode(self: Any, logits: Any, seq_lens: Any, next_n: int, topk_indices: Any, topk_tokens: int,
                    max_seq_len: int) -> None:  # fmt: skip
    """``SparseIndexerTopk.forward`` (the decode top-k) on ``stable_topk``, or as ``_forward_prefill``."""
    row_ends = self._row_ends(seq_lens, next_n, logits.shape[0])
    if _SERVING["deepseek_v41"] and _SAMPLER_KERNELS["on"]:
        _STOCK_TOPK["decode"](self, logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len)
        settle_topk_ties(logits, None, row_ends, topk_indices, topk_tokens)
        return
    stable_topk(logits, None, row_ends, topk_indices, topk_tokens)


def sort_topk_indices(indices: Any) -> None:
    """Sort each row of a top-k index buffer in place: ascending, the unused (-1) entries last."""
    import torch

    top = torch.iinfo(indices.dtype).max
    ordered = torch.where(indices < 0, top, indices).sort(dim=-1).values
    indices.copy_(torch.where(ordered == top, -1, ordered))


def _sparse_indexer_and_attn(self: Any, hidden_states: Any, index_q: Any, index_q_scale: Any, index_weights: Any,
                             q: Any, kv: Any, positions: Any, out: Any) -> None:  # fmt: skip
    """``DeepseekV4Attention._sparse_indexer_and_attn`` with the indexer's top-k rows sorted before the attention."""
    if self.indexer is not None and index_q is not None:
        assert index_weights is not None
        q_quant = (index_q, index_q_scale) if index_q_scale is not None else index_q
        self.indexer.indexer_op(hidden_states, q_quant, None, index_weights)
        if getattr(self, "topk_indices_buffer", None) is not None:
            sort_topk_indices(self.topk_indices_buffer[: hidden_states.shape[0]])
    self.forward_mqa(q, kv, positions, out)


def _pin_decode_splits() -> None:
    from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import attention as hopper

    sparse_mla = hopper.sparse_mla
    if getattr(sparse_mla, "_arctic_pinned", False):
        return

    def pinned(*args: Any, splits: int | None = None, **kwargs: Any) -> Any:
        return sparse_mla(*args, splits=DECODE_SPLITS if splits is None else splits, **kwargs)

    pinned._arctic_pinned = True  # type: ignore[attr-defined]
    hopper.sparse_mla = pinned


def pin_deepseek_v41_kernels() -> None:
    """The kernel choices the patched sampler makes, ungated: the trainer's matching forward calls the same kernels."""
    from vllm.model_executor.kernels.mhc import tilelang_kernels
    from vllm.model_executor.kernels.mhc import warmup
    from vllm.models.deepseek_v41 import attention
    from vllm.models.deepseek_v41.nvidia import model
    from vllm.models.deepseek_v41.nvidia import quantization
    from vllm.models.deepseek_v41.nvidia.ops import mhc

    model.supports_mhc_overlap = model.supports_ampere_mhc_overlap = lambda vllm_config: False
    model.DeepseekV4Model._decoder_replay_supported = lambda self, vllm_config, cut: False
    mhc._ampere_mhc = lambda residual, norm_weight: False
    mhc.can_use_mega_mhc = lambda *args, **kwargs: False
    warmup.compute_mhc_num_splits = lambda input_size, num_tokens: MHC_SPLITS
    warmup.compute_mhc_pre_num_splits = lambda input_size, num_tokens: MHC_SPLITS
    tilelang_kernels.mhc_fused_post_pre_split_config = lambda num_tokens, hidden_size, hc_mult: None
    quantization.GEMV_MAX_ROWS = 0
    from vllm.model_executor.layers import indexer_topk

    attention.DeepseekV4Attention._sparse_indexer_and_attn = _sparse_indexer_and_attn
    if indexer_topk.SparseIndexerTopk.forward is not _forward_decode:
        _STOCK_TOPK["prefill"] = indexer_topk.SparseIndexerTopk.forward_prefill
        _STOCK_TOPK["decode"] = indexer_topk.SparseIndexerTopk.forward
    indexer_topk.SparseIndexerTopk.forward_prefill = _forward_prefill
    indexer_topk.SparseIndexerTopk.forward = _forward_decode
    _pin_decode_splits()


def experts_take_lora(lora_config: Any) -> bool:
    """Whether vLLM wraps the MoE layers for LoRA under ``lora_config`` (None: LoRA off)."""
    if lora_config is None:
        return False
    targets = lora_config.target_modules
    return targets is None or not EXPERT_LORA_TARGETS.isdisjoint(targets)


def _experts_without_lora() -> None:
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    original = FusedMoEConfig.__post_init__

    def __post_init__(self: Any) -> None:
        original(self)
        if self.is_lora_enabled and not experts_take_lora(get_current_vllm_config().lora_config):
            self.is_lora_enabled = False

    FusedMoEConfig.__post_init__ = __post_init__


# Set once a DeepSeek-V4.1 model is built in this process: the opt-in's env var reaches every aligned sampler.
_SERVING = {"deepseek_v41": False}
_SAMPLER_KERNELS = {"on": False}


def _multimem_all_reduce(comm: Any, input_: Any) -> Any:
    """``input_`` summed over the tensor-parallel group by NVLink SHARP's multimem all-reduce, in pieces of the
    communicator's buffer (it reduces each element on its own, so the pieces give the bits of one call)."""
    import torch

    flat = input_.reshape(-1)
    out = torch.empty_like(flat)
    step = comm.buffer.numel()
    for start in range(0, flat.numel(), step):
        piece = flat[start : start + step]
        count = piece.numel()
        comm.buffer[:count].copy_(piece)
        torch.ops.symm_mem.multimem_all_reduce_(comm.buffer[:count], "sum", comm.group.group_name)
        out[start : start + count].copy_(comm.buffer[:count])
    return out.view_as(input_)


# Signal-pad channels of the copy all-gather's barriers: the top two, clear of the multimem kernel's per-block slots.
_GATHER_CHANNELS = (-2, -1)


def _copy_all_gather(comm: Any, rank: int, input_: Any, dim: int) -> Any:
    """``input_`` gathered along ``dim`` over the group by plain copies through the multimem communicator's symmetric
    buffer: every rank writes its shard into every peer's buffer at its own slot, then reads the whole buffer back.

    Batch invariance limits NCCL to one channel and one thread, which leaves its all-gather several times slower; a copy
    moves the same bits. Pieces of the input go through in turn when the gathered tensor is larger than the buffer.
    Each piece starts with a barrier, so no rank writes into a peer still reading its buffer from an earlier call."""
    import torch
    from torch.distributed import _symmetric_memory as symm_mem

    handle = getattr(comm, "_arctic_handle", None)
    if handle is None:
        handle = comm._arctic_handle = symm_mem.rendezvous(comm.buffer, comm.group.group_name)
    channels = [handle.signal_pad_size // 4 // comm.world_size + c for c in _GATHER_CHANNELS]
    world = comm.world_size
    dim = dim % input_.dim()
    flat = input_.contiguous().reshape(-1).view(torch.uint8)
    size = flat.numel()
    out = torch.empty((world, size), dtype=torch.uint8, device=input_.device)
    step = comm.buffer.numel() * comm.buffer.element_size() // world // 16 * 16
    for start in range(0, size, step):
        piece = flat[start : start + step]
        count = piece.numel()
        handle.barrier(channel=channels[0])
        for peer in range(world):
            handle.get_buffer(peer, (world * count,), torch.uint8)[rank * count : (rank + 1) * count].copy_(piece)
        handle.barrier(channel=channels[1])
        out[:, start : start + count].copy_(handle.get_buffer(rank, (world * count,), torch.uint8).view(world, count))
    gathered = out.view(input_.dtype).view((world, *input_.shape))
    if dim == 0:
        return gathered.reshape((world * input_.shape[0], *input_.shape[1:]))
    shape = (*input_.shape[:dim], world * input_.shape[dim], *input_.shape[dim + 1 :])
    return gathered.movedim(0, dim).reshape(shape)


def _serve_multimem_all_reduce() -> None:
    """A DeepSeek-V4.1 model's floating-point tensor-parallel all-reduces on the multimem kernel at every size.

    Under batch invariance vLLM sends them to its custom all-reduce, a fixed rank-order fp32 sum a trainer can
    reproduce. The DeepSeek-V4.1 trainer takes its logprobs from the sampler (forced_tokens), so the sampler needs
    only batch invariance and determinism, which the multimem all-reduce has: a row's bits do not depend on the row
    count, and a sum repeats bit for bit. It is the stock engine's.
    """
    from vllm.distributed.device_communicators import cuda_communicator
    from vllm.models.deepseek_v41.nvidia import model

    stock_all_reduce = cuda_communicator.CudaCommunicator.all_reduce
    if getattr(stock_all_reduce, "_arctic_multimem", False):
        return
    model_init = model.DeepseekV4Model.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        _SERVING["deepseek_v41"] = True
        model_init(self, *args, **kwargs)

    def all_reduce(self: Any, input_: Any) -> Any:
        if not _SERVING["deepseek_v41"]:
            return stock_all_reduce(self, input_)
        comm = self.symm_mem_comm
        if comm is None and not getattr(self, "_arctic_symm_mem_tried", False) and self.world_size > 1 \
                and str(getattr(self, "unique_name", "")).split(":")[0] == "tp":  # fmt: skip
            # Batch invariance sets VLLM_ALLREDUCE_USE_SYMM_MEM=0 before any communicator exists, so the multimem
            # buffer is made here, at the model's first all-reduce: every rank of the group makes that call, in the
            # eager warmup before graph capture.
            from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator

            self._arctic_symm_mem_tried = True
            comm = self.symm_mem_comm = SymmMemCommunicator(group=self.cpu_group, device=self.device)
        # force_multimem is set once the communicator holds a multicast buffer (batch invariance then disables it).
        if (
            comm is not None
            and hasattr(comm, "force_multimem")
            and input_.dtype == comm.dtype
            and comm.world_size in comm._WORLD_SIZES_MULTIMEM.get(comm.device_capability, ())
        ):
            return _multimem_all_reduce(comm, input_)
        return stock_all_reduce(self, input_)

    stock_all_gather = cuda_communicator.CudaCommunicator.all_gather

    def all_gather(self: Any, input_: Any, dim: int = -1) -> Any:
        comm = self.symm_mem_comm
        if _SERVING["deepseek_v41"] and getattr(self, "_arctic_symm_mem_tried", False) and comm is not None \
                and hasattr(comm, "force_multimem"):  # fmt: skip
            return _copy_all_gather(comm, self.rank_in_group, input_, dim)
        return stock_all_gather(self, input_, dim)

    all_reduce._arctic_multimem = True  # type: ignore[attr-defined]
    model.DeepseekV4Model.__init__ = __init__
    cuda_communicator.CudaCommunicator.all_reduce = all_reduce
    cuda_communicator.CudaCommunicator.all_gather = all_gather


def _serve_cublaslt_matmuls() -> None:
    """A DeepSeek-V4.1 model's router logits and grouped ``wo_a`` on cuBLASLt instead of vLLM's Triton matmuls.

    Batch invariance sends the router's fp32-output matmul (through the router-gate patch) and ``torch.bmm`` (which it
    overrides) to Triton persistent kernels. With batch invariance's one-byte cuBLASLt workspace (no split-K), cuBLASLt
    gives every row the same bits at every row count at these shapes ([T, 5120] x [5120, 384] to fp32, [T, 4096] x
    [4096, 1024]), and is faster; the grouped ``wo_a`` runs one ``torch.mm`` per group (one per rank at TP 8).
    """
    import torch
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant
    from vllm.models.deepseek_v4.nvidia.ops import o_proj

    gate_forward = GateLinear.forward
    if getattr(gate_forward, "_arctic_cublaslt", False):
        return

    def forward(self: Any, x: Any) -> Any:
        if (not _SERVING["deepseek_v41"] or self.out_dtype != torch.float32 or getattr(self, "bias", None) is not None
                or self.weight.dtype != torch.bfloat16):  # fmt: skip
            return gate_forward(self, x)
        return self._return(torch.mm(x.to(torch.bfloat16), self.weight.t(), out_dtype=torch.float32))

    forward._arctic_cublaslt = True  # type: ignore[attr-defined]
    GateLinear.forward = forward

    o_proj_stock = o_proj.deep_gemm_fp8_o_proj

    def deep_gemm_fp8_o_proj(o: Any, positions: Any, cos_sin_cache: Any, wo_a: Any, wo_b: Any, *, n_groups: int,
                             heads_per_group: int, nope_dim: int, rope_dim: int, o_lora_rank: int,
                             einsum_recipe: Any, tma_aligned_scales: bool) -> Any:  # fmt: skip
        if not _SERVING["deepseek_v41"] or wo_a.weight.dtype != torch.bfloat16 or not torch.is_tensor(o):
            return o_proj_stock(o, positions, cos_sin_cache, wo_a, wo_b, n_groups=n_groups,
                                heads_per_group=heads_per_group, nope_dim=nope_dim, rope_dim=rope_dim,
                                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                                tma_aligned_scales=tma_aligned_scales)  # fmt: skip
        grouped, _ = fused_inv_rope_fp8_quant(
            o, positions, cos_sin_cache, n_groups=n_groups, heads_per_group=heads_per_group, nope_dim=nope_dim,
            rope_dim=rope_dim, quant_group_size=einsum_recipe[2], tma_aligned_scales=tma_aligned_scales,
            quantize=False,
        )  # fmt: skip
        weight = wo_a.weight.view(n_groups, o_lora_rank, -1)
        z = torch.stack([torch.mm(grouped[:, g], weight[g].t()) for g in range(n_groups)], dim=1)
        return wo_b(z.flatten(1))

    o_proj.deep_gemm_fp8_o_proj = deep_gemm_fp8_o_proj


def ensure_deepseek_v41_batch_invariance() -> None:
    global _APPLIED
    if _APPLIED or not deepseek_v41_batch_invariance_requested():
        return
    try:
        from vllm.v1.attention.backend import AttentionBackend

        pin_deepseek_v41_kernels()
        _experts_without_lora()
        if os.environ.get(SAMPLER_KERNELS_ENV_VAR, "1") == "1":
            _SAMPLER_KERNELS["on"] = True
            _serve_multimem_all_reduce()
            _serve_cublaslt_matmuls()
    except ImportError:
        return
    default = AttentionBackend.supports_batch_invariance.__func__

    def supports_batch_invariance(cls) -> bool:
        return cls.get_name() in BACKENDS or default(cls)

    AttentionBackend.supports_batch_invariance = classmethod(supports_batch_invariance)
    _APPLIED = True
