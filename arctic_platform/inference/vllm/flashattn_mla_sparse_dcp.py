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

"""Batch-invariant decode context parallelism for ``FLASH_ATTN_MLA_SPARSE`` (FA3, one split) on GLM-5.3-Flash.

Each rank attends to the top-k rows its interleaved KV shard holds, in the global top-k order (vLLM's one-tile DCP
filter compacts with a prefix sum), and returns its LSE. The partials go through vLLM's all-to-all combine, which
weighs the ranks in rank order whatever the batch; the symmetric-memory variant of that combine is only taken for
batches that fit its workspace, so it is turned off. The sparse indexer's DCP top-k merge is replaced by one that
selects, in the same order, what :func:`~arctic_platform.inference.vllm.glm5_batch_invariance.deterministic_topk`
selects over the whole row: every rank's local top-k holds the global winners it owns under the same unique keys.
"""

from __future__ import annotations

from functools import cache

import torch

COMM_BACKEND = "a2a"


def _flash_attn_mla_sparse_supports_combination(cls, head_size, dtype, kv_cache_dtype, block_size, use_mla, has_sink,
                                                use_sparse, use_mm_prefix, device_capability):  # fmt: skip
    """Upstream's checks without its DCP refusal."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.attention.backends.fa_utils import flash_attn_supports_mla

    if kv_cache_dtype not in (None, "auto", "float16", "bfloat16"):
        return "FlashAttention MLA Sparse currently supports only FP16/BF16 KV cache"
    if not flash_attn_supports_mla():
        return "FlashAttention MLA not supported on this device"
    config = get_current_vllm_config_or_none()
    if config is not None and config.model_config is not None:
        parallel = config.parallel_config
        if parallel.decode_context_parallel_size > 1 and parallel.dcp_comm_backend not in (None, COMM_BACKEND):
            return f"batch-invariant DCP needs dcp_comm_backend={COMM_BACKEND!r}, got {parallel.dcp_comm_backend!r}"
        if not hasattr(config.model_config.hf_text_config, "index_topk"):
            return "FlashAttention MLA Sparse requires model with index_topk"
    return None


def _split_query(q: torch.Tensor | tuple[torch.Tensor, torch.Tensor], kv_lora_rank: int):
    """The DCP query gather concatenates ``(q_nope, q_rope)``; FA3's QV path takes them apart."""
    if isinstance(q, tuple):
        return q
    return q[..., :kv_lora_rank], q[..., kv_lora_rank:]


def _forward_mqa_kernel_with_lse(self, q, kv_cache, topk_indices, valid_counts, *, layer, block_size, is_decode):
    from vllm.v1.attention.backends.mla import flashattn_mla_sparse
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    if not self.need_to_return_lse_for_decode:
        return _ORIGINAL_FORWARD[0](self, q, kv_cache, topk_indices, valid_counts, layer=layer, block_size=block_size,
                                    is_decode=is_decode)  # fmt: skip
    q_nope, q_rope = _split_query(q, self.kv_lora_rank)
    kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
    cu_seqlens_q = self.cu_seqlens_q_buffer[: q_nope.shape[0] + 1]
    v_cache = kv_rows[:, : self.kv_lora_rank].unsqueeze(1).unsqueeze(1)
    if self.qk_rope_head_dim == 0:
        q_rope = q_nope.new_zeros(*q_nope.shape[:-1], 64)
        k_cache = v_cache[..., :64]
    else:
        k_cache = kv_rows[:, self.kv_lora_rank :].unsqueeze(1).unsqueeze(1)
    out, lse = flashattn_mla_sparse.flash_attn_varlen_func(
        q=q_rope,
        k=k_cache,
        v=v_cache,
        q_v=q_nope,
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=topk_indices.shape[1],
        seqused_k=valid_counts,
        block_table=topk_indices,
        softmax_scale=self.scale,
        causal=True,
        fa_version=3,
        return_softmax_lse=True,
    )
    return out, lse.transpose(0, 1)


_ORIGINAL_FORWARD: list = []


def deterministic_dcp_topk_merge(logits: torch.Tensor, topk_indices: torch.Tensor, topk_tokens: int, dcp_rank: int,
                                 dcp_world_size: int, cp_interleave: int, row_starts: torch.Tensor | None = None,
                                 gather=None) -> None:  # fmt: skip
    """``_merge_dcp_topk_global`` with :func:`deterministic_topk`'s keys: score bits, then the global column.

    ``topk_indices[:, :topk_tokens]`` holds this rank's local columns of ``logits`` (``-1`` padded); it is overwritten
    with the row's global top-k columns, descending, ``-1`` padded.
    """
    if dcp_world_size <= 1:
        return
    local = topk_indices[:, :topk_tokens].long()
    valid = local >= 0
    column = local.clamp_min(0)
    if row_starts is not None:
        column = column + row_starts.long()[:, None]
    score = logits.gather(1, column) if logits.shape[1] else torch.zeros_like(local, dtype=torch.float32)
    bits = score.float().contiguous().view(torch.int32).to(torch.int64)
    ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    shard = cp_interleave * dcp_world_size
    glob = (local // cp_interleave) * shard + dcp_rank * cp_interleave + local % cp_interleave
    key = torch.where(valid, (ordered << 32) | glob, torch.iinfo(torch.int64).min)
    if gather is None:
        from vllm.distributed import get_dcp_group

        gather = get_dcp_group().all_gather
    keys = gather(key.contiguous(), dim=1)
    top = torch.topk(keys, topk_tokens, dim=-1, sorted=False).values
    picked = torch.where(top != torch.iinfo(torch.int64).min, top & 0xFFFFFFFF, -1)
    topk_indices[:, :topk_tokens] = picked.sort(dim=-1, descending=True).values.to(topk_indices.dtype)


@cache
def ensure_flash_attn_mla_sparse_dcp() -> None:
    from vllm.models.glm5next.nvidia import sparse_indexer
    from vllm.v1.attention.backends.mla import flashattn_mla_sparse
    from vllm.v1.attention.ops import dcp

    backend, impl = flashattn_mla_sparse.FlashAttnMLASparseBackend, flashattn_mla_sparse.FlashAttnMLASparseImpl
    backend.supports_combination = classmethod(_flash_attn_mla_sparse_supports_combination)
    impl.supports_dcp = True
    impl.can_return_lse_for_decode = True
    impl.lse_base_on_e = True
    _ORIGINAL_FORWARD.append(impl._forward_mqa_kernel)
    impl._forward_mqa_kernel = _forward_mqa_kernel_with_lse
    dcp.get_direct_dcp_a2a_workspace = lambda *args, **kwargs: None
    sparse_indexer._merge_dcp_topk_global = deterministic_dcp_topk_merge
