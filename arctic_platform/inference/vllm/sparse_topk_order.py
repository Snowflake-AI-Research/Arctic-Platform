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

"""Give the sparse-attention key lists of GLM-5.3-Flash and Qwen3.8-Flash-Next a fixed order.

vLLM's indexer top-k kernels (``top_k_per_row_prefill``, ``cooperative_topk``,
``persistent_topk``) hand out output slots with ``atomicAdd``, so the same set
can come back in a different order on each run, and the sparse attention
kernels sum keys in list order. Sorting each row ascending, -1 padding last,
keeps the set and makes its order a function of it. It does not change which
ids top-k selects.
"""

import torch

from arctic_platform.inference.patching import ArcticPatch

_PATCHED = False


def sort_topk_ids(ids: torch.Tensor) -> torch.Tensor:
    """Sort the int32 pool or block ids as unsigned, placing -1 last."""
    sign_bit = torch.iinfo(torch.int32).min
    keys = ids.to(torch.int32).bitwise_xor(sign_bit)
    return keys.sort(dim=-1).values.bitwise_xor_(sign_bit)


def apply_sparse_topk_order_fix() -> None:
    global _PATCHED
    if _PATCHED:
        return

    from vllm.models.glm5next.nvidia.ops import kpool_compress
    from vllm.platforms import current_platform
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    expand_pools_and_append_tail = kpool_compress.expand_pools_and_append_tail
    expand_pools_to_tokens = kpool_compress.expand_pools_to_tokens
    topk = qsa_indexer._topk

    class KpoolCompressPatch(ArcticPatch[kpool_compress]):
        # GLM-5.3-Flash prefill and decode both expand their selected pools here; the tail stays after any padding.
        @staticmethod
        def expand_pools_and_append_tail(pool_ids, seq_lens, pool_size, **kwargs):
            return expand_pools_and_append_tail(sort_topk_ids(pool_ids), seq_lens, pool_size, **kwargs)

        @staticmethod
        def expand_pools_to_tokens(group_ids, group_valid, *args, **kwargs):
            order = group_ids.to(torch.int32).bitwise_xor(torch.iinfo(torch.int32).min).argsort(dim=-1)
            return expand_pools_to_tokens(group_ids.gather(-1, order), group_valid.gather(-1, order), *args, **kwargs)

    class QsaIndexerPatch(ArcticPatch[qsa_indexer]):
        # Qwen3.8-Flash-Next decode and prefill selection both write block ids here.
        # expand_qsa_block_indices reads the first min(visible, block_topk) entries as valid.
        @staticmethod
        def _topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, *args, **kwargs):
            topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, *args, **kwargs)
            block_indices.copy_(sort_topk_ids(block_indices))

    KpoolCompressPatch.apply_patch()
    if current_platform.is_cuda():
        from vllm.models.glm5next.nvidia.specialized_decode.kpool import KpoolStage

        stage_expand = KpoolStage.expand
        stage_defer = KpoolStage.defer

        class KpoolStagePatch(ArcticPatch[KpoolStage]):
            @staticmethod
            def expand(pool_ids, seq_lens, pool_size, **kwargs):
                return stage_expand(sort_topk_ids(pool_ids), seq_lens, pool_size, **kwargs)

            def defer(self, pool_ids, positions, pool_size):
                pool_ids.copy_(sort_topk_ids(pool_ids))
                return stage_defer(self, pool_ids, positions, pool_size)

        KpoolStagePatch.apply_patch()
    QsaIndexerPatch.apply_patch()
    _PATCHED = True
