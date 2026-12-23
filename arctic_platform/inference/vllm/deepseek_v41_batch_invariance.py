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
backends allowed three choices still depend on the batch (vLLM's batch-invariant mode already turns off the
specialized decode kernels, the token-sharded fused projection and the fused MQA top-k):

* the mHC mixes. Up to 256 tokens they run the CuTe DSL kernels, whose result for a row changes with the row count;
  above, a Mega-mHC kernel or TileLang, whose pre-norm projection splits K by the token count (1, 4 or 16) and whose
  fused post + pre kernel picks its tiles by token count. Here every step runs TileLang, the separate post kernel and
  the projection with ``MHC_SPLITS`` K splits, with no mHC side stream (its overlap and the all-reduce it fuses come
  with the CuTe DSL kernels);
* the MXFP8 linear layers: an FP8 GEMV up to 24 rows, a BF16 GEMM on the load-time dequantized weights above. Here
  every row count takes the BF16 GEMM;
* the order of the sparse indexer's top-k. The selected entries are the same in any batch but come out in another
  order, and the sparse attention accumulates them in that order. Here each row's indices are sorted ascending, the
  unused (-1) last.

:func:`pin_deepseek_v41_kernels` applies the kernel choices without the opt-in, for the trainer side to call.
"""

from __future__ import annotations

import os
from typing import Any

ENV_VAR = "ARCTIC_DEEPSEEK_V41_BATCH_INVARIANT"
# The model's attention backends on Hopper: vLLM refuses batch invariance for the unvalidated ones.
BACKENDS = frozenset(
    {"CompressorBackend", "DEEPSEEK_SPARSE_SWA", "DEEPSEEK_V41_CANDIDATE_INDEXER", "DEEPSEEK_V41_INDEXER",
     "FLASHMLA_SPARSE_DSV41"}
)  # fmt: skip
# K splits of the mHC pre-norm projection at every token count; one of the counts vLLM compiles at startup.
MHC_SPLITS = 16

_APPLIED = False


def deepseek_v41_batch_invariance_requested() -> bool:
    return os.environ.get(ENV_VAR, "0") == "1"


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


def pin_deepseek_v41_kernels() -> None:
    """The kernel choices the patched sampler makes, ungated: the trainer's matching forward calls the same kernels."""
    from vllm.model_executor.kernels.mhc import tilelang_kernels
    from vllm.model_executor.kernels.mhc import warmup
    from vllm.models.deepseek_v41 import attention
    from vllm.models.deepseek_v41.nvidia import model
    from vllm.models.deepseek_v41.nvidia import quantization
    from vllm.models.deepseek_v41.nvidia.ops import mhc

    model.supports_mhc_overlap = model.supports_ampere_mhc_overlap = lambda vllm_config: False
    mhc._ampere_mhc = lambda residual, norm_weight: False
    mhc.can_use_mega_mhc = lambda *args, **kwargs: False
    warmup.compute_mhc_num_splits = lambda input_size, num_tokens: MHC_SPLITS
    warmup.compute_mhc_pre_num_splits = lambda input_size, num_tokens: MHC_SPLITS
    tilelang_kernels.mhc_fused_post_pre_split_config = lambda num_tokens, hidden_size, hc_mult: None
    quantization.GEMV_MAX_ROWS = 0
    attention.DeepseekV4Attention._sparse_indexer_and_attn = _sparse_indexer_and_attn


def ensure_deepseek_v41_batch_invariance() -> None:
    global _APPLIED
    if _APPLIED or not deepseek_v41_batch_invariance_requested():
        return
    try:
        from vllm.v1.attention.backend import AttentionBackend

        pin_deepseek_v41_kernels()
    except ImportError:
        return
    default = AttentionBackend.supports_batch_invariance.__func__

    def supports_batch_invariance(cls) -> bool:
        return cls.get_name() in BACKENDS or default(cls)

    AttentionBackend.supports_batch_invariance = classmethod(supports_batch_invariance)
    _APPLIED = True
