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
"""``ARCTIC_VLLM_CUBLASLT_LINEAR=1``: a batch-invariant sampler's bf16 linear layers and LM head on cuBLASLt instead
of vLLM's Triton persistent matmul (``linear_batch_invariant``), for any model.

On Hopper vLLM's batch-invariant mode already gives cuBLASLt a one-byte workspace (``CUBLASLT_WORKSPACE_SIZE=1``),
which rules out split-K, the one source of batch variance there: every row then has the same bits at every row count,
and the matmul is 1.3-4x faster than the Triton kernel. Different bits from the Triton matmul, so a vLLM-aligned
trainer has to use cuBLASLt too (``ARCTIC_VLLM_ALIGNED_CUBLASLT=1``).
"""

from __future__ import annotations

import os

ENV = "ARCTIC_VLLM_CUBLASLT_LINEAR"
# For an output narrower than this, cuBLASLt picks kernels that give a row different bits at a few rows than at
# many, even without split-K: Qwen3.5-MoE's one-column shared-expert gate, Qwen3.6-27B's 96-column GatedDeltaNet
# b/a projection. Those stay on vLLM's Triton matmul, which is the same at every row count.
MIN_CUBLASLT_OUTPUT = 128
_APPLIED = False


def cublaslt_linear(x, weight, bias=None):
    """``x @ weight.T + bias``: cuBLASLt, except vLLM's Triton matmul for an output narrower than
    :data:`MIN_CUBLASLT_OUTPUT` columns."""
    import torch.nn.functional as F

    if weight.shape[0] < MIN_CUBLASLT_OUTPUT:
        from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

        return linear_batch_invariant(x, weight, bias)
    return F.linear(x, weight, bias)


def apply_cublaslt_linear() -> None:
    import torch
    from vllm.model_executor.layers import linear
    from vllm.model_executor.layers import vocab_parallel_embedding

    global _APPLIED
    torch.backends.cuda.preferred_blas_library(backend="cublaslt")
    linear.UnquantizedLinearMethod.apply = lambda self, layer, x, bias=None: cublaslt_linear(x, layer.weight, bias)
    vocab_parallel_embedding.UnquantizedEmbeddingMethod.apply = (
        lambda self, layer, x, bias=None: cublaslt_linear(x, layer.weight, bias)
    )
    _APPLIED = True


def ensure_cublaslt_linear() -> None:
    if not _APPLIED and os.environ.get(ENV) == "1":
        apply_cublaslt_linear()
