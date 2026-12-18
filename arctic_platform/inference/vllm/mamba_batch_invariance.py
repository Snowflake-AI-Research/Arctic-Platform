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

"""Opt-in: let Mamba-2 hybrids (Nemotron-H) run under ``VLLM_BATCH_INVARIANT=1``.

vLLM refuses batch-invariant mode for the Mamba-2 backend, but its kernels are already row-local: the prefill scan
cuts its chunks per sequence, from the sequence start, and the causal conv and the decode state update work on one
sequence per program (the update's tile size changes with the batch, its bits do not). The one shape-independent
choice that changes the bits is Triton autotuning of the five SSD prefill kernels, which picks by timing. Pinning
each to its first config makes a token's result independent of the batch, as the ``vllm_aligned`` trainer forward
needs; the trainer calls :func:`pin_mamba_kernels` too, so both processes run the same configs.

Nemotron-H's MoE router computes fp32 logits through ``GateLinear``, which picks its GEMM by token count; that is
replaced by the batch-invariant fp32-output matmul, as for GLM-5.
"""

import os

ENV_VAR = "ARCTIC_MAMBA_BATCH_INVARIANT"

_PINNED = False
_APPLIED = False


def mamba_batch_invariance_requested() -> bool:
    return os.environ.get(ENV_VAR, "0") == "1"


def _ssd_autotuners() -> list:
    from vllm.model_executor.layers.mamba.ops import ssd_bmm, ssd_chunk_scan, ssd_chunk_state, ssd_state_passing

    return [ssd_bmm._bmm_chunk_fwd_kernel, ssd_chunk_scan._chunk_scan_fwd_kernel,
            ssd_chunk_state._chunk_cumsum_fwd_kernel, ssd_chunk_state._chunk_state_fwd_kernel,
            ssd_state_passing._state_passing_fwd_kernel]  # fmt: skip


def pin_mamba_kernels() -> int:
    """Pin the SSD prefill kernels' autotuners to their first config; returns how many were pinned."""
    global _PINNED
    if _PINNED:
        return 0
    pinned = 0
    for kernel in _ssd_autotuners():
        if len(kernel.configs) > 1:
            kernel.configs = kernel.configs[:1]
            kernel.cache.clear()
            pinned += 1
    _PINNED = True
    return pinned


def ensure_mamba_batch_invariance() -> None:
    global _APPLIED
    if _APPLIED or not mamba_batch_invariance_requested():
        return
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionBackend

    from arctic_platform.inference.vllm.glm5_batch_invariance import ensure_batch_invariant_router_gate

    Mamba2AttentionBackend.supports_batch_invariance = classmethod(lambda cls: True)
    pin_mamba_kernels()
    ensure_batch_invariant_router_gate()
    _APPLIED = True
