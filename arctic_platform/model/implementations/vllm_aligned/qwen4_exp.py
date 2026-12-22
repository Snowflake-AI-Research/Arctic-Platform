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
