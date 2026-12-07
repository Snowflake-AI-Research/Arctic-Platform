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
"""Triton kernels for the fp32 fused residual-add + (1 + weight) RMSNorm of ``vllm_rounding``.

The eager implementation launches about ten elementwise kernels in forward and about fifteen in backward, and runs once per
token chunk when tiled remat chunks the norm. These kernels do the same fp32 arithmetic in one launch per direction, with
two accuracy choices: ``rstd`` is correctly rounded, and the weight gradient accumulates in fp64 (per-program partials
summed with ``torch.sum``, so it stays deterministic). Against an fp64 reference the fused path is at least as accurate
as eager in every output and gradient.

Enabled with ``ARCTIC_FUSED_ADD_RMS_NORM=1`` (off by default), for CUDA bf16/fp16 ``x`` only. On one H200 it cut
Qwen3.5-4B forward + backward at 229,376 tokens by 12-14% in every activation-checkpointing arm, with peak memory unchanged.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

_SUPPORTED_X = (torch.bfloat16, torch.float16)
_SUPPORTED_RESIDUAL = (torch.bfloat16, torch.float16, torch.float32)


def fused_norm_requested() -> bool:
    """Whether ARCTIC_FUSED_ADD_RMS_NORM=1 is set and Triton is available."""
    return HAVE_TRITON and os.environ.get("ARCTIC_FUSED_ADD_RMS_NORM", "0") == "1"


def fused_norm_enabled(x: torch.Tensor, residual: torch.Tensor) -> bool:
    return (
        fused_norm_requested()
        and x.is_cuda
        and x.dtype in _SUPPORTED_X
        and residual.dtype in _SUPPORTED_RESIDUAL
        and not torch.compiler.is_compiling()
    )


if HAVE_TRITON:

    @triton.jit
    def _forward_kernel(X, R, W, OUT, SUMMED, RSTD, hidden, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < hidden
        base = row.to(tl.int64) * hidden
        x = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R + base + cols, mask=mask, other=0.0).to(tl.float32)
        summed = x + r
        variance = tl.sum(summed * summed, axis=0) / hidden
        # Correctly rounded: tl.rsqrt lowers to the approximate PTX rsqrt, which made grad_weight measurably worse.
        rstd = tl.div_rn(1.0, tl.sqrt_rn(variance + eps))
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        out = (summed * rstd) * (1.0 + w)
        tl.store(SUMMED + base + cols, summed, mask=mask)
        tl.store(OUT + base + cols, out.to(OUT.dtype.element_ty), mask=mask)
        tl.store(RSTD + row, rstd)

    @triton.jit
    def _backward_kernel(X, R, W, RSTD, GO, GR, GX, GXR, GW_PART, rows, hidden, programs, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < hidden
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        scale = 1.0 + w
        # Accumulated in fp64: an fp32 serial sum per program (even Kahan-compensated) was less accurate than torch's fp32
        # tree reduction in eager. The kernel is memory-bound, so the fp64 adds cost nothing measurable.
        grad_weight = tl.zeros([BLOCK], dtype=tl.float64)
        for row in range(pid, rows, programs):
            base = tl.cast(row, tl.int64) * hidden
            x = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(R + base + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x + r) * tl.load(RSTD + row)
            grad = tl.load(GO + base + cols, mask=mask, other=0.0).to(tl.float32)
            grad_weight += (grad * normed).to(tl.float64)
            grad_normed = grad * scale
            dot = tl.sum(grad_normed * normed, axis=0)
            grad_summed = tl.load(RSTD + row) * (grad_normed - (normed * dot) / hidden)
            grad_summed = grad_summed + tl.load(GR + base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(GX + base + cols, grad_summed.to(GX.dtype.element_ty), mask=mask)
            tl.store(GXR + base + cols, grad_summed.to(GXR.dtype.element_ty), mask=mask)
        tl.store(GW_PART + pid * hidden + cols, grad_weight, mask=mask)


def _num_warps(block: int) -> int:
    return 4 if block <= 2048 else 8 if block <= 4096 else 16


def fused_forward(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    """Returns ``(out, summed, rstd)`` with ``out`` in ``x``'s dtype, ``summed`` in fp32 and ``rstd`` as ``[..., 1]``."""
    shape = x.shape
    hidden = shape[-1]
    x2 = x.reshape(-1, hidden).contiguous()
    r2 = residual.reshape(-1, hidden).contiguous()
    w = weight.contiguous()
    rows = x2.shape[0]
    out = torch.empty_like(x2)
    summed = torch.empty(rows, hidden, dtype=torch.float32, device=x.device)
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        block = triton.next_power_of_2(hidden)
        _forward_kernel[(rows,)](x2, r2, w, out, summed, rstd, hidden, eps, BLOCK=block, num_warps=_num_warps(block))
    return out.view(shape), summed.view(shape), rstd.view(*shape[:-1], 1)


def fused_backward(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    grad_residual: torch.Tensor,
):
    """Returns ``(grad_x, grad_residual_out, grad_weight)`` for the fused add + RMSNorm."""
    shape = x.shape
    hidden = shape[-1]
    x2 = x.reshape(-1, hidden).contiguous()
    r2 = residual.reshape(-1, hidden).contiguous()
    go = grad_out.reshape(-1, hidden).contiguous()
    gr = grad_residual.reshape(-1, hidden).contiguous()
    w = weight.contiguous()
    rows = x2.shape[0]
    grad_x = torch.empty_like(x2)
    grad_res = torch.empty(rows, hidden, dtype=residual.dtype, device=x.device)
    if rows == 0:
        return grad_x.view(shape), grad_res.view(residual.shape), torch.zeros_like(weight)
    programs = min(rows, 4 * torch.cuda.get_device_properties(x.device).multi_processor_count)
    grad_weight_part = torch.empty(programs, hidden, dtype=torch.float64, device=x.device)
    block = triton.next_power_of_2(hidden)
    _backward_kernel[(programs,)](
        x2,
        r2,
        w,
        rstd.reshape(-1).contiguous(),
        go,
        gr,
        grad_x,
        grad_res,
        grad_weight_part,
        rows,
        hidden,
        programs,
        BLOCK=block,
        num_warps=_num_warps(block),
    )
    return grad_x.view(shape), grad_res.view(residual.shape), grad_weight_part.sum(0).to(weight.dtype)
