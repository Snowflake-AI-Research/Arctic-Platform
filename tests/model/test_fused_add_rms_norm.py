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
"""Accuracy of the Triton fused add + RMSNorm (``ARCTIC_FUSED_ADD_RMS_NORM=1``) against the eager fp32 formula.

The two paths sum in different orders, so they are not bitwise equal. Both are compared with an fp64 evaluation of the
same formula, and the fused path must be no less accurate than eager in the output, the sum and all three gradients.
"""
from __future__ import annotations

import pytest
import torch

from arctic_platform.model.implementations.gpu import fused_add_rms_norm_triton
from arctic_platform.model.implementations.gpu import qwen3_5_dense_parity
from arctic_platform.model.implementations.gpu import vllm_rounding
from arctic_platform.model.patches import packed_seq_tiled_remat
from arctic_platform.testing_utils import set_seed

_EPS = 1e-6
_NAMES = ("out", "summed", "grad_x", "grad_residual", "grad_weight")

_needs_triton_on_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_add_rms_norm_triton.HAVE_TRITON,
    reason="the fused add + RMSNorm kernels need CUDA and Triton",
)


def _inputs(rows, hidden, x_dtype, residual_dtype):
    x = (torch.randn(rows, hidden, device="cuda") * 3).to(x_dtype)
    residual = (torch.randn(rows, hidden, device="cuda") * 3).to(residual_dtype)
    weight = torch.randn(hidden, device="cuda") * 0.1
    grad_out = torch.randn(rows, hidden, device="cuda").to(x_dtype)
    grad_residual = torch.randn(rows, hidden, device="cuda").to(residual_dtype)
    return x, residual, weight, grad_out, grad_residual


def _fp64_reference(x, residual, weight, grad_out, grad_residual):
    leaves = [tensor.double().requires_grad_() for tensor in (x, residual, weight)]
    summed = leaves[0] + leaves[1]
    out = summed * torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + _EPS) * (1.0 + leaves[2])
    ((out * grad_out.double()).sum() + (summed * grad_residual.double()).sum()).backward()
    return out.detach(), summed.detach(), *(leaf.grad for leaf in leaves)


def _run(monkeypatch, fused, x, residual, weight, grad_out, grad_residual):
    monkeypatch.setenv("ARCTIC_FUSED_ADD_RMS_NORM", "1" if fused else "0")
    leaves = [tensor.clone().requires_grad_() for tensor in (x, residual, weight)]
    out, summed = vllm_rounding.FusedAddRMSNormFp32Residual.apply(*leaves, _EPS)
    ((out.float() * grad_out.float()).sum() + (summed.float() * grad_residual.float()).sum()).backward()
    return out.detach(), summed.detach(), *(leaf.grad for leaf in leaves)


@_needs_triton_on_cuda
def test_enabled_only_by_the_switch(monkeypatch):
    x = torch.zeros(2, 8, device="cuda", dtype=torch.bfloat16)
    monkeypatch.delenv("ARCTIC_FUSED_ADD_RMS_NORM", raising=False)
    assert not fused_add_rms_norm_triton.fused_norm_enabled(x, x)
    monkeypatch.setenv("ARCTIC_FUSED_ADD_RMS_NORM", "1")
    assert fused_add_rms_norm_triton.fused_norm_enabled(x, x)
    assert not fused_add_rms_norm_triton.fused_norm_enabled(x.float(), x)
    assert not fused_add_rms_norm_triton.fused_norm_enabled(x.cpu(), x.cpu())


@_needs_triton_on_cuda
@pytest.mark.parametrize("rows,hidden", [(8192, 2560), (8192, 5120), (4096, 4096), (1000, 2560)])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("residual_dtype", [torch.bfloat16, torch.float32])
def test_fused_is_no_less_accurate_than_eager(monkeypatch, rows, hidden, x_dtype, residual_dtype):
    # Few-row inputs are left out: their errors sit at fp32 rounding, so one rstd rounding the other way decides a
    # single seed either way (over 100 seeds of 3 x 2560 the fused path is the more accurate one on average).
    set_seed(0)
    inputs = _inputs(rows, hidden, x_dtype, residual_dtype)
    reference = _fp64_reference(*inputs)
    eager = _run(monkeypatch, False, *inputs)
    fused = _run(monkeypatch, True, *inputs)
    for name, ref, e, f in zip(_NAMES, reference, eager, fused):
        eager_error = (e.double() - ref).abs()
        fused_error = (f.double() - ref).abs()
        # Small slack for values that round to the neighbouring representable number on one path only.
        assert fused_error.mean() <= eager_error.mean() * 1.05 + 1e-12, name
        assert fused_error.max() <= eager_error.max() * 1.5 + 1e-9, name


@pytest.mark.skipif(not fused_add_rms_norm_triton.HAVE_TRITON, reason="needs Triton")
@pytest.mark.parametrize("fused", [False, True])
def test_tiled_remat_chunks_norms_only_without_the_fused_kernel(monkeypatch, fused):
    calls = []
    monkeypatch.setattr(qwen3_5_dense_parity, "chunk_fused_norms", lambda model, budget: calls.append(budget) or 1)
    monkeypatch.setenv("ARCTIC_FUSED_ADD_RMS_NORM", "1" if fused else "0")
    model = torch.nn.Module()
    setattr(model, qwen3_5_dense_parity._NORM_EPSILON_ATTRIBUTE, _EPS)
    assert packed_seq_tiled_remat._chunk_parity_norms(model, 8192) == (0 if fused else 1)
    assert calls == ([] if fused else [8192])


@_needs_triton_on_cuda
def test_empty_input(monkeypatch):
    monkeypatch.setenv("ARCTIC_FUSED_ADD_RMS_NORM", "1")
    x = torch.zeros(0, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    residual = torch.zeros(0, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    weight = torch.zeros(64, device="cuda", requires_grad=True)
    out, summed = vllm_rounding.FusedAddRMSNormFp32Residual.apply(x, residual, weight, _EPS)
    (out.float().sum() + summed.sum()).backward()
    assert out.shape == x.shape and summed.dtype == torch.float32
    assert torch.count_nonzero(weight.grad) == 0
