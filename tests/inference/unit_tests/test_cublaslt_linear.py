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

import sys
import types

import pytest
import torch

from arctic_platform.inference.vllm import cublaslt_linear
from arctic_platform.model.implementations.vllm_aligned import ops


def _triton_matmul(x, weight, bias=None):
    return torch.full((x.shape[0], weight.shape[0]), -1.0)


@pytest.fixture
def fake_triton_matmul(monkeypatch):
    module = types.ModuleType("vllm.model_executor.determinism.batch_invariant")
    module.linear_batch_invariant = _triton_matmul
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.determinism"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    sys.modules["vllm.model_executor.determinism"].batch_invariant = module
    monkeypatch.setattr(ops, "_batch_invariant", lambda: module)
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda backend=None: None)
    monkeypatch.setenv(ops.CUBLASLT_ENV, "1")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")


@pytest.mark.parametrize("linear", [cublaslt_linear.cublaslt_linear, ops._bi_linear], ids=["sampler", "trainer"])
@pytest.mark.parametrize("width", [1, 96, 127, 128, 4096])
def test_outputs_narrower_than_128_columns_stay_on_the_triton_matmul(fake_triton_matmul, linear, width):
    x, weight = torch.randn(3, 64), torch.randn(width, 64)
    out = linear(x, weight)
    if width < cublaslt_linear.MIN_CUBLASLT_OUTPUT:
        assert torch.equal(out, _triton_matmul(x, weight))
    else:
        torch.testing.assert_close(out, x @ weight.T)
