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

import importlib
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

_MODULE = "arctic_platform.model.implementations.kernels.fused_swiglu"


def test_a_checkpointed_layer_can_be_the_first_to_import_the_kernels(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.delitem(sys.modules, _MODULE, raising=False)
    weight = torch.ones(3, requires_grad=True)

    def layer(x):
        hidden = x * weight
        assert importlib.import_module(_MODULE).fused_swiglu
        return hidden * hidden

    checkpoint(layer, torch.ones(3), use_reentrant=False).sum().backward()
    assert torch.equal(weight.grad, torch.full((3,), 2.0))
