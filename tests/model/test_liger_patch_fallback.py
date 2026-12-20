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

"""The liger patch keeps its norm and SwiGLU kernels when an architecture has no fused linear cross-entropy."""

from __future__ import annotations

import logging
import sys
import types

import pytest
from torch import nn

from arctic_platform.model.patches.liger import apply_liger


def _install_liger(monkeypatch, patcher):
    monkeypatch.setitem(sys.modules, "liger_kernel", types.ModuleType("liger_kernel"))
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", types.ModuleType("liger_kernel.transformers"))
    module = types.ModuleType("liger_kernel.transformers.monkey_patch")
    module._apply_liger_kernel_to_instance = patcher
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.monkey_patch", module)


def test_applies_the_fused_loss_when_the_architecture_supports_it(monkeypatch):
    calls = []
    _install_liger(monkeypatch, lambda **kwargs: calls.append(kwargs))
    apply_liger(nn.Linear(1, 1), ctx=None)
    assert [c["fused_linear_cross_entropy"] for c in calls] == [True]
    assert calls[0]["rms_norm"] and calls[0]["swiglu"] and not calls[0]["cross_entropy"]


def test_drops_only_the_fused_loss_when_liger_refuses_it(monkeypatch, caplog):
    calls = []

    def patcher(**kwargs):
        calls.append(kwargs)
        if kwargs["fused_linear_cross_entropy"]:
            raise NotImplementedError("LigerFusedLinearCrossEntropy is not available for Granite models.")

    _install_liger(monkeypatch, patcher)
    with caplog.at_level(logging.WARNING):
        apply_liger(nn.Linear(1, 1), ctx=None)
    assert [c["fused_linear_cross_entropy"] for c in calls] == [True, False]
    assert calls[1]["rms_norm"] and calls[1]["swiglu"]
    assert "without the fused cross-entropy" in caplog.text


def test_other_errors_still_propagate(monkeypatch):
    def patcher(**kwargs):
        raise ValueError("unsupported")

    _install_liger(monkeypatch, patcher)
    with pytest.raises(ValueError):
        apply_liger(nn.Linear(1, 1), ctx=None)
