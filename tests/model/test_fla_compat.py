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

from types import SimpleNamespace

import pytest

from arctic_platform.model.implementations.gpu import fla_compat


@pytest.mark.parametrize(
    ("getter", "current", "previous", "symbol"),
    [
        (fla_compat.get_causal_conv1d, "fla.modules.causal_conv1d", "fla.modules.conv", "causal_conv1d"),
        (
            fla_compat.get_rms_norm_gated,
            "fla.modules.norm.fused_norm_gate",
            "fla.modules.fused_norm_gate",
            "rms_norm_gated",
        ),
    ],
)
@pytest.mark.parametrize("use_previous", [False, True])
def test_fla_module_layouts(monkeypatch, getter, current, previous, symbol, use_previous):
    expected = object()
    calls = []

    def import_module(name):
        calls.append(name)
        if name == current and use_previous:
            raise ModuleNotFoundError(name=name)
        assert name == (previous if use_previous else current)
        return SimpleNamespace(**{symbol: expected})

    monkeypatch.setattr(fla_compat.importlib, "import_module", import_module)
    assert getter() is expected
    assert calls == ([current, previous] if use_previous else [current])


def test_fla_internal_import_error_is_not_hidden(monkeypatch):
    def import_module(_name):
        raise ModuleNotFoundError(name="triton")

    monkeypatch.setattr(fla_compat.importlib, "import_module", import_module)
    with pytest.raises(ModuleNotFoundError) as exc:
        fla_compat.get_causal_conv1d()
    assert exc.value.name == "triton"


@pytest.mark.parametrize("use_previous", [False, True])
def test_fla_forward_norm_kernel_layouts(monkeypatch, use_previous):
    gated, l2 = object(), object()
    calls = []
    modules = {
        "fused_norm_gate": SimpleNamespace(layer_norm_gated_fwd_kernel=gated),
        "l2norm": SimpleNamespace(l2norm_fwd_kernel=l2),
    }

    def import_module(name):
        calls.append(name)
        if ".norm." in name and use_previous:
            raise ModuleNotFoundError(name=name)
        return modules[name.rsplit(".", 1)[-1]]

    monkeypatch.setattr(fla_compat.importlib, "import_module", import_module)
    assert fla_compat.get_norm_fwd_kernels() == (gated, l2)
    expected = []
    for module in ("fused_norm_gate", "l2norm"):
        expected.append(f"fla.modules.norm.{module}")
        if use_previous:
            expected.append(f"fla.modules.{module}")
    assert calls == expected


def test_installed_fla_exports_required_kernels():
    pytest.importorskip("fla")
    from arctic_platform.model.implementations.gpu import vllm_rounding

    assert callable(fla_compat.get_causal_conv1d())
    assert vllm_rounding.fla_rms_norm_gated is fla_compat.get_rms_norm_gated()
