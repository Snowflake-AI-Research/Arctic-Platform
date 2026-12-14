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

from arctic_platform.inference.vllm import gdn_batch_invariance


class _Autotuner:
    def __init__(self, configs, fn):
        self.configs = list(configs)
        self.cache = {"stale": configs[-1]}
        self.fn = fn


class _Heuristics:
    def __init__(self, fn):
        self.fn = fn


class _ModelRegistry:
    def __init__(self, models):
        self.models = models
        self.registered = {}

    def register_model(self, arch, model_cls):
        self.registered[arch] = model_cls
        module_name, class_name = model_cls.split(":")
        self.models[arch] = types.SimpleNamespace(module_name=module_name, class_name=class_name)


@pytest.fixture
def fake_modules(monkeypatch):
    autotuner_module = types.ModuleType("triton.runtime.autotuner")
    autotuner_module.Autotuner = _Autotuner
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    monkeypatch.setitem(sys.modules, "triton.runtime", types.ModuleType("triton.runtime"))
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", autotuner_module)

    kernels = {}
    prefix = "vllm.third_party.flash_linear_attention.ops"
    for name in ("vllm", "vllm.third_party", "vllm.third_party.flash_linear_attention", prefix):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name in gdn_batch_invariance._FLA_AUTOTUNED_MODULES:
        module = types.ModuleType(f"{prefix}.{name}")
        kernel = _Heuristics(_Autotuner(["a", "b", "c"], fn=object()))
        module.kernel = kernel
        kernels[name] = kernel
        monkeypatch.setitem(sys.modules, f"{prefix}.{name}", module)
    layernorm_guard = types.ModuleType(f"{prefix}.layernorm_guard")
    layernorm_guard.calc_rows_per_block = lambda M, device: 8
    monkeypatch.setitem(sys.modules, f"{prefix}.layernorm_guard", layernorm_guard)
    sys.modules[prefix].layernorm_guard = layernorm_guard

    backend = type("GDNAttentionBackend", (), {"supports_batch_invariance": classmethod(lambda cls: False)})
    gdn_attn = types.ModuleType("vllm.v1.attention.backends.gdn_attn")
    gdn_attn.GDNAttentionBackend = backend
    for name in ("vllm.v1", "vllm.v1.attention", "vllm.v1.attention.backends"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.gdn_attn", gdn_attn)

    # vLLM 0.34 on CUDA: the multimodal class comes from the NVIDIA variant, the text-only one is still generic.
    registry = _ModelRegistry({
        "Qwen3_5ForConditionalGeneration": types.SimpleNamespace(module_name="vllm.models.qwen3_5"),
        "Qwen3_5ForCausalLM": types.SimpleNamespace(module_name=gdn_batch_invariance._GENERIC_QWEN3_5_MODULE),
    })  # fmt: skip
    sys.modules["vllm"].ModelRegistry = registry
    generic = types.ModuleType(gdn_batch_invariance._GENERIC_QWEN3_5_MODULE)
    for arch in gdn_batch_invariance._QWEN3_5_ARCHITECTURES:
        setattr(generic, arch, type(arch, (), {}))
    for name in ("vllm.model_executor", "vllm.model_executor.models"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, generic.__name__, generic)

    monkeypatch.setattr(gdn_batch_invariance, "_PINNED", False)
    monkeypatch.setattr(gdn_batch_invariance, "_APPLIED", False)
    return kernels, layernorm_guard, backend, registry


def test_pin_keeps_one_config_through_wrappers_and_one_row_per_block(fake_modules):
    kernels, layernorm_guard, _, _ = fake_modules
    assert gdn_batch_invariance.pin_gdn_kernels() == len(kernels)
    for kernel in kernels.values():
        assert kernel.fn.configs == ["a"] and kernel.fn.cache == {}
    assert layernorm_guard.calc_rows_per_block(4096, None) == 1


def test_a_kernel_whose_configs_depend_on_the_import_pins_the_block_sizes_both_lists_hold():
    def chunk_fwd_kernel_o():
        pass

    config = lambda bk, bv, warps: types.SimpleNamespace(kwargs={"BK": bk, "BV": bv}, num_warps=warps)  # noqa: E731
    # The list FLA builds when it is imported before CUDA is initialized starts at 32-wide blocks.
    tuner = _Autotuner([config(32, 32, 2), config(32, 64, 2), config(64, 32, 2), config(64, 64, 2), config(64, 64, 4)],
                       fn=object())  # fmt: skip
    tuner.base_fn = chunk_fwd_kernel_o
    assert gdn_batch_invariance._pin_autotuner(tuner, _Autotuner) == 1
    assert [(c.kwargs, c.num_warps) for c in tuner.configs] == [({"BK": 64, "BV": 64}, 2)]


def test_patch_is_opt_in(fake_modules, monkeypatch):
    kernels, _, backend, registry = fake_modules
    monkeypatch.delenv(gdn_batch_invariance.ENV_VAR, raising=False)
    gdn_batch_invariance.ensure_gdn_batch_invariance()
    assert backend.supports_batch_invariance() is False
    assert all(len(kernel.fn.configs) == 3 for kernel in kernels.values())
    assert registry.registered == {}

    monkeypatch.setenv(gdn_batch_invariance.ENV_VAR, "1")
    gdn_batch_invariance.ensure_gdn_batch_invariance()
    assert backend.supports_batch_invariance() is True
    assert all(kernel.fn.configs == ["a"] for kernel in kernels.values())
    assert list(registry.registered) == ["Qwen3_5ForConditionalGeneration"]


def test_qwen3_5_is_served_from_the_generic_implementation(fake_modules):
    *_, registry = fake_modules
    generic = gdn_batch_invariance._GENERIC_QWEN3_5_MODULE
    assert gdn_batch_invariance.serve_generic_qwen3_5() == ["Qwen3_5ForConditionalGeneration"]
    assert registry.registered == {"Qwen3_5ForConditionalGeneration": f"{generic}:Qwen3_5ForConditionalGeneration"}
    assert gdn_batch_invariance.serve_generic_qwen3_5() == []
