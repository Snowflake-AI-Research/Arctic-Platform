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
"""Unit tests for vLLM GDN Q/K/V LoRA packed_modules_mapping and receiver splitting."""

from __future__ import annotations

import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from arctic_platform.inference.vllm import gdn_qkv_lora


def _install_fake_module(monkeypatch, name: str, **attrs) -> ModuleType:
    parts = name.split(".")
    for idx in range(1, len(parts)):
        parent_name = ".".join(parts[:idx])
        if parent_name not in sys.modules:
            parent = ModuleType(parent_name)
            parent.__path__ = []
            monkeypatch.setitem(sys.modules, parent_name, parent)
    mod = ModuleType(name)
    vars(mod).update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    if len(parts) > 1:
        setattr(sys.modules[".".join(parts[:-1])], parts[-1], mod)
    return mod


def test_ensure_gdn_qkv_lora_upgrades_legacy_mapping_and_generalizes_merged_lora(monkeypatch):
    monkeypatch.setattr(gdn_qkv_lora, "_PATCHED", False)

    class LegacyQwen35Base:
        packed_modules_mapping = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    class AlreadyUpdatedQwen35:
        packed_modules_mapping = {"in_proj_qkvz": ["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z"]}

    class MergedColumnParallelLinear:
        def __init__(self, output_sizes, tp_size=1):
            self.output_sizes = output_sizes
            self.tp_size = tp_size

    class MergedColumnParallelLinearWithLoRA:
        @classmethod
        def can_replace_layer(cls, source_layer, lora_config, packed_modules_list, model_config=None):
            return (
                not getattr(lora_config, "fully_sharded_loras", False)
                and isinstance(source_layer, MergedColumnParallelLinear)
                and len(packed_modules_list) == 2
            )

    class MergedColumnParallelLinearWithShardedLoRA:
        def __init__(self):
            self.tp_rank = 1
            self.lora_a_stacked = (torch.zeros(1, 4, 2),)

        def slice_lora_a(self, lora_a):
            assert len(lora_a) == 2
            return [a[2:4, :] if a is not None else None for a in lora_a]

    _install_fake_module(
        monkeypatch,
        "vllm.model_executor.models.qwen3_5",
        Qwen3_5ForCausalLMBase=LegacyQwen35Base,
        Qwen3_5ForConditionalGeneration=AlreadyUpdatedQwen35,
    )
    _install_fake_module(
        monkeypatch,
        "vllm.model_executor.layers.linear",
        MergedColumnParallelLinear=MergedColumnParallelLinear,
    )
    _install_fake_module(
        monkeypatch,
        "vllm.lora.layers.column_parallel_linear",
        MergedColumnParallelLinearWithLoRA=MergedColumnParallelLinearWithLoRA,
        MergedColumnParallelLinearWithShardedLoRA=MergedColumnParallelLinearWithShardedLoRA,
    )

    gdn_qkv_lora.ensure_gdn_qkv_lora()
    assert LegacyQwen35Base.packed_modules_mapping["in_proj_qkvz"] == [
        "in_proj_q",
        "in_proj_k",
        "in_proj_v",
        "in_proj_z",
    ]
    assert AlreadyUpdatedQwen35.packed_modules_mapping["in_proj_qkvz"] == [
        "in_proj_q",
        "in_proj_k",
        "in_proj_v",
        "in_proj_z",
    ]

    lora_cfg = SimpleNamespace(fully_sharded_loras=False)
    four_slice = MergedColumnParallelLinear([8, 8, 12, 12])
    assert MergedColumnParallelLinearWithLoRA.can_replace_layer(
        four_slice, lora_cfg, ["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z"]
    )
    assert not MergedColumnParallelLinearWithLoRA.can_replace_layer(
        four_slice, lora_cfg, ["in_proj_qkv", "in_proj_z"]
    )

    sharded = MergedColumnParallelLinearWithShardedLoRA()
    a_tensors = [torch.arange(16).reshape(4, 4) for _ in range(3)] + [None]
    sliced = sharded.slice_lora_a(a_tensors)
    assert len(sliced) == 4
    assert sliced[3] is None
    assert torch.equal(sliced[0], a_tensors[0][2:4, :])

    # Idempotent second call.
    gdn_qkv_lora.ensure_gdn_qkv_lora()


class _FakeLoRALayerWeights:
    def __init__(self, module_name, rank, lora_alpha, lora_a, lora_b, embeddings_tensor=None, scaling=None):
        self.module_name = module_name
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.lora_a = lora_a
        self.lora_b = lora_b
        self.embeddings_tensor = embeddings_tensor
        self.scaling = scaling


def _fake_served_model(*, packed_qkvz, output_sizes=(8, 8, 12, 12), wrapped=False):
    class _Qkvz(nn.Module):
        def __init__(self):
            super().__init__()
            self.output_sizes = list(output_sizes)

    class _BaseWrapper(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base_layer = base

    class _LinearAttn(nn.Module):
        def __init__(self):
            super().__init__()
            qkvz = _Qkvz()
            self.in_proj_qkvz = _BaseWrapper(qkvz) if wrapped else qkvz

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = _LinearAttn()

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Layer()])

    class _Model(nn.Module):
        packed_modules_mapping = {"in_proj_qkvz": list(packed_qkvz)}

        def __init__(self):
            super().__init__()
            self.model = _Inner()

    return _Model()


def _load_split_fused_gdn_qkv_loras():
    try:
        from arctic_platform.inference.server.weight_sync.receiver import _split_fused_gdn_qkv_loras

        return _split_fused_gdn_qkv_loras
    except ImportError:
        import ast
        from pathlib import Path

        receiver_path = (
            Path(__file__).resolve().parents[3] / "arctic_platform/inference/server/weight_sync/receiver.py"
        )
        tree = ast.parse(receiver_path.read_text())
        wanted = {"_resolve_gdn_qkvz_output_sizes", "_split_fused_gdn_qkv_loras"}
        tree.body = [
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted],
        ]
        ast.fix_missing_locations(tree)
        ns = {"torch": torch}
        exec(compile(tree, str(receiver_path), "exec"), ns)
        return ns["_split_fused_gdn_qkv_loras"]


def test_split_fused_gdn_qkv_loras_splits_legacy_and_passes_separate_through(monkeypatch):
    _split_fused_gdn_qkv_loras = _load_split_fused_gdn_qkv_loras()

    _install_fake_module(monkeypatch, "vllm.lora.lora_weights", LoRALayerWeights=_FakeLoRALayerWeights)

    model = _fake_served_model(
        packed_qkvz=["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z"],
        output_sizes=(8, 8, 12, 12),
        wrapped=True,
    )

    # 1. Separate in_proj_{q,k,v} adapters pass straight through untouched.
    sep_loras = {
        "model.layers.0.linear_attn.in_proj_q": _FakeLoRALayerWeights(
            "model.layers.0.linear_attn.in_proj_q", 4, 8, torch.ones(4, 16), torch.ones(8, 4)
        ),
        "model.layers.0.linear_attn.in_proj_v": _FakeLoRALayerWeights(
            "model.layers.0.linear_attn.in_proj_v", 4, 8, torch.ones(4, 16), torch.ones(12, 4)
        ),
    }
    sep_adapter = SimpleNamespace(loras=dict(sep_loras))
    assert _split_fused_gdn_qkv_loras(sep_adapter, model) == 0
    assert set(sep_adapter.loras) == set(sep_loras)

    # 2. Legacy fused in_proj_qkv splits cleanly into Q, K, V sharing lora_a and sliced lora_b.
    lora_a = torch.randn(4, 16)
    lora_b = torch.randn(28, 4)
    fused_key = "model.layers.0.linear_attn.in_proj_qkv"
    fused_adapter = SimpleNamespace(
        loras={
            fused_key: _FakeLoRALayerWeights(fused_key, 4, 8, lora_a, lora_b, scaling=2.0),
        }
    )
    assert _split_fused_gdn_qkv_loras(fused_adapter, model) == 1
    assert fused_key not in fused_adapter.loras
    assert set(fused_adapter.loras) == {
        "model.layers.0.linear_attn.in_proj_q",
        "model.layers.0.linear_attn.in_proj_k",
        "model.layers.0.linear_attn.in_proj_v",
    }
    q = fused_adapter.loras["model.layers.0.linear_attn.in_proj_q"]
    k = fused_adapter.loras["model.layers.0.linear_attn.in_proj_k"]
    v = fused_adapter.loras["model.layers.0.linear_attn.in_proj_v"]
    assert torch.equal(q.lora_a, lora_a)
    assert torch.equal(k.lora_a, lora_a)
    assert torch.equal(v.lora_a, lora_a)
    assert torch.equal(q.lora_b, lora_b[:8])
    assert torch.equal(k.lora_b, lora_b[8:16])
    assert torch.equal(v.lora_b, lora_b[16:28])
    assert q.scaling == 2.0

    # 3. Shape mismatch fails loudly.
    bad_adapter = SimpleNamespace(
        loras={fused_key: _FakeLoRALayerWeights(fused_key, 4, 8, lora_a, torch.randn(20, 4))}
    )
    with pytest.raises(ValueError, match="expected dim0=28"):
        _split_fused_gdn_qkv_loras(bad_adapter, model)

    # 4. No-op when model still declares legacy 2-entry mapping.
    legacy_model = _fake_served_model(packed_qkvz=["in_proj_qkv", "in_proj_z"])
    legacy_adapter = SimpleNamespace(loras={fused_key: _FakeLoRALayerWeights(fused_key, 4, 8, lora_a, lora_b)})
    assert _split_fused_gdn_qkv_loras(legacy_adapter, legacy_model) == 0
    assert list(legacy_adapter.loras) == [fused_key]
