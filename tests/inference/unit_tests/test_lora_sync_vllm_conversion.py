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

"""The synced-LoRA binding check against vLLM 0.34's own adapter conversion.

Needs vLLM installed (it runs on CPU) and is skipped without it, so CI's CPU jobs skip it; run it in a sampler image.
``test_checkpoint_lora_restore.py`` covers the same cases in CI with a reduced copy of the conversion.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

model_manager = pytest.importorskip("vllm.lora.model_manager")

from vllm.lora import lora_model as lora_model_module  # noqa: E402
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA  # noqa: E402
from vllm.lora.layers.fused_moe import FusedMoEWithLoRA  # noqa: E402

from arctic_platform.inference.server.weight_sync import receiver  # noqa: E402

EXPERTS = "model.layers.0.mlp.experts"
QKV = "model.layers.0.self_attn.qkv_proj"
O_PROJ = "model.layers.0.self_attn.o_proj"
NUM_EXPERTS, RANK, HIDDEN, INTERMEDIATE = 4, 2, 8, 6
CONFIG = {
    "peft_type": "LORA",
    "task_type": "CAUSAL_LM",
    "r": RANK,
    "lora_alpha": 2 * RANK,
    "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


@pytest.fixture(autouse=True)
def _no_pinned_memory(monkeypatch):
    # Pinning needs a GPU driver; the conversion does not depend on it.
    monkeypatch.setattr(lora_model_module, "PIN_MEMORY", False)
    monkeypatch.setattr(model_manager, "PIN_MEMORY", False)


def _experts(cls):
    module = object.__new__(cls)
    nn.Module.__init__(module)
    module.moe_config = SimpleNamespace(
        num_experts=NUM_EXPERTS,
        num_local_experts=NUM_EXPERTS,
        moe_parallel_config=SimpleNamespace(ep_rank=0, use_ep=False),
    )
    module.w13_lora_a_stacked = (torch.zeros(1, NUM_EXPERTS, RANK, HIDDEN),)
    return module


def _manager(experts_cls, packed_experts=None, mixed=False):
    """A vLLM 0.34 LRU LoRA manager over a layer's attention and routed experts, without a model behind it.

    ``mixed`` is ``enable_mixed_moe_lora_format``: a 2D experts wrapper that also takes fused 3D adapters.
    """
    manager = object.__new__(model_manager.LRUCacheLoRAModelManager)
    manager.model = SimpleNamespace(config=SimpleNamespace(architectures=["Qwen3MoeForCausalLM"]))
    manager.modules = {QKV: object(), O_PROJ: object(), EXPERTS: _experts(experts_cls)}
    manager.packed_modules = {QKV: [f"model.layers.0.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj")]}
    if packed_experts:
        manager.packed_modules[EXPERTS] = packed_experts
    manager.is_pooling_model = False
    manager.supports_mm = False
    manager._is_3d_moe_model = experts_cls is FusedMoE3DWithLoRA
    manager._enable_mixed_moe_lora_format = mixed
    manager._enable_moe_shared_loras = False
    manager._is_non_gated_moe = False
    return manager


def _lora(rows, columns):
    return torch.randn(rows, columns)


def _attention():
    tensors = {}
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        tensors[f"base_model.model.model.layers.0.self_attn.{name}.lora_A.weight"] = _lora(RANK, HIDDEN)
        tensors[f"base_model.model.model.layers.0.self_attn.{name}.lora_B.weight"] = _lora(HIDDEN, RANK)
    return tensors


def _fused_3d_experts():
    """PEFT's layout for fused 3D experts: ``experts.base_layer`` holds gate/up, ``experts`` holds down."""
    return {
        f"base_model.model.{EXPERTS}.base_layer.lora_A.weight": _lora(RANK * NUM_EXPERTS, HIDDEN),
        f"base_model.model.{EXPERTS}.base_layer.lora_B.weight": _lora(2 * INTERMEDIATE, RANK * NUM_EXPERTS),
        f"base_model.model.{EXPERTS}.lora_A.weight": _lora(RANK * NUM_EXPERTS, INTERMEDIATE),
        f"base_model.model.{EXPERTS}.lora_B.weight": _lora(HIDDEN, RANK * NUM_EXPERTS),
    }


def _per_expert_2d():
    tensors = {}
    for expert in range(NUM_EXPERTS):
        for proj, (inputs, outputs) in {
            "w1": (HIDDEN, INTERMEDIATE), "w2": (INTERMEDIATE, HIDDEN), "w3": (HIDDEN, INTERMEDIATE)
        }.items():
            tensors[f"base_model.model.{EXPERTS}.{expert}.{proj}.lora_A.weight"] = _lora(RANK, inputs)
            tensors[f"base_model.model.{EXPERTS}.{expert}.{proj}.lora_B.weight"] = _lora(outputs, RANK)
    return tensors


def _build(tensors):
    return receiver._build_lora_model(1, tensors, CONFIG, torch.device("cpu"), torch.float32)


def test_a_fused_3d_expert_adapter_binds_once_vllm_converts_it():
    manager = _manager(FusedMoE3DWithLoRA)
    lora_model = _build({**_attention(), **_fused_3d_experts()})
    assert lora_model.is_3d_lora_weight
    # Before vLLM converts it, no served layer's own lookup reads the gate/up half.
    assert receiver._unbound_lora_modules(manager, lora_model) == [f"{EXPERTS}.base_layer"]

    assert receiver._convert_lora_model(manager, lora_model) == []
    assert receiver._unbound_lora_modules(manager, lora_model) == []
    gate_up, down = lora_model.loras[EXPERTS].lora_a
    assert gate_up.shape == (NUM_EXPERTS, RANK, HIDDEN) and down.shape == (NUM_EXPERTS, RANK, INTERMEDIATE)
    assert not {"_get_lora_layer_weights", "_create_merged_loras_inplace"} & set(vars(manager))


def test_a_fused_3d_expert_adapter_binds_once_vllm_converts_it_for_a_2d_experts_layer():
    manager = _manager(FusedMoEWithLoRA, mixed=True)
    lora_model = _build({**_attention(), **_fused_3d_experts()})
    assert receiver._unbound_lora_modules(manager, lora_model) == [f"{EXPERTS}.base_layer"]

    assert receiver._convert_lora_model(manager, lora_model) == []
    assert receiver._unbound_lora_modules(manager, lora_model) == []
    w1, w2, w3 = lora_model.loras[EXPERTS].lora_b
    assert w1.shape == w3.shape == (NUM_EXPERTS, INTERMEDIATE, RANK) and w2.shape == (NUM_EXPERTS, HIDDEN, RANK)


def test_a_per_expert_adapter_binds_through_the_experts_packing():
    packed = [f"{EXPERTS}.{expert}.{proj}" for expert in range(NUM_EXPERTS) for proj in ("w1", "w2", "w3")]
    manager = _manager(FusedMoEWithLoRA, packed_experts=packed)
    lora_model = _build({**_attention(), **_per_expert_2d()})

    assert receiver._convert_lora_model(manager, lora_model) == []
    assert set(lora_model.loras) == {QKV, O_PROJ, EXPERTS}


def test_modules_vllm_never_reads_are_still_reported():
    manager = _manager(FusedMoE3DWithLoRA)
    gate_up_only = {name: t for name, t in _fused_3d_experts().items() if ".base_layer." in name}
    unserved = {
        "base_model.model.model.layers.0.self_attn.unserved_proj.lora_A.weight": _lora(RANK, HIDDEN),
        "base_model.model.model.layers.0.self_attn.unserved_proj.lora_B.weight": _lora(HIDDEN, RANK),
    }
    lora_model = _build({**_attention(), **gate_up_only, **unserved})

    assert receiver._convert_lora_model(manager, lora_model) == [
        f"{EXPERTS}.base_layer", "model.layers.0.self_attn.unserved_proj"
    ]
