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

"""CPU tests for loading a checkpoint's PEFT adapter pack into the sampler."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from arctic_platform.common.peft import INKLING2_EXPERT_LORA_METADATA
from arctic_platform.common.peft import expert_lora_refusal
from arctic_platform.inference.server import engine_builder
from arctic_platform.inference.server.weight_sync.receiver import WeightSyncExtension

TEXT_ONLY_NAME = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
NESTED_NAME = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
SERVED_NAME = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight"


def _decoder() -> nn.Module:
    root = nn.Module()
    root.layers = nn.ModuleList([nn.Linear(2, 2)])
    return root


def _extension(model: nn.Module, adapter_manager=None) -> WeightSyncExtension:
    ext = object.__new__(WeightSyncExtension)
    ext.model_runner = SimpleNamespace(model=model, lora_manager=SimpleNamespace(_adapter_manager=adapter_manager))
    return ext


def test_served_lora_names_moves_trainer_roots_under_a_multimodal_wrapper():
    served = nn.Module()
    served.language_model = nn.Module()
    served.language_model.model = _decoder()

    names = _extension(served).served_lora_names([TEXT_ONLY_NAME, NESTED_NAME])

    assert names == [SERVED_NAME, SERVED_NAME]


def test_served_lora_names_moves_lm_head_under_a_multimodal_wrapper():
    lm_head_name = "base_model.model.lm_head.lora_A.weight"
    served_lm_head_name = "base_model.model.language_model.lm_head.lora_A.weight"

    multimodal = nn.Module()
    multimodal.language_model = nn.Module()
    multimodal.language_model.model = _decoder()
    assert _extension(multimodal).served_lora_names([lm_head_name, served_lm_head_name]) == [
        served_lm_head_name,
        served_lm_head_name,
    ]

    dense = nn.Module()
    dense.model = _decoder()
    assert _extension(dense).served_lora_names([lm_head_name]) == [lm_head_name]


def test_served_lora_names_keeps_a_dense_models_names():
    served = nn.Module()
    served.model = _decoder()

    assert _extension(served).served_lora_names([TEXT_ONLY_NAME]) == [TEXT_ONLY_NAME]


def test_unbound_lora_modules_lists_adapter_modules_with_no_served_layer():
    loras = {"model.layers.0.self_attn.qkv_proj": object(), "model.layers.0.self_attn.q_proj": object()}
    manager = SimpleNamespace(
        get_adapter=lambda lora_int_id: SimpleNamespace(loras=loras) if lora_int_id == 1 else None,
        modules={"model.layers.0.self_attn.qkv_proj": object()},
    )
    ext = _extension(nn.Module(), manager)

    assert ext.unbound_lora_modules(1) == ["model.layers.0.self_attn.q_proj"]
    with pytest.raises(RuntimeError, match="not registered"):
        ext.unbound_lora_modules(2)


class _Engine:
    def __init__(self, unbound_per_rank, support_per_rank=None):
        self.unbound_per_rank = unbound_per_rank
        self.support_per_rank = support_per_rank or [{"model": "m", "architecture": "Qwen3ForCausalLM"}]
        self.requests = []

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        if method == "served_lora_names":
            (names,) = args
            return [[name.replace("base_model.model.model.", "base_model.model.language_model.model.") for name in names]]
        if method == "served_expert_lora_support":
            return self.support_per_rank
        assert method == "unbound_lora_modules" and args == (1,)
        return self.unbound_per_rank

    async def add_lora(self, request):
        self.requests.append(request)
        return True


def _pack(tmp_path):
    adapter_dir = tmp_path / "default"
    adapter_dir.mkdir()
    save_file({TEXT_ONLY_NAME: torch.ones(2, 2)}, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "target_modules": ["q_proj"]}))
    return adapter_dir


def test_checkpoint_lora_adapter_loads_under_served_names(tmp_path):
    adapter_dir = _pack(tmp_path)
    engine = _Engine(unbound_per_rank=[[], []])

    loaded_lora = asyncio.run(engine_builder._load_checkpoint_lora(engine, str(adapter_dir)))

    [request] = engine.requests
    assert request.lora_path != str(adapter_dir)
    loaded = load_file(f"{request.lora_path}/adapter_model.safetensors")
    assert list(loaded) == [SERVED_NAME]
    assert torch.equal(loaded[SERVED_NAME], torch.ones(2, 2))
    with open(f"{request.lora_path}/adapter_config.json") as f:
        assert json.load(f)["target_modules"] == ["q_proj"]
    assert loaded_lora.int_id == 1
    assert loaded_lora.served_dir.name == request.lora_path


@pytest.mark.parametrize("entry", [None, ["mapped", "A", 0], ["mapped", "C", 8]])
def test_checkpoint_lora_rejects_invalid_expert_mapping(tmp_path, entry):
    adapter_dir = _pack(tmp_path)
    save_file(
        {TEXT_ONLY_NAME: torch.ones(2, 2)},
        str(adapter_dir / "adapter_model.safetensors"),
        metadata={"format": "pt", INKLING2_EXPERT_LORA_METADATA: json.dumps({TEXT_ONLY_NAME: entry})},
    )
    engine = _Engine(unbound_per_rank=[[]])

    with pytest.raises(ValueError, match="Invalid Inkling 2 expert adapter mapping"):
        asyncio.run(engine_builder._load_checkpoint_lora(engine, str(adapter_dir)))
    assert engine.requests == []


def test_the_remapped_adapter_lives_as_long_as_the_engine(tmp_path):
    import gc
    import os

    engine = _Engine(unbound_per_rank=[[], []])
    loaded_lora = asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_pack(tmp_path))))
    served = loaded_lora.served_dir.name
    [request] = engine.requests

    # A caller that keeps only the engine still has the directory vLLM reloads an evicted adapter from.
    del loaded_lora, request
    gc.collect()
    assert os.path.isdir(served)

    del engine
    gc.collect()
    assert not os.path.exists(served)


def test_checkpoint_lora_adapter_tolerates_modules_another_rank_serves(tmp_path):
    engine = _Engine(unbound_per_rank=[["layers.3.self_attn.qkv_proj"], []])

    asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_pack(tmp_path))))

    assert len(engine.requests) == 1


def test_checkpoint_lora_adapter_fails_when_a_module_binds_nowhere(tmp_path):
    engine = _Engine(unbound_per_rank=[["model.layers.0.self_attn.q_proj"], ["model.layers.0.self_attn.q_proj"]])

    with pytest.raises(RuntimeError, match="1 module"):
        asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_pack(tmp_path))))


INKLING2 = "Inkling2ForConditionalGeneration"
EXPERT_NAME = "base_model.model.model.layers.0.mlp.experts.w13_weight.lora_A.weight"
NESTED_EXPERT_NAME = "base_model.model.model.layers.0.mlp.experts.base_layer.lora_A.weight"


def _expert_pack(tmp_path, name=EXPERT_NAME, target_parameters=()):
    adapter_dir = tmp_path / "default"
    adapter_dir.mkdir()
    tensors = {TEXT_ONLY_NAME: torch.ones(2, 2), name: torch.ones(2, 2)}
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
    config = {"r": 2, "target_modules": ["q_proj", "w13_weight"], "target_parameters": list(target_parameters)}
    (adapter_dir / "adapter_config.json").write_text(json.dumps(config))
    return adapter_dir


def test_checkpoint_expert_lora_is_refused_when_served_experts_take_no_lora(tmp_path):
    support = {"model": "Inkling-2-Small-MXFP8", "architecture": INKLING2,
               "experts_without_lora": [("model.layers.0.mlp", "MXFP8"), ("model.layers.1.mlp", "MXFP8")]}
    engine = _Engine(unbound_per_rank=[[]], support_per_rank=[support])

    with pytest.raises(RuntimeError) as err:
        asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_expert_pack(tmp_path))))

    message = str(err.value)
    for part in ("Inkling-2-Small-MXFP8", "MXFP8", "model.layers.0.mlp", "experts.w13_weight", "needs BF16 experts"):
        assert part in message
    assert engine.requests == []


def test_checkpoint_lora_without_expert_tensors_loads_on_experts_that_take_no_lora(tmp_path):
    support = {"model": "m", "architecture": INKLING2, "experts_without_lora": [("model.layers.0.mlp", "NVFP4")]}
    engine = _Engine(unbound_per_rank=[[]], support_per_rank=[support])

    asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_pack(tmp_path))))

    assert len(engine.requests) == 1


def test_checkpoint_lora_saved_before_the_served_expert_layout_is_refused(tmp_path):
    engine = _Engine(unbound_per_rank=[[]], support_per_rank=[{"model": "m", "architecture": INKLING2}])

    with pytest.raises(RuntimeError, match="predates the served Inkling 2 expert layout.*re-save") as err:
        asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_expert_pack(tmp_path, NESTED_EXPERT_NAME))))

    assert "layers.0.mlp.experts.base_layer.lora_A.weight" in str(err.value)
    assert engine.requests == []


@pytest.mark.parametrize(
    "architecture, target_parameters, is_3d",
    [
        # Inkling 2: the tensor names decide (served w13_weight names are 2D mode), not target_parameters.
        (INKLING2, ["experts.gate_up_proj"], False),
        # Other MoE families keep target_parameters, including PEFT's experts.base_layer names.
        ("Qwen3MoeForCausalLM", ["experts.gate_up_proj"], True),
        ("Qwen3MoeForCausalLM", [], False),
    ],
)
def test_checkpoint_lora_3d_flag_follows_the_family_rule(tmp_path, architecture, target_parameters, is_3d):
    name = EXPERT_NAME if architecture == INKLING2 else NESTED_EXPERT_NAME
    engine = _Engine(unbound_per_rank=[[]], support_per_rank=[{"model": "m", "architecture": architecture}])

    loaded = asyncio.run(
        engine_builder._load_checkpoint_lora(engine, str(_expert_pack(tmp_path, name, target_parameters)))
    )

    [request] = engine.requests
    assert request.is_3d_lora_weight is is_3d and loaded.is_3d is is_3d


def test_served_expert_lora_support_names_experts_that_take_no_lora():
    class Experts(nn.Module):
        supports_lora = False

        def __init__(self, nvfp4):
            super().__init__()
            self.nvfp4 = nvfp4

    class MoE(nn.Module):
        def __init__(self, experts):
            super().__init__()
            self.experts = experts

    served = nn.Module()
    served.layers = nn.ModuleList([MoE(Experts(False)), MoE(Experts(True)), MoE(nn.Linear(2, 2))])
    ext = _extension(served)
    ext.model_config = SimpleNamespace(served_model_name="Inkling-2-Small-MXFP8", model="/ckpt")

    support = ext.served_expert_lora_support()

    assert support["model"] == "Inkling-2-Small-MXFP8"
    assert support["experts_without_lora"] == [("layers.0", "MXFP8"), ("layers.1", "NVFP4")]


@pytest.mark.parametrize("served_name", ["Inkling-2-Small-MXFP8", "acme/inkling-two-small-8bit-v3", "/ckpt/renamed"])
def test_expert_lora_refusal_decides_from_the_served_experts_not_the_model_name(served_name):
    """A renamed or variant 8-bit Inkling 2 is refused as the listed name is: the served experts decide, not a name."""

    class Experts(nn.Module):
        supports_lora = False
        nvfp4 = False

    class MoE(nn.Module):
        def __init__(self, experts):
            super().__init__()
            self.experts = experts

    names = [TEXT_ONLY_NAME, EXPERT_NAME]
    quantized = nn.Module()
    quantized.layers = nn.ModuleList([MoE(Experts())])
    ext = _extension(quantized)
    ext.model_config = SimpleNamespace(served_model_name=served_name, model="/ckpt")

    refusal = expert_lora_refusal("/ckpt/default", names, ext.served_expert_lora_support())

    assert refusal is not None and served_name in refusal and "MXFP8" in refusal

    bf16 = nn.Module()
    bf16.layers = nn.ModuleList([MoE(nn.Linear(2, 2))])
    ext = _extension(bf16)
    ext.model_config = SimpleNamespace(served_model_name=served_name, model="/ckpt")

    assert expert_lora_refusal("/ckpt/default", names, ext.served_expert_lora_support()) is None


def test_lora_sync_fails_on_modules_no_rank_binds():
    from arctic_platform.inference.server.worker import _raise_on_unbound_synced_lora

    expert = "model.layers.0.mlp_w13"
    # A module only another pipeline stage serves is unbound on one rank: not a failure.
    _raise_on_unbound_synced_lora([{"lora_unbound_modules": ["model.layers.3.attn.qkvr"]}, {}], "a", 1)
    _raise_on_unbound_synced_lora([{"lora_unbound_modules": []}], "a", 1)
    with pytest.raises(RuntimeError, match=r"LoRA weight sync failed: .*'a' \(id 1\).*1 module.*mlp_w13"):
        _raise_on_unbound_synced_lora([{"lora_unbound_modules": [expert]}, {"lora_unbound_modules": [expert]}], "a", 1)
