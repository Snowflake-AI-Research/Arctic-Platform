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

import dataclasses
import importlib
import inspect
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

MODEL_MODULE = "arctic_platform.inference.vllm.cosmos3_lora_model"
HF_LM_PREFIX = "model.language_model."
LAYERS = 3
# Decoder layers of nvidia/Cosmos3-Nano's language model (``text_config.num_hidden_layers``).
NANO_LAYERS = 36
PROJECTIONS = {
    "self_attn.q_proj": "self_attn.qkv_proj",
    "self_attn.k_proj": "self_attn.qkv_proj",
    "self_attn.v_proj": "self_attn.qkv_proj",
    "self_attn.o_proj": "self_attn.o_proj",
    "mlp.gate_proj": "mlp.gate_up_proj",
    "mlp.up_proj": "mlp.gate_up_proj",
    "mlp.down_proj": "mlp.down_proj",
}


@dataclasses.dataclass
class FakeWeightsMapper:
    """vLLM's WeightsMapper semantics: prefix rules applied in order, ``|`` merges."""

    orig_to_new_prefix: dict = dataclasses.field(default_factory=dict)

    def _map_name(self, key):
        for prefix, new in self.orig_to_new_prefix.items():
            if key.startswith(prefix):
                if new is None:
                    return None
                key = key.replace(prefix, new, 1)
        return key

    def apply_list(self, values):
        return [m for m in map(self._map_name, values) if m is not None]

    def __or__(self, other):
        return FakeWeightsMapper({**self.orig_to_new_prefix, **other.orig_to_new_prefix})


def _served_names(lm_prefix):
    names = {"", "visual", "language_model", "language_model.lm_head"}
    for i in range(LAYERS):
        names.add(f"visual.blocks.{i}.attn.proj")
        for served in PROJECTIONS.values():
            names.add(f"{lm_prefix}layers.{i}.{served}")
    return names


def _load_cosmos3(monkeypatch, lm_prefix="language_model.model."):
    class Cosmos3ForConditionalGeneration:
        # The checkpoint's flat layout.
        hf_to_vllm_mapper = FakeWeightsMapper({"layers.": lm_prefix + "layers.", "blocks.": "visual.blocks."})

        # vLLM's in-tree signature; the fake reads its served module names off the config.
        def __init__(self, *, vllm_config, prefix=""):
            self._names = vllm_config.served_names
            self.prefix = prefix

        def named_modules(self):
            return ((n, None) for n in sorted(self._names))

    upstream = ModuleType("vllm.model_executor.models.cosmos3")
    upstream.Cosmos3ForConditionalGeneration = Cosmos3ForConditionalGeneration
    utils = ModuleType("vllm.model_executor.models.utils")
    utils.WeightsMapper = FakeWeightsMapper
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.delitem(sys.modules, MODEL_MODULE, raising=False)
    module = importlib.import_module(MODEL_MODULE)
    model = module.Cosmos3LoRAForConditionalGeneration(vllm_config=_config(_served_names(lm_prefix)))
    return module, model, Cosmos3ForConditionalGeneration


def _config(served_names, **kwargs):
    return SimpleNamespace(served_names=served_names, **kwargs)


def _hf_adapter_modules():
    return [f"{HF_LM_PREFIX}layers.{i}.{proj}" for i in range(LAYERS) for proj in PROJECTIONS]


def _module(mapper, peft_key):
    # vLLM's parse_fine_tuned_lora_name: strip base_model.model., map, keep the module path.
    assert peft_key.startswith("base_model.model.")
    mapped = mapper._map_name(peft_key[len("base_model.model.") :])
    return mapped.rsplit(".", 2)[0]


def test_cosmos3_init_names_vllm_config_and_prefix_as_vllm_initialize_model_needs(monkeypatch):
    # vLLM's initialize_model calls ``model_class(vllm_config=..., prefix=...)`` only when ``__init__`` names
    # both; ``*args, **kwargs`` makes it guess old-style arguments and pass neither.
    module, _, _ = _load_cosmos3(monkeypatch)
    cls = module.Cosmos3LoRAForConditionalGeneration
    params = inspect.signature(cls.__init__).parameters
    assert "vllm_config" in params
    assert "prefix" in params
    model = cls(vllm_config=_config(_served_names("language_model.model.")), prefix="model")
    assert model.prefix == "model"


def test_cosmos3_registration_points_vllm_at_the_lora_model(monkeypatch):
    from arctic_platform.inference.vllm import cosmos3_lora

    registry = Mock()
    vllm = ModuleType("vllm")
    vllm.ModelRegistry = registry
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setattr(cosmos3_lora, "_REGISTERED", False)
    cosmos3_lora.ensure_cosmos3_lora()
    cosmos3_lora.ensure_cosmos3_lora()
    registry.register_model.assert_called_once_with(
        "Cosmos3ForConditionalGeneration",
        "arctic_platform.inference.vllm.cosmos3_lora_model:Cosmos3LoRAForConditionalGeneration",
    )


@pytest.mark.parametrize("lm_prefix", ["language_model.model.", "model."])
def test_cosmos3_hf_adapter_binds_every_layer_and_projection(monkeypatch, lm_prefix):
    module, model, base = _load_cosmos3(monkeypatch, lm_prefix)
    assert issubclass(type(model), base)
    names = _served_names(lm_prefix)
    for hf in _hf_adapter_modules():
        for ab in ("lora_A", "lora_B"):
            served = _module(model.hf_to_vllm_mapper, f"base_model.model.{hf}.{ab}.weight")
            layer_proj = hf[len(HF_LM_PREFIX) :]
            assert served == lm_prefix + layer_proj
            i, proj = layer_proj.split(".", 2)[1], layer_proj.split(".", 2)[2]
            assert f"{lm_prefix}layers.{i}.{PROJECTIONS[proj]}" in names
    # The flat checkpoint layout keeps loading as before; the upstream class is untouched.
    mapper = model.hf_to_vllm_mapper
    assert mapper._map_name("layers.1.mlp.down_proj.weight") == f"{lm_prefix}layers.1.mlp.down_proj.weight"
    assert mapper._map_name("blocks.0.attn.proj.weight") == "visual.blocks.0.attn.proj.weight"
    assert HF_LM_PREFIX not in base.hf_to_vllm_mapper.orig_to_new_prefix


def test_cosmos3_mapper_refuses_when_no_target_binds(monkeypatch):
    module, _, _ = _load_cosmos3(monkeypatch)
    with pytest.raises(RuntimeError, match="model.language_model."):
        module.cosmos3_hf_lora_mapper(FakeWeightsMapper(), {"visual.blocks.0.attn.proj"})


def test_cosmos3_with_lora_enabled_refuses_when_no_target_binds(monkeypatch):
    module, _, _ = _load_cosmos3(monkeypatch)
    vllm_config = _config({"visual.blocks.0.attn.proj"}, lora_config=object())
    with pytest.raises(RuntimeError, match="model.language_model."):
        module.Cosmos3LoRAForConditionalGeneration(vllm_config=vllm_config)


@pytest.mark.parametrize("extra", [{"lora_config": None}, {}])
def test_cosmos3_without_lora_warns_and_keeps_the_base_mapper(monkeypatch, extra):
    module, _, base = _load_cosmos3(monkeypatch)
    logger = Mock()
    monkeypatch.setattr(module, "logger", logger)
    model = module.Cosmos3LoRAForConditionalGeneration(vllm_config=_config({"visual.blocks.0.attn.proj"}, **extra))
    assert model.hf_to_vllm_mapper is base.hf_to_vllm_mapper
    logger.warning.assert_called_once()
    assert "LoRA is not enabled" in logger.warning.call_args.args[0]


@pytest.mark.parametrize("lm_prefix", ["language_model.model.", "model."])
def test_cosmos3_synced_adapter_binds_like_the_disk_adapter(monkeypatch, lm_prefix):
    # The receiver remaps synced keys with these helpers before the same model mapper.
    from arctic_platform.inference.lora_keys import remap_lora_key
    from arctic_platform.inference.lora_keys import served_lm_module_prefix

    _, model, _ = _load_cosmos3(monkeypatch, lm_prefix)
    prefix = served_lm_module_prefix(model)
    for hf in _hf_adapter_modules():
        for ab in ("lora_A", "lora_B"):
            key = f"base_model.model.{hf}.{ab}.weight"
            disk = _module(model.hf_to_vllm_mapper, key)
            assert _module(model.hf_to_vllm_mapper, remap_lora_key(key, prefix)) == disk
            assert disk == lm_prefix + hf[len(HF_LM_PREFIX) :]


@pytest.mark.parametrize(
    "files, overrides",
    [
        # The checkpoint's own folders: the class patterns stay.
        (["transformer/model.safetensors", "vision_encoder/model.safetensors"], ["[tv]*er/*.safetensors"]),
        # Root shards only, with stray root files: no override, so vLLM's own patterns and index filtering apply.
        (["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "adapter_model.safetensors"], None),
        # No weights anywhere the fallback looks: the class patterns stay (vLLM reports the missing weights).
        (["default/adapter_model.safetensors"], ["[tv]*er/*.safetensors"]),
    ],
    ids=["own-folders", "root-shards", "no-root-weights"],
)
def test_cosmos3_root_shard_fallback_keeps_vllm_default_patterns(monkeypatch, tmp_path, files, overrides):
    module, _, base = _load_cosmos3(monkeypatch)
    monkeypatch.setattr(base, "allow_patterns_overrides", ["[tv]*er/*.safetensors"], raising=False)
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    config = _config(_served_names("language_model.model."), model_config=SimpleNamespace(model=str(tmp_path)))
    model = module.Cosmos3LoRAForConditionalGeneration(vllm_config=config)
    assert model.allow_patterns_overrides == overrides
    assert base.allow_patterns_overrides == ["[tv]*er/*.safetensors"]


def test_cosmos3_real_vllm_mapper_binds_nano_adapter_names(monkeypatch):
    # vLLM's own Cosmos3 class mapper and WeightsMapper, no fakes.
    pytest.importorskip("vllm")
    upstream = pytest.importorskip("vllm.model_executor.models.cosmos3")
    from vllm.model_executor.models.utils import WeightsMapper

    monkeypatch.delitem(sys.modules, MODEL_MODULE, raising=False)
    module = importlib.import_module(MODEL_MODULE)
    real = upstream.Cosmos3ForConditionalGeneration
    assert module.WeightsMapper is WeightsMapper
    assert module.Cosmos3ForConditionalGeneration is real
    base = real.hf_to_vllm_mapper
    packed = real.packed_modules_mapping
    assert {"q_proj", "k_proj", "v_proj"} <= set(packed["qkv_proj"])
    assert {"gate_proj", "up_proj"} <= set(packed["gate_up_proj"])

    def served_module(mapped_weight):
        # vLLM's LoRA manager binds a packed projection's adapter to the module that packs it.
        parent, leaf = mapped_weight[: -len(".weight")].rsplit(".", 1)
        return f"{parent}.{next((k for k, v in packed.items() if leaf in v), leaf)}"

    # Served decoder modules, from the checkpoint's own flat names through the class mapper.
    names = set()
    for i in range(NANO_LAYERS):
        for proj in PROJECTIONS:
            (mapped,) = base.apply_list([f"layers.{i}.{proj}.weight"])
            names.add(served_module(mapped))
    served_prefix = next(iter(names)).split("layers.")[0]

    mapper = module.cosmos3_hf_lora_mapper(base, names, served_prefix)
    for i in range(NANO_LAYERS):
        for proj, served in PROJECTIONS.items():
            mapped = mapper.apply_list([f"{HF_LM_PREFIX}layers.{i}.{proj}.weight"])
            assert len(mapped) == 1
            assert served_module(mapped[0]) == f"{served_prefix}layers.{i}.{served}"
            assert served_module(mapped[0]) in names
