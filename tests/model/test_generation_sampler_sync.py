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
"""Sampler-side policy sync: the trainer's LoRA broadcast, written as a runtime LoRA adapter of the vLLM-Omni Cosmos3
pipeline (``arctic_platform.generation.sampler_sync``).

vLLM is not importable here, so the two vLLM-Omni 0.34.0 rules the adapter must meet are restated from source and
checked against the module names the served pipeline has: a module is wrapped when ``_match_target_modules`` matches
it (``vllm_omni/lora/binding.py:121-128``), and a wrapped module takes the adapter weights stored under its full name
(``vllm_omni/lora/manager.py:1191-1215``; a tensor ``base_model.model.<m>.lora_A.weight`` is stored under ``<m>``).
"""

from __future__ import annotations

import json
import re
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from arctic_platform.generation import sampler_sync
from arctic_platform.generation.names import checkpoint_to_parameter_name
from arctic_platform.generation.sampler_sync import Cosmos3PolicySyncExtension
from arctic_platform.generation.sampler_sync import lora_tensor_target
from arctic_platform.generation.sampler_sync import omni_adapter
from arctic_platform.generation.sampler_sync import omni_module_name
from arctic_platform.generation.sampler_sync import write_omni_adapter
from arctic_platform.testing_utils import require_peft
from arctic_platform.testing_utils import torch_assert_equal

LAYERS = 3
# The checkpoint modules of the recipe's seven *_moe_gen targets.
GEN_TARGETS = (
    "self_attn.add_q_proj",
    "self_attn.add_k_proj",
    "self_attn.add_v_proj",
    "self_attn.to_add_out",
    "mlp_moe_gen.gate_proj",
    "mlp_moe_gen.up_proj",
    "mlp_moe_gen.down_proj",
)
RECIPE_TARGETS = [
    "q_proj_moe_gen",
    "k_proj_moe_gen",
    "v_proj_moe_gen",
    "o_proj_moe_gen",
    "mlp_moe_gen.gate_proj",
    "mlp_moe_gen.up_proj",
    "mlp_moe_gen.down_proj",
]
HIDDEN, FFN = 16, 24


def pipeline_linears(layers=LAYERS) -> set[str]:
    """The vLLM linears of a served Cosmos3 pipeline, by full module name (``transformer_cosmos3.py``: the reasoner's
    ``language_model.layers.<i>.self_attn.to_{q,k,v,out}`` and ``.mlp.*``, and the generation tower's
    ``gen_layers.<i>.cross_attention.to_{q,k,v,out}`` and ``.mlp.*``, lines 537-562, 600-636, 709-736, 1526)."""
    names = set()
    for i in range(layers):
        for proj in ("to_q", "to_k", "to_v", "to_out"):
            names.add(f"transformer.language_model.layers.{i}.self_attn.{proj}")
            names.add(f"transformer.gen_layers.{i}.cross_attention.{proj}")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            names.add(f"transformer.language_model.layers.{i}.mlp.{proj}")
            names.add(f"transformer.gen_layers.{i}.mlp.{proj}")
    return names


def match_target_modules(module_name: str, target_modules) -> bool:
    """``vllm_omni/lora/binding.py:121-128`` (list form) and ``lora/manager.py:973-976`` (regex string form)."""
    if isinstance(target_modules, str):
        return re.search(target_modules, module_name) is not None
    return any(re.match(rf".*\.{t}$", module_name) or t == module_name for t in target_modules)


def stored_module(key: str) -> str:
    """The module a PEFT adapter tensor is stored under in vLLM's ``LoRAModel`` (prefix and factor suffix removed)."""
    assert key.startswith("base_model.model."), key
    return re.sub(r"\.lora_[AB]\.weight$", "", key[len("base_model.model.") :])


def lora_config(rank=4, alpha=8, **overrides):
    """The sampling job's ``peft_config`` as the trainer sends it (``peft_type`` spelled as the recipe spells it)."""
    config = dict(
        peft_type="Lora", r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", target_modules=RECIPE_TARGETS
    )
    config.update(overrides)
    return config


def stream_name(checkpoint_module: str, half: str) -> str:
    """The name ``iter_lora_weights`` sends for a factor of a tower module of the ``cosmos3_generator`` model."""
    parameter = checkpoint_to_parameter_name(checkpoint_module + ".weight")
    return f"base_model.model.{parameter[: -len('.weight')]}.lora_{half}.weight"


def trainer_stream(rank=4, seed=0, layers=LAYERS):
    """A random LoRA on every GEN_TARGETS module, keyed as the trainer sends it."""
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for i in range(layers):
        for target in GEN_TARGETS:
            out_features, in_features = (
                (HIDDEN, FFN)
                if target.endswith("down_proj")
                else ((FFN, HIDDEN) if target.startswith("mlp") else (HIDDEN, HIDDEN))
            )
            module = f"layers.{i}.{target}"
            tensors[stream_name(module, "A")] = torch.randn(rank, in_features, generator=generator).to(torch.bfloat16)
            tensors[stream_name(module, "B")] = torch.randn(out_features, rank, generator=generator).to(torch.bfloat16)
    return tensors


def test_stream_names_map_to_the_checkpoint_modules_of_the_seven_targets():
    assert lora_tensor_target(
        "base_model.model.model.language_model.layers.3.self_attn.q_proj_moe_gen.lora_A.weight"
    ) == ("layers.3.self_attn.add_q_proj.weight", "A")
    assert lora_tensor_target("model.language_model.layers.0.self_attn.o_proj_moe_gen.lora_B.weight") == (
        "layers.0.self_attn.to_add_out.weight",
        "B",
    )
    assert lora_tensor_target("model.language_model.layers.1.mlp_moe_gen.down_proj.lora_A.weight") == (
        "layers.1.mlp_moe_gen.down_proj.weight",
        "A",
    )


def test_a_stream_in_diffusers_names_maps_to_the_same_modules():
    assert lora_tensor_target("base_model.model.layers.3.self_attn.add_q_proj.lora_A.weight") == (
        "layers.3.self_attn.add_q_proj.weight",
        "A",
    )
    assert lora_tensor_target("layers.1.mlp_moe_gen.down_proj.lora_B.weight") == (
        "layers.1.mlp_moe_gen.down_proj.weight",
        "B",
    )


@require_peft
def test_the_sampler_places_a_loader_trained_adapter_where_the_export_merges_it(tmp_path):
    """One translation: each factor of an adapter saved from the loader's model lands on the Diffusers weight
    export_diffusers merges that module into."""
    from arctic_platform.generation.export import _adapter_targets
    from arctic_platform.generation.export import _tensor_shapes
    from arctic_platform.generation.export import _transformer_shards
    from tests.model import cosmos3_checkpoint

    src = cosmos3_checkpoint.write_cosmos3_checkpoint(tmp_path / "src")
    adapter = cosmos3_checkpoint.write_loader_lora_adapter(
        tmp_path / "adapter", src, target_modules=["q_proj_moe_gen", "o_proj_moe_gen", "mlp_moe_gen.up_proj"]
    )
    factors = load_file(str(adapter / "adapter_model.safetensors"))
    config = json.loads((adapter / "adapter_config.json").read_text())
    modules = {}
    for key, tensor in factors.items():
        module = key.removeprefix("base_model.model.").rsplit(".lora_", 1)[0]
        shape = modules.setdefault(module, [None, None])
        if ".lora_A." in key:
            shape[1] = tensor.shape[1]
        else:
            shape[0] = tensor.shape[0]
    transformer = src / "transformer"
    shapes = _tensor_shapes(transformer, _transformer_shards(transformer))
    exported = _adapter_targets(config, {m: tuple(s) for m, s in modules.items()}, shapes)
    for key in factors:
        module = key.removeprefix("base_model.model.").rsplit(".lora_", 1)[0]
        assert lora_tensor_target(key)[0] == exported[module], key


@pytest.mark.parametrize(
    "name",
    [
        # The reasoner's own projections: not the generation tower.
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight",
        # A tower name outside the language model prefix, and not a LoRA factor at all.
        "base_model.model.layers.0.self_attn.q_proj_moe_gen.lora_A.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj_moe_gen.weight",
    ],
)
def test_a_tensor_that_is_not_a_tower_lora_factor_is_refused(name):
    with pytest.raises(ValueError, match="Cannot sync the Cosmos3 LoRA policy"):
        lora_tensor_target(name)


def test_checkpoint_modules_map_to_the_pipeline_modules_the_cosmos3_remap_loads_them_into():
    # pipeline_cosmos3.py:1347-1366 (_LAYER_MAP, GEN rows).
    assert omni_module_name("layers.3.self_attn.add_q_proj.weight") == "transformer.gen_layers.3.cross_attention.to_q"
    assert (
        omni_module_name("layers.0.self_attn.to_add_out.weight") == "transformer.gen_layers.0.cross_attention.to_out"
    )
    assert omni_module_name("layers.7.mlp_moe_gen.up_proj.weight") == "transformer.gen_layers.7.mlp.up_proj"
    for bad in (
        "layers.0.self_attn.to_q.weight",
        "layers.0.mlp.gate_proj.weight",
        "norm_moe_gen.weight",
        "layers.x.self_attn.add_q_proj.weight",
    ):
        with pytest.raises(ValueError, match="Cannot sync"):
            omni_module_name(bad)


def test_the_trainers_own_names_would_wrap_no_pipeline_module():
    """The refutation to rule out first: the recipe's ``*_moe_gen`` target names match nothing on the served pipeline
    (``packed_modules_mapping = {}``, transformer_cosmos3.py:1281), so an adapter in the trainer's names would load and
    change nothing. Hence the rename."""
    assert not any(match_target_modules(name, RECIPE_TARGETS) for name in pipeline_linears())
    # Nor would the bare suffixes do: they wrap the reasoner's linears of the same names as well.
    wrapped = {name for name in pipeline_linears() if match_target_modules(name, ["to_q", "gate_proj"])}
    assert any(".language_model." in name for name in wrapped)


def test_the_adapter_wraps_exactly_the_generation_tower_linears_and_finds_a_weight_for_each():
    tensors = trainer_stream()
    adapter, config = omni_adapter(tensors, lora_config(rank=4, alpha=8))
    linears = pipeline_linears()

    wrapped = {name for name in linears if match_target_modules(name, config["target_modules"])}
    gen = {name for name in linears if name.startswith("transformer.gen_layers.")}
    assert wrapped == gen and len(gen) == LAYERS * len(GEN_TARGETS)
    stored = {stored_module(key) for key in adapter}
    assert stored == wrapped, "every wrapped module finds its A/B under its full name, and no tensor is left over"
    assert len(adapter) == 2 * len(wrapped)
    # One pattern: with a list the manager compiles a regex per entry per module, minutes for a large pipeline.
    assert isinstance(config.pop("target_modules"), str)
    assert config == {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "bias": "none",
    }


def test_the_factors_are_the_trainers_unchanged():
    tensors = trainer_stream(seed=3)
    adapter, _ = omni_adapter(tensors, lora_config())
    for i in range(LAYERS):
        for target in GEN_TARGETS:
            module = omni_module_name(f"layers.{i}.{target}.weight")
            for half in ("A", "B"):
                torch_assert_equal(
                    adapter[f"base_model.model.{module}.lora_{half}.weight"],
                    tensors[stream_name(f"layers.{i}.{target}", half)],
                )


def test_rslora_is_carried_to_the_adapter_config():
    _, config = omni_adapter(trainer_stream(), lora_config(use_rslora=True))
    assert config["use_rslora"] is True


def _drop_one_factor(tensors):
    tensors = dict(tensors)
    del tensors[next(name for name in tensors if name.endswith("lora_B.weight"))]
    return tensors


def _wrong_rank(tensors):
    tensors = dict(tensors)
    name = next(name for name in tensors if name.endswith("lora_A.weight"))
    tensors[name] = tensors[name][:2]
    return tensors


def _one_module_in_diffusers_names(tensors):
    """The first module's factors renamed to the Diffusers spelling, the rest left in the training model's."""
    tensors = dict(tensors)
    module = f"layers.0.{GEN_TARGETS[0]}"
    for half in ("A", "B"):
        tensors[f"base_model.model.{module}.lora_{half}.weight"] = tensors.pop(stream_name(module, half))
    return tensors


@pytest.mark.parametrize(
    "mutate, config, match",
    [
        (_drop_one_factor, {}, "has only lora_A"),
        (_one_module_in_diffusers_names, {}, "names some modules as the training model does"),
        (_wrong_rank, {}, "not \\[r, in\\] and \\[out, r\\]"),
        (lambda t: {}, {}, "sent no LoRA tensors"),
        (lambda t: t, {"use_dora": True}, "use_dora"),
        (lambda t: t, {"peft_type": "IA3"}, "only LoRA adapters"),
        (lambda t: t, {"init_lora_weights": "pissa"}, "changes the base weights"),
    ],
)
def test_what_the_sampler_cannot_apply_is_refused(mutate, config, match):
    with pytest.raises(ValueError, match=match):
        omni_adapter(mutate(trainer_stream()), lora_config(**config))


def test_the_written_directory_is_a_peft_adapter(tmp_path):
    adapter, config = omni_adapter(trainer_stream(), lora_config())
    write_omni_adapter(tmp_path / "a", adapter, config)
    assert json.loads((tmp_path / "a" / "adapter_config.json").read_text()) == config
    loaded = load_file(str(tmp_path / "a" / "adapter_model.safetensors"))
    assert set(loaded) == set(adapter)
    for name, tensor in adapter.items():
        torch_assert_equal(loaded[name], tensor)


# ---------------------------------------------------------------- worker extension


class _FakeBroadcastEngine:
    """``BroadcastNCCLEngine``'s receive side: yields the trainer's tensors as views of a reused buffer."""

    created: list["_FakeBroadcastEngine"] = []
    payload: dict[str, torch.Tensor] = {}

    def __init__(self, *, master_addr, master_port, rank, world_size, device, bucket_size):
        self.key = (master_addr, master_port, rank, world_size, str(device), bucket_size)
        self.released = 0
        self.destroyed = False
        _FakeBroadcastEngine.created.append(self)

    def receive_weights(self):
        for name, tensor in self.payload.items():
            buffer = tensor.clone()
            yield name, buffer
            buffer.zero_()  # the next bucket reuses the buffer

    def release_staging_buffers(self):
        self.released += 1

    def destroy(self):
        self.destroyed = True


@pytest.fixture
def fake_broadcast(monkeypatch):
    module = types.ModuleType("arctic_platform.inference.server.weight_sync.broadcast")
    module.BroadcastNCCLEngine = _FakeBroadcastEngine
    monkeypatch.setitem(sys.modules, module.__name__, module)
    _FakeBroadcastEngine.created = []
    return _FakeBroadcastEngine


class _Pipeline:
    def __init__(self, names):
        self.names = names

    def named_modules(self):
        return [(name, None) for name in sorted(self.names)]


def _worker(*, world_size=1, rank=0, lora_manager=True, names=None):
    """A diffusion worker as vLLM-Omni builds it with ``worker_extension_cls``: the extension is a base class."""
    worker_class = type("DiffusionWorkerWithExtension", (Cosmos3PolicySyncExtension, object), {})
    worker = worker_class()
    worker.od_config = SimpleNamespace(model="/served", parallel_config=SimpleNamespace(world_size=world_size))
    worker.rank = rank
    worker.device = torch.device("cpu")
    worker.model_runner = SimpleNamespace(pipeline=_Pipeline(pipeline_linears() if names is None else names))
    worker.lora_manager = object() if lora_manager else None
    return worker


def test_the_extension_receives_the_broadcast_and_writes_the_runtime_adapter(fake_broadcast, tmp_path):
    tensors = trainer_stream()
    fake_broadcast.payload = tensors
    worker = _worker()

    ready = worker.sync_cosmos3_lora_broadcast("10.0.0.1", 29500, 3, 5, lora_config(), 1024, True)
    result = worker.sync_cosmos3_lora_broadcast(
        "10.0.0.1", 29500, 3, 5, lora_config(), 1024, False, str(tmp_path / "s1")
    )

    assert ready == {"status": "engine_ready", "rank": 3, "world_size": 5, "weight_format": "lora"}
    assert len(fake_broadcast.created) == 1, "the communicator is kept between syncs to the same group"
    assert fake_broadcast.created[0].key == ("10.0.0.1", 29500, 3, 5, "cpu", 1024)
    assert fake_broadcast.created[0].released == 1
    assert result["status"] == "ok" and result["rank"] == 3 and result["weight_format"] == "lora"
    assert result["num_tensors"] == len(tensors) and result["num_modules"] == LAYERS * len(GEN_TARGETS)
    assert result["adapter_path"] == str(tmp_path / "s1")
    sent_l2_sq = sum(float(t.double().pow(2).sum()) for t in tensors.values())
    assert result["recv_l2_sq"] == pytest.approx(sent_l2_sq, rel=1e-12)
    written = load_file(str(tmp_path / "s1" / "adapter_model.safetensors"))
    expected, _ = omni_adapter(tensors, lora_config())
    assert set(written) == set(expected)
    for name, tensor in expected.items():
        # The copy was taken before the receive buffer was reused.
        torch_assert_equal(written[name], tensor)


def test_a_new_group_replaces_the_communicator(fake_broadcast):
    worker = _worker()
    worker.sync_cosmos3_lora_broadcast("10.0.0.1", 29500, 1, 3, lora_config(), 1024, True)
    worker.sync_cosmos3_lora_broadcast("10.0.0.1", 29600, 1, 3, lora_config(), 1024, True)
    assert len(fake_broadcast.created) == 2 and fake_broadcast.created[0].destroyed


@pytest.mark.parametrize(
    "worker_kwargs, config, adapter_dir, match",
    [
        ({"world_size": 2}, {}, "d", "2 workers; a policy sync needs one"),
        ({}, {"use_dora": True}, "d", "use_dora"),
        ({"lora_manager": False}, {}, "d", "no LoRA manager"),
        ({}, {}, None, "no adapter_dir"),
    ],
)
def test_what_cannot_be_served_is_refused_before_joining_the_group(
    fake_broadcast, tmp_path, worker_kwargs, config, adapter_dir, match
):
    with pytest.raises(ValueError, match=match):
        _worker(**worker_kwargs).sync_cosmos3_lora_broadcast(
            "10.0.0.1",
            29500,
            1,
            3,
            lora_config(**config),
            1024,
            False,
            None if adapter_dir is None else str(tmp_path / adapter_dir),
        )
    assert fake_broadcast.created == []


def test_a_pipeline_without_the_targeted_modules_is_refused_and_nothing_is_written(fake_broadcast, tmp_path):
    fake_broadcast.payload = trainer_stream()
    worker = _worker(names=pipeline_linears(layers=LAYERS - 1))
    with pytest.raises(ValueError, match="the served pipeline has no module"):
        worker.sync_cosmos3_lora_broadcast("10.0.0.1", 29500, 1, 3, lora_config(), 1024, False, str(tmp_path / "s"))
    assert not (tmp_path / "s").exists()


def test_extension_names_are_the_ones_the_worker_and_the_trainer_use():
    assert (
        sampler_sync.EXTENSION_QUALNAME
        == f"{Cosmos3PolicySyncExtension.__module__}.{Cosmos3PolicySyncExtension.__qualname__}"
    )
    assert callable(getattr(Cosmos3PolicySyncExtension, sampler_sync.SYNC_METHOD))
