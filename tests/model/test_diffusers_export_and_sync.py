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
"""A trained Wan or Qwen-Image policy leaving the trainer: the servable model directory, and the LoRA sync into
vLLM-Omni (module names; ``tests/inference/unit_tests/test_diffusers_policy_sync_vllm_omni.py`` runs vLLM-Omni's own
modules when it is installed). CPU only."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

pytest.importorskip("diffusers")

from arctic_platform.generation.adapters import adapter_for  # noqa: E402
from arctic_platform.generation.model_dir import check_model_dir  # noqa: E402
from arctic_platform.generation.model_dir import write_model_dir  # noqa: E402
from arctic_platform.generation.sampler_sync import DIFFUSERS_PIPELINES  # noqa: E402
from arctic_platform.generation.sampler_sync import check_pipeline_modules  # noqa: E402
from arctic_platform.generation.sampler_sync import omni_adapter  # noqa: E402
from arctic_platform.generation.sampler_sync import omni_diffusers_module_name  # noqa: E402
from arctic_platform.model import save_peft_adapters  # noqa: E402
from tests.model.diffusers_checkpoint import LORA_TARGETS  # noqa: E402
from tests.model.diffusers_checkpoint import WRITERS  # noqa: E402
from tests.model.diffusers_checkpoint import build  # noqa: E402
from tests.model.diffusers_checkpoint import item  # noqa: E402

KINDS = ["wan", "qwen_image"]
PIPELINES = {"wan": "Wan22Pipeline", "qwen_image": "QwenImagePipeline"}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("diffusers")
    return {kind: WRITERS[kind](root / kind) for kind in KINDS}


def _randomize(model, match):
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if match(name):
                parameter.add_(0.2 * torch.randn(parameter.shape, generator=generator))


def _velocity(model, example):
    with torch.no_grad():
        return adapter_for(model).velocity(model, [example], [example["latents"]], torch.tensor([0.5]))[0]


def _config(model):
    config = model.peft_config["default"].to_dict()
    return {**config, "peft_type": "LORA", "target_modules": sorted(config["target_modules"])}


@pytest.mark.parametrize("kind", KINDS)
def test_a_merged_lora_model_directory_generates_as_the_trained_model(checkpoints, tmp_path, kind):
    source = checkpoints[kind]
    trained = build(source, lora=LORA_TARGETS[kind])
    _randomize(trained, lambda name: "lora_B" in name)
    save_peft_adapters(trained, str(tmp_path / "lora"))
    modules = {
        name: (module.out_features, module.in_features)
        for name, module in trained.get_base_model().named_modules()
        if hasattr(module, "lora_A")
    }
    check_model_dir(source, lora_config=_config(trained), adapter_modules=modules)
    out = tmp_path / "served"
    write_model_dir(source, out, adapter_dir=tmp_path / "lora" / "default")

    example = item(source, kind, "a cat")
    expected = _velocity(trained, example)
    torch.testing.assert_close(_velocity(build(out), example), expected, rtol=1e-4, atol=1e-5)
    assert (_velocity(build(source), example) - expected).abs().max() > 1e-2
    for component in ("vae", "text_encoder", "tokenizer", "scheduler"):
        copied = {p.name: p.read_bytes() for p in (out / component).iterdir()}
        assert copied == {p.name: p.read_bytes() for p in (source / component).iterdir()}
    assert len(json.loads((out / "provenance.json").read_text())["trained"]["transformer_tensors"]) == len(modules)


@pytest.mark.parametrize("kind", KINDS)
def test_a_full_fine_tune_model_directory_holds_the_trained_tensors(checkpoints, tmp_path, kind):
    source = checkpoints[kind]
    trained = build(source)
    _randomize(trained, lambda name: True)
    tensors = dict(trained.named_parameters())
    check_model_dir(source, tower_shapes={name: tuple(tensor.shape) for name, tensor in tensors.items()})
    write_model_dir(source, tmp_path / "served", tower_tensors=tensors)
    written = load_file(tmp_path / "served" / "transformer" / "diffusion_pytorch_model.safetensors")
    assert set(written) == set(tensors)
    for name, tensor in tensors.items():
        assert torch.equal(written[name], tensor), name


def test_a_module_the_transformer_does_not_have_is_refused(checkpoints):
    config = dict(peft_type="LORA", r=2, lora_alpha=4, target_modules=["q_proj"])
    with pytest.raises(ValueError, match="q_proj"):
        check_model_dir(checkpoints["wan"], lora_config=config, adapter_modules={"layers.0.q_proj": (24, 24)})


def test_module_names_are_the_served_ones():
    wan, qwen = PIPELINES["wan"], PIPELINES["qwen_image"]
    names = {
        (wan, "blocks.3.attn1.to_q"): "transformer.blocks.3.attn1.to_q",
        (wan, "blocks.3.attn2.to_out.0"): "transformer.blocks.3.attn2.to_out",
        (wan, "blocks.3.ffn.net.0.proj"): "transformer.blocks.3.ffn.net_0.proj",
        (wan, "blocks.3.ffn.net.2"): "transformer.blocks.3.ffn.net_2",
        (qwen, "transformer_blocks.3.attn.to_out.0"): "transformer.transformer_blocks.3.attn.to_out",
        (qwen, "transformer_blocks.3.attn.add_q_proj"): "transformer.transformer_blocks.3.attn.add_q_proj",
        (qwen, "transformer_blocks.3.img_mlp.net.0.proj"): "transformer.transformer_blocks.3.img_mlp.net.0.proj",
    }
    for (pipeline, module), served in names.items():
        assert omni_diffusers_module_name(module, pipeline) == served


class _Served(torch.nn.Module):
    """A pipeline whose one attention fuses q, k and v, as vLLM-Omni's transformers do."""

    def __init__(self):
        super().__init__()
        attention = torch.nn.Module()
        attention.to_qkv = torch.nn.Linear(4, 12)
        attention.to_out = torch.nn.Linear(4, 4)
        self.transformer = torch.nn.Module()
        self.transformer.packed_modules_mapping = {"to_qkv": ["to_q", "to_k", "to_v"]}
        self.transformer.attn = attention


def test_a_fused_projection_serves_the_separate_ones():
    check_pipeline_modules(_Served(), ["transformer.attn.to_q", "transformer.attn.to_v", "transformer.attn.to_out"])
    with pytest.raises(ValueError, match="add_q_proj"):
        check_pipeline_modules(_Served(), ["transformer.attn.add_q_proj"])


@pytest.mark.parametrize("kind", KINDS)
def test_the_lora_stream_becomes_an_adapter_of_the_served_pipeline(checkpoints, kind):
    model = build(checkpoints[kind], lora=LORA_TARGETS[kind])
    stream = {
        name.replace(".default.weight", ".weight"): parameter.detach()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }
    adapter, config = omni_adapter(stream, _config(model), pipeline=PIPELINES[kind])
    modules = {name[len("base_model.model.") :].rpartition(".lora_")[0] for name in adapter}
    assert len(adapter) == len(stream) == 2 * len(modules)
    assert all(name.startswith("transformer.") for name in modules)
    assert not any(".to_out.0" in name for name in modules)
    assert all(re.search(config["target_modules"], name) for name in modules)
    assert not any(re.search(config["target_modules"], f"{name}.x") for name in modules)
    assert (config["r"], config["lora_alpha"]) == (2, 4)
    broken = dict(stream)
    broken.pop(next(name for name in stream if "lora_B" in name))
    with pytest.raises(ValueError, match="has only lora_A"):
        omni_adapter(broken, _config(model), pipeline=PIPELINES[kind])


def test_the_extension_picks_the_names_by_the_served_pipeline(checkpoints, tmp_path, monkeypatch):
    from arctic_platform.generation import sampler_sync

    model = build(checkpoints["wan"], lora=LORA_TARGETS["wan"])
    stream = [
        (name.replace(".default.weight", ".weight"), parameter.detach())
        for name, parameter in model.named_parameters()
        if "lora_" in name
    ]
    pipeline = type("Wan22Pipeline", (), {"named_modules": None})()
    worker = sampler_sync.Cosmos3PolicySyncExtension()
    worker.od_config, worker.lora_manager = SimpleNamespace(), object()
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    engine = SimpleNamespace(receive_weights=lambda: iter(stream), release_staging_buffers=lambda: None)
    monkeypatch.setattr(worker, "_cosmos3_broadcast_engine", lambda *args: engine)
    result = worker.sync_cosmos3_lora_broadcast("host", 1, 0, 2, _config(model), adapter_dir=str(tmp_path / "a"))
    assert result["num_tensors"] == len(stream)
    written = load_file(tmp_path / "a" / "adapter_model.safetensors")
    assert "base_model.model.transformer.blocks.0.attn1.to_out.lora_A.weight" in written


def test_every_family_has_a_served_pipeline():
    assert set(DIFFUSERS_PIPELINES) == set(PIPELINES.values())


class _Fused(torch.nn.Module):
    """A served transformer that loads as vLLM-Omni's do: q, k and v into one weight, unknown names skipped."""

    def __init__(self):
        super().__init__()
        self.to_qkv = torch.nn.Parameter(torch.zeros(3, 2))
        self.proj_out = torch.nn.Parameter(torch.zeros(2))

    def load_weights(self, weights):
        loaded = set()
        for name, tensor in weights:
            if name in ("to_q", "to_k", "to_v"):
                self.to_qkv.data[["to_q", "to_k", "to_v"].index(name)].copy_(tensor)
                loaded.add("to_qkv")
            elif name == "proj_out":
                self.proj_out.copy_(tensor)
                loaded.add(name)
        return loaded


def _full_worker(monkeypatch, stream, *, pipeline="QwenImagePipeline", loras=(), **od_config):
    from arctic_platform.generation import sampler_sync

    joined = []
    engine = SimpleNamespace(receive_weights=lambda: iter(stream), release_staging_buffers=lambda: None)
    worker = sampler_sync.Cosmos3PolicySyncExtension()
    worker.od_config, worker.lora_manager = SimpleNamespace(**od_config), object()
    worker.list_loras = lambda: list(loras)
    worker.model_runner = SimpleNamespace(pipeline=type(pipeline, (), {})())
    worker.model_runner.pipeline.transformer = _Fused()
    monkeypatch.setattr(worker, "_cosmos3_broadcast_engine", lambda *args: joined.append(args) or engine)
    return worker, joined


def test_full_weights_load_in_place(monkeypatch):
    stream = [(name, torch.full((2,), value)) for name, value in (("to_q", 1.0), ("to_k", 2.0), ("to_v", 3.0))]
    stream.append(("proj_out", torch.full((2,), 4.0)))
    worker, joined = _full_worker(monkeypatch, stream)
    ready = worker.sync_diffusers_weights_broadcast("host", 1, 1, 2, engine_only=True)
    assert ready["status"] == "engine_ready"
    result = worker.sync_diffusers_weights_broadcast("host", 1, 1, 2)
    assert (result["status"], result["num_tensors"], result["recv_l2_sq"]) == ("ok", 4, 60.0)
    served = worker.model_runner.pipeline.transformer
    assert served.to_qkv.tolist() == [[1, 1], [2, 2], [3, 3]] and served.proj_out.tolist() == [4, 4]
    assert len(joined) == 2


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"pipeline": "Cosmos3Pipeline"}, "takes LoRA syncs only"),
        ({"parallel_config": SimpleNamespace(world_size=2)}, "2 workers"),
        ({"quantization_config": "fp8"}, "quantizes"),
        ({"loras": [1]}, "on top of the synced weights"),
    ],
)
def test_full_weights_are_refused_before_joining_the_broadcast(monkeypatch, kwargs, match):
    worker, joined = _full_worker(monkeypatch, [], **kwargs)
    with pytest.raises(ValueError, match=match):
        worker.sync_diffusers_weights_broadcast("host", 1, 1, 2)
    assert joined == []
