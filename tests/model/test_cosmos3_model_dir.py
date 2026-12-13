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
"""The servable Diffusers model directory written for a trained Cosmos3 generation tower (CPU, tiny checkpoint)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from safetensors.torch import save_file

from arctic_platform.generation import names
from arctic_platform.generation.export import merge_lora_weight
from arctic_platform.generation.model_dir import check_model_dir
from arctic_platform.generation.model_dir import is_model_dir
from arctic_platform.generation.model_dir import pipeline_components
from arctic_platform.generation.model_dir import write_model_dir
from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model import save_peft_adapters
from arctic_platform.testing_utils import require_peft
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal
from tests.model import cosmos3_checkpoint as ckpt

LORA = {
    "peft_type": "LORA",
    "r": 2,
    "lora_alpha": 6,
    "target_modules": ["q_proj_moe_gen", "o_proj_moe_gen", "mlp_moe_gen.up_proj"],
}
GENERATION_KEYS = ["moe_gen", "time_embedder", "vae2llm", "llm2vae"]


@pytest.fixture(autouse=True)
def _seeded():
    # Fixtures and adapters use their own generators; this covers the tests' global draws.
    set_seed(0)


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Path:
    root = ckpt.write_cosmos3_checkpoint(tmp_path_factory.mktemp("cosmos3") / "nano")
    return ckpt.write_pipeline_components(root)


def _build(path, **kwargs):
    spec = ModelSpec(
        model_path_or_name=str(path),
        dtype="bfloat16",
        attn_implementation="sdpa",
        loader="cosmos3_generator",
        **kwargs,
    )
    return build_model(spec, parallel_groups={"sp_group": None}).model


def _transformer(path: Path) -> dict[str, torch.Tensor]:
    index = json.loads((path / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text())
    tensors = {}
    for filename in sorted(set(index["weight_map"].values())):
        tensors.update(load_file(path / "transformer" / filename))
    return tensors


def _files(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def adapter(source, tmp_path_factory) -> Path:
    model = _build(source, patches={"peft": LORA})
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
    out = tmp_path_factory.mktemp("lora")
    save_peft_adapters(model, str(out))
    return out / "default"


def _adapter_factors(adapter_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    tensors = load_file(adapter_dir / "adapter_model.safetensors")
    factors = {}
    for key in tensors:
        if key.endswith(".lora_A.weight"):
            module = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            factors[module] = (tensors[key], tensors[key.replace(".lora_A.", ".lora_B.")])
    return factors


def _assert_pipeline_copied(source: Path, out: Path) -> None:
    assert is_model_dir(out)
    assert (out / "model_index.json").read_bytes() == (source / "model_index.json").read_bytes()
    for component in ("scheduler", "text_tokenizer", "vae"):
        assert _files(out / component) == _files(source / component)
    assert not (out / "sound_tokenizer").exists()
    assert (out / "transformer" / "config.json").read_bytes() == (source / "transformer" / "config.json").read_bytes()
    source_shards = sorted(p.name for p in (source / "transformer").glob("*.safetensors"))
    assert sorted(p.name for p in (out / "transformer").glob("*.safetensors")) == source_shards
    src_index = json.loads((source / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text())
    out_index = json.loads((out / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text())
    assert out_index["weight_map"] == src_index["weight_map"]
    # Nothing but the pipeline: no root weights, configs or tokenizer of the reasoner checkpoint.
    assert sorted(p.name for p in out.iterdir()) == [
        "model_index.json",
        "provenance.json",
        "scheduler",
        "text_tokenizer",
        "transformer",
        "vae",
    ]


@require_peft
def test_a_lora_adapter_merges_into_the_diffusers_transformer(source, adapter, tmp_path):
    out = tmp_path / "model"
    write_model_dir(source, out, adapter_dir=adapter)

    _assert_pipeline_copied(source, out)
    before, after = _transformer(source), _transformer(out)
    assert {k: (v.dtype, v.shape) for k, v in after.items()} == {k: (v.dtype, v.shape) for k, v in before.items()}
    factors = _adapter_factors(adapter)
    merged = {}
    for module, (lora_a, lora_b) in factors.items():
        weight = names.training_to_checkpoint_name(names.parameter_to_training_name(module + ".weight"))
        merged[weight] = merge_lora_weight(before[weight], lora_a, lora_b, LORA["lora_alpha"] / LORA["r"])
    assert sorted(merged) == sorted(
        f"layers.{i}.{name}"
        for i in range(ckpt.NUM_LAYERS)
        for name in ("self_attn.add_q_proj.weight", "self_attn.to_add_out.weight", "mlp_moe_gen.up_proj.weight")
    )
    for name, tensor in after.items():
        expected = merged.get(name, before[name])
        torch_assert_equal(tensor, expected, msg=name)
        if name in merged:
            assert not torch.equal(tensor, before[name]), name


@require_peft
def test_the_merge_matches_the_trained_models_own_merge(source, adapter, tmp_path):
    import peft

    out = tmp_path / "model"
    write_model_dir(source, out, adapter_dir=adapter)
    base = _build(source)
    model = peft.PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    after = _transformer(out)
    for parameter, value in model.named_parameters():
        training = names.parameter_to_training_name(parameter)
        if training is None:
            continue
        # PEFT's merge rounds the product and the sum in bf16; write_model_dir accumulates in fp32 and rounds once. The
        # two differ by a bf16 rounding or two of the merged weight (bf16 eps 7.8e-3), so 2e-2 relative and absolute.
        torch_assert_close(after[names.training_to_checkpoint_name(training)], value, atol=2e-2, rtol=2e-2)


def test_full_tower_tensors_are_written_under_their_diffusers_names(source, tmp_path):
    model = _build(source, loader_options={"trainable_keys": GENERATION_KEYS})
    generator = torch.Generator().manual_seed(5)
    trained = {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.add_(torch.randn(parameter.shape, generator=generator).to(parameter.dtype))
                trained[name] = parameter.detach().clone()
    out = tmp_path / "model"
    write_model_dir(source, out, tower_tensors=trained)

    _assert_pipeline_copied(source, out)
    before, after = _transformer(source), _transformer(out)
    expected = dict(before)
    for name, tensor in trained.items():
        expected[names.training_to_checkpoint_name(names.parameter_to_training_name(name))] = tensor
    assert len(trained) == len(ckpt.generation_tensor_names())
    assert sorted(after) == sorted(before)
    for name, tensor in after.items():
        assert tensor.dtype == before[name].dtype and tensor.shape == before[name].shape
        torch_assert_equal(tensor, expected[name], msg=name)


def test_float32_tower_tensors_are_cast_once_to_the_stored_dtype(source, tmp_path):
    tensor = torch.randn(ckpt.HIDDEN, ckpt.PATCH_LATENT_DIM, dtype=torch.float32)
    out = tmp_path / "model"
    write_model_dir(source, out, tower_tensors={"vae2llm.weight": tensor})
    after = _transformer(out)
    assert after["proj_in.weight"].dtype == torch.bfloat16
    torch_assert_equal(after["proj_in.weight"], tensor.to(torch.bfloat16))


def test_the_components_are_the_ones_model_index_names(source):
    assert pipeline_components(source) == ["scheduler", "text_tokenizer", "transformer", "vae"]


def _write_adapter(path: Path, config: dict, tensors: dict[str, torch.Tensor]) -> Path:
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps(config))
    save_file(tensors, str(path / "adapter_model.safetensors"))
    return path


def _pair(module: str, out_features: int, in_features: int) -> dict[str, torch.Tensor]:
    return {
        f"base_model.model.{module}.lora_A.weight": torch.randn(2, in_features),
        f"base_model.model.{module}.lora_B.weight": torch.randn(out_features, 2),
    }


def _refused(source: Path, out: Path, match: str, **kwargs) -> None:
    with pytest.raises(ValueError, match=match):
        write_model_dir(source, out, **kwargs)
    assert not out.exists()
    assert [p.name for p in out.parent.iterdir() if p.name.startswith(f".{out.name}.")] == []


def test_an_adapter_on_a_reasoner_module_is_refused(source, tmp_path):
    config = {**LORA, "target_modules": ["q_proj"]}
    tensors = _pair("model.language_model.layers.0.self_attn.q_proj", ckpt.NUM_HEADS * ckpt.HEAD_DIM, ckpt.HIDDEN)
    adapter = _write_adapter(tmp_path / "adapter", config, tensors)
    _refused(source, tmp_path / "model", "not a generation-tower module", adapter_dir=adapter)


def test_an_incomplete_adapter_is_refused(source, tmp_path):
    config = {**LORA, "target_modules": ["q_proj_moe_gen"]}
    tensors = _pair(
        "model.language_model.layers.0.self_attn.q_proj_moe_gen", ckpt.NUM_HEADS * ckpt.HEAD_DIM, ckpt.HIDDEN
    )
    adapter = _write_adapter(tmp_path / "adapter", config, tensors)
    _refused(source, tmp_path / "model", "no factors for", adapter_dir=adapter)


def test_an_adapter_that_does_not_fit_the_source_is_refused(source, tmp_path):
    config = {**LORA, "target_modules": ["vae2llm"]}
    adapter = _write_adapter(tmp_path / "adapter", config, _pair("vae2llm", ckpt.HIDDEN, ckpt.HIDDEN))
    _refused(source, tmp_path / "model", "merges to", adapter_dir=adapter)


@require_peft
def test_an_unsupported_adapter_option_is_refused(source, adapter, tmp_path):
    config = json.loads((adapter / "adapter_config.json").read_text())
    copy = _write_adapter(
        tmp_path / "adapter", {**config, "use_dora": True}, load_file(adapter / "adapter_model.safetensors")
    )
    _refused(source, tmp_path / "model", "use_dora", adapter_dir=copy)


@pytest.mark.parametrize(
    "tensors, match",
    [
        ({"model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(1)}, "not a generation-tower"),
        ({"model.visual.blocks.0.attn.qkv.weight": torch.zeros(1)}, "not a generation-tower"),
        ({"vae2llm.weight": torch.zeros(3, 3)}, "has shape"),
        ({"vae2llm.weight": torch.zeros(ckpt.HIDDEN, ckpt.PATCH_LATENT_DIM, dtype=torch.int32)}, "floating-point"),
    ],
)
def test_a_tensor_that_is_not_a_tower_tensor_of_the_source_is_refused(source, tmp_path, tensors, match):
    _refused(source, tmp_path / "model", match, tower_tensors=tensors)


def test_a_source_without_model_index_is_refused(tmp_path):
    root = ckpt.write_cosmos3_checkpoint(tmp_path / "nano")
    _refused(root, tmp_path / "model", "model_index.json is missing", tower_tensors={})


def test_a_component_missing_from_the_source_is_refused(tmp_path):
    root = ckpt.write_pipeline_components(ckpt.write_cosmos3_checkpoint(tmp_path / "nano"))
    for path in sorted((root / "vae").iterdir()):
        path.unlink()
    (root / "vae").rmdir()
    _refused(root, tmp_path / "model", "'vae'", tower_tensors={})


def test_a_non_empty_output_is_refused(source, tmp_path):
    out = tmp_path / "model"
    out.mkdir()
    (out / "keep").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        write_model_dir(source, out, tower_tensors={})
    assert sorted(p.name for p in out.iterdir()) == ["keep"]


@require_peft
def test_the_source_is_only_read(source, adapter, tmp_path):
    before = _files(source)
    write_model_dir(source, tmp_path / "model", adapter_dir=adapter)
    assert _files(source) == before


# ------------------------------------------------------------------
# provenance.json
# ------------------------------------------------------------------


@require_peft
def test_the_provenance_of_a_lora_merge_names_the_merged_tensors(source, adapter, tmp_path):
    out = tmp_path / "model"
    write_model_dir(source, out, adapter_dir=adapter, notes=["a note"])
    record = json.loads((out / "provenance.json").read_text())
    before, after = _transformer(source), _transformer(out)
    changed = sorted(name for name in before if not torch.equal(before[name], after[name]))
    assert record["trained"] == {"kind": "lora_merge", "transformer_tensors": changed}
    assert record["from_source"] == {
        "files": ["model_index.json", "transformer/config.json"],
        "components": ["scheduler", "text_tokenizer", "vae"],
        "transformer_tensor_count": len(before) - len(changed),
    }
    assert record["lora"] == {
        "r": LORA["r"],
        "lora_alpha": LORA["lora_alpha"],
        "scale": LORA["lora_alpha"] / LORA["r"],
        "use_rslora": False,
        "target_modules": json.loads((adapter / "adapter_config.json").read_text())["target_modules"],
    }
    assert record["notes"] == ["a note"]
    assert f"merged into {len(changed)} of {len(before)}" in record["summary"]


def test_the_provenance_of_tower_tensors_names_them_and_the_source_rest(source, tmp_path):
    tensor = torch.randn(ckpt.HIDDEN, ckpt.PATCH_LATENT_DIM)
    out = tmp_path / "model"
    write_model_dir(source, out, tower_tensors={"vae2llm.weight": tensor})
    record = json.loads((out / "provenance.json").read_text())
    total = len(_transformer(source))
    assert record["trained"] == {"kind": "tower_tensors", "transformer_tensors": ["proj_in.weight"]}
    assert record["from_source"]["transformer_tensor_count"] == total - 1
    assert "lora" not in record and record["notes"] == []
    assert record["summary"].startswith(f"1 of {total} transformer tensors are the trained generation tower")


# ------------------------------------------------------------------
# check_model_dir: the same decision, before training
# ------------------------------------------------------------------


def _live_adapter(model) -> tuple[dict, dict[str, tuple[int, int]]]:
    """A PEFT model's adapter config and its modules with the (out, in) shape each merges to."""
    config = model.peft_config["default"].to_dict()
    halves: dict[str, dict[str, tuple[int, ...]]] = {}
    for name, parameter in model.named_parameters():
        for half in ("A", "B"):
            marker = f".lora_{half}.default.weight"
            if name.endswith(marker):
                module = name.removeprefix("base_model.model.").removesuffix(marker)
                halves.setdefault(module, {})[half] = tuple(parameter.shape)
    return config, {module: (pair["B"][0], pair["A"][1]) for module, pair in halves.items()}


@require_peft
def test_a_tower_lora_job_can_get_a_model_dir(source):
    config, modules = _live_adapter(_build(source, patches={"peft": LORA}))
    assert isinstance(config["target_modules"], set)  # as PEFT holds it
    check_model_dir(source, lora_config=config, adapter_modules=modules)


@require_peft
@pytest.mark.parametrize(
    "peft, match",
    [
        ({**LORA, "target_modules": ["q_proj_moe_gen", "q_proj"]}, "not a generation-tower module"),
        ({**LORA, "bias": "all"}, "bias='all'"),
        ({**LORA, "use_dora": True}, "use_dora"),
    ],
)
def test_a_lora_job_the_merge_cannot_carry_is_told_before_it_trains(source, peft, match):
    config, modules = _live_adapter(_build(source, patches={"peft": peft}))
    with pytest.raises(ValueError, match=match):
        check_model_dir(source, lora_config=config, adapter_modules=modules)


def test_target_parameters_are_told_before_training(source):
    config = {**LORA, "target_parameters": ["mlp_moe_gen.up_proj.weight"]}
    modules = {f"model.language_model.layers.{i}.self_attn.q_proj_moe_gen": (1, 1) for i in range(ckpt.NUM_LAYERS)}
    with pytest.raises(ValueError, match="target_parameters"):
        check_model_dir(source, lora_config=config, adapter_modules=modules)


def test_check_model_dir_refuses_what_write_model_dir_refuses(source, tmp_path):
    with pytest.raises(ValueError, match="no factors for"):
        check_model_dir(
            source,
            lora_config={**LORA, "target_modules": ["q_proj_moe_gen"]},
            adapter_modules={
                "model.language_model.layers.0.self_attn.q_proj_moe_gen": (ckpt.NUM_HEADS * ckpt.HEAD_DIM, ckpt.HIDDEN)
            },
        )
    with pytest.raises(ValueError, match="has shape"):
        check_model_dir(source, tower_shapes={"vae2llm.weight": (3, 3)})
    with pytest.raises(ValueError, match="not a generation-tower"):
        check_model_dir(source, tower_shapes={"model.language_model.layers.0.self_attn.q_proj.weight": (1,)})
    root = ckpt.write_cosmos3_checkpoint(tmp_path / "nano")
    with pytest.raises(ValueError, match="model_index.json is missing"):
        check_model_dir(root, tower_shapes={})


def test_a_full_tower_job_can_get_a_model_dir(source):
    model = _build(source, loader_options={"trainable_keys": GENERATION_KEYS})
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters() if p.requires_grad}
    check_model_dir(source, tower_shapes=shapes)


# ---- one resolution for the three writers --------------------------------------------------------------------------


@require_peft
def test_export_publish_and_the_model_dir_agree_on_a_loader_trained_adapter(source, tmp_path):
    """An adapter saved by ``PeftModel.save_pretrained`` from the loader's model gives the same transformer from
    export_diffusers, from publish_policy and reload_policy, and from write_model_dir."""
    from arctic_platform.generation import export_diffusers
    from arctic_platform.generation import publish_policy
    from arctic_platform.generation import reload_policy

    adapter = ckpt.write_loader_lora_adapter(tmp_path / "adapter", source, target_modules=LORA["target_modules"])
    export_diffusers(source, adapter, tmp_path / "export")
    exported = {}
    for path in sorted((tmp_path / "export").glob("*.safetensors")):
        exported.update(load_file(path))

    class _Sampler:
        def __init__(self):
            self.weights = {}

        def load_weights(self, weights):
            for name, tensor in weights:
                self.weights[name.removeprefix("transformer.")] = tensor.clone()
            return {"transformer." + name for name in self.weights}

    publish_policy(source, adapter, tmp_path / "publish", version=1)
    sampler = _Sampler()
    assert reload_policy(sampler, tmp_path / "publish") == 1

    write_model_dir(source, tmp_path / "model", adapter_dir=adapter)
    served = _transformer(tmp_path / "model")

    before = _transformer(source)
    assert exported.keys() == sampler.weights.keys() == served.keys() == before.keys()
    for name, tensor in served.items():
        torch_assert_equal(exported[name], tensor, msg=name)
        torch_assert_equal(sampler.weights[name], tensor, msg=name)
    assert sum(not torch.equal(before[name], served[name]) for name in served) == 3 * ckpt.NUM_LAYERS


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            {
                "lora_config": {**LORA, "target_modules": ["q_proj_moe_gen"]},
                "adapter_modules": {
                    "model.language_model.layers.0.self_attn.q_proj_moe_gen": (
                        ckpt.NUM_HEADS * ckpt.HEAD_DIM,
                        ckpt.HIDDEN,
                    )
                },
            },
            "no factors for",
        ),
        ({"lora_config": {**LORA, "bias": "all"}, "adapter_modules": {}}, "bias='all'"),
    ],
)
def test_a_refusal_of_the_shared_export_checks_carries_one_prefix(source, kwargs, match):
    with pytest.raises(ValueError, match=match) as refused:
        check_model_dir(source, **kwargs)
    message = str(refused.value)
    assert message.startswith("Cannot write the Cosmos3 model directory: ") and message.count("Cannot ") == 1, message
