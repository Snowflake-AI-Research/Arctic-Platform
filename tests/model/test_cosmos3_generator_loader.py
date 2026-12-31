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
"""The ``cosmos3_generator`` loader: the Cosmos3 reasoner with its generation tower attached. CPU only.

Built on a tiny random checkpoint in the published Cosmos3 Omni layout (``cosmos3_checkpoint``).
"""

from __future__ import annotations

import json
import shutil

import pytest
import torch

from arctic_platform.generation import checkpoint_to_parameter_name
from arctic_platform.generation import generation_parameters
from arctic_platform.generation import names
from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model import get_vision_encoder
from tests.model import cosmos3_checkpoint as ckpt

LOADER = "cosmos3_generator"
LORA = {
    "peft_type": "LORA",
    "r": 2,
    "lora_alpha": 4,
    "target_modules": ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"],
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return ckpt.write_cosmos3_checkpoint(tmp_path_factory.mktemp("cosmos3") / "nano")


def _spec(path, **kwargs) -> ModelSpec:
    kwargs.setdefault("loader", LOADER)
    return ModelSpec(
        model_path_or_name=str(path), dtype=kwargs.pop("dtype", "bfloat16"), attn_implementation="sdpa", **kwargs
    )


def _build(path, **kwargs):
    return build_model(_spec(path, **kwargs), parallel_groups={"sp_group": None}).model


@pytest.fixture(scope="module")
def generator(checkpoint):
    return _build(checkpoint)


@pytest.fixture(scope="module")
def reasoner(checkpoint):
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText.from_pretrained(
        str(checkpoint), dtype=torch.bfloat16, attn_implementation="sdpa"
    )


def _text_inputs() -> dict:
    return {"input_ids": torch.tensor([[3, 17, 42, 8, 64, 5, 29]])}


def _image_inputs() -> dict:
    vision = ckpt.VISION_CONFIG
    grid = torch.tensor([[1, 4, 4]])
    patches = int(grid.prod())
    patch_dim = vision["in_channels"] * vision["temporal_patch_size"] * vision["patch_size"] ** 2
    image_tokens = patches // vision["spatial_merge_size"] ** 2
    ids = [3, ckpt.VISION_START_TOKEN_ID] + [ckpt.IMAGE_TOKEN_ID] * image_tokens + [ckpt.VISION_END_TOKEN_ID, 9, 11]
    types = [0, 0] + [1] * image_tokens + [0, 0, 0]
    pixel_values = torch.randn(patches, patch_dim, generator=torch.Generator().manual_seed(5))
    return {
        "input_ids": torch.tensor([ids]),
        "mm_token_type_ids": torch.tensor([types]),
        "pixel_values": pixel_values,
        "image_grid_thw": grid,
    }


# ---- every generation-tower weight is loaded -------------------------------------------------------------------


def test_every_generation_tensor_is_a_parameter_with_the_checkpoint_values(generator):
    tensors = ckpt.transformer_tensors()
    parameters = dict(generator.named_parameters())
    buffers = dict(generator.named_buffers())
    for name in ckpt.generation_tensor_names():
        parameter_name = checkpoint_to_parameter_name(name)
        assert parameter_name in parameters, name
        assert parameter_name not in buffers, name
        parameter = parameters[parameter_name]
        assert isinstance(parameter, torch.nn.Parameter), name
        assert parameter.dtype == torch.bfloat16, name
        assert parameter.requires_grad, name
        assert torch.equal(parameter.detach(), tensors[name]), name


def test_the_tower_uses_the_training_names(generator):
    tower = generation_parameters(generator)
    assert len(tower) == len(ckpt.generation_tensor_names())
    layer = generator.model.language_model.layers[1]
    for module in ("q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"):
        assert isinstance(getattr(layer.self_attn, module), torch.nn.Linear)
    for module in ("q_norm_moe_gen", "k_norm_moe_gen"):
        assert type(getattr(layer.self_attn, module)) is type(layer.self_attn.q_norm)
    assert type(layer.input_layernorm_moe_gen) is type(layer.input_layernorm)
    assert type(layer.post_attention_layernorm_moe_gen) is type(layer.post_attention_layernorm)
    assert type(layer.mlp_moe_gen) is type(layer.mlp)
    assert type(generator.model.language_model.norm_moe_gen) is type(generator.model.language_model.norm)
    assert generator.vae2llm.in_features == ckpt.PATCH_LATENT_DIM
    assert generator.llm2vae.out_features == ckpt.PATCH_LATENT_DIM
    assert generator.time_embedder.mlp[0].in_features == ckpt.TIME_FREQUENCY_DIM
    assert generator.time_embedder.frequency_embedding_size == ckpt.TIME_FREQUENCY_DIM
    assert "time_embedder.mlp.0.weight" in tower and "vae2llm.bias" in tower and "llm2vae.weight" in tower


def test_sound_and_action_weights_are_not_loaded(generator, reasoner):
    tensors = ckpt.transformer_tensors()
    parameters = dict(generator.named_parameters())
    reasoner_parameters = dict(reasoner.named_parameters())
    assert set(parameters) == set(reasoner_parameters) | {
        checkpoint_to_parameter_name(name) for name in ckpt.generation_tensor_names()
    }
    for name in ckpt.sound_and_action_tensor_names():
        assert names.is_sound_or_action_checkpoint_name(name)
        assert not names.is_generation_checkpoint_name(name)
        assert not any(
            parameter.shape == tensors[name].shape and torch.equal(parameter.detach(), tensors[name])
            for parameter in parameters.values()
        ), name


# ---- the reasoner computes as before ---------------------------------------------------------------------------


def test_the_reasoner_parameters_are_the_reasoner_path_ones(generator, reasoner):
    # build_model freezes a cosmos3_omni model's vision tower (freeze_vision_encoder_without_dummy_forward); the
    # reasoner path here is transformers' own model, whose tower trains. Every other parameter trains on both.
    vision = {id(parameter) for parameter in get_vision_encoder(reasoner).parameters()}
    assert vision
    parameters = dict(generator.named_parameters())
    for name, parameter in reasoner.named_parameters():
        assert torch.equal(parameters[name].detach(), parameter.detach()), name
        assert parameters[name].requires_grad == (parameter.requires_grad and id(parameter) not in vision), name


@pytest.mark.parametrize("inputs", [_text_inputs, _image_inputs], ids=["text", "image"])
def test_reasoner_logits_equal_the_reasoner_path(generator, reasoner, inputs):
    with torch.no_grad():
        expected = reasoner(**inputs()).logits
        actual = generator(**inputs()).logits
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_the_reasoner_never_reads_a_generation_weight(checkpoint):
    model = _build(checkpoint)
    with torch.no_grad():
        before = model(**_image_inputs()).logits
        for parameter in generation_parameters(model).values():
            parameter.fill_(float("nan"))
        after = model(**_image_inputs()).logits
    assert torch.equal(before, after)


def test_float32_builds_the_tower_in_float32_with_exact_values(checkpoint):
    model = _build(checkpoint, dtype="float32")
    tensors = ckpt.transformer_tensors()
    for name, parameter in generation_parameters(model).items():
        checkpoint_name = names.training_to_checkpoint_name(name)
        assert parameter.dtype == torch.float32
        assert torch.equal(parameter.detach(), tensors[checkpoint_name].float()), name


def test_lora_adapters_land_on_the_generation_projections_only(checkpoint, generator):
    model = _build(checkpoint, patches={"peft": LORA})
    lora = [name for name, _ in model.named_parameters() if ".lora_A." in name or ".lora_B." in name]
    assert lora
    assert all("_moe_gen" in name for name in lora)
    assert {name.split(".self_attn.")[1].split(".")[0] for name in lora} == set(LORA["target_modules"])
    with torch.no_grad():
        assert torch.equal(model(**_text_inputs()).logits, generator(**_text_inputs()).logits)


# ---- refusals --------------------------------------------------------------------------------------------------


def _copy(checkpoint, tmp_path):
    target = tmp_path / "copy"
    shutil.copytree(checkpoint, target)
    return target


def _rewrite_index(path, edit) -> None:
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    edit(index["weight_map"])
    index_path.write_text(json.dumps(index))


def test_a_generation_tensor_the_tower_cannot_hold_is_refused(checkpoint, tmp_path):
    from safetensors.torch import save_file

    path = _copy(checkpoint, tmp_path)
    save_file(
        {"latent_pos_embed": torch.zeros(4, ckpt.HIDDEN, dtype=torch.bfloat16)},
        str(path / "transformer/extra.safetensors"),
    )
    _rewrite_index(path, lambda weight_map: weight_map.update({"latent_pos_embed": "transformer/extra.safetensors"}))
    with pytest.raises(ValueError, match="latent_pos_embed"):
        _build(path)


def test_a_tower_tensor_of_the_wrong_shape_is_refused_before_any_tensor_is_read(checkpoint, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from arctic_platform.model.loaders import cosmos3_generator

    path = _copy(checkpoint, tmp_path)
    name = "layers.0.post_attention_layernorm_moe_gen.weight"
    save_file({name: torch.ones(ckpt.HIDDEN + 1, dtype=torch.bfloat16)}, str(path / "transformer/extra.safetensors"))
    _rewrite_index(path, lambda weight_map: weight_map.update({name: "transformer/extra.safetensors"}))
    copied = []
    monkeypatch.setattr(cosmos3_generator, "_copy_generation_tensors", lambda *args: copied.append(args))
    with pytest.raises(ValueError, match="post_attention_layernorm_moe_gen.weight' has shape"):
        _build(path)
    # The headers decide; no tower tensor's data is read for a checkpoint the tower cannot hold.
    assert copied == []


def test_a_missing_generation_tensor_is_refused(checkpoint, tmp_path):
    path = _copy(checkpoint, tmp_path)
    _rewrite_index(path, lambda weight_map: weight_map.pop("layers.1.mlp_moe_gen.up_proj.weight"))
    with pytest.raises(ValueError, match="mlp_moe_gen.up_proj.weight"):
        _build(path)


def test_a_checkpoint_without_a_generation_tower_is_refused(checkpoint, tmp_path):
    path = _copy(checkpoint, tmp_path)
    _rewrite_index(
        path,
        lambda weight_map: [weight_map.pop(name) for name in ckpt.generation_tensor_names()],
    )
    with pytest.raises(ValueError, match="no generation-tower tensors"):
        _build(path)


# ---- the forward constants come from transformer/config.json ---------------------------------------------------

NANO_FORWARD_CONSTANTS = {
    "timestep_scale": 0.001,
    "temporal_modality_margin": 15000,
    "reset_spatial_ids": True,
    "base_fps": 24.0,
    "fps_modulation": True,
}


def _forward_constants(model) -> dict:
    config = model.generation_tower_config
    return {name: getattr(config, name) for name in NANO_FORWARD_CONSTANTS}


def _rewrite_transformer_config(path, edit) -> None:
    config_path = path / "transformer" / "config.json"
    config = json.loads(config_path.read_text())
    edit(config)
    config_path.write_text(json.dumps(config))


def test_the_tower_carries_the_checkpoints_forward_constants(generator):
    assert _forward_constants(generator) == NANO_FORWARD_CONSTANTS


def test_changed_forward_constants_are_read_from_the_transformer_config(checkpoint, tmp_path):
    path = _copy(checkpoint, tmp_path)
    changed = {
        "timestep_scale": 0.002,
        "unified_3d_mrope_temporal_modality_margin": 7,
        "unified_3d_mrope_reset_spatial_ids": False,
        "base_fps": 12,
        "enable_fps_modulation": False,
    }
    _rewrite_transformer_config(path, lambda config: config.update(changed))
    assert _forward_constants(_build(path)) == {
        "timestep_scale": 0.002,
        "temporal_modality_margin": 7,
        "reset_spatial_ids": False,
        "base_fps": 12.0,
        "fps_modulation": False,
    }


def test_an_absent_forward_constant_takes_the_diffusers_default(checkpoint, tmp_path):
    path = _copy(checkpoint, tmp_path)
    keys = [
        "timestep_scale",
        "unified_3d_mrope_temporal_modality_margin",
        "unified_3d_mrope_reset_spatial_ids",
        "base_fps",
        "enable_fps_modulation",
    ]
    _rewrite_transformer_config(path, lambda config: [config.pop(key) for key in keys])
    assert _forward_constants(_build(path)) == NANO_FORWARD_CONSTANTS


@pytest.mark.parametrize(
    "key, value",
    [
        ("timestep_scale", 0),
        ("timestep_scale", "0.001"),
        ("unified_3d_mrope_temporal_modality_margin", -1),
        ("unified_3d_mrope_temporal_modality_margin", 1.5),
        ("unified_3d_mrope_reset_spatial_ids", "true"),
        ("base_fps", 0),
        ("enable_fps_modulation", 1),
    ],
)
def test_a_forward_constant_the_forward_cannot_take_is_refused(checkpoint, tmp_path, key, value):
    path = _copy(checkpoint, tmp_path)
    _rewrite_transformer_config(path, lambda config: config.update({key: value}))
    with pytest.raises(ValueError, match=f"transformer/config.json has {key}="):
        _build(path)


def test_a_checkpoint_without_its_transformer_config_is_refused_before_the_reasoner_is_built(
    checkpoint, tmp_path, monkeypatch
):
    from arctic_platform.model.loaders import cosmos3_generator

    path = _copy(checkpoint, tmp_path)
    (path / "transformer" / "config.json").unlink()
    built = []
    monkeypatch.setattr(cosmos3_generator, "build_reasoner", lambda ctx: built.append(ctx))
    with pytest.raises(ValueError, match="has no transformer/config.json"):
        _build(path)
    assert built == []


def test_a_transformer_config_that_is_not_an_object_is_refused(checkpoint, tmp_path):
    path = _copy(checkpoint, tmp_path)
    (path / "transformer" / "config.json").write_text("[]")
    with pytest.raises(ValueError, match="transformer/config.json of .* is not a JSON object"):
        _build(path)


def test_another_model_type_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({**ckpt.TEXT_CONFIG, "model_type": "qwen3"}))
    with pytest.raises(ValueError, match="needs a cosmos3_omni checkpoint"):
        _build(tmp_path)


@pytest.mark.parametrize(
    "patches",
    [{"gradient_checkpointing": True}, {"liger": True}, {"tiled_mlp": {"token_chunk_size": 8}}],
)
def test_unsupported_patches_are_refused_at_the_spec(checkpoint, patches):
    with pytest.raises(ValueError, match="does not support patches"):
        _spec(checkpoint, patches=patches)


def test_sequence_parallel_is_refused(checkpoint):
    with pytest.raises(ValueError, match="data parallelism only"):
        _spec(checkpoint, parallelism={"sequence_parallel": 2})


def test_loader_options_are_refused(checkpoint):
    with pytest.raises(ValueError):
        _spec(checkpoint, loader_options={"fp32_parity": True})


# ---- other jobs are unchanged ----------------------------------------------------------------------------------


def test_a_spec_that_does_not_name_the_loader_keeps_the_default(checkpoint):
    spec = ModelSpec(model_path_or_name=str(checkpoint), dtype="bfloat16", attn_implementation="sdpa")
    assert spec.loader == "huggingface"
