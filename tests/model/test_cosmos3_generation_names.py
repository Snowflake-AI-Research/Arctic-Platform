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
"""Cosmos3 generation-tower names: checkpoint, training and parameter names. CPU only, no model."""

from __future__ import annotations

import pytest

from arctic_platform.generation import names

# The generation-tower names of one published layer and the model level, and their training names.
CHECKPOINT_TO_TRAINING = {
    "layers.0.self_attn.add_q_proj.weight": "layers.0.self_attn.q_proj_moe_gen.weight",
    "layers.0.self_attn.add_k_proj.weight": "layers.0.self_attn.k_proj_moe_gen.weight",
    "layers.0.self_attn.add_v_proj.weight": "layers.0.self_attn.v_proj_moe_gen.weight",
    "layers.0.self_attn.to_add_out.weight": "layers.0.self_attn.o_proj_moe_gen.weight",
    "layers.0.self_attn.norm_added_q.weight": "layers.0.self_attn.q_norm_moe_gen.weight",
    "layers.0.self_attn.norm_added_k.weight": "layers.0.self_attn.k_norm_moe_gen.weight",
    "layers.0.input_layernorm_moe_gen.weight": "layers.0.input_layernorm_moe_gen.weight",
    "layers.0.post_attention_layernorm_moe_gen.weight": "layers.0.post_attention_layernorm_moe_gen.weight",
    "layers.0.mlp_moe_gen.gate_proj.weight": "layers.0.mlp_moe_gen.gate_proj.weight",
    "layers.0.mlp_moe_gen.up_proj.weight": "layers.0.mlp_moe_gen.up_proj.weight",
    "layers.0.mlp_moe_gen.down_proj.weight": "layers.0.mlp_moe_gen.down_proj.weight",
    "norm_moe_gen.weight": "norm_moe_gen.weight",
    "proj_in.weight": "vae2llm.weight",
    "proj_in.bias": "vae2llm.bias",
    "proj_out.weight": "llm2vae.weight",
    "proj_out.bias": "llm2vae.bias",
    "time_embedder.linear_1.weight": "time_embedder.mlp.0.weight",
    "time_embedder.linear_1.bias": "time_embedder.mlp.0.bias",
    "time_embedder.linear_2.weight": "time_embedder.mlp.2.weight",
    "time_embedder.linear_2.bias": "time_embedder.mlp.2.bias",
}

# The reasoner's published names in the same layer: none is a generation-tower tensor.
REASONER = [
    "embed_tokens.weight",
    "lm_head.weight",
    "norm.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "layers.0.mlp.gate_proj.weight",
    "layers.0.mlp.up_proj.weight",
    "layers.0.mlp.down_proj.weight",
    "layers.0.self_attn.to_q.weight",
    "layers.0.self_attn.to_k.weight",
    "layers.0.self_attn.to_v.weight",
    "layers.0.self_attn.to_out.weight",
    "layers.0.self_attn.norm_q.weight",
    "layers.0.self_attn.norm_k.weight",
    "blocks.0.attn.qkv.weight",
    "merger.linear_fc1.weight",
    "patch_embed.proj.weight",
    "pos_embed.weight",
    "deepstack_merger_list.0.norm.weight",
]

SOUND_AND_ACTION = [
    "action_modality_embed",
    "action_proj_in.bias.weight",
    "action_proj_in.fc.weight",
    "action_proj_out.bias.weight",
    "action_proj_out.fc.weight",
    "audio_modality_embed",
    "audio_proj_in.bias",
    "audio_proj_in.weight",
    "audio_proj_out.bias",
    "audio_proj_out.weight",
]


@pytest.mark.parametrize(("checkpoint", "training"), sorted(CHECKPOINT_TO_TRAINING.items()))
def test_checkpoint_and_training_names_map_both_ways(checkpoint, training):
    assert names.checkpoint_to_training_name(checkpoint) == training
    assert names.training_to_checkpoint_name(training) == checkpoint
    assert names.is_generation_checkpoint_name(checkpoint)
    assert not names.is_sound_or_action_checkpoint_name(checkpoint)


def test_layer_indices_carry_over():
    assert (
        names.checkpoint_to_training_name("layers.35.self_attn.add_q_proj.weight")
        == "layers.35.self_attn.q_proj_moe_gen.weight"
    )
    assert (
        names.checkpoint_to_parameter_name("layers.35.mlp_moe_gen.down_proj.weight")
        == "model.language_model.layers.35.mlp_moe_gen.down_proj.weight"
    )


@pytest.mark.parametrize(
    ("training", "parameter"),
    [
        ("layers.0.self_attn.q_proj_moe_gen.weight", "model.language_model.layers.0.self_attn.q_proj_moe_gen.weight"),
        ("norm_moe_gen.weight", "model.language_model.norm_moe_gen.weight"),
        ("vae2llm.weight", "vae2llm.weight"),
        ("llm2vae.bias", "llm2vae.bias"),
        ("time_embedder.mlp.2.weight", "time_embedder.mlp.2.weight"),
    ],
)
def test_parameter_names_in_the_built_model(training, parameter):
    assert names.training_to_parameter_name(training) == parameter
    assert names.parameter_to_training_name(parameter) == training


@pytest.mark.parametrize(
    "parameter",
    [
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
        "layers.0.self_attn.q_proj_moe_gen.weight",
        "model.language_model.vae2llm.weight",
    ],
)
def test_other_parameters_are_not_tower_parameters(parameter):
    assert names.parameter_to_training_name(parameter) is None


@pytest.mark.parametrize("name", REASONER)
def test_reasoner_names_are_not_generation_names(name):
    assert not names.is_generation_checkpoint_name(name)
    assert not names.is_unsupported_generation_checkpoint_name(name)
    assert not names.is_sound_or_action_checkpoint_name(name)


@pytest.mark.parametrize("name", SOUND_AND_ACTION)
def test_sound_and_action_names_are_never_loaded(name):
    assert names.is_sound_or_action_checkpoint_name(name)
    assert not names.is_generation_checkpoint_name(name)
    assert not names.is_unsupported_generation_checkpoint_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "latent_pos_embed",
        "layers.0.self_attn.k_norm_und_for_gen.weight",
        "layers.0.mlp_moe_gen.experts.0.gate_proj.weight",
        "lidar_proj_in.weight",
        "radar_proj_out.bias",
        "rig_view_embed.weight",
    ],
)
def test_generation_side_names_without_a_module_are_unsupported(name):
    assert names.is_unsupported_generation_checkpoint_name(name)
    assert not names.is_generation_checkpoint_name(name)


def test_an_unknown_training_name_has_no_parameter_name():
    with pytest.raises(ValueError, match="not a Cosmos3 generation-tower training name"):
        names.training_to_parameter_name("layers.0.self_attn.q_proj.weight")
