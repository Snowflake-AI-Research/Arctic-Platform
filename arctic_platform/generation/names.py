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
"""Names of the Cosmos3 generation tower: checkpoint names, training names and parameter names.

Three spellings name each generation-tower tensor:

- the **checkpoint name**, as the published (diffusers) transformer stores it, e.g.
  ``layers.3.self_attn.add_q_proj.weight``, ``proj_in.weight``, ``time_embedder.linear_1.bias``;
- the **training name**, the name of the tower's own module in the training network, relative to that network, e.g.
  ``layers.3.self_attn.q_proj_moe_gen.weight``, ``vae2llm.weight``, ``time_embedder.mlp.0.bias``;
- the **parameter name** in the model the ``cosmos3_generator`` loader builds (the Hugging Face reasoner with the
  tower attached), e.g. ``model.language_model.layers.3.self_attn.q_proj_moe_gen.weight``, ``vae2llm.weight``.

The per-layer modules and the final norm sit inside the reasoner's language model, next to their reasoner
counterparts; the latent and timestep modules sit on the model's root. Sound and action tensors belong to towers
this package does not build. Any other tensor that is neither the reasoner's nor one of those is unknown here, and
callers refuse it.
"""

from __future__ import annotations

import re

# Checkpoint -> training renames of the generation tower. Each pattern matches one family; the first match applies.
_CHECKPOINT_TO_TRAINING: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^layers\.(\d+)\.self_attn\.add_q_proj\.(weight|bias)$"), r"layers.\1.self_attn.q_proj_moe_gen.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.add_k_proj\.(weight|bias)$"), r"layers.\1.self_attn.k_proj_moe_gen.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.add_v_proj\.(weight|bias)$"), r"layers.\1.self_attn.v_proj_moe_gen.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.to_add_out\.(weight|bias)$"), r"layers.\1.self_attn.o_proj_moe_gen.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.norm_added_q\.weight$"), r"layers.\1.self_attn.q_norm_moe_gen.weight"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.norm_added_k\.weight$"), r"layers.\1.self_attn.k_norm_moe_gen.weight"),
    (re.compile(r"^layers\.(\d+)\.input_layernorm_moe_gen\.weight$"), r"layers.\1.input_layernorm_moe_gen.weight"),
    (
        re.compile(r"^layers\.(\d+)\.post_attention_layernorm_moe_gen\.weight$"),
        r"layers.\1.post_attention_layernorm_moe_gen.weight",
    ),
    (
        re.compile(r"^layers\.(\d+)\.mlp_moe_gen\.(gate_proj|up_proj|down_proj)\.(weight|bias)$"),
        r"layers.\1.mlp_moe_gen.\2.\3",
    ),
    (re.compile(r"^norm_moe_gen\.weight$"), "norm_moe_gen.weight"),
    (re.compile(r"^proj_in\.(weight|bias)$"), r"vae2llm.\1"),
    (re.compile(r"^proj_out\.(weight|bias)$"), r"llm2vae.\1"),
    (re.compile(r"^time_embedder\.linear_1\.(weight|bias)$"), r"time_embedder.mlp.0.\1"),
    (re.compile(r"^time_embedder\.linear_2\.(weight|bias)$"), r"time_embedder.mlp.2.\1"),
)

_TRAINING_TO_CHECKPOINT: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^layers\.(\d+)\.self_attn\.q_proj_moe_gen\.(weight|bias)$"), r"layers.\1.self_attn.add_q_proj.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.k_proj_moe_gen\.(weight|bias)$"), r"layers.\1.self_attn.add_k_proj.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.v_proj_moe_gen\.(weight|bias)$"), r"layers.\1.self_attn.add_v_proj.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.o_proj_moe_gen\.(weight|bias)$"), r"layers.\1.self_attn.to_add_out.\2"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.q_norm_moe_gen\.weight$"), r"layers.\1.self_attn.norm_added_q.weight"),
    (re.compile(r"^layers\.(\d+)\.self_attn\.k_norm_moe_gen\.weight$"), r"layers.\1.self_attn.norm_added_k.weight"),
    (re.compile(r"^layers\.(\d+)\.input_layernorm_moe_gen\.weight$"), r"layers.\1.input_layernorm_moe_gen.weight"),
    (
        re.compile(r"^layers\.(\d+)\.post_attention_layernorm_moe_gen\.weight$"),
        r"layers.\1.post_attention_layernorm_moe_gen.weight",
    ),
    (
        re.compile(r"^layers\.(\d+)\.mlp_moe_gen\.(gate_proj|up_proj|down_proj)\.(weight|bias)$"),
        r"layers.\1.mlp_moe_gen.\2.\3",
    ),
    (re.compile(r"^norm_moe_gen\.weight$"), "norm_moe_gen.weight"),
    (re.compile(r"^vae2llm\.(weight|bias)$"), r"proj_in.\1"),
    (re.compile(r"^llm2vae\.(weight|bias)$"), r"proj_out.\1"),
    (re.compile(r"^time_embedder\.mlp\.0\.(weight|bias)$"), r"time_embedder.linear_1.\1"),
    (re.compile(r"^time_embedder\.mlp\.2\.(weight|bias)$"), r"time_embedder.linear_2.\1"),
)

# Training-name prefixes that live inside the reasoner's language model, and the prefix they take there.
LANGUAGE_MODEL_PREFIX = "model.language_model."
_IN_LANGUAGE_MODEL = re.compile(r"^(layers\.\d+\.|norm_moe_gen\.)")

# Sound and action towers: published next to the generation tower, never loaded by this package.
_SOUND_OR_ACTION = re.compile(
    r"^(audio_proj_(in|out)\.|audio_modality_embed$|sound2llm\.|llm2sound\.|sound_modality_embed$"
    r"|action_proj_(in|out)\.|action_modality_embed$|action2llm\.|llm2action\.|action_pos_embed\.)"
)

# Generation-side tensors that some Cosmos3 checkpoints carry and this package does not build yet. A checkpoint
# with one of them is refused rather than loaded without it.
_UNSUPPORTED_GENERATION = re.compile(
    r"(^latent_pos_embed(\.|$)|\.k_norm_und_for_gen\.|_moe_gen\.|\.add_[qkv]_proj\.|\.to_add_out\.|\.norm_added_[qk]\."
    r"|^proj_(in|out)\.|^time_embedder\.|^(lidar|radar)_proj_(in|out)\.|^(lidar|radar)2llm\.|^llm2(lidar|radar)\."
    r"|^rig_view_embed\.|^radar_sensor_embed\.)"
)


def _rename(name: str, rules: tuple[tuple[re.Pattern[str], str], ...]) -> str | None:
    for pattern, replacement in rules:
        if pattern.match(name):
            return pattern.sub(replacement, name)
    return None


def checkpoint_to_training_name(name: str) -> str | None:
    """The training name of a generation-tower checkpoint tensor, or None when ``name`` is not one this package
    builds."""
    return _rename(name, _CHECKPOINT_TO_TRAINING)


def training_to_checkpoint_name(name: str) -> str | None:
    """The checkpoint name of a generation-tower training name, or None when ``name`` is not a tower training name."""
    return _rename(name, _TRAINING_TO_CHECKPOINT)


def training_to_parameter_name(name: str) -> str:
    """The parameter name, in the model the ``cosmos3_generator`` loader builds, of a tower training name."""
    if training_to_checkpoint_name(name) is None:
        raise ValueError(f"{name!r} is not a Cosmos3 generation-tower training name")
    if _IN_LANGUAGE_MODEL.match(name):
        return LANGUAGE_MODEL_PREFIX + name
    return name


def parameter_to_training_name(name: str) -> str | None:
    """The tower training name of a built model's parameter name, or None when it is not a tower parameter."""
    training = name.removeprefix(LANGUAGE_MODEL_PREFIX) if name.startswith(LANGUAGE_MODEL_PREFIX) else name
    if name.startswith(LANGUAGE_MODEL_PREFIX) != bool(_IN_LANGUAGE_MODEL.match(training)):
        return None
    return training if training_to_checkpoint_name(training) is not None else None


def checkpoint_to_parameter_name(name: str) -> str | None:
    """The built model's parameter name of a generation-tower checkpoint tensor, or None when it is not one."""
    training = checkpoint_to_training_name(name)
    return None if training is None else training_to_parameter_name(training)


def is_generation_checkpoint_name(name: str) -> bool:
    """Whether ``name`` is a generation-tower checkpoint tensor this package loads."""
    return checkpoint_to_training_name(name) is not None


def is_sound_or_action_checkpoint_name(name: str) -> bool:
    """Whether ``name`` belongs to the sound or action tower, which this package never loads."""
    return _SOUND_OR_ACTION.match(name) is not None


def is_unsupported_generation_checkpoint_name(name: str) -> bool:
    """Whether ``name`` is generation-side but no tower module of this package takes it (the loader refuses it)."""
    return not is_generation_checkpoint_name(name) and _UNSUPPORTED_GENERATION.search(name) is not None
