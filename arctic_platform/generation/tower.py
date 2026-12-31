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
"""The Cosmos3 generation tower's modules, and how they attach to the Hugging Face reasoner.

The generation tower is a second set of transformer weights that runs beside the reasoner (a mixture of
transformers): every decoder layer gets its own attention projections, QK norms, layer norms and MLP for generation
tokens, the language model gets a final norm for them, and the model gets the projections between VAE latent patches
and the hidden size and a timestep embedder. The modules are named as in the training network (``q_proj_moe_gen``,
``mlp_moe_gen``, ``norm_moe_gen``, ``vae2llm``, ``llm2vae``, ``time_embedder``); ``names`` maps them to and from the
checkpoint's names.

Attaching adds modules only. The reasoner's own modules and forward are not touched, so the reasoner computes exactly
what it computed before and never reads a tower weight. This module defines no generation forward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
from typing import Mapping

import torch
from torch import nn

from arctic_platform.generation import names

# The generation forward's constants a checkpoint's ``transformer/config.json`` carries: its key, this config's field,
# and the value the Diffusers ``Cosmos3OmniTransformer`` takes when the key is absent (Cosmos3-Nano's values).
FORWARD_CONFIG_KEYS: dict[str, tuple[str, Any]] = {
    "timestep_scale": ("timestep_scale", 0.001),
    "unified_3d_mrope_temporal_modality_margin": ("temporal_modality_margin", 15000),
    "unified_3d_mrope_reset_spatial_ids": ("reset_spatial_ids", True),
    "base_fps": ("base_fps", 24),
    "enable_fps_modulation": ("fps_modulation", True),
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _forward_constants(transformer_config: Mapping[str, Any]) -> dict[str, Any]:
    """The forward constants of ``transformer/config.json`` by field name, each checked; an absent key takes the
    Diffusers default."""
    values: dict[str, Any] = {}
    for key, (field_name, default) in FORWARD_CONFIG_KEYS.items():
        value = transformer_config.get(key, default)
        if isinstance(default, bool):
            ok = isinstance(value, bool)
        elif field_name == "temporal_modality_margin":
            ok = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else:
            ok = _is_number(value) and value > 0
        if not ok:
            raise ValueError(f"transformer/config.json has {key}={value!r}, which the generation forward cannot take")
        values[field_name] = float(value) if field_name in ("timestep_scale", "base_fps") else value
    return values


@dataclass(frozen=True)
class GenerationTowerConfig:
    """The sizes of a generation tower, as a checkpoint's tensors and its reasoner's text config give them, and the
    generation forward's constants, as the checkpoint's ``transformer/config.json`` gives them
    (``FORWARD_CONFIG_KEYS``: the timestep scale, the 3D rotary temporal margin and spatial reset, the base frame rate
    and its modulation)."""

    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    attention_bias: bool
    qk_norm: bool
    patch_latent_dim: int
    time_frequency_dim: int
    vae2llm_bias: bool
    llm2vae_bias: bool
    time_embedder_bias: bool
    timestep_scale: float
    temporal_modality_margin: int
    reset_spatial_ids: bool
    base_fps: float
    fps_modulation: bool

    @classmethod
    def from_checkpoint(
        cls,
        text_config: Any,
        shapes: Mapping[str, tuple[int, ...]],
        transformer_config: Mapping[str, Any],
    ) -> GenerationTowerConfig:
        """Read the tower's sizes from its tensors' shapes (checkpoint names) and the reasoner's text config, and the
        forward's constants from ``transformer_config`` (the checkpoint's ``transformer/config.json``).

        Raises ``ValueError`` when the tensors and the configs disagree, or a forward constant is not one the forward
        can take, so a checkpoint the tower cannot hold exactly is refused.
        """
        if not isinstance(transformer_config, Mapping):
            raise ValueError(
                "transformer_config must be the checkpoint's transformer/config.json, got"
                f" {type(transformer_config).__name__}"
            )
        constants = _forward_constants(transformer_config)

        def shape(name: str) -> tuple[int, ...]:
            if name not in shapes:
                raise ValueError(f"the checkpoint has no generation-tower tensor {name!r}")
            return tuple(shapes[name])

        hidden = int(text_config.hidden_size)
        heads = int(text_config.num_attention_heads)
        head_dim = int(getattr(text_config, "head_dim", None) or hidden // heads)
        layers = int(text_config.num_hidden_layers)
        gen_layers = {int(name.split(".")[1]) for name in shapes if name.startswith("layers.")}
        if gen_layers != set(range(layers)):
            raise ValueError(
                f"the checkpoint's generation tower has layers {sorted(gen_layers)}, the reasoner has {layers}"
            )
        q_shape = shape("layers.0.self_attn.add_q_proj.weight")
        k_shape = shape("layers.0.self_attn.add_k_proj.weight")
        if q_shape != (heads * head_dim, hidden) or k_shape[1] != hidden or k_shape[0] % head_dim != 0:
            raise ValueError(f"generation attention shapes {q_shape} and {k_shape} do not fit the reasoner's sizes")
        kv_heads = k_shape[0] // head_dim
        if heads % kv_heads != 0:
            raise ValueError(f"generation key/value heads ({kv_heads}) must divide the attention heads ({heads})")
        gate = shape("layers.0.mlp_moe_gen.gate_proj.weight")
        if gate[1] != hidden or gate[0] != int(text_config.intermediate_size):
            raise ValueError(
                f"generation MLP shape {gate} does not fit hidden size {hidden} and intermediate size "
                f"{text_config.intermediate_size}"
            )
        proj_in = shape("proj_in.weight")
        if proj_in[0] != hidden:
            raise ValueError(f"proj_in.weight has shape {proj_in}; expected ({hidden}, patch_latent_dim)")
        time_in = shape("time_embedder.linear_1.weight")
        if time_in[0] != hidden:
            raise ValueError(f"time_embedder.linear_1.weight has shape {time_in}; expected ({hidden}, frequency dim)")
        config = cls(
            num_layers=layers,
            hidden_size=hidden,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            intermediate_size=int(text_config.intermediate_size),
            rms_norm_eps=float(text_config.rms_norm_eps),
            attention_bias=bool(getattr(text_config, "attention_bias", False)),
            qk_norm="layers.0.self_attn.norm_added_q.weight" in shapes,
            patch_latent_dim=proj_in[1],
            time_frequency_dim=time_in[1],
            vae2llm_bias="proj_in.bias" in shapes,
            llm2vae_bias="proj_out.bias" in shapes,
            time_embedder_bias="time_embedder.linear_1.bias" in shapes,
            **constants,
        )
        config._check_transformer_config(transformer_config)
        return config

    def _check_transformer_config(self, transformer_config: Mapping[str, Any]) -> None:
        expected = {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_layers,
            "num_attention_heads": self.num_attention_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "patch_latent_dim": self.patch_latent_dim,
            "qk_norm_for_diffusion": self.qk_norm,
        }
        for key, value in expected.items():
            if key in transformer_config and transformer_config[key] != value:
                raise ValueError(
                    f"transformer/config.json has {key}={transformer_config[key]!r}, but the checkpoint's tensors "
                    f"give {value!r}"
                )


class TimestepEmbedder(nn.Module):
    """The tower's timestep embedder: an MLP from a sinusoidal timestep embedding to the hidden size.

    ``mlp`` is ``Linear(frequency_embedding_size, hidden) -> SiLU -> Linear(hidden, hidden)``, as in the training
    network; the sinusoidal embedding that feeds it belongs to the generation forward.
    """

    def __init__(self, hidden_size: int, frequency_embedding_size: int, *, bias: bool = True) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=bias),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=bias),
        )


def _language_model(model: nn.Module) -> nn.Module:
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    if language_model is None or not hasattr(language_model, "layers"):
        raise ValueError(f"{type(model).__name__} has no model.language_model.layers to attach a generation tower to")
    return language_model


def attach_generation_tower(model: nn.Module, config: GenerationTowerConfig) -> None:
    """Add the generation tower's modules to a Hugging Face Cosmos3 reasoner, in its dtype and on its device.

    Per decoder layer: ``self_attn.{q,k,v,o}_proj_moe_gen``, ``self_attn.{q,k}_norm_moe_gen``,
    ``input_layernorm_moe_gen``, ``post_attention_layernorm_moe_gen`` and ``mlp_moe_gen``; then
    ``language_model.norm_moe_gen``, and ``vae2llm``, ``llm2vae`` and ``time_embedder`` on the model's root. Norms and
    MLPs are built from the reasoner's own classes, so a forward reads them as it reads the reasoner's. The new
    parameters are freshly initialized; ``load_generation_tensors`` fills them.
    """
    language_model = _language_model(model)
    if len(language_model.layers) != config.num_layers:
        raise ValueError(f"the reasoner has {len(language_model.layers)} layers, the tower {config.num_layers}")
    if hasattr(model, "vae2llm") or hasattr(language_model, "norm_moe_gen"):
        raise ValueError("the model already has a generation tower")
    reference = language_model.norm.weight
    device, dtype = reference.device, reference.dtype
    text_config = language_model.config
    hidden, head_dim = config.hidden_size, config.head_dim
    eps = config.rms_norm_eps

    def place(module: nn.Module) -> nn.Module:
        return module.to(device=device, dtype=dtype)

    for layer in language_model.layers:
        attention = layer.self_attn
        bias = config.attention_bias
        attention.q_proj_moe_gen = place(nn.Linear(hidden, config.num_attention_heads * head_dim, bias=bias))
        attention.k_proj_moe_gen = place(nn.Linear(hidden, config.num_key_value_heads * head_dim, bias=bias))
        attention.v_proj_moe_gen = place(nn.Linear(hidden, config.num_key_value_heads * head_dim, bias=bias))
        attention.o_proj_moe_gen = place(nn.Linear(config.num_attention_heads * head_dim, hidden, bias=bias))
        if config.qk_norm:
            attention.q_norm_moe_gen = place(type(attention.q_norm)(head_dim, eps=eps))
            attention.k_norm_moe_gen = place(type(attention.k_norm)(head_dim, eps=eps))
        else:
            attention.q_norm_moe_gen = nn.Identity()
            attention.k_norm_moe_gen = nn.Identity()
        layer.input_layernorm_moe_gen = place(type(layer.input_layernorm)(hidden, eps=eps))
        layer.post_attention_layernorm_moe_gen = place(type(layer.post_attention_layernorm)(hidden, eps=eps))
        layer.mlp_moe_gen = place(type(layer.mlp)(text_config))
    language_model.norm_moe_gen = place(type(language_model.norm)(hidden, eps=eps))
    model.vae2llm = place(nn.Linear(config.patch_latent_dim, hidden, bias=config.vae2llm_bias))
    model.llm2vae = place(nn.Linear(hidden, config.patch_latent_dim, bias=config.llm2vae_bias))
    model.time_embedder = place(TimestepEmbedder(hidden, config.time_frequency_dim, bias=config.time_embedder_bias))
    model.generation_tower_config = config


def generation_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """The tower's parameters by training name (``layers.0.self_attn.q_proj_moe_gen.weight``, ``vae2llm.weight``)."""
    found: dict[str, nn.Parameter] = {}
    for parameter_name, parameter in model.named_parameters(remove_duplicate=False):
        training_name = names.parameter_to_training_name(parameter_name)
        if training_name is not None:
            found[training_name] = parameter
    return found


def generation_tensor_targets(model: nn.Module, shapes: Mapping[str, tuple[int, ...]]) -> dict[str, nn.Parameter]:
    """The tower parameter each generation-tower checkpoint tensor (checkpoint name -> shape) loads into.

    Every tower parameter must receive exactly one tensor of its shape and every tensor must land in a tower
    parameter; anything else raises ``ValueError``. Only names and shapes are read, so a caller can check a
    checkpoint from its safetensors headers before it reads any tensor data.
    """
    parameters = generation_parameters(model)
    targets: dict[str, nn.Parameter] = {}
    seen: set[str] = set()
    for checkpoint_name, shape in shapes.items():
        training_name = names.checkpoint_to_training_name(checkpoint_name)
        if training_name is None:
            raise ValueError(f"{checkpoint_name!r} is not a generation-tower tensor")
        if training_name not in parameters:
            raise ValueError(f"the generation tower has no parameter for checkpoint tensor {checkpoint_name!r}")
        if tuple(parameters[training_name].shape) != tuple(shape):
            raise ValueError(
                f"{checkpoint_name!r} has shape {tuple(shape)}, the tower parameter {training_name!r} "
                f"{tuple(parameters[training_name].shape)}"
            )
        targets[checkpoint_name] = parameters[training_name]
        seen.add(training_name)
    missing = sorted(set(parameters) - seen)
    if missing:
        raise ValueError(f"the checkpoint has no tensor for generation-tower parameters {missing}")
    return targets


@torch.no_grad()
def load_generation_tensors(model: nn.Module, tensors: Mapping[str, torch.Tensor]) -> None:
    """Copy generation-tower checkpoint tensors (checkpoint names) into the attached tower, exactly.

    The names and shapes are checked first (``generation_tensor_targets``); anything that does not fit raises
    ``ValueError`` before any parameter is written.
    """
    targets = generation_tensor_targets(model, {name: tuple(tensor.shape) for name, tensor in tensors.items()})
    for checkpoint_name, tensor in tensors.items():
        targets[checkpoint_name].copy_(tensor)
