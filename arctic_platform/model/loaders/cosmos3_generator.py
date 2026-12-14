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
"""Loader for Cosmos3 generation-tower training: the Hugging Face reasoner with the generation tower attached.

``model_path_or_name`` is a Cosmos3 Omni checkpoint in its published layout: a root ``config.json``
(``model_type`` ``cosmos3_omni``), a root ``model.safetensors.index.json`` mapping every tensor to its file in a
subfolder, the diffusers transformer shards under ``transformer/`` and the vision encoder under
``vision_encoder/``. The reasoner (language model, vision encoder, LM head) is built by Transformers exactly as for
reasoner training; the generation tower's modules are then attached (``arctic_platform.generation.tower``), every
generation-tower tensor's name and shape is checked against them from the safetensors headers, and the tensors are
then copied into them unchanged, one at a time. Sound and action tensors are not loaded.
A checkpoint with a generation-side tensor the tower has no module for is refused.

The transformer's ``transformer/config.json`` is required: the tower's sizes are checked against it, and the
generation forward reads its constants from it (``timestep_scale``, ``unified_3d_mrope_temporal_modality_margin``,
``unified_3d_mrope_reset_spatial_ids``, ``base_fps``, ``enable_fps_modulation``; ``GenerationTowerConfig``), so
training and serving use the checkpoint's own values.

With ``loader_options.trainable_keys`` only the parameters whose name contains one of the keys train and the rest are
frozen: ``["moe_gen", "time_embedder", "vae2llm", "llm2vae"]`` is full fine-tuning of the generation tower with the
reasoner frozen. Without it every parameter trains but the vision tower, which ``build_model`` freezes for a
``cosmos3_omni`` model (``freeze_vision_encoder_without_dummy_forward``); a key that matches a vision-tower parameter
is refused.

The loader is selected only by name (``ModelSpec.loader="cosmos3_generator"``): a spec that does not name it builds
exactly as before.
"""

from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from typing import Any

import torch
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import field_validator
from pydantic import model_serializer

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader

COSMOS3_GENERATOR_LOADER = "cosmos3_generator"
COSMOS3_MODEL_TYPE = "cosmos3_omni"

_ROOT_INDEX = "model.safetensors.index.json"
_SINGLE_FILE = "model.safetensors"
_TRANSFORMER_CONFIG = "transformer/config.json"


class Cosmos3GeneratorOptions(BaseModel):
    """Validated ``loader_options`` for the cosmos3_generator loader.

    ``trainable_keys``: when set, only the parameters whose name contains one of these strings train; every other
    parameter is frozen (``requires_grad`` off). ``["moe_gen", "time_embedder", "vae2llm", "llm2vae"]`` trains exactly
    the generation tower, as the Cosmos3-Nano vision SFT recipe selects its trainable weights. Unset (the default),
    every parameter of the built model trains but the vision tower, which ``build_model`` freezes. A key that matches
    no parameter is refused, and so is a key that matches a vision-tower parameter (that tower stays frozen) and the
    option with ``patches.peft``, which freezes everything but its adapters.
    """

    model_config = ConfigDict(extra="forbid", validate_default=True)

    trainable_keys: list[str] | None = None

    @field_validator("trainable_keys")
    @classmethod
    def _check_trainable_keys(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value or any(not isinstance(key, str) or not key for key in value):
            raise ValueError("trainable_keys must be a non-empty list of non-empty strings")
        return list(value)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        # Unset options stay out of the spec's loader_options, so a spec without them reads as before ({}).
        return {key: value for key, value in handler(self).items() if value is not None}


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in ("bfloat16", "float32"):
        raise ValueError("the cosmos3_generator loader supports dtype bfloat16 or float32")
    unsupported = {
        "liger": spec.patches.liger,
        "gradient_checkpointing": spec.patches.gradient_checkpointing,
        "activation_offload": spec.patches.activation_offload,
        "compile": spec.patches.compile,
        "tiled_mlp": spec.patches.tiled_mlp,
        "lm_head": spec.patches.lm_head,
        "zorro_train": spec.patches.zorro_train,
    }
    rejected = sorted(name for name, value in unsupported.items() if value)
    if rejected:
        raise ValueError(
            f"the cosmos3_generator loader does not support patches.{', patches.'.join(rejected)}; "
            "it applies only patches.peft"
        )
    if spec.parallelism.sequence_parallel != 1 or spec.parallelism.expert_parallel != 1:
        raise ValueError(
            "the cosmos3_generator loader supports data parallelism only (sequence/expert parallel size must be 1)"
        )
    options = Cosmos3GeneratorOptions.model_validate(spec.loader_options)
    if options.trainable_keys is not None and spec.patches.peft is not None:
        raise ValueError(
            "the cosmos3_generator loader takes loader_options.trainable_keys or patches.peft, not both: "
            "PEFT trains only its adapters"
        )


def select_trainable(model: torch.nn.Module, trainable_keys: list[str]) -> list[str]:
    """Train only the parameters whose name contains one of ``trainable_keys``; freeze the rest.

    Returns the trainable parameter names. A key that matches no parameter raises ``ValueError``, and so does a key
    that matches a vision-tower parameter: ``build_model`` freezes a ``cosmos3_omni`` model's vision tower
    (``freeze_vision_encoder_without_dummy_forward``), so such a key could not train what it names.
    """
    from arctic_platform.model.implementations.moe.vlm import get_vision_encoder

    names = [name for name, _ in model.named_parameters()]
    unmatched = [key for key in trainable_keys if not any(key in name for name in names)]
    if unmatched:
        raise ValueError(f"loader_options.trainable_keys {unmatched} match no parameter of the model")
    vision = get_vision_encoder(model)
    vision_ids = {id(parameter) for parameter in vision.parameters()} if vision is not None else set()
    vision_names = [name for name, parameter in model.named_parameters() if id(parameter) in vision_ids]
    on_vision = [key for key in trainable_keys if any(key in name for name in vision_names)]
    if on_vision:
        example = next(name for name in vision_names if any(key in name for key in on_vision))
        raise ValueError(
            f"loader_options.trainable_keys {on_vision} match vision-tower parameters (e.g. {example!r}); a "
            f"{COSMOS3_MODEL_TYPE} model's vision tower is frozen in training, so these keys cannot train it: "
            "use keys that match no vision-tower parameter"
        )
    trainable = []
    for name, parameter in model.named_parameters():
        keep = any(key in name for key in trainable_keys)
        parameter.requires_grad_(keep)
        if keep:
            trainable.append(name)
    return trainable


def _resolve(model_path_or_name: str, file_name: str, *, required: bool) -> str | None:
    """A checkpoint file's local path (downloaded for a hub name), or None when it does not exist."""
    from transformers.utils import cached_file

    return cached_file(
        model_path_or_name,
        file_name,
        _raise_exceptions_for_missing_entries=required,
        _raise_exceptions_for_connection_errors=required,
    )


def _weight_files(model_path_or_name: str) -> dict[str, str]:
    """Every tensor name of the checkpoint and the file (relative to the checkpoint) that holds it."""
    index_path = _resolve(model_path_or_name, _ROOT_INDEX, required=False)
    if index_path is not None:
        with open(index_path) as index_file:
            weight_map = json.load(index_file).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{_ROOT_INDEX} of {model_path_or_name!r} has no weight_map")
        return {str(name): str(file_name) for name, file_name in weight_map.items()}
    single = _resolve(model_path_or_name, _SINGLE_FILE, required=False)
    if single is None:
        raise ValueError(
            f"{model_path_or_name!r} has neither {_ROOT_INDEX} nor {_SINGLE_FILE}: not a Cosmos3 checkpoint in its "
            "published layout"
        )
    from safetensors import safe_open

    with safe_open(single, framework="pt") as handle:
        return {name: _SINGLE_FILE for name in handle.keys()}


def generation_checkpoint_files(model_path_or_name: str) -> dict[str, str]:
    """The generation-tower tensors of a Cosmos3 checkpoint (checkpoint names) and their files.

    Sound and action tensors are left out. A generation-side tensor the tower has no module for raises
    ``ValueError``.
    """
    from arctic_platform.generation import names

    files = _weight_files(model_path_or_name)
    unsupported = sorted(name for name in files if names.is_unsupported_generation_checkpoint_name(name))
    if unsupported:
        raise ValueError(
            "the cosmos3_generator loader has no generation-tower module for checkpoint tensors "
            f"{unsupported[:8]}{' ...' if len(unsupported) > 8 else ''}"
        )
    generation = {name: file_name for name, file_name in files.items() if names.is_generation_checkpoint_name(name)}
    if not generation:
        raise ValueError(f"{model_path_or_name!r} has no generation-tower tensors")
    return generation


def _by_file(files: dict[str, str]) -> dict[str, list[str]]:
    by_file: dict[str, list[str]] = defaultdict(list)
    for name, file_name in files.items():
        by_file[file_name].append(name)
    return by_file


def _read_generation_shapes(model_path_or_name: str, files: dict[str, str]) -> dict[str, tuple[int, ...]]:
    """Every generation-tower tensor's shape, read from the safetensors headers (no tensor data)."""
    from safetensors import safe_open

    shapes: dict[str, tuple[int, ...]] = {}
    for file_name, tensor_names in _by_file(files).items():
        path = _resolve(model_path_or_name, file_name, required=True)
        with safe_open(path, framework="pt") as handle:
            for name in tensor_names:
                shapes[name] = tuple(handle.get_slice(name).get_shape())
    return shapes


@torch.no_grad()
def _copy_generation_tensors(
    model_path_or_name: str, files: dict[str, str], targets: dict[str, torch.nn.Parameter]
) -> None:
    """Copy each generation-tower tensor into its parameter, one tensor at a time, so no rank holds the whole
    tower's checkpoint tensors in memory beside the model."""
    from safetensors import safe_open

    for file_name, tensor_names in _by_file(files).items():
        path = _resolve(model_path_or_name, file_name, required=True)
        with safe_open(path, framework="pt") as handle:
            for name in tensor_names:
                targets[name].copy_(handle.get_tensor(name))


def _transformer_config(model_path_or_name: str) -> dict[str, Any]:
    """The checkpoint's ``transformer/config.json``: the tower's sizes are checked against it and the generation
    forward's constants are read from it, so a checkpoint without it is refused."""
    path = _resolve(model_path_or_name, _TRANSFORMER_CONFIG, required=False)
    if path is None:
        raise ValueError(
            f"{model_path_or_name!r} has no {_TRANSFORMER_CONFIG}: the cosmos3_generator loader reads the generation "
            "tower's forward constants (timestep_scale, the 3D rotary margin, base_fps) from it"
        )
    with open(path) as config_file:
        try:
            config = json.load(config_file)
        except ValueError as exc:
            raise ValueError(f"{_TRANSFORMER_CONFIG} of {model_path_or_name!r} is not JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{_TRANSFORMER_CONFIG} of {model_path_or_name!r} is not a JSON object")
    return config


def huggingface_context(ctx: LoaderContext) -> LoaderContext:
    """``ctx`` as the ``huggingface`` loader takes it: its spec names that loader and keeps only the ``loader_options``
    that loader declares.

    The options this loader alone has (``trainable_keys``) are left out, since ``HuggingfaceOptions`` refuses them; an
    option both loaders declare keeps its value. Every other ``ModelSpec`` field (dtype, attention, parallelism) and
    the parallel groups are unchanged.
    """
    from arctic_platform.model.loaders.huggingface import HuggingfaceOptions

    shared = {key: value for key, value in ctx.spec.loader_options.items() if key in HuggingfaceOptions.model_fields}
    spec = ctx.spec.model_copy(update={"loader": "huggingface", "loader_options": shared})
    return dataclasses.replace(ctx, spec=spec)


def build_reasoner(ctx: LoaderContext):
    """The Hugging Face Cosmos3 reasoner, built as the ``huggingface`` loader builds a vision-language model.

    When this Arctic Platform registers a media spec for ``cosmos3_omni``, the ``huggingface`` loader builds the
    reasoner itself and this calls it with the spec as that loader takes it (``huggingface_context``). Otherwise
    that loader would ask ``AutoModelForCausalLM``, which has no Cosmos3 class, so this takes the loader's
    vision-language route: ``AutoModelForImageTextToText`` with the same arguments, then the same media hooks and
    numerics.
    """
    from transformers import AutoModelForImageTextToText

    from arctic_platform.common.packing.media_spec import media_spec_for
    from arctic_platform.model.loaders.huggingface import HuggingfaceOptions
    from arctic_platform.model.loaders.huggingface import _attach_vlm_media_support
    from arctic_platform.model.loaders.huggingface import apply_loader_numerics

    if media_spec_for(COSMOS3_MODEL_TYPE) is not None:
        from arctic_platform.model.loaders.huggingface import load_huggingface

        return load_huggingface(huggingface_context(ctx)).model
    model = AutoModelForImageTextToText.from_pretrained(
        ctx.spec.model_path_or_name,
        attn_implementation=ctx.spec.attn_implementation,
        dtype=ctx.spec.dtype,
    )
    _attach_vlm_media_support(model)
    apply_loader_numerics(model, HuggingfaceOptions(), sequence_parallel=False)
    return model


@register_loader("cosmos3_generator", options=Cosmos3GeneratorOptions, validate_spec=_validate_spec)
def load_cosmos3_generator(ctx: LoaderContext) -> LoadedModel:
    from arctic_platform.generation.tower import GenerationTowerConfig
    from arctic_platform.generation.tower import attach_generation_tower
    from arctic_platform.generation.tower import generation_tensor_targets

    _validate_spec(ctx.spec)
    options = Cosmos3GeneratorOptions.model_validate(ctx.spec.loader_options)
    if ctx.hf_model_type != COSMOS3_MODEL_TYPE:
        raise ValueError(
            f"the cosmos3_generator loader needs a {COSMOS3_MODEL_TYPE} checkpoint; "
            f"{ctx.spec.model_path_or_name!r} has model_type {ctx.hf_model_type!r}"
        )
    path = str(ctx.spec.model_path_or_name)
    files = generation_checkpoint_files(path)
    shapes = _read_generation_shapes(path, files)
    transformer_config = _transformer_config(path)
    model = build_reasoner(ctx)
    config = GenerationTowerConfig.from_checkpoint(model.config.get_text_config(), shapes, transformer_config)
    attach_generation_tower(model, config)
    # Names and shapes are checked against the tower from the headers before any tensor is read.
    targets = generation_tensor_targets(model, shapes)
    _copy_generation_tensors(path, files, targets)
    if options.trainable_keys is not None:
        select_trainable(model, options.trainable_keys)
    return LoadedModel(model=model)
