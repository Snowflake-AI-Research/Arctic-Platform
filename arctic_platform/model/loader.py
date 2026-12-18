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
"""Loaders: how a base module is built and its weights materialized."""

from __future__ import annotations

import functools
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Mapping

import torch
import torch.nn as nn

from arctic_platform.model.config import ModelSpec

if TYPE_CHECKING:
    from pydantic import BaseModel
    from transformers import PretrainedConfig


@dataclass(frozen=True)
class ModelParallelismMetadata:
    """Model dimensions that constrain sequence/head parallel exchanges."""

    num_attention_heads: int
    num_key_value_heads: int | None
    has_linear_attention: bool
    linear_num_key_heads: int | None
    linear_num_value_heads: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelParallelismMetadata:
        return cls(
            num_attention_heads=int(value["num_attention_heads"]),
            num_key_value_heads=(
                int(value["num_key_value_heads"]) if value.get("num_key_value_heads") is not None else None
            ),
            has_linear_attention=bool(value.get("has_linear_attention", False)),
            linear_num_key_heads=(
                int(value["linear_num_key_heads"]) if value.get("linear_num_key_heads") is not None else None
            ),
            linear_num_value_heads=(
                int(value["linear_num_value_heads"]) if value.get("linear_num_value_heads") is not None else None
            ),
        )


def model_parallelism_metadata_from_config(
    config: Mapping[str, Any],
    *,
    source: str = "model config",
) -> ModelParallelismMetadata:
    """Extract parallelism-relevant dimensions from a text or composite model config."""
    text_config = config.get("text_config")
    if not isinstance(text_config, Mapping):
        text_config = config

    linear_attn_config = text_config.get("linear_attn_config")
    linear_num_heads = text_config.get("linear_num_heads")
    if linear_num_heads is None and text_config is not config:
        linear_num_heads = config.get("linear_num_heads")
    linear_head_fallback = linear_num_heads
    if isinstance(linear_attn_config, Mapping) and linear_attn_config.get("num_heads") is not None:
        linear_head_fallback = linear_attn_config["num_heads"]

    def positive_int(
        name: str,
        *,
        required: bool,
        fallback: Any = None,
    ) -> int | None:
        value = text_config.get(name)
        if value is None and text_config is not config:
            value = config.get(name)
        if value is None:
            value = fallback
        if value is None and not required:
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            requirement = "a positive integer" if required else "a positive integer when set"
            raise ValueError(f"{name} must be {requirement} in {source}; got {value!r}")
        return value

    layer_types = text_config.get("layer_types", config.get("layer_types", ()))
    if layer_types is None:
        layer_types = ()
    if not isinstance(layer_types, (list, tuple)):
        raise ValueError(f"layer_types must be a list in {source}; got {layer_types!r}")
    has_linear_attention = (
        "linear_attention" in layer_types
        or "linear_num_key_heads" in text_config
        or "linear_num_value_heads" in text_config
        or linear_num_heads is not None
    )
    num_attention_heads = positive_int("num_attention_heads", required=True)
    assert num_attention_heads is not None

    return ModelParallelismMetadata(
        num_attention_heads=num_attention_heads,
        num_key_value_heads=positive_int("num_key_value_heads", required=False),
        has_linear_attention=has_linear_attention,
        linear_num_key_heads=positive_int(
            "linear_num_key_heads",
            required=has_linear_attention,
            fallback=linear_head_fallback,
        ),
        linear_num_value_heads=positive_int(
            "linear_num_value_heads",
            required=has_linear_attention,
            fallback=linear_head_fallback,
        ),
    )


def canonical_parameter_name(name: str) -> str:
    """Remove activation-checkpoint wrapper segments from a parameter name."""
    return ".".join(segment for segment in name.split(".") if segment != "_checkpoint_wrapped_module")


def _float8_dtypes() -> frozenset[torch.dtype]:
    return frozenset(
        dtype
        for name in dir(torch)
        if name.startswith("float8_") and isinstance((dtype := getattr(torch, name)), torch.dtype)
    )


def freeze_fp8_weights_and_scales(model: nn.Module) -> int:
    """Freeze FP8 storage and inverse-scale parameters after model transformations."""
    float8_dtypes = _float8_dtypes()
    frozen = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (parameter.dtype in float8_dtypes or name.endswith("_scale_inv")):
            parameter.requires_grad_(False)
            frozen += 1
    return frozen


FROZEN_ROUTER_ATTR = "_arctic_frozen_moe_router"


def freeze_moe_router(model: nn.Module) -> int:
    """Freeze the router of every MoE block, so training leaves routing as the checkpoint has it.

    An MoE block is a module with an ``experts`` submodule. Its router is its ``router`` submodule (the custom
    implementations, and Hugging Face models such as GPT-OSS) or else its ``gate`` submodule (Hugging Face models
    such as Qwen3.5-MoE, and Inkling). Every parameter of the router is frozen, including any adapter PEFT added to
    it. Other gates in the block, such as Qwen3.5-MoE's ``shared_expert_gate``, keep training. Each frozen router is
    marked with ``FROZEN_ROUTER_ATTR``, so the expert-bias update can refuse to change its expert choice. Returns the
    number of parameters frozen; raises when the model has no MoE block or a block whose router this cannot find.
    """
    routers = 0
    seen: set[int] = set()
    for name, module in model.named_modules():
        if not isinstance(getattr(module, "experts", None), nn.Module):
            continue
        router = getattr(module, "router", None)
        if not isinstance(router, nn.Module):
            router = getattr(module, "gate", None)
        if not isinstance(router, nn.Module):
            raise ValueError(f"moe.freeze_router: MoE block {name!r} has no router or gate submodule to freeze")
        routers += 1
        setattr(router, FROZEN_ROUTER_ATTR, True)
        for parameter in router.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                parameter.requires_grad_(False)
    if routers == 0:
        raise ValueError("moe.freeze_router: the model has no MoE router to freeze; is it a MoE model?")
    return len(seen)


@functools.lru_cache(maxsize=None)
def _load_hf_config(model_path_or_name: str) -> PretrainedConfig | None:
    """Load the HuggingFace config, or None when no config file exists.

    An unrecognized ``model_type`` still returns the raw config so a family matcher
    can select a loader. A config file that cannot be parsed raises. Treating that
    as a missing model would select the default loader with an empty model type.
    """
    from transformers import AutoConfig
    from transformers import PretrainedConfig

    try:
        return AutoConfig.from_pretrained(model_path_or_name)
    except ValueError:
        config, _ = PretrainedConfig.get_config_dict(model_path_or_name)
        if not isinstance(config, dict) or not config.get("model_type"):
            return None
        return PretrainedConfig.from_dict(config)
    except OSError:
        from pathlib import Path

        if Path(model_path_or_name, "config.json").is_file():
            raise
        return None


def _model_type(config: Any) -> str:
    if isinstance(config, dict):
        return str(config.get("model_type") or "")
    return str(getattr(config, "model_type", "") or "")


def model_type_family(model_type: str) -> str:
    """Normalize a standalone text model type to its family name."""
    return model_type.removesuffix("_text")


@dataclass
class LoaderContext:
    """Everything a loader needs to build a model."""

    spec: ModelSpec
    parallel_groups: Any | None = None

    @property
    def hf_config(self) -> PretrainedConfig | None:
        """The model's HuggingFace config, or None if the name/path isn't an HF model. Parsed once."""
        return _load_hf_config(self.spec.model_path_or_name)

    @property
    def hf_model_type(self) -> str:
        return _model_type(self.hf_config)

    @property
    def hf_text_model_type(self) -> str:
        config = self.hf_config
        text_config = config.get("text_config") if isinstance(config, dict) else getattr(config, "text_config", None)
        return _model_type(text_config)

    @property
    def hf_model_family(self) -> str:
        """The nested text family, or the root family for a standalone config."""
        return model_type_family(self.hf_text_model_type or self.hf_model_type)


@dataclass
class LoadedModel:
    """A built model and the patches already applied to it."""

    model: nn.Module
    applied_patches: frozenset[str] = field(default_factory=frozenset)


Loader = Callable[[LoaderContext], LoadedModel]
Matcher = Callable[[LoaderContext], bool]
SpecValidator = Callable[[ModelSpec], None]
# ``(spec, *, world_size, rank, local_rank) -> converted-weight cache dir | None``
WeightPreparer = Callable[..., Path | None]


@dataclass
class _LoaderEntry:
    fn: Loader
    matches: Matcher | None
    options: type[BaseModel] | None = None
    validate_spec: SpecValidator | None = None
    prepare_weights: WeightPreparer | None = None


_LOADERS: dict[str, _LoaderEntry] = {}
_DEFAULT_LOADER: str | None = None


def register_loader(
    name: str,
    matches: Matcher | None = None,
    default: bool = False,
    options: type[BaseModel] | None = None,
    validate_spec: SpecValidator | None = None,
    prepare_weights: WeightPreparer | None = None,
) -> Callable[[Loader], Loader]:
    """Register a loader by name.

    Optionally give it a ``matches`` predicate, mark it the ``default``, or attach an
    ``options`` pydantic model used to validate ``ModelSpec.loader_options``.
    ``prepare_weights`` converts the checkpoint into the loader's cache without a process group; see
    ``prepare_model_weights``.
    """

    def decorator(fn: Loader) -> Loader:
        global _DEFAULT_LOADER
        assert name not in _LOADERS, f"loader {name!r} already registered"
        if default:
            assert _DEFAULT_LOADER is None, f"default loader already registered: {_DEFAULT_LOADER!r}"
            _DEFAULT_LOADER = name
        _LOADERS[name] = _LoaderEntry(
            fn=fn,
            matches=matches,
            options=options,
            validate_spec=validate_spec,
            prepare_weights=prepare_weights,
        )
        return fn

    return decorator


def is_registered_loader(name: str) -> bool:
    return name in _LOADERS


def get_loader_options_model(name: str) -> type[BaseModel] | None:
    """Return the pydantic options model registered for a loader, if any."""
    return _LOADERS[name].options


def validate_loader_spec(name: str, spec: ModelSpec) -> None:
    if len(spec.text_config_overrides) > 0 and name != "huggingface":
        raise ValueError(f"{name} loader does not support text_config_overrides")
    validator = _LOADERS[name].validate_spec
    if validator is not None:
        validator(spec)


def resolve_loader_name(spec: ModelSpec) -> str:
    """Resolve which loader a spec should use: single matching predicate, else the default."""
    ctx = LoaderContext(spec=spec)
    matched = [name for name, entry in _LOADERS.items() if entry.matches is not None and entry.matches(ctx)]
    assert len(matched) <= 1, f"multiple loaders match: {matched}; set spec.loader to disambiguate"
    if len(matched) == 1:
        return matched[0]

    assert _DEFAULT_LOADER is not None, "no default loader registered"
    return _DEFAULT_LOADER


def prepare_model_weights(spec: ModelSpec, *, world_size: int, rank: int, local_rank: int) -> Path | None:
    """Fill the converted-weight cache ``build_model(spec)`` will load from, on this node, without a process group.

    ``world_size`` is the training job's process count; ``rank`` and ``local_rank`` name the process the cache
    writer is chosen by (rank 0 for a shared cache, local rank 0 for a node-local one). Returns the cache path, or
    None when the spec's loader converts nothing.
    """
    name = spec.loader
    assert name is not None, "spec.loader must be resolved before prepare_model_weights"
    prepare = _LOADERS[name].prepare_weights
    if prepare is None:
        return None
    return prepare(spec, world_size=world_size, rank=rank, local_rank=local_rank)


def select_loader(ctx: LoaderContext) -> Loader:
    """Return the loader for a spec whose ``loader`` has already been resolved."""
    name = ctx.spec.loader
    assert name is not None, "spec.loader must be resolved before select_loader"
    return _LOADERS[name].fn
