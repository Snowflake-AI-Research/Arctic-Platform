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

"""The plugin object a model package exports, and how the platform finds it."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from importlib.metadata import entry_points
from typing import Any

import torch
from pydantic import BaseModel
from torch import nn

from arctic_platform.model_plugin.experts import ExpertLayer
from arctic_platform.model_plugin.manifest import NO_MIXER
from arctic_platform.model_plugin.manifest import PLATFORM_ATTENTION
from arctic_platform.model_plugin.manifest import PluginManifest
from arctic_platform.model_plugin.mixers import AttentionMixer
from arctic_platform.model_plugin.mixers import Mixer

ENTRY_POINT_GROUP = "arctic_platform.model_plugins"

LayerConverter = Callable[[dict[str, torch.Tensor], int, Any], dict[str, torch.Tensor]]
ReferenceForward = Callable[[nn.Module, torch.Tensor], torch.Tensor]
# validate(request, config, options) -> the reasons this job cannot run; ``request`` is an admission.JobRequest.
Validator = Callable[[Any, Any, Any], Iterable[str]]


@dataclass(frozen=True)
class ParallelismInfo:
    """What the platform needs to know about one model config to plan and validate parallelism.

    ``layer_types`` has one entry per decoder layer, in order. ``sublayers`` counts the sequence-mixing modules
    inside layers, such as a short convolution on attention values, by sub-layer type. ``heads`` maps a layer or
    sub-layer type to the head count of every tensor its core exchanges under head-parallel sequence parallelism
    (attention: query and key/value heads). ``moe_layers`` lists the decoder layers with an expert block, each with
    ``num_experts`` routed experts and ``top_k`` experts per token.
    """

    layer_types: tuple[str, ...]
    sublayers: Mapping[str, int] = field(default_factory=dict)
    heads: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    moe_layers: tuple[int, ...] = ()
    num_experts: int = 0
    top_k: int = 0

    @property
    def num_layers(self) -> int:
        return len(self.layer_types)


@dataclass(frozen=True)
class ModelPlugin:
    """Everything a model package hands the platform. Export one instance and name it in the package's entry point.

    ``build_model(config, options)`` returns the trainer model, an ``nn.Module`` that is a
    :class:`~arctic_platform.model_plugin.interfaces.CausalLM`: it keeps ``config`` as ``model.config``, names decoder
    layer ``i``'s state ``model.layers.<i>.*``, and its forward ``model(input_ids, position_ids, *, cu_seqlens)``
    returns the final hidden states. :mod:`~arctic_platform.model_plugin.interfaces` lists every hook the platform
    calls on the model's modules.
    ``convert_layer_to_hf(state, layer_idx, config)`` / ``convert_layer_to_prime`` translate one decoder layer
    between the trainer's tensors and the Hugging Face checkpoint's; leave them unset when the two already match.
    ``reference_forward(model, input_ids)`` is a slow, independent implementation of one unpacked sequence that
    conformance compares the model against.

    ``options`` is the pydantic model of the job-time options the plugin accepts, such as a kernel choice; options
    never change the checkpoint. ``build_model`` receives the parsed options, or ``None`` when the plugin declares
    none.
    ``validate(request, config, options)`` returns the reasons a job cannot run, for constraints the manifest cannot
    express (for example, an option that rules out sequence parallelism); admission reports them with its own.
    ``passthrough(config)`` returns pass-through patterns that depend on the config, added to the manifest's.
    """

    manifest: PluginManifest
    config_class: Any
    build_model: Callable[[Any, Any], nn.Module]
    parallelism: Callable[[Any], ParallelismInfo] | None = None
    mixers: Mapping[str, Mixer] = field(default_factory=dict)
    expert_layer: ExpertLayer | None = None
    convert_layer_to_hf: LayerConverter | None = None
    convert_layer_to_prime: LayerConverter | None = None
    reference_forward: ReferenceForward | None = None
    register: Callable[[], None] | None = None
    options: type[BaseModel] | None = None
    validate: Validator | None = None
    passthrough: Callable[[Any], Iterable[str]] | None = None

    def resolve_parallelism(self, config: Any, options: Any = None) -> ParallelismInfo:
        """Return ``ParallelismInfo`` via explicit ``self.parallelism(config)`` or auto-inferred from a meta build."""
        if self.parallelism is not None:
            return self.parallelism(config)
        return infer_parallelism(self, config, options)

    def is_passthrough(self, name: str, config: Any) -> bool:
        """Whether checkpoint tensor ``name`` is passed through: the manifest's patterns, plus any this plugin
        derives from ``config`` (for example MTP layers stored after the last decoder layer).
        """
        derived = self.passthrough(config) if self.passthrough is not None else ()
        return self.manifest.checkpoint.is_passthrough(name) or any(re.match(pattern, name) for pattern in derived)

    def parse_options(self, options: Mapping[str, Any] | None = None) -> BaseModel | None:
        """A job's options as the plugin's options model. Unknown options are refused even if the options model would
        ignore them."""
        options = dict(options or {})
        if self.options is None:
            if len(options) > 0:
                raise ValueError(f"{self.manifest.name} takes no options, got {sorted(options)}")
            return None
        unknown = set(options) - set(self.options.model_fields)
        if len(unknown) > 0:
            raise ValueError(f"{self.manifest.name} has no options {sorted(unknown)}")
        return self.options.model_validate(options)

    def layer_mixers(self) -> dict[str, Mixer]:
        """The mixer for every layer and sub-layer type in the manifest: the platform's for attention, the plugin's
        otherwise."""
        resolved: dict[str, Mixer] = {}
        for layer_type, source in (self.manifest.layer_types | self.manifest.sublayer_types).items():
            if source == NO_MIXER:
                continue
            if source == PLATFORM_ATTENTION:
                resolved[layer_type] = AttentionMixer(layer_type)
                continue
            mixer = self.mixers.get(layer_type)
            if mixer is None:
                raise ValueError(f"manifest layer type {layer_type!r} is 'plugin' but the plugin has no mixer for it")
            if mixer.layer_type != layer_type:
                raise ValueError(f"mixer for {layer_type!r} reports layer_type {mixer.layer_type!r}")
            resolved[layer_type] = mixer
        extra = set(self.mixers) - set(resolved)
        if len(extra) > 0:
            raise ValueError(f"plugin supplies mixers for layer types missing from its manifest: {sorted(extra)}")
        return resolved


def infer_parallelism(plugin: ModelPlugin, config: Any, options: Any = None) -> ParallelismInfo:
    """Auto-infer ``ParallelismInfo`` by building the model on ``meta`` (zero memory) and inspecting its hooks."""
    from collections import Counter

    from arctic_platform.model_plugin.attention import AttentionModule
    from arctic_platform.model_plugin.interfaces import StackedMoEModule

    parsed = plugin.parse_options(options)
    with torch.device("meta"):
        model = plugin.build_model(config, parsed)

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError(
            f"{plugin.manifest.name}: cannot infer ParallelismInfo without model.model.layers; supply parallelism="
        )
    sublayer_types = set(plugin.manifest.sublayer_types)
    no_mixer_types = [k for k, v in plugin.manifest.layer_types.items() if v == NO_MIXER]
    layer_types: list[str] = []
    sublayers: Counter[str] = Counter()
    heads: dict[str, tuple[int, ...]] = {}
    moe_layers: list[int] = []
    num_experts = 0
    top_k = 0

    for idx, layer in enumerate(layers):
        found_layer_type: str | None = None
        for mod in layer.modules():
            lt = getattr(mod, "ap_layer_type", None)
            if lt is not None:
                if lt in sublayer_types:
                    sublayers[lt] += 1
                else:
                    found_layer_type = lt
                if isinstance(mod, AttentionModule):
                    heads[lt] = (int(mod.num_heads), int(mod.num_kv_heads))
            if plugin.expert_layer is not None and plugin.expert_layer.is_instance(mod):
                moe_layers.append(idx)
                num_experts = int(plugin.expert_layer.num_experts(mod))
                top_k = int(getattr(mod, "top_k", 0) or getattr(config, "num_experts_per_tok", 0))
            elif plugin.expert_layer is None and isinstance(mod, StackedMoEModule):
                moe_layers.append(idx)
                num_experts = int(mod.num_experts)
                top_k = int(getattr(mod, "top_k", 0) or getattr(config, "num_experts_per_tok", 0))
        if found_layer_type is None:
            if len(no_mixer_types) == 1:
                found_layer_type = no_mixer_types[0]
            else:
                raise ValueError(
                    f"{plugin.manifest.name}: layer {idx} has no ap_layer_type module; supply parallelism="
                )
        layer_types.append(found_layer_type)

    return ParallelismInfo(
        layer_types=tuple(layer_types),
        sublayers=dict(sublayers),
        heads=heads,
        moe_layers=tuple(moe_layers),
        num_experts=num_experts,
        top_k=top_k,
    )


def load_plugin(target: str) -> ModelPlugin:
    """Import ``'module:attribute'`` and check it is a plugin written against a supported contract."""
    module_name, _, attribute = target.partition(":")
    if len(attribute) == 0:
        raise ValueError(f"plugin target must be 'module:attribute', got {target!r}")
    plugin = getattr(importlib.import_module(module_name), attribute)
    if not isinstance(plugin, ModelPlugin):
        raise TypeError(f"{target} is a {type(plugin).__name__}, not a ModelPlugin")
    plugin.manifest.check_contract()
    plugin.layer_mixers()
    if plugin.register is not None:
        plugin.register()
    return plugin


_BUILTIN_PLUGINS: dict[str, ModelPlugin] = {}
_BUILTINS_LOADED = False


def register_builtin(plugin: ModelPlugin) -> ModelPlugin:
    """Register a first-party in-tree model written against the shared contract (``builtin/<family>``)."""
    if not plugin.manifest.is_builtin:
        raise ValueError(f"register_builtin requires a builtin/<family> manifest name, got {plugin.manifest.name!r}")
    plugin.manifest.check_contract()
    plugin.layer_mixers()
    if plugin.register is not None:
        plugin.register()
    existing = _BUILTIN_PLUGINS.get(plugin.manifest.name)
    if existing is not None and existing is not plugin:
        raise ValueError(f"two builtin models are named {plugin.manifest.name}")
    _BUILTIN_PLUGINS[plugin.manifest.name] = plugin
    return plugin


def _ensure_builtins_loaded() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    try:
        importlib.import_module("arctic_platform.model.implementations.builtin_contracts")
    except ModuleNotFoundError as error:
        if error.name != "arctic_platform.model.implementations.builtin_contracts":
            raise


def builtin_plugins() -> dict[str, ModelPlugin]:
    """Every first-party in-tree model registered on the shared contract, keyed by manifest name."""
    _ensure_builtins_loaded()
    return dict(_BUILTIN_PLUGINS)


def discover_plugins(*, include_builtin: bool = False) -> dict[str, ModelPlugin]:
    """Installed entry-point plugins, plus in-tree builtin contract models when ``include_builtin=True``."""
    plugins: dict[str, ModelPlugin] = builtin_plugins() if include_builtin else {}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        plugin = load_plugin(entry.value)
        if plugin.manifest.name in plugins:
            raise ValueError(f"two installed plugins are named {plugin.manifest.name}")
        plugins[plugin.manifest.name] = plugin
    return plugins


def plugin_for_model_type(model_type: str, plugins: Mapping[str, ModelPlugin]) -> ModelPlugin:
    matches = [plugin for plugin in plugins.values() if model_type in plugin.manifest.hf_model_types]
    if len(matches) != 1:
        names = sorted(plugin.manifest.name for plugin in matches)
        raise ValueError(f"model_type {model_type!r} must match exactly one plugin, matched {names}")
    return matches[0]


def resolve_plugin(model_type: str, *, include_builtin: bool = True) -> ModelPlugin | None:
    """Resolve the single registered 1P builtin or 3P plugin serving ``model_type``, or ``None`` if unregistered."""
    if not model_type:
        return None
    plugins = discover_plugins(include_builtin=include_builtin)
    matches = [plugin for plugin in plugins.values() if model_type in plugin.manifest.hf_model_types]
    if len(matches) == 0:
        return None
    if len(matches) > 1:
        names = sorted(plugin.manifest.name for plugin in matches)
        raise ValueError(f"model_type {model_type!r} matches multiple contract models: {names}")
    return matches[0]
