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

"""The platform side of the contract: binding a plugin model's layers and running it packed and in parallel.

This is the reference host conformance runs against. The training service drives the same hooks in the same
order inside its DeepSpeed workers.
"""

from __future__ import annotations

import inspect
import os
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from arctic_platform.common.packing import IGNORE_INDEX
from arctic_platform.common.packing import cu_seqlens_from_position_ids
from arctic_platform.model_plugin.experts import EXPERT_PARALLEL_SIZE_ATTR
from arctic_platform.model_plugin.interfaces import ComputesLogits
from arctic_platform.model_plugin.interfaces import LinearLogitTransform
from arctic_platform.model_plugin.interfaces import RoutedModule
from arctic_platform.model_plugin.interfaces import SequenceMixingModule
from arctic_platform.model_plugin.marks import apply_marks
from arctic_platform.model_plugin.mixers import Mixer
from arctic_platform.model_plugin.parallel import group_size
from arctic_platform.model_plugin.parallel import shard_sequence
from arctic_platform.model_plugin.peft import unwrap_contract_model
from arctic_platform.model_plugin.plugin import ModelPlugin
from arctic_platform.model_plugin.plugin import ParallelismInfo
from arctic_platform.model_plugin.routing import ROUTING_TAPE_ATTR
from arctic_platform.model_plugin.routing import RoutingTape
from arctic_platform.model_plugin.routing import install_routing
from arctic_platform.model_plugin.weights import layer_index


@dataclass
class LayerBinding:
    """Which mixer runs each sequence-mixing module, and which modules are expert layers (path -> decoder layer)."""

    info: ParallelismInfo
    mixers: dict[str, tuple[str, Mixer]] = field(default_factory=dict)
    experts: dict[str, int] = field(default_factory=dict)


def _has_mix(module: nn.Module) -> bool:
    return isinstance(module, SequenceMixingModule) and callable(module.mix)


def _accepts_routed(module: RoutedModule) -> bool:
    """Whether ``module.route`` is a method taking ``routed``, which a runtime protocol check does not cover."""
    if not callable(module.route):
        return False
    parameters = inspect.signature(module.route).parameters.values()
    return any(p.name == "routed" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def bind_layers(model: nn.Module, plugin: ModelPlugin, info: ParallelismInfo) -> LayerBinding:
    """Bind every module that declares ``ap_layer_type`` to its layer type's mixer, and find the expert layers.

    The bound modules must match the config's ``layer_types`` and ``sublayers`` exactly, and the expert layers its
    ``moe_layers``: a layer the platform cannot account for fails here, before a job starts.
    """
    mixers = plugin.layer_mixers()
    sublayer_types = set(plugin.manifest.sublayer_types)
    unknown = (set(info.layer_types) - set(plugin.manifest.layer_types)) | (set(info.sublayers) - sublayer_types)
    if len(unknown) > 0:
        raise ValueError(f"config uses layer types the manifest does not declare: {sorted(unknown)}")
    binding = LayerBinding(info=info)
    for path, module in model.named_modules():
        layer_type = getattr(module, "ap_layer_type", None)
        if layer_type is None:
            continue
        mixer = mixers.get(layer_type)
        if mixer is None:
            raise ValueError(f"{path} declares layer type {layer_type!r}, which the manifest does not declare")
        if not _has_mix(module):
            raise ValueError(
                f"{path} declares layer type {layer_type!r} but has no mix(); see interfaces.SequenceMixingModule"
            )
        if not mixer.is_instance(module):
            raise ValueError(f"{path} declares layer type {layer_type!r} but its mixer does not accept it")
        binding.mixers[path] = (layer_type, mixer)
    bound = Counter(layer_type for layer_type, _ in binding.mixers.values())
    mixed = [layer_type for layer_type in info.layer_types if layer_type in mixers]  # "none" types have no module
    expected = Counter(mixed) + Counter(info.sublayers)
    if bound != expected:
        raise ValueError(f"model has sequence-mixing modules {dict(bound)} but its config declares {dict(expected)}")
    if plugin.expert_layer is not None:
        for path, module in model.named_modules():
            if not plugin.expert_layer.is_instance(module):
                continue
            if not isinstance(module, RoutedModule) or not _accepts_routed(module):
                raise ValueError(
                    f"{type(module).__name__} has no route(tokens, routed=None); MoE modules must route through it"
                    " so the platform can replay and recompute routing (see interfaces.RoutedModule)"
                )
            binding.experts[path] = layer_index(f"{path}.")
            if binding.experts[path] < 0:
                raise ValueError(f"expert layer {path} is not inside a decoder layer model.layers.<i>")
    if sorted(binding.experts.values()) != sorted(info.moe_layers):
        raise ValueError(
            f"model has expert layers in decoder layers {sorted(binding.experts.values())} but its config declares"
            f" {list(info.moe_layers)}"
        )
    return binding


def prepare_model(
    model: nn.Module,
    plugin: ModelPlugin,
    config: Any,
    *,
    sp_group=None,
    ep_group=None,
    ep_group_name: str | None = None,
    ep_comm_backend: str | None = None,
) -> LayerBinding:
    """Bind the model's layers, install platform routing on its expert layers, and apply the requested sequence and
    expert parallelism. Call it on every model the platform runs, with or without parallelism.

    Expert parameters are tagged for DeepSpeed's expert-data-parallel gradient reduction under ``ep_group_name``,
    by default ``ep_size_<ep>``, the name DeepSpeed registers an expert-parallel degree under. Run the model under
    DeepSpeed with :func:`~arctic_platform.model_plugin.deepspeed_engine.initialize_deepspeed`.
    """
    info = plugin.resolve_parallelism(config)
    binding = bind_layers(model, plugin, info)
    modules = dict(model.named_modules())
    tape = getattr(model, ROUTING_TAPE_ATTR, None) or RoutingTape()
    setattr(model, ROUTING_TAPE_ATTR, tape)
    for path, index in binding.experts.items():
        install_routing(modules[path], index, tape)

    sp_size = group_size(sp_group)
    if sp_size > 1:
        if not plugin.manifest.capabilities.sequence_parallel:
            raise ValueError(f"{plugin.manifest.name} does not declare sequence_parallel")
        for mixer in {id(mixer): mixer for _, mixer in binding.mixers.values()}.values():
            mixer.validate_sp(info, sp_size)
        for path, (_, mixer) in binding.mixers.items():
            mixer.apply_sequence_parallel(modules[path], sp_group)

    ep_size = group_size(ep_group)
    if ep_size > 1:
        expert_layer = plugin.expert_layer
        if expert_layer is None or not plugin.manifest.capabilities.expert_parallel:
            raise ValueError(f"{plugin.manifest.name} does not declare expert_parallel")
        # DeepSpeed's registry key for an expert-parallel degree (arctic_platform.model.parallel.groups.ep_group_name,
        # not imported so this module stays free of DeepSpeed).
        ep_group_name = ep_group_name or f"ep_size_{ep_size}"
        for path in binding.experts:
            module = modules[path]
            num_experts = expert_layer.num_experts(module)
            names = list(expert_layer.expert_parameters(module))
            if ep_comm_backend is not None and hasattr(expert_layer, "dispatch"):
                prev_dispatch = expert_layer.dispatch
                expert_layer.dispatch = ep_comm_backend  # type: ignore[misc]
                try:
                    expert_layer.apply_expert_parallel(module, ep_group)
                finally:
                    expert_layer.dispatch = prev_dispatch  # type: ignore[misc]
            else:
                expert_layer.apply_expert_parallel(module, ep_group)
            for name, param in expert_layer.expert_parameters(module).items():
                if name not in names or param.shape[0] * ep_size != num_experts:
                    raise ValueError(
                        f"{path}.{name}: expected {num_experts // ep_size} local experts after sharding, "
                        f"got shape {tuple(param.shape)}"
                    )
                # DeepSpeed reduces these over the expert-data-parallel group instead of the whole world.
                setattr(param, "allreduce", False)
                setattr(param, "group_name", ep_group_name)
                setattr(param, EXPERT_PARALLEL_SIZE_ATTR, ep_size)
    apply_marks(model)  # after expert sharding, which replaces the expert parameters
    return binding


def pack_sequences(sequences: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """``input_ids`` and ``position_ids``, each ``[1, total]`` on the sequences' device, with positions restarting at
    0 for every row."""
    input_ids = torch.cat(sequences).unsqueeze(0)
    position_ids = torch.cat([torch.arange(len(sequence), device=sequence.device) for sequence in sequences])
    position_ids = position_ids.unsqueeze(0)
    return input_ids, position_ids


def forward(
    model: nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    sp_group=None,
    routed_experts: dict[int, torch.Tensor] | None = None,
    return_routing: bool = False,
    inputs_embeds: torch.Tensor | None = None,
):
    """Run a packed ``[1, T]`` batch, passing each rank its sequence shard and the full sequence's boundaries.

    ``routed_experts`` maps a decoder layer to the sampler's ``[T, top_k]`` expert ids, replayed by that layer's
    router (``ROUTER_REPLAY_FRESH`` entries route freshly). Returns the model's final hidden states
    ``[1, T_local, D]``, and with ``return_routing`` also the ``[T_local, top_k]`` experts each expert layer chose;
    turn hidden states into log-probabilities with :func:`token_logprobs`, or into logits with :func:`compute_logits`.
    """
    tape = getattr(unwrap_contract_model(model), ROUTING_TAPE_ATTR, None)
    if tape is None and (routed_experts is not None or return_routing):
        raise ValueError("routing replay and readout need a model prepared with prepare_model")
    cu_seqlens = cu_seqlens_from_position_ids(position_ids)
    if tape is not None:
        tape.replay = {layer: shard_sequence(ids, sp_group, dim=0) for layer, ids in (routed_experts or {}).items()}
        tape.readout = {}
    try:
        extra = {"inputs_embeds": shard_sequence(inputs_embeds, sp_group)} if inputs_embeds is not None else {}
        hidden = model(
            shard_sequence(input_ids, sp_group),
            shard_sequence(position_ids, sp_group),
            cu_seqlens=cu_seqlens,
            **extra,
        )
        routing = tape.readout if tape is not None else None
    finally:
        if tape is not None:
            tape.replay, tape.readout = {}, None
    return (hidden, routing) if return_routing else hidden


def next_token_labels(input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """The token each position predicts, with ``IGNORE_INDEX`` at the last token of every packed row."""
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[:, :-1] = input_ids[:, 1:]
    row_end = torch.zeros_like(input_ids, dtype=torch.bool)
    row_end[:, :-1] = position_ids[:, 1:] == 0
    row_end[:, -1] = True
    return labels.masked_fill(row_end, IGNORE_INDEX)


# Tokens per chunk when turning hidden states into log-probabilities: the full logits of a 256K-token row over a
# 152K vocabulary would take ~159 GB in fp32.
DEFAULT_LOGPROB_CHUNK = 4096


def compute_logits(model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Logits of ``hidden`` ``[..., D]``: the model's ``compute_logits`` if it is :class:`ComputesLogits` (output
    scaling, logit softcapping), else ``lm_head(hidden)``."""
    base = unwrap_contract_model(model)
    if isinstance(base, ComputesLogits):
        return base.compute_logits(hidden)
    return base.lm_head(hidden)  # type: ignore[operator]


def _chunk_logprobs(
    model: nn.Module,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    temperature: torch.Tensor | None = None,
) -> torch.Tensor:
    valid = labels != IGNORE_INDEX
    logits = compute_logits(model, hidden).float()
    if temperature is not None:
        logits = logits / temperature.to(device=logits.device, dtype=torch.float32)
    picked = torch.log_softmax(logits, dim=-1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return picked * valid


DEFAULT_VOCAB_CHUNK = 32768


def _can_use_vocab_tiled_lm_head(model: nn.Module, hidden: torch.Tensor) -> tuple[bool, float, float | None]:
    """Whether ``model`` can dispatch ``token_logprobs`` to vocab-tiled ``chunked_lm_head_logprobs`` on CUDA."""
    if os.environ.get("AP_PLUGIN_EAGER_LOGPROBS", "0") == "1" or not hidden.is_cuda:
        return False, 1.0, None
    base = unwrap_contract_model(model)
    lm_head = getattr(base, "lm_head", None)
    if not isinstance(lm_head, nn.Linear) or lm_head.bias is not None:
        return False, 1.0, None
    # Under ZeRO-3, lm_head.weight is partitioned and gathered via nn.Linear forward hooks inside _chunk_logprobs.
    if hasattr(lm_head.weight, "ds_id"):
        return False, 1.0, None
    if isinstance(base, LinearLogitTransform):
        return True, float(base.ap_logit_scale), base.ap_logit_softcap
    if not isinstance(base, ComputesLogits):
        return True, 1.0, None
    return False, 1.0, None


def token_logprobs(
    model: nn.Module,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_LOGPROB_CHUNK,
    vocab_chunk_size: int = DEFAULT_VOCAB_CHUNK,
    temperature: float | torch.Tensor | None = None,
    fp32_lm_head: bool = False,
) -> torch.Tensor:
    """Per-token log-probabilities ``[B, T]`` of ``labels`` from hidden states ``[B, T, D]``; zero where a label is
    ``IGNORE_INDEX``.

    On CUDA, models implementing :class:`LinearLogitTransform` (or using a plain linear ``lm_head``) without ZeRO-3
    partitioning dispatch to vocab-tiled streaming log-sum-exp (``chunked_lm_head_logprobs``), never materializing a
    ``[chunk_size, vocab_size]`` logits tensor. Otherwise logits are computed ``chunk_size`` tokens at a time via
    ``compute_logits`` and recomputed in backward.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    use_tiled, logit_scale, logit_softcap = _can_use_vocab_tiled_lm_head(model, hidden)
    if use_tiled:
        from arctic_platform.model.implementations.gpu.lm_head import chunked_lm_head_logprobs

        scaled_hidden = hidden * logit_scale if logit_scale != 1.0 else hidden
        lm_head = getattr(unwrap_contract_model(model), "lm_head")
        lps = chunked_lm_head_logprobs(
            scaled_hidden,
            lm_head.weight,
            labels,
            temperature=temperature,
            token_chunk_size=chunk_size,
            vocab_chunk_size=min(vocab_chunk_size, int(lm_head.weight.shape[0])),
            fp32_lm_head=fp32_lm_head,
            softcap=logit_softcap,
        )
        return lps * (labels != IGNORE_INDEX)
    temp_tensor: torch.Tensor | None = None
    if temperature is not None:
        if isinstance(temperature, torch.Tensor):
            temp_tensor = temperature.to(device=hidden.device, dtype=torch.float32)
            if temp_tensor.ndim == 2:
                temp_tensor = temp_tensor.unsqueeze(-1)
        elif float(temperature) != 1.0:
            temp_tensor = torch.tensor(float(temperature), device=hidden.device, dtype=torch.float32)
    if hidden.shape[1] <= chunk_size:
        return _chunk_logprobs(model, hidden, labels, temp_tensor)
    # One split, so backward assembles the hidden-state gradient once instead of zero-filling it per chunk.
    h_chunks = hidden.split(chunk_size, dim=1)
    y_chunks = labels.split(chunk_size, dim=1)
    if temp_tensor is not None and temp_tensor.ndim == 3 and temp_tensor.shape[1] == hidden.shape[1]:
        t_chunks: list[torch.Tensor | None] = list(temp_tensor.split(chunk_size, dim=1))
    else:
        t_chunks = [temp_tensor] * len(h_chunks)
    return torch.cat(
        [
            checkpoint(_chunk_logprobs, model, h, y, t, use_reentrant=False)
            for h, y, t in zip(h_chunks, y_chunks, t_chunks)
        ],
        dim=1,
    )
