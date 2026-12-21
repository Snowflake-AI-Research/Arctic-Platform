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

"""Shared model contract (draft v1.1) for first-party in-tree models and external model plugins.

Uses PEP 562 lazy attribute resolution so light-import callers (such as ``arctic_platform.model_plugin.manifest``)
never pull in ``torch``, ``transformers``, ``deepspeed``, or ``vllm`` on package import.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AdmissionError": ("arctic_platform.model_plugin.admission", "AdmissionError"),
    "JobRequest": ("arctic_platform.model_plugin.admission", "JobRequest"),
    "check_job_request": (
        "arctic_platform.model_plugin.admission",
        "check_job_request",
    ),
    "AttentionModule": ("arctic_platform.model_plugin.attention", "AttentionModule"),
    "segment_ids": ("arctic_platform.model_plugin.attention", "segment_ids"),
    "segment_of": ("arctic_platform.model_plugin.attention", "segment_of"),
    "varlen_causal_attention": (
        "arctic_platform.model_plugin.attention",
        "varlen_causal_attention",
    ),
    "build": ("arctic_platform.model_plugin.build", "build"),
    "init_buffers": ("arctic_platform.model_plugin.build", "init_buffers"),
    "materialize": ("arctic_platform.model_plugin.build", "materialize"),
    "initialize_deepspeed": (
        "arctic_platform.model_plugin.deepspeed_engine",
        "initialize_deepspeed",
    ),
    "ROUTER_REPLAY_FRESH": (
        "arctic_platform.model_plugin.experts",
        "ROUTER_REPLAY_FRESH",
    ),
    "ExpertLayer": ("arctic_platform.model_plugin.experts", "ExpertLayer"),
    "ExpertShard": ("arctic_platform.model_plugin.experts", "ExpertShard"),
    "StackedExpertLayer": (
        "arctic_platform.model_plugin.experts",
        "StackedExpertLayer",
    ),
    "expert_parallel": ("arctic_platform.model_plugin.experts", "expert_parallel"),
    "grouped_swiglu_experts": (
        "arctic_platform.model_plugin.experts",
        "grouped_swiglu_experts",
    ),
    "shard_experts": ("arctic_platform.model_plugin.experts", "shard_experts"),
    "compute_logits": ("arctic_platform.model_plugin.host", "compute_logits"),
    "token_logprobs": ("arctic_platform.model_plugin.host", "token_logprobs"),
    "CausalLM": ("arctic_platform.model_plugin.interfaces", "CausalLM"),
    "ComputesLogits": ("arctic_platform.model_plugin.interfaces", "ComputesLogits"),
    "InitializesBuffers": (
        "arctic_platform.model_plugin.interfaces",
        "InitializesBuffers",
    ),
    "LinearLogitTransform": (
        "arctic_platform.model_plugin.interfaces",
        "LinearLogitTransform",
    ),
    "RoutedModule": ("arctic_platform.model_plugin.interfaces", "RoutedModule"),
    "SequenceMixingModule": (
        "arctic_platform.model_plugin.interfaces",
        "SequenceMixingModule",
    ),
    "StackedMoEModule": ("arctic_platform.model_plugin.interfaces", "StackedMoEModule"),
    "VisionEncoder": ("arctic_platform.model_plugin.interfaces", "VisionEncoder"),
    "CONTRACT_VERSION": ("arctic_platform.model_plugin.manifest", "CONTRACT_VERSION"),
    "Capabilities": ("arctic_platform.model_plugin.manifest", "Capabilities"),
    "MediaManifestSpec": ("arctic_platform.model_plugin.manifest", "MediaManifestSpec"),
    "PluginManifest": ("arctic_platform.model_plugin.manifest", "PluginManifest"),
    "SamplerSpec": ("arctic_platform.model_plugin.manifest", "SamplerSpec"),
    "builtin_manifests": ("arctic_platform.model_plugin.manifest", "builtin_manifests"),
    "load_manifest": ("arctic_platform.model_plugin.manifest", "load_manifest"),
    "Marks": ("arctic_platform.model_plugin.marks", "Marks"),
    "cast_model": ("arctic_platform.model_plugin.marks", "cast_model"),
    "lora_target_modules": (
        "arctic_platform.model_plugin.marks",
        "lora_target_modules",
    ),
    "mark": ("arctic_platform.model_plugin.marks", "mark"),
    "optimizer_groups": ("arctic_platform.model_plugin.marks", "optimizer_groups"),
    "skip_weight_sync": ("arctic_platform.model_plugin.marks", "skip_weight_sync"),
    "AttentionMixer": ("arctic_platform.model_plugin.mixers", "AttentionMixer"),
    "HeadParallelMixer": ("arctic_platform.model_plugin.mixers", "HeadParallelMixer"),
    "Mixer": ("arctic_platform.model_plugin.mixers", "Mixer"),
    "FULL_SHARD": ("arctic_platform.model_plugin.parallel", "FULL_SHARD"),
    "FULL_WINDOW": ("arctic_platform.model_plugin.parallel", "FULL_WINDOW"),
    "HeadShard": ("arctic_platform.model_plugin.parallel", "HeadShard"),
    "SequenceWindow": ("arctic_platform.model_plugin.parallel", "SequenceWindow"),
    "combine_tokens": ("arctic_platform.model_plugin.parallel", "combine_tokens"),
    "gather_sequence": ("arctic_platform.model_plugin.parallel", "gather_sequence"),
    "gather_tokens": ("arctic_platform.model_plugin.parallel", "gather_tokens"),
    "head_parallel": ("arctic_platform.model_plugin.parallel", "head_parallel"),
    "head_parallel_attention": (
        "arctic_platform.model_plugin.parallel",
        "head_parallel_attention",
    ),
    "apply_lora": ("arctic_platform.model_plugin.peft", "apply_lora"),
    "iter_merged_hf_weights": (
        "arctic_platform.model_plugin.peft",
        "iter_merged_hf_weights",
    ),
    "previous_tokens": ("arctic_platform.model_plugin.parallel", "previous_tokens"),
    "save_lora_adapter": ("arctic_platform.model_plugin.peft", "save_lora_adapter"),
    "unwrap_contract_model": (
        "arctic_platform.model_plugin.peft",
        "unwrap_contract_model",
    ),
    "sequence_start": ("arctic_platform.model_plugin.parallel", "sequence_start"),
    "ENTRY_POINT_GROUP": ("arctic_platform.model_plugin.plugin", "ENTRY_POINT_GROUP"),
    "ModelPlugin": ("arctic_platform.model_plugin.plugin", "ModelPlugin"),
    "ParallelismInfo": ("arctic_platform.model_plugin.plugin", "ParallelismInfo"),
    "builtin_plugins": ("arctic_platform.model_plugin.plugin", "builtin_plugins"),
    "discover_plugins": ("arctic_platform.model_plugin.plugin", "discover_plugins"),
    "infer_parallelism": ("arctic_platform.model_plugin.plugin", "infer_parallelism"),
    "load_plugin": ("arctic_platform.model_plugin.plugin", "load_plugin"),
    "plugin_for_model_type": (
        "arctic_platform.model_plugin.plugin",
        "plugin_for_model_type",
    ),
    "register_builtin": ("arctic_platform.model_plugin.plugin", "register_builtin"),
    "resolve_plugin": ("arctic_platform.model_plugin.plugin", "resolve_plugin"),
    "apply_activation_checkpointing": (
        "arctic_platform.model_plugin.recompute",
        "apply_activation_checkpointing",
    ),
    "in_recompute": ("arctic_platform.model_plugin.recompute", "in_recompute"),
    "choose_experts": ("arctic_platform.model_plugin.routing", "choose_experts"),
    "SamplerLaunch": ("arctic_platform.model_plugin.sampler", "SamplerLaunch"),
    "sampler_launch": ("arctic_platform.model_plugin.sampler", "sampler_launch"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value
