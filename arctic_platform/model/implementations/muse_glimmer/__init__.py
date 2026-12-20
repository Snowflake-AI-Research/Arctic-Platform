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

"""First-party Muse Glimmer architecture on the shared model contract (no separate plugin package)."""

from __future__ import annotations

from pathlib import Path

from transformers import MuseGlimmerConfig

from arctic_platform.model_plugin import ModelPlugin
from arctic_platform.model_plugin import ParallelismInfo
from arctic_platform.model_plugin import load_manifest
from arctic_platform.model_plugin import register_builtin

from .modeling import FULL_ATTENTION
from .modeling import SLIDING_ATTENTION
from .modeling import MuseGlimmerForConditionalGeneration
from .modeling import text_config_of
from .reference import reference_forward
from .weights import convert_layer_to_hf
from .weights import convert_layer_to_prime


def parallelism(config: MuseGlimmerConfig) -> ParallelismInfo:
    """Layer kinds and GQA head counts (KV-head replication allows SP > num_key_value_heads)."""
    tc = text_config_of(config)
    layer_types = tuple(tc.layer_types or ())
    heads: dict[str, tuple[int, ...]] = {}
    for kind in (SLIDING_ATTENTION, FULL_ATTENTION):
        if kind in layer_types:
            heads[kind] = (tc.num_attention_heads, tc.num_key_value_heads)
    return ParallelismInfo(layer_types=layer_types, heads=heads)


def validate(request, config: MuseGlimmerConfig, options: None) -> list[str]:
    del request, options
    tc = text_config_of(config)
    reasons = []
    rope_type = (tc.rope_parameters or {}).get("rope_type", "default")
    if rope_type != "default":
        reasons.append(f"rope_type {rope_type!r} is not supported, only default rotary embedding")
    layer_rope_theta = tc.layer_rope_theta or ()
    if len(layer_rope_theta) != tc.num_hidden_layers:
        reasons.append(f"layer_rope_theta length {len(layer_rope_theta)} != num_hidden_layers {tc.num_hidden_layers}")
    return reasons


PLUGIN = register_builtin(
    ModelPlugin(
        manifest=load_manifest(Path(__file__).with_name("manifest.toml")),
        config_class=MuseGlimmerConfig,
        build_model=MuseGlimmerForConditionalGeneration,
        parallelism=parallelism,
        convert_layer_to_hf=convert_layer_to_hf,
        convert_layer_to_prime=convert_layer_to_prime,
        reference_forward=reference_forward,
        validate=validate,
    )
)

__all__ = ["MuseGlimmerForConditionalGeneration", "PLUGIN", "parallelism", "validate"]
