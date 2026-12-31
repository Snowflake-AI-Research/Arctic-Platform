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
"""Generation training: the Cosmos3 generation tower, and Diffusers transformers (Wan, Qwen-Image) through adapters.

The names below are imported on first use, so importing this package (or one of its modules, as the loss registry
does for ``flow_matching``) does not load the export, the policy sync or the attention kernels.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "adapter_for": "arctic_platform.generation.adapters",
    "attach_generation_tower": "arctic_platform.generation.tower",
    "caption_ids": "arctic_platform.generation.adapters",
    "check_model_dir": "arctic_platform.generation.model_dir",
    "checkpoint_to_parameter_name": "arctic_platform.generation.names",
    "checkpoint_to_training_name": "arctic_platform.generation.names",
    "export_diffusers": "arctic_platform.generation.export",
    "flow_matching_loss": "arctic_platform.generation.flow",
    "flow_matching_step": "arctic_platform.generation.flow",
    "FlowMatchingConfig": "arctic_platform.generation.flow",
    "generation_forward": "arctic_platform.generation.forward",
    "generation_parameters": "arctic_platform.generation.tower",
    "GenerationFamily": "arctic_platform.generation.families",
    "GenerationForwardConfig": "arctic_platform.generation.forward",
    "GenerationTowerConfig": "arctic_platform.generation.tower",
    "load_generation_tensors": "arctic_platform.generation.tower",
    "publish_policy": "arctic_platform.generation.sync",
    "reload_policy": "arctic_platform.generation.sync",
    "resolve_family": "arctic_platform.generation.families",
    "train_noise_level": "arctic_platform.generation.schedule",
    "train_shift": "arctic_platform.generation.schedule",
    "training_to_checkpoint_name": "arctic_platform.generation.names",
    "training_to_parameter_name": "arctic_platform.generation.names",
    "two_tower_attention": "arctic_platform.generation.attention",
    "write_model_dir": "arctic_platform.generation.model_dir",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
