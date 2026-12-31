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
"""Build a torch model from a ModelSpec."""

from __future__ import annotations

from typing import Any

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.implementations.debug.gpu_memory import allocate_gpu_mem_preallocation
from arctic_platform.model.implementations.moe.vlm import freeze_vision_encoder_without_dummy_forward
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import freeze_fp8_weights_and_scales
from arctic_platform.model.loader import freeze_moe_router
from arctic_platform.model.loader import select_loader
from arctic_platform.model.patch import apply_patches


def build_model(spec: ModelSpec, parallel_groups: Any | None = None) -> LoadedModel:
    """Run the spec's resolved loader, apply its patches, and return the result.

    A ``cosmos3_omni`` model trains its language model only: its vision tower is frozen here
    (``freeze_vision_encoder_without_dummy_forward``), after the patches and PEFT, before any optimizer is built.
    """
    allocation = allocate_gpu_mem_preallocation(spec.debug)
    ctx = LoaderContext(spec=spec, parallel_groups=parallel_groups)
    loaded = select_loader(ctx)(ctx)
    apply_patches(loaded, ctx)
    # The custom MoE loaders' options models validate the key; the huggingface loader takes the patch instead.
    if spec.loader_options.get("freeze_moe_router", False):
        freeze_moe_router(loaded.model)
    freeze_fp8_weights_and_scales(loaded.model)
    freeze_vision_encoder_without_dummy_forward(loaded.model)
    if allocation is not None:
        # An ordinary attribute stays live but is neither checkpointed nor moved by model.to().
        loaded.model._arctic_gpu_mem_preallocation = allocation
    return loaded
