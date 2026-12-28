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

"""Give a loaded model the unrolled stack of a ``layer_loop`` (see ``arctic_platform.common.layer_loop``)."""

from __future__ import annotations

import copy

import torch.nn as nn

from arctic_platform.common.layer_loop import LayerLoop
from arctic_platform.common.layer_loop import unroll_text_config


def _another_pass(layer: nn.Module) -> nn.Module:
    """A copy of ``layer`` that holds the same parameters, buffers and config objects."""
    configs = [module.config for module in layer.modules() if hasattr(module, "config")]
    shared = [*layer.parameters(), *layer.buffers(), *configs]
    return copy.deepcopy(layer, {id(item): item for item in shared})


def unroll_layers(model: nn.Module, loop: LayerLoop) -> None:
    """Replace the decoder layers of a stock model with the unrolled stack, in place.

    Call it on the model as loaded, before anything patches, wraps or adds adapters to its layers. Each later pass is a
    layer of its own that shares the looped layer's weights.
    """
    from arctic_platform.model.implementations.moe.vlm import get_language_model

    text_model = get_language_model(model)
    stock = list(text_model.layers)
    unroll_text_config(model.config.get_text_config(), loop)
    layers: list[nn.Module] = []
    for index, source in enumerate(loop.source_layers(len(stock))):
        layer = stock[source]
        if layer in layers:
            layer = _another_pass(layer)
        for module in layer.modules():
            if hasattr(module, "layer_idx"):
                module.layer_idx = index
        layers.append(layer)
    text_model.layers = nn.ModuleList(layers)
