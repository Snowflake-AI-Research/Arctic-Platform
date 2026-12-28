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

"""Load a checkpoint into the unrolled stack of a ``layer_loop`` (see ``arctic_platform.common.layer_loop``).

The sampler's config names the unrolled stack, so vLLM builds a layer, with its own KV cache or recurrent state and its
own LoRA slot, for every pass. The checkpoint holds a looped layer once, under its own number.
"""

import re
from collections import defaultdict

from vllm.model_executor.models.utils import AutoWeightsLoader

from arctic_platform.common.layer_loop import LAYER_LOOP
from arctic_platform.common.layer_loop import LayerLoop
from arctic_platform.inference.patching import ArcticPatch

_LAYER_WEIGHT = re.compile(r"layers\.(\d+)\.(.+)")


def _weights_of_every_pass(weights, loop, unrolled_layers):
    """Rename each checkpoint layer to its place in the unrolled stack, repeating a looped layer once per pass."""
    checkpoint_layers = unrolled_layers - loop.length * (loop.passes - 1)
    places = defaultdict(list)
    for place, source in enumerate(loop.source_layers(checkpoint_layers)):
        places[source].append(place)
    for name, tensor in weights:
        match = _LAYER_WEIGHT.fullmatch(name)
        if match is None:
            yield name, tensor
            continue
        source = int(match[1])
        if source >= checkpoint_layers:
            raise ValueError(
                f"the checkpoint has a layer {source}, but layer_loop unrolls {checkpoint_layers} layers into "
                f"{unrolled_layers}"
            )
        for place in places[source]:
            yield f"layers.{place}.{match[2]}", tensor


class LayerLoopPatch(ArcticPatch[AutoWeightsLoader]):
    """Every vLLM text model loads through ``AutoWeightsLoader``, whichever hardware its class is written for."""

    _orig_load_weights = AutoWeightsLoader.load_weights

    def load_weights(self, weights, **kwargs):
        # The outer models share the text config; only the text model itself holds the layers.
        layer_loop = getattr(getattr(self.module, "config", None), LAYER_LOOP, None)
        if layer_loop is not None and hasattr(self.module, "layers"):
            loop = LayerLoop.model_validate(layer_loop)
            weights = _weights_of_every_pass(weights, loop, len(self.module.layers))
        return self._orig_load_weights(weights, **kwargs)


_PATCHED = False


def ensure_layer_loop_patch() -> None:
    global _PATCHED
    if not _PATCHED:
        LayerLoopPatch.apply_patch()
        _PATCHED = True
