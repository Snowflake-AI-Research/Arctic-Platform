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

"""Run a block of a model's layers more than once per forward pass (a looped transformer).

``layer_loop`` is a text config override. ``dict(start=20, length=24, passes=2)`` runs layers 0 to 43, then layers 20 to
43 again, then the rest. The trainer and the sampler both build the unrolled stack, in which every pass has layers of
its own: its own attention cache and its own LoRA adapter. The checkpoint holds the looped layers once, and every pass
reads that one copy.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

LAYER_LOOP = "layer_loop"

# The text config fields unrolling rewrites. The sampler has to be sent them along with ``layer_loop``.
UNROLLED_FIELDS = ("num_hidden_layers", "layer_types")

LAYER_LOOP_MODEL_TYPES = ("qwen3_5_text",)


class LayerLoop(BaseModel):
    """Which layers loop, and how many times they run."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0, description="First looped layer, counting the checkpoint's layers from 0.")
    length: int = Field(ge=1, description="Number of looped layers.")
    passes: int = Field(ge=2, description="How many times the looped layers run.")

    def source_layers(self, num_layers: int) -> list[int]:
        """The checkpoint layer that each layer of the unrolled stack runs, for a checkpoint of ``num_layers``."""
        end = self.start + self.length
        if end > num_layers:
            raise ValueError(
                f"layer_loop runs layers {self.start} to {end - 1}, but the model has {num_layers} layers"
            )
        return [*range(self.start), *list(range(self.start, end)) * self.passes, *range(end, num_layers)]


def unroll_text_config(text_config: Any, loop: LayerLoop) -> None:
    """Rewrite a checkpoint's text config in place to describe the unrolled stack."""
    if text_config.model_type not in LAYER_LOOP_MODEL_TYPES:
        raise ValueError(
            f"layer_loop supports the model types {', '.join(LAYER_LOOP_MODEL_TYPES)}, not {text_config.model_type}"
        )
    if getattr(text_config, LAYER_LOOP, None) is not None:
        raise ValueError(f"the model config already describes a looped stack: {text_config.layer_loop}")
    sources = loop.source_layers(text_config.num_hidden_layers)
    text_config.layer_types = [text_config.layer_types[source] for source in sources]
    text_config.num_hidden_layers = len(sources)
    text_config.layer_loop = loop.model_dump()
