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

"""Conformance reference: Transformers' own ``MuseGlimmerForConditionalGeneration``."""

from __future__ import annotations

import copy

import torch
from transformers import MuseGlimmerForConditionalGeneration as HFMuseGlimmerForConditionalGeneration

from .weights import convert_layer_to_hf


def reference_forward(model, sequence: torch.Tensor) -> torch.Tensor:
    """Logits ``[T, V]`` of one unpacked row from Transformers' ``MuseGlimmerForConditionalGeneration``."""
    config = copy.deepcopy(model.config)
    config._attn_implementation = "eager"
    if getattr(config, "text_config", None) is not None:
        config.text_config._attn_implementation = "eager"
    reference = HFMuseGlimmerForConditionalGeneration(config).to(
        device=sequence.device, dtype=model.lm_head.weight.dtype
    )
    hf_state = convert_layer_to_hf(model.state_dict(), -1, model.config)
    missing, unexpected = reference.load_state_dict(hf_state, strict=False)
    non_vision_missing = [
        k
        for k in missing
        if not k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."))
    ]
    assert not non_vision_missing, f"reference missing non-vision weights: {non_vision_missing}"
    assert not unexpected, f"reference got unexpected weights: {unexpected}"
    reference.eval()
    return reference(input_ids=sequence.unsqueeze(0), use_cache=False).logits[0]
