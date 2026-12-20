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

"""Checkpoint conversion between composite Muse Glimmer HF names (``model.language_model.*``) and trainer names."""

from __future__ import annotations

from typing import Any

import torch

_TRAINER_PREFIX = "model."
_HF_VLM_PREFIX = "model.language_model."


def _uses_vlm_prefix(config: Any) -> bool:
    return getattr(config, "text_config", None) is not None


def convert_layer_to_hf(state: dict[str, torch.Tensor], layer_idx: int, config: Any) -> dict[str, torch.Tensor]:
    """Rename trainer ``model.*`` tensors to ``model.language_model.*`` for composite VLM checkpoints."""
    del layer_idx
    if not _uses_vlm_prefix(config):
        return dict(state)
    out: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if name.startswith(_TRAINER_PREFIX):
            out[_HF_VLM_PREFIX + name[len(_TRAINER_PREFIX) :]] = tensor
        else:
            out[name] = tensor
    return out


def convert_layer_to_prime(state: dict[str, torch.Tensor], layer_idx: int, config: Any) -> dict[str, torch.Tensor]:
    """Inverse of :func:`convert_layer_to_hf`: strip ``language_model.`` into trainer ``model.*`` names."""
    del layer_idx
    out: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if name.startswith(_HF_VLM_PREFIX):
            out[_TRAINER_PREFIX + name[len(_HF_VLM_PREFIX) :]] = tensor
        else:
            out[name] = tensor
    return out
