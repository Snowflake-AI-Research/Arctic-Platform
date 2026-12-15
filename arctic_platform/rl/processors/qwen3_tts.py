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
"""``qwen3_tts_sft``: supervised fine-tuning loss of a Qwen3-TTS checkpoint built by the ``qwen3_tts`` loader.

The model computes the loss itself (``Qwen3TTSSFTModel``), on a two-track batch from ``build_sft_batch``; this object
reads it and reports the two terms' sums and counts as additive ``loss_term_<name>__num`` / ``__den`` pairs, so a
client divides them after they are summed over ranks.
"""

from __future__ import annotations

from typing import Any

import torch

from .base_loss import BaseLoss

_TERMS = ("talker_loss", "sub_talker_loss")


class Qwen3TTSSFTLoss(BaseLoss):
    name = "qwen3_tts_sft"

    def output_callback(self, model_outputs: dict) -> None:
        model_outputs.pop("logits", None)
        model_outputs.pop("loss", None)
        for term in _TERMS:
            model_outputs.pop(f"{term}_sum", None)
            model_outputs.pop(f"{term}_count", None)

    def loss(
        self,
        model_outputs: dict,
        batch: dict,
        meta: dict,
        config: dict,
        device: str,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del batch, meta, config, device
        loss = model_outputs.get("loss")
        if loss is None or any(f"{term}_sum" not in model_outputs for term in _TERMS):
            raise ValueError(
                "qwen3_tts_sft needs the qwen3_tts loader's model: its forward returns the loss and its terms"
            )
        metrics: dict[str, Any] = {}
        for term in _TERMS:
            metrics[f"loss_term_{term}__num"] = float(model_outputs[f"{term}_sum"])
            metrics[f"loss_term_{term}__den"] = float(model_outputs[f"{term}_count"])
        return loss, metrics
