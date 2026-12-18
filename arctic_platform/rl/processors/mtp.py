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
"""MTP head-training objective for the processing path.

The model (``MTPOnlineModel``) computes the objective itself, because the target's hidden states and the head's inputs are
per-sequence. This loss only routes the supervision mask into the forward and reports the model's ratio metrics as additive
``loss_term_<name>__num`` / ``loss_term_<name>__den`` pairs (``ce``: summed token cross entropy over supervised tokens;
``accuracy``: top-1 hits over the same tokens). Those are summed over packed windows and data-parallel ranks, so the client
divides them to get exact pooled ratios.

``loss_mask`` is the platform's prediction-aligned mask (entry ``i`` weights the logits at ``i`` that predict token
``i + 1``). It is forwarded unchanged; the model reads each row's weights from it.

Normalisation: each window's loss is the mean token cross entropy over its supervised head positions. Windows of a rank are
combined weighted by those positions, and ranks are averaged by the data-parallel gradient reduction.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .base_loss import BaseLoss
from .packed_reduction import PackedLossReduction
from .packed_reduction import local_mean_packed_loss_reduction

TERMS_OUTPUT_KEY = "mtp_terms"


def _supervised_position_weight(microbatch: dict) -> float:
    """Supervised head positions of the rows of ``microbatch`` that the model keeps for the MTP loss."""
    from arctic_platform.model.implementations.dflash2.online import row_spans
    from arctic_platform.model.implementations.mtp.online import row_supervision

    loss_mask = microbatch.get("loss_mask")
    if not torch.is_tensor(loss_mask):
        raise ValueError("mtp requires context['loss_mask'] marking supervised tokens (1) and others (0)")
    position_ids = microbatch.get("position_ids")
    attention_mask = microbatch.get("attention_mask")
    if torch.is_tensor(position_ids):
        flat = loss_mask.reshape(-1)
        rows = [flat[start:end] for start, end in row_spans(position_ids)]
    elif torch.is_tensor(attention_mask) and attention_mask.shape == loss_mask.shape and loss_mask.ndim == 2:
        lengths = attention_mask.sum(dim=1).tolist()
        rows = [loss_mask[index, : int(length)] for index, length in enumerate(lengths)]
    elif loss_mask.ndim == 1 or loss_mask.shape[0] == 1:
        rows = [loss_mask.reshape(-1)]
    else:
        raise ValueError(
            "mtp cannot split a padded loss_mask into rows without position_ids or an attention_mask of the "
            f"same shape, got loss_mask shape {tuple(loss_mask.shape)}"
        )
    kept = (row_supervision(row) for row in rows)
    return float(sum((weights > 0.5).sum() for weights in kept if weights is not None))


class MTPLoss(BaseLoss):
    name = "mtp"

    def model_forward_callback(
        self,
        model_kwargs: dict,
        context: dict,
        config: dict,
        output_keys: list[str],
    ) -> None:
        del config
        loss_mask = context.get("loss_mask")
        if not torch.is_tensor(loss_mask):
            raise ValueError("mtp requires context['loss_mask'] marking supervised tokens (1) and others (0)")
        # The data plane packs rows into one window; its mask may be [T] while the model takes [1, T]. The mask stays
        # prediction-aligned here: the model reads each row's head weights from it.
        model_kwargs["loss_mask"] = loss_mask.reshape(1, -1)
        output_keys.append(TERMS_OUTPUT_KEY)

    def validation_callback(self, context: dict, config: dict) -> None:
        del config
        loss_mask = context.get("loss_mask")
        input_ids = context.get("input_ids")
        if torch.is_tensor(loss_mask) and torch.is_tensor(input_ids) and loss_mask.numel() != input_ids.numel():
            raise ValueError(f"mtp loss_mask has {loss_mask.numel()} entries but input_ids has {input_ids.numel()}")

    def packed_reduction_callback(
        self,
        microbatches: Sequence[dict],
        config: dict,
        loss_fn_name: str,
    ) -> PackedLossReduction:
        del config, loss_fn_name
        return local_mean_packed_loss_reduction(
            [_supervised_position_weight(microbatch) for microbatch in microbatches]
        )

    def output_callback(self, model_outputs: dict) -> None:
        model_outputs.pop("logits", None)
        model_outputs.pop("loss", None)  # a scalar has no per-token axis to unpack in a response
        model_outputs.pop(TERMS_OUTPUT_KEY, None)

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
        terms = model_outputs.get(TERMS_OUTPUT_KEY)
        if loss is None or terms is None:
            raise ValueError("mtp needs the MTP online model: its forward returns 'loss' and 'mtp_terms'")
        metrics: dict[str, Any] = {}
        for name, (numerator, denominator) in terms.items():
            metrics[f"loss_term_{name}__num"] = float(numerator)
            metrics[f"loss_term_{name}__den"] = float(denominator)
        return loss, metrics
