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


"""Move a verl ``update_actor`` payload onto the predict-next frame (see :mod:`arctic_platform.common.loss_frame`)."""

from __future__ import annotations

import torch

from arctic_platform.common.loss_frame import LOSS_FRAME_KEY
from arctic_platform.common.loss_frame import PREDICT_NEXT
from arctic_platform.common.loss_frame import token_aligned_to_predict_next

# verl's response-only ``[B, R]`` tensors that the update pairs with the forward's log-probs: the adapter left-pads
# each to the full row, and this module moves each onto the predict-next frame. One list, so a tensor cannot be padded
# without also being moved.
RESPONSE_TENSORS = ("old_log_probs", "advantages", "response_mask", "ref_log_prob", "rollout_is_weights")
# The snapshot goes by the repo's name for a predict-next tensor, so a server that does not know the frame fails on the
# missing ``old_log_probs`` instead of reading the moved tensors as token-aligned.
RENAMED = {"old_log_probs": "old_log_probs_shifted"}


def left_pad_response_tensors(batch: dict, seq_len: int) -> None:
    """Left-pad every :data:`RESPONSE_TENSORS` entry of ``batch`` to ``seq_len`` columns with zeros, and set
    ``loss_mask`` to verl's ``response_mask``."""
    for name in RESPONSE_TENSORS:
        value = batch.get(name)
        if value is None:
            continue
        pad = seq_len - value.shape[-1]
        if pad > 0:
            value = torch.cat([torch.zeros(*value.shape[:-1], pad, dtype=value.dtype, device=value.device), value], -1)
        batch[name] = value
    batch["loss_mask"] = batch["response_mask"]


def update_to_predict_next(payload: dict) -> None:
    """Put an update payload's per-token tensors on the logit that scores each token, and declare it.

    verl hands over ``old_log_probs``, ``advantages`` and ``response_mask`` on the token. The server's forward
    scores token ``t + 1`` at column ``t``, so each moves one column left and the server reads them as they are
    (``loss_frame='predict_next'``). Converting here, once, lets the planner find a shared prefix's end from the
    mask alone. ``old_log_probs`` is sent as ``old_log_probs_shifted`` (:data:`RENAMED`). A ZoRRo update
    (``zorro_train_enable``) scores each token itself on the unpacked path, so it stays token-aligned and declares
    nothing.
    """
    if payload["meta"].get("zorro_train_enable"):
        return
    batch = payload["batch"]
    seq_len = batch["input_ids"].shape[-1]
    for name in (*RESPONSE_TENSORS, "loss_mask"):
        value = batch.get(name)
        if value is None:
            continue
        if value.ndim < 2 or value.shape[1] != seq_len:
            raise ValueError(
                f"{name} must span the full sequence ({seq_len}) to move onto its logit, got {tuple(value.shape)}"
            )
        del batch[name]
        batch[RENAMED.get(name, name)] = token_aligned_to_predict_next(value)
    payload["meta"][LOSS_FRAME_KEY] = PREDICT_NEXT
