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

from arctic_platform.common.loss_frame import LOSS_FRAME_KEY
from arctic_platform.common.loss_frame import PREDICT_NEXT
from arctic_platform.common.loss_frame import token_aligned_to_predict_next

# The per-token tensors ``verl_grpo`` pairs with the forward's log-probs, each ``[B, S]`` and token-aligned.
UPDATE_TOKEN_TENSORS = ("old_log_probs", "advantages", "response_mask", "loss_mask", "ref_log_prob")


def update_to_predict_next(payload: dict) -> None:
    """Put an update payload's per-token tensors on the logit that scores each token, and declare it.

    verl hands over ``old_log_probs``, ``advantages`` and ``response_mask`` on the token. The server's forward
    scores token ``t + 1`` at column ``t``, so each moves one column left and the server reads them as they are
    (``loss_frame='predict_next'``). Converting here, once, lets the planner find a shared prefix's end from the
    mask alone. A ZoRRo update (``zorro_train_enable``) scores each token itself on the unpacked path, so it stays
    token-aligned and declares nothing.
    """
    if payload["meta"].get("zorro_train_enable"):
        return
    batch = payload["batch"]
    seq_len = batch["input_ids"].shape[-1]
    for name in UPDATE_TOKEN_TENSORS:
        value = batch.get(name)
        if value is None:
            continue
        if value.ndim < 2 or value.shape[1] != seq_len:
            raise ValueError(
                f"{name} must span the full sequence ({seq_len}) to move onto its logit, got {tuple(value.shape)}"
            )
        batch[name] = token_aligned_to_predict_next(value)
    payload["meta"][LOSS_FRAME_KEY] = PREDICT_NEXT
