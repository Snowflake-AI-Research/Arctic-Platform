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

"""Which position a per-token loss tensor puts its value on: the frame a request declares as ``loss_frame``.

``predict_next``: cell ``t`` belongs to the logit at ``t``, which scores token ``t + 1``. prime_rl, tinker and TRL
send this, and it is what a packed loss reads.

``token_aligned``: cell ``t`` belongs to token ``t`` itself, so the logit that scores it is at ``t - 1``. verl and
ZoRRo hold their tensors this way; a client that sends them so declares it, and the verl adapter converts a packed
update to ``predict_next`` before it sends.

A request that declares nothing keeps its legacy handling: the planner reads its masks as ``predict_next`` and, for a
caller that sends verl's left-padded ``prompts``, also counts the last prompt token as read.
"""

from __future__ import annotations

from typing import Any
from typing import Mapping
from typing import Optional

import torch

LOSS_FRAME_KEY = "loss_frame"
PREDICT_NEXT = "predict_next"
TOKEN_ALIGNED = "token_aligned"
LOSS_FRAMES = (PREDICT_NEXT, TOKEN_ALIGNED)


def loss_frame(meta: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The frame ``meta`` declares, or ``None`` when it declares none; anything else is refused."""
    frame = (meta or {}).get(LOSS_FRAME_KEY)
    if frame is not None and frame not in LOSS_FRAMES:
        raise ValueError(f"{LOSS_FRAME_KEY} must be one of {LOSS_FRAMES} or absent, got {frame!r}")
    return frame


def token_aligned_to_predict_next(value: torch.Tensor) -> torch.Tensor:
    """Move a ``[B, S, ...]`` tensor from the token's cell onto the cell of the logit that scores it.

    Column ``t`` of the result is column ``t + 1`` of ``value``; the last column has no token after it and is zero.
    Each row's valid cells must be contiguous (verl's left-padded prompt then right-padded response is), so a
    column step is a step along the row's tokens.
    """
    out = torch.zeros_like(value)
    out[:, :-1] = value[:, 1:]
    return out
