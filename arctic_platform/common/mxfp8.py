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

"""MXFP8 (OCP MX) weights: E4M3 values with one UE8M0 exponent per 32 consecutive inputs.

Shared by the training export and the sampler's weight-sync receiver, so it imports nothing but torch.
"""

from __future__ import annotations

import torch

MXFP8_BLOCK = 32


def decode_mxfp8(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP32 weights of E4M3 ``values`` with one UE8M0 ``scales`` exponent per 32 consecutive inputs."""
    return values.float() * torch.exp2(scales.float() - 127).repeat_interleave(MXFP8_BLOCK, dim=-1)


E4M3_MAX = 448.0
# The largest magnitude that rounds to E4M3_MAX (448 plus half of its 32 step).
E4M3_ROUNDS_TO_MAX = 464.0


def encode_mxfp8(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 values and UE8M0 scales of ``weights``, one shared exponent per 32 consecutive inputs.

    Each block takes the smallest exponent at which its largest magnitude rounds to at most 448, so nothing clips
    by more than rounding (OCP's floor rule clips a block just under a power of two by up to 12%). Encoding is
    idempotent: a decoded block (largest E4M3 value 240 or more, as this encoder writes) gets back its scale and
    values bit for bit.
    """
    if weights.shape[-1] % MXFP8_BLOCK:
        raise ValueError(f"MXFP8 needs the last dimension to be a multiple of {MXFP8_BLOCK}, got {weights.shape}")
    blocks = weights.float().unflatten(-1, (-1, MXFP8_BLOCK))
    if blocks.device.type == "meta":
        values = torch.empty(weights.shape, dtype=torch.float8_e4m3fn, device="meta")
        return values, torch.empty(blocks.shape[:-1], dtype=torch.uint8, device="meta")
    amax = blocks.abs().amax(-1)
    exponent = torch.where(amax > 0, torch.ceil(torch.log2(amax / E4M3_ROUNDS_TO_MAX)), torch.full_like(amax, -127))
    exponent = exponent.clamp(-127, 127)
    values = (blocks * torch.exp2(-exponent).unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)
    return values.flatten(-2).to(torch.float8_e4m3fn), (exponent + 127).to(torch.uint8)
