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
"""Training noise levels of a Cosmos3 generation tower (rectified flow), as its SFT recipe draws them.

A training noise level ``sigma`` in ``[0, 1]`` mixes a clean latent ``x0`` with noise ``eps`` as
``x_t = sigma * eps + (1 - sigma) * x0``; the timestep the tower embeds is ``sigma * 1000``.

``sigma`` is drawn in two steps:

1. a raw time ``t`` in ``[0, 1]`` from the modality's distribution: logit-normal for images
   (``t = sigmoid(z)``, ``z`` standard normal) and the "waver" distribution for videos
   (``t = 1 - u - 1.29 * (cos(pi u / 2)^2 - 1 + u)``, ``u`` uniform), which puts more mass on high noise;
2. a resolution shift ``s``: ``sigma = s t / (1 + (s - 1) t)``, ``s`` 3, 5 and 10 at 256, 480 and 720 lines.

Every draw is one ``torch.randn`` or ``torch.rand`` call of shape ``[n]`` on the caller's generator, in float32 on
the CPU, so a seeded generator gives the same levels on every host.
"""

from __future__ import annotations

import math

import torch

NUM_TRAIN_TIMESTEPS = 1000

# The SFT recipe's shift per resolution; images and videos share it.
SHIFT_BY_RESOLUTION = {"256": 3, "480": 5, "720": 10}

MODALITIES = ("image", "video")

# The waver distribution's mode parameter.
_WAVER_MODE = 1.29


def _check(modality: str, resolution: str) -> None:
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
    if resolution not in SHIFT_BY_RESOLUTION:
        raise ValueError(f"resolution must be one of {sorted(SHIFT_BY_RESOLUTION)}, got {resolution!r}")


def train_shift(modality: str, resolution: str) -> int:
    """The noise-level shift the SFT recipe uses for an item of this modality and resolution."""
    _check(modality, resolution)
    return SHIFT_BY_RESOLUTION[resolution]


def raw_train_time(n: int, *, modality: str, generator: torch.Generator | None = None) -> torch.Tensor:
    """``n`` raw training times in ``[0, 1]`` (float32, CPU) from the modality's distribution, before the shift."""
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
    if modality == "image":
        return torch.sigmoid(torch.randn((n,), generator=generator, dtype=torch.float32))
    u = torch.rand((n,), generator=generator, dtype=torch.float32)
    return 1.0 - u - _WAVER_MODE * (torch.cos(math.pi / 2.0 * u) ** 2 - 1 + u)


def shift_time(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Warp raw times toward high noise: ``shift * t / (1 + (shift - 1) * t)``."""
    shifts = torch.full_like(t, float(shift))
    return shifts * t / (1 + (shifts - 1) * t)


def train_noise_level(
    n: int, *, modality: str, resolution: str, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``n`` training noise levels for items of one modality and resolution.

    Returns ``(timesteps, sigmas)``, both float32 ``[n]`` on the CPU, ``timesteps = sigmas * 1000``. Raises
    ``ValueError`` for a modality or a resolution the recipe has no schedule for.
    """
    _check(modality, resolution)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    sigmas = shift_time(raw_train_time(n, modality=modality, generator=generator), SHIFT_BY_RESOLUTION[resolution])
    return sigmas * NUM_TRAIN_TIMESTEPS, sigmas
