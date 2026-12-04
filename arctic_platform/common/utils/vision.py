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

"""Image inputs of a vision-language SFT batch on the wire.

The server splits every wire tensor on dim 0 over data-parallel ranks and gradient-accumulation steps, so image
tensors must keep one leading row per sample. HF Qwen-VL style models take them flat instead; a client packs with
:func:`pack_vision_inputs` and the server restores the flat layout with :func:`unpad_vision_inputs`.

* ``pixel_values`` ``[B, P, D]``: each sample's patches, zero-padded to the longest sample ``P``.
* ``image_grid_thw`` ``[B, N, 3]``: one ``(t, h, w)`` per image, all-zero rows for padding.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def pack_vision_inputs(
    pixel_values: Sequence[torch.Tensor | None],
    image_grid_thw: Sequence[torch.Tensor | None],
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample processor outputs -> the row-aligned wire layout.

    ``pixel_values[i]`` is ``[patches_i, D]`` and ``image_grid_thw[i]`` is ``[images_i, 3]``, or ``None`` for a
    sample without images. At least one sample must have images.
    """
    if len(pixel_values) != len(image_grid_thw):
        raise ValueError("pixel_values and image_grid_thw must have one entry per sample")
    present = [i for i, pv in enumerate(pixel_values) if pv is not None]
    if not present:
        raise ValueError("pack_vision_inputs needs at least one sample with images")
    for i in present:
        if image_grid_thw[i] is None:
            raise ValueError(f"sample {i} has pixel_values but no image_grid_thw")
        if int(image_grid_thw[i].prod(dim=-1).sum()) != pixel_values[i].shape[0]:
            raise ValueError(f"sample {i}: image_grid_thw does not match its {pixel_values[i].shape[0]} patches")
    max_patches = max(pixel_values[i].shape[0] for i in present)
    max_images = max(image_grid_thw[i].shape[0] for i in present)
    patch_dim = pixel_values[present[0]].shape[1]
    packed_pv = torch.zeros(len(pixel_values), max_patches, patch_dim, dtype=dtype)
    packed_thw = torch.zeros(len(pixel_values), max_images, 3, dtype=torch.long)
    for i in present:
        packed_pv[i, : pixel_values[i].shape[0]] = pixel_values[i].to(dtype)
        packed_thw[i, : image_grid_thw[i].shape[0]] = image_grid_thw[i]
    return packed_pv, packed_thw


def unpad_vision_inputs(pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-aligned wire layout -> flat ``pixel_values`` ``[sum(t*h*w), D]`` and ``image_grid_thw`` ``[n_images, 3]``.

    Images stay in sample order, the order the processor emitted their placeholder tokens.
    """
    if pixel_values.ndim != 3 or image_grid_thw.ndim != 3 or image_grid_thw.shape[-1] != 3:
        raise ValueError(
            "SFT vision inputs must be row-aligned: pixel_values [B, P, D] and image_grid_thw [B, N, 3]; "
            f"got {tuple(pixel_values.shape)} and {tuple(image_grid_thw.shape)}"
        )
    if pixel_values.shape[0] != image_grid_thw.shape[0]:
        raise ValueError("pixel_values and image_grid_thw must have the same batch dimension")
    patches, grids = [], []
    for row in range(pixel_values.shape[0]):
        grid = image_grid_thw[row]
        grid = grid[grid.prod(dim=-1) > 0]
        n_patches = int(grid.prod(dim=-1).sum().item())
        if n_patches > pixel_values.shape[1]:
            raise ValueError(
                f"row {row}: image_grid_thw needs {n_patches} patches but only {pixel_values.shape[1]} sent"
            )
        patches.append(pixel_values[row, :n_patches])
        grids.append(grid)
    return torch.cat(patches, dim=0), torch.cat(grids, dim=0)
