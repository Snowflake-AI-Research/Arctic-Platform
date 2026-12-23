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

"""Goldens for ``tests/common/test_media_inkling2_hf_parity.py``: Hugging Face's Inkling 2 image processor on seeded
images.

``processor_config.json`` next to this file is the released Inkling 2 Small checkpoint's ``processor_config.json``
(its values unchanged, reformatted by the repository's JSON hook). It is the only file the image processor reads; no
weights are needed or vendored. This script builds each image in ``IMAGES``, runs ``Inkling2ImageProcessor``
(configured from that file) on its decoded PNG, and writes ``goldens.npz``. Per image that holds the
``image_grid_thw`` row, the shape of ``pixel_values``, and the values. An image of at most ``FULL_TOKENS`` tokens
keeps all of them. A larger one keeps the values at the flat indices ``samples`` picks (the first values of the first
and last token, and ``N_SAMPLED`` seeded ones), plus per-token float64 sums as a checksum. The sums catch a moved
tile or a wrong normalization anywhere.

The checked-in goldens were made with transformers 5.25.1 (torch and torchvision on CPU). To regenerate, in an
environment whose transformers has ``models/inkling2``::

    python tests/common/fixtures/inkling2_hf_parity/make_goldens.py

The parity test imports ``IMAGES``, ``build_image``, ``encode`` and ``samples`` from here, but not transformers.
"""

from __future__ import annotations

import io
import json
import os
import sys
from typing import Dict
from typing import List
from typing import Tuple

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDENS = os.path.join(HERE, "goldens.npz")
FULL_TOKENS = 8
N_SAMPLED = 2048

# (name, height, width, PIL mode)
IMAGES = [
    ("rgb_40x40", 40, 40, "RGB"),
    ("rgb_41x79", 41, 79, "RGB"),
    ("rgb_333x517", 333, 517, "RGB"),
    ("rgb_768x1024", 768, 1024, "RGB"),
    ("rgb_1x1000", 1, 1000, "RGB"),
    ("rgb_517x39", 517, 39, "RGB"),
    ("rgba_97x203", 97, 203, "RGBA"),
    ("gray_61x150", 61, 150, "L"),
]


def build_image(index: int, height: int, width: int, mode: str) -> Image.Image:
    """A seeded image. RGBA covers every alpha value from 0 to 255 across its columns, noise added."""
    rng = np.random.default_rng(1000 + index)
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    pixels = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    if mode == "RGBA":
        ramp = np.linspace(0, 255, width).round().astype(np.int64)[None, :]
        alpha = np.clip(ramp + rng.integers(-16, 17, size=(height, width)), 0, 255)
        alpha[:, :2] = 0
        alpha[:, -2:] = 255
        pixels[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(pixels[..., 0] if mode == "L" else pixels, mode=mode)


def encode(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def samples(shape: Tuple[int, ...], index: int) -> np.ndarray:
    """Flat indices a large image's golden keeps: the first and last token's first values, and seeded ones."""
    size = int(np.prod(shape))
    rng = np.random.default_rng(2000 + index)
    row = int(np.prod(shape[1:]))
    edges = np.concatenate([np.arange(64), size - row + np.arange(64)])
    return np.unique(np.concatenate([edges, rng.integers(0, size, size=N_SAMPLED)]))


def checksums(values: np.ndarray) -> np.ndarray:
    """Per token, in float64: the sum, the sum of squares, and the sum weighted by position in the row."""
    rows = values.astype(np.float64).reshape(values.shape[0], -1)
    weights = np.arange(1, rows.shape[1] + 1, dtype=np.float64) / rows.shape[1]
    return np.stack([rows.sum(1), (rows * rows).sum(1), (rows * weights).sum(1)], axis=1)


def golden_entries(name: str, index: int, pixel_values: np.ndarray, grid: np.ndarray) -> Dict[str, np.ndarray]:
    entries = {f"{name}/grid": grid.astype(np.int64), f"{name}/shape": np.array(pixel_values.shape, dtype=np.int64)}
    if pixel_values.shape[0] <= FULL_TOKENS:
        entries[f"{name}/values"] = pixel_values.astype(np.float32)
    else:
        picked = samples(pixel_values.shape, index)
        entries[f"{name}/sampled"] = pixel_values.reshape(-1)[picked].astype(np.float32)
        entries[f"{name}/checksum"] = checksums(pixel_values)
    return entries


def main() -> None:
    import transformers
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor

    with open(os.path.join(HERE, "processor_config.json")) as handle:
        settings = dict(json.load(handle)["image_processor"])
    settings.pop("image_processor_type", None)
    processor = Inkling2ImageProcessor(**settings)

    entries: Dict[str, np.ndarray] = {}
    names: List[str] = []
    for index, (name, height, width, mode) in enumerate(IMAGES):
        # The processor sees the image as decoded from its PNG, as Arctic does.
        image = Image.open(io.BytesIO(encode(build_image(index, height, width, mode))))
        out = processor(images=[image], return_tensors="pt")
        pixel_values = out["pixel_values"].float().numpy()
        grid = out["image_grid_thw"].numpy()
        entries.update(golden_entries(name, index, pixel_values, grid))
        names.append(name)
        print(f"{name}: grid {grid.tolist()} pixel_values {list(pixel_values.shape)}", file=sys.stderr)
    entries["transformers_version"] = np.array(transformers.__version__)
    entries["names"] = np.array(names)
    np.savez_compressed(GOLDENS, **entries)
    print(f"wrote {GOLDENS} ({os.path.getsize(GOLDENS)} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
