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

"""Images cut into fixed tiles, one language-model token per tile, as a tiling processor (Inkling 2's) builds them.

No resize: the image is converted to RGB (one with transparency is first blended onto a grey checkerboard, as
Hugging Face's processor does), padded on the bottom and right to a multiple of the tile size with ``fill``
(-1, before rescaling, as Hugging Face's processor pads its tiles), cut into ``tile x tile`` tiles in raster order,
then rescaled and normalized, padding included. The values are
``[tokens, tile, tile, 3]`` and the grid ``[1, ceil(H / tile), ceil(W / tile)]``, counted in tokens.

Runs on CPU with Pillow; it needs no vLLM. Of the sampler's media settings (``MediaProcessing``) it takes the ones
that leave the sampler's Inkling 2 pixels unchanged and refuses the rest (``check_tile_processing``), and it refuses
an image with more pixels than the sampler takes, from the image header, before any pixel is decoded.
"""

from __future__ import annotations

import io
import json
import math
import os
from typing import Any
from typing import Dict
from typing import Tuple

import torch

from .errors import MediaBatchError

TILE_SIZE = 40
# The processor's defaults, as the checkpoint's processor_config.json states them.
_DEFAULT_PROCESSING: Dict[str, Any] = {
    "do_convert_rgb": True,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}
_PAD_FILL = -1.0
# The sampler's image pixel cap: vLLM's ``ImageMediaIO`` refuses an image whose header gives more pixels than
# ``VLLM_MAX_IMAGE_PIXELS`` (this default; 0 or less: no cap) before decoding it. The processor config sets no size
# limit and Inkling 2's processor neither resizes nor caps, so this is the largest image the sampler encodes.
_MAX_IMAGE_PIXELS_ENV = "VLLM_MAX_IMAGE_PIXELS"
_DEFAULT_MAX_IMAGE_PIXELS = 178_956_970
# ``media_io_kwargs["image"]`` keys vLLM's ``ImageMediaIO`` reads. They decide the mode of the image vLLM decodes,
# but Inkling 2's processor decodes the item's original bytes again (``decode_image``), so none changes its pixels.
_SAMPLER_NEUTRAL_IMAGE_IO_KEYS = frozenset({"image_mode", "rgba_background_color", "image_backend"})


def max_image_pixels() -> int:
    """The most pixels an image may have, as the sampler caps them; 0: no cap."""
    return max(int(os.environ.get(_MAX_IMAGE_PIXELS_ENV, _DEFAULT_MAX_IMAGE_PIXELS)), 0)


def check_tile_processing(processing: Any) -> None:
    """Refuse the sampler's media settings (a ``MediaProcessing``) the tiling cannot apply as the sampler does.

    Inkling 2's processor takes no ``mm_processor_kwargs`` (vLLM's ``get_supported_mm_processor_kwargs`` is empty)
    and no video; video decoding settings do not affect image tiles.
    """
    refused = [f"mm_processor_kwargs[{key!r}]" for key in sorted(processing.mm_processor_kwargs or {})]
    for modality, settings in sorted((processing.media_io_kwargs or {}).items()):
        if modality == "video":
            continue
        if modality != "image":
            if settings:
                refused.append(f"media_io_kwargs[{modality!r}]")
            continue
        refused.extend(
            f"media_io_kwargs['image'][{key!r}]"
            for key in sorted(settings or {})
            if key not in _SAMPLER_NEUTRAL_IMAGE_IO_KEYS
        )
    if refused:
        raise MediaBatchError(
            f"the Inkling 2 tiling cannot apply the sampler's media settings {', '.join(refused)}; leave them unset"
        )


def tile_processing(model_path: str) -> Dict[str, Any]:
    """The image processor settings in ``model_path/processor_config.json``, over the defaults."""
    settings = dict(_DEFAULT_PROCESSING, size={"height": TILE_SIZE, "width": TILE_SIZE})
    path = os.path.join(model_path, "processor_config.json")
    if os.path.isfile(path):
        with open(path) as handle:
            config = json.load(handle)
        settings.update(config.get("image_processor", config))
    return settings


def tile_image(pixels: torch.Tensor, tile: int, fill: float = _PAD_FILL) -> Tuple[torch.Tensor, torch.Tensor]:
    """``[H, W, 3]`` pixels as ``([tokens, tile, tile, 3], [1, 3] grid)``, padded with ``fill``."""
    height, width = int(pixels.shape[0]), int(pixels.shape[1])
    rows, cols = math.ceil(height / tile), math.ceil(width / tile)
    padded = torch.full((rows * tile, cols * tile, pixels.shape[2]), fill, dtype=pixels.dtype)
    padded[:height, :width] = pixels
    tiles = padded.reshape(rows, tile, cols, tile, -1).permute(0, 2, 1, 3, 4).reshape(rows * cols, tile, tile, -1)
    return tiles.contiguous(), torch.tensor([[1, rows, cols]], dtype=torch.long)


def composite_on_checkerboard(rgba: torch.Tensor) -> torch.Tensor:
    """``[H, W, 4]`` uint8 pixels as ``[H, W, 3]``, alpha-blended onto the grey 8 px checkerboard (204 and 153) Hugging
    Face's processor puts behind a transparent image, with its rounding."""
    height, width = int(rgba.shape[0]), int(rgba.shape[1])
    rows = torch.arange(height)[:, None] // 8
    columns = torch.arange(width)[None, :] // 8
    background = torch.where((rows + columns) % 2 == 0, 204, 153)[..., None]
    values = rgba.to(torch.int32)
    alpha = values[..., 3:4]
    return ((values[..., :3] * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)


def tiled_image_item(model_path: str, data: bytes, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """One encoded image's ``(values, grid)`` as the tiling processor of the checkpoint at ``model_path`` builds
    them."""
    from PIL import Image
    from PIL import UnidentifiedImageError
    from PIL.Image import DecompressionBombError

    settings = tile_processing(model_path)
    size = settings.get("size") or {}
    tile = int(size.get("height", TILE_SIZE))
    if int(size.get("width", tile)) != tile:
        raise MediaBatchError(f"the tiling processor needs square tiles, got size {size}")
    cap = max_image_pixels()
    # Pillow refuses an image past twice ``Image.MAX_IMAGE_PIXELS`` with DecompressionBombError, not an OSError.
    errors = (UnidentifiedImageError, DecompressionBombError, OSError, ValueError)
    try:
        # Opening reads only the header: the size is known before any pixel is decoded.
        image = Image.open(io.BytesIO(data))
    except errors as error:
        raise MediaBatchError(f"could not decode image {index} ({type(error).__name__})") from None
    width, height = image.size
    if cap and width * height > cap:
        raise MediaBatchError(
            f"image {index} is {width}x{height} ({width * height} pixels), over the sampler's {cap} pixel cap "
            f"({_MAX_IMAGE_PIXELS_ENV})"
        )
    try:
        image.load()
    except errors as error:
        raise MediaBatchError(f"could not decode image {index} ({type(error).__name__})") from None
    # Like Hugging Face's processor, conversion keeps a transparent image's alpha to blend it below.
    blend = bool(settings.get("do_convert_rgb", True)) and image.has_transparency_data
    if settings.get("do_convert_rgb", True):
        image = image.convert("RGBA" if blend else "RGB")
    if image.mode != ("RGBA" if blend else "RGB"):
        raise MediaBatchError(f"image {index} is {image.mode}, not RGB")
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    pixels = pixels.reshape(image.height, image.width, len(image.mode))
    if blend:
        pixels = composite_on_checkerboard(pixels)
    tiles, grid = tile_image(pixels.to(torch.float32), tile)
    if settings.get("do_rescale", True):
        tiles = tiles * float(settings.get("rescale_factor", 1 / 255))
    if settings.get("do_normalize", True):
        mean = torch.tensor(settings.get("image_mean", [0.5] * 3), dtype=torch.float32)
        std = torch.tensor(settings.get("image_std", [0.5] * 3), dtype=torch.float32)
        tiles = (tiles - mean) / std
    return tiles, grid
