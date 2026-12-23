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

"""Inkling 2 images sent as bytes become 40x40 tiles on CPU, without vLLM."""

import io
import json
import math
import os
import sys

import pytest
import torch
from PIL import Image

from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.packing import MediaPreprocessor
from arctic_platform.common.packing import MediaProcessing
from arctic_platform.common.packing import check_media
from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing.tiles import tile_processing
from arctic_platform.testing_utils import torch_assert_equal

SPEC = media_spec_for("inkling2")
SIZES = [(80, 120), (41, 79), (400, 40), (40, 400), (1, 97), (40, 40), (1024, 768)]


@pytest.fixture
def model_path(tmp_path):
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "image_processor": {
                    "do_convert_rgb": True,
                    "do_normalize": True,
                    "do_rescale": True,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_processor_type": "Inkling2ImageProcessor",
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 1 / 255,
                    "size": {"height": 40, "width": 40},
                },
                "image_token": "<|unused_200054|>",
            }
        )
    )
    return str(tmp_path)


def _png(height, width, seed=0):
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(0, 256, (height, width, 3), dtype=torch.uint8, generator=generator)
    buffer = io.BytesIO()
    Image.fromarray(pixels.numpy()).save(buffer, format="PNG")
    return pixels, torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)


def _expected_tiles(pixels, rescale=1 / 255, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    """Tile (r, c) holds pixels [40r, 40r + 40) x [40c, 40c + 40), past the image the processor's -1 fill, all
    rescaled and normalized (by default to [-1, 1]) in float32, one operation at a time as the processor does, so
    the values are bit-exact (and so is their bf16 rounding)."""
    height, width, _ = pixels.shape
    rows, cols = math.ceil(height / 40), math.ceil(width / 40)
    padded = torch.full((rows * 40, cols * 40, 3), -1.0, dtype=torch.float32)
    padded[:height, :width] = pixels.float()
    mean, std = torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)
    normalized = (padded * float(rescale) - mean) / std
    tiles = torch.empty(rows * cols, 40, 40, 3)
    for r in range(rows):
        for c in range(cols):
            tiles[r * cols + c] = normalized[40 * r : 40 * r + 40, 40 * c : 40 * c + 40]
    return tiles


@pytest.mark.parametrize("size", SIZES, ids=[f"{h}x{w}" for h, w in SIZES])
def test_image_bytes_become_raster_tiles_without_vllm(model_path, size, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)  # importing vLLM would fail
    pixels, data = _png(*size)
    grid = [1, math.ceil(size[0] / 40), math.ceil(size[1] / 40)]
    tokens = math.prod(grid)
    batch = {
        "input_ids": torch.tensor([[1, 200005] + [200054] * tokens + [2]]),
        "image_bytes": [data],
        "image_row_ids": torch.tensor([0]),
    }
    out = MediaPreprocessor(model_path, SPEC, dtype=torch.float32)(batch)
    assert "image_bytes" not in out
    assert out["image_grid_thw"].tolist() == [grid]
    assert tuple(out["pixel_values"].shape) == (tokens, 40, 40, 3)
    torch_assert_equal(out["pixel_values"], _expected_tiles(pixels))
    check_media(out, 1, spec=SPEC, spatial_merge_size=1)


def test_several_images_and_the_real_processor_config():
    model_path = os.environ.get("INKLING2_CHECKPOINT_DIR", "")
    if not os.path.isfile(os.path.join(model_path, "processor_config.json")):
        pytest.skip("set INKLING2_CHECKPOINT_DIR to a checkpoint's non-weight files to run this")
    (p1, d1), (p2, d2) = _png(41, 79, 1), _png(40, 40, 2)
    out = MediaPreprocessor(model_path, SPEC, dtype=torch.bfloat16)(
        {"image_bytes": [d1, d2], "image_row_ids": torch.tensor([0, 0])}
    )
    assert out["image_grid_thw"].tolist() == [[1, 2, 2], [1, 1, 1]]
    assert out["pixel_values"].dtype == torch.bfloat16
    settings = tile_processing(model_path)
    norm = dict(rescale=settings["rescale_factor"], mean=settings["image_mean"], std=settings["image_std"])
    expected = torch.cat([_expected_tiles(p1, **norm), _expected_tiles(p2, **norm)])
    # The processor builds float32 values and casts them once, so they are the bf16 rounding of the float32 ones.
    torch_assert_equal(out["pixel_values"], expected.to(torch.bfloat16))


def test_video_bytes_to_inkling2_are_refused_by_name(model_path):
    with pytest.raises(
        MediaBatchError, match=r"inkling2 takes \['image'\] media, not video_bytes \(it takes no video"
    ):
        MediaPreprocessor(model_path, SPEC)({"video_bytes": [b"x"], "video_row_ids": torch.tensor([0])})


def test_undecodable_image_bytes_are_refused(model_path):
    with pytest.raises(MediaBatchError, match=r"could not decode image 0"):
        MediaPreprocessor(model_path, SPEC)({"image_bytes": [b"not a png"], "image_row_ids": torch.tensor([0])})


def test_decompression_bomb_image_bytes_are_refused(model_path, monkeypatch):
    # Pillow raises DecompressionBombError (not an OSError) for an image over twice MAX_IMAGE_PIXELS.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 40 * 40)
    _, data = _png(120, 120)
    with pytest.raises(MediaBatchError, match=r"could not decode image 0 \(DecompressionBombError\)"):
        MediaPreprocessor(model_path, SPEC)({"image_bytes": [data], "image_row_ids": torch.tensor([0])})


def _png_header(height, width):
    """A PNG whose header states ``height x width`` RGB pixels and whose data is one empty chunk: Pillow reads the
    size without decoding (or allocating) any pixel."""
    import struct
    import zlib

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")


def test_an_image_over_the_sampler_pixel_cap_is_refused_from_its_header(model_path, monkeypatch):
    # 60000 x 3000 pixels: 180M, just over vLLM's default VLLM_MAX_IMAGE_PIXELS and under Pillow's bomb cap here.
    monkeypatch.delenv("VLLM_MAX_IMAGE_PIXELS", raising=False)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)
    data = _png_header(60000, 3000)
    with pytest.raises(MediaBatchError, match=r"image 0 is 3000x60000 \(180000000 pixels\), over the sampler's "):
        MediaPreprocessor(model_path, SPEC)({"image_bytes": [data], "image_row_ids": torch.tensor([0])})


def test_the_pixel_cap_follows_the_sampler_setting(model_path, monkeypatch):
    monkeypatch.setenv("VLLM_MAX_IMAGE_PIXELS", str(40 * 41 - 1))
    _, data = _png(41, 40)
    with pytest.raises(MediaBatchError, match=r"image 0 is 40x41 \(1640 pixels\), over the sampler's 1639 pixel cap"):
        MediaPreprocessor(model_path, SPEC)({"image_bytes": [data], "image_row_ids": torch.tensor([0])})
    monkeypatch.setenv("VLLM_MAX_IMAGE_PIXELS", str(40 * 41))
    out = MediaPreprocessor(model_path, SPEC)({"image_bytes": [data], "image_row_ids": torch.tensor([0])})
    assert out["image_grid_thw"].tolist() == [[1, 2, 1]]


@pytest.mark.parametrize(
    "image_io", [{"image_mode": "RGBA"}, {"rgba_background_color": [0, 0, 0]}, {"image_backend": "pil"}]
)
def test_media_io_kwargs_that_leave_the_sampler_pixels_unchanged_are_taken(model_path, image_io):
    # The sampler's Inkling 2 processor decodes each item's original bytes again, whatever mode vLLM decoded it in.
    pixels, data = _png(41, 79)
    processing = MediaProcessing(media_io_kwargs={"image": image_io})
    out = MediaPreprocessor(model_path, SPEC, processing, dtype=torch.float32)(
        {"image_bytes": [data], "image_row_ids": torch.tensor([0])}
    )
    torch_assert_equal(out["pixel_values"], _expected_tiles(pixels))


@pytest.mark.parametrize("video_io", [{"backend": "pynvvideocodec"}, {"num_frames": 8, "video_backend": "opencv"}])
def test_video_io_settings_do_not_change_image_tiles(model_path, video_io):
    pixels, data = _png(41, 79)
    out = MediaPreprocessor(
        model_path, SPEC, MediaProcessing(media_io_kwargs={"video": video_io}), dtype=torch.float32
    )({"image_bytes": [data], "image_row_ids": torch.tensor([0])})
    torch_assert_equal(out["pixel_values"], _expected_tiles(pixels))


@pytest.mark.parametrize(
    "processing, named",
    [
        (MediaProcessing(media_io_kwargs={"image": {"max_side": 512}}), r"media_io_kwargs\['image'\]\['max_side'\]"),
        (MediaProcessing(media_io_kwargs={"audio": {"sample_rate": 16000}}), r"media_io_kwargs\['audio'\]"),
        (MediaProcessing(mm_processor_kwargs={"max_pixels": 1 << 20}), r"mm_processor_kwargs\['max_pixels'\]"),
    ],
)
def test_media_settings_the_tiling_cannot_apply_are_refused_by_name(model_path, processing, named):
    _, data = _png(40, 40)
    with pytest.raises(
        MediaBatchError, match=r"the Inkling 2 tiling cannot apply the sampler's media settings " + named
    ):
        MediaPreprocessor(model_path, SPEC, processing)({"image_bytes": [data], "image_row_ids": torch.tensor([0])})
