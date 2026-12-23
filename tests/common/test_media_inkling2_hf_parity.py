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

"""Arctic's Inkling 2 image tiling matches Hugging Face's ``Inkling2ImageProcessor``.

The goldens in ``fixtures/inkling2_hf_parity/goldens.npz`` were made by ``make_goldens.py`` there. That script ran
Hugging Face's processor on seeded images, configured from the checkpoint's ``processor_config.json`` (vendored next
to it). This test rebuilds the same images, sends their PNG bytes through ``MediaPreprocessor`` for the ``inkling2``
spec, and compares with the goldens: grids and shapes equal, values within 1e-6. It needs no network, GPU, weights,
or a transformers with Inkling 2 in it.
"""

import importlib.util
import os

import numpy as np
import pytest
import torch

from arctic_platform.common.packing import MediaPreprocessor
from arctic_platform.common.packing import media_spec_for
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "inkling2_hf_parity")
SPEC = media_spec_for("inkling2")
ATOL = 1e-6


def _load_generator():
    spec = importlib.util.spec_from_file_location("inkling2_make_goldens", os.path.join(FIXTURES, "make_goldens.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load_generator()


@pytest.fixture(scope="module")
def goldens():
    with np.load(GEN.GOLDENS, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _arctic(index, height, width, mode):
    """Arctic's float32 ``(pixel_values, image_grid_thw)`` for the image as PNG bytes."""
    encoded = GEN.encode(GEN.build_image(index, height, width, mode))
    image_kind = SPEC.kinds[0]
    preprocessor = MediaPreprocessor(FIXTURES, SPEC, dtype=torch.float32)
    out = preprocessor({"image_bytes": [torch.frombuffer(bytearray(encoded), dtype=torch.uint8)]})
    return out[image_kind.values_key], out[image_kind.grid_key]


def test_goldens_cover_every_image(goldens):
    assert goldens["names"].tolist() == [name for name, *_ in GEN.IMAGES]


@pytest.mark.parametrize(
    "index,name,height,width,mode",
    [(i, *image) for i, image in enumerate(GEN.IMAGES)],
    ids=[n for n, *_ in GEN.IMAGES],
)
def test_matches_hf_processor(goldens, index, name, height, width, mode):
    values, grid = _arctic(index, height, width, mode)
    torch_assert_equal(grid, torch.from_numpy(goldens[f"{name}/grid"]), msg=f"{name}: image_grid_thw")
    assert list(values.shape) == goldens[f"{name}/shape"].tolist(), f"{name}: pixel_values shape"
    if f"{name}/values" in goldens:
        torch_assert_close(values, torch.from_numpy(goldens[f"{name}/values"]), rtol=0, atol=ATOL, msg=name)
    else:
        picked = torch.from_numpy(GEN.samples(tuple(values.shape), index))
        sampled = torch.from_numpy(goldens[f"{name}/sampled"])
        torch_assert_close(values.reshape(-1)[picked], sampled, rtol=0, atol=ATOL, msg=f"{name}: sampled values")
        # Each sum covers one token's 4800 values in [-1, 1]; an error of 1e-6 in each moves a sum, or a sum of
        # squares, by at most twice that per value, so this bound still catches one value off by 1e-2.
        bound = 2 * ATOL * values[0].numel()
        checksum = torch.from_numpy(GEN.checksums(values.numpy()))
        expected = torch.from_numpy(goldens[f"{name}/checksum"])
        torch_assert_close(checksum, expected, rtol=0, atol=bound, msg=f"{name}: per-token checksums")
