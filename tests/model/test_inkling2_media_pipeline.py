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

"""An Inkling 2 image call built by the repository's own media pipeline reaches the vision tower right.

The images are two of ``tests/common/fixtures/inkling2_hf_parity``'s: ``rgb_41x79`` (non-square, 2x2 tiles) and
``rgb_40x40`` (square, one tile), whose goldens hold every value Hugging Face's ``Inkling2ImageProcessor`` gives
for them. Their PNG bytes go through ``MediaPreprocessor`` for the ``inkling2`` spec, the ids are each image's
marker then its pads (``inkling2_image_ids``), and ``pack_microbatch`` packs the call; the model gets the keys the
RL pipeline forwards to the engine (``input_ids``, ``position_ids``, ``pixel_values``, ``image_grid_thw``). The
model is the tiny Inkling 2 with a 40 px-tile tower (20 px patches, 2x2 merge) of small random weights. CPU only.
"""

import importlib.util
import os

import numpy as np
import pytest
import torch

from arctic_platform.common.packing import MediaPreprocessor
from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_MARKER_ID
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_TOKEN_ID
from arctic_platform.common.packing.media_spec import inkling2_image_ids
from arctic_platform.common.packing.mrope import IMAGE_TOKEN_TYPE
from tests.model.test_inkling2_vision import first_layer_input

FIXTURES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common", "fixtures")
FIXTURES = os.path.join(FIXTURES, "inkling2_hf_parity")
SPEC = media_spec_for("inkling2")
# A tower over 40x40 tiles: 20 px patches, each token a 2x2 block of them, as the checkpoint's.
VISION = dict(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    mlp_ratio=2.0,
    native_patch_size=20,
    adapter_merge_size=2,
    posemb_grid_size=4,
    projection_hidden_dim=48,
    projector_bias=False,
    layer_norm_eps=1e-5,
)
# Room for the real marker and pad ids; text takes ids below 1000.
VOCAB = INKLING2_IMAGE_TOKEN_ID + 10
IMAGES = ("rgb_41x79", "rgb_40x40")


def _load_generator():
    path = os.path.join(FIXTURES, "make_goldens.py")
    spec = importlib.util.spec_from_file_location("inkling2_make_goldens", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load_generator()


def hf_tiles(name):
    """Hugging Face's processor output for the fixture image ``name``: ``[tiles, 40, 40, 3]`` and its grid."""
    with np.load(GEN.GOLDENS, allow_pickle=False) as data:
        return torch.from_numpy(data[f"{name}/values"]), torch.from_numpy(data[f"{name}/grid"])


def image_bytes(name):
    index = [image[0] for image in GEN.IMAGES].index(name)
    _, height, width, mode = GEN.IMAGES[index]
    encoded = GEN.encode(GEN.build_image(index, height, width, mode))
    return torch.frombuffer(bytearray(encoded), dtype=torch.uint8)


def pipeline_model():
    from tests.model.test_inkling2_training import tiny_model

    torch.manual_seed(0)
    model = tiny_model(
        vision_config=VISION, image_token_id=INKLING2_IMAGE_TOKEN_ID, vocab_size=VOCAB, unpadded_vocab_size=VOCAB
    )
    with torch.no_grad():
        for parameter in model.model.visual.parameters():
            parameter.normal_(std=0.3)
    return model.eval()


def image_row(names, text, generator):
    """One row's ids: text, then per image its marker and pads (as the engine expands it) and more text."""
    ids = [torch.randint(1, 1000, (text,), generator=generator)]
    for name in names:
        tiles = int(hf_tiles(name)[1].prod())
        ids.append(torch.tensor(inkling2_image_ids(tiles)))
        ids.append(torch.randint(1, 1000, (text,), generator=generator))
    return torch.cat(ids)


def pipeline_call(rows):
    """``rows`` (lists of fixture image names) as a packed call: the images' bytes through ``MediaPreprocessor``,
    then ``pack_microbatch``. Gives the call and its metadata."""
    generator = torch.Generator().manual_seed(7)
    ids = [image_row(names, 3, generator) for names in rows]
    width = max(len(row) for row in ids)
    batch = {
        "input_ids": torch.zeros(len(rows), width, dtype=torch.long),
        "attention_mask": torch.zeros(len(rows), width, dtype=torch.long),
        "position_ids": torch.zeros(len(rows), width, dtype=torch.long),
    }
    for index, row in enumerate(ids):
        batch["input_ids"][index, : len(row)] = row
        batch["attention_mask"][index, : len(row)] = 1
        batch["position_ids"][index, : len(row)] = torch.arange(len(row))
    pads = batch["input_ids"] == SPEC.placeholder_ids({"image_token_id": INKLING2_IMAGE_TOKEN_ID})["image"]
    batch["mm_token_type_ids"] = pads.long() * IMAGE_TOKEN_TYPE
    batch["image_bytes"] = [image_bytes(name) for names in rows for name in names]
    batch["image_row_ids"] = torch.tensor([index for index, names in enumerate(rows) for _ in names])
    batch = MediaPreprocessor(FIXTURES, SPEC, dtype=torch.float32)(batch)
    return pack_microbatch(batch, spec=SPEC, spatial_merge_size=1)


def model_inputs(call):
    """The call's keys the RL pipeline forwards to the engine."""
    return {key: call[key] for key in ("input_ids", "position_ids", "pixel_values", "image_grid_thw") if key in call}


class _TowerInput:
    def __init__(self, tower):
        self.calls = []
        self.handle = tower.register_forward_pre_hook(self.record)

    def record(self, _module, args):
        self.calls.append(tuple(arg.clone() for arg in args))


def test_pipeline_images_reach_the_tower_as_hf_processes_them():
    model = pipeline_model()
    call, _ = pipeline_call([IMAGES])
    tower = model.model.visual
    recorder = _TowerInput(tower)
    try:
        with torch.no_grad():
            hidden = first_layer_input(model, **model_inputs(call))[0]
    finally:
        recorder.handle.remove()
    assert len(recorder.calls) == 1
    pixel_values, grids = recorder.calls[0]
    # The tiles are Hugging Face's: [tiles, 40, 40, 3] (HWC, RGB), within the goldens' 1e-6.
    expected = [hf_tiles(name) for name in IMAGES]
    torch.testing.assert_close(grids, torch.cat([grid for _, grid in expected]), rtol=0, atol=0)
    hf_values = torch.cat([values for values, _ in expected])
    assert pixel_values.shape == hf_values.shape == (5, 40, 40, 3)
    # Image pixels rescale and normalize to [-1, 1]; the tiles' padding is filled with -1 before rescaling, as
    # Hugging Face's processor pads, so it sits at (-1 / 255 - 0.5) / 0.5.
    pad_value = (-1 / 255 - 0.5) / 0.5
    assert pixel_values.max() <= 1
    assert torch.isclose(pixel_values[pixel_values < -1], torch.tensor(pad_value)).all()
    torch.testing.assert_close(pixel_values, hf_values, rtol=0, atol=1e-6)

    ids = call["input_ids"][0]
    with torch.no_grad():
        text = model.model.embed_norm(model.model.embed_tokens(ids))
        # Each image's tower outputs, the image run alone (attention never crosses images).
        alone = [tower(values, grid) for values, grid in expected]
    markers = (ids == INKLING2_IMAGE_MARKER_ID).nonzero().flatten()
    assert len(markers) == len(IMAGES)
    # The marker is an ordinary token: its normalized embedding, no tower output.
    torch.testing.assert_close(hidden[markers], text[markers], rtol=0, atol=0)
    pads = ids == INKLING2_IMAGE_TOKEN_ID
    torch.testing.assert_close(hidden[~pads], text[~pads], rtol=0, atol=0)
    # Each image's outputs on its own pads: the run right after its marker.
    for marker, outputs in zip(markers.tolist(), alone):
        span = slice(marker + 1, marker + 1 + outputs.shape[0])
        assert pads[span].all() and not pads[span.stop]
        # One image alone or with the other in the tower's call: float32 summation order only.
        torch.testing.assert_close(hidden[span], outputs, rtol=0, atol=1e-5)


def test_pipeline_images_over_packed_rows_land_on_their_rows():
    """Two packed rows, an image each: each image's outputs on its own row's pads, in order."""
    model = pipeline_model()
    call, metadata = pipeline_call([IMAGES[:1], IMAGES[1:]])
    with torch.no_grad():
        hidden = first_layer_input(model, **model_inputs(call))[0]
        features = model.model.visual(call["pixel_values"], call["image_grid_thw"])
    ids = call["input_ids"][0]
    pads = ids == INKLING2_IMAGE_TOKEN_ID
    torch.testing.assert_close(hidden[pads], features, rtol=0, atol=0)
    boundaries = metadata.cu_seqlens.tolist()
    per_row = [int(pads[start:end].sum()) for start, end in zip(boundaries[:-1], boundaries[1:])]
    assert per_row == [int(hf_tiles(name)[1].prod()) for name in IMAGES]


@pytest.mark.parametrize("name", IMAGES)
def test_fixture_images_are_what_the_goldens_hold(name):
    """The PNG bytes this test sends decode to the goldens' images (the generator and goldens agree)."""
    out = MediaPreprocessor(FIXTURES, SPEC, dtype=torch.float32)({"image_bytes": [image_bytes(name)]})
    values, grid = hf_tiles(name)
    torch.testing.assert_close(out["image_grid_thw"], grid, rtol=0, atol=0)
    torch.testing.assert_close(out["pixel_values"], values, rtol=0, atol=1e-6)
