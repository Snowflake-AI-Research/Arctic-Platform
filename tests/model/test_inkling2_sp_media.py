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

"""Sequence-parallel windows of an Inkling 2 image call: each window's image pads get the unsharded call's rows.

``token_shard`` gives each window the images whose tokens sit inside it, whole (and refuses one that straddles a
boundary). One packed call with two images (built by the media pipeline, as in ``test_inkling2_media_pipeline``) is
sharded two ways; each window runs through the model's media merge on its own, and its rows at the first decoder
layer equal the unsharded call's at the same positions. A window with no image gets zero tiles. CPU only.
"""

import pytest
import torch

from arctic_platform.common.packing import pad_packed_microbatch
from arctic_platform.common.packing import token_shard
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_TOKEN_ID
from tests.model.test_inkling2_media_pipeline import IMAGES
from tests.model.test_inkling2_media_pipeline import SPEC
from tests.model.test_inkling2_media_pipeline import model_inputs
from tests.model.test_inkling2_media_pipeline import pipeline_call
from tests.model.test_inkling2_media_pipeline import pipeline_model
from tests.model.test_inkling2_vision import first_layer_input

# One row of 16 tokens: text [0, 3), image 0's marker at 3 and pads [4, 8), text [8, 11), image 1's marker at 11 and
# pad 12, text [13, 16). Two windows meet at 8; four at 4, 8 and 12: no boundary cuts an image's pads.
SHARD_COUNTS = (2, 4)
# The images each window holds, per shard count.
WINDOW_IMAGES = {2: [[0], [1]], 4: [[], [0], [], [1]]}


@pytest.mark.parametrize("shard_count", SHARD_COUNTS)
def test_sp_windows_get_the_unsharded_rows(shard_count):
    model = pipeline_model()
    call, metadata = pipeline_call([IMAGES])
    call, metadata = pad_packed_microbatch(call, metadata, shard_count, spec=SPEC)
    assert metadata.padded_tokens == 16
    with torch.no_grad():
        whole = first_layer_input(model, **model_inputs(call))[0]
    pads = call["input_ids"][0] == INKLING2_IMAGE_TOKEN_ID
    window_tokens = metadata.padded_tokens // shard_count
    held = []
    for index in range(shard_count):
        window = token_shard(call, metadata, shard_count, index, spec=SPEC, spatial_merge_size=1)
        held.append(window["image_grid_thw"].tolist())
        with torch.no_grad():
            rows = first_layer_input(model, **model_inputs(window))[0]
        span = slice(index * window_tokens, (index + 1) * window_tokens)
        window_pads = pads[span]
        assert torch.equal(window["input_ids"][0], call["input_ids"][0, span])
        # Text rows are the normalized embeddings on both sides.
        torch.testing.assert_close(rows[~window_pads], whole[span][~window_pads], rtol=0, atol=0)
        # Pad rows: the window's own images through the tower, which the whole call runs with the other image too;
        # images never attend to each other, so only float32 summation order differs.
        torch.testing.assert_close(rows[window_pads], whole[span][window_pads], rtol=0, atol=1e-5)
    grids = [[1, 2, 2], [1, 1, 1]]
    assert held == [[grids[image] for image in images] for images in WINDOW_IMAGES[shard_count]]
