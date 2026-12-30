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

"""Inkling 2 images that cross SP windows keep their window offset through the RL pipeline's engine kwargs.

``run_pipeline`` forwards only its allowlisted keys to the engine (``_engine_forward_kwargs``). A window of a packed
call whose image starts before it, or runs past its end, carries ``image_window_token_offset`` from ``token_shard``;
dropped there, ``_merge_images`` takes the image's rows from its first and refuses the window ("N image pad tokens
for M image tokens"). At SP 2 and 8, each window's engine kwargs give the first decoder layer the unsharded call's
rows at the same positions. CPU only.
"""

import pytest
import torch

from arctic_platform.common.packing import IMAGE_TOKEN_TYPE
from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing import pad_packed_microbatch
from arctic_platform.common.packing import token_shard
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_TOKEN_ID
from arctic_platform.rl.processors.pipeline import _engine_forward_kwargs
from arctic_platform.testing_utils import torch_assert_close
from tests.common.test_media_spec_inkling2 import packing_batch
from tests.model.test_inkling2_media_pipeline import SPEC
from tests.model.test_inkling2_media_pipeline import pipeline_model
from tests.model.test_inkling2_vision import first_layer_input

# 24 tokens: image 0 at [2, 8), image 1 at [11, 13), image 2 at [14, 18). At SP 2 image 1 runs past window 0's end
# and starts before window 1; at SP 8 (windows of 3) image 0 crosses 3 and 6, image 1 crosses 12, image 2 crosses 15.
LAYOUT = [("text", 2), ("image", [1, 2, 3]), ("text", 3), ("image", [1, 1, 2]), ("text", 1)] + [
    ("image", [1, 2, 2]),
    ("text", 6),
]
SPANS = [(2, 8), (11, 13), (14, 18)]


def crossing_call(shard_count):
    call, metadata = pack_microbatch(packing_batch([LAYOUT]), spec=SPEC, spatial_merge_size=1)
    call, metadata = pad_packed_microbatch(call, metadata, shard_count, spec=SPEC)
    assert metadata.padded_tokens == 24
    call["pixel_values"] = torch.rand(call["pixel_values"].shape, generator=torch.Generator().manual_seed(11))
    # Text ids in the tiny vocabulary, the image pads Inkling 2's pad id: the pipeline does not forward
    # mm_token_type_ids, so the model finds the pads by id, as in a real call.
    pads = call["mm_token_type_ids"] == IMAGE_TOKEN_TYPE
    call["input_ids"] = torch.where(pads, INKLING2_IMAGE_TOKEN_ID, call["input_ids"] % 50)
    return call, metadata


def engine_inputs(call):
    """What ``run_pipeline`` hands the engine of this call (or window)."""
    keys = ("input_ids", "position_ids", "pixel_values", "image_grid_thw", "mm_token_type_ids")
    batch = {key: call[key] for key in keys}
    if "image_window_token_offset" in call:
        batch["image_window_token_offset"] = call["image_window_token_offset"]
    return _engine_forward_kwargs(batch, {})


@pytest.mark.parametrize("shard_count", [2, 8])
def test_each_window_keeps_its_offset_and_the_unsharded_rows(shard_count):
    call, metadata = crossing_call(shard_count)
    model = pipeline_model()
    with torch.no_grad():
        whole = first_layer_input(model, **engine_inputs(call))
    width = metadata.padded_tokens // shard_count
    crossed = 0
    for rank in range(shard_count):
        start, end = rank * width, (rank + 1) * width
        window = token_shard(call, metadata, shard_count, rank, spec=SPEC, spatial_merge_size=1)
        held = [(s, e) for s, e in SPANS if s < end and e > start]
        crossed += any(s < start or e > end for s, e in held)
        inputs = engine_inputs(window)
        with torch.no_grad():
            rows = first_layer_input(model, **inputs)
        assert inputs["image_window_token_offset"].tolist() == [max(start - held[0][0], 0) if held else 0]
        # A window's tower encodes only the images it holds; float32 reorder noise reaches ~5e-6 at SP 8.
        torch_assert_close(rows, whole[:, start:end], atol=1e-5, rtol=0)
    assert crossed >= 2


def test_qwen_vl_calls_forward_no_window_offset():
    batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long), "pixel_values": torch.zeros(4, 8)}
    assert "image_window_token_offset" not in _engine_forward_kwargs(batch, {})
