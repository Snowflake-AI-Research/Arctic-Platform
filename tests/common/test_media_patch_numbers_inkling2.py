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

"""Inkling 2 patch numbers (``arange(patches)[:, None]``) go through the row and window helpers as its pixels do.

A caller may hold a request's pixels once and move only the patch numbers through these helpers, gathering the
pixels afterwards. The numbers must select the same rows, windows and spans as the 4800-value pixel rows they
stand for.
"""

import dataclasses
import math

import pytest
import torch

from arctic_platform.common.packing import IMAGE_MEDIA
from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.packing import check_media
from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing import media_token_spans
from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing import pad_packed_microbatch
from arctic_platform.common.packing import select_media_rows
from arctic_platform.common.packing import token_shard
from arctic_platform.common.packing import window_media
from arctic_platform.common.packing.mrope import IMAGE_TOKEN_TYPE
from arctic_platform.common.packing.mrope import TEXT_TOKEN_TYPE

SPEC = media_spec_for("inkling2")

# Two image rows of different tile counts, with a text-only row between them.
ROWS = [
    [("text", 2), ("image", [1, 2, 3]), ("text", 2)],  # row 0 [0, 10): image 0 (6 tiles) at [2, 8)
    [("text", 4)],  # row 1 [10, 14)
    [("image", [1, 1, 2]), ("text", 2)],  # row 2 [14, 18): image 1 (2 tiles) at [14, 16)
]
GRIDS = [[1, 2, 3], [1, 1, 2]]
ROW_IDS = [0, 2]
TOKENS = sum(math.prod(grid) for grid in GRIDS)


def tiles() -> torch.Tensor:
    """Float tile values ``[tokens, 40, 40, 3]``, each tile filled with its own patch number."""
    return torch.arange(TOKENS, dtype=torch.float32).reshape(-1, 1, 1, 1).expand(TOKENS, 40, 40, 3).contiguous()


def patch_numbers() -> torch.Tensor:
    return torch.arange(TOKENS).unsqueeze(1)


def media_with(values: torch.Tensor) -> dict:
    return {
        IMAGE_MEDIA.values_key: values,
        IMAGE_MEDIA.grid_key: torch.tensor(GRIDS, dtype=torch.long),
        IMAGE_MEDIA.row_ids_key: torch.tensor(ROW_IDS, dtype=torch.long),
    }


def packed_types(rows) -> tuple:
    types, cu = [], [0]
    for row in rows:
        for piece, size in row:
            count = size if piece == "text" else math.prod(size)
            types.extend([TEXT_TOKEN_TYPE if piece == "text" else IMAGE_TOKEN_TYPE] * count)
        cu.append(len(types))
    return torch.tensor(types, dtype=torch.long).unsqueeze(0), torch.tensor(cu, dtype=torch.int32)


def numbers_of(values: torch.Tensor) -> list:
    """The patch number each selected row carries: a tile's fill value, or the number itself."""
    return values.flatten(1)[:, 0].to(torch.long).tolist()


def assert_same_media(from_tiles: dict, from_numbers: dict) -> None:
    assert from_tiles[IMAGE_MEDIA.values_key].shape[1:] == (40, 40, 3)
    assert from_numbers[IMAGE_MEDIA.values_key].shape[1:] == (1,)
    assert from_numbers[IMAGE_MEDIA.values_key].dtype == torch.long
    assert numbers_of(from_tiles[IMAGE_MEDIA.values_key]) == numbers_of(from_numbers[IMAGE_MEDIA.values_key])
    for key in (IMAGE_MEDIA.grid_key, IMAGE_MEDIA.row_ids_key):
        assert torch.equal(from_tiles[key], from_numbers[key])


def test_check_media_takes_tiles_and_their_patch_numbers():
    check_media(media_with(tiles()), len(ROWS), spec=SPEC, spatial_merge_size=1)
    check_media(media_with(patch_numbers()), len(ROWS), spec=SPEC, spatial_merge_size=1)
    check_media(media_with(patch_numbers().to(torch.int32)), len(ROWS), spec=SPEC, spatial_merge_size=1)


@pytest.mark.parametrize("index", [[0, 1, 2], [2, 0], [1], [2], [0, 0]])
def test_select_media_rows_is_the_same_on_patch_numbers(index):
    index = torch.tensor(index)
    from_tiles = select_media_rows(media_with(tiles()), index, len(ROWS), spec=SPEC, spatial_merge_size=1)
    from_numbers = select_media_rows(media_with(patch_numbers()), index, len(ROWS), spec=SPEC, spatial_merge_size=1)
    assert_same_media(from_tiles, from_numbers)


def test_select_media_rows_on_patch_numbers_gathers_the_pixels():
    pixels = tiles()
    index = torch.tensor([2, 0])
    numbers = select_media_rows(media_with(patch_numbers()), index, len(ROWS), spec=SPEC, spatial_merge_size=1)
    gathered = pixels[numbers[IMAGE_MEDIA.values_key][:, 0]]
    direct = select_media_rows(media_with(pixels), index, len(ROWS), spec=SPEC, spatial_merge_size=1)
    assert torch.equal(gathered, direct[IMAGE_MEDIA.values_key])
    assert numbers[IMAGE_MEDIA.values_key][:, 0].tolist() == [6, 7, 0, 1, 2, 3, 4, 5]


def test_media_token_spans_is_the_same_on_patch_numbers():
    types, cu = packed_types(ROWS)
    from_tiles = media_token_spans(media_with(tiles()), IMAGE_MEDIA, types, cu, 1, spec=SPEC)
    from_numbers = media_token_spans(media_with(patch_numbers()), IMAGE_MEDIA, types, cu, 1, spec=SPEC)
    assert from_tiles.tolist() == from_numbers.tolist() == [[2, 8], [14, 16]]


@pytest.mark.parametrize("window", [(0, 10), (10, 14), (14, 18), (0, 18), (0, 8), (8, 18)])
def test_window_media_is_the_same_on_patch_numbers(window):
    types, cu = packed_types(ROWS)
    from_tiles = window_media(media_with(tiles()), types, cu, window, spec=SPEC, spatial_merge_size=1)
    from_numbers = window_media(media_with(patch_numbers()), types, cu, window, spec=SPEC, spatial_merge_size=1)
    assert_same_media(from_tiles, from_numbers)


def test_a_straddle_is_windowed_the_same_on_patch_numbers():
    types, cu = packed_types(ROWS)
    from_tiles = window_media(media_with(tiles()), types, cu, (0, 5), spec=SPEC, spatial_merge_size=1)
    from_numbers = window_media(media_with(patch_numbers()), types, cu, (0, 5), spec=SPEC, spatial_merge_size=1)
    assert_same_media(from_tiles, from_numbers)
    assert (
        from_tiles["image_window_token_offset"].tolist() == from_numbers["image_window_token_offset"].tolist() == [0]
    )
    refusing = dataclasses.replace(SPEC, items_may_cross_windows=False)
    for values in (tiles(), patch_numbers()):
        with pytest.raises(MediaBatchError, match=r"image 0"):
            window_media(media_with(values), types, cu, (0, 5), spec=refusing, spatial_merge_size=1)


def packing_batch(values: torch.Tensor) -> dict:
    types = [packed_types([row])[0][0] for row in ROWS]
    width, n = max(int(t.numel()) for t in types), len(ROWS)
    batch = {
        "input_ids": torch.zeros(n, width, dtype=torch.long),
        "position_ids": torch.zeros(n, width, dtype=torch.long),
        "attention_mask": torch.zeros(n, width, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(n, width, dtype=torch.long),
    }
    for index, row_types in enumerate(types):
        length = int(row_types.numel())
        batch["attention_mask"][index, :length] = 1
        batch["position_ids"][index, :length] = torch.arange(length)
        batch["mm_token_type_ids"][index, :length] = row_types
        batch["input_ids"][index, :length] = 1000 * index + torch.arange(length)
    batch.update(media_with(values))
    return batch


def test_token_shard_windows_are_the_same_on_patch_numbers():
    shards = 2
    sharded = []
    for values in (tiles(), patch_numbers()):
        packed, metadata = pad_packed_microbatch(
            *pack_microbatch(packing_batch(values), spec=SPEC, spatial_merge_size=1), shards, spec=SPEC
        )
        sharded.append([token_shard(packed, metadata, shards, i, spec=SPEC, spatial_merge_size=1) for i in range(2)])
    for from_tiles, from_numbers in zip(*sharded):
        assert_same_media(from_tiles, from_numbers)
        assert torch.equal(from_tiles["position_ids"], from_numbers["position_ids"])
    assert [numbers_of(w[IMAGE_MEDIA.values_key]) for w in sharded[1]] == [[0, 1, 2, 3, 4, 5], [6, 7]]


@pytest.mark.parametrize(
    "values",
    [torch.zeros(TOKENS, 4799), torch.zeros(TOKENS, 40, 40, 2), torch.zeros(TOKENS, 1), torch.zeros(TOKENS)],
    ids=["4799", "40x40x2", "float_patch_numbers", "flat"],
)
def test_float_rows_of_the_wrong_width_are_still_refused(values):
    with pytest.raises(MediaBatchError, match=r"inkling2 expects pixel_values rows of 4800 values"):
        check_media(media_with(values), len(ROWS), spec=SPEC, spatial_merge_size=1)
    with pytest.raises(MediaBatchError, match=r"inkling2 expects pixel_values rows of 4800 values"):
        select_media_rows(media_with(values), torch.tensor([0]), len(ROWS), spec=SPEC, spatial_merge_size=1)


@pytest.mark.parametrize(
    "values",
    [
        torch.arange(TOKENS),
        torch.arange(TOKENS * 2).reshape(TOKENS, 2),
        torch.arange(TOKENS).reshape(TOKENS, 1, 1),
        torch.zeros(TOKENS, 4800, dtype=torch.long),
        torch.zeros(TOKENS, 40, 40, 3, dtype=torch.uint8),
    ],
    ids=["flat", "two_per_patch", "three_dims", "long_4800", "uint8_tiles"],
)
def test_integer_values_not_one_number_per_patch_are_refused(values):
    with pytest.raises(MediaBatchError, match=r"inkling2 expects integer pixel_values to be patch numbers"):
        check_media(media_with(values), len(ROWS), spec=SPEC, spatial_merge_size=1)
    types, cu = packed_types(ROWS)
    with pytest.raises(MediaBatchError, match=r"patch numbers"):
        media_token_spans(media_with(values), IMAGE_MEDIA, types, cu, 1, spec=SPEC)


def test_patch_numbers_still_have_to_match_the_grids():
    with pytest.raises(MediaBatchError, match=r"pixel_values has 7 patches but image_grid_thw describes 8"):
        check_media(media_with(torch.arange(7).unsqueeze(1)), len(ROWS), spec=SPEC, spatial_merge_size=1)


def test_bool_values_are_not_patch_numbers():
    with pytest.raises(MediaBatchError, match=r"rows of 4800 values"):
        check_media(media_with(torch.zeros(TOKENS, 1, dtype=torch.bool)), len(ROWS), spec=SPEC, spatial_merge_size=1)
