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

"""The Inkling 2 media spec: 40x40 tiles counted in tokens, 4800-value pixel rows, 1-D positions, images only."""

import dataclasses
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from arctic_platform.common.packing import IMAGE_MEDIA
from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.packing import MediaStraddleError
from arctic_platform.common.packing import check_media
from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing import media_token_spans
from arctic_platform.common.packing import window_media
from arctic_platform.common.packing import window_offset_key
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_MARKER_ID
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_TOKEN_ID
from arctic_platform.common.packing.media_spec import INKLING2_PIXEL_ROW_WIDTH
from arctic_platform.common.packing.media_spec import inkling2_image_ids
from arctic_platform.common.packing.mrope import IMAGE_TOKEN_TYPE
from arctic_platform.common.packing.mrope import TEXT_TOKEN_TYPE
from arctic_platform.rl.processors.media import check_prepacked_media
from arctic_platform.rl.processors.media import packed_media_kwargs
from arctic_platform.rl.processors.media import split_engine_media

SPEC = media_spec_for("inkling2")

# (height, width) in pixels -> the processor's grid [1, ceil(H / 40), ceil(W / 40)].
IMAGE_SIZES = {
    "multiple_of_40": (80, 120),
    "one_pixel_over": (41, 79),
    "tall": (400, 40),
    "wide": (40, 400),
    "one_by_n": (1, 97),
    "single_tile": (40, 40),
    "large": (1024, 768),
}


def grid_for(height: int, width: int) -> list:
    return [1, math.ceil(height / 40), math.ceil(width / 40)]


def image_rows(grids, flat=True) -> torch.Tensor:
    tokens = sum(math.prod(grid) for grid in grids)
    shape = (tokens, INKLING2_PIXEL_ROW_WIDTH) if flat else (tokens, 40, 40, 3)
    return torch.zeros(shape)


def media_for(grids, row_ids, flat=True) -> dict:
    return {
        IMAGE_MEDIA.values_key: image_rows(grids, flat),
        IMAGE_MEDIA.grid_key: torch.tensor(grids, dtype=torch.long).reshape(-1, 3),
        IMAGE_MEDIA.row_ids_key: torch.tensor(row_ids, dtype=torch.long),
    }


def packed_types(rows) -> tuple:
    """Token types and cu_seqlens of packed rows, each row a list of ("text", n) / ("image", grid) pieces."""
    types, cu = [], [0]
    for row in rows:
        for piece, size in row:
            count = size if piece == "text" else math.prod(size)
            types.extend([TEXT_TOKEN_TYPE if piece == "text" else IMAGE_TOKEN_TYPE] * count)
        cu.append(len(types))
    return torch.tensor(types, dtype=torch.long).unsqueeze(0), torch.tensor(cu, dtype=torch.int32)


def test_registry_holds_both_position_kinds():
    qwen = media_spec_for("qwen4_exp")
    assert SPEC is not None and qwen is not None
    assert SPEC.position_kind == "1d" and qwen.position_kind == "mrope"
    assert SPEC.modalities == ("image",) and qwen.modalities == ("image", "video")
    assert SPEC.pixel_row_width == 4800 and qwen.pixel_row_width is None


@pytest.mark.parametrize(
    "config",
    [
        {"image_token_id": 7},
        {"text_config": {"image_token_id": 7}},
        SimpleNamespace(image_token_id=7),
        SimpleNamespace(text_config=SimpleNamespace(image_token_id=7)),
        PretrainedConfig(image_token_id=7),
    ],
    ids=["dict", "dict_text_config", "namespace", "namespace_text_config", "pretrained_config"],
)
def test_placeholder_read_from_config(config):
    assert SPEC.placeholder_ids(config) == {"image": 7}


def test_placeholder_defaults_to_the_processor_token():
    # The released config.json carries no image_token_id; its processor names <|unused_200054|>.
    assert INKLING2_IMAGE_TOKEN_ID == 200054
    assert SPEC.placeholder_ids({"model_type": "inkling2"}) == {"image": 200054}
    assert SPEC.spatial_merge_size({}) == 1


@pytest.mark.parametrize(
    "config", [{}, {"image_token_id": 7}, SimpleNamespace(text_config=SimpleNamespace(image_token_id=7))]
)
def test_a_sampling_prompt_marks_each_image_with_content_image(config):
    # vLLM 0.35.0's Inkling 2 processor targets <|content_image|> (200005) and appends the pads after it.
    assert INKLING2_IMAGE_MARKER_ID == 200005
    assert SPEC.sampling_placeholder_ids(config) == {"image": 200005}


def test_other_specs_sample_with_their_placeholder_ids():
    qwen = media_spec_for("qwen4_exp")
    assert qwen.prompt_placeholder_ids is None
    assert qwen.sampling_placeholder_ids({"image_token_id": 29, "video_token_id": 30}) == {"image": 29, "video": 30}


def test_an_image_in_a_training_batch_is_its_marker_then_one_pad_per_tile():
    assert inkling2_image_ids(1) == [200005, 200054]
    assert inkling2_image_ids(6) == [200005] + [200054] * 6
    assert inkling2_image_ids(2, pad_id=7) == [200005, 7, 7]
    with pytest.raises(ValueError, match="at least one tile"):
        inkling2_image_ids(0)


def test_placeholder_of_the_released_config():
    """The checkpoint's own config.json (``INKLING2_CHECKPOINT_DIR``: its non-weight files) has no image_token_id
    at top level or under text_config, so the spec gives the processor's 200054; loaded as a ``PretrainedConfig``
    too."""
    path = os.path.join(os.environ.get("INKLING2_CHECKPOINT_DIR", ""), "config.json")
    if not os.path.isfile(path):
        pytest.skip("set INKLING2_CHECKPOINT_DIR to an Inkling 2 checkpoint's non-weight files to run this")
    with open(path) as handle:
        config = json.load(handle)
    assert config["model_type"] == "inkling2"
    assert "image_token_id" not in config and "image_token_id" not in (config.get("text_config") or {})
    assert media_spec_for(config["model_type"]).placeholder_ids(config) == {"image": 200054}
    assert SPEC.placeholder_ids(PretrainedConfig(**config)) == {"image": 200054}


@pytest.mark.parametrize("size", list(IMAGE_SIZES.values()), ids=list(IMAGE_SIZES))
@pytest.mark.parametrize("flat", [True, False], ids=["rows_4800", "rows_40x40x3"])
def test_image_sizes_count_one_token_per_tile(size, flat):
    grid = grid_for(*size)
    tokens = int(SPEC.item_tokens(torch.tensor([grid]), SPEC.spatial_merge_size({}))[0])
    assert tokens == math.ceil(size[0] / 40) * math.ceil(size[1] / 40)
    media = media_for([grid], [0], flat)
    check_media(media, 1, spec=SPEC, spatial_merge_size=1)
    types, cu = packed_types([[("text", 3), ("image", grid), ("text", 2)]])
    spans = media_token_spans(media, IMAGE_MEDIA, types, cu, 1, spec=SPEC)
    assert spans.tolist() == [[3, 3 + tokens]]


def test_qwen_count_is_unchanged():
    qwen = media_spec_for("qwen4_exp")
    assert qwen.item_tokens(torch.tensor([[1, 4, 6]]), 2).tolist() == [6]
    assert SPEC.item_tokens(torch.tensor([[1, 4, 6]]), 1).tolist() == [24]


def test_several_images_start_middle_end_over_packed_rows():
    a, b, c, d = grid_for(41, 79), grid_for(40, 40), grid_for(1, 97), grid_for(80, 120)
    rows = [
        [("image", a), ("text", 4), ("image", b), ("text", 2), ("image", c)],
        [("text", 3), ("image", d), ("text", 1)],
    ]
    types, cu = packed_types(rows)
    media = media_for([a, b, c, d], [0, 0, 0, 1])
    spans = media_token_spans(media, IMAGE_MEDIA, types, cu, 1, spec=SPEC)
    assert spans.tolist() == [[0, 4], [8, 9], [11, 14], [17, 23]]
    kwargs = packed_media_kwargs(media, types, cu, SPEC, 1)
    first, second = int(cu[1]), int(cu[2]) - int(cu[1])
    expected = torch.cat([torch.arange(first), torch.arange(second)]).unsqueeze(0)
    assert torch.equal(kwargs["position_ids"], expected)
    assert kwargs["pixel_values"].shape == (4 + 1 + 3 + 6, 4800)


def test_wrong_pixel_rows_are_refused_by_name():
    grid = grid_for(80, 80)
    media = media_for([grid], [0])
    media["pixel_values"] = torch.zeros(4, 3 * 14 * 14 * 2)
    with pytest.raises(MediaBatchError, match=r"inkling2 expects pixel_values rows of 4800 values"):
        check_media(media, 1, spec=SPEC, spatial_merge_size=1)
    media["pixel_values"] = torch.zeros(3, 4800)
    with pytest.raises(
        MediaBatchError, match=r"pixel_values has 3 patches but image_grid_thw describes 4 \(inkling2\)"
    ):
        check_media(media, 1, spec=SPEC, spatial_merge_size=1)
    media["pixel_values"] = torch.zeros(4)
    with pytest.raises(MediaBatchError, match=r"inkling2 expects pixel_values rows of 4800"):
        check_media(media, 1, spec=SPEC, spatial_merge_size=1)


def test_placeholder_count_not_matching_grid_is_refused_by_name():
    grid = grid_for(80, 80)
    types, cu = packed_types([[("text", 2), ("image", [1, 1, 3]), ("text", 2)]])
    with pytest.raises(MediaBatchError, match=r"3 image tokens but image_grid_thw expands to 4 .*\(inkling2\)"):
        media_token_spans(media_for([grid], [0]), IMAGE_MEDIA, types, cu, 1, spec=SPEC)


def test_video_to_inkling2_is_refused_by_name():
    engine = SimpleNamespace(config=SimpleNamespace(model_type="inkling2"))
    batch = {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "pixel_values_videos": torch.zeros(4, 1176),
        "video_grid_thw": torch.tensor([[1, 2, 2]]),
    }
    with pytest.raises(ValueError, match=r"model_type 'inkling2' takes \['pixel_values'\] media.*no video"):
        split_engine_media(engine, batch)


def test_window_through_an_image_gets_the_whole_image_and_its_offset():
    """Inkling 2 opts in to items crossing windows: each window that holds some of an image's pads gets it whole,
    with how many of its tokens came before the window; the same spec without the opt-in refuses as before."""
    grid = grid_for(80, 120)  # 6 tokens at [2, 8)
    types, cu = packed_types([[("text", 2), ("image", grid), ("text", 4)]])
    media = media_for([grid], [0])
    first = window_media(media, types, cu, (0, 6), spec=SPEC, spatial_merge_size=1, boundaries=[0, 6, 12])
    second = window_media(media, types, cu, (6, 12), spec=SPEC, spatial_merge_size=1, boundaries=[0, 6, 12])
    for window, offset in ((first, 0), (second, 4)):
        assert window["image_grid_thw"].tolist() == [grid]
        assert torch.equal(window["pixel_values"], media["pixel_values"])
        assert window[window_offset_key(IMAGE_MEDIA)].tolist() == [offset]
    with pytest.raises(MediaStraddleError):
        window_media(
            media,
            types,
            cu,
            (0, 6),
            spec=dataclasses.replace(SPEC, items_may_cross_windows=False),
            spatial_merge_size=1,
            boundaries=[0, 6, 12],
        )
    whole = window_media(media, types, cu, (0, 8), spec=SPEC, spatial_merge_size=1, boundaries=[0, 8, 16])
    assert whole["image_grid_thw"].tolist() == [grid]
    empty = window_media(media, types, cu, (8, 16), spec=SPEC, spatial_merge_size=1, boundaries=[0, 8, 16])
    assert empty["image_grid_thw"].shape[0] == 0 and empty["pixel_values"].shape == (0, 4800)


def prepacked_batch(positions):
    grid = grid_for(40, 80)
    return {
        "input_ids": torch.zeros(1, 5, dtype=torch.long),
        "position_ids": positions,
        "pixel_values": torch.zeros(2, 4800),
        "image_grid_thw": torch.tensor([grid]),
    }


@pytest.mark.parametrize("positions", [torch.arange(5), torch.arange(5).unsqueeze(0)], ids=["T", "1xT"])
def test_prepacked_1d_positions_are_taken(positions):
    engine = SimpleNamespace(config=SimpleNamespace(model_type="inkling2"))
    batch = prepacked_batch(positions)
    assert check_prepacked_media(engine, batch, 1) is batch


@pytest.mark.parametrize(
    "positions",
    [torch.zeros(4, 1, 5, dtype=torch.long), torch.arange(4), torch.arange(5.0), None],
    ids=["mrope", "short", "float", "missing"],
)
def test_prepacked_1d_refuses_other_positions(positions):
    engine = SimpleNamespace(config=SimpleNamespace(model_type="inkling2"))
    with pytest.raises(ValueError, match=r"inkling2 call .* needs 1-D \[5\] or \[1, 5\] integer position_ids"):
        check_prepacked_media(engine, prepacked_batch(positions), 1)


def test_prepacked_mrope_still_required_for_qwen():
    engine = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen4_exp", vision_config=SimpleNamespace(spatial_merge_size=2))
    )
    batch = {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "position_ids": torch.arange(4).unsqueeze(0),
        "pixel_values": torch.zeros(16, 1176),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
    }
    with pytest.raises(ValueError, match=r"needs \[4, 1, 4\] M-RoPE"):
        check_prepacked_media(engine, batch, 1)


def packing_batch(rows):
    """A padded [B, S] batch of rows given as ("text", n) / ("image", grid) pieces, with 1-D positions."""
    types = [packed_types([row])[0][0] for row in rows]
    width, n = max(int(t.numel()) for t in types), len(rows)
    batch = {
        "input_ids": torch.zeros(n, width, dtype=torch.long),
        "position_ids": torch.zeros(n, width, dtype=torch.long),
        "attention_mask": torch.zeros(n, width, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(n, width, dtype=torch.long),
    }
    grids, row_ids = [], []
    for index, (row_types, row) in enumerate(zip(types, rows)):
        length = int(row_types.numel())
        batch["attention_mask"][index, :length] = 1
        batch["position_ids"][index, :length] = torch.arange(length)
        batch["mm_token_type_ids"][index, :length] = row_types
        batch["input_ids"][index, :length] = 1000 * index + torch.arange(length)
        for piece, size in row:
            if piece == "image":
                grids.append(size)
                row_ids.append(index)
    batch.update(media_for(grids, row_ids))
    # Each pixel row names its image, to see that windows carry whole images.
    starts = 0
    for item, grid in enumerate(grids):
        batch["pixel_values"][starts : starts + math.prod(grid), 0] = item
        starts += math.prod(grid)
    return batch


SP_ROWS = [
    [("image", [1, 1, 2]), ("text", 2)],  # row 0 [0, 4): image 0 at [0, 2)
    [("text", 4), ("image", [1, 2, 1]), ("text", 2)],  # row 1 [4, 12): image 1 at [8, 10)
    [("text", 2), ("image", [1, 1, 2])],  # row 2 [12, 16): image 2 at [14, 16)
]


def test_sp_windows_carry_whole_images_and_1d_positions():
    from arctic_platform.common.packing import pack_microbatch
    from arctic_platform.common.packing import pad_packed_microbatch
    from arctic_platform.common.packing import token_shard

    packed, metadata = pack_microbatch(packing_batch(SP_ROWS), spec=SPEC, spatial_merge_size=1)
    packed, metadata = pad_packed_microbatch(packed, metadata, 4, spec=SPEC)
    expected = torch.cat([torch.arange(4), torch.arange(8), torch.arange(4)]).unsqueeze(0)
    assert torch.equal(packed["position_ids"], expected)
    windows = [token_shard(packed, metadata, 4, i, spec=SPEC, spatial_merge_size=1) for i in range(4)]
    assert torch.equal(torch.cat([w["position_ids"] for w in windows], dim=1), packed["position_ids"])
    owners = [sorted(set(int(v) for v in w["pixel_values"][:, 0].tolist())) for w in windows]
    assert owners == [[0], [], [1], [2]]
    assert [w["image_grid_thw"].tolist() for w in windows] == [[[1, 1, 2]], [], [[1, 2, 1]], [[1, 1, 2]]]


@pytest.mark.parametrize("shard_index", range(2))
def test_sp_window_cutting_an_image_gives_it_to_both_shards(shard_index):
    from arctic_platform.common.packing import pack_microbatch
    from arctic_platform.common.packing import pad_packed_microbatch
    from arctic_platform.common.packing import token_shard

    rows = [[("text", 3), ("image", [1, 2, 2]), ("text", 1)]]  # image at [3, 7), windows meet at 4
    packed, metadata = pad_packed_microbatch(
        *pack_microbatch(packing_batch(rows), spec=SPEC, spatial_merge_size=1), 2, spec=SPEC
    )
    window = token_shard(packed, metadata, 2, shard_index, spec=SPEC, spatial_merge_size=1)
    assert window["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert torch.equal(window["pixel_values"], packed["pixel_values"])
    assert window[window_offset_key(IMAGE_MEDIA)].tolist() == [[0, 1][shard_index]]
    assert int((window["mm_token_type_ids"] == IMAGE_TOKEN_TYPE).sum()) == [1, 3][shard_index]
    with pytest.raises(MediaStraddleError):
        token_shard(
            packed,
            metadata,
            2,
            shard_index,
            spec=dataclasses.replace(SPEC, items_may_cross_windows=False),
            spatial_merge_size=1,
        )


def test_merge_size_may_be_left_out_and_is_one():
    """Inkling 2's grids count tokens: every entry point takes spatial_merge_size None (or 1), on odd grids too."""
    from arctic_platform.common.packing import pack_microbatch
    from arctic_platform.common.packing import pad_packed_microbatch
    from arctic_platform.common.packing import token_shard

    grid = grid_for(41, 79)  # [1, 2, 2]; [1, 1, 3] below is odd
    media = media_for([grid, [1, 1, 3]], [0, 0])
    types, cu = packed_types([[("text", 1), ("image", grid), ("image", [1, 1, 3]), ("text", 1)]])
    for merge in (None, 1):
        check_media(media, 1, spec=SPEC, spatial_merge_size=merge)
        spans = media_token_spans(media, IMAGE_MEDIA, types, cu, merge, spec=SPEC)
        assert spans.tolist() == [[1, 5], [5, 8]]
        assert (
            window_media(media, types, cu, (0, 9), spec=SPEC, spatial_merge_size=merge)["image_grid_thw"].shape[0] == 2
        )
    packed, metadata = pack_microbatch(packing_batch(SP_ROWS), spec=SPEC)
    packed, metadata = pad_packed_microbatch(packed, metadata, 4, spec=SPEC)
    assert token_shard(packed, metadata, 4, 0, spec=SPEC)["image_grid_thw"].tolist() == [[1, 1, 2]]


@pytest.mark.parametrize("merge", [2, 0])
def test_a_merge_size_other_than_one_is_refused_by_name(merge):
    media = media_for([[1, 1, 3]], [0])
    with pytest.raises(ValueError, match=rf"inkling2 grids count tokens with no spatial merge, .* not {merge}"):
        check_media(media, 1, spec=SPEC, spatial_merge_size=merge)


def test_qwen_still_needs_its_merge_size():
    qwen = media_spec_for("qwen4_exp")
    media = {
        "pixel_values": torch.zeros(16, 1176),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "image_row_ids": torch.tensor([0]),
    }
    with pytest.raises(ValueError, match=r"checking media needs the model's spatial_merge_size"):
        check_media(media, 1, spec=qwen, spatial_merge_size=None)
