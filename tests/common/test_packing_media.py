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

"""Row-owned media through row selection, packing, padding and token windows: pure tensors, no model."""

import dataclasses
import pickle

import pytest
import torch

from arctic_platform.common.packing import IMAGE_MEDIA
from arctic_platform.common.packing import QWEN_VL_MEDIA_SPEC
from arctic_platform.common.packing import VIDEO_MEDIA
from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.packing import MediaKind
from arctic_platform.common.packing import MediaSpec
from arctic_platform.common.packing import MediaStraddleError
from arctic_platform.common.packing import check_media
from arctic_platform.common.packing import cu_seqlens_from_position_ids
from arctic_platform.common.packing import media_spec as media_spec_module
from arctic_platform.common.packing import media_token_spans
from arctic_platform.common.packing import merged_item_tokens
from arctic_platform.common.packing import mrope_position_ids
from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing import pad_packed_microbatch
from arctic_platform.common.packing import select_media_rows
from arctic_platform.common.packing import select_rows
from arctic_platform.common.packing import split_media
from arctic_platform.common.packing import token_shard
from arctic_platform.common.packing import window_media

MERGE = 2
SPEC = QWEN_VL_MEDIA_SPEC

# Rows of the reference batch, as (token types, image grids). Image tokens: prod(grid) / MERGE**2.
#   row 0: text, image A (4 tokens), text, text            -> 7 tokens
#   row 1: text only                                       -> 3 tokens
#   row 2: text, image B (2 tokens), text, image C (2)     -> 6 tokens
ROWS = [
    ([0, 1, 1, 1, 1, 0, 0], [[1, 4, 4]]),
    ([0, 0, 0], []),
    ([0, 1, 1, 0, 1, 1], [[1, 2, 4], [1, 2, 4]]),
]


def _patches(item: int, count: int, dim: int) -> torch.Tensor:
    """Patches that name their owner: column 0 is the item, column 1 the patch index within it."""
    values = torch.zeros(count, dim)
    values[:, 0] = item
    values[:, 1] = torch.arange(count)
    return values


def _batch(rows=ROWS, patch_dim=4, kind="image"):
    width = max(len(types) for types, _ in rows)
    n = len(rows)
    batch = {
        "input_ids": torch.zeros(n, width, dtype=torch.long),
        "position_ids": torch.zeros(n, width, dtype=torch.long),
        "attention_mask": torch.zeros(n, width, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(n, width, dtype=torch.long),
        "labels": torch.full((n, width), -100, dtype=torch.long),
    }
    grids, row_ids, patches = [], [], []
    token_type = 1 if kind == "image" else 2
    for row, (types, row_grids) in enumerate(rows):
        length = len(types)
        batch["attention_mask"][row, :length] = 1
        batch["position_ids"][row, :length] = torch.arange(length)
        batch["mm_token_type_ids"][row, :length] = torch.tensor(types) * token_type
        batch["input_ids"][row, :length] = 100 * row + torch.arange(length)
        for grid in row_grids:
            patches.append(_patches(len(grids), int(torch.tensor(grid).prod()), patch_dim))
            grids.append(grid)
            row_ids.append(row)
    keys = (
        ("pixel_values", "image_grid_thw", "image_row_ids")
        if kind == "image"
        else ("pixel_values_videos", "video_grid_thw", "video_row_ids")
    )
    batch[keys[0]] = torch.cat(patches) if patches else torch.zeros(0, patch_dim)
    batch[keys[1]] = torch.tensor(grids, dtype=torch.long).reshape(-1, 3)
    batch[keys[2]] = torch.tensor(row_ids, dtype=torch.long)
    return batch


def _owners(pixel_values):
    return sorted(set(int(v) for v in pixel_values[:, 0].tolist()))


# ─── Row selection ──────────────────────────────────────────────────────


def test_select_rows_moves_media_with_its_rows_and_renumbers_row_ids():
    batch = _batch()
    selected = select_rows(batch, torch.tensor([2, 0]), n_rows=3, spec=SPEC, spatial_merge_size=MERGE)

    # Row 2's images B and C come first now, then row 0's image A.
    assert selected["image_row_ids"].tolist() == [0, 0, 1]
    assert selected["image_grid_thw"].tolist() == [[1, 2, 4], [1, 2, 4], [1, 4, 4]]
    owners = selected["pixel_values"][:, 0].tolist()
    assert owners == [1.0] * 8 + [2.0] * 8 + [0.0] * 16
    torch.testing.assert_close(selected["pixel_values"][:8], batch["pixel_values"][16:24])
    assert selected["input_ids"][0, :6].tolist() == batch["input_ids"][2, :6].tolist()


def test_select_rows_does_not_mistake_patches_for_rows_when_the_counts_coincide():
    # Two rows and one image of exactly two patches (unmerged): the generic rule would treat the patches as rows.
    batch = _batch(rows=[([0, 0], []), ([0, 0], [])])
    batch["pixel_values"] = _patches(0, 2, 4)
    batch["image_grid_thw"] = torch.tensor([[1, 1, 2]])
    batch["image_row_ids"] = torch.tensor([0])

    selected = select_rows(batch, torch.tensor([1, 0]), n_rows=2, spec=SPEC, spatial_merge_size=1)

    torch.testing.assert_close(selected["pixel_values"], batch["pixel_values"])
    assert selected["image_row_ids"].tolist() == [1]


def test_select_rows_drops_media_of_rows_left_out():
    selected = select_rows(_batch(), torch.tensor([1]), n_rows=3, spec=SPEC, spatial_merge_size=MERGE)

    assert selected["pixel_values"].shape == (0, 4)
    assert selected["image_grid_thw"].shape == (0, 3)
    assert selected["image_row_ids"].tolist() == []


# ─── Packing and padding ────────────────────────────────────────────────


def test_pack_passes_media_through_unchanged():
    batch = _batch()
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)

    for key in ("pixel_values", "image_grid_thw", "image_row_ids"):
        assert packed[key] is batch[key]
    assert packed["mm_token_type_ids"].shape == (1, 16)
    assert metadata.cu_seqlens.tolist() == [0, 7, 10, 16]


def test_pad_leaves_media_alone_even_when_a_dimension_matches_the_token_count():
    # 16 packed tokens and a patch_dim of 16: the generic rule would pad pixel_values on its second axis.
    batch = _batch(patch_dim=16)
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    padded, padded_metadata = pad_packed_microbatch(packed, metadata, multiple=6, spec=SPEC)

    assert padded_metadata.padded_tokens == 18
    assert padded["pixel_values"].shape == (32, 16)
    assert padded["mm_token_type_ids"].shape == (1, 18)
    assert padded["mm_token_type_ids"][0, 16:].tolist() == [0, 0]


def test_pad_extends_multimodal_positions_with_zeros():
    packed, metadata = pack_microbatch(_batch(), spec=SPEC, spatial_merge_size=MERGE)
    packed["position_ids"] = _mrope(packed, metadata)

    padded, _ = pad_packed_microbatch(packed, metadata, multiple=6, spec=SPEC)

    assert padded["position_ids"].shape == (4, 1, 18)
    assert padded["position_ids"][:, 0, 16:].eq(0).all()
    torch.testing.assert_close(padded["position_ids"][:, :, :16], packed["position_ids"])


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda b: b.update(image_row_ids=torch.tensor([0, 3, 3])), r"must be in \[0, 3\)"),
        (lambda b: b.update(image_row_ids=torch.tensor([2, 2, 0])), "non-decreasing"),
        (lambda b: b.update(pixel_values=b["pixel_values"][:-1]), "31 patches but image_grid_thw describes 32"),
        (lambda b: b.update(image_row_ids=torch.tensor([0, 2])), "one row id per image"),
        (lambda b: b.pop("image_row_ids"), r"missing \['image_row_ids'\]"),
        (lambda b: b.update(context={"pixel_values": b.pop("pixel_values")}), "must be top-level"),
        (lambda b: b.update(image_grid_thw=b["image_grid_thw"][:, :2]), r"must be \[images, 3\], got \(3, 2\)"),
    ],
    ids=["row-out-of-range", "rows-out-of-order", "patch-count", "row-id-count", "partial-keys", "nested", "grid"],
)
def test_pack_and_select_rows_reject_inconsistent_media(mutate, match):
    batch = _batch()
    mutate(batch)
    with pytest.raises(MediaBatchError, match=match):
        pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=match):
        select_rows(batch, torch.tensor([2, 0]), n_rows=3, spec=SPEC, spatial_merge_size=MERGE)


def _set_grid(batch, item, grid):
    grids = batch["image_grid_thw"].clone()
    grids[item] = torch.tensor(grid)
    batch["image_grid_thw"] = grids


# Grids and row ids of the reference batch (images A [1, 4, 4], B and C [1, 2, 4]) whose shapes are right but whose
# values no processor emits.
BAD_VALUES = [
    (lambda b: _set_grid(b, 1, [1, -2, 4]), r"image 1's grid \[1, -2, 4\] in image_grid_thw must have every size at"),
    (lambda b: _set_grid(b, 1, [1, 0, 4]), r"image 1's grid \[1, 0, 4\] in image_grid_thw must have every size at"),
    (lambda b: _set_grid(b, 0, [1, 2**32, 2**32]), "holds 18446744073709551616 patches, more than the 2147483647"),
    (lambda b: _set_grid(b, 1, [1, 3, 4]), r"image 1's grid \[1, 3, 4\] does not divide by spatial_merge_size 2"),
    (lambda b: _set_grid(b, 0, [2, 4, 4]), r"image 0's grid \[2, 4, 4\] has t=2, but each image is one frame"),
    (lambda b: b.update(image_grid_thw=b["image_grid_thw"].float()), "image_grid_thw must be an integer tensor"),
    (lambda b: b.update(image_row_ids=b["image_row_ids"].float()), "image_row_ids must be an integer tensor"),
]
BAD_VALUE_IDS = ["negative", "zero", "overflow", "not-mergeable", "image-with-frames", "float-grid", "float-row-ids"]


@pytest.mark.parametrize("mutate, match", BAD_VALUES, ids=BAD_VALUE_IDS)
def test_media_is_checked_by_its_values_not_just_its_shapes(mutate, match):
    batch = _batch()
    mutate(batch)
    _, media = split_media(batch, spec=SPEC)
    with pytest.raises(MediaBatchError, match=match):
        check_media(media, 3, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=match):
        pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=match):
        select_rows(batch, torch.tensor([2, 0]), n_rows=3, spec=SPEC, spatial_merge_size=MERGE)


@pytest.mark.parametrize(
    "mutate, match",
    [
        *BAD_VALUES,
        (lambda b: b.update(image_row_ids=torch.tensor([0, 2, 3])), r"image_row_ids must be in \[0, 3\)"),
        (
            lambda b: b.update(pixel_values=torch.cat([b["pixel_values"], b["pixel_values"][:1]])),
            "pixel_values has 33 patches but image_grid_thw describes 32",
        ),
    ],
    ids=[*BAD_VALUE_IDS, "row-id-past-the-rows", "surplus-pixels"],
)
def test_token_spans_and_windows_check_the_media_first(mutate, match):
    packed, metadata = pack_microbatch(_batch(), spec=SPEC, spatial_merge_size=MERGE)
    mutate(packed)
    _, media = split_media(packed, spec=SPEC)
    types, cu_seqlens = packed["mm_token_type_ids"], metadata.cu_seqlens
    with pytest.raises(MediaBatchError, match=match):
        media_token_spans(packed, IMAGE_MEDIA, types, cu_seqlens, MERGE, spec=SPEC)
    with pytest.raises(MediaBatchError, match=match):
        window_media(media, types, cu_seqlens, (0, 16), spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=match):
        token_shard(packed, metadata, 1, 0, spec=SPEC, spatial_merge_size=MERGE)


def test_checking_media_needs_the_merge_size():
    batch = _batch()
    with pytest.raises(ValueError, match="needs the model's spatial_merge_size"):
        pack_microbatch(batch, spec=SPEC)
    with pytest.raises(ValueError, match="needs the model's spatial_merge_size"):
        select_rows(batch, torch.tensor([0]), n_rows=3, spec=SPEC)
    # Text alone needs neither.
    text = {key: value for key, value in batch.items() if key not in SPEC.keys}
    assert pack_microbatch(text, spec=SPEC)[1].cu_seqlens.tolist() == [0, 7, 10, 16]


def test_a_malformed_media_batch_is_a_value_error_and_a_straddle_is_one_of_them():
    assert issubclass(MediaBatchError, ValueError)
    assert issubclass(MediaStraddleError, MediaBatchError)


def test_each_public_media_check_raises_a_media_batch_error():
    _, media = split_media(_batch(), spec=SPEC)
    packed, metadata = pack_microbatch(_batch(), spec=SPEC, spatial_merge_size=MERGE)
    types = packed["mm_token_type_ids"]
    with pytest.raises(MediaBatchError, match="must be top-level"):
        split_media({"context": {"image_grid_thw": media["image_grid_thw"]}}, spec=SPEC)
    with pytest.raises(MediaBatchError, match=r"must be in \[0, 2\)"):
        check_media(media, n_rows=2, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=r"must be in \[0, 2\)"):
        select_media_rows(media, torch.tensor([0]), n_rows=2, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(
        MediaBatchError, match="has 8 image tokens but image_grid_thw expands to 32 at spatial_merge_size 1"
    ):
        media_token_spans(media, IMAGE_MEDIA, types, metadata.cu_seqlens, spatial_merge_size=1, spec=SPEC)


# ─── Token windows ──────────────────────────────────────────────────────


def _mrope(packed, metadata):
    return mrope_position_ids(
        packed["mm_token_type_ids"],
        metadata.cu_seqlens,
        spatial_merge_size=MERGE,
        image_grid_thw=packed.get("image_grid_thw"),
        video_grid_thw=packed.get("video_grid_thw"),
    )


def _windows(batch, shard_count, multiple=None):
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    packed, metadata = pad_packed_microbatch(packed, metadata, multiple or shard_count, spec=SPEC)
    packed["position_ids"] = _mrope(packed, metadata)
    windows = [
        token_shard(packed, metadata, shard_count, i, spec=SPEC, spatial_merge_size=MERGE) for i in range(shard_count)
    ]
    return packed, metadata, windows


def test_each_window_gets_the_whole_images_whose_tokens_it_holds():
    # Packed layout: row 0 [0, 7) with image A at 1..4, row 1 [7, 10), row 2 [10, 16) with B at 11..12 and
    # C at 14..15. Two windows of eight tokens: A sits in window 0, B and C in window 1.
    packed, _, windows = _windows(_batch(), shard_count=2)

    assert [_owners(w["pixel_values"]) for w in windows] == [[0], [1, 2]]
    assert [w["image_row_ids"].tolist() for w in windows] == [[0], [2, 2]]
    assert [w["image_grid_thw"].tolist() for w in windows] == [[[1, 4, 4]], [[1, 2, 4], [1, 2, 4]]]
    # A window carries whole images: every one of A's 16 patches, in order, and only the leaves the call has.
    torch.testing.assert_close(windows[0]["pixel_values"][:, 1], torch.arange(16, dtype=torch.float))
    assert all(w.keys() == packed.keys() for w in windows)
    # The patches are the batch's own, untouched: A's in window 0, B's then C's in window 1.
    torch.testing.assert_close(torch.cat([w["pixel_values"] for w in windows]), packed["pixel_values"])


def test_each_image_lands_in_exactly_one_window():
    _, _, windows = _windows(_batch(), shard_count=2)

    owners = [owner for window in windows for owner in _owners(window["pixel_values"])]
    assert owners == [0, 1, 2]
    # The images a window gets hold exactly its image-token slots.
    for window in windows:
        tokens = int((window["image_grid_thw"].prod(dim=1) // MERGE**2).sum())
        assert tokens == int((window["mm_token_type_ids"] == 1).sum())


@pytest.mark.parametrize("shard_index", range(4))
def test_an_image_straddling_a_window_boundary_is_refused_on_every_window(shard_index):
    # Four windows of four tokens: A at [1, 5) straddles the boundary at 4. Every window refuses the call, the
    # ones A never touches too, so no rank goes on alone.
    packed, metadata = pad_packed_microbatch(
        *pack_microbatch(_batch(), spec=SPEC, spatial_merge_size=MERGE), 4, spec=SPEC
    )
    with pytest.raises(MediaBatchError, match=r"image 0's tokens \[1, 5\) straddle the window boundary at token 4"):
        token_shard(packed, metadata, 4, shard_index, spec=SPEC, spatial_merge_size=MERGE)


@pytest.mark.parametrize(
    "rows, kind, shard_count, index, span, boundary",
    [
        # Four windows of four tokens: image A at [1, 5) crosses 4.
        (ROWS, "image", 4, 0, (1, 5), 4),
        # Four windows of four tokens: video 0 at [4, 8) fits the second, video 1 at [9, 13) crosses 12.
        ([([0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0], [[1, 4, 4], [1, 4, 4]])], "video", 4, 1, (9, 13), 12),
    ],
    ids=["image", "video"],
)
def test_a_straddle_raises_a_typed_error_naming_the_item(rows, kind, shard_count, index, span, boundary):
    packed, metadata = pad_packed_microbatch(
        *pack_microbatch(_batch(rows=rows, kind=kind), spec=SPEC, spatial_merge_size=MERGE), shard_count, spec=SPEC
    )
    for shard_index in range(shard_count):
        with pytest.raises(MediaStraddleError) as raised:
            token_shard(packed, metadata, shard_count, shard_index, spec=SPEC, spatial_merge_size=MERGE)
        error = raised.value
        assert isinstance(error, ValueError)
        assert (error.kind, error.index, error.span, error.boundary) == (kind, index, span, boundary)
        # The same message as before, so callers matching the text still match.
        start, end = span
        assert str(error).startswith(f"{kind} {index}'s tokens [{start}, {end}) straddle the window boundary at token")


def test_a_straddle_error_survives_pickling():
    error = pickle.loads(pickle.dumps(MediaStraddleError("video", 1, (9, 13), 12)))

    assert isinstance(error, MediaStraddleError)
    assert (error.kind, error.index, error.span, error.boundary) == ("video", 1, (9, 13), 12)
    assert str(error) == str(MediaStraddleError("video", 1, (9, 13), 12))


def test_window_media_alone_checks_its_own_boundaries_unless_given_the_calls():
    packed, metadata = pack_microbatch(_batch(), spec=SPEC, spatial_merge_size=MERGE)
    media = {key: packed[key] for key in ("pixel_values", "image_grid_thw", "image_row_ids")}
    types = packed["mm_token_type_ids"]

    def window(span, **kwargs):
        return window_media(media, types, metadata.cu_seqlens, span, spec=SPEC, spatial_merge_size=MERGE, **kwargs)

    # A at [1, 5) crosses this window's own start.
    with pytest.raises(MediaBatchError, match=r"image 0's tokens \[1, 5\) straddle the window boundary at token 4"):
        window((4, 8))
    # [8, 16) does not touch A, and its own boundaries cut no image: B and C, whole.
    assert window((8, 16))["image_grid_thw"].tolist() == [[1, 2, 4], [1, 2, 4]]
    # Given the call's boundaries, it refuses the straddle elsewhere in the call too.
    with pytest.raises(MediaBatchError, match="at token 4"):
        window((8, 16), boundaries=[0, 4, 8, 12, 16])


def test_window_without_media_keeps_empty_media_leaves():
    # Three windows of four tokens: the first holds only row 0, which is text; the image fills the second exactly.
    rows = [([0, 0, 0, 0], []), ([1, 1, 1, 1, 0, 0, 0, 0], [[1, 4, 4]])]
    _, _, windows = _windows(_batch(rows=rows), shard_count=3)

    empty = windows[0]
    assert empty["pixel_values"].shape == (0, 4)
    assert empty["image_grid_thw"].shape == (0, 3)
    assert empty["image_row_ids"].shape == (0,)
    assert [w["image_grid_thw"].shape[0] for w in windows] == [0, 1, 0]


def test_multimodal_positions_are_cut_on_the_token_axis():
    packed, metadata, windows = _windows(_batch(), shard_count=2)

    assert all(w["position_ids"].shape == (4, 1, 8) for w in windows)
    gathered = torch.cat([w["position_ids"] for w in windows], dim=2)
    torch.testing.assert_close(gathered, packed["position_ids"])
    assert cu_seqlens_from_position_ids(gathered).tolist() == metadata.cu_seqlens.tolist()


def test_patch_dim_equal_to_the_padded_width_is_not_sliced():
    _, _, windows = _windows(_batch(patch_dim=16), shard_count=2)

    assert [w["pixel_values"].shape for w in windows] == [(16, 16), (16, 16)]


def test_video_frames_follow_the_same_rules():
    # A [2, 4, 4] video is 8 merged tokens at [1, 9); with the trailing text, one window holds it whole.
    rows = [([0, *[1] * 8, 0, 0, 0], [[2, 4, 4]])]
    packed, _, windows = _windows(_batch(rows=rows, kind="video"), shard_count=1)

    assert windows[0]["video_grid_thw"].tolist() == [[2, 4, 4]]
    assert windows[0]["pixel_values_videos"].shape == (32, 4)
    assert "video_window_token_ranges" not in windows[0]
    assert packed["position_ids"][1, 0].tolist() == [0, 1, 1, 1, 1, 3, 3, 3, 3, 5, 6, 7]


def test_selected_rows_pack_and_window_like_a_batch_built_in_that_order():
    batch = _batch()
    _, _, from_selection = _windows(
        select_rows(batch, torch.tensor([2, 0]), n_rows=3, spec=SPEC, spatial_merge_size=MERGE),
        shard_count=2,
        multiple=2,
    )
    _, _, built = _windows(_batch(rows=[ROWS[2], ROWS[0]]), shard_count=2, multiple=2)

    for got, want in zip(from_selection, built):
        assert got["image_row_ids"].tolist() == want["image_row_ids"].tolist()
        torch.testing.assert_close(got["position_ids"], want["position_ids"])
        torch.testing.assert_close(got["pixel_values"][:, 1], want["pixel_values"][:, 1])


def test_splitting_media_needs_the_merge_size():
    packed, metadata = pack_microbatch(_batch(), spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(ValueError, match="needs spatial_merge_size"):
        token_shard(packed, metadata, 1, 0, spec=SPEC)


def test_splitting_media_needs_token_types():
    batch = _batch()
    batch.pop("mm_token_type_ids")
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match="needs its packed mm_token_type_ids"):
        token_shard(packed, metadata, 1, 0, spec=SPEC, spatial_merge_size=MERGE)


def test_grids_that_disagree_with_the_image_tokens_are_rejected():
    batch = _batch()
    batch["image_grid_thw"] = torch.tensor([[1, 4, 4], [1, 2, 4], [1, 2, 2]])
    batch["pixel_values"] = batch["pixel_values"][:28]
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match="has 8 image tokens but image_grid_thw expands to 7"):
        token_shard(packed, metadata, 1, 0, spec=SPEC, spatial_merge_size=MERGE)


def test_image_whose_tokens_sit_in_another_row_is_rejected():
    # Row ids say A belongs to row 1, but its tokens are in row 0.
    batch = _batch()
    batch["image_row_ids"] = torch.tensor([1, 2, 2])
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match="image 0 belongs to row 1"):
        token_shard(packed, metadata, 1, 0, spec=SPEC, spatial_merge_size=MERGE)


# ─── Videos laid out frame by frame ─────────────────────────────────────

# The Qwen3-VL processor writes a video as one "<t seconds><vision_start>frame<vision_end>" per frame, so text
# sits between a video's frames. Token types here: 0 text, 1 image, 2 video. A [t, 2, 4] video is t frames of
# 2 merged tokens; a [1, 2, 4] image is 2 tokens.
T, I, V = 0, 1, 2


def _mixed_batch(rows, patch_dim=4, kinds=(IMAGE_MEDIA, VIDEO_MEDIA)):
    """A batch of rows given as (token types, image grids, video grids), patches naming their owner per kind."""
    batch = _batch(rows=[(types, []) for types, _, _ in rows], patch_dim=patch_dim)
    for key in IMAGE_MEDIA.keys:
        del batch[key]
    for row, (types, _, _) in enumerate(rows):
        batch["mm_token_type_ids"][row, : len(types)] = torch.tensor(types)
    for kind, column in zip(kinds, (1, 2)):
        grids, row_ids, patches = [], [], []
        for row, entry in enumerate(rows):
            for grid in entry[column]:
                patches.append(_patches(len(grids), int(torch.tensor(grid).prod()), patch_dim))
                grids.append(grid)
                row_ids.append(row)
        batch[kind.values_key] = torch.cat(patches) if patches else torch.zeros(0, patch_dim)
        batch[kind.grid_key] = torch.tensor(grids, dtype=torch.long).reshape(-1, 3)
        batch[kind.row_ids_key] = torch.tensor(row_ids, dtype=torch.long)
    return batch


def _video_spans(batch):
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    return media_token_spans(packed, VIDEO_MEDIA, packed["mm_token_type_ids"], metadata.cu_seqlens, MERGE, spec=SPEC)


# Row 0: one 3-frame video, each frame after its timestamp text  -> 12 tokens, video at [1, 11)
# Row 1: an image, then two videos of 2 frames                   -> 16 tokens
VIDEO_ROWS = [
    ([T, V, V, T, T, V, V, T, T, V, V, T], [], [[3, 2, 4]]),
    ([T, I, I, T, V, V, T, V, V, T, T, V, V, T, V, V], [[1, 2, 4]], [[2, 2, 4], [2, 2, 4]]),
]


def test_a_video_spans_its_frames_and_the_text_between_them():
    spans = _video_spans(_mixed_batch(VIDEO_ROWS[:1]))

    assert spans.tolist() == [[1, 11]]


def test_several_videos_in_packed_rows_with_images_each_span_their_own_frames():
    # Row 1 starts at packed token 12: its videos are at 16..20 and 23..27. Row 2 starts at 28.
    rows = [*VIDEO_ROWS, ([T, V, V, V, V, T], [], [[2, 2, 4]])]
    spans = _video_spans(_mixed_batch(rows))

    # The last row's two frames sit back to back, with no text between.
    assert spans.tolist() == [[1, 11], [16, 21], [23, 28], [29, 33]]


def _video_owners(window):
    return _owners(window["pixel_values_videos"])


def test_each_window_gets_the_whole_videos_and_images_inside_it():
    # Row 0 [0, 12): the 3-frame video at [1, 11). Row 1 [12, 24): an image at [13, 15), a video at [16, 21).
    rows = [VIDEO_ROWS[0], ([T, I, I, T, V, V, T, V, V, T, T, T], [[1, 2, 4]], [[2, 2, 4]])]
    packed, _, windows = _windows(_mixed_batch(rows), shard_count=2)

    assert [_video_owners(w) for w in windows] == [[0], [1]]
    assert [_owners(w["pixel_values"]) for w in windows] == [[], [0]]
    assert [w["video_row_ids"].tolist() for w in windows] == [[0], [1]]
    # Each window carries a whole video: all three frames' patches.
    assert [w["pixel_values_videos"].shape for w in windows] == [(24, 4), (16, 4)]
    assert all(w.keys() == packed.keys() for w in windows)


@pytest.mark.parametrize(
    "rows, shard_count, match",
    [
        # Three windows of ten (28 tokens padded to 30): the first video, [1, 11), crosses 10.
        (VIDEO_ROWS, 3, r"video 0's tokens \[1, 11\) straddle the window boundary at token 10"),
        # The boundary falls on the text between the video's two frames.
        ([([T, V, V, T, T, T, T, V, V, T], [], [[2, 2, 4]])], 2, r"video 0's tokens \[1, 9\) straddle .* token 5"),
        # In the second packed row: the video at [17, 21) crosses 18.
        (
            [([T] * 12, [], []), ([T, T, T, T, T, V, V, V, V, T, T, T], [], [[2, 2, 4]])],
            4,
            r"video 0's tokens \[17, 21\) straddle the window boundary at token 18",
        ),
        # Two windows of 14: the image at [13, 15) in the second row crosses 14.
        (VIDEO_ROWS, 2, r"image 0's tokens \[13, 15\) straddle the window boundary at token 14"),
    ],
    ids=["video-first-row", "boundary-between-frames", "video-second-row", "image-second-row"],
)
def test_media_straddling_a_window_boundary_in_packed_rows_is_refused(rows, shard_count, match):
    packed, metadata = pad_packed_microbatch(
        *pack_microbatch(_mixed_batch(rows), spec=SPEC, spatial_merge_size=MERGE), shard_count, spec=SPEC
    )
    for shard_index in range(shard_count):
        with pytest.raises(MediaBatchError, match=match):
            token_shard(packed, metadata, shard_count, shard_index, spec=SPEC, spatial_merge_size=MERGE)


@pytest.mark.parametrize(
    "rows, match",
    [
        # Frames of 2 tokens laid out as runs of 1 and 3.
        ([([T, V, T, V, V, V, T], [], [[2, 2, 4]])], "video 0's frame 0 .2 tokens. is not contiguous"),
        # An image between the video's two frames.
        (
            [([T, V, V, T, I, I, T, V, V, T], [[1, 2, 4]], [[2, 2, 4]])],
            r"video 0 has non-text tokens \(types \[1\]\) between its frames 0 and 1, at \[3, 7\)",
        ),
        # The video's second frame is in the next row.
        ([([T, V, V, T], [], [[2, 2, 4]]), ([T, V, V, T], [], [])], "video 0 belongs to row 0"),
    ],
    ids=["frame-size", "image-between-frames", "frame-outside-row"],
)
def test_videos_that_are_not_text_separated_frame_runs_are_rejected(rows, match):
    batch = _mixed_batch(rows)
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=match):
        token_shard(packed, metadata, 1, 0, spec=SPEC, spatial_merge_size=MERGE)


def test_an_image_split_by_text_is_still_rejected():
    rows = [([T, I, I, T, I, I, T], [[1, 4, 4]], [])]
    packed, metadata = pack_microbatch(_mixed_batch(rows), spec=SPEC, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match="image 0's 4 tokens are not contiguous"):
        token_shard(packed, metadata, 1, 0, spec=SPEC, spatial_merge_size=MERGE)


# ─── The layout comes from the spec ─────────────────────────────────────

# Another model's layout: its own leaf names, and t * h * w / merge tokens per item where Qwen-VL has / merge**2.
PICTURE = MediaKind("picture", "picture_patches", "picture_sizes", "picture_rows", I)
CLIP = MediaKind("clip", "clip_patches", "clip_sizes", "clip_rows", V)
TOY_SPEC = MediaSpec(
    kinds=(PICTURE, CLIP),
    placeholder_ids=lambda config: {"picture": 5, "clip": 6},
    spatial_merge_size=lambda config: MERGE,
    position_ids=lambda media, types, cu_seqlens, merge: types,
    item_tokens=lambda grid, merge: grid.to(torch.long).prod(dim=1) // merge,
)
# Row 0 [0, 10): a [1, 2, 4] picture, 4 tokens at [1, 5). Row 1 [10, 20): a [2, 2, 2] clip, 2 frames of 2 at [11, 16).
TOY_ROWS = [
    ([T, I, I, I, I, T, T, T, T, T], [[1, 2, 4]], []),
    ([T, V, V, T, V, V, T, T, T, T], [], [[2, 2, 2]]),
]


def test_a_spec_with_its_own_leaves_and_token_count_drives_every_media_helper():
    batch = _mixed_batch(TOY_ROWS, kinds=(PICTURE, CLIP))

    rest, media = split_media(batch, spec=TOY_SPEC)
    assert media.keys() == TOY_SPEC.keys
    assert not rest.keys() & TOY_SPEC.keys

    selected = select_rows(batch, torch.tensor([1, 0]), n_rows=2, spec=TOY_SPEC, spatial_merge_size=MERGE)
    assert (selected["clip_rows"].tolist(), selected["picture_rows"].tolist()) == ([0], [1])
    torch.testing.assert_close(selected["clip_patches"], batch["clip_patches"])

    packed, metadata = pack_microbatch(batch, spec=TOY_SPEC, spatial_merge_size=MERGE)
    padded, padded_metadata = pad_packed_microbatch(packed, metadata, 3, spec=TOY_SPEC)
    assert padded["mm_token_type_ids"].shape == (1, 21)
    assert all(padded[key] is packed[key] for key in TOY_SPEC.keys)

    types, cu_seqlens = packed["mm_token_type_ids"], metadata.cu_seqlens
    assert media_token_spans(packed, PICTURE, types, cu_seqlens, MERGE, spec=TOY_SPEC).tolist() == [[1, 5]]
    assert media_token_spans(packed, CLIP, types, cu_seqlens, MERGE, spec=TOY_SPEC).tolist() == [[11, 16]]
    # Qwen-VL's count would give the picture 2 tokens, not the 4 the call holds.
    qwen_count = dataclasses.replace(TOY_SPEC, item_tokens=merged_item_tokens)
    with pytest.raises(MediaBatchError, match="has 4 picture tokens but picture_sizes expands to 2"):
        media_token_spans(packed, PICTURE, types, cu_seqlens, MERGE, spec=qwen_count)

    window = window_media(media, types, cu_seqlens, (10, 20), spec=TOY_SPEC, spatial_merge_size=MERGE)
    assert (window["picture_sizes"].shape, window["clip_sizes"].tolist()) == ((0, 3), [[2, 2, 2]])

    windows = [token_shard(packed, metadata, 2, i, spec=TOY_SPEC, spatial_merge_size=MERGE) for i in range(2)]
    assert [w["picture_sizes"].shape[0] for w in windows] == [1, 0]
    assert [w["clip_patches"].shape for w in windows] == [(0, 4), (8, 4)]
    # Four windows of five: the clip at [11, 16) crosses 15.
    with pytest.raises(MediaStraddleError) as raised:
        token_shard(packed, metadata, 4, 0, spec=TOY_SPEC, spatial_merge_size=MERGE)
    assert (raised.value.kind, raised.value.index, raised.value.span, raised.value.boundary) == (
        "clip",
        0,
        (11, 16),
        15,
    )


@pytest.mark.parametrize(
    "item_tokens, types, match",
    [
        # Five tokens for a two-frame clip: its frames cannot share them evenly.
        (lambda grid, merge: grid.prod(dim=1) // merge + 1, [T, V, V, V, V, V, T], r"clip 0's grid .* into 2 frames"),
        (lambda grid, merge: grid.prod(dim=1) * 0, [T, T], "clip 0 expands to no tokens"),
    ],
    ids=["uneven-frames", "no-tokens"],
)
def test_a_count_that_leaves_a_video_without_whole_frames_is_rejected(item_tokens, types, match):
    spec = dataclasses.replace(TOY_SPEC, item_tokens=item_tokens)
    batch = _mixed_batch([(types, [], [[2, 2, 2]])], kinds=(PICTURE, CLIP))
    packed, metadata = pack_microbatch(batch, spec=spec, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=match):
        token_shard(packed, metadata, 1, 0, spec=spec, spatial_merge_size=MERGE)


def test_a_batch_carrying_media_without_a_spec_is_refused():
    batch = _batch()
    packed, metadata = pack_microbatch(batch, spec=SPEC, spatial_merge_size=MERGE)
    match = r"media leaves \['image_grid_thw', 'image_row_ids', 'pixel_values'\] need the model's media spec"
    with pytest.raises(MediaBatchError, match=match):
        split_media(batch)
    with pytest.raises(MediaBatchError, match=match):
        select_rows(batch, torch.tensor([0]), n_rows=3)
    with pytest.raises(MediaBatchError, match=match):
        pack_microbatch(batch)
    with pytest.raises(MediaBatchError, match=match):
        pad_packed_microbatch(packed, metadata, 5)
    with pytest.raises(MediaBatchError, match=match):
        token_shard(packed, metadata, 1, 0, spatial_merge_size=MERGE)
    with pytest.raises(MediaBatchError, match=r"\['image_grid_thw'\] need the model's media spec"):
        split_media({"context": {"image_grid_thw": batch["image_grid_thw"]}})


def test_without_a_spec_every_registered_spec_s_leaves_are_refused(monkeypatch):
    monkeypatch.setitem(media_spec_module._MEDIA_SPECS, "toy_vlm", TOY_SPEC)
    with pytest.raises(MediaBatchError, match=r"\['clip_patches', 'clip_rows', 'clip_sizes'"):
        pack_microbatch(_mixed_batch(TOY_ROWS, kinds=(PICTURE, CLIP)))
