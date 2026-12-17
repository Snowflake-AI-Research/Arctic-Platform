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

"""Row-owned media (images, video) through planning, packing and token windows.

A batch carries each media kind as three top-level leaves, named by the model's ``MediaSpec`` (``media_spec.py``).
For Qwen-VL, in the Hugging Face naming:

* ``pixel_values`` -- every image's patches, ``[patches, patch_dim]``, concatenated in image order;
* ``image_grid_thw`` -- one ``[t, h, w]`` patch grid per image, ``[images, 3]``;
* ``image_row_ids`` -- the row each image belongs to, ``[images]``, non-decreasing.

and the same for video (``pixel_values_videos``, ``video_grid_thw``, ``video_row_ids``). Image ``i`` owns
``prod(grid_i)`` consecutive patches, and the spec's ``item_tokens`` of its grid (Qwen-VL: ``prod(grid_i) /
merge**2``) tokens of its row, in order. Every helper here takes the spec, and reads the kinds, leaf names and
token counts from it.

None of these leaves is row- or token-shaped: their leading dimension counts patches or images. The generic
shape rules elsewhere in this package (a leaf whose first dimension equals the row count is a row leaf; a leaf
whose second dimension is the token count is a token leaf) would mis-slice them whenever a count happens to
coincide, so media leaves are recognized by key and handled here instead. A batch that carries a registered
media leaf without a spec to read it by is refused.

An image's tokens are one contiguous run. A video's are ``t`` frame runs of equal size (Qwen-VL: ``h * w /
merge**2`` tokens each), in order, with only text between them: the Qwen3-VL processor puts each frame's
timestamp text before it. An item's span runs from its first token to its last, text between frames included.

``token_shard`` gives each window the media whose span sits inside it, whole: a vision tower encodes complete
images and videos, and the window holds all of the item's placeholder tokens to scatter them into. An item whose
span crosses a window boundary is refused, because each window would get all of its pixels but only part of its
placeholder tokens. A caller avoids that by moving the boundary off the item: pad or reorder the text before it
so that the item starts in the window it ends in. A spec with ``items_may_cross_windows`` (Inkling 2) accepts the
crossing instead: each window gets every item it holds any token of, whole, and ``window_offset_key(kind)`` says
how many tokens of its first item sit before the window.
"""

from __future__ import annotations

import math
from typing import Any
from typing import Dict
from typing import List
from typing import Mapping
from typing import Optional
from typing import Sequence
from typing import Tuple

import torch

from .errors import MediaBatchError
from .errors import MediaStraddleError
from .media_spec import MediaKind
from .media_spec import MediaSpec
from .media_spec import registered_media_keys
from .media_spec import window_offset_key
from .mrope import TEXT_TOKEN_TYPE
from .mrope import VIDEO_TOKEN_TYPE
from .mrope import check_grid_thw
from .mrope import is_integer_tensor


def split_media(
    batch: Mapping[str, Any], *, spec: Optional[MediaSpec] = None
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``batch`` without its media leaves, and the media leaves alone, by ``spec``'s leaf names.

    Media rides at the top level only. A media key inside a sub-dict (RL's ``context``) is refused rather than
    walked, because the generic rules would otherwise slice it by shape. Without a ``spec`` there is no media:
    a batch carrying any leaf a registered spec reads as media is refused, for the same reason.
    """
    if spec is None:
        sent = sorted(registered_media_keys().intersection(_all_keys(batch)))
        if sent:
            raise MediaBatchError(f"media leaves {sent} need the model's media spec to be told apart from the rest")
        return dict(batch), {}
    media_keys = spec.keys
    rest: Dict[str, Any] = {}
    media: Dict[str, Any] = {}
    for key, value in batch.items():
        if key in media_keys:
            media[key] = value
        else:
            if isinstance(value, dict):
                nested = sorted(media_keys.intersection(_all_keys(value)))
                if nested:
                    raise MediaBatchError(f"media leaves {nested} must be top-level batch keys, not inside {key!r}")
            rest[key] = value
    return rest, media


def _all_keys(batch: Mapping[str, Any]) -> List[str]:
    keys = []
    for key, value in batch.items():
        keys.append(key)
        if isinstance(value, dict):
            keys.extend(_all_keys(value))
    return keys


def _present_kinds(media: Mapping[str, Any], spec: MediaSpec) -> List[MediaKind]:
    kinds = []
    for kind in spec.kinds:
        present = [key for key in kind.keys if media.get(key) is not None]
        if not present:
            continue
        if len(present) != len(kind.keys):
            missing = sorted(set(kind.keys) - set(present))
            raise MediaBatchError(f"{kind.name} media needs {list(kind.keys)} together; missing {missing}")
        kinds.append(kind)
    return kinds


def _patch_counts(grid_thw: torch.Tensor) -> torch.Tensor:
    return grid_thw.to(torch.long).prod(dim=1)


def check_media(media: Mapping[str, Any], n_rows: int, *, spec: MediaSpec, spatial_merge_size: Optional[int]) -> None:
    """Refuse media whose leaves disagree with each other or with the batch's ``n_rows`` rows.

    Grids have to pass ``check_grid_thw`` at ``spatial_merge_size`` (integer sizes of at least 1, ``h`` and ``w``
    divisible by the merge, one frame per image, a bounded patch count), row ids have to be integers naming rows
    in order, and the values have to hold exactly the patches the grids describe. Media needs the merge size.

    For a spec with a ``pixel_row_width``, floating-point values are pixel rows and have to be that wide
    (``values.shape[1:]`` multiplied out). Integer values are patch numbers -- a caller that holds the pixels once
    and moves only the numbers through these helpers, gathering the pixels afterwards -- and have to be
    ``[patches, 1]``, one number per patch; their width is not checked against ``pixel_row_width``.
    """
    kinds = _present_kinds(media, spec)
    if not kinds:
        return
    spatial_merge_size = spec.checked_merge_size(spatial_merge_size)
    if spatial_merge_size is None:
        raise ValueError("checking media needs the model's spatial_merge_size to check its grids")
    for kind in kinds:
        values, grid, row_ids = (media[key] for key in kind.keys)
        check_grid_thw(
            grid,
            spatial_merge_size,
            key=kind.grid_key,
            item=kind.name,
            single_frame=kind.token_type != VIDEO_TOKEN_TYPE,
        )
        if not is_integer_tensor(row_ids):
            raise MediaBatchError(f"{kind.row_ids_key} must be an integer tensor, got {row_ids.dtype}")
        if row_ids.ndim != 1 or row_ids.shape[0] != grid.shape[0]:
            raise MediaBatchError(
                f"{kind.row_ids_key} must hold one row id per {kind.name} ({grid.shape[0]}), "
                f"got shape {tuple(row_ids.shape)}"
            )
        if row_ids.numel():
            if int(row_ids.min()) < 0 or int(row_ids.max()) >= n_rows:
                raise MediaBatchError(f"{kind.row_ids_key} must be in [0, {n_rows}), got {row_ids.tolist()}")
            if (row_ids[1:] < row_ids[:-1]).any():
                raise MediaBatchError(
                    f"{kind.row_ids_key} must be non-decreasing (media in row order), got {row_ids.tolist()}"
                )
        patches = int(_patch_counts(grid).sum())
        if values.ndim < 1 or int(values.shape[0]) != patches:
            raise MediaBatchError(
                f"{kind.values_key} has {int(values.shape[0]) if values.ndim else 0} patches but "
                f"{kind.grid_key} describes {patches}"
                + _for_model(spec)
            )
        if spec.pixel_row_width is None:
            continue
        if is_integer_tensor(values):
            # Patch numbers standing in for the pixels: one per patch, gathered back into pixel rows later.
            if values.ndim != 2 or int(values.shape[1]) != 1:
                raise MediaBatchError(
                    f"{spec.label} expects integer {kind.values_key} to be patch numbers, one per {kind.name} "
                    f"token ([patches, 1]), got shape {tuple(values.shape)}"
                )
        else:
            width = math.prod(int(size) for size in values.shape[1:])
            if values.ndim < 2 or width != spec.pixel_row_width:
                raise MediaBatchError(
                    f"{spec.label} expects {kind.values_key} rows of {spec.pixel_row_width} values (one per "
                    f"{kind.name} token), got shape {tuple(values.shape)}"
                )


def _for_model(spec: MediaSpec) -> str:
    return f" ({spec.name})" if spec.name else ""


def select_media_rows(
    media: Mapping[str, Any],
    index: torch.Tensor,
    n_rows: int,
    *,
    spec: MediaSpec,
    spatial_merge_size: Optional[int],
) -> Dict[str, Any]:
    """The media of the rows named by ``index``, in that order, with row ids renumbered to positions in ``index``."""
    check_media(media, n_rows, spec=spec, spatial_merge_size=spatial_merge_size)
    selected: Dict[str, Any] = dict(media)
    rows = [int(row) for row in index.tolist()]
    for kind in _present_kinds(media, spec):
        values, grid, row_ids = (media[key] for key in kind.keys)
        patch_counts = _patch_counts(grid)
        patch_starts = torch.cumsum(patch_counts, dim=0) - patch_counts
        items: List[int] = []
        new_row_ids: List[int] = []
        for position, row in enumerate(rows):
            owned = torch.nonzero(row_ids == row).flatten().tolist()
            items.extend(owned)
            new_row_ids.extend([position] * len(owned))
        item_index = torch.as_tensor(items, dtype=torch.long)
        patch_index = (
            torch.cat([torch.arange(int(patch_starts[i]), int(patch_starts[i] + patch_counts[i])) for i in items])
            if items
            else torch.zeros(0, dtype=torch.long)
        )
        selected[kind.values_key] = values.index_select(0, patch_index.to(values.device))
        selected[kind.grid_key] = grid.index_select(0, item_index.to(grid.device))
        selected[kind.row_ids_key] = torch.as_tensor(new_row_ids, dtype=row_ids.dtype, device=row_ids.device)
    return selected


def media_token_spans(
    media: Mapping[str, Any],
    kind: MediaKind,
    mm_token_type_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    spatial_merge_size: int,
    *,
    spec: MediaSpec,
) -> torch.Tensor:
    """``[items, 2]`` packed ``[start, end)`` token span of every item of ``kind``, first token to last.

    Items take the call's ``kind`` tokens in packed order, each as many as ``spec.item_tokens`` gives its grid.
    An image's tokens have to be one contiguous run; a video's have to be ``t`` contiguous frame runs of equal
    size with only text between them. Each item's span has to sit inside the row its row id names, and the
    call's ``kind`` token count has to equal what the grids expand to. Token types cannot tell one video from
    the next, so a video's frames are the next ``t`` frame runs in packed order, as ``mrope_position_ids`` reads
    them too. The media is checked first (``check_media``) against the call's rows.
    """
    if kind not in spec.kinds:
        raise ValueError(f"{kind.name} media is not one of the spec's kinds {list(spec.modalities)}")
    merge_size = spec.checked_merge_size(spatial_merge_size)
    check_media(media, int(cu_seqlens.numel()) - 1, spec=spec, spatial_merge_size=merge_size)
    if merge_size is None:
        raise ValueError("placing media tokens needs the model's spatial_merge_size to expand its grids")
    return _token_spans(media, kind, mm_token_type_ids, cu_seqlens, merge_size, spec)


def _token_spans(
    media: Mapping[str, Any],
    kind: MediaKind,
    mm_token_type_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    spatial_merge_size: int,
    spec: MediaSpec,
) -> torch.Tensor:
    # On CPU once: the loop reads them per item (per frame for video), one device sync each on GPU.
    grid, row_ids = media[kind.grid_key].cpu(), media[kind.row_ids_key].cpu()
    token_counts = spec.item_tokens(grid, spatial_merge_size)
    token_types = mm_token_type_ids.reshape(-1).cpu()
    positions = torch.nonzero(token_types == kind.token_type).flatten()
    if int(positions.numel()) != int(token_counts.sum()):
        raise MediaBatchError(
            f"the packed call has {int(positions.numel())} {kind.name} tokens but {kind.grid_key} expands to "
            f"{int(token_counts.sum())} at spatial_merge_size {spatial_merge_size}"
            + _for_model(spec)
        )
    spans = torch.zeros(int(grid.shape[0]), 2, dtype=torch.long)
    offset = 0
    boundaries = cu_seqlens.tolist()
    for item, count in enumerate(token_counts.tolist()):
        item_positions = positions[offset : offset + count]
        offset += count
        if count == 0:
            raise MediaBatchError(f"{kind.name} {item} expands to no tokens")
        if kind.token_type == VIDEO_TOKEN_TYPE:
            _check_video_frames(kind.name, item, grid[item], item_positions, token_types, spatial_merge_size)
        elif int(item_positions[-1]) - int(item_positions[0]) + 1 != count:
            raise MediaBatchError(f"{kind.name} {item}'s {count} tokens are not contiguous in the packed call")
        start, last = int(item_positions[0]), int(item_positions[-1])
        row = int(row_ids[item])
        if not (boundaries[row] <= start and last < boundaries[row + 1]):
            raise MediaBatchError(
                f"{kind.name} {item} belongs to row {row} ([{boundaries[row]}, {boundaries[row + 1]})) but its "
                f"tokens are at [{start}, {last + 1})"
            )
        spans[item, 0], spans[item, 1] = start, last + 1
    return spans


def _check_video_frames(
    name: str,
    item: int,
    grid: torch.Tensor,
    positions: torch.Tensor,
    token_types: torch.Tensor,
    spatial_merge_size: int,
) -> None:
    """Refuse a video whose ``positions`` are not its frames' contiguous runs with only text between them.

    ``positions`` are the item's tokens, as many as its spec counts, and its ``t`` frames share them evenly.
    Frames may also sit back to back, with no text between, so a run is cut into frames by the grid alone.
    """
    frames = int(grid[0])
    frame_tokens, remainder = divmod(int(positions.numel()), frames)
    if remainder:
        raise MediaBatchError(
            f"{name} {item}'s grid {grid.tolist()} does not split into {frames} frames of whole merged "
            f"tokens at spatial_merge_size {spatial_merge_size}"
        )
    previous_last = None
    for frame in range(frames):
        frame_positions = positions[frame * frame_tokens : (frame + 1) * frame_tokens]
        start, last = int(frame_positions[0]), int(frame_positions[-1])
        if last - start + 1 != frame_tokens:
            raise MediaBatchError(
                f"{name} {item}'s frame {frame} ({frame_tokens} tokens) is not contiguous in the packed call"
            )
        if previous_last is not None:
            between = token_types[previous_last + 1 : start]
            if (between != TEXT_TOKEN_TYPE).any():
                raise MediaBatchError(
                    f"{name} {item} has non-text tokens (types {sorted(set(between.tolist()) - {TEXT_TOKEN_TYPE})}) "
                    f"between its frames {frame - 1} and {frame}, at [{previous_last + 1}, {start})"
                )
        previous_last = last


def window_media(
    media: Mapping[str, Any],
    mm_token_type_ids: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    window: Tuple[int, int],
    *,
    spec: MediaSpec,
    spatial_merge_size: Optional[int],
    boundaries: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """The media one ``[start, end)`` token window needs: every item whose span sits inside it, whole.

    An item whose span straddles a window boundary -- some of its tokens before it and some at or after it -- is
    refused with a ``MediaStraddleError`` naming the item, its span and the boundary, unless the spec's
    ``items_may_cross_windows`` is set. ``boundaries`` are the token offsets where the call's windows meet, so that
    every window of one call refuses the same straddle; they default to this window's own ``start`` and ``end``. To
    avoid a straddle, move the boundary off the item: pad or reorder the text before the item so it lands wholly in
    one window.

    With ``items_may_cross_windows`` set, nothing is refused: the window gets every item with a token in it, whole,
    and ``window_offset_key(kind)`` holds ``[1]``, how many of its first item's tokens sit before ``start`` (0 when
    that item starts inside the window or the window has none), so the model can take that item's rows from there.

    A kind with no item in the window keeps its keys, with zero items, so every window of a call carries the
    same set of leaves. The media is checked first (``check_media``) against the call's rows.
    """
    kinds = _present_kinds(media, spec)
    if not kinds:
        return dict(media)
    spatial_merge_size = spec.checked_merge_size(spatial_merge_size)
    if spatial_merge_size is None:
        raise ValueError("splitting a call that carries media needs spatial_merge_size to locate media tokens")
    if mm_token_type_ids is None:
        raise MediaBatchError("splitting a call that carries media needs its packed mm_token_type_ids")
    check_media(media, int(cu_seqlens.numel()) - 1, spec=spec, spatial_merge_size=spatial_merge_size)
    window_start, window_end = window
    cuts = sorted({window_start, window_end} if boundaries is None else {int(cut) for cut in boundaries})
    result: Dict[str, Any] = dict(media)
    for kind in kinds:
        values, grid, row_ids = (media[key] for key in kind.keys)
        spans = _token_spans(media, kind, mm_token_type_ids, cu_seqlens, spatial_merge_size, spec)
        if spec.items_may_cross_windows:
            inside = torch.nonzero((spans[:, 0] < window_end) & (spans[:, 1] > window_start)).flatten()
            offset = max(window_start - int(spans[inside[0], 0]), 0) if inside.numel() else 0
            result[window_offset_key(kind)] = torch.tensor([offset], dtype=torch.long)
        else:
            for item, (start, end) in enumerate(spans.tolist()):
                for cut in cuts:
                    if start < cut < end:
                        raise MediaStraddleError(kind.name, item, (start, end), cut)
            inside = torch.nonzero((spans[:, 0] >= window_start) & (spans[:, 1] <= window_end)).flatten()
        patch_counts = _patch_counts(grid)
        patch_starts = torch.cumsum(patch_counts, dim=0) - patch_counts
        patch_index = (
            torch.cat([torch.arange(int(patch_starts[i]), int(patch_starts[i] + patch_counts[i])) for i in inside])
            if inside.numel()
            else torch.zeros(0, dtype=torch.long)
        )
        result[kind.values_key] = values.index_select(0, patch_index.to(values.device))
        result[kind.grid_key] = grid.index_select(0, inside.to(grid.device))
        result[kind.row_ids_key] = row_ids.index_select(0, inside.to(row_ids.device))
    return result
