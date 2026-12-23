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

"""Splitting one packed model call across sequence shards, and mapping a shard's tokens back to rows."""

from __future__ import annotations

from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import cast

import torch

from .groups import batch_tensor
from .layout import PackedLayout
from .layout import layout_for_own_positions
from .layout import layout_for_position_ids
from .layout import require_stash_inside_context
from .media import split_media
from .media import window_media
from .media_spec import MediaSpec
from .pack import PackMetadata
from .pack import is_mrope_position_ids
from .walk import map_batch_values


def token_window(padded_tokens: int, shard_count: int, shard_index: int) -> tuple[int, int]:
    """The ``[start, end)`` packed-token window owned by ``shard_index``."""
    if shard_count <= 0:
        raise ValueError(f"shard_count must be positive, got {shard_count}")
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard_index must be in [0, {shard_count}), got {shard_index}")
    if padded_tokens % shard_count != 0:
        raise ValueError(
            f"packed tokens ({padded_tokens}) must divide by shard_count ({shard_count}); "
            "pad the call with pad_packed_microbatch first"
        )
    window_tokens = padded_tokens // shard_count
    start = shard_index * window_tokens
    return start, start + window_tokens


def token_shard(
    packed: Dict[str, Any],
    metadata: PackMetadata,
    shard_count: int,
    shard_index: int,
    *,
    spec: Optional[MediaSpec] = None,
    spatial_merge_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Slice a packed ``[1, T, ...]`` call down to one shard's contiguous token window.

    Concatenating the shards' windows in index order reproduces the packed sequence exactly, which is what the
    provider adapters rely on when they all-gather ``position_ids`` to rebuild global varlen boundaries.
    Multimodal ``[channels, 1, T]`` positions are cut on their token axis the same way.

    Media is not cut: a window gets every image or video whose tokens sit inside it, whole (``window_media``).
    An item whose tokens straddle any of the call's window boundaries is refused on every shard alike, with a
    ValueError naming the item, its token span and the boundary; a caller avoids it by moving the boundary off
    the item, padding or reordering the text before it. Finding those tokens takes the call's packed
    ``mm_token_type_ids``, the model's media ``spec`` and its ``spatial_merge_size``, which a call carrying media
    must pass.

    Each window owns its storage. A slice of a ``[1, T]`` tensor is already contiguous, so ``contiguous()`` would
    return a view of the whole call, and pickling a view copies its whole storage.
    """
    start, end = token_window(metadata.padded_tokens, shard_count, shard_index)
    unpadded_tokens = int(metadata.cu_seqlens[-1])
    packed, media = split_media(packed, spec=spec)

    def sliced(key: str, value):
        if is_mrope_position_ids(key, value, metadata.padded_tokens):
            return value[:, :, start:end].clone(memory_format=torch.contiguous_format)
        if torch.is_tensor(value) and value.ndim >= 2:
            token_count = int(value.shape[1])
            if token_count == metadata.padded_tokens:
                return value[:, start:end].clone(memory_format=torch.contiguous_format)
            if token_count == unpadded_tokens != metadata.padded_tokens:
                raise ValueError(
                    f"{key!r} still has the unpadded token width ({token_count}, packed width is "
                    f"{metadata.padded_tokens}), so it would reach the worker whole while the rest of the "
                    "call arrives sharded; pass the whole call through pad_packed_microbatch"
                )
        return value

    window = map_batch_values(packed, sliced)
    if media:
        assert spec is not None, "split_media refuses media leaves without a spec"
        window.update(
            window_media(
                media,
                batch_tensor(packed, "mm_token_type_ids", min_dims=2),
                metadata.cu_seqlens,
                (start, end),
                spec=spec,
                spatial_merge_size=spatial_merge_size,
                boundaries=range(0, metadata.padded_tokens + 1, max(end - start, 1)),
            )
        )
    return window


def window_cu_seqlens(
    metadata: PackMetadata,
    shard_count: int,
    shard_index: int,
) -> torch.Tensor:
    """Varlen boundaries for one shard's window: each row's tokens as they appear inside that window.

    Loss code reads these boundaries to reduce per-row (per-rollout) sums out of a packed window, so the
    contract is one segment per packed row -- boundary count is ``batch_size + 1`` no matter how the window
    falls. A row the shard does not reach at all becomes an empty segment, and a row it only partly holds
    becomes that part; summing a row across the shards recovers the whole row.

    Any tail padding (added so the token axis divides by ``shard_count``) is folded into the last row's
    segment rather than becoming a segment of its own: pad tokens carry ``IGNORE_INDEX`` labels and zero loss
    weight, so they add nothing to that row's sums, and the boundaries still cover the window exactly, which
    is what packed loss reductions check.
    """
    window_start, window_end = token_window(metadata.padded_tokens, shard_count, shard_index)
    boundaries = metadata.cu_seqlens.clamp(min=window_start, max=window_end) - window_start
    boundaries = boundaries.to(dtype=torch.int32)
    boundaries[-1] = window_end - window_start
    return boundaries


_FROM_ACTIVE_CONTEXT: Any = object()


def row_position_ids(position_ids: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Return the row-position channel of packed M-RoPE positions, or the positions unchanged."""
    if position_ids is not None and position_ids.ndim == 3:
        return position_ids[0]
    return position_ids


def cu_seqlens_from_position_ids(
    position_ids: torch.Tensor, stash: PackedLayout | None = _FROM_ACTIVE_CONTEXT
) -> torch.Tensor:
    """Varlen boundaries of a packed sequence, read back out of its ``position_ids``.

    Packing writes each row's positions starting from 0, so a 0 anywhere but the first token marks the start of
    the next row. That makes the positions a self-describing layout: whoever holds them can rebuild the segment
    boundaries without being told the row lengths, which is what lets a rank recover the *global* boundaries
    from all-gathered positions after its own window has lost sight of where its rows began.

    Padding appended by ``pad_packed_microbatch`` carries position 0, so each pad token reads as its own
    single-token segment rather than extending the row it follows.

    Inside a prefix-sharing ``using_layout`` the positions are not read for boundaries: the active ``PackedLayout``
    segments are returned, and ``position_ids`` must cover exactly that layout's packed tokens. Nested contexts with
    different layouts raise, since this function cannot tell which call it serves. Inside one unshared context, the
    layout's segments are returned for its own positions, which also covers rows whose positions do not start at 0;
    any other positions (padded calls, SP shards) are read as above.

    A caller that has a module passes its ``stash`` (``None`` when it has none). The active contexts are then not
    searched: the stash decides as the single active layout would, and no stash inside a sharing context raises,
    since the positions may belong to another model's call.
    """
    if not torch.is_tensor(position_ids) or position_ids.ndim < 1:
        raise ValueError(f"position_ids must be a tensor with at least one dimension, got {position_ids!r}")
    flat = cast(torch.Tensor, row_position_ids(position_ids)).reshape(-1)
    if stash is _FROM_ACTIVE_CONTEXT:
        layout = layout_for_position_ids(flat)
    else:
        require_stash_inside_context("packed boundaries from position_ids", stash)
        layout = layout_for_own_positions(stash, flat)
    if layout is not None:
        if flat.numel() != layout.num_tokens:
            raise ValueError(
                f"active PackedLayout has {layout.num_tokens} packed tokens but position_ids has {flat.numel()}; "
                "sequence-parallel shards (SP >= 2) must be gathered to the whole call first, and padded calls "
                "(pad_packed_microbatch) are not supported under prefix sharing"
            )
        own = layout.position_ids.to(device=flat.device, dtype=flat.dtype)
        if not torch.equal(own, flat):
            raise ValueError(
                "position_ids are not the active prefix-sharing PackedLayout's own positions, so they belong to "
                "another call; wrap that model in its own using_layout (an unshared layout is fine)"
            )
        return layout.cu_seqlens.to(device=position_ids.device, dtype=torch.int32)
    if flat.numel() == 0:
        return torch.zeros(1, dtype=torch.int32, device=position_ids.device)
    segment_lengths = torch.cat([flat[0:1], flat[:-1][(flat == 0)[1:]] + 1, flat[-1:] + 1])
    return segment_lengths.cumsum(dim=0, dtype=torch.int32)


def window_row_pieces(
    window_values: torch.Tensor,
    metadata: PackMetadata,
    shard_count: int,
    shard_index: int,
) -> List[torch.Tensor]:
    """Split one shard's packed per-token window back into per-row pieces, in packed row order.

    A row's tokens are contiguous inside the packed call, so each shard holds a prefix, a suffix, a middle
    slice, or nothing of any given row. Concatenating the shards' pieces for a row in shard order rebuilds that
    row's tokens, which is the layout the head-side restore expects.

    ``window_values`` must carry the window's tokens on its leading axis. A value with no token axis -- a
    scalar model output such as the loss a forward returns when it is given labels -- has no tokens to cut at
    the row boundaries, and naming that here keeps it from reading as a malformed window further down.
    """
    if not torch.is_tensor(window_values) or window_values.ndim < 1:
        raise ValueError(f"window_values must be a tensor with a token axis, got {window_values!r}")
    if window_values.ndim >= 2 and window_values.shape[0] == 1:
        window_values = window_values.squeeze(0)
    window_start, window_end = token_window(metadata.padded_tokens, shard_count, shard_index)
    if int(window_values.shape[0]) != window_end - window_start:
        raise ValueError(
            f"window has {int(window_values.shape[0])} tokens but shard {shard_index} owns {window_end - window_start}"
        )

    pieces: List[torch.Tensor] = []
    boundaries = metadata.cu_seqlens.tolist()
    for row in range(metadata.batch_size):
        row_start = int(boundaries[row])
        row_end = int(boundaries[row + 1])
        overlap_start = max(row_start, window_start)
        overlap_end = min(row_end, window_end)
        if overlap_end <= overlap_start:
            pieces.append(window_values[:0])
            continue
        pieces.append(window_values[overlap_start - window_start : overlap_end - window_start])
    return pieces
