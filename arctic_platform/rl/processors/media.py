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

"""Row-owned media (images, video) through ``run_pipeline``: which leaves are media, and what each model call gets.

``run_pipeline`` reads the media of a batch by the spec of the engine's ``model_type`` (``common.packing.media_spec``)
and hands each model call the media its rows own, with the spec's position ids. See ``docs/packing.md``.
"""

from __future__ import annotations

import torch

from arctic_platform.common.packing import MROPE_CHANNELS
from arctic_platform.common.packing import MediaSpec
from arctic_platform.common.packing import check_media
from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing import media_token_spans
from arctic_platform.common.packing import registered_media_keys
from arctic_platform.common.packing import registered_media_kinds
from arctic_platform.common.packing import select_media_rows
from arctic_platform.common.packing import split_media
from arctic_platform.common.packing.media_spec import ONE_D_POSITIONS
from arctic_platform.common.packing.mrope import is_integer_tensor


def has_media(media: dict) -> bool:
    # Any media leaf, not just pixel values: a grid or row ids sent without their pixels must reach check_media, which
    # refuses a kind whose leaves do not travel together.
    return any(value is not None for value in media.values())


def check_prepacked_media(engine, batch: dict, n_rows: int) -> dict:
    """*batch* for an already-packed call (``cu_seqlens`` on meta), refusing media run_pipeline cannot vouch for.

    The caller packed the call, so this path builds no M-RoPE positions and moves no media: it forwards the batch
    as sent. A model type with no media spec gets the same refusals as on the unpacked path (``split_engine_media``).
    With a spec, each kind's leaves are checked as on the other paths (``check_media``, against the call's
    ``n_rows`` rows): a grid without its pixels, or pixels that are not what the grid describes, are refused. Row
    ids may be left out, the caller having placed the media. Media also needs the caller's own ``[4, 1, T]`` M-RoPE
    ``position_ids`` over the call's ``T`` tokens (as ``mrope_position_ids`` builds them): text positions would
    silently mis-place every image and video token. A ``"1d"`` spec (Inkling 2) takes ``[T]`` or ``[1, T]`` integer
    positions instead, as text gets them. A media kind with no item in the call (``token_shard`` keeps
    empty kinds in a window with none) is left out, as on the unpacked path, so a window with no image or video runs
    the text-only path and its dummy vision forward.
    """
    _, media, media_spec = split_engine_media(engine, batch)
    if media_spec is None:
        return batch
    spec, spatial_merge_size = media_spec
    check_media(_with_placed_row_ids(media, spec), n_rows, spec=spec, spatial_merge_size=spatial_merge_size)
    empty = [
        kind for kind in spec.kinds if torch.is_tensor(media.get(kind.grid_key)) and media[kind.grid_key].shape[0] == 0
    ]
    if empty:
        batch = {key: value for key, value in batch.items() if not any(key in kind.keys for kind in empty)}
        media = {key: value for key, value in media.items() if not any(key in kind.keys for kind in empty)}
    if not has_media(media):
        return batch
    positions = batch.get("position_ids")
    input_ids = batch.get("input_ids")
    tokens = input_ids.shape[-1] if torch.is_tensor(input_ids) else None
    if spec.position_kind == ONE_D_POSITIONS:
        if not (
            torch.is_tensor(positions)
            and is_integer_tensor(positions)
            and (positions.dim() == 1 or (positions.dim() == 2 and positions.shape[0] == 1))
            and positions.shape[-1] == tokens
        ):
            shape = tuple(positions.shape) if torch.is_tensor(positions) else None
            raise ValueError(
                f"an already-packed {spec.label} call (cu_seqlens on meta) with media needs 1-D [{tokens}] or "
                f"[1, {tokens}] integer position_ids (an arange per packed row), got {shape}"
            )
        return batch
    if not (
        torch.is_tensor(positions)
        and positions.dim() == 3
        and tuple(positions.shape[:2]) == (MROPE_CHANNELS, 1)
        and positions.shape[-1] == tokens
    ):
        shape = tuple(positions.shape) if torch.is_tensor(positions) else None
        raise ValueError(
            f"an already-packed call (cu_seqlens on meta) with media needs [{MROPE_CHANNELS}, 1, {tokens}] M-RoPE"
            f" position_ids (build them with mrope_position_ids), got {shape}"
        )
    return batch


def _with_placed_row_ids(media: dict, spec: MediaSpec) -> dict:
    """``media`` with row 0 for every item of a kind sent without row ids, for ``check_media`` to check the rest."""
    media = dict(media)
    for kind in spec.kinds:
        grid = media.get(kind.grid_key)
        if media.get(kind.row_ids_key) is None and torch.is_tensor(grid) and grid.ndim >= 1:
            media[kind.row_ids_key] = torch.zeros(grid.shape[0], dtype=torch.long)
    return media


def media_with_row_ids(media: dict, n_rows: int, spec: MediaSpec, spatial_merge_size: int) -> dict:
    """``media`` with each kind's row ids.

    A one-row batch may omit them, as callers did before row ids existed (``pixel_values`` + ``image_grid_thw``
    alone): every item is that row's. A batch of more rows without them is refused with a ValueError, since which
    row owns which item cannot be known. A kind with no grid is left as sent, for ``check_media`` to refuse.
    """
    media = dict(media)
    for kind in spec.kinds:
        values = media.get(kind.values_key)
        if values is None or media.get(kind.row_ids_key) is not None:
            continue
        if n_rows != 1:
            raise ValueError(
                f"{kind.values_key} on a {n_rows}-row batch needs {kind.row_ids_key} to say which row owns each "
                "item; only a one-row batch may leave them out"
            )
        if media.get(kind.grid_key) is None:
            continue
        media[kind.row_ids_key] = torch.zeros(media[kind.grid_key].shape[0], dtype=torch.long)
    check_media(media, n_rows, spec=spec, spatial_merge_size=spatial_merge_size)
    return media


# The media keys run_pipeline forwarded before media specs existed; a model type with no spec still gets them as sent.
UNSPECCED_MEDIA_KEYS = frozenset({"pixel_values", "image_grid_thw"})


def split_engine_media(engine, batch: dict) -> tuple[dict, dict, tuple[MediaSpec, int] | None]:
    """``batch`` without the media run_pipeline places, that media, and the spec and merge factor that place it.

    The media is read by the spec of the engine's ``model_type``. With no media sent, or for a model type with no
    spec, the media is empty, the spec None, and ``batch`` comes back whole: for such a model, as before media specs,
    its ``pixel_values`` and ``image_grid_thw`` reach the engine with the rest of the batch, with no position ids
    built and no row id checks (the model builds its own positions, as an HF Qwen-VL does). Media keys run_pipeline
    did not forward then (video, row ids, window ranges) are refused for such a model with a ValueError naming its
    model type.

    With a spec, media takes the spec path: refused with a ValueError is a leaf another registered spec reads as media
    but this one does not take.
    """
    config = getattr(getattr(engine, "module", engine), "config", None)
    model_type = getattr(config, "model_type", None)
    spec = media_spec_for(model_type or "")
    media_keys = registered_media_keys()
    if spec is None:
        # Leaves at the top level ride with the batch; split_media still refuses one nested in a sub-dict.
        split_media({key: value for key, value in batch.items() if key not in media_keys})
        sent = {key for key in media_keys if batch.get(key) is not None}
        if not sent <= UNSPECCED_MEDIA_KEYS:
            raise ValueError(
                f"model_type {model_type!r} has no media spec, so it takes only {sorted(UNSPECCED_MEDIA_KEYS)} as"
                f" sent, not {sorted(sent - UNSPECCED_MEDIA_KEYS)}"
            )
        return dict(batch), {}, None
    rest, media = split_media(batch, spec=spec)
    untaken = sorted(key for key in media_keys - spec.keys if rest.get(key) is not None)
    if untaken:
        taken = sorted(kind.values_key for kind in spec.kinds)
        refused = sorted({kind.name for kind in registered_media_kinds() if set(kind.keys) & set(untaken)})
        raise ValueError(
            f"model_type {model_type!r} takes {taken} media, not {untaken}"
            + (f" (it takes {', '.join(spec.modalities)}, no {', '.join(refused)})" if refused else "")
        )
    if not has_media(media):
        return dict(batch), {}, None
    return rest, media, (spec, spec.spatial_merge_size(config))


def packed_media_kwargs(
    media: dict, mm_token_type_ids, cu_seqlens: torch.Tensor, spec: MediaSpec, spatial_merge_size: int
) -> dict:
    """Model inputs for row-owned ``media`` in one packed call: its pixels, grids and the spec's ``position_ids``.

    Each item's tokens must be where ``media_token_spans`` places them: in packed order, contiguous, inside the
    row its row id names, and as many as its grid expands to. A kind with no item in the call is
    left out, so a text-only microbatch of a media batch runs no vision forward. The spec builds ``position_ids``
    from the call's pixels and grids (Qwen-VL: ``[4, 1, T]`` M-RoPE), and every row restarts at 0, which is what
    the row gets alone.
    """
    if mm_token_type_ids is None:
        raise ValueError("a batch with media needs mm_token_type_ids to place image and video tokens")
    kwargs = {}
    for kind in spec.kinds:
        grid = media.get(kind.grid_key)
        if media.get(kind.values_key) is None:
            continue
        media_token_spans(media, kind, mm_token_type_ids, cu_seqlens, spatial_merge_size, spec=spec)
        if grid.shape[0]:
            kwargs[kind.values_key] = media[kind.values_key]
            kwargs[kind.grid_key] = grid
    kwargs["position_ids"] = spec.position_ids(kwargs, mm_token_type_ids, cu_seqlens, spatial_merge_size)
    return kwargs


def unpadded_media_kwargs(
    media: dict, media_spec: tuple[MediaSpec, int], cu_seqlens: torch.Tensor, mm_token_type_ids
) -> dict:
    """Model inputs for the media of a ``[B, S]`` batch unpadded to one ``[1, N]`` call, its rows (``cu_seqlens``)
    packed in order."""
    spec, spatial_merge_size = media_spec
    media = media_with_row_ids(media, int(cu_seqlens.numel()) - 1, spec, spatial_merge_size)
    return packed_media_kwargs(media, mm_token_type_ids, cu_seqlens.cpu(), spec, spatial_merge_size)


def split_packing_input(
    engine, batch: dict, meta: dict, n_rows: int
) -> tuple[dict, dict, tuple[MediaSpec, int] | None]:
    """The input the microbatch splitter cuts (``meta`` and ``batch``, batch first), the batch's media, and its spec.

    Media leaves count patches and items, not tokens, so the shape-based splitter would hand every microbatch all of
    them (or mis-slice them): they are kept out of the splitter's input, from ``meta`` too, and each microbatch takes
    the media its rows own instead (``microbatch_media_kwargs``). Like every model input, media reaches the engine
    only from batch. With no media, or a model with no media spec, media is split and packed with the rest, as before
    media specs.
    """
    batch_rest, media, media_spec = split_engine_media(engine, batch)
    if not has_media(media):
        return {**meta, **batch}, media, media_spec
    spec, spatial_merge_size = media_spec
    all_input = {**split_media(meta, spec=spec)[0], **batch_rest}
    return all_input, media_with_row_ids(media, n_rows, spec, spatial_merge_size), media_spec


def microbatch_media_kwargs(
    media: dict,
    media_spec: tuple[MediaSpec, int],
    rows: torch.Tensor,
    n_rows: int,
    mm_token_type_ids,
    cu_seqlens: torch.Tensor,
) -> dict:
    """Model inputs for the media of the packed microbatch of ``rows`` (indices into the ``n_rows``-row batch)."""
    spec, spatial_merge_size = media_spec
    rows_media = select_media_rows(media, rows, n_rows, spec=spec, spatial_merge_size=spatial_merge_size)
    return packed_media_kwargs(rows_media, mm_token_type_ids, cu_seqlens, spec, spatial_merge_size)
