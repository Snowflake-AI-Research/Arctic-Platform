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

"""How a model lays out its media, looked up by ``model_type``.

A ``MediaSpec`` states, for one model family, everything packing needs to place its media: the media kinds and
their batch leaf names, the placeholder token ids, the spatial merge factor, how many tokens each item expands to,
and how to build a packed call's position ids. The helpers in ``media.py`` take a spec and read the layout from it,
so a caller asks ``media_spec_for(model_type)`` instead of assuming one, and a family with another layout
registers its own entry with ``register_media_spec``. ``media_spec_for`` gives None for a model type with no spec.

The Qwen-VL entry: placeholder ids from the config's ``image_token_id`` / ``video_token_id``, the leaves of
``IMAGE_MEDIA`` and ``VIDEO_MEDIA``, ``t * h * w / merge**2`` tokens per item, and ``[4, 1, T]`` M-RoPE positions
(``mrope_position_ids``).

``run_pipeline`` takes its media kinds, its spatial merge factor and its position ids from the spec of the engine's
``model_type``. A model type with no spec keeps what ``run_pipeline`` did before specs: ``pixel_values`` and
``image_grid_thw`` reach the engine as sent (no M-RoPE positions, no row ids; the model builds its own positions), and
any other media key is refused for it.

The Inkling 2 entry (``inkling2``): images only, cut by its processor into 40x40 tiles with no resize, one token per
tile, so its grid ``[1, ceil(H / 40), ceil(W / 40)]`` counts tokens (``t * h * w``, no merge) and each token's pixel
row is ``40 * 40 * 3`` values; one pad per token (the config's ``image_token_id``, top level or under
``text_config``, else the processor's 200054); ``"1d"`` positions, an arange per packed row in which image tokens
take ordinary sequential positions. Its images are tiled on CPU (``tiles.py``). Inkling 2 takes no video, but the
inference server serves a video to it as timestamped frames: per frame picked by the engine's video loader,
``<{t:.1f} seconds>`` (``frame_timestamp_text``) then the frame as an image. A prompt marks such a video with
``video_frames_token_id`` (200055).

Inkling 2's ids per image, the one layout every path keeps:

* In a training batch (what the model's forward sees), each image is its marker ``<|content_image|>`` (200005,
  ``INKLING2_IMAGE_MARKER_ID``) then one pad (200054) per tile: ``200005, 200054 x t*h*w``. These are the ids
  Hugging Face's processor gives for the same chat: the checkpoint's chat template renders an image part as
  ``<|content_image|><|unused_200054|>`` between the message's role token and ``<|end_message|>``, as it renders a
  text part as ``<|content_text|>`` then the text, and ``Inkling2Processor`` repeats the one 200054 once per tile.
  Only the pads are the image's tokens (``placeholder_ids``, typed as image in ``mm_token_type_ids``); the marker
  is an ordinary token with its own position, as the role token and ``<|end_message|>`` around it are.
* In a sampling prompt sent to the engine (vLLM 0.35.0), each image is the marker alone: one 200005, no pad
  (``prompt_placeholder_ids``). vLLM's Inkling 2 processor replaces each 200005 with ``200005, 200054 x t*h*w``, so
  the prompt ids the engine returns are the training layout above. A prompt that already carries the pads would get
  them twice, and one with bare 200054 runs and no marker is refused for having fewer placeholders than images.
* A video served as frames is, per frame, the timestamp text then one image in the same layout: unexpanded
  ``<{t:.1f} seconds>`` then 200005 in the prompt, ``<{t:.1f} seconds>``, 200005, 200054 x tiles once expanded.

These model types have a forward that reads ``[4, B, T]`` M-RoPE ``position_ids`` and takes
both ``pixel_values`` and ``pixel_values_videos``: ``qwen4_exp``, ``qwen4_moe`` and ``qwen3_5_moe`` on Arctic modeling,
and ``qwen3_5`` on transformers' ``Qwen3_5ForConditionalGeneration`` (loaded via ``AutoModelForImageTextToText``
in the ``huggingface`` loader with ``DummyVisionForwardMixin`` and ``keep_text_varlen_kwargs_out_of``). Other
Qwen vision-language model types (``qwen3_vl``, ``qwen3_vl_moe``) are left out for their own change. Spec'd media
for them would reach a forward that misreads it.

``cosmos3_omni`` is registered on transformers' own forward, for the Cosmos3 reasoner checkpoint: it has no Arctic
modeling, and transformers' ``Cosmos3OmniForConditionalGeneration`` is a ``Qwen3VLForConditionalGeneration`` with
nothing added (loaded via ``AutoModelForImageTextToText`` in the ``huggingface`` loader), whose language model,
``Qwen3VLTextModel``, reads ``[4, B, T]`` positions as a text row over three M-RoPE rows and takes both
``pixel_values`` and ``pixel_values_videos``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import Dict
from typing import FrozenSet
from typing import Mapping
from typing import Optional
from typing import Tuple

import torch

from .mrope import IMAGE_TOKEN_TYPE
from .mrope import VIDEO_TOKEN_TYPE
from .mrope import mrope_position_ids


@dataclass(frozen=True)
class MediaKind:
    """One media kind's batch leaves (values, grid, row ids) and its ``mm_token_type_ids`` value."""

    name: str
    values_key: str
    grid_key: str
    row_ids_key: str
    token_type: int

    @property
    def keys(self) -> Tuple[str, str, str]:
        return (self.values_key, self.grid_key, self.row_ids_key)


IMAGE_MEDIA = MediaKind("image", "pixel_values", "image_grid_thw", "image_row_ids", IMAGE_TOKEN_TYPE)
VIDEO_MEDIA = MediaKind("video", "pixel_values_videos", "video_grid_thw", "video_row_ids", VIDEO_TOKEN_TYPE)


def window_offset_key(kind: MediaKind) -> str:
    """The leaf a window of an ``items_may_cross_windows`` call carries: ``[1]``, how many tokens of the window's
    first ``kind`` item sit before the window (0 when it starts inside)."""
    return f"{kind.name}_window_token_offset"


# ``MediaSpec.position_kind``: ``[4, 1, T]`` M-RoPE positions (Qwen-VL), or plain ``[1, T]`` positions that restart
# at 0 in each packed row, media tokens taking ordinary sequential positions as text does.
MROPE_POSITIONS = "mrope"
ONE_D_POSITIONS = "1d"
POSITION_KINDS = (MROPE_POSITIONS, ONE_D_POSITIONS)


def merged_item_tokens(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """``[items]`` token count of each ``[t, h, w]`` grid: its patches over ``spatial_merge_size**2``."""
    return grid_thw.to(torch.long).prod(dim=1) // (spatial_merge_size**2)


@dataclass(frozen=True)
class MediaSpec:
    """One model family's media layout.

    * ``kinds`` -- the media kinds the model takes, each with its batch leaf names (values, grid, row ids) and
      its ``mm_token_type_ids`` value; ``modalities`` are their names, in order, and ``keys`` all their leaves.
    * ``placeholder_ids(config)`` -- ``{modality: token id}`` of the placeholder token each item's tokens use,
      read from the model's config (a ``PretrainedConfig`` or its ``config.json`` dict).
    * ``prompt_placeholder_ids(config)`` -- ``{modality: token id}`` a sampling prompt marks each item with, the
      token the engine's processor expands; None: the same as ``placeholder_ids``. Inkling 2's is its image marker
      200005, which the engine keeps before the item's 200054 pads.
    * ``spatial_merge_size(config)`` -- the vision tower's spatial merge factor, read from the model's config.
    * ``position_ids(media, mm_token_type_ids, cu_seqlens, spatial_merge_size)`` -- the position ids of a packed
      call carrying ``media`` (its media leaves, by this spec's keys).
    * ``item_tokens(grid_thw, spatial_merge_size)`` -- ``[items]`` token count of each ``[items, 3]`` grid; a
      video's tokens split evenly over its ``t`` frames. Defaults to ``t * h * w / merge**2``.
    * ``processor_layout(kind, data)`` -- one item's ``(values, grid)`` in the batch layout from vLLM's processor
      output ``data`` (``MediaPreprocessor``), for a model whose processor returns another layout. ``None`` reads
      the batch's own leaf names, as vLLM's Qwen-VL processors return them.
    * ``position_kind`` -- ``"mrope"`` (``[4, 1, T]`` positions, the default) or ``"1d"`` (``[1, T]`` positions,
      an arange per packed row). The RL processor path, packing and windowing branch on it.
    * ``pixel_row_width`` -- values per pixel row (``values.shape[1:]`` multiplied out) when the model fixes it, as
      a tiling processor does; None leaves the width unchecked. Only floating-point values (pixel rows) are held to
      it: integer values are patch numbers, ``[patches, 1]``, and ``check_media`` checks that shape instead.
    * ``name`` -- the model type the spec was written for, named in its error messages.
    * ``bytes_processor(model_path, kind, data, index)`` -- one encoded item's ``(values, grid)`` in the batch
      layout, built without vLLM (``MediaPreprocessor``); None runs vLLM's processor for the model.
    * ``bytes_processing_check(processing)`` -- refuses (``MediaBatchError``) the sampler's media settings
      (``MediaProcessing``) that ``bytes_processor`` cannot apply as the sampler does; None checks nothing.
    * ``grid_counts_tokens`` -- the grids count language-model tokens, with no spatial merge: the merge size is 1,
      and a caller may leave it out (None); any other merge size is refused (``checked_merge_size``).
    * ``video_frames_token_id`` -- for a model that takes images only, the placeholder id a prompt marks a video
      with when the server serves that video as timestamped frames (``frames_prompt_ids``): each frame its
      ``frame_timestamp_text`` then one image's prompt placeholder (``sampling_placeholder_ids``). It never
      reaches the engine. None: no video.
    * ``items_may_cross_windows`` -- an item may straddle a sequence-parallel window boundary: ``window_media``
      gives each window every item it touches, whole, with the first item's token offset, instead of refusing the
      straddle (``MediaStraddleError``). Default False; only Inkling 2 sets it.
    """

    kinds: Tuple[MediaKind, ...]
    placeholder_ids: Callable[[Any], Dict[str, int]]
    spatial_merge_size: Callable[[Any], int]
    position_ids: Callable[[Mapping[str, Any], torch.Tensor, torch.Tensor, int], torch.Tensor]
    item_tokens: Callable[[torch.Tensor, int], torch.Tensor] = merged_item_tokens
    processor_layout: Optional[Callable[[MediaKind, Any], Tuple[Any, Any]]] = None
    position_kind: str = MROPE_POSITIONS
    pixel_row_width: Optional[int] = None
    name: str = ""
    bytes_processor: Optional[Callable[[str, MediaKind, bytes, int], Tuple[Any, Any]]] = None
    bytes_processing_check: Optional[Callable[[Any], None]] = None
    grid_counts_tokens: bool = False
    video_frames_token_id: Optional[int] = None
    prompt_placeholder_ids: Optional[Callable[[Any], Dict[str, int]]] = None
    items_may_cross_windows: bool = False

    def sampling_placeholder_ids(self, config: Any) -> Dict[str, int]:
        """``{modality: token id}`` a sampling prompt marks each item with (``prompt_placeholder_ids``, else
        ``placeholder_ids``)."""
        ids = self.prompt_placeholder_ids if self.prompt_placeholder_ids is not None else self.placeholder_ids
        return ids(config)

    def __post_init__(self) -> None:
        names = [kind.name for kind in self.kinds]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"a media spec needs one or more distinct media kinds, got {names}")
        if self.position_kind not in POSITION_KINDS:
            raise ValueError(
                f"a media spec's position_kind must be one of {list(POSITION_KINDS)}, got {self.position_kind!r}"
            )
        if self.pixel_row_width is not None and int(self.pixel_row_width) < 1:
            raise ValueError(f"a media spec's pixel_row_width must be at least 1, got {self.pixel_row_width}")
        if self.video_frames_token_id is not None and (VIDEO_MEDIA.name in names or IMAGE_MEDIA.name not in names):
            raise ValueError("only a media spec that takes images and no video can take video as frames")

    def checked_merge_size(self, spatial_merge_size: Optional[int]) -> Optional[int]:
        """The merge size to check this spec's grids at: ``spatial_merge_size`` as given, or 1 for a spec whose grids
        count tokens, which refuses any other."""
        if not self.grid_counts_tokens:
            return spatial_merge_size
        if spatial_merge_size not in (None, 1):
            raise ValueError(
                f"{self.label} grids count tokens with no spatial merge, so its spatial_merge_size is 1, not"
                f" {spatial_merge_size}"
            )
        return 1

    @property
    def label(self) -> str:
        """The model this spec describes, for error messages."""
        return self.name or "this model"

    @property
    def modalities(self) -> Tuple[str, ...]:
        return tuple(kind.name for kind in self.kinds)

    @property
    def keys(self) -> FrozenSet[str]:
        return frozenset(key for kind in self.kinds for key in kind.keys)

    def kind(self, modality: str) -> MediaKind:
        """The ``MediaKind`` (leaf names, token type) of ``modality``."""
        for kind in self.kinds:
            if kind.name == modality:
                return kind
        raise KeyError(f"no {modality!r} media in this spec; it has {list(self.modalities)}")


def _config_value(config: Any, key: str) -> Any:
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def config_placeholder_ids(config: Any) -> Dict[str, int]:
    """``{modality: token id}`` from the config's ``image_token_id`` / ``video_token_id``.

    Each id is read top-level, then from ``text_config``; a kind with neither is left out. The Qwen-VL spec reads its
    ids this way, and so does a caller that needs the ids of a model type with no spec.
    """
    text_config = _config_value(config, "text_config")
    ids = {}
    for modality, key in (("image", "image_token_id"), ("video", "video_token_id")):
        value = _config_value(config, key)
        if value is None and text_config is not None:
            value = _config_value(text_config, key)
        if value is not None:
            ids[modality] = int(value)
    return ids


def _qwen_vl_spatial_merge_size(config: Any) -> int:
    vision_config = _config_value(config, "vision_config")
    merge = None if vision_config is None else _config_value(vision_config, "spatial_merge_size")
    if merge is None:
        raise ValueError("a Qwen-VL config needs vision_config.spatial_merge_size")
    return int(merge)


def _qwen_vl_position_ids(
    media: Mapping[str, Any],
    mm_token_type_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    spatial_merge_size: int,
) -> torch.Tensor:
    return mrope_position_ids(
        mm_token_type_ids,
        cu_seqlens,
        spatial_merge_size=spatial_merge_size,
        image_grid_thw=media.get(IMAGE_MEDIA.grid_key),
        video_grid_thw=media.get(VIDEO_MEDIA.grid_key),
    )


QWEN_VL_MEDIA_SPEC = MediaSpec(
    kinds=(IMAGE_MEDIA, VIDEO_MEDIA),
    placeholder_ids=config_placeholder_ids,
    spatial_merge_size=_qwen_vl_spatial_merge_size,
    position_ids=_qwen_vl_position_ids,
)


def row_position_ids(
    media: Mapping[str, Any],
    mm_token_type_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    spatial_merge_size: int,
) -> torch.Tensor:
    """``[1, T]`` positions of a packed call: an arange restarting at 0 in each row (``cu_seqlens``), media tokens
    included; tokens past the last row continue its arange."""
    del media, spatial_merge_size
    tokens = int(mm_token_type_ids.shape[-1])
    boundaries = [int(cut) for cut in cu_seqlens.reshape(-1).tolist()]
    starts = torch.zeros(tokens, dtype=torch.long)
    for start in boundaries[:-1]:
        if 0 <= start < tokens:
            starts[start:] = start
    return (torch.arange(tokens, dtype=torch.long) - starts).unsqueeze(0).to(mm_token_type_ids.device)


def tile_item_tokens(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """``[items]`` token count of each ``[t, h, w]`` grid counted in language-model tokens: ``t * h * w``."""
    del spatial_merge_size
    return grid_thw.to(torch.long).prod(dim=1)


# Inkling 2: no resize; each image is padded to a multiple of 40 px and cut into 40x40 tiles, one token per tile, in
# raster order. ``image_grid_thw`` is ``[1, ceil(H / 40), ceil(W / 40)]`` in tokens, each token's pixel row is
# 40 * 40 * 3 values, the pad repeats once per token after the image's marker, and positions are 1-D.
INKLING2_TILE_SIZE = 40
INKLING2_PIXEL_ROW_WIDTH = INKLING2_TILE_SIZE * INKLING2_TILE_SIZE * 3
# The placeholder the Inkling 2 processor names (``<|unused_200054|>``), for a config that does not carry it.
INKLING2_IMAGE_TOKEN_ID = 200054
# ``<|content_image|>``: the marker before each image's pads, and the one token a sampling prompt sends per image
# (vLLM 0.35.0's Inkling 2 processor expands it to the marker then the pads).
INKLING2_IMAGE_MARKER_ID = 200005


# The placeholder a prompt marks an Inkling 2 video with (``<|unused_200055|>``): the server turns each into the
# video's timestamped frames, so the engine never sees it. Not the image's 200054, so that a prompt's images and videos
# keep their order.
INKLING2_VIDEO_FRAMES_TOKEN_ID = 200055


def frame_timestamp_text(frame_index: int, fps: float) -> str:
    """The text before a video frame served as an image: ``<{t:.1f} seconds>``, t = the frame's index / the fps."""
    if not fps or fps <= 0:
        raise ValueError(f"a video served as frames needs a positive fps, got {fps}")
    return f"<{frame_index / fps:.1f} seconds>"


def frames_prompt_ids(frame_indices: Any, fps: float, image_token_id: int, encode: Callable[[str], Any]) -> list:
    """A video's prompt ids as timestamped frames, one image placeholder per frame (unexpanded).

    Per frame, in order: ``encode(frame_timestamp_text(index, fps))`` (the model's tokenizer, no special tokens),
    then ``image_token_id``, the image's prompt placeholder (Inkling 2: its marker 200005); the engine expands each
    placeholder to the frame's tokens (Inkling 2: the marker then the frame's pads).
    """
    ids: list = []
    for index in frame_indices:
        ids.extend(int(token) for token in encode(frame_timestamp_text(int(index), fps)))
        ids.append(int(image_token_id))
    return ids


def _inkling2_placeholder_ids(config: Any) -> Dict[str, int]:
    ids = config_placeholder_ids(config)
    return {"image": ids.get("image", INKLING2_IMAGE_TOKEN_ID)}


def _inkling2_prompt_placeholder_ids(config: Any) -> Dict[str, int]:
    del config
    return {"image": INKLING2_IMAGE_MARKER_ID}


def inkling2_image_ids(tiles: int, pad_id: int = INKLING2_IMAGE_TOKEN_ID) -> list:
    """One Inkling 2 image's ids in a training batch, as the engine expands it: the marker, then ``tiles`` pads."""
    if int(tiles) < 1:
        raise ValueError(f"an Inkling 2 image has at least one tile, got {tiles}")
    return [INKLING2_IMAGE_MARKER_ID] + [int(pad_id)] * int(tiles)


def _inkling2_bytes_processor(model_path: str, kind: MediaKind, data: bytes, index: int) -> Tuple[Any, Any]:
    from .tiles import tiled_image_item

    return tiled_image_item(model_path, data, index)


def _inkling2_bytes_processing_check(processing: Any) -> None:
    from .tiles import check_tile_processing

    check_tile_processing(processing)


INKLING2_MEDIA_SPEC = MediaSpec(
    kinds=(IMAGE_MEDIA,),
    placeholder_ids=_inkling2_placeholder_ids,
    spatial_merge_size=lambda config: 1,
    position_ids=row_position_ids,
    item_tokens=tile_item_tokens,
    position_kind=ONE_D_POSITIONS,
    pixel_row_width=INKLING2_PIXEL_ROW_WIDTH,
    name="inkling2",
    bytes_processor=_inkling2_bytes_processor,
    bytes_processing_check=_inkling2_bytes_processing_check,
    grid_counts_tokens=True,
    video_frames_token_id=INKLING2_VIDEO_FRAMES_TOKEN_ID,
    prompt_placeholder_ids=_inkling2_prompt_placeholder_ids,
    items_may_cross_windows=True,
)

# Model types with the Qwen-VL layout whose forward takes images and videos and reads [4, B, T] M-RoPE positions;
# cosmos3_omni on transformers' Qwen3-VL forward (Qwen3VLTextModel). See the module docstring.
QWEN_VL_MODEL_TYPES = ("qwen4_exp", "qwen4_moe", "qwen3_5", "qwen3_5_moe", "cosmos3_omni")

_MEDIA_SPECS: Dict[str, MediaSpec] = {}


def register_media_spec(model_type: str, spec: MediaSpec) -> None:
    """Make ``spec`` the media layout of ``model_type``; a model type already registered is refused."""
    if not model_type:
        raise ValueError("register_media_spec needs a non-empty model_type")
    if not isinstance(spec, MediaSpec):
        raise TypeError(f"register_media_spec needs a MediaSpec, got {type(spec).__name__}")
    if model_type in _MEDIA_SPECS:
        raise ValueError(f"model_type {model_type!r} already has a media spec")
    _MEDIA_SPECS[model_type] = spec


def media_spec_for(model_type: str) -> Optional[MediaSpec]:
    """The media layout registered for ``model_type``, or None for a model with no registered media."""
    return _MEDIA_SPECS.get(model_type)


def registered_media_keys() -> FrozenSet[str]:
    """Every leaf name some registered spec reads as media.

    For telling whether a key is a media leaf at all without a model's spec in hand, e.g. to refuse one nested in a
    sub-dict, or one handed to code that would slice it by shape.
    """
    return frozenset(key for spec in _MEDIA_SPECS.values() for key in spec.keys)


def registered_media_kinds() -> Tuple[MediaKind, ...]:
    """Every distinct ``MediaKind`` of the registered specs, in registration order."""
    return tuple(dict.fromkeys(kind for spec in _MEDIA_SPECS.values() for kind in spec.kinds))


for _model_type in QWEN_VL_MODEL_TYPES:
    register_media_spec(_model_type, QWEN_VL_MEDIA_SPEC)
del _model_type
register_media_spec("inkling2", INKLING2_MEDIA_SPEC)
