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

Two model types are registered:

* ``qwen4_exp``: its Arctic modeling takes ``[4, 1, T]`` M-RoPE ``position_ids`` and both ``pixel_values`` and
  ``pixel_values_videos``. Other Qwen vision-language model types are left out until their Arctic code path does the
  same: Arctic's own ``qwen3_5_moe`` modeling flattens ``position_ids.view(-1)`` to find its packed rows and has no
  ``pixel_values_videos`` parameter, and ``qwen3_vl``, ``qwen3_vl_moe`` and ``qwen3_5`` have no Arctic modeling that
  reads ``[4, 1, T]`` positions. Spec'd media for them would reach a forward that misreads it.
* ``nemotron_h_omni`` (Nemotron 3.5 Super VL), images and videos, with ``[1, T]`` text positions
  (``text_position_ids``): its Nemotron-H language model has no rotary embedding, so the positions only mark where
  rows start. Its processor returns a
  ``[images, 2]`` ``image_grid_hw``; a caller sends it as ``image_grid_thw`` rows ``[1, h, w]``, so each image takes
  ``h * w / merge**2`` tokens like a Qwen image, with the merge factor from its pixel shuffle
  (``1 / downsample_ratio``). A video is sent as tubelet patches (two frames per tubelet, as its video embedder pairs
  them; ``modeling_nemotron_h_omni.video_patches_from_frames``) with ``video_grid_thw`` rows ``[t tubelets, h, w]``:
  each tubelet is one ``<img>...</img>`` run of ``h * w / merge**2`` tokens with its frame timestamps between runs,
  the layout ``media_token_spans`` checks. Its tokens use the image placeholder, so ``mm_token_type_ids`` tells the
  two kinds apart. The model prunes video tokens (EVS) only when ``video_pruning_rate > 0``; Arctic's forward never
  prunes, so a video's token count is known before the forward runs, and a sampler must run with pruning off to
  match. Its placeholder ids name the image only; vLLM expands a Super VL video from the three-token ``<video>``
  string, which the spec gives as a placeholder text for the sampler to encode.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Callable
from typing import Dict
from typing import FrozenSet
from typing import Mapping
from typing import Optional
from typing import Tuple

import torch

from .errors import MediaBatchError
from .mrope import IMAGE_TOKEN_TYPE
from .mrope import VIDEO_TOKEN_TYPE
from .mrope import mrope_position_ids
from .mrope import text_position_ids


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
    * ``spatial_merge_size(config)`` -- the vision tower's spatial merge factor, read from the model's config.
    * ``position_ids(media, mm_token_type_ids, cu_seqlens, spatial_merge_size)`` -- the position ids of a packed
      call carrying ``media`` (its media leaves, by this spec's keys).
    * ``item_tokens(grid_thw, spatial_merge_size)`` -- ``[items]`` token count of each ``[items, 3]`` grid; a
      video's tokens split evenly over its ``t`` frames. Defaults to ``t * h * w / merge**2``.
    * ``processor_layout(kind, data)`` -- one item's ``(values, grid)`` in the batch layout from vLLM's processor
      output ``data`` (``MediaPreprocessor``), for a model whose processor returns another layout. ``None`` reads
      the batch's own leaf names, as vLLM's Qwen-VL processors return them.
    * ``placeholder_texts`` -- ``{modality: text}`` for a modality whose prompt marker is a string of several tokens
      rather than one placeholder id; a sampler encodes it with the model's tokenizer and puts those tokens where
      the item goes, as vLLM's processor expects.
    """

    kinds: Tuple[MediaKind, ...]
    placeholder_ids: Callable[[Any], Dict[str, int]]
    spatial_merge_size: Callable[[Any], int]
    position_ids: Callable[[Mapping[str, Any], torch.Tensor, torch.Tensor, int], torch.Tensor]
    item_tokens: Callable[[torch.Tensor, int], torch.Tensor] = merged_item_tokens
    processor_layout: Optional[Callable[[MediaKind, Any], Tuple[Any, Any]]] = None
    placeholder_texts: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [kind.name for kind in self.kinds]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"a media spec needs one or more distinct media kinds, got {names}")
        unknown = sorted(set(self.placeholder_texts) - set(names))
        if unknown:
            raise ValueError(f"placeholder_texts names {unknown}, which are not among the spec's media kinds {names}")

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

# Model types whose Arctic modeling takes the Qwen-VL layout and [4, 1, T] positions; see the module docstring.
QWEN_VL_MODEL_TYPES = ("qwen4_exp",)


def _nemotron_placeholder_ids(config: Any) -> Dict[str, int]:
    """``{"image": id}``: transformers' config names it ``image_token_id``, the checkpoint's own config.json
    ``img_context_token_id``."""
    for key in ("image_token_id", "img_context_token_id"):
        value = _config_value(config, key)
        if value is not None:
            return {"image": int(value)}
    return {}


def _nemotron_spatial_merge_size(config: Any) -> int:
    """The pixel shuffle's merge factor, ``1 / downsample_ratio`` (2 for Nemotron 3.5 Super VL's 0.5)."""
    ratio = _config_value(config, "downsample_ratio")
    if ratio is None:
        raise ValueError("a Nemotron-H Omni config needs downsample_ratio")
    merge = round(1 / float(ratio))
    if merge < 1 or abs(merge * float(ratio) - 1) > 1e-6:
        raise ValueError(f"downsample_ratio {ratio} is not 1 / an integer merge factor")
    return merge


# The RADIO patch size of the Nemotron Omni checkpoints (their config's patch_size).
_NEMOTRON_PATCH_SIZE = 16


def _nemotron_processor_layout(kind: MediaKind, data: Any) -> Tuple[Any, Any]:
    """vLLM's Super VL processor output for one item, as the batch's row-major ``(C, p, p)`` patches and grid.

    An image comes as one dynamic-resolution ``[3, H, W]`` tensor (``pixel_values_flat``), a video as its sampled
    frames ``[F, 3, H, W]`` (``pixel_values_flat_video``), paired into tubelets as the training model pairs them.
    """
    patch = _NEMOTRON_PATCH_SIZE
    if kind.name == "video":
        from arctic_platform.model.implementations.nemotron_h.modeling_nemotron_h_omni import video_patches_from_frames

        rows, grid = video_patches_from_frames(data["pixel_values_flat_video"], patch_size=patch)
        return rows, grid.reshape(1, 3)
    pixels = data["pixel_values_flat"]
    if pixels.dim() == 4:
        if pixels.shape[0] != 1:
            raise MediaBatchError(
                f"Nemotron Omni takes an image as one dynamic-resolution tile, got {pixels.shape[0]}"
            )
        pixels = pixels[0]
    channels, height, width = pixels.shape
    h, w = height // patch, width // patch
    rows = pixels.reshape(channels, h, patch, w, patch).permute(1, 3, 0, 2, 4).reshape(h * w, channels * patch**2)
    return rows, torch.tensor([[1, h, w]])


NEMOTRON_H_OMNI_MEDIA_SPEC = MediaSpec(
    kinds=(IMAGE_MEDIA, VIDEO_MEDIA),
    placeholder_ids=_nemotron_placeholder_ids,
    spatial_merge_size=_nemotron_spatial_merge_size,
    position_ids=text_position_ids,
    processor_layout=_nemotron_processor_layout,
    # vLLM's Super VL processor finds a video by the tokens of "<video>", which is not a special token.
    placeholder_texts={"video": "<video>"},
)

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
register_media_spec("nemotron_h_omni", NEMOTRON_H_OMNI_MEDIA_SPEC)
