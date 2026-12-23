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

"""Training media sent as encoded bytes, turned into the batch's tensor leaves by the sampler's own processor.

A training batch carries each media kind either as the tensors a client prepared (``pixel_values`` and friends,
see ``media.py``) or as the encoded items themselves: ``image_bytes`` / ``video_bytes``, one PNG, JPEG or MP4 per
item (a 1-D ``uint8`` tensor or ``bytes``), with the kind's ``*_row_ids`` as usual. A kind comes one way or the
other in a batch, not both.

``MediaPreprocessor`` decodes each item with the media loaders the sampling worker uses (``decode_media``, with
the video loader vLLM registers for the model's video processor, as the sampler picks it) and runs vLLM's
multimodal processor for the model, configured with the sampler's media settings (``MediaProcessing``). A trained item therefore gets the pixels the sampler encoded for the same bytes, and the
rows' placeholder tokens, which the sampler expanded, match its grid. The spec's ``processor_layout`` turns the
processor's output for one item into the batch layout; the result replaces the bytes leaf with the kind's values
and grid leaves. Token counts are checked where they always are, against the grids (``media_token_spans``).

vLLM is imported only when the first item is processed, so a process that never sees media bytes never loads it.
A spec with a ``bytes_processor`` (Inkling 2's tiling) builds its items with it instead, on CPU, without vLLM; its
``bytes_processing_check`` refuses the media settings it cannot apply as the sampler does.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any
from typing import Dict
from typing import Mapping
from typing import Optional
from typing import Sequence

import torch

from .errors import MediaBatchError
from .media_spec import IMAGE_MEDIA
from .media_spec import VIDEO_MEDIA
from .media_spec import MediaKind
from .media_spec import MediaSpec


def _inference_module(name: str) -> Any:
    """``arctic_platform.inference.<name>``, imported on first use.

    By name, so type checkers of this package (pre-commit's mypy) do not follow it into the inference stack,
    which they do not check.
    """
    return importlib.import_module(f"arctic_platform.inference.{name}")


# The batch leaf holding each kind's encoded items.
MEDIA_BYTES_KEYS: Dict[str, str] = {IMAGE_MEDIA.name: "image_bytes", VIDEO_MEDIA.name: "video_bytes"}

# vLLM engine arguments that change how media is decoded or processed.
_ENGINE_MEDIA_KEYS = ("media_io_kwargs", "mm_processor_kwargs", "hf_overrides", "video_pruning_rate")


@dataclass(frozen=True)
class MediaProcessing:
    """The sampler's media settings: what its vLLM engine decodes and processes media with.

    ``from_engine_kwargs`` reads them from the sampling worker's engine arguments, so the trainer preprocesses an
    item the way the sampler did.
    """

    media_io_kwargs: Optional[Dict[str, Dict[str, Any]]] = None
    mm_processor_kwargs: Optional[Dict[str, Any]] = None
    hf_overrides: Optional[Dict[str, Any]] = None
    video_pruning_rate: Optional[float] = None
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if self.video_pruning_rate is not None and self.video_pruning_rate != 0:
            raise MediaBatchError(
                "video pruning is not supported for training: the trainer requires the full video token grid; "
                "set video_pruning_rate to 0"
            )

    @classmethod
    def from_engine_kwargs(cls, engine_kwargs: Mapping[str, Any]) -> "MediaProcessing":
        settings = {key: engine_kwargs[key] for key in _ENGINE_MEDIA_KEYS if engine_kwargs.get(key) is not None}
        return cls(**settings, trust_remote_code=bool(engine_kwargs.get("trust_remote_code", False)))


def media_bytes_present(batch: Mapping[str, Any]) -> list:
    """The media bytes leaves *batch* carries."""
    return sorted(key for key in MEDIA_BYTES_KEYS.values() if batch.get(key) is not None)


def item_bytes(item: Any, where: str) -> bytes:
    """One encoded item as ``bytes``: ``bytes``-like, or a 1-D ``uint8`` tensor as it arrives in a frame."""
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    if torch.is_tensor(item):
        if item.dtype != torch.uint8 or item.dim() != 1:
            raise MediaBatchError(f"{where} must be a 1-D uint8 tensor, got {item.dtype} {tuple(item.shape)}")
        return item.cpu().numpy().tobytes()
    raise MediaBatchError(f"{where} must be bytes or a 1-D uint8 tensor, got {type(item).__name__}")


def hf_processor_layout(kind: MediaKind, data: Mapping[str, Any]) -> tuple:
    """An item's values and grid under the batch's own leaf names, as vLLM's Qwen-VL processors return them."""
    missing = [key for key in (kind.values_key, kind.grid_key) if data.get(key) is None]
    if missing:
        raise MediaBatchError(
            f"the processor returned {sorted(data)} for a {kind.name}, not {missing}; this model's media spec needs "
            "a processor_layout"
        )
    return data[kind.values_key], data[kind.grid_key]


class MediaPreprocessor:
    """Replace a batch's media bytes leaves with tensor leaves, using vLLM's processor for one model.

    ``model_path`` is the checkpoint the sampler serves (its config, tokenizer and processor files). The processor
    is built on first use and kept. ``dtype`` is the values' dtype; the vision tower casts to its own anyway, and
    vLLM's processors return float32.
    """

    def __init__(
        self,
        model_path: str,
        spec: MediaSpec,
        processing: Optional[MediaProcessing] = None,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_path = model_path
        self.spec = spec
        self.processing = processing or MediaProcessing()
        self.dtype = dtype
        self._processor = None
        self._model_config = None

    def __call__(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        spec_kinds = {kind.name for kind in self.spec.kinds}
        for name, key in MEDIA_BYTES_KEYS.items():
            if out.get(key) is not None and name not in spec_kinds:
                raise MediaBatchError(
                    f"{self.spec.label} takes {sorted(spec_kinds)} media, not {key}"
                    + (f" (it takes no {name})" if self.spec.name else "")
                )
        for kind in self.spec.kinds:
            key = MEDIA_BYTES_KEYS[kind.name]
            items = out.pop(key, None)
            if items is None:
                continue
            if out.get(kind.values_key) is not None or out.get(kind.grid_key) is not None:
                raise MediaBatchError(
                    f"{kind.name} media comes as {key} or as {kind.values_key} and {kind.grid_key}, not both"
                )
            if torch.is_tensor(items) or not isinstance(items, Sequence) or isinstance(items, (bytes, bytearray)):
                raise MediaBatchError(f"{key} must be a list with one encoded {kind.name} per item")
            if self.spec.bytes_processing_check is not None:
                self.spec.bytes_processing_check(self.processing)
            values, grids = [], []
            for index, item in enumerate(items):
                encoded = item_bytes(item, f"{key}[{index}]")
                if self.spec.bytes_processor is not None:
                    item_values, grid = self.spec.bytes_processor(self.model_path, kind, encoded, index)
                else:
                    data = self.process_item(kind.name, encoded, index)
                    item_values, grid = (self.spec.processor_layout or hf_processor_layout)(kind, data)
                values.append(item_values.to(self.dtype))
                grids.append(torch.as_tensor(grid, dtype=torch.long).reshape(1, 3))
            if not values:
                raise MediaBatchError(f"{key} is empty; leave it out of a batch with no {kind.name}")
            out[kind.values_key] = torch.cat(values)
            out[kind.grid_key] = torch.cat(grids)
        return out

    def process_item(self, modality: str, data: bytes, index: int) -> Dict[str, Any]:
        """vLLM's processor output for one encoded item: its tensors, by the processor's field names."""
        media_prompts = _inference_module("server.media_prompts")
        processor = self._built_processor()
        try:
            decoded = media_prompts.decode_media(
                {"multi_modal_data": {modality: [data]}}, media_prompts.engine_media_io_kwargs(self._model_config)
            )
        except media_prompts.MediaDecodeError as error:
            # Its message names the item as item 0 of a one-item prompt; this is the batch's item index.
            reason = str(error).rsplit("(", 1)[-1].rstrip(")")
            raise MediaBatchError(f"could not decode {modality} {index} ({reason})") from None
        from vllm.multimodal.processing.context import TimingContext
        from vllm.multimodal.processing.inputs import ProcessorInputs

        tokenizer = processor.info.get_tokenizer()
        prompt = tokenizer.encode(processor.dummy_inputs.get_dummy_text({modality: 1}), add_special_tokens=False)
        items = processor.info.parse_mm_data({modality: decoded["multi_modal_data"][modality]})
        try:
            result = processor.apply(ProcessorInputs(prompt=prompt, mm_data_items=items), TimingContext())
        except ValueError as error:
            # The processor refuses media it cannot take (too short, too small); the type, not the message,
            # which may describe the input.
            raise MediaBatchError(
                f"the model's processor refused {modality} {index} ({type(error).__name__})"
            ) from None
        (item,) = result["mm_kwargs"][modality]
        return dict(item.get_data() if hasattr(item, "get_data") else item)

    def _built_processor(self):
        if self._processor is None:
            # The same per-model config hooks the sampler's engine gets (e.g. Nemotron Omni's video sizing).
            _inference_module("vllm.required_patches").apply_required_vllm_patches()
            from vllm.config import ModelConfig
            from vllm.multimodal import MULTIMODAL_REGISTRY

            processing = self.processing
            kwargs: Dict[str, Any] = {
                "limit_mm_per_prompt": {modality: 1 for modality in self.spec.modalities},
            }
            for key in _ENGINE_MEDIA_KEYS:
                value = getattr(processing, key)
                if value is not None:
                    kwargs[key] = value
            model_config = ModelConfig(
                model=self.model_path,
                tokenizer=self.model_path,
                trust_remote_code=processing.trust_remote_code,
                # vLLM rescales and normalizes on the GPU for models that support it (the Qwen-VL family), so its
                # processor would return raw 0-255 pixels; the trainer's vision tower takes normalized ones.
                mm_device_do_normalize=False,
                **kwargs,
            )
            self._processor = MULTIMODAL_REGISTRY.create_processor(model_config)
            self._model_config = model_config
        return self._processor
