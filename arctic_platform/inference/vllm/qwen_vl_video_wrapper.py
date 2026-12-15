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

"""Expand Qwen-VL and Cosmos3 video prompts without an extra outer vision wrapper.

The Qwen3-VL chat template writes a video as ``<|vision_start|><|video_pad|><|vision_end|>``, and the Qwen3-VL
processor writes each frame as ``<t seconds><|vision_start|><|video_pad|>...<|vision_end|>``. transformers before
5.25 expands only the bare ``<|video_pad|>``, and vLLM takes its video replacement target from that processor
(``Qwen3VLMultiModalProcessor`` targets the bare token when the processor overrides ``replace_video_token``), so the
template's outer pair stays around all the frames, unlike the format these models were trained on (transformers 5.9,
and huggingface/transformers#51229).

For Cosmos3, Qwen3-VL, Qwen3.5 and Qwen3.8, this patch:

- makes the HF processor vLLM loads replace the whole wrapper, as #51229's ``get_text_with_replacements`` does: it
  collapses each wrapper in the text to the bare ``<|video_pad|>`` before the processor expands it;
- makes vLLM's video replacement target the whole wrapper, as vllm-project/vllm#70521 does; a bare
  ``<|video_pad|>`` in a token prompt is first given the wrapper, so it expands the same way.

Images and other model families on the same processors are left as they are.

Remove once sampling uses Transformers 5.25+ and vLLM 0.35+ and video prompt parity is verified.
"""

import dataclasses
import functools
import importlib
import importlib.metadata
import logging
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

VISION_START = "<|vision_start|>"
VIDEO_PAD = "<|video_pad|>"
VISION_END = "<|vision_end|>"

_AFFECTED_MODEL_TYPES = frozenset({
    "cosmos3_omni", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen4_exp",
})

# vLLM's Cosmos3 model module: a vLLM without it does not serve Cosmos3, and there is nothing to fix.
_COSMOS3_MODULE = "vllm.model_executor.models.cosmos3"
# Where vLLM may define Cosmos3's processing info; the first that has it is used.
_COSMOS3_MODULES = (
    _COSMOS3_MODULE,
    "vllm.model_executor.models.cosmos3_omni",
    "vllm.model_executor.models.qwen3_vl",
)


class Cosmos3NotServed(ImportError):
    """This vLLM has no ``vllm.model_executor.models.cosmos3`` module, so it does not serve Cosmos3."""


def _is_missing(error: ImportError, name: str) -> bool:
    """Whether *error* says that module *name* itself does not exist (not that something it imports failed)."""
    return isinstance(error, ModuleNotFoundError) and error.name == name


def collapse_video_wrappers(text: str, start: str = VISION_START, video: str = VIDEO_PAD, end: str = VISION_END) -> str:
    """*text* with each ``start + video + end`` replaced by the bare *video* token."""
    return text.replace(start + video + end, video)


def wrap_bare_video_tokens(token_ids: Sequence[int], start_id: int, video_id: int, end_id: int) -> list[int]:
    """*token_ids* with every video token not already inside ``[start_id, video_id, end_id]`` given that wrapper."""
    out: list[int] = []
    n = len(token_ids)
    for i, token in enumerate(token_ids):
        if token == video_id:
            wrapped = i > 0 and token_ids[i - 1] == start_id and i + 1 < n and token_ids[i + 1] == end_id
            if not wrapped:
                out.extend((start_id, video_id, end_id))
                continue
        out.append(token)
    return out


def _collapse_text_arg(text: Any, start: str, video: str, end: str) -> Any:
    if isinstance(text, str):
        return collapse_video_wrappers(text, start, video, end)
    if isinstance(text, (list, tuple)) and all(isinstance(t, str) for t in text):
        return type(text)(collapse_video_wrappers(t, start, video, end) for t in text)
    return text


@functools.lru_cache(maxsize=None)
def _wrapper_replacing_processor_cls(processor_cls: type) -> type:
    """A subclass of *processor_cls* that replaces the whole video wrapper, not only the bare video token."""

    def __call__(self, *args, **kwargs):
        videos = kwargs.get("videos", args[2] if len(args) > 2 else None)
        if videos is None or (isinstance(videos, (list, tuple)) and not videos):
            return processor_cls.__call__(self, *args, **kwargs)
        start = getattr(self, "vision_start_token", None) or VISION_START
        video = getattr(self, "video_token", None) or VIDEO_PAD
        end = getattr(self, "vision_end_token", None) or VISION_END
        if "text" in kwargs:
            kwargs["text"] = _collapse_text_arg(kwargs["text"], start, video, end)
        elif len(args) > 1:  # Qwen3VLProcessor.__call__(images, text, videos, ...)
            args = (args[0], _collapse_text_arg(args[1], start, video, end), *args[2:])
        return processor_cls.__call__(self, *args, **kwargs)

    return type(
        processor_cls.__name__,
        (processor_cls,),
        {"__call__": __call__, "__module__": processor_cls.__module__, "_arctic_replaces_video_wrapper": True},
    )


def _cosmos3_processing_info() -> type:
    """vLLM's ``Cosmos3ProcessingInfo``.

    ``Cosmos3NotServed`` when ``vllm.model_executor.models.cosmos3`` does not exist. Any other import error (a
    dependency of that module missing, a name it cannot import) is raised as it is, and so is ``RuntimeError`` when
    vLLM has the Cosmos3 module but no ``Cosmos3ProcessingInfo`` where it is looked for.
    """
    for name in _COSMOS3_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError as error:
            if not _is_missing(error, name):
                raise
            if name == _COSMOS3_MODULE:
                raise Cosmos3NotServed(f"vLLM has no {_COSMOS3_MODULE} module") from error
            continue
        info = getattr(module, "Cosmos3ProcessingInfo", None)
        if info is not None:
            return info
    raise RuntimeError(
        f"the Cosmos3 video-prompt wrapper patch cannot find Cosmos3ProcessingInfo: vLLM {_vllm_version()} has "
        f"{_COSMOS3_MODULE} but no Cosmos3ProcessingInfo in {', '.join(_COSMOS3_MODULES)}"
    )


def _vllm_version() -> str:
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return "(version unknown)"


def _video_ids(info: Any) -> Optional[tuple[int, int, int]]:
    config = info.get_hf_config()
    ids = tuple(getattr(config, name, None) for name in ("vision_start_token_id", "video_token_id", "vision_end_token_id"))
    return None if None in ids else ids  # type: ignore[return-value]


def _is_affected_info(info: Any) -> bool:
    return info is not None and getattr(info.get_hf_config(), "model_type", None) in _AFFECTED_MODEL_TYPES


def _with_wrapper_target(updates: Sequence[Any], wrapper: list[int]) -> list[Any]:
    if any(getattr(u, "modality", None) == "video" and list(u.target) == wrapper for u in updates):
        # vLLM 0.35.0 with transformers 5.25+ already targets the wrapper first (bare token as fallback).
        return list(updates)
    out = []
    for update in updates:
        if getattr(update, "modality", None) == "video":
            if dataclasses.is_dataclass(update):
                update = dataclasses.replace(update, target=list(wrapper))
            else:
                update = type(update)(modality="video", target=list(wrapper), replacement=update.replacement)
        out.append(update)
    return out


_PATCHED = False


def ensure_qwen_vl_video_wrapper_fix() -> None:
    global _PATCHED
    if _PATCHED:
        return
    from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor, Qwen3VLProcessingInfo

    try:
        cosmos3_info = _cosmos3_processing_info()
    except Cosmos3NotServed as error:
        logger.debug("not patching Cosmos3 video prompts: %s", error)
        cosmos3_info = None
    if cosmos3_info is Qwen3VLProcessingInfo:
        raise RuntimeError("Cosmos3ProcessingInfo is Qwen3VLProcessingInfo: the fix would change every Qwen3-VL model")

    orig_get_hf_processor = Qwen3VLProcessingInfo.get_hf_processor

    def get_hf_processor(self, *args, **kwargs):
        processor = orig_get_hf_processor(self, *args, **kwargs)
        if _is_affected_info(self) and not getattr(type(processor), "_arctic_replaces_video_wrapper", False):
            processor.__class__ = _wrapper_replacing_processor_cls(type(processor))
        return processor

    Qwen3VLProcessingInfo.get_hf_processor = get_hf_processor

    # Some Cosmos3 versions derive a separate multimodal processor.
    processor_classes = {Qwen3VLMultiModalProcessor}
    if cosmos3_info is not None:
        module = importlib.import_module(cosmos3_info.__module__)
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, Qwen3VLMultiModalProcessor):
                processor_classes.add(value)

    for processor_cls in processor_classes:
        if "_get_prompt_updates" in vars(processor_cls) or processor_cls is Qwen3VLMultiModalProcessor:
            _patch_get_prompt_updates(processor_cls)
        if processor_cls is Qwen3VLMultiModalProcessor or "_apply_prompt_updates" in vars(processor_cls):
            _patch_apply_prompt_updates(processor_cls)
    _PATCHED = True


def _patch_get_prompt_updates(processor_cls: type) -> None:
    orig = processor_cls._get_prompt_updates

    def _get_prompt_updates(self, *args, **kwargs):
        updates = orig(self, *args, **kwargs)
        if not _is_affected_info(getattr(self, "info", None)) or (ids := _video_ids(self.info)) is None:
            return updates
        return _with_wrapper_target(updates, list(ids))

    processor_cls._get_prompt_updates = _get_prompt_updates


def _patch_apply_prompt_updates(processor_cls: type) -> None:
    orig = processor_cls._apply_prompt_updates

    def _apply_prompt_updates(self, token_ids, mm_prompt_updates, *args, **kwargs):
        if (
            mm_prompt_updates
            and any(mm_prompt_updates.get("video", ()))
            and _is_affected_info(getattr(self, "info", None))
            and (ids := _video_ids(self.info)) is not None
        ):
            token_ids = wrap_bare_video_tokens(token_ids, *ids)
        return orig(self, token_ids, mm_prompt_updates, *args, **kwargs)

    processor_cls._apply_prompt_updates = _apply_prompt_updates
