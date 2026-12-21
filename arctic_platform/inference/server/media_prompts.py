"""Media prompts: vLLM ``TokensPrompt`` keys with ``multi_modal_data``.

Media arrives as raw encoded bytes, one prompt placeholder token per item (Inkling 2: an
image's ``<|content_image|>`` marker alone, which the engine expands to the marker then the image's pads);
``decode_media`` turns them into what vLLM's engine takes, with vLLM's own
loaders, keeping the original bytes (``MediaWithBytes``) so that vLLM's media
hashes match.

``decodable_modalities`` says which modalities ``decode_media`` can decode here:
images always (Pillow), video only when the library of the codec the engine's
video loader decodes with is importable. ``decode_media`` refuses video bytes otherwise.

The worker hands a media prompt to vLLM through ``to_engine_prompt``, adds what
vLLM returns for it with ``add_media_result``, and answers ``media_modalities``
from here.

A model whose media spec takes images only but has a ``video_frames_token_id``
(Inkling 2) is served video as timestamped frames (``video_as_frames``): the
frames the engine's video loader picks, each its timestamp text then one image
prompt placeholder (Inkling 2: its ``<|content_image|>`` marker, 200005), the
frames themselves PNG images. Nothing video-shaped reaches
the engine.

Importing this module does not import vLLM or any video library.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import logging
import os
import traceback
from typing import Any

# The encoded formats ``decode_media`` hands to vLLM's loaders live in ``common.media_formats``, which imports
# nothing heavy, so a service without vLLM can run the same check at its edge.
from arctic_platform.common.media_formats import MEDIA_FORMATS
from arctic_platform.common.media_formats import sniff_media_format
from arctic_platform.inference.server.token_prompts import check_token_tensor
from arctic_platform.inference.server.token_prompts import is_token_tensor

logger = logging.getLogger(__name__)

__all__ = [
    "MEDIA_FORMATS",
    "MEDIA_PROMPT_KEYS",
    "MediaDecodeError",
    "MediaDecoderError",
    "add_media_result",
    "decodable_modalities",
    "decode_media",
    "engine_media_io_kwargs",
    "is_media_prompt",
    "media_modalities",
    "sniff_media_format",
    "to_engine_prompt",
    "video_as_frames",
    "valid_token_ids",
    "validate_media_prompt",
]

MEDIA_PROMPT_KEYS = frozenset({"prompt_token_ids", "multi_modal_data", "mm_processor_kwargs", "multi_modal_uuids"})


class MediaDecodeError(ValueError):
    """A media item's bytes could not be decoded, or the prompt has more items than the engine takes.

    The message names only the modality, the item's index and either the
    decoder's exception type or "unsupported format", never the bytes: the
    decoder's own message may echo the input. Too many items get vLLM's
    ``validate_num_items`` message, which names the modality and the limit.
    """


class MediaDecoderError(RuntimeError):
    """A media decoder failed in a way bad bytes do not explain (an API change, out of memory).

    Not the caller's input, so not a ``MediaDecodeError``. The message names the
    modality, the item's index and the exception type, never the bytes.
    """


# What a decoder raises for bytes it cannot decode: the builtin classes Pillow, OpenCV and
# PyAV use (PyAV's InvalidDataError is a ValueError; Pillow's UnidentifiedImageError an
# OSError), plus the library classes that subclass none of them.
_BUILTIN_DECODE_ERRORS = (ValueError, OSError, EOFError, SyntaxError)


def _library_decode_errors() -> tuple[type[BaseException], ...]:
    """Pillow's DecompressionBombError and OpenCV's cv2.error, for the libraries already loaded."""
    import sys

    found = []
    image = getattr(sys.modules.get("PIL.Image"), "DecompressionBombError", None)
    cv2_error = getattr(sys.modules.get("cv2"), "error", None)
    for cls in (image, cv2_error):
        if isinstance(cls, type) and issubclass(cls, BaseException):
            found.append(cls)
    return tuple(found)


# The library each vLLM video codec (the ``video`` entry's ``backend``) imports; any
# other codec (``deepstream``, or one vLLM does not know) counts as not decodable.
_CODEC_LIBRARIES = {
    "opencv": "cv2",
    "torchcodec": "torchcodec",
    "pynvvideocodec": "PyNvVideoCodec",
}


def engine_media_io_kwargs(model_config: Any) -> dict[str, dict[str, Any]]:
    """The engine's ``media_io_kwargs``; like ``MediaConnector.fetch_video``, a ``video`` entry without a
    ``video_backend`` gets the loader vLLM registers for the model's HF video processor, if any.
    """
    from vllm.multimodal.video import get_video_loader_backend_for_processor
    from vllm.transformers_utils.processor import get_video_processor_cls_name

    media_io_kwargs = dict(model_config.multimodal_config.media_io_kwargs or {})
    video = media_io_kwargs.get("video") or {}
    if "video_backend" not in video:
        processor = get_video_processor_cls_name(model_config)
        if getattr(getattr(model_config, "hf_config", None), "model_type", None) == "muse_spark" and processor in (
            None,
            "MuseGlimmerVideoProcessor",
            "MuseSparkVideoProcessor",
        ):
            # vLLM registers Muse Spark's loader under a different processor name.
            import vllm.models.muse_spark.common.processor  # noqa: F401

            processor = "MuseSparkVideoProcessor"
        loader = get_video_loader_backend_for_processor(processor)
        if loader:
            media_io_kwargs["video"] = {**video, "video_backend": loader}
    return media_io_kwargs


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def decodable_modalities(
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
) -> frozenset[str]:
    """Return the modalities whose raw bytes ``decode_media`` can decode here.

    Always ``"image"``; ``"video"`` when the library of the codec vLLM's video
    loader decodes with is importable (looked up, not imported). The loader is
    the ``video`` entry's ``video_backend``, else ``VLLM_VIDEO_LOADER_BACKEND``,
    as ``VideoMediaIO`` picks it. The ``pynvvideocodec`` loader decodes with
    PyNvVideoCodec, any other with the entry's ``backend`` (``"opencv"`` by default).
    """
    video = (media_io_kwargs or {}).get("video") or {}
    loader = video.get("video_backend") or os.environ.get("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    codec = "pynvvideocodec" if loader == "pynvvideocodec" else video.get("backend", "opencv")
    module = _CODEC_LIBRARIES.get(codec) if isinstance(codec, str) else None
    if module is not None and _importable(module):
        return frozenset({"image", "video"})
    return frozenset({"image"})


# A 64x64, 8-frame, 2-second H.264 MP4 (1942 bytes), small enough to decode at start-up and above NVDEC's
# minimum frame size, so every codec vLLM's loaders use can decode it.
_PROBE_VIDEO_B64 = (
    "AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAMxbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAB9AAAQAAAQAAAAAAAAAAAAAA"
    "AAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAlx0cmFrAAAAXHRraGQAAAAD"
    "AAAAAAAAAAAAAAABAAAAAAAAB9AAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAEAAAABAAAAAAAAk"
    "ZWR0cwAAABxlbHN0AAAAAAAAAAEAAAfQAAAAAAABAAAAAAHUbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAgABVxAAAAAAALWhkbHIAAAAA"
    "AAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABf21pbmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAA"
    "AQAAAAx1cmwgAAAAAQAAAT9zdGJsAAAAp3N0c2QAAAAAAAAAAQAAAJdhdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAEAAQABIAAAASAAAAAAA"
    "AAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAGP//AAAALWF2Y0MBQsAK/+EAFWdCwAraEJoQAAADABAAAAMAgPEiagEABWjOA5yA"
    "AAAAFGJ0cnQAAAAAAAAQ1AAAAAAAAAAYc3R0cwAAAAAAAAABAAAACAAAEAAAAAAUc3RzcwAAAAAAAAABAAAAAQAAABxzdHNjAAAAAAAAAAEAAAAB"
    "AAAACAAAAAEAAAA0c3RzegAAAAAAAAAAAAAACAAAAmEAAABSAAAAUgAAAFAAAAAgAAAAIAAAAFAAAABQAAAAFHN0Y28AAAAAAAAAAQAAA2EAAABh"
    "dWR0YQAAAFltZXRhAAAAAAAAACFoZGxyAAAAAAAAAABtZGlyYXBwbAAAAAAAAAAAAAAAACxpbHN0AAAAJKl0b28AAAAcZGF0YQAAAAEAAAAATGF2"
    "ZjYzLjEuMTAyAAAACGZyZWUAAAQ9bWRhdAAAAkMGBf//P9xF6b3m2Ui3lizYINkj7u94MjY0IC0gY29yZSAxNjUgLSBILjI2NC9NUEVHLTQgQVZD"
    "IGNvZGVjIC0gQ29weWxlZnQgMjAwMy0yMDI1IC0gaHR0cDovL3d3dy52aWRlb2xhbi5vcmcveDI2NC5odG1sIC0gb3B0aW9uczogY2FiYWM9MCBy"
    "ZWY9MSBkZWJsb2NrPTA6MDowIGFuYWx5c2U9MDowIG1lPWRpYSBzdWJtZT0wIHBzeT0xIHBzeV9yZD0xLjAwOjAuMDAgbWl4ZWRfcmVmPTAgbWVf"
    "cmFuZ2U9MTYgY2hyb21hX21lPTEgdHJlbGxpcz0wIDh4OGRjdD0wIGNxbT0wIGRlYWR6b25lPTIxLDExIGZhc3RfcHNraXA9MSBjaHJvbWFfcXBf"
    "b2Zmc2V0PTAgdGhyZWFkcz0xIGxvb2thaGVhZF90aHJlYWRzPTEgc2xpY2VkX3RocmVhZHM9MCBucj0wIGRlY2ltYXRlPTEgaW50ZXJsYWNlZD0w"
    "IGJsdXJheV9jb21wYXQ9MCBjb25zdHJhaW5lZF9pbnRyYT0wIGJmcmFtZXM9MCB3ZWlnaHRwPTAga2V5aW50PTgga2V5aW50X21pbj0xIHNjZW5l"
    "Y3V0PTAgaW50cmFfcmVmcmVzaD0wIHJjPWNyZiBtYnRyZWU9MCBjcmY9NDAuMCBxY29tcD0wLjYwIHFwbWluPTAgcXBtYXg9NjkgcXBzdGVwPTQg"
    "aXBfcmF0aW89MS40MCBhcT0wAIAAAAAWZYiEOiYoAAgYycnJ1111111111114AAAAE5BmiATrxkUAA5FAAORQADkUAA5FAAORQADkUAA5FAAORQA"
    "DkUAA5FAAORQADkUAA5FAAORQADkUAA5icXifE+fF5/P5/P5/P5/P5/P5/AAAABOQZpAE68ZFAAORQADkUAA5FAAORQADkUAA5FAAORQADkUAA5F"
    "AAORQADkUAA5FAAORQADkUAA5FAAOYnF4nxPnxefz+fz+fz+fz+fz+fwAAAATEGaYBOvGRQADkUAA5FAAORQADkUAA5FAAORQADkUAA5FAAORQAD"
    "kUAA5FAAORQADkUAA5FAAORQADmJ8T4nz+fz+fz+fz+fz+fz+fwAAAAcQZqAE6icUAAQB8T4nxPn8/n8/n8/n8/n8/n8/gAAABxBmqATqJxQABAs"
    "xPifE+fz+fz+fz+fz+fz+fz+AAAATEGawBOvGRQADkUAA5FAAORQADkUAA5FAAORQADkUAA5FAAORQADkUAA5FAAORQADkUAA5FAAORQADmJ8T4n"
    "z+fz+fz+fz+fz+fz+fwAAABMQZrgE68ZFAANRQADUUAA1FAANRQADUUAA1FAANRQADUUAA1FAANRQADUUAA1FAANRQADUUAA1FAANYnxPifP5/P5"
    "/P5/P5/P5/P5/A=="
)

# (video entry, env loader) -> why the probe clip failed to decode, or None when it decoded; one probe per process.
_VIDEO_PROBES: dict[str, str | None] = {}


def _video_probe_failure(media_io_kwargs: dict[str, dict[str, Any]]) -> str | None:
    """Why the engine's video loader cannot decode the probe clip here, or None when it can.

    ``decodable_modalities`` only finds the codec's library; this loads it and decodes, which is what fails when
    the library is installed but its native dependencies (FFmpeg for torchcodec, the CUDA video codec for
    PyNvVideoCodec) are missing or broken. Run once per configuration and cached: ``media_modalities`` calls it,
    not every request.
    """
    video = (media_io_kwargs or {}).get("video") or {}
    key = json.dumps(
        [video, os.environ.get("VLLM_VIDEO_LOADER_BACKEND")],
        sort_keys=True,
        default=str,
    )
    if key not in _VIDEO_PROBES:
        try:
            _make_loader("video", media_io_kwargs or {}, {}).load_bytes(base64.b64decode("".join(_PROBE_VIDEO_B64)))
            _VIDEO_PROBES[key] = None
        except Exception as error:  # noqa: BLE001
            _VIDEO_PROBES[key] = f"{type(error).__name__}: {error}"[:300]
            logger.warning("video decoding is unavailable on this worker: %s", _VIDEO_PROBES[key])
    return _VIDEO_PROBES[key]


def is_media_prompt(prompt) -> bool:
    # The key, not the dict, makes a media prompt: any other dict is refused as before.
    return isinstance(prompt, dict) and "multi_modal_data" in prompt


# Prompt token-id bounds: at most this many ids, each in [0, MAX_TOKEN_ID).
MAX_PROMPT_TOKENS = 131072
MAX_TOKEN_ID = 2**31


def valid_token_ids(token_ids) -> bool:
    """Whether *token_ids* is a list of 1..131072 ints in [0, 2**31)."""
    return (
        isinstance(token_ids, list)
        and 0 < len(token_ids) <= MAX_PROMPT_TOKENS
        and all(type(token) is int and 0 <= token < MAX_TOKEN_ID for token in token_ids)
    )


def validate_media_prompt(prompt: dict) -> dict:
    """Check a media prompt's shape and return a copy with ``None`` keys dropped.

    The token ids are the unexpanded ones: vLLM's processor replaces each
    placeholder with the item's tokens. A 1-D token tensor becomes a list. The
    media itself is vLLM's to check.
    """
    unknown = prompt.keys() - MEDIA_PROMPT_KEYS
    if unknown:
        raise ValueError(f"Unknown media prompt keys: {sorted(unknown)}")
    token_ids = prompt.get("prompt_token_ids")
    if is_token_tensor(token_ids):
        token_ids = check_token_tensor(token_ids).tolist()
    if not valid_token_ids(token_ids):
        raise ValueError("Media prompt_token_ids must be 1..131072 nonnegative token IDs")
    media = prompt.get("multi_modal_data")
    if not isinstance(media, dict) or not media:
        raise ValueError("A media prompt needs a non-empty multi_modal_data dict; send token ids as a list")
    for key in ("mm_processor_kwargs", "multi_modal_uuids"):
        if prompt.get(key) is not None and not isinstance(prompt[key], dict):
            raise ValueError(f"Media prompt {key} must be a dict")
    checked = {key: value for key, value in prompt.items() if value is not None}
    checked["prompt_token_ids"] = list(token_ids)
    return checked


def _is_bytes(item: Any) -> bool:
    return isinstance(item, (bytes, bytearray, memoryview))


# The ``sniff_media_format`` names of each modality's ``MEDIA_FORMATS``.
_MODALITY_FORMATS = {"image": ("png", "jpeg"), "video": ("mp4",)}


def decode_media(prompt: dict, media_io_kwargs: dict[str, dict[str, Any]] | None = None) -> dict:
    """Return *prompt* with raw encoded image and video bytes decoded for vLLM.

    Each bytes item becomes a ``MediaWithBytes`` made by vLLM's ``ImageMediaIO`` or
    ``VideoMediaIO`` with the engine's ``media_io_kwargs``; items that are not
    bytes (already decoded) pass through. Before anything is decoded, image and
    video bytes not in a ``MEDIA_FORMATS`` format raise ``MediaDecodeError``
    (``unsupported format``). An item whose ``load_bytes`` fails raises
    ``MediaDecodeError``, unchained, and no later item is decoded; that includes
    the item that takes the call's decoded bytes past vLLM's per-request budget
    (``VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES``), all loaders sharing one. Video bytes when
    ``"video"`` is not in ``decodable_modalities`` raise ``MediaDecodeError``
    (``video decoding is not available``) before any loader is built. Video when
    vLLM's video loader cannot be imported, and bytes of any other modality, raise
    ``ValueError``.
    """
    media = prompt["multi_modal_data"]
    if not any(
        _is_bytes(item) for items in media.values() for item in (items if isinstance(items, list) else [items])
    ):
        return prompt
    videos = media.get("video")
    if any(_is_bytes(item) for item in (videos if isinstance(videos, list) else [videos])) and (
        "video" not in decodable_modalities(media_io_kwargs)
    ):
        raise MediaDecodeError("video decoding is not available")
    for modality, items in media.items():
        if modality not in MEDIA_FORMATS:
            continue
        for index, item in enumerate(items if isinstance(items, list) else [items]):
            if _is_bytes(item) and sniff_media_format(item) not in _MODALITY_FORMATS[modality]:
                raise MediaDecodeError(f"could not decode {modality} {index} (unsupported format)")
    media_io_kwargs = media_io_kwargs or {}
    loaders: dict[str, Any] = {}

    def loader(modality: str):
        if modality not in loaders:
            loaders[modality] = _make_loader(modality, media_io_kwargs, loaders)
        return loaders[modality]

    decoded: dict[str, Any] = {}
    for modality, items in media.items():
        single = not isinstance(items, list)
        out = []
        for index, item in enumerate([items] if single else items):
            if not _is_bytes(item):
                out.append(item)
                continue
            media_io = loader(modality)
            failed = None
            caller_fault = True
            frames: list[str] = []
            try:
                out.append(media_io.load_bytes(bytes(item)))
            except Exception as error:
                failed = type(error).__name__
                caller_fault = isinstance(error, _BUILTIN_DECODE_ERRORS + _library_decode_errors())
                if not caller_fault:
                    # Where it failed, for the operator; not the message, which may echo the input.
                    frames = traceback.format_tb(error.__traceback__)
            if failed is not None:
                # Raised outside the handler, so the decoder's exception is not even the context.
                if caller_fault:
                    raise MediaDecodeError(f"could not decode {modality} {index} ({failed})") from None
                logger.error(
                    "media decoder failed on %s %d (%s; message withheld, it may echo the input):\n%s",
                    modality,
                    index,
                    failed,
                    "".join(frames),
                )
                raise MediaDecoderError(f"{modality} {index}: the decoder failed ({failed})") from None
        decoded[modality] = out[0] if single else out
    return {**prompt, "multi_modal_data": decoded}


def _image_io(media_io_kwargs: dict[str, dict[str, Any]]) -> Any:
    from vllm.multimodal.media.base import MediaDecodedBudget
    from vllm.multimodal.media.image import ImageMediaIO

    # One decode_media call is one request: vLLM gives each request one budget
    # (VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES), and VideoMediaIO charges its image_io's.
    return ImageMediaIO(
        **ImageMediaIO.merge_kwargs(media_io_kwargs.get("image"), None),
        decoded_budget=MediaDecodedBudget(),
    )


def _make_loader(modality: str, media_io_kwargs: dict[str, dict[str, Any]], loaders: dict[str, Any]) -> Any:
    """A vLLM loader for *modality*; video shares the image loader in *loaders* (made if missing)."""
    if modality == "image":
        return _image_io(media_io_kwargs)
    if modality == "video":
        try:
            from vllm.multimodal.media.video import VideoMediaIO

            if "image" not in loaders:
                loaders["image"] = _image_io(media_io_kwargs)
            return VideoMediaIO(
                loaders["image"],
                **VideoMediaIO.merge_kwargs(media_io_kwargs.get("video"), None),
            )
        except ImportError as error:
            raise ValueError(f"Cannot decode video: this worker has no vLLM video decoder ({error})") from error
    raise ValueError(f"Cannot decode raw {modality} bytes; send {modality} items already decoded")


def _png(frame: Any) -> bytes:
    """One ``[H, W, 3]`` RGB uint8 frame as PNG bytes."""
    import io

    import numpy as np
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))).convert("RGB").save(out, format="PNG")
    return out.getvalue()


def _video_frames(item: Any, index: int) -> tuple[list[bytes], list[int], float]:
    """A decoded video item's frames as PNG bytes, their indices in the clip and the clip's fps.

    The item is what ``VideoMediaIO.load_bytes`` returns (a ``MediaWithBytes`` of ``(frames, metadata)``); the
    metadata's ``frames_indices`` and ``fps`` say which frames the loader picked and when. A loader that leaves them
    out, or a clip with no frames or no fps, is the caller's video: ``MediaDecodeError``.
    """
    media = getattr(item, "media", item)
    try:
        frames, metadata = media
        indices = [int(i) for i in metadata["frames_indices"]]
        fps = float(metadata["fps"])
        count = len(frames)
    except (TypeError, ValueError, KeyError) as error:
        raise MediaDecodeError(f"could not decode video {index} ({type(error).__name__})") from None
    if count == 0 or count != len(indices) or not fps > 0:
        raise MediaDecodeError(f"could not decode video {index} (no frames or no fps)")
    return [_png(frames[i]) for i in range(count)], indices, fps


def video_as_frames(
    prompt: dict,
    media_io_kwargs: dict[str, dict[str, Any]] | None,
    *,
    video_token_id: int,
    image_token_id: int,
    tokenizer: Any,
) -> dict:
    """*prompt* with each video served as timestamped frames, for a model that takes images only.

    Each ``video_token_id`` in ``prompt_token_ids`` is the next ``multi_modal_data["video"]`` item. That video is
    decoded with vLLM's ``VideoMediaIO`` and the engine's ``media_io_kwargs`` (its ``num_frames`` frames spread evenly,
    every frame of a shorter clip); its placeholder becomes, per frame in order, the tokens of
    ``<{t:.1f} seconds>`` (t = the frame's index / the clip's fps, ``tokenizer.encode`` without special tokens) then
    one ``image_token_id``, and its frames, as PNG bytes decoded like any image, join the images at that place. The
    result has images only. A video that does not decode raises ``MediaDecodeError``; a count of video placeholders
    that differs from the count of videos raises ``ValueError``. Both before anything reaches the engine.
    """
    from arctic_platform.common.packing.media_spec import frames_prompt_ids

    media = dict(prompt["multi_modal_data"])
    videos = media.pop("video")
    videos = videos if isinstance(videos, list) else [videos]
    images = media.get("image", [])
    images = list(images if isinstance(images, list) else [images])
    token_ids = list(prompt["prompt_token_ids"])
    if token_ids.count(video_token_id) != len(videos):
        raise ValueError(
            f"a media prompt has {token_ids.count(video_token_id)} video placeholders ({video_token_id}) for"
            f" {len(videos)} videos"
        )
    if token_ids.count(image_token_id) != len(images):
        raise ValueError(
            f"a media prompt has {token_ids.count(image_token_id)} image placeholders ({image_token_id}) for"
            f" {len(images)} images"
        )
    if not all(_is_bytes(video) for video in videos):
        raise ValueError("a video served as frames must be sent as encoded bytes")
    uuids = prompt.get("multi_modal_uuids")
    served_uuids = dict(uuids) if uuids is not None else None
    image_uuids = None
    if served_uuids is not None:
        for modality, items in (("image", images), ("video", videos)):
            values = served_uuids.pop(modality, None)
            if values is None:
                continue
            values = [values] if isinstance(values, str) else list(values)
            if len(values) != len(items):
                raise ValueError(f"multi_modal_uuids[{modality!r}] has {len(values)} entries for {len(items)} items")
            if modality == "image":
                image_uuids = iter(values)
    decoded = decode_media({**prompt, "multi_modal_data": {"video": videos}}, media_io_kwargs)
    frames = [_video_frames(item, index) for index, item in enumerate(decoded["multi_modal_data"]["video"])]

    def encode(text: str) -> list:
        return list(tokenizer.encode(text, add_special_tokens=False))

    ids: list[int] = []
    ordered: list[Any] = []
    ordered_uuids: list[Any] = []
    next_image, next_video = iter(images), iter(frames)
    for token in token_ids:
        if token == video_token_id:
            pngs, indices, fps = next(next_video)
            ids.extend(frames_prompt_ids(indices, fps, image_token_id, encode))
            ordered.extend(pngs)
            if image_uuids is not None:
                ordered_uuids.extend([None] * len(pngs))
        else:
            ids.append(token)
            if token == image_token_id:
                ordered.append(next(next_image))
                if image_uuids is not None:
                    ordered_uuids.append(next(image_uuids))
    served = {
        **prompt,
        "prompt_token_ids": ids,
        "multi_modal_data": {**media, "image": ordered},
    }
    if served_uuids is not None:
        if image_uuids is not None:
            served_uuids["image"] = ordered_uuids
        served["multi_modal_uuids"] = served_uuids
    return decode_media(served, media_io_kwargs)


def _video_frames_ids(hf_config: Any) -> tuple[int, int] | None:
    """``(video placeholder id, image placeholder id)`` when the model's media spec serves video as frames."""
    from arctic_platform.common.packing.media_spec import media_spec_for

    spec = media_spec_for(getattr(hf_config, "model_type", None) or "")
    if spec is None or spec.video_frames_token_id is None:
        return None
    image_id = spec.sampling_placeholder_ids(hf_config).get("image")
    return None if image_id is None else (int(spec.video_frames_token_id), int(image_id))


async def to_engine_prompt(prompt: dict, model_config: Any, renderer: Any, get_tokenizer: Any = None) -> Any:
    """The vLLM ``TokensPrompt`` for a validated media prompt.

    Raw bytes are decoded with the engine's ``media_io_kwargs`` and the model's
    video loader (``decode_media``). Raises ``ValueError`` when the model takes no media.
    An image or video list with raw bytes is first counted against the engine's
    ``limit_mm_per_prompt`` with the processor's ``validate_num_items``, as vLLM's
    chat path counts items before fetching them; too many raise ``MediaDecodeError``
    with vLLM's message, before anything is decoded.
    """
    from vllm.exceptions import VLLMValidationError
    from vllm.inputs import TokensPrompt
    from vllm.multimodal.media import MediaWithBytes

    if model_config.multimodal_config is None:
        raise ValueError(f"Model {model_config.model} does not take multi_modal_data")
    _refuse_engine_pads(prompt, getattr(model_config, "hf_config", None))
    info = renderer.get_mm_processor().info
    frames_ids = (
        _video_frames_ids(getattr(model_config, "hf_config", None)) if "video" in prompt["multi_modal_data"] else None
    )
    if frames_ids is not None:
        return TokensPrompt(**await _frames_engine_prompt(prompt, model_config, info, frames_ids, get_tokenizer))
    for modality, items in prompt["multi_modal_data"].items():
        items = items if isinstance(items, list) else [items]
        if modality in MEDIA_FORMATS and any(_is_bytes(item) for item in items):
            try:
                info.validate_num_items(modality, len(items))
            except VLLMValidationError as error:
                raise MediaDecodeError(str(error)) from None
    # Decoding is CPU work over every media byte: off the event loop.
    decoded = await asyncio.to_thread(lambda: decode_media(prompt, engine_media_io_kwargs(model_config)))
    if _is_bytes(prompt["multi_modal_data"].get("video")) or isinstance(
        decoded["multi_modal_data"].get("video"), MediaWithBytes
    ):
        # vLLM treats a bare MediaWithBytes video as an iterable of frames and metadata.
        media = decoded["multi_modal_data"]
        decoded = {**decoded, "multi_modal_data": {**media, "video": [media["video"]]}}
    return TokensPrompt(**decoded)


def _refuse_engine_pads(prompt: dict, hf_config: Any) -> None:
    """Refuse a prompt that carries an item's pads where the engine adds them itself.

    A spec whose sampling prompt marks an item with another token than its pads (``prompt_placeholder_ids``;
    Inkling 2: the marker 200005, the pads 200054) sends the marker alone: the engine appends the pads after it, so
    pads in the prompt would be doubled, or, with no marker, refused by the engine for want of a placeholder.
    """
    from arctic_platform.common.packing.media_spec import media_spec_for

    spec = media_spec_for(getattr(hf_config, "model_type", None) or "")
    if spec is None or spec.prompt_placeholder_ids is None:
        return
    markers = spec.sampling_placeholder_ids(hf_config)
    token_ids = prompt["prompt_token_ids"]
    for modality, pad in spec.placeholder_ids(hf_config).items():
        marker = markers.get(modality)
        if marker is not None and pad != marker and pad in token_ids:
            raise ValueError(
                f"a {spec.label} media prompt marks each {modality} with {marker} alone, the engine adds its"
                f" {pad} pads; this prompt carries {token_ids.count(pad)} of them"
            )


async def _frames_engine_prompt(
    prompt: dict,
    model_config: Any,
    info: Any,
    frames_ids: tuple[int, int],
    get_tokenizer: Any,
) -> dict:
    """``to_engine_prompt`` for a model that takes video as frames: the images, frames included, are counted
    against the engine's image limit (the images before decoding, all of them after), then ``video_as_frames``.
    """
    from vllm.exceptions import VLLMValidationError

    video_id, image_id = frames_ids
    if "video" not in decodable_modalities(engine_media_io_kwargs(model_config)):
        raise MediaDecodeError("video decoding is not available")
    if get_tokenizer is None:
        raise ValueError("serving video as frames needs the model's tokenizer")
    images = prompt["multi_modal_data"].get("image", [])
    images = images if isinstance(images, list) else [images]

    def count(num_items: int) -> None:
        try:
            info.validate_num_items("image", num_items)
        except VLLMValidationError as error:
            raise MediaDecodeError(str(error)) from None

    if images:
        count(len(images))
    tokenizer = get_tokenizer()
    served = await asyncio.to_thread(
        lambda: video_as_frames(
            prompt,
            engine_media_io_kwargs(model_config),
            video_token_id=video_id,
            image_token_id=image_id,
            tokenizer=tokenizer,
        )
    )
    count(len(served["multi_modal_data"]["image"]))
    return served


def add_media_result(result: dict[str, Any], final_output: Any, request_id: str) -> None:
    """Add a media request's expanded ``prompt_token_ids`` to *result*."""
    # RL trains on the expanded ids and keys router replay and prefix caching on them.
    expanded_ids = getattr(final_output, "prompt_token_ids", None)
    if not expanded_ids:
        raise RuntimeError(f"vLLM returned no prompt_token_ids for media request {request_id}")
    result["prompt_token_ids"] = list(expanded_ids)


def media_modalities(model_config: Any) -> dict[str, int]:
    """``{modality: placeholder token id}`` for each modality this engine takes and ``decode_media`` decodes.

    The modalities from the engine's resolved ``media_io_kwargs``, the model's video loader and this process's
    environment and libraries; video only when that loader decodes a probe clip here
    (``_video_probe_failure``). The engine has to allow at least one item of a modality per prompt
    (``limit_mm_per_prompt``; none in ``language_model_only`` mode). The ids come from the engine's HF config
    through a supported model's media layout: muse_spark's config fields, else the model type's media spec. ``{}``
    when the model takes no media or its model type has no known layout: a placeholder id is only advertised when
    its processor expands that token. A modality whose placeholder id the config lacks is left out. A spec that
    serves video as frames (``video_frames_token_id``) advertises video with that id when video decodes here and
    the engine takes images: such a video reaches the engine as images.
    """
    mm_config = model_config.multimodal_config
    if mm_config is None:
        return {}
    ids = _placeholder_ids(model_config.hf_config)
    frames_ids = _video_frames_ids(model_config.hf_config)
    media_io_kwargs = engine_media_io_kwargs(model_config)
    found = {}
    for modality in sorted(decodable_modalities(media_io_kwargs)):
        if modality == "video" and frames_ids is not None:
            # Served as frames: video is the images the engine takes, so it goes with the image limit.
            if mm_config.get_limit_per_prompt("image") == 0 or _video_probe_failure(media_io_kwargs) is not None:
                continue
            found[modality] = frames_ids[0]
            continue
        if modality not in ids or mm_config.get_limit_per_prompt(modality) == 0:
            continue
        if modality == "video" and _video_probe_failure(media_io_kwargs) is not None:
            continue
        found[modality] = ids[modality]
    return found


def _placeholder_ids(hf_config: Any) -> dict[str, int]:
    """``{modality: placeholder token id}`` from a loaded HF config and its ``model_type``.

    ``{}`` for an unknown model type. These are the ids a sampling prompt sends, the ones the engine's processor
    expands (``sampling_placeholder_ids``). A config's ``image_token_id`` is not always the token the client has
    to send: Gemma 3's processor expands its begin-of-image token, not ``image_token_id``, and Inkling 2's its
    ``<|content_image|>`` marker (200005), not the 200054 pad.
    """
    # Imported here, not at module level: this keeps ``common.packing`` (and
    # the ``torch.nn.functional`` it imports) off the import path of this
    # module and of worker.py.
    from arctic_platform.common.packing.media_spec import config_placeholder_ids
    from arctic_platform.common.packing.media_spec import media_spec_for

    model_type = getattr(hf_config, "model_type", None) or ""
    if model_type == "muse_spark":
        # vLLM expands <|patch|> and <|video|>, named by these config fields.
        return config_placeholder_ids(hf_config)
    from arctic_platform.model_plugin.manifest import builtin_manifests

    for manifest in builtin_manifests().values():
        if model_type in manifest.hf_model_types and manifest.media is not None:
            return manifest.media.placeholder_ids(hf_config)
    spec = media_spec_for(model_type)
    return spec.sampling_placeholder_ids(hf_config) if spec is not None else {}
