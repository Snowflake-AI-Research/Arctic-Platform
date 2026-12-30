"""Ray actor that serves text-to-image, video and speech through an in-process vLLM-Omni engine.

A job selects it with ``ModelConfig.engine == "vllm_omni"``; ``ReplicaPool``
makes it in place of :class:`InferenceWorker`, with ``ModelConfig.replica_gpus``
GPUs per replica (the ``num_gpus`` the engine is given). Only
vLLM-Omni's public API is used: ``vllm_omni.AsyncOmni`` to build and call the
engine (and its ``get_tokenizer``, for a model without a ``text_tokenizer``),
its ``default_sampling_params_list`` (``OmniDiffusionSamplingParams``) for the
request's params, and an ``OmniTextPrompt``-shaped prompt. vLLM-Omni is imported in ``initialize``, so
this module imports without it. A job's ``ModelConfig.guardrails``, when set,
reaches the engine as ``model_config={"guardrails": <value>}``; unset,
vLLM-Omni's default applies.

An image request is one text prompt and ``sampling_params`` with
``output_modality: "image"`` plus any of ``size`` (``"WxH"``),
``num_inference_steps``, ``guidance_scale`` and ``seed``. The engine gets a copy
of its own default diffusion params with those set (and one image); the result
carries the image as PNG bytes and, in ``settings``, what the engine was given.

A video request has ``output_modality: "video"`` plus any of ``size``,
``num_frames``, ``fps``, ``num_inference_steps``, ``guidance_scale``,
``flow_shift`` and ``seed``. Without ``num_frames`` it gets Cosmos3's
text-to-video length, :data:`COSMOS3_T2V_DEFAULT_NUM_FRAMES` (189), not the one
frame of the engine's default params. Its prompt is a text prompt
(text-to-video) or a media prompt (``prompt_token_ids`` with one placeholder id from
:meth:`OmniInferenceWorker.media_modalities`, and ``multi_modal_data`` holding
one encoded PNG/JPEG image or MP4 video): image- or video-to-video. A
video-to-video request may add ``condition_frame_indexes_vision`` (latent frame
indexes) and ``condition_video_keep`` (``"first"`` or ``"last"``). The text is
the token ids decoded with the model's ``text_tokenizer``, which Cosmos3's
pipeline reads its prompt with, else the engine's; the image reaches the engine
as a PIL image and the video as its decoded frames. The engine's frames come
back as one H.264 MP4 (``media`` item ``{"type": "video", "format": "mp4"}``)
with the settings the engine was given and, when conditioned, the sha256 of the
conditioning bytes.

A speech request (a text-to-speech model such as Qwen3-TTS) is one text prompt,
the words to speak, and ``sampling_params`` with ``output_modality: "audio"``
plus any of ``voice`` (a speaker the checkpoint names, such as a fine-tuned
custom voice), ``language``, ``instructions``, ``task_type``, ``max_new_tokens``
and ``seed``. It goes through vLLM-Omni's own speech serving
(``OmniOpenAIServingSpeech.create_speech``) on this engine, which lays out the
model's prompt, sets its token budget and assembles its audio, so a request reads
as it would on vLLM-Omni's ``/v1/audio/speech``; the result carries the speech as
WAV bytes (``media`` item ``{"type": "audio", "format": "wav"}``) and, in
``settings``, the voice, language, seed and sample rate.

A request whose size (pixels per frame), step count or frame count is over the
job's ``OmniGenerationLimits`` is refused before the engine is called. Each is
checked as the request runs: its own, else the engine's default, else
Cosmos3's, which the worker sets on the params (an image 1024x1024 and 50
steps; a video 1280x720, or for a conditioned video the size Cosmos3 derives
from the conditioning media, and 35 steps and 189 frames; Cosmos3 Edge
640x640 and 832x480).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import io
import json
import logging
import math
import os
import random
import struct
import zlib
from fractions import Fraction
from pathlib import Path
from typing import Any
from uuid import uuid4

import ray

from arctic_platform.inference.config import OmniGenerationLimits
from arctic_platform.inference.server.config import ModelConfig
from arctic_platform.inference.server.worker import WorkerLifecycleState

logger = logging.getLogger("arctic_platform.inference.server")

IMAGE_OUTPUT_MODALITY = "image"
# The request keys an image request may carry.
IMAGE_REQUEST_KEYS = frozenset({"output_modality", "size", "num_inference_steps", "guidance_scale", "seed"})
# ModelConfig fields are vLLM engine args or serving options; AsyncOmni is not
# built from them. Engine kwargs outside these (extra_engine_kwargs) pass through.
_MODEL_CONFIG_FIELDS = frozenset(ModelConfig.model_fields) | {"text_config_overrides"}
_SEED_LIMIT = 2**31 - 1

AUDIO_OUTPUT_MODALITY = "audio"
# The request keys a speech request may carry, each a field of vLLM-Omni's OpenAICreateSpeechRequest.
AUDIO_REQUEST_KEYS = frozenset(
    {"output_modality", "voice", "language", "instructions", "task_type", "max_new_tokens", "seed"}
)
_AUDIO_STRING_KEYS = ("voice", "language", "instructions", "task_type")

VIDEO_OUTPUT_MODALITY = "video"
# The request keys a video request may carry.
VIDEO_REQUEST_KEYS = frozenset({
    "output_modality", "size", "num_frames", "fps", "num_inference_steps", "guidance_scale", "flow_shift", "seed",
    "condition_frame_indexes_vision", "condition_video_keep",
})
# The frame count a video request without num_frames gets: Cosmos3's text-to-video default
# (COSMOS3_T2V_DEFAULT_NUM_FRAMES in vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py). The pipeline uses it
# only when the params' num_frames is unset, and OmniDiffusionSamplingParams.num_frames defaults to 1 (one image),
# so the worker sets it, as vLLM-Omni's own video endpoint sets num_frames on every request.
COSMOS3_T2V_DEFAULT_NUM_FRAMES = 189
# The size (width, height) and step count Cosmos3's pipeline gives a request that leaves them unset (the COSMOS3_*_DEFAULT_*
# constants and the conditioned-video area in vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py). The pipeline
# fills in only what the params leave unset, so the worker sets these first and checks the job's caps on what runs.
COSMOS3_T2I_DEFAULT_SIZE = (1024, 1024)
COSMOS3_EDGE_T2I_DEFAULT_SIZE = (640, 640)
COSMOS3_T2V_DEFAULT_SIZE = (1280, 720)
COSMOS3_EDGE_T2V_DEFAULT_SIZE = (832, 480)
COSMOS3_T2I_DEFAULT_NUM_INFERENCE_STEPS = 50
COSMOS3_T2V_DEFAULT_NUM_INFERENCE_STEPS = 35
COSMOS3_CONDITIONED_AREA = 720 * 1280
# transformer/config.json's backbone_type of a Cosmos3 Edge checkpoint, whose defaults differ.
COSMOS3_EDGE_BACKBONE_TYPE = "cosmos3_edge_nemotron_dense"
# Read by the engine from the diffusion params' extra_args (no attribute of their own).
_EXTRA_ARG_KEYS = ("flow_shift", "condition_frame_indexes_vision", "condition_video_keep")
_CONDITION_KEYS = ("condition_frame_indexes_vision", "condition_video_keep")
# The placeholder token id standing for a conditioning image or video in a media
# prompt's prompt_token_ids: above any tokenizer's vocabulary, under the 2**31
# bound token ids are checked against, so it never collides with text.
MEDIA_PLACEHOLDER_IDS = {"image": 2**31 - 2, "video": 2**31 - 1}
_MEDIA_PROMPT_KEYS = frozenset({"prompt_token_ids", "multi_modal_data"})
# vLLM-Omni's MP4 encoding (``vllm_omni.diffusion.utils.media_utils.mux_video_audio_bytes``).
_VIDEO_CODEC = "h264"
_VIDEO_CRF = "18"
_DEFAULT_FPS = 24.0
# Bounds on decoding conditioning media (the service accepts MP4s far longer than
# the model conditions on, and images far larger than it is given). Per request: a
# video's decoded RGB bytes and frame count (decoding stops and the request is
# refused at either), an image's pixel count (read from its header, refused before
# it is decoded). Per replica: at most _CONDITION_MEDIA_SLOTS conditioning images or
# videos are decoded or held for the engine at once, so what a replica holds stays
# under slots * the per-request caps.
_MAX_CONDITION_VIDEO_BYTES = 1 << 30
_MAX_CONDITION_VIDEO_FRAMES = 1024
_MAX_CONDITION_IMAGE_PIXELS = 1 << 26
_CONDITION_MEDIA_SLOTS = 2


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_limits(
    limits: OmniGenerationLimits, width: Any, height: Any, steps: Any, num_frames: Any = None
) -> None:
    """``ValueError`` when the settings the engine would run with are over the job's caps."""
    if _is_int(width) and _is_int(height) and width * height > limits.max_pixels_per_frame:
        raise ValueError(
            f"size {width}x{height} is {width * height} pixels per frame, over this job's cap of "
            f"{limits.max_pixels_per_frame} (generation_limits.max_pixels_per_frame)"
        )
    if _is_int(steps) and steps > limits.max_num_inference_steps:
        raise ValueError(
            f"num_inference_steps {steps} is over this job's cap of {limits.max_num_inference_steps} "
            "(generation_limits.max_num_inference_steps)"
        )
    if _is_int(num_frames) and num_frames > limits.max_num_frames:
        raise ValueError(
            f"num_frames {num_frames} is over this job's cap of {limits.max_num_frames} "
            "(generation_limits.max_num_frames)"
        )


def _parse_size(size: Any) -> tuple[int, int]:
    """``"WxH"`` -> ``(width, height)``; ``ValueError`` unless two positive integers joined by ``x``."""
    parts = size.split("x") if isinstance(size, str) else []
    if len(parts) != 2 or not all(p.isascii() and p.isdigit() for p in parts):
        raise ValueError(f"size must be 'WxH' (two positive integers joined by 'x'), got {size!r}")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be 'WxH' (two positive integers joined by 'x'), got {size!r}")
    return width, height


def _validate_request(prompt: Any, sampling_params: Any) -> dict[str, Any]:
    """The image request's settings, or ``ValueError`` before anything reaches the engine."""
    if not isinstance(sampling_params, dict):
        raise ValueError(
            "vLLM-Omni worker serves image, video and speech requests only: "
            "sampling_params must set output_modality='image', 'video' or 'audio'"
        )
    modality = sampling_params.get("output_modality")
    if modality != IMAGE_OUTPUT_MODALITY:
        raise ValueError(
            f"vLLM-Omni worker serves image, video and speech output only: output_modality must be 'image', 'video' "
            f"or 'audio', "
            f"got {modality!r}"
        )
    unknown = sorted(set(sampling_params) - IMAGE_REQUEST_KEYS)
    if unknown:
        raise ValueError(f"unknown sampling_params for an image request: {unknown}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"an image request takes a non-empty text prompt, got {type(prompt).__name__}")
    request: dict[str, Any] = {}
    if sampling_params.get("size") is not None:
        request["width"], request["height"] = _parse_size(sampling_params["size"])
    steps = sampling_params.get("num_inference_steps")
    if steps is not None:
        if not _is_int(steps) or steps < 1:
            raise ValueError(f"num_inference_steps must be a positive integer, got {steps!r}")
        request["num_inference_steps"] = steps
    guidance = sampling_params.get("guidance_scale")
    if guidance is not None:
        if not _is_number(guidance):
            raise ValueError(f"guidance_scale must be a finite number, got {guidance!r}")
        request["guidance_scale"] = guidance
    seed = sampling_params.get("seed")
    if seed is not None:
        if not _is_int(seed):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        request["seed"] = seed
    return request


def _validate_audio_request(prompt: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
    """The speech request's ``OpenAICreateSpeechRequest`` fields, or ``ValueError`` before anything reaches the engine."""
    unknown = sorted(set(sampling_params) - AUDIO_REQUEST_KEYS)
    if unknown:
        raise ValueError(f"unknown sampling_params for a speech request: {unknown}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"a speech request takes a non-empty text prompt, got {type(prompt).__name__}")
    request: dict[str, Any] = {"input": prompt}
    for key in _AUDIO_STRING_KEYS:
        value = sampling_params.get(key)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string, got {value!r}")
            request[key] = value
    max_new_tokens = sampling_params.get("max_new_tokens")
    if max_new_tokens is not None:
        if not _is_int(max_new_tokens) or max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be a positive integer, got {max_new_tokens!r}")
        request["max_new_tokens"] = max_new_tokens
    seed = sampling_params.get("seed")
    if seed is not None:
        if not _is_int(seed):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        request["seed"] = seed
    return request


def _stand_in_for_unloadable_opencv() -> None:
    """Let a module-level ``import cv2`` succeed when OpenCV is installed but cannot load.

    ``vllm_omni.entrypoints.openai`` imports vLLM-Omni's whole API server, whose video-depth helpers import cv2 at
    module level, though speech never calls it. An image whose OpenCV build needs a missing system library (libGL)
    would fail every speech request on that import, so cv2 becomes a module that raises the original error on use.
    """
    import sys
    import types

    if "cv2" in sys.modules:
        return
    try:
        import cv2  # noqa: F401
    except ImportError as error:
        reason = f"OpenCV cannot be loaded in this image: {error}"
        stand_in = types.ModuleType("cv2")

        def _unavailable(name: str) -> Any:
            raise ImportError(reason)

        stand_in.__getattr__ = _unavailable  # type: ignore[method-assign]
        sys.modules["cv2"] = stand_in
        logger.warning("%s; speech serving goes on without it", reason)


def wav_sample_rate(data: bytes) -> int:
    """The sample rate in a WAV file's ``fmt `` chunk; ``ValueError`` when *data* is not a WAV file."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("vLLM-Omni returned speech that is not a WAV file")
    offset = 12
    while offset + 8 <= len(data):
        kind, size = data[offset : offset + 4], struct.unpack("<I", data[offset + 4 : offset + 8])[0]
        if kind == b"fmt " and size >= 8 and offset + 16 <= len(data):
            return struct.unpack("<I", data[offset + 12 : offset + 16])[0]
        offset += 8 + size + (size & 1)
    raise ValueError("vLLM-Omni returned a WAV file without a fmt chunk")


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def encode_png(image: Any) -> bytes:
    """Lossless 8-bit PNG of a PIL image or an ``(H, W[, C])`` uint8 array."""
    import numpy as np

    if hasattr(image, "mode") and hasattr(image, "convert"):
        if image.mode not in ("L", "RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in image.mode else "RGB")
    array = np.asarray(image)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            # Diffusion pipelines that return arrays give floats in [0, 1].
            array = (np.clip(array, 0.0, 1.0) * 255.0).round()
        array = array.astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim == 2:
        color_type = 0
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        color_type = 2 if array.shape[2] == 3 else 6
    else:
        raise ValueError(f"cannot encode an image of shape {array.shape} as PNG")
    height, width = array.shape[:2]
    rows = np.ascontiguousarray(array).reshape(height, -1)
    raw = np.concatenate([np.zeros((height, 1), dtype=np.uint8), rows], axis=1).tobytes()
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, 6))
        + _png_chunk(b"IEND", b"")
    )


def _output_images(output: Any) -> list[Any]:
    """The images of one engine output (its own, or its request output's)."""
    images = getattr(output, "images", None)
    if not images:
        images = getattr(getattr(output, "request_output", None), "images", None)
    flat: list[Any] = []
    for image in images or []:
        flat.extend(image if isinstance(image, list) else [image])
    return flat


def _int_list(value: Any) -> list[int] | None:
    """*value* as a list of ints (a list, tuple, or 1-D integer tensor/array), or ``None``."""
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        dtype = str(getattr(value, "dtype", ""))
        if getattr(value, "ndim", None) != 1 or "int" not in dtype:
            return None
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or not all(_is_int(v) for v in value):
        return None
    return list(value)


def _validate_video_params(sampling_params: dict[str, Any]) -> dict[str, Any]:
    """A video request's settings (attribute name -> value), or ``ValueError``."""
    unknown = sorted(set(sampling_params) - VIDEO_REQUEST_KEYS)
    if unknown:
        raise ValueError(f"unknown sampling_params for a video request: {unknown}")
    request: dict[str, Any] = {}
    if sampling_params.get("size") is not None:
        width, height = _parse_size(sampling_params["size"])
        if width % 2 or height % 2:
            # H.264 in yuv420p (the MP4 the result carries) needs an even width and height.
            raise ValueError(f"a video size must have an even width and height, got {sampling_params['size']!r}")
        request["width"], request["height"] = width, height
    frames = sampling_params.get("num_frames")
    if frames is not None:
        if not _is_int(frames) or frames < 1:
            raise ValueError(f"num_frames must be a positive integer, got {frames!r}")
        request["num_frames"] = frames
    else:
        # Set, not left to the engine's default params: theirs is one frame.
        request["num_frames"] = COSMOS3_T2V_DEFAULT_NUM_FRAMES
    fps = sampling_params.get("fps")
    if fps is not None:
        if not _is_number(fps) or fps <= 0:
            raise ValueError(f"fps must be a positive number, got {fps!r}")
        request["fps"] = fps
    steps = sampling_params.get("num_inference_steps")
    if steps is not None:
        if not _is_int(steps) or steps < 1:
            raise ValueError(f"num_inference_steps must be a positive integer, got {steps!r}")
        request["num_inference_steps"] = steps
    for key in ("guidance_scale", "flow_shift"):
        value = sampling_params.get(key)
        if value is not None:
            if not _is_number(value):
                raise ValueError(f"{key} must be a finite number, got {value!r}")
            request[key] = value
    seed = sampling_params.get("seed")
    if seed is not None:
        if not _is_int(seed):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        request["seed"] = seed
    indexes = sampling_params.get("condition_frame_indexes_vision")
    if indexes is not None:
        values = _int_list(indexes)
        if not values or any(v < 0 for v in values) or len(set(values)) != len(values):
            raise ValueError(
                "condition_frame_indexes_vision must be a non-empty list of distinct non-negative integers, "
                f"got {indexes!r}"
            )
        request["condition_frame_indexes_vision"] = values
    keep = sampling_params.get("condition_video_keep")
    if keep is not None:
        if keep not in ("first", "last"):
            raise ValueError(f"condition_video_keep must be 'first' or 'last', got {keep!r}")
        request["condition_video_keep"] = keep
    return request


def _media_item_bytes(item: Any) -> bytes | None:
    """The encoded bytes of one ``multi_modal_data`` item (bytes, or a 1-D uint8 tensor/array), or ``None``."""
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    if hasattr(item, "tobytes") or hasattr(item, "numpy"):
        array = item.detach().cpu().numpy() if hasattr(item, "detach") else item
        if getattr(array, "ndim", None) == 1 and str(getattr(array, "dtype", "")) == "uint8":
            return array.tobytes()
    return None


def _conditioning_item(prompt: dict[str, Any]) -> tuple[str, bytes]:
    """``(modality, encoded bytes)`` of a media prompt's one image or video, or ``ValueError``."""
    unknown = sorted(set(prompt) - _MEDIA_PROMPT_KEYS)
    if unknown:
        raise ValueError(f"unknown keys in a media prompt: {unknown}")
    media = prompt.get("multi_modal_data")
    if not isinstance(media, dict) or not media:
        raise ValueError("a media prompt needs a non-empty multi_modal_data dict")
    other = sorted(set(media) - set(MEDIA_PLACEHOLDER_IDS))
    if other:
        raise ValueError(f"a video request takes only image or video conditioning, got {other}")
    items: list[tuple[str, Any]] = []
    for modality, value in media.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        items.extend((modality, item) for item in values)
    if len(items) != 1:
        raise ValueError(f"a video request takes exactly one conditioning image or video, got {len(items)}")
    modality, item = items[0]
    data = _media_item_bytes(item)
    if not data:
        raise ValueError(f"the conditioning {modality} must be the encoded file's bytes")
    return modality, data


def _text_token_ids(prompt: dict[str, Any], modality: str) -> list[int]:
    """The prompt's token ids without the one placeholder for its *modality*, or ``ValueError``."""
    token_ids = _int_list(prompt.get("prompt_token_ids"))
    if token_ids is None:
        raise ValueError("a media prompt's prompt_token_ids must be a list of integer token ids")
    placeholder = MEDIA_PLACEHOLDER_IDS[modality]
    for other, other_id in MEDIA_PLACEHOLDER_IDS.items():
        if other != modality and other_id in token_ids:
            raise ValueError(f"the prompt has a {other} placeholder but its conditioning is a {modality}")
    if token_ids.count(placeholder) != 1:
        raise ValueError(
            f"a media prompt needs exactly one {modality} placeholder ({placeholder}) in prompt_token_ids, "
            f"got {token_ids.count(placeholder)}"
        )
    text_ids = [token for token in token_ids if token != placeholder]
    if not text_ids:
        raise ValueError("a media prompt needs text token ids besides its placeholder")
    return text_ids


def _decode_image(data: bytes) -> Any:
    """A conditioning image's bytes as a decoded PIL image (RGB, RGBA or L; others as RGB), or ``ValueError``."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise ValueError(f"the conditioning image must be a PNG or JPEG, got {image.format}")
            # The header's size, before any pixel is decoded.
            width, height = image.size
            if width * height > _MAX_CONDITION_IMAGE_PIXELS:
                raise ValueError(
                    f"the conditioning image is too large: {width}x{height} is over "
                    f"{_MAX_CONDITION_IMAGE_PIXELS} pixels"
                )
            image.load()
            if image.mode in ("RGB", "RGBA", "L"):
                return image.copy()
            return image.convert("RGBA" if "A" in image.getbands() else "RGB")
    except ValueError:
        raise
    except Exception as error:  # noqa: BLE001 - any decoder error means the bytes are not a usable image
        raise ValueError(f"could not decode the conditioning image ({type(error).__name__})") from None


def _import_av() -> Any:
    """PyAV, which vLLM-Omni itself requires (its MP4 encoder); a clear error if it is missing."""
    try:
        import av
    except ImportError:
        raise RuntimeError("video requests need PyAV (the av package), which vLLM-Omni depends on") from None
    return av


def _rgb_frame(frame: Any) -> Any:
    """One decoded PyAV frame as an RGB PIL image."""
    image = frame.to_image()
    return image if image.mode == "RGB" else image.convert("RGB")


def _decode_video(
    data: bytes,
    max_bytes: int | None = None,
    max_frames: int | None = None,
) -> list[Any]:
    """Every frame of a conditioning MP4, in order, as RGB PIL images, or ``ValueError``.

    Decoding stops, and the video is refused, once its frames would take more
    than *max_bytes* of RGB or number more than *max_frames*: what is held is
    bounded by the caps, not by the clip's length.
    """
    av = _import_av()
    max_bytes = _MAX_CONDITION_VIDEO_BYTES if max_bytes is None else max_bytes
    max_frames = _MAX_CONDITION_VIDEO_FRAMES if max_frames is None else max_frames
    frames: list[Any] = []
    held = 0
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.video:
                raise ValueError("the conditioning video has no video stream")
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                held += int(frame.width) * int(frame.height) * 3
                if len(frames) >= max_frames or held > max_bytes:
                    raise ValueError(
                        f"the conditioning video is too long: at most {max_frames} frames and "
                        f"{max_bytes} bytes of decoded RGB are taken; trim it to the frames to condition on"
                    )
                frames.append(_rgb_frame(frame))
    except ValueError:
        raise
    except Exception as error:  # noqa: BLE001 - any decoder error means the bytes are not a usable video
        raise ValueError(f"could not decode the conditioning video ({type(error).__name__})") from None
    if not frames:
        raise ValueError("the conditioning video has no frames")
    return frames


def _sp(params: Any, key: str) -> Any:
    """A setting as the engine reads it: ``extra_args[key]`` first, then the attribute (``_get_sp_param``)."""
    extra = getattr(params, "extra_args", None)
    if isinstance(extra, dict) and extra.get(key) is not None:
        return extra[key]
    return getattr(params, key, None)


def _set_unset(params: Any, width: int | None, height: int | None, steps: int | None) -> None:
    """Set each of width, height and num_inference_steps that neither the request nor the engine's defaults set."""
    for key, value in (("width", width), ("height", height), ("num_inference_steps", steps)):
        if value is not None and _sp(params, key) is None:
            setattr(params, key, value)


def conditioned_size(media_width: int, media_height: int) -> tuple[int, int]:
    """The (width, height) Cosmos3 gives a video conditioned on media of this size when the request names none: its
    conditioned area at the media's aspect, each side rounded down to a multiple of 16."""
    aspect = media_height / media_width
    width = round(math.sqrt(COSMOS3_CONDITIONED_AREA / aspect)) // 16 * 16
    height = round(math.sqrt(COSMOS3_CONDITIONED_AREA * aspect)) // 16 * 16
    return width, height


def _load_text_tokenizer(model: str | None) -> Any:
    """The model's ``text_tokenizer`` (``AutoTokenizer`` from that folder of the checkpoint), or None when it has none."""
    if model is None:
        return None
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model, subfolder="text_tokenizer")
    except (OSError, ValueError):
        return None


def _transformer_backbone(model: str) -> Any:
    """``backbone_type`` from the model's ``transformer/config.json``, local or in the Hugging Face cache; None when
    there is none."""
    path = Path(model, "transformer", "config.json")
    if not path.is_file():
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(model, "transformer/config.json")
        except (ImportError, ValueError):
            return None
        if not isinstance(cached, str):
            return None
        path = Path(cached)
    try:
        return json.loads(path.read_text()).get("backbone_type")
    except (OSError, ValueError, AttributeError):
        return None


def _video_frames(output: Any) -> Any:
    """The engine's video as a ``(T, H, W, 3)`` uint8 array (from floats in [0, 1] or uint8)."""
    import numpy as np

    images: Any = None
    for source in (output, getattr(output, "request_output", None)):
        images = getattr(source, "images", None)
        if images is not None and not (isinstance(images, (list, tuple)) and not images):
            break
    if images is not None and not isinstance(images, (list, tuple)):
        images = [images]  # one array or tensor holding the whole video
    flat: list[Any] = []
    for image in images or []:
        flat.extend(image if isinstance(image, (list, tuple)) else [image])
    images = flat
    if not images:
        raise RuntimeError("vLLM-Omni engine returned no video")
    first = images[0]
    if hasattr(first, "detach"):
        first = first.detach().float().cpu().numpy()
    if hasattr(first, "mode") and hasattr(first, "convert"):
        # A list of PIL frames.
        frames = np.stack([np.asarray(image.convert("RGB")) for image in images])
    else:
        frames = np.asarray(first)
        if frames.ndim == 3 and len(images) > 1:
            frames = np.stack([np.asarray(image.detach().float().cpu().numpy() if hasattr(image, "detach") else image)
                               for image in images])
        elif frames.ndim == 5 and frames.shape[0] == 1:
            frames = frames[0]
        elif frames.ndim == 3:
            frames = frames[None]
    if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
        raise RuntimeError(f"vLLM-Omni engine returned a video of shape {frames.shape}, not (T, H, W, 3)")
    frames = frames[..., :3]
    if frames.dtype != np.uint8:
        if np.issubdtype(frames.dtype, np.floating):
            # As vLLM-Omni's encoder path: clip to [0, 1], scale and round.
            frames = np.rint(np.clip(frames.astype(np.float32), 0.0, 1.0) * 255.0)
        frames = frames.astype(np.uint8)
    return np.ascontiguousarray(frames)


def _check_encodable_size(width: Any, height: Any, source: str) -> None:
    """``ValueError`` unless an H.264 yuv420p stream can take *width* x *height* (positive and even)."""
    if not (_is_int(width) and _is_int(height) and width > 0 and height > 0 and not width % 2 and not height % 2):
        raise ValueError(f"{source} {width!r}x{height!r} is not a positive, even width and height an MP4 can take")


def _finish_video(final: Any, num_frames: Any, width: Any, height: Any, fps: float) -> tuple[bytes, int, str]:
    """The engine's last output as ``(mp4 bytes, frame count, "WxH")``, checked against the request first.

    The frames must be the size asked for and at least as many as asked for
    (the engine may round the length up to its VAE's frame grid; the frames
    asked for are the first ones). Runs off the event loop: the conversion
    to uint8 and the encode are the heavy part.
    """
    frames = _video_frames(final)
    if _is_int(num_frames) and num_frames > 0:
        if frames.shape[0] < num_frames:
            raise RuntimeError(f"vLLM-Omni engine returned {frames.shape[0]} frames, not {num_frames}")
        frames = frames[:num_frames]
    got_height, got_width = int(frames.shape[1]), int(frames.shape[2])
    if _is_int(width) and _is_int(height) and (got_width, got_height) != (width, height):
        raise RuntimeError(
            f"vLLM-Omni engine returned {got_width}x{got_height} frames, not the {width}x{height} asked for"
        )
    if got_width % 2 or got_height % 2:
        raise RuntimeError(f"vLLM-Omni engine returned {got_width}x{got_height} frames, which an MP4 cannot take")
    return encode_mp4(frames, fps), int(frames.shape[0]), f"{got_width}x{got_height}"


def encode_mp4(frames: Any, fps: float) -> bytes:
    """An MP4 of ``(T, H, W, 3)`` uint8 RGB frames: one H.264 (yuv420p) stream at *fps*, as vLLM-Omni encodes."""
    av = _import_av()

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream(_VIDEO_CODEC, rate=Fraction(fps).limit_denominator(10000))
        stream.width = int(frames.shape[2])
        stream.height = int(frames.shape[1])
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": _VIDEO_CRF}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def _release_after_decode(done: Any, slots: asyncio.Semaphore) -> None:
    """A cancelled request's decode has finished: drop its result and free its slot."""
    if not done.cancelled():
        done.exception()  # retrieved, so an error of an abandoned decode is not logged as unhandled
    slots.release()


class OmniInferenceWorker:
    """Ray actor that hosts an in-process vLLM-Omni engine for text-to-image, video and speech."""

    def __init__(self) -> None:
        self.engine: Any = None
        self.state = WorkerLifecycleState.UNINITIALIZED
        self._model_id: str | None = None
        self._replica_id: int | None = None
        self._waiting = 0
        self._limits = OmniGenerationLimits()
        self._tokenizer: Any = None
        self._model: str | None = None
        self._edge = False
        self._media_slots: asyncio.Semaphore | None = None
        self._media_slots_loop: Any = None
        self._speech: Any = None

    async def initialize(
        self,
        engine_kwargs: dict[str, Any],
        extra_env: dict[str, str] | None = None,
        model_id: str | None = None,
    ) -> None:
        if self.engine is not None:
            raise RuntimeError("OmniInferenceWorker is already initialized")
        for key, value in (extra_env or {}).items():
            os.environ[key] = str(value)
        self._model_id = model_id
        self._limits = OmniGenerationLimits(**(engine_kwargs.get("generation_limits") or {}))
        model = engine_kwargs["model"]
        self._model = model
        omni_kwargs = {k: v for k, v in engine_kwargs.items() if k not in _MODEL_CONFIG_FIELDS}
        guardrails = engine_kwargs.get("guardrails")
        if guardrails is not None:
            # The job's guardrail gate, merged into any model_config the job passed.
            if not isinstance(guardrails, bool):
                raise ValueError(f"guardrails must be true or false, got {guardrails!r}")
            model_config = omni_kwargs.get("model_config") or {}
            if not isinstance(model_config, dict):
                raise ValueError("model_config must be a mapping when guardrails is set")
            omni_kwargs["model_config"] = {**model_config, "guardrails": guardrails}
        from vllm_omni import AsyncOmni

        logger.info("OmniInferenceWorker: building vLLM-Omni engine for %s", model)
        self.engine = AsyncOmni(model=model, **omni_kwargs)
        # Read once the engine has fetched the model, so a Hub model's config is in the cache.
        self._edge = _transformer_backbone(model) == COSMOS3_EDGE_BACKBONE_TYPE
        self.state = WorkerLifecycleState.READY

    def _diffusion_params(self, request: dict[str, Any]) -> tuple[Any, list[Any]]:
        """A copy of the engine's default diffusion params with the request's settings and one image."""
        defaults = getattr(self.engine, "default_sampling_params_list", None) or []
        if defaults:
            params = copy.deepcopy(defaults[0])
        else:
            from vllm_omni.inputs.data import OmniDiffusionSamplingParams

            params = OmniDiffusionSamplingParams()
        for key, value in request.items():
            setattr(params, key, value)
        if getattr(params, "seed", None) is None:
            params.seed = random.randint(0, _SEED_LIMIT)
        params.num_outputs_per_prompt = 1
        return params, list(defaults[1:])

    def _video_params(self, request: dict[str, Any]) -> tuple[Any, list[Any]]:
        """A copy of the engine's default diffusion params with the video request's settings.

        Attributes for what the params have fields for, ``extra_args`` for the
        rest (``flow_shift`` and the condition fields), and the request's value
        also over an ``extra_args`` entry of the same name, which the engine
        reads first. ``fps`` also sets ``frame_rate``, as vLLM-Omni's own video
        endpoint does. The engine's defaults are never changed.
        """
        attributes = {k: v for k, v in request.items() if k not in _EXTRA_ARG_KEYS}
        extras = {k: v for k, v in request.items() if k in _EXTRA_ARG_KEYS}
        params, downstream = self._diffusion_params(attributes)
        original = getattr(params, "extra_args", None)
        extra_args = dict(original) if isinstance(original, dict) else {}
        for key, value in attributes.items():
            if extra_args.get(key) is not None:
                extra_args[key] = value
        if "fps" in request:
            if hasattr(params, "frame_rate"):
                params.frame_rate = float(request["fps"])
            for key in ("frame_rate", "resolved_frame_rate"):
                if extra_args.get(key) is not None:
                    extra_args[key] = float(request["fps"])
        if "seed" not in request and extra_args.get("seed") is not None:
            extra_args["seed"] = params.seed
        extra_args.update(extras)
        if isinstance(original, dict) or extra_args:
            params.extra_args = extra_args
        return params, downstream

    async def _get_tokenizer(self) -> Any:
        """The tokenizer a media prompt's token ids are decoded with: the model's ``text_tokenizer``, which Cosmos3's
        pipeline reads its prompt with, else the engine's. A diffusion-only engine has none of its own:
        ``AsyncOmni.get_tokenizer`` asserts on the input processor such an engine does not build."""
        if self._tokenizer is None:
            tokenizer = await asyncio.to_thread(_load_text_tokenizer, self._model)
            if tokenizer is None:
                tokenizer = await self._engine_tokenizer()
            self._tokenizer = tokenizer
        return self._tokenizer

    async def _engine_tokenizer(self) -> Any:
        get = getattr(self.engine, "get_tokenizer", None)
        tokenizer = None
        if callable(get):
            try:
                tokenizer = get()
                if inspect.isawaitable(tokenizer):
                    tokenizer = await tokenizer
            except AssertionError:
                tokenizer = None
        if tokenizer is None:
            raise RuntimeError(
                f"no tokenizer to decode a media prompt's token ids with: the model {self._model!r} has no "
                "text_tokenizer folder, and the vLLM-Omni engine has no tokenizer of its own"
            )
        return tokenizer

    async def _decode_text(self, token_ids: list[int]) -> str:
        tokenizer = await self._get_tokenizer()
        try:
            text = tokenizer.decode(token_ids, skip_special_tokens=True)
        except TypeError:
            text = tokenizer.decode(token_ids)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("a media prompt's text token ids decode to no text")
        return text

    def _condition_media_slots(self) -> asyncio.Semaphore:
        """The replica's conditioning-media slots (one semaphore per event loop the actor runs on)."""
        loop = asyncio.get_running_loop()
        if self._media_slots is None or self._media_slots_loop is not loop:
            self._media_slots = asyncio.Semaphore(_CONDITION_MEDIA_SLOTS)
            self._media_slots_loop = loop
        return self._media_slots

    async def _decode_in_slot(self, decode: Any, data: bytes) -> tuple[asyncio.Semaphore, Any]:
        """Take a conditioning-media slot, then decode *data* off the event loop.

        Returns ``(slots, media)`` with one slot held: the caller releases it,
        once, when the engine is done with the media. Nothing is left held
        otherwise: a decode error releases the slot here; a cancel while
        waiting took no slot; a cancel during the decode releases the slot
        only when the decode thread finishes, so what it builds stays counted.
        """
        slots = self._condition_media_slots()
        await slots.acquire()
        future = asyncio.ensure_future(asyncio.to_thread(decode, data))
        try:
            return slots, await asyncio.shield(future)
        except asyncio.CancelledError:
            if future.done():
                slots.release()
            else:
                future.add_done_callback(lambda done: _release_after_decode(done, slots))
            raise
        except BaseException:
            slots.release()
            raise

    async def _generate_video(self, prompt: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
        request = _validate_video_params(sampling_params)
        conditioning: tuple[str, bytes] | None = None
        text_ids: list[int] | None = None
        if isinstance(prompt, str):
            if not prompt.strip():
                raise ValueError("a video request takes a non-empty text prompt")
        elif isinstance(prompt, dict) and "multi_modal_data" in prompt:
            conditioning = _conditioning_item(prompt)
            text_ids = _text_token_ids(prompt, conditioning[0])
        else:
            raise ValueError(
                "a video request takes a text prompt, or a media prompt with one image or video, "
                f"got {type(prompt).__name__}"
            )
        if any(key in request for key in _CONDITION_KEYS) and (conditioning is None or conditioning[0] != "video"):
            raise ValueError(
                "condition_frame_indexes_vision and condition_video_keep apply only to a request "
                "conditioned on a video"
            )
        if self.engine is None or self.state != WorkerLifecycleState.READY:
            raise RuntimeError(f"OmniInferenceWorker is not ready (state {self.state.value})")
        params, downstream = self._video_params(request)
        _set_unset(params, None, None, COSMOS3_T2V_DEFAULT_NUM_INFERENCE_STEPS)
        if conditioning is None or self._edge:
            default_width, default_height = COSMOS3_EDGE_T2V_DEFAULT_SIZE if self._edge else COSMOS3_T2V_DEFAULT_SIZE
            _set_unset(params, default_width, default_height, None)
        width, height = _sp(params, "width"), _sp(params, "height")
        if width is not None or height is not None:
            # A default size the MP4 cannot take is refused before anything is generated.
            _check_encodable_size(width, height, "the engine's default size" if "width" not in request else "size")
        num_frames = _sp(params, "num_frames")
        _check_limits(self._limits, width, height, _sp(params, "num_inference_steps"), num_frames)
        fps = (
            request.get("fps")
            or _sp(params, "resolved_frame_rate")
            or _sp(params, "frame_rate")
            or _sp(params, "fps")
            or _DEFAULT_FPS
        )
        if not _is_number(fps) or fps <= 0:
            raise ValueError(f"the engine's default frame rate {fps!r} is not a positive number")
        omni_prompt: dict[str, Any] | None = {"modalities": [VIDEO_OUTPUT_MODALITY]}
        kind = "t2v"
        # Set only once a slot is held (after _decode_in_slot returns), released exactly once.
        slots: asyncio.Semaphore | None = None
        # Counted from here to the encode: decode, slot wait, generation and encode are all load.
        self._waiting += 1
        try:
            if conditioning is None:
                omni_prompt["prompt"] = prompt
            else:
                modality, data = conditioning
                assert text_ids is not None
                omni_prompt["prompt"] = await self._decode_text(text_ids)
                # Decoding runs off the event loop: the actor keeps answering health checks meanwhile.
                decode = _decode_image if modality == "image" else _decode_video
                slots, media = await self._decode_in_slot(decode, data)
                if width is None or height is None:
                    # Cosmos3 sizes the video from the image, or the first frame of the video, it is conditioned on.
                    media_width, media_height = (media if modality == "image" else media[0]).size
                    _set_unset(params, *conditioned_size(media_width, media_height), None)
                    width, height = _sp(params, "width"), _sp(params, "height")
                    _check_limits(self._limits, width, height, None)
                omni_prompt["multi_modal_data"] = {modality: media}
                del media
                kind = "i2v" if modality == "image" else "v2v"
            final = None
            try:
                async for output in self.engine.generate(
                    omni_prompt,
                    request_id=f"{kind}-{uuid4().hex}",
                    sampling_params_list=[params, *downstream],
                ):
                    final = output
            finally:
                # The decoded conditioning media is let go with the slot, before the encode.
                omni_prompt = None
                if slots is not None:
                    slots.release()
                    slots = None
            mp4, num_frames, size = await asyncio.to_thread(_finish_video, final, num_frames, width, height, fps)
        finally:
            if slots is not None:
                slots.release()
            self._waiting -= 1
        settings = {
            "size": size,
            "num_frames": num_frames,
            "fps": fps,
            "num_inference_steps": _sp(params, "num_inference_steps"),
            "guidance_scale": _sp(params, "guidance_scale"),
            "flow_shift": _sp(params, "flow_shift"),
            "seed": params.seed,
        }
        if conditioning is not None:
            settings["condition_sha256"] = hashlib.sha256(conditioning[1]).hexdigest()
        return {
            "text": "",
            "token_ids": [],
            "finish_reason": "stop",
            "media": [{"type": "video", "format": "mp4", "data": mp4}],
            "settings": settings,
        }

    def _speech_server(self) -> Any:
        """vLLM-Omni's speech serving on this engine, built on the first speech request."""
        if self._speech is None:
            from vllm.entrypoints.openai.models.protocol import BaseModelPath
            from vllm.entrypoints.openai.models.serving import OpenAIServingModels
            from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

            models = OpenAIServingModels(
                engine_client=self.engine,
                base_model_paths=[BaseModelPath(name=self._model, model_path=self._model)],
                lora_modules=None,
            )
            self._speech = OmniOpenAIServingSpeech(self.engine, models, request_logger=None, model_name=self._model)
        return self._speech

    async def _generate_audio(self, prompt: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
        request = _validate_audio_request(prompt, sampling_params)
        if self.engine is None or self.state != WorkerLifecycleState.READY:
            raise RuntimeError(f"OmniInferenceWorker is not ready (state {self.state.value})")
        _stand_in_for_unloadable_opencv()
        from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

        server = self._speech_server()
        speech = OpenAICreateSpeechRequest(response_format="wav", **request)
        self._waiting += 1
        try:
            response = await server.create_speech(speech)
        finally:
            self._waiting -= 1
        data = getattr(response, "body", None)
        if not isinstance(data, (bytes, bytearray)) or getattr(response, "status_code", 200) >= 400:
            error = getattr(response, "error", None)
            message = getattr(error, "message", None) or (bytes(data).decode("utf-8", "replace") if data else str(response))
            raise ValueError(f"vLLM-Omni refused the speech request: {message}")
        data = bytes(data)
        return {
            "text": "",
            "token_ids": [],
            "finish_reason": "stop",
            "media": [{"type": "audio", "format": "wav", "data": data}],
            "settings": {
                "voice": speech.voice,
                "language": speech.language,
                "seed": speech.seed,
                "sample_rate": wav_sample_rate(data),
            },
        }

    async def generate(self, prompt: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
        if isinstance(sampling_params, dict) and sampling_params.get("output_modality") == VIDEO_OUTPUT_MODALITY:
            return await self._generate_video(prompt, sampling_params)
        if isinstance(sampling_params, dict) and sampling_params.get("output_modality") == AUDIO_OUTPUT_MODALITY:
            return await self._generate_audio(prompt, sampling_params)
        request = _validate_request(prompt, sampling_params)
        if self.engine is None or self.state != WorkerLifecycleState.READY:
            raise RuntimeError(f"OmniInferenceWorker is not ready (state {self.state.value})")
        params, downstream = self._diffusion_params(request)
        width, height = COSMOS3_EDGE_T2I_DEFAULT_SIZE if self._edge else COSMOS3_T2I_DEFAULT_SIZE
        _set_unset(params, width, height, COSMOS3_T2I_DEFAULT_NUM_INFERENCE_STEPS)
        _check_limits(
            self._limits,
            getattr(params, "width", None),
            getattr(params, "height", None),
            getattr(params, "num_inference_steps", None),
        )
        # OmniTextPrompt is a TypedDict: the engine takes the same keys as a plain dict.
        omni_prompt = {"prompt": prompt, "modalities": [IMAGE_OUTPUT_MODALITY]}
        self._waiting += 1
        try:
            final = None
            async for output in self.engine.generate(
                omni_prompt,
                request_id=f"t2i-{uuid4().hex}",
                sampling_params_list=[params, *downstream],
            ):
                final = output
        finally:
            self._waiting -= 1
        images = _output_images(final)
        if not images:
            raise RuntimeError("vLLM-Omni engine returned no image")
        width, height = getattr(params, "width", None), getattr(params, "height", None)
        return {
            "text": "",
            "token_ids": [],
            "finish_reason": "stop",
            "media": [{"type": "image", "format": "png", "data": encode_png(images[0])}],
            "settings": {
                "size": f"{width}x{height}" if width is not None and height is not None else None,
                "num_inference_steps": getattr(params, "num_inference_steps", None),
                "guidance_scale": getattr(params, "guidance_scale", None),
                "seed": params.seed,
            },
        }

    async def is_healthy(self) -> bool:
        if self.engine is None or self.state != WorkerLifecycleState.READY:
            return False
        # Raises once the engine has died, as vLLM-Omni's own check does.
        result = self.engine.check_health()
        if inspect.isawaitable(result):
            await result
        return True

    def get_state(self) -> str:
        return self.state.value

    def media_modalities(self) -> dict[str, int]:
        """``{modality: placeholder token id}`` for the conditioning a video request takes, once the engine is up.

        A chunked prompt reaches :meth:`generate` as ``prompt_token_ids`` with
        that id where its image or video chunk sat, and the media's encoded
        bytes in ``multi_modal_data``. ``{}`` before the engine is built.
        """
        if self.engine is None or self.state != WorkerLifecycleState.READY:
            return {}
        return dict(MEDIA_PLACEHOLDER_IDS)

    async def get_chat_support(self) -> dict[str, bool]:
        return {"chat_prompt": False, "thinking_optional": False}

    def drain_metrics(self) -> dict[str, Any]:
        return {"pid": os.getpid(), "snapshots": [], "engine_totals": {}}

    def num_waiting_reqs(self) -> int:
        return self._waiting

    def set_replica_id(self, replica_id: int) -> None:
        self._replica_id = int(replica_id)

    def pid(self) -> int:
        return os.getpid()

    def get_node_id(self) -> str:
        """The Ray node (pod) this actor runs on, which ReplicaPool numbers slots by."""
        return ray.get_runtime_context().get_node_id()

    def shutdown(self) -> None:
        engine, self.engine = self.engine, None
        if engine is not None:
            stop = getattr(engine, "shutdown", None) or getattr(engine, "close", None)
            if callable(stop):
                stop()
        self.state = WorkerLifecycleState.UNINITIALIZED
