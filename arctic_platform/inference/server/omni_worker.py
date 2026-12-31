"""Ray actor that serves text-to-image and video through an in-process vLLM-Omni engine.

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
import dataclasses
import hashlib
import inspect
import io
import json
import logging
import math
import os
import random
import shutil
import struct
import tempfile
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
# arctic_platform.generation.sampler_sync.EXTENSION_QUALNAME and SYNC_METHOD, kept here so this module imports
# without torch; tests/inference/unit_tests/test_omni_worker.py checks they agree.
_POLICY_SYNC_EXTENSION = "arctic_platform.generation.sampler_sync.Cosmos3PolicySyncExtension"
_POLICY_SYNC_METHOD = "sync_cosmos3_lora_broadcast"
_FULL_SYNC_METHOD = "sync_diffusers_weights_broadcast"
_SEED_LIMIT = 2**31 - 1
# The Cosmos3 checkpoints a policy sync serves: a root config.json of this model_type, or a Diffusers model directory
# whose model_index.json names a pipeline class with this prefix (arctic_platform.generation.model_dir writes one).
_COSMOS3_MODEL_TYPE = "cosmos3_omni"
_COSMOS3_PIPELINE_PREFIX = "Cosmos3"


@dataclasses.dataclass(frozen=True)
class _MediaDefaults:
    """What a request that leaves them unset gets on a pipeline other than Cosmos3's."""

    size: tuple[int, int]
    num_inference_steps: int
    num_frames: int = 1
    # Set where guidance_scale is the pipeline's true_cfg_scale (Qwen-Image, which has no distilled guidance, so
    # vLLM-Omni ignores a guidance_scale sent under its own name): the scale of a request that names none.
    true_cfg_scale: float | None = None


# The Diffusers pipelines a policy sync serves beside Cosmos3's (sampler_sync.DIFFUSERS_PIPELINES), and their published
# generation settings (Qwen-Image's own 1328x1328 is over the default pixel cap, so it gets its Diffusers pipeline's
# default). Wan2.2 TI2V (expand_timesteps in model_index.json) has its own.
_DIFFUSERS_DEFAULTS = {
    "WanPipeline": _MediaDefaults(size=(832, 480), num_inference_steps=50, num_frames=81),
    "QwenImagePipeline": _MediaDefaults(size=(1024, 1024), num_inference_steps=50, true_cfg_scale=4.0),
}
_WAN_TI2V_DEFAULTS = _MediaDefaults(size=(1280, 704), num_inference_steps=50, num_frames=121)


def _read_json(path: str) -> Any:
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _check_policy_sync_extension(model: str, extension: Any) -> None:
    """``ValueError`` unless a job serving a LoRA policy starts its engine with the policy-sync extension.

    Without it the engine would start and sample, and its first sync would be refused; this refuses the job at
    ``initialize`` instead. The extension is the default only for a local Cosmos3 checkpoint or model directory
    (:func:`_is_cosmos3_model`): a hub name, or another model, sets it itself.
    """
    if extension == _POLICY_SYNC_EXTENSION:
        return
    job = "this vLLM-Omni sampling job serves a LoRA policy (inference peft_config or enable_lora)"
    if extension is None:
        raise ValueError(
            f"{job}, so its weight syncs need extra_engine_kwargs.worker_extension_cls={_POLICY_SYNC_EXTENSION!r}. "
            f"That is the default only for a local Cosmos3 checkpoint or model directory, and {model!r} is not "
            "one: set worker_extension_cls to it"
        )
    raise ValueError(
        f"{job} with worker_extension_cls={extension!r}, but its weight syncs need "
        f"worker_extension_cls={_POLICY_SYNC_EXTENSION!r}: set worker_extension_cls to that, or leave it unset for "
        "a local Cosmos3 checkpoint or model directory"
    )


def _model_file(model: str, name: str) -> str | None:
    """A file of the model, local or in the Hugging Face cache; None when there is none."""
    path = os.path.join(model, name)
    if os.path.isfile(path):
        return path
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model, name)
    except (ImportError, ValueError):
        return None
    return cached if isinstance(cached, str) else None


def _diffusers_defaults(model: str) -> _MediaDefaults | None:
    """The request defaults of a Wan or Qwen-Image model, or None for any other (which gets Cosmos3's)."""
    path = _model_file(model, "model_index.json")
    index = None if path is None else _read_json(path)
    if not isinstance(index, dict):
        return None
    if index.get("_class_name") == "WanPipeline" and index.get("expand_timesteps") is True:
        return _WAN_TI2V_DEFAULTS
    return _DIFFUSERS_DEFAULTS.get(index.get("_class_name"))


def _takes_policy_sync(model: str) -> bool:
    """Whether ``model`` is a local checkpoint or model directory the policy-sync extension serves."""
    return _is_cosmos3_model(model) or (os.path.isdir(model) and _diffusers_defaults(model) is not None)


def _is_cosmos3_model(model: str) -> bool:
    """Whether ``model`` is a local Cosmos3 checkpoint or Cosmos3 model directory. A hub name is not read, so it gets
    no default extension (the job passes ``worker_extension_cls`` itself)."""
    if not os.path.isdir(model):
        return False
    config = _read_json(os.path.join(model, "config.json"))
    if isinstance(config, dict) and config.get("model_type") == _COSMOS3_MODEL_TYPE:
        return True
    index = _read_json(os.path.join(model, "model_index.json"))
    class_name = index.get("_class_name") if isinstance(index, dict) else None
    return isinstance(class_name, str) and class_name.startswith(_COSMOS3_PIPELINE_PREFIX)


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
            "vLLM-Omni worker serves image and video requests only: "
            "sampling_params must set output_modality='image' or 'video'"
        )
    modality = sampling_params.get("output_modality")
    if modality != IMAGE_OUTPUT_MODALITY:
        raise ValueError(
            f"vLLM-Omni worker serves image and video output only: output_modality must be 'image' or 'video', "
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


def _validate_video_params(
    sampling_params: dict[str, Any], default_num_frames: int = COSMOS3_T2V_DEFAULT_NUM_FRAMES
) -> dict[str, Any]:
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
        request["num_frames"] = default_num_frames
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


def _runtime_lora_request(lora_name: str, lora_int_id: int, lora_path: str) -> Any:
    """A vLLM-Omni runtime LoRA request for the adapter directory ``lora_path`` (``vllm_omni.lora.request``)."""
    from vllm_omni.lora.request import LoRARequest

    return LoRARequest(lora_name=lora_name, lora_int_id=lora_int_id, lora_path=lora_path)


def _flatten_results(results: Any) -> list[Any]:
    """The per-worker results of ``AsyncOmni.collective_rpc``, which nests them per stage (and per replica)."""
    if isinstance(results, (list, tuple)):
        return [item for result in results for item in _flatten_results(result)]
    return [results]


class OmniInferenceWorker:
    """Ray actor that hosts an in-process vLLM-Omni engine for text-to-image and video."""

    def __init__(self) -> None:
        self.engine: Any = None
        self.state = WorkerLifecycleState.UNINITIALIZED
        self._model_id: str | None = None
        self._replica_id: int | None = None
        self._waiting = 0
        self._limits = OmniGenerationLimits()
        # Whether the engine was started with the Cosmos3 policy-sync worker extension (weight_format='lora' syncs).
        self._policy_sync = False
        # Whether it can take a trainer's whole transformer (weight_format='vllm' syncs): a local Wan or Qwen-Image model.
        self._full_sync = False
        self._worker_extension_cls: str | None = None
        # The runtime LoRA of the latest policy sync and its adapter directory, attached to every generate call.
        # Each sync loads under a fresh adapter id: add_lora skips an id the LoRA manager already holds.
        self._lora_request: Any = None
        self._lora_dir: str | None = None
        self._lora_seq = 0
        # Generate calls in flight per served adapter id, and the adapters a sync replaced while calls still held
        # them (id -> directory): such an adapter is removed, and its directory deleted, when its last call ends.
        self._lora_inflight: dict[int, int] = {}
        self._lora_retired: dict[int, str | None] = {}
        self._tokenizer: Any = None
        self._model: str | None = None
        self._edge = False
        # The request defaults of a Wan or Qwen-Image model; None on Cosmos3.
        self._defaults: _MediaDefaults | None = None
        self._media_slots: asyncio.Semaphore | None = None
        self._media_slots_loop: Any = None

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
        # transformers otherwise swaps text-encoder modules for kernels it downloads from the Hub as it loads them,
        # which fails on a host without Hub access. The engine's processes inherit this; extra_env can turn it on.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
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
        # The job's inference peft_config: a job setting, not an engine arg (the text engine pops it too,
        # engine_builder.py). The adapter a sync writes carries its own config.
        lora_peft_config = omni_kwargs.pop("lora_peft_config", None)
        if lora_peft_config or omni_kwargs.get("enable_lora"):
            if _takes_policy_sync(model):
                # A local Cosmos3, Wan or Qwen-Image checkpoint or model directory that serves a LoRA policy takes its syncs through the
                # Cosmos3 policy-sync extension, as the text engine sets its weight-sync extension by default
                # (engine_builder.py). An explicit value is kept.
                omni_kwargs.setdefault("worker_extension_cls", _POLICY_SYNC_EXTENSION)
            _check_policy_sync_extension(model, omni_kwargs.get("worker_extension_cls"))
        lora_sync = omni_kwargs.get("worker_extension_cls") == _POLICY_SYNC_EXTENSION
        takes_full_weights = os.path.isdir(model) and _diffusers_defaults(model) is not None
        if takes_full_weights:
            # Without a LoRA policy the same extension takes a full fine-tune's syncs.
            omni_kwargs.setdefault("worker_extension_cls", _POLICY_SYNC_EXTENSION)
        from vllm_omni import AsyncOmni

        logger.info("OmniInferenceWorker: building vLLM-Omni engine for %s", model)
        self.engine = AsyncOmni(model=model, **omni_kwargs)
        self._worker_extension_cls = omni_kwargs.get("worker_extension_cls")
        self._policy_sync = lora_sync
        self._full_sync = takes_full_weights and self._worker_extension_cls == _POLICY_SYNC_EXTENSION
        # Read once the engine has fetched the model, so a Hub model's config is in the cache.
        self._edge = _transformer_backbone(model) == COSMOS3_EDGE_BACKBONE_TYPE
        self._defaults = _diffusers_defaults(model)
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

    def _hold_lora(self, params: Any) -> int | None:
        """Attach the current synced policy to ``params`` and count the call as holding it until
        :meth:`_release_lora`. Called right before the engine takes the request (no await between), so a sync that
        lands while the request waits cannot remove the adapter it carries."""
        request = self._lora_request
        if request is None:
            return None
        # OmniDiffusionSamplingParams.lora_request / lora_scale; the adapter's own lora_alpha / r scale is applied
        # by its LoRA layers.
        params.lora_request = request
        params.lora_scale = 1.0
        held = request.lora_int_id
        self._lora_inflight[held] = self._lora_inflight.get(held, 0) + 1
        return held

    async def _release_lora(self, held: int | None) -> None:
        """End a call's hold on adapter ``held``; the last call holding an adapter a sync replaced removes it."""
        if held is None:
            return
        left = self._lora_inflight.get(held, 0) - 1
        if left > 0:
            self._lora_inflight[held] = left
            return
        self._lora_inflight.pop(held, None)
        if held in self._lora_retired:
            adapter_dir = self._lora_retired.pop(held)
            try:
                await self._remove_adapter(held, adapter_dir)
            except Exception:
                # The request has finished (or failed on its own); a failed clean-up must not change its outcome.
                logger.warning(
                    "OmniInferenceWorker: removing the replaced LoRA adapter %s failed; its directory %s is deleted",
                    held,
                    adapter_dir,
                    exc_info=True,
                )

    async def _remove_adapter(self, adapter_id: int, adapter_dir: str | None) -> bool | None:
        removed = None
        try:
            if self.engine is not None:
                removed = bool(await self.engine.remove_lora(adapter_id))
        finally:
            if adapter_dir:
                shutil.rmtree(adapter_dir, ignore_errors=True)
        return removed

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
        defaults = self._defaults
        if defaults is None:
            request = _validate_video_params(sampling_params)
        else:
            if defaults.num_frames == 1:
                raise ValueError("this model generates images: a video request needs a text-to-video model")
            if not isinstance(prompt, str):
                raise ValueError("a video request to a Wan model takes a text prompt; conditioning media is Cosmos3's")
            request = _validate_video_params(sampling_params, defaults.num_frames)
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
        if defaults is not None:
            _set_unset(params, *defaults.size, defaults.num_inference_steps)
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
            held = self._hold_lora(params)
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
                await self._release_lora(held)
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

    async def generate(self, prompt: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
        if isinstance(sampling_params, dict) and sampling_params.get("output_modality") == VIDEO_OUTPUT_MODALITY:
            return await self._generate_video(prompt, sampling_params)
        request = _validate_request(prompt, sampling_params)
        if self.engine is None or self.state != WorkerLifecycleState.READY:
            raise RuntimeError(f"OmniInferenceWorker is not ready (state {self.state.value})")
        params, downstream = self._diffusion_params(request)
        if self._defaults is not None:
            _set_unset(params, *self._defaults.size, self._defaults.num_inference_steps)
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
        guidance = getattr(params, "guidance_scale", None)
        if self._defaults is not None and self._defaults.true_cfg_scale is not None:
            guidance = request.get("guidance_scale", self._defaults.true_cfg_scale)
            params.true_cfg_scale = guidance
            if guidance > 1:
                # The pipeline guides only a request with a negative prompt; the model's published one is a space.
                omni_prompt["negative_prompt"] = " "
        self._waiting += 1
        held = self._hold_lora(params)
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
            await self._release_lora(held)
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
                "guidance_scale": guidance,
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

    async def pause_generation(self, mode: str = "keep", clear_cache: bool = False) -> dict[str, Any]:
        """Pause the engine around a weight sync (``AsyncOmni.pause_generation``; ``keep`` returns once the batch
        that was running has finished). ``keep`` is the only mode that pauses the diffusion scheduler in vLLM-Omni
        0.34, so ``abort`` and ``wait`` are refused. A diffusion stage holds no prefix cache, so ``clear_cache``
        changes nothing."""
        if mode != "keep":
            raise ValueError(f"a vLLM-Omni sampler pauses only with mode='keep', got mode={mode!r}")
        if self.engine is None:
            raise RuntimeError("OmniInferenceWorker is not initialized")
        await self.engine.pause_generation(mode=mode, clear_cache=clear_cache)
        return {"status": "paused", "mode": mode}

    async def resume_generation(self) -> dict[str, Any]:
        if self.engine is None:
            raise RuntimeError("OmniInferenceWorker is not initialized")
        await self.engine.resume_generation()
        return {"status": "resumed"}

    async def reset_prefix_cache(self, timeout_s: float = 0.0, retry_interval_s: float = 0.1) -> dict[str, Any]:
        """A diffusion stage has no prefix cache: nothing to reset after a weight sync."""
        del timeout_s, retry_interval_s
        return {"reset_ok": True, "status": "not_applicable"}

    def _policy_sync_result(self, results: Any, status: str) -> dict[str, Any]:
        workers = _flatten_results(results)
        if len(workers) != 1 or not isinstance(workers[0], dict):
            raise RuntimeError(f"policy sync expected one diffusion worker result, got {results!r}")
        result = dict(workers[0])
        if result.get("todo") or result.get("status") != status:
            raise RuntimeError(f"policy sync failed in the diffusion worker: {result!r}")
        return result

    async def sync_lora_weights_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        lora_int_id: int,
        lora_name: str,
        lora_config: dict[str, Any],
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        staging: str = "cpu",
        evict_first: bool = True,
    ) -> dict[str, Any]:
        """Receive the trainer's LoRA broadcast and serve it as the sampler's runtime LoRA.

        The diffusion worker receives it through the policy-sync extension the engine was started with
        (``worker_extension_cls``, see ``arctic_platform.generation.sampler_sync``) and writes it as an adapter
        directory in the pipeline's module names; it is then loaded with ``AsyncOmni.add_lora`` under a fresh id
        (a failed sync never reuses its id) and attached to every generate call that starts after it. The previous
        sync's adapter is removed (``remove_lora``) and its directory deleted once no call that carries it is in
        flight: at once when none is, else when the last such call ends. An engine started without the extension
        (no inference ``peft_config``, or serving a checkpoint whose adapter is already merged) refuses.
        ``staging`` and ``evict_first`` belong to the text engine's adapter manager and change nothing here."""
        del staging, evict_first
        if self.engine is None:
            raise RuntimeError("OmniInferenceWorker is not initialized")
        if not self._policy_sync:
            started = (
                "without the engine kwarg worker_extension_cls"
                if self._worker_extension_cls is None
                else "without a LoRA policy (inference_config.peft_config)"
                if self._full_sync
                else f"with worker_extension_cls={self._worker_extension_cls!r}"
            )
            raise RuntimeError(
                f"This vLLM-Omni sampler takes no LoRA weight sync: it was started {started}, and a sync needs "
                f"worker_extension_cls={_POLICY_SYNC_EXTENSION!r} (the default for a local Cosmos3 checkpoint or "
                "model directory whose sampling job sets inference_config.peft_config or enable_lora; a job that "
                "sets either on another model id must set it itself; a job serving a generator checkpoint's merged "
                "model directory cannot take one)"
            )
        if engine_only:
            results = await self.engine.collective_rpc(
                _POLICY_SYNC_METHOD,
                args=(master_addr, master_port, rank_offset, world_size, dict(lora_config), bucket_size, True, None),
            )
            return self._policy_sync_result(results, "engine_ready")
        # The id advances before the attempt: a failed sync never hands its id to the next one.
        self._lora_seq += 1
        served_id = self._lora_seq
        adapter_dir = tempfile.mkdtemp(prefix=f"cosmos3-policy-{served_id}-")
        try:
            results = await self.engine.collective_rpc(
                _POLICY_SYNC_METHOD,
                args=(master_addr, master_port, rank_offset, world_size, dict(lora_config), bucket_size, False,
                      adapter_dir),
            )
            result = self._policy_sync_result(results, "ok")
            request = _runtime_lora_request(f"{lora_name}-{served_id}", served_id, adapter_dir)
            if await self.engine.add_lora(request) is not True:
                raise RuntimeError(
                    f"vLLM-Omni did not load the synced policy adapter {adapter_dir} (AsyncOmni.add_lora returned False)"
                )
        except BaseException:
            shutil.rmtree(adapter_dir, ignore_errors=True)
            raise
        previous, previous_dir = self._lora_request, self._lora_dir
        self._lora_request, self._lora_dir = request, adapter_dir
        previous_removed = None
        previous_in_flight = 0
        if previous is not None:
            previous_in_flight = self._lora_inflight.get(previous.lora_int_id, 0)
            if previous_in_flight:
                # Requests that captured it are still queued or running: the last of them removes it.
                self._lora_retired[previous.lora_int_id] = previous_dir
            else:
                previous_removed = await self._remove_adapter(previous.lora_int_id, previous_dir)
        result.update(
            lora_int_id=lora_int_id,
            lora_name=lora_name,
            served_lora_int_id=served_id,
            previous_lora_removed=previous_removed,
            previous_lora_in_flight=previous_in_flight,
            lora_added=True,
            lora_activated=True,
        )
        return result

    async def sync_weights_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        weight_format: str = "vllm",
    ) -> dict[str, Any]:
        """Receive a full fine-tune's whole transformer and load it in place of the one being served.

        Only a local Wan or Qwen-Image model takes it. A failure part way leaves mixed weights; ``ReplicaPool`` then
        keeps the sampler paused, as for a text engine."""
        if self.engine is None:
            raise RuntimeError("OmniInferenceWorker is not initialized")
        if not self._full_sync:
            raise RuntimeError(
                "This vLLM-Omni sampler takes no full-weight sync: only a local Wan or Qwen-Image model started with "
                f"worker_extension_cls={_POLICY_SYNC_EXTENSION!r} (its default) does; got "
                f"worker_extension_cls={self._worker_extension_cls!r}. Sync a LoRA policy with weight_format='lora'"
            )
        if weight_format != "vllm":
            raise ValueError(f"a vLLM-Omni sampler takes full weights as weight_format='vllm', got {weight_format!r}")
        if self._policy_sync:
            raise RuntimeError(
                "This vLLM-Omni sampler serves a LoRA policy (inference_config.peft_config); sync it with "
                "weight_format='lora', or drop peft_config to sync full weights"
            )
        results = await self.engine.collective_rpc(
            _FULL_SYNC_METHOD, args=(master_addr, master_port, rank_offset, world_size, bucket_size, engine_only)
        )
        return self._policy_sync_result(results, "engine_ready" if engine_only else "ok")

    def shutdown(self) -> None:
        engine, self.engine = self.engine, None
        if engine is not None:
            stop = getattr(engine, "shutdown", None) or getattr(engine, "close", None)
            if callable(stop):
                stop()
        for adapter_dir in (self._lora_dir, *self._lora_retired.values()):
            if adapter_dir:
                shutil.rmtree(adapter_dir, ignore_errors=True)
        self._lora_request, self._lora_dir = None, None
        self._lora_retired.clear()
        self._lora_inflight.clear()
        self.state = WorkerLifecycleState.UNINITIALIZED
