"""Ray actor that serves text-to-image through an in-process vLLM-Omni engine.

A job selects it with ``ModelConfig.engine == "vllm_omni"``; ``ReplicaPool``
makes it in place of :class:`InferenceWorker`, with ``ModelConfig.replica_gpus``
GPUs per replica (the ``num_gpus`` the engine is given). Only
vLLM-Omni's public API is used: ``vllm_omni.AsyncOmni`` to build and call the
engine, its ``default_sampling_params_list`` (``OmniDiffusionSamplingParams``)
for the request's params, and an ``OmniTextPrompt``-shaped prompt. vLLM-Omni is
imported in ``initialize``, so this module imports without it.

A request is one text prompt and ``sampling_params`` with
``output_modality: "image"`` plus any of ``size`` (``"WxH"``),
``num_inference_steps``, ``guidance_scale`` and ``seed``. The engine gets a copy
of its own default diffusion params with those set (and one image); the result
carries the image as PNG bytes and, in ``settings``, what the engine was given.
A request whose size (pixels per frame) or step count, its own or the engine's
default, is over the job's ``OmniGenerationLimits`` is refused before the
engine is called.
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
import os
import random
import struct
import zlib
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


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_limits(limits: OmniGenerationLimits, width: Any, height: Any, steps: Any) -> None:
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
        raise ValueError("vLLM-Omni worker serves image requests only: sampling_params must set output_modality='image'")
    modality = sampling_params.get("output_modality")
    if modality != IMAGE_OUTPUT_MODALITY:
        raise ValueError(
            f"vLLM-Omni worker serves text-to-image only: output_modality must be 'image', got {modality!r}"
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


@ray.remote
class OmniInferenceWorker:
    """Ray actor that hosts an in-process vLLM-Omni engine for text-to-image."""

    def __init__(self) -> None:
        self.engine: Any = None
        self.state = WorkerLifecycleState.UNINITIALIZED
        self._model_id: str | None = None
        self._replica_id: int | None = None
        self._waiting = 0
        self._limits = OmniGenerationLimits()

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
        omni_kwargs = {k: v for k, v in engine_kwargs.items() if k not in _MODEL_CONFIG_FIELDS}
        from vllm_omni import AsyncOmni

        logger.info("OmniInferenceWorker: building vLLM-Omni engine for %s", model)
        self.engine = AsyncOmni(model=model, **omni_kwargs)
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

    async def generate(self, prompt: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
        request = _validate_request(prompt, sampling_params)
        if self.engine is None or self.state != WorkerLifecycleState.READY:
            raise RuntimeError(f"OmniInferenceWorker is not ready (state {self.state.value})")
        params, downstream = self._diffusion_params(request)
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
        """``{}``: a text-to-image prompt takes no image or video."""
        return {}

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
