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

"""FP32 vision tower: run the Qwen3-VL family's vision encoder in fp32, returning the model's dtype.

The trainer and the sampler run the same vision tower through different bf16 attention kernels, and their
rounding differs: on Qwen3.8-Flash-Next video the two bf16 towers disagree by ~6.6% of the embedding scale
(worst token cosine 0.955), while in fp32 they agree to cosine 0.9998. With the trainer's ``fp32_vision``
loader option, this is the sampler half that brings both towers to the same numbers.

The weights are cast to fp32 in place once they are loaded (a bf16 checkpoint casts exactly), so the tower's
own input norm and position embeddings run in fp32 too, and the embeddings are cast back to the dtype the
tower was loaded in, which is what the language model takes. The tower's attention backend has to take fp32:
set vLLM's ``mm_encoder_attn_backend`` to ``TORCH_SDPA`` (recommended: true fp32, as the trainer's fp32 tower
runs). ``TRITON_ATTN`` is accepted but is not fp32 on CUDA: its ``tl.dot`` has no ``input_precision`` and runs
TF32 unless ``TRITON_F32_DEFAULT=ieee``. vLLM's CUDA default, FlashAttention, is refused when the toggle is on.
A one-time warning says when the tower is not true fp32: under ``TRITON_ATTN``, or when
``VLLM_FLOAT32_MATMUL_PRECISION`` is not ``highest`` (the worker then lets every fp32 matmul run in TF32).

Refused by name, before any cast: a quantized vision tower (a vision linear whose ``quant_method`` is not the
unquantized one, or a parameter that is not bf16, fp16 or fp32: ``.float()`` would widen float8 weights and
scales as values), and encoder CUDA graphs (``cudagraph_mm_encoder``: their pixel capture buffer is in the
runner's dtype, bf16, so the captured tower would not see fp32 pixels).

The vision rotary cache is rebuilt in fp32 on a private copy: vLLM computes it in fp32 but stores it in the
default dtype the model was built in (bf16), and ``get_rope`` can hand the same instance to other modules, so the
cast alone would only widen already-rounded cos/sin, or widen a cache the language model shares. The data-parallel
vision encoder (``mm_encoder_tp_mode="data"``) is refused: its ranks without media all-gather placeholders typed
like the tower's weights (fp32 here), while ranks with media return the loaded dtype.

Enable with the env var ``ARCTIC_FP32_VISION=1``, set before the model is constructed (for a dss sampling
job, ``vllm_config.extra_env``).
"""

from __future__ import annotations

import copy
import os

import torch
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import parallel_state
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

from arctic_platform.inference.patching import ArcticPatch

logger = init_logger(__name__)

# Backends whose vision attention takes fp32 queries, keys and values.
_FP32_BACKENDS = frozenset({"TRITON_ATTN", "TORCH_SDPA"})


def fp32_vision_enabled() -> bool:
    return os.getenv("ARCTIC_FP32_VISION", "0") == "1"


def _tensor_parallel_world_size() -> int:
    try:
        return parallel_state.get_tensor_model_parallel_world_size()
    except AssertionError:  # no tensor-parallel group (a single process outside an engine)
        return 1


def _rebuild_rotary_fp32(tower: torch.nn.Module) -> None:
    rotary = getattr(tower, "rotary_pos_emb", None)
    cache = getattr(rotary, "cos_sin_cache", None)
    if cache is None:
        return
    # A private copy, so the fp32 cache never reaches a module that shares the get_rope instance.
    rotary = copy.deepcopy(rotary)
    rotary.dtype = torch.float32
    rotary.cos_sin_cache = rotary._compute_cos_sin_cache().to(device=cache.device, dtype=torch.float32)
    tower.rotary_pos_emb = rotary


def tower_is_fp32(tower: torch.nn.Module) -> bool:
    """Every parameter of *tower* is fp32 (decided on the parameters, not on a marker: a layerwise weight reload
    rebuilds parameters in the loaded dtype)."""
    return all(parameter.dtype == torch.float32 for parameter in tower.parameters())


_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_WARNED_NOT_TRUE_FP32 = False


def _refuse_quantized_tower(tower: torch.nn.Module) -> None:
    for name, module in tower.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None and type(quant_method).__name__ != "UnquantizedLinearMethod":
            raise RuntimeError(
                f"ARCTIC_FP32_VISION cannot run a quantized vision tower in fp32: {name or type(module).__name__} "
                f"uses {type(quant_method).__name__}"
            )
    for name, parameter in tower.named_parameters():
        if parameter.dtype not in _FLOAT_DTYPES:
            raise RuntimeError(
                f"ARCTIC_FP32_VISION cannot run a quantized vision tower in fp32: {name} is {parameter.dtype}, not "
                f"bf16, fp16 or fp32"
            )


def _encoder_cudagraphs_on() -> bool:
    vllm_config = get_current_vllm_config_or_none()  # None for a tower built outside an engine
    compilation_config = getattr(vllm_config, "compilation_config", None)
    return bool(getattr(compilation_config, "cudagraph_mm_encoder", False))


def _warn_once_when_not_true_fp32(backend: str | None) -> None:
    global _WARNED_NOT_TRUE_FP32
    reasons = []
    if backend == "TRITON_ATTN":
        reasons.append("its TRITON_ATTN attention runs tl.dot in TF32 unless TRITON_F32_DEFAULT=ieee")
    precision = envs.VLLM_FLOAT32_MATMUL_PRECISION
    if precision != "highest":
        reasons.append(f"VLLM_FLOAT32_MATMUL_PRECISION={precision} lets its fp32 matmuls run in TF32")
    if reasons and not _WARNED_NOT_TRUE_FP32:
        _WARNED_NOT_TRUE_FP32 = True
        logger.warning("ARCTIC_FP32_VISION: the vision tower is not true fp32: %s", "; ".join(reasons))


def sampler_matmul_precision(backend: str | None) -> dict[str, str]:
    """What the fp32 sampler tower runs its matmuls in: the worker's fp32 matmul precision and its attention."""
    return {
        "float32_matmul_precision": envs.VLLM_FLOAT32_MATMUL_PRECISION,
        "attention": "tf32" if backend == "TRITON_ATTN" else "fp32",
    }


def cast_vision_tower_to_fp32(tower: torch.nn.Module) -> None:
    _refuse_quantized_tower(tower)
    if _encoder_cudagraphs_on():
        raise RuntimeError(
            "ARCTIC_FP32_VISION does not support encoder CUDA graphs (cudagraph_mm_encoder=True): their pixel "
            "capture buffer is in the runner's dtype, so the captured tower would not run on fp32 pixels; turn "
            "cudagraph_mm_encoder off"
        )
    backend = getattr(getattr(tower, "attn_backend", None), "name", None)
    if backend is not None and backend not in _FP32_BACKENDS:
        raise RuntimeError(
            f"ARCTIC_FP32_VISION runs the vision tower in fp32, which its {backend} attention does not take; set "
            f"mm_encoder_attn_backend to one of {sorted(_FP32_BACKENDS)}"
        )
    if getattr(tower, "tp_size", 1) == 1 and _tensor_parallel_world_size() > 1:
        raise RuntimeError(
            "ARCTIC_FP32_VISION does not support the data-parallel vision encoder (mm_encoder_tp_mode='data'): its"
            " ranks without media would all-gather fp32 placeholders with the other ranks' bf16 embeddings; use"
            " mm_encoder_tp_mode='weights'"
        )
    if not hasattr(tower, "_arctic_output_dtype"):  # the dtype the tower was loaded in, kept across re-casts
        tower._arctic_output_dtype = next(tower.parameters()).dtype
    _warn_once_when_not_true_fp32(backend)
    _rebuild_rotary_fp32(tower)
    tower.float()
    logger.info(
        "FP32 vision tower: %s cast to fp32 (rotary cache rebuilt in fp32); embeddings return as %s",
        type(tower).__name__,
        tower._arctic_output_dtype,
    )


class Qwen3VisionFp32Patch(ArcticPatch[Qwen3_VisionTransformer]):
    """Run ``Qwen3_VisionTransformer.forward`` in fp32 (installed only when ``ARCTIC_FP32_VISION`` is on)."""

    _orig_forward = Qwen3_VisionTransformer.forward
    _orig_load_weights = Qwen3_VisionTransformer.load_weights

    def load_weights(self, weights):
        loaded = self._orig_load_weights(weights)
        if not tower_is_fp32(self):
            cast_vision_tower_to_fp32(self)
        return loaded

    def forward(self, x, grid_thw, **kwargs):
        if not tower_is_fp32(self):
            # A tower whose weights did not come through its own load_weights (a dummy-weight load), or whose
            # parameters a weight reload rebuilt in the loaded dtype after the first cast.
            cast_vision_tower_to_fp32(self)
        return self._orig_forward(x, grid_thw, **kwargs).to(self._arctic_output_dtype)


_PATCHED = False


def ensure_fp32_vision_patch() -> None:
    """Install the patch when ``ARCTIC_FP32_VISION=1``; without it the tower's methods stay vLLM's."""
    global _PATCHED
    if not _PATCHED and fp32_vision_enabled():
        Qwen3VisionFp32Patch.apply_patch()
        _PATCHED = True
