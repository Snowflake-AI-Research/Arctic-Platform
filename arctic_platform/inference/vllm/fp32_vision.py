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
vLLM's ``mm_encoder_attn_backend`` selects it (``TRITON_ATTN`` or ``TORCH_SDPA``); FlashAttention is refused
when the toggle is on.

Enable with the env var ``ARCTIC_FP32_VISION=1``, set before the model is constructed (for a dss sampling
job, ``vllm_config.extra_env``).
"""

from __future__ import annotations

import os

import torch
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

from arctic_platform.inference.patching import ArcticPatch

logger = init_logger(__name__)

# Backends whose vision attention takes fp32 queries, keys and values.
_FP32_BACKENDS = frozenset({"TRITON_ATTN", "TORCH_SDPA"})


def fp32_vision_enabled() -> bool:
    return os.getenv("ARCTIC_FP32_VISION", "0") == "1"


def _to_fp32(tower: torch.nn.Module) -> None:
    backend = getattr(getattr(tower, "attn_backend", None), "name", None)
    if backend is not None and backend not in _FP32_BACKENDS:
        raise RuntimeError(
            f"ARCTIC_FP32_VISION runs the vision tower in fp32, which its {backend} attention does not take; set "
            f"mm_encoder_attn_backend to one of {sorted(_FP32_BACKENDS)}"
        )
    tower._arctic_output_dtype = next(tower.parameters()).dtype
    tower.float()
    logger.info(
        "FP32 vision tower: %s cast to fp32; embeddings return as %s",
        type(tower).__name__,
        tower._arctic_output_dtype,
    )


class Qwen3VisionFp32Patch(ArcticPatch[Qwen3_VisionTransformer]):
    """Run ``Qwen3_VisionTransformer.forward`` in fp32 when ``ARCTIC_FP32_VISION`` is on."""

    _orig_forward = Qwen3_VisionTransformer.forward
    _orig_load_weights = Qwen3_VisionTransformer.load_weights

    def load_weights(self, weights):
        loaded = self._orig_load_weights(weights)
        if fp32_vision_enabled() and not hasattr(self, "_arctic_output_dtype"):
            _to_fp32(self)
        return loaded

    def forward(self, x, grid_thw, **kwargs):
        if not fp32_vision_enabled():
            return self._orig_forward(x, grid_thw, **kwargs)
        if not hasattr(self, "_arctic_output_dtype"):
            # A tower whose weights did not come through its own load_weights (a dummy-weight load).
            _to_fp32(self)
        return self._orig_forward(x, grid_thw, **kwargs).to(self._arctic_output_dtype)


_PATCHED = False


def ensure_fp32_vision_patch() -> None:
    """Install the patch; it does nothing unless ``ARCTIC_FP32_VISION=1``."""
    global _PATCHED
    if not _PATCHED:
        Qwen3VisionFp32Patch.apply_patch()
        _PATCHED = True
