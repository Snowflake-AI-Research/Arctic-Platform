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

"""Give the Nemotron Omni checkpoints vLLM's Nemotron VL config hooks.

vLLM 0.33 serves ``NemotronH_Omni_Reasoning_V3`` (Nemotron 3.5 Super VL) and the two other
``*_Omni_Reasoning_V3`` names with ``NemotronH_Nano_VL_V2``, but keys its per-model config hooks by
the checkpoint's own architecture name, and lists only ``NemotronH_Nano_VL_V2``. So for these models:

- the Mamba SSM cache stays in the model dtype instead of the ``float32`` that the checkpoint's
  ``text_config.mamba_ssm_cache_dtype`` asks for;
- video frames are resized to ``force_image_size`` squares. Super VL keeps its video sizing
  (``video_target_num_patches``, ``video_maintain_aspect_ratio``) in the image processor config, which
  vLLM reads only from ``vision_config``. A 1920x1080 clip becomes 512x512 frames (256 tokens per
  tubelet) where transformers' processor makes 672x384 (252), so a client-preprocessed video does not
  fit the sampler's prompt.

Remove once the vLLM pin includes https://github.com/vllm-project/vllm/pull/63218 and
https://github.com/vllm-project/vllm/pull/68776.
"""

from __future__ import annotations

from typing import Any

OMNI_ARCHITECTURES = (
    "NemotronH_Nano_Omni_Reasoning_V3",
    "NemotronH_Super_Omni_Reasoning_V3",
    "NemotronH_Omni_Reasoning_V3",
)
VIDEO_SIZING_KEYS = ("video_target_num_patches", "video_maintain_aspect_ratio")


def copy_video_sizing(vision_config: Any, image_processor_config: dict[str, Any]) -> None:
    """Take the image processor's video sizing when ``vision_config`` sets no video frame size."""
    if (
        getattr(vision_config, "video_target_num_patches", None) is not None
        or getattr(vision_config, "video_target_img_size", None) is not None
    ):
        return
    for key in VIDEO_SIZING_KEYS:
        value = image_processor_config.get(key)
        if value is not None:
            setattr(vision_config, key, value)


_PATCHED = False


def ensure_nemotron_omni_config() -> None:
    global _PATCHED
    if _PATCHED:
        return
    from vllm.model_executor.models import config as model_configs

    base = model_configs.NemotronHNanoVLV2Config

    class NemotronOmniConfig(base):
        @staticmethod
        def verify_and_update_model_config(model_config: Any) -> None:
            base.verify_and_update_model_config(model_config)
            copy_video_sizing(model_config.hf_config.vision_config, model_config.hf_image_processor_config or {})

    for architecture in OMNI_ARCHITECTURES:
        model_configs.MODELS_CONFIG_MAP.setdefault(architecture, NemotronOmniConfig)
    _PATCHED = True
