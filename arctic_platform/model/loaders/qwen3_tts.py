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
"""Loader for supervised fine-tuning of a Qwen3-TTS-12Hz checkpoint (``model_type`` ``qwen3_tts``).

The model is built from Arctic's copy of Qwen3-TTS's modeling code and wrapped in ``Qwen3TTSSFTModel``, whose forward
returns the fine-tuning loss of a ``build_sft_batch`` batch.
"""

from __future__ import annotations

import torch
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader

QWEN3_TTS_MODEL_TYPE = "qwen3_tts"


class Qwen3TTSOptions(BaseModel):
    """Validated ``loader_options`` for the qwen3_tts loader."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    sub_talker_loss_weight: float = Field(
        0.3, ge=0, allow_inf_nan=False, description="Weight of the code predictor's loss next to the talker's."
    )


def _matches(ctx: LoaderContext) -> bool:
    return ctx.hf_model_type == QWEN3_TTS_MODEL_TYPE


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in ("bfloat16", "float32"):
        raise ValueError("qwen3_tts dtype must be bfloat16 or float32")
    unsupported = (
        spec.patches.liger,
        spec.patches.peft,
        spec.patches.gradient_checkpointing,
        spec.patches.activation_offload,
        spec.patches.compile,
        spec.patches.tiled_mlp,
        spec.patches.lm_head,
        spec.patches.zorro_train,
    )
    if any(unsupported):
        raise ValueError("the qwen3_tts loader does not support generic model patches")
    if spec.parallelism.sequence_parallel != 1 or spec.parallelism.expert_parallel != 1:
        raise ValueError(
            "the qwen3_tts loader supports data parallelism only (sequence/expert parallel size must be 1)"
        )


@register_loader("qwen3_tts", matches=_matches, options=Qwen3TTSOptions, validate_spec=_validate_spec)
def load_qwen3_tts(ctx: LoaderContext) -> LoadedModel:
    from arctic_platform.model.implementations.qwen3_tts.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
    from arctic_platform.model.implementations.qwen3_tts.training import Qwen3TTSSFTModel

    options = Qwen3TTSOptions.model_validate(ctx.spec.loader_options)
    model = Qwen3TTSForConditionalGeneration.from_pretrained(
        ctx.spec.model_path_or_name,
        dtype=getattr(torch, ctx.spec.dtype),
        attn_implementation=ctx.spec.attn_implementation,
    )
    return LoadedModel(model=Qwen3TTSSFTModel(model, sub_talker_loss_weight=options.sub_talker_loss_weight))
