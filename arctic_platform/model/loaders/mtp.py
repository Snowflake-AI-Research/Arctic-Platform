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
"""Loader for online MTP training: a frozen target plus a trainable multi-token-prediction head.

``model_path_or_name`` is the *target* checkpoint, loaded frozen with its own embedding and LM head. The head starts from
the checkpoint's native ``mtp.*`` tensors (``init="native"``, read from ``loader_options.init_from`` or, by default, the
target itself) or at random. A checkpoint exported by a fine-tuning job has no ``mtp.*`` tensors, so for a fine-tuned
target point ``init_from`` at the base model it came from.
"""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from transformers import AutoModelForCausalLM

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader


class MTPOptions(BaseModel):
    """Validated ``loader_options`` for the mtp loader."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    init: Literal["native", "random"] = Field(
        "native", description="Start the head from the checkpoint's native mtp.* tensors, or at random."
    )
    init_from: str | None = Field(
        None,
        description=(
            "Directory or Hugging Face repo id holding the mtp.* tensors to start from (a base model, or a previous "
            "MTP export). Defaults to the target checkpoint itself."
        ),
    )
    objective_chunk_tokens: int = Field(
        4096, gt=0, description="Supervised positions per vocabulary-projection chunk (bounds memory)."
    )
    seed: int = Field(0, description="Seed for a random head initialization.")


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in ("bfloat16", "float32", "float16"):
        raise ValueError("mtp dtype must be bfloat16, float16 or float32")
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
        raise ValueError("the mtp loader does not support generic model patches; use loader_options instead")
    if spec.parallelism.sequence_parallel != 1 or spec.parallelism.expert_parallel != 1:
        raise ValueError("the mtp loader supports data parallelism only (sequence/expert parallel size must be 1)")


@register_loader("mtp", options=MTPOptions, validate_spec=_validate_spec)
def load_mtp(ctx: LoaderContext) -> LoadedModel:
    from arctic_platform.model.implementations.mtp.online import build_online_model

    options = MTPOptions.model_validate(ctx.spec.loader_options)
    dtype = getattr(torch, ctx.spec.dtype)
    target = AutoModelForCausalLM.from_pretrained(
        ctx.spec.model_path_or_name,
        dtype=dtype,
        attn_implementation=ctx.spec.attn_implementation,
    )
    model = build_online_model(
        target,
        ctx.spec.model_path_or_name,
        dtype=dtype,
        attn_implementation=ctx.spec.attn_implementation or "sdpa",
        init=options.init,
        init_from=options.init_from,
        objective_chunk_tokens=options.objective_chunk_tokens,
        seed=options.seed,
    )
    return LoadedModel(model=model)
