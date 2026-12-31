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
"""Loader for Diffusers text-to-image and text-to-video transformers (Wan, Qwen-Image).

``model_path_or_name`` is a Diffusers pipeline checkpoint: ``model_index.json`` and one subfolder per component. The
built model is the pipeline's ``transformer/`` itself, so its parameters have the names the checkpoint, a PEFT adapter
and a Diffusers server use. The pipeline's text encoder is loaded frozen beside it, inside the model's generation
adapter (:mod:`arctic_platform.generation.adapters`) and not as a submodule, so it is neither trained, checkpointed nor
synced. The VAE is not loaded: training reads latents.

The checkpoint's family is read from its ``model_index.json`` (:func:`arctic_platform.generation.families.resolve_family`),
which refuses the pipelines and variants that cannot be trained here.

The loader is selected only by name (``ModelSpec.loader="diffusers_generator"``).
"""

from __future__ import annotations

import os
from typing import Any

import torch
from pydantic import BaseModel
from pydantic import ConfigDict

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader

DIFFUSERS_GENERATOR_LOADER = "diffusers_generator"

# ModelSpec.attn_implementation -> the Diffusers attention backend that runs the same kernel. Unset keeps Diffusers'
# default (PyTorch's scaled_dot_product_attention). FlashAttention 3 runs as the varlen backend: Diffusers wraps the
# other one (``_flash_3``) in a custom op with no backward.
ATTENTION_BACKENDS = {"sdpa": "native", "flash_attention_2": "flash", "flash_attention_3": "_flash_varlen_3"}


class DiffusersGeneratorOptions(BaseModel):
    """Validated ``loader_options`` for the diffusers_generator loader: it has none."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in ("bfloat16", "float32"):
        raise ValueError("the diffusers_generator loader supports dtype bfloat16 or float32")
    unsupported = {
        "liger": spec.patches.liger,
        "activation_offload": spec.patches.activation_offload,
        "compile": spec.patches.compile,
        "tiled_mlp": spec.patches.tiled_mlp,
        "lm_head": spec.patches.lm_head,
        "zorro_train": spec.patches.zorro_train,
    }
    rejected = sorted(name for name, value in unsupported.items() if value)
    if rejected:
        raise ValueError(
            f"the diffusers_generator loader does not support patches.{', patches.'.join(rejected)}; "
            "it applies only patches.gradient_checkpointing and patches.peft"
        )
    if spec.patches.gradient_checkpointing not in (False, True, 1):
        raise ValueError("the diffusers_generator loader checkpoints every block or none: gradient_checkpointing 1")
    if spec.attn_implementation is not None and spec.attn_implementation not in ATTENTION_BACKENDS:
        raise ValueError(
            f"the diffusers_generator loader takes attn_implementation {sorted(ATTENTION_BACKENDS)}, got "
            f"{spec.attn_implementation!r}"
        )
    if spec.parallelism.sequence_parallel != 1 or spec.parallelism.expert_parallel != 1:
        raise ValueError(
            "the diffusers_generator loader supports data parallelism only (sequence/expert parallel size must be 1)"
        )
    DiffusersGeneratorOptions.model_validate(spec.loader_options)


def _wan(path: str, family: Any, dtype: torch.dtype) -> tuple[torch.nn.Module, Any]:
    from diffusers import WanTransformer3DModel
    from transformers import UMT5EncoderModel

    from arctic_platform.generation import adapters

    transformer = WanTransformer3DModel.from_pretrained(path, subfolder="transformer", torch_dtype=dtype)
    encoder = UMT5EncoderModel.from_pretrained(path, subfolder="text_encoder", dtype=dtype)
    end = encoder.config.eos_token_id
    if isinstance(end, bool) or not isinstance(end, int):
        raise ValueError(f"the text encoder of {path!r} names no single eos_token_id (got {end!r})")
    text = adapters.FrozenTextEncoder(encoder, adapters.encode_umt5)
    return transformer, adapters.WanAdapter(family, text, end_token_id=end)


def _qwen_image(path: str, family: Any, dtype: torch.dtype) -> tuple[torch.nn.Module, Any]:
    from diffusers import QwenImageTransformer2DModel
    from transformers import AutoTokenizer
    from transformers import Qwen2_5_VLForConditionalGeneration

    from arctic_platform.generation import adapters

    transformer = QwenImageTransformer2DModel.from_pretrained(path, subfolder="transformer", torch_dtype=dtype)
    encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, subfolder="text_encoder", dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer")
    template = adapters.caption_ids(family, tokenizer, "a")[: adapters.QWEN_IMAGE_TEMPLATE_TOKENS]
    text = adapters.FrozenTextEncoder(encoder, adapters.encode_qwen_image)
    return transformer, adapters.QwenImageAdapter(family, text, template_ids=template)


@register_loader("diffusers_generator", options=DiffusersGeneratorOptions, validate_spec=_validate_spec)
def load_diffusers_generator(ctx: LoaderContext) -> LoadedModel:
    from arctic_platform.generation import families
    from arctic_platform.generation.adapters import ADAPTER_ATTRIBUTE

    _validate_spec(ctx.spec)
    # transformers otherwise swaps the text encoder's modules for kernels it downloads from the Hub as it loads them,
    # which fails on a host without Hub access.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    path = str(ctx.spec.model_path_or_name)
    family = families.resolve_family(path)
    builders = {families.WAN: _wan, families.QWEN_IMAGE: _qwen_image}
    if family.name not in builders:
        raise ValueError(f"the diffusers_generator loader does not build {family.name}; use its own loader")
    model, adapter = builders[family.name](path, family, getattr(torch, ctx.spec.dtype))
    # An ordinary attribute: model.to(), state_dict() and parameters() do not see the text encoder.
    object.__setattr__(model, ADAPTER_ATTRIBUTE, adapter)
    if ctx.spec.attn_implementation is not None:
        model.set_attention_backend(ATTENTION_BACKENDS[ctx.spec.attn_implementation])
    applied = set()
    if ctx.spec.patches.gradient_checkpointing:
        # Diffusers' own switch (non-reentrant, every block): the generic patch calls the Transformers one.
        model.enable_gradient_checkpointing()
        applied.add("gradient_checkpointing")
    model.requires_grad_(True)
    return LoadedModel(model=model, applied_patches=frozenset(applied))
