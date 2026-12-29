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
"""Default loader: HuggingFace ``AutoModelForCausalLM.from_pretrained``."""

from __future__ import annotations

import functools
import json
import os
from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoModelForImageTextToText

from arctic_platform.common.packing.media_spec import media_spec_for
from arctic_platform.common.text_config_overrides import apply_text_config_overrides
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader


class HuggingfaceOptions(BaseModel):
    """Validated ``loader_options`` for the huggingface loader."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    fp32_parity: bool = Field(
        True,
        description=(
            "For the dense Qwen3.5 family (transformers Qwen3_5TextModel), evaluate the residual adds, the partial"
            " rotary embedding and the GatedDeltaNet beta gate in fp32, as vLLM does. Each norm returns the residual"
            " in the dtype of the branch output, so with fp32 weights under bf16 autocast the residual stream and the"
            " final hidden state are bf16, and under full activation checkpointing every decoder layer after the first"
            " holds the residual as a second tensor at its boundary; per-layer hidden states (output_hidden_states)"
            " are not available. The residual add and the following norm are one fused fp32 operation that reads the"
            " norm's weight, so with the liger patch, of the decoder-layer and final norms, only the first layer's"
            " input norm runs Liger's RMSNorm kernel. With sequence parallelism, the beta gate of every GatedDeltaNet"
            " layer the sequence-parallel wrapper adapts follows this option, in any model. False keeps these"
            " operations stock and evaluates that beta gate in b's own dtype. Other models are unaffected. The"
            " GatedDeltaNet output norm of the Qwen3.5 and Qwen3-Next families is evaluated in fp32 and rounded once,"
            " as vLLM does, whatever this option is."
        ),
    )
    fp32_residual: bool = Field(
        False,
        description=(
            "Experimental. With fp32_parity, carry the residual stream of the dense Qwen3.5 family in fp32 between"
            " decoder layers, from the embeddings on, instead of rounding it to the dtype of the branch output after"
            " each fused add; the final norm still returns the hidden state in that dtype. Under full activation"
            " checkpointing the residual every decoder layer after the first holds at its boundary is then fp32"
            " (4 bytes per hidden value instead of 2 for a bf16 model). Requires fp32_parity; other models are"
            " unaffected."
        ),
    )

    vllm_aligned: bool = Field(
        False,
        description=(
            "Experimental. For the dense Qwen2 and Qwen3 families, replace the training forward with one that calls"
            " the kernels a batch-invariant vLLM sampler runs (the engine arctic_platform.common.vllm_aligned_sampler"
            " sets up, KV-cache page size 16, the trainer's vLLM version), so the trainer's logprobs equal the"
            " sampler's bitwise at the same weights. The backward is the ordinary math and is not bitwise."
            " patches.lm_head.fp32 computes fp32 logits as a batch-invariant sampler with vllm_config.fp32_lm_head"
            " does, and takes their gradient in fp32. The dense Qwen3.5 family (GatedDeltaNet hybrids) is covered too"
            " (see arctic_platform.model.implementations.vllm_aligned.qwen3_5), and Nemotron-H at TP 1 (Mamba-2/MoE"
            " hybrids, see arctic_platform.model.implementations.vllm_aligned.nemotron_h). A LoRA adapter"
            " (patches.peft) is covered on the Qwen2, Qwen3 and Qwen3.5 families with a sampler at TP 1, and on the"
            " Qwen MoE and Nemotron-H models outside the router, the routed experts included (target_parameters), as"
            " vLLM serves the synced adapter (see arctic_platform.model.implementations.vllm_aligned.lora). Requires"
            " patches.lm_head.token_chunk_size,"
            " which bounds the LM-head rows held at once, and rejects the other kernel patches and sequence"
            " parallelism."
        ),
    )

    vllm_aligned_tensor_parallel: int = Field(
        1,
        ge=1,
        description=(
            "Experimental. The sampler's tensor-parallel size for vllm_aligned: the row-parallel projections add"
            " per-rank partials in fp32 in rank order, as vLLM's batch-invariant custom all-reduce does."
        ),
    )

    vllm_aligned_prefill_chunk: int = Field(
        0,
        ge=0,
        description=(
            "Experimental. The sampler's ARCTIC_PREFILL_CHUNK_ALIGN for vllm_aligned: prompts are prefilled that"
            " many tokens at a time from the sequence start, as that sampler's chunked prefill cuts them. 0 means"
            " each prompt is prefilled in one step."
        ),
    )

    @model_validator(mode="after")
    def _tensor_parallel_needs_vllm_aligned(self) -> HuggingfaceOptions:
        if self.vllm_aligned_tensor_parallel != 1 and not self.vllm_aligned:
            raise ValueError("vllm_aligned_tensor_parallel requires vllm_aligned")
        if self.vllm_aligned_prefill_chunk and not self.vllm_aligned:
            raise ValueError("vllm_aligned_prefill_chunk requires vllm_aligned")
        return self

    @model_validator(mode="after")
    def _fp32_residual_needs_fp32_parity(self) -> HuggingfaceOptions:
        if self.fp32_residual and not self.fp32_parity:
            raise ValueError("fp32_residual requires fp32_parity: only the fp32 parity forward carries the residual")
        return self


def _check_vllm_aligned_spec(ctx: LoaderContext) -> tuple[str, int, bool]:
    """Fail before the weights load when a job asks for the vLLM-aligned forward with something it cannot honour.

    Returns the aligned model family, ``"qwen3"``, ``"qwen3_5"`` or ``"nemotron_h"``, the LM-head token chunk size,
    and whether the LM head computes fp32 logits (``patches.lm_head.fp32``; the sampler then needs ``fp32_lm_head``).
    """
    from arctic_platform.model.implementations.vllm_aligned import nemotron_h
    from arctic_platform.model.implementations.vllm_aligned import qwen3
    from arctic_platform.model.implementations.vllm_aligned import qwen3_5

    spec = ctx.spec
    if ctx.hf_config is None:
        raise ValueError("vllm_aligned needs a model with a Hugging Face config")
    text_config = ctx.hf_config.get_text_config() if hasattr(ctx.hf_config, "get_text_config") else ctx.hf_config
    if getattr(text_config, "model_type", None) in qwen3_5.SUPPORTED_MODEL_TYPES:
        family = "qwen3_5"
        qwen3_5.check_supported_config(text_config)
    elif getattr(text_config, "model_type", None) in nemotron_h.SUPPORTED_MODEL_TYPES:
        family = "nemotron_h"
        nemotron_h.check_supported_config(text_config)
    else:
        family = "qwen3"
        qwen3.check_supported_config(text_config)
    if spec.dtype != "bfloat16":
        raise ValueError(f"vllm_aligned requires dtype bfloat16, the sampler's, got {spec.dtype!r}")
    if spec.parallelism.sequence_parallel != 1 and family != "qwen3_5":
        raise ValueError("vllm_aligned supports sequence parallelism for the Qwen3.5 family only")
    patches = spec.patches
    unsupported = {
        "liger": patches.liger,
        "activation_offload": patches.activation_offload,
        "compile": patches.compile,
        "tiled_mlp": patches.tiled_mlp,
        "zorro_train": patches.zorro_train,
    }
    requested = sorted(name for name, value in unsupported.items() if value)
    if requested:
        raise ValueError(f"vllm_aligned replaces the forward those patches change; remove {', '.join(requested)}")
    if patches.peft:
        from arctic_platform.model.implementations.vllm_aligned import lora

        targets = {
            "qwen2": lora.DENSE_TARGETS,
            "qwen3": lora.DENSE_TARGETS,
            "qwen3_moe": lora.QWEN3_MOE_TARGETS,
            "qwen3_5_text": lora.QWEN3_5_TARGETS,
            "qwen3_5_moe_text": lora.QWEN3_5_TARGETS,
            "nemotron_h": lora.NEMOTRON_H_TARGETS,
        }
        model_type = getattr(text_config, "model_type", None)
        if model_type not in targets:
            raise ValueError("vllm_aligned supports LoRA on the Qwen3, Qwen3.5, Qwen MoE and Nemotron-H families only")
        tensor_parallel = HuggingfaceOptions.model_validate(spec.loader_options).vllm_aligned_tensor_parallel
        if tensor_parallel != 1:
            raise ValueError("vllm_aligned supports LoRA with a sampler at tensor parallelism 1 only")
        expert_parameters = {
            "qwen3_moe": lora.QWEN_MOE_EXPERT_PARAMETERS,
            "qwen3_5_moe_text": lora.QWEN_MOE_EXPERT_PARAMETERS,
            "nemotron_h": lora.NEMOTRON_H_EXPERT_PARAMETERS,
        }.get(model_type)
        lora.check_peft_config(
            patches.peft,
            targets[model_type],
            all_linear=expert_parameters is None,
            expert_parameters=expert_parameters,
        )
    if patches.lm_head is None or patches.lm_head.token_chunk_size is None:
        raise ValueError(
            "vllm_aligned computes logprobs inside the model and needs patches.lm_head.token_chunk_size, which also"
            " makes the trainer ask the model for logprobs"
        )
    return family, patches.lm_head.token_chunk_size, bool(patches.lm_head.fp32)


def _is_local_qwen3_5_dense(model_path_or_name: str) -> bool:
    """Whether ``model_path_or_name`` is a local checkpoint of the dense Qwen3.5 family, judged by its config.json.

    Reads only a local file, so a hub name is never fetched here; the patch checks again after loading either way.
    """
    from arctic_platform.model.implementations.gpu.qwen3_5_dense_parity import QWEN3_5_DENSE_MODEL_TYPES

    config_path = os.path.join(model_path_or_name, "config.json")
    if not os.path.isfile(config_path):
        return False
    with open(config_path) as config_file:
        config = json.load(config_file)
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    return (
        config.get("model_type") in QWEN3_5_DENSE_MODEL_TYPES
        or text_config.get("model_type") in QWEN3_5_DENSE_MODEL_TYPES
    )


def _hf_model_type_for_load(ctx: LoaderContext, config=None) -> str:
    """Resolve ``model_type`` before ``from_pretrained`` without fetching non-checkpoint test stubs."""
    if config is not None:
        return str(getattr(config, "model_type", "") or "")
    path = str(ctx.spec.model_path_or_name)
    config_path = os.path.join(path, "config.json")
    if os.path.isfile(config_path):
        with open(config_path) as config_file:
            return str(json.load(config_file).get("model_type") or "")
    if "/" not in path:
        return ""
    return ctx.hf_model_type


def _reject_gemma3_flash_media(_module, args, kwargs) -> None:
    for name, position in (("pixel_values", 1), ("token_type_ids", 5), ("mm_encoder_outputs", 9)):
        if kwargs.get(name) is not None or (len(args) > position and args[position] is not None):
            raise ValueError(
                "Gemma3 Flash Attention is supported for text-only training; "
                "use attn_implementation='sdpa' for image inputs or token_type_ids"
            )


@functools.lru_cache(maxsize=1)
def _get_qwen3_5_vlm_model_class():
    """Stock ``Qwen3_5Model`` mixed with ``DummyVisionForwardMixin`` for ZeRO media-job lockstep."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin

    class Qwen3_5VLMModel(DummyVisionForwardMixin, Qwen3_5Model):
        def dummy_vision_input(self) -> dict[str, Any]:
            """The vision tower's smallest valid input: one frame of one spatial-merge window of patches."""
            vision: Any = self.config.vision_config
            merge = vision.spatial_merge_size
            patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
            reference = next(self.visual.parameters())
            pixel_values = torch.zeros(merge * merge, patch_dim, device=reference.device, dtype=reference.dtype)
            grid_thw = torch.tensor([[1, merge, merge]], device=reference.device)
            return {
                "hidden_states": pixel_values,
                "grid_thw": grid_thw,
                "return_dict": True,
            }

    return Qwen3_5VLMModel


def _attach_vlm_media_support(model) -> None:
    """Attach media runtime hooks (varlen boundary stripping, dummy vision forward) to a loaded HF VLM."""
    from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin
    from arctic_platform.model.implementations.moe.vlm import get_vision_encoder
    from arctic_platform.model.implementations.moe.vlm import keep_attention_local_in
    from arctic_platform.model.implementations.moe.vlm import keep_text_varlen_kwargs_out_of

    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None) or ""
    if media_spec_for(model_type) is None:
        return

    vision = get_vision_encoder(model)
    if vision is not None:
        keep_text_varlen_kwargs_out_of(vision)
        keep_attention_local_in(vision)

    if model_type == "qwen3_5":
        inner = getattr(model, "model", None)
        if inner is not None and vision is not None and not isinstance(inner, DummyVisionForwardMixin):
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

            if type(inner) is Qwen3_5Model:
                inner.__class__ = _get_qwen3_5_vlm_model_class()
        get_text_config = getattr(config, "get_text_config", None)
        text_config = get_text_config() if callable(get_text_config) else config
        if "linear_attention" in (getattr(text_config, "layer_types", None) or ()):
            # GatedDeltaNet isolates packed rows via cu_seq_lens_q / seq_idx; vision stays shielded above.
            model._takes_packed_row_boundaries = True


def apply_loader_numerics(model, options: HuggingfaceOptions, *, sequence_parallel: bool) -> None:
    """Apply this loader's numerical patches to an already loaded stock Transformers model.

    GatedDeltaNet output norms always round once. ``fp32_parity`` additionally enables the dense Qwen3.5 fp32
    operations, with optional fp32 residuals. Call before installing sequence-parallel wrappers; this helper
    does not configure process groups or replace the Qwen3 loss function.
    """
    from arctic_platform.model.implementations.gpu.vllm_rounding import round_gated_norms_once

    round_gated_norms_once(model)
    if options.fp32_parity:
        from arctic_platform.model.implementations.gpu.qwen3_5_dense_parity import apply_fp32_parity

        apply_fp32_parity(model, sequence_parallel=sequence_parallel, fp32_residual=options.fp32_residual)


@register_loader("huggingface", default=True, options=HuggingfaceOptions)
def load_huggingface(ctx: LoaderContext) -> LoadedModel:
    parallelism = ctx.spec.parallelism
    if parallelism.expert_parallel != 1:
        raise ValueError(
            "huggingface loader does not support expert parallelism "
            f"(got expert_parallel={parallelism.expert_parallel})"
        )
    groups = ctx.parallel_groups or {}
    if parallelism.sequence_parallel > 1 and groups.get("sp_group") is None:
        raise ValueError("huggingface sequence parallelism requires parallel_groups['sp_group']")

    kwargs = {}
    if len(ctx.spec.text_config_overrides) > 0:
        config = AutoConfig.from_pretrained(ctx.spec.model_path_or_name)
        apply_text_config_overrides(config, ctx.spec.text_config_overrides)
        kwargs["config"] = config

    options = HuggingfaceOptions.model_validate(ctx.spec.loader_options)
    vllm_aligned = _check_vllm_aligned_spec(ctx) if options.vllm_aligned else None
    if options.fp32_parity and _is_local_qwen3_5_dense(str(ctx.spec.model_path_or_name)):
        from arctic_platform.model.implementations.gpu.qwen3_5_dense_parity import check_stock_classes

        # Fail before the weights load when the installed transformers is not the one the patch is verified for.
        check_stock_classes()
    model_type = _hf_model_type_for_load(ctx, kwargs.get("config"))
    # The vLLM-aligned forwards reproduce the text model, so a multimodal checkpoint trains as its text model there.
    multimodal = model_type and media_spec_for(model_type) is not None and vllm_aligned is None
    model_cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    attn_implementation: str | dict[str, str] | None = ctx.spec.attn_implementation
    gemma3_text_flash = model_type == "gemma3" and attn_implementation in (
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
    )
    if gemma3_text_flash:
        # Flash Attention cannot preserve Gemma3's bidirectional image mask.
        assert isinstance(attn_implementation, str)
        attn_implementation = {"": "sdpa", "text_config": attn_implementation, "vision_config": "sdpa"}
    model = model_cls.from_pretrained(
        ctx.spec.model_path_or_name,
        attn_implementation=attn_implementation,
        dtype=ctx.spec.dtype,
        **kwargs,
    )
    if gemma3_text_flash:
        model.model.register_forward_pre_hook(_reject_gemma3_flash_media, with_kwargs=True)
    _attach_vlm_media_support(model)
    if model.config.model_type == "qwen3":
        from transformers.loss.loss_utils import ForCausalLMLoss

        from arctic_platform.common.chunked_cross_entropy import chunked_causal_lm_loss

        if model.loss_function is ForCausalLMLoss:
            model.loss_function = chunked_causal_lm_loss
    apply_loader_numerics(model, options, sequence_parallel=parallelism.sequence_parallel > 1)
    if parallelism.sequence_parallel > 1:
        from arctic_platform.model.implementations.gpu.sp.transformers import (
            configure_transformers_sequence_parallel_model,
        )

        configure_transformers_sequence_parallel_model(model, groups["sp_group"], fp32_beta=options.fp32_parity)
    else:
        from arctic_platform.model.implementations.gpu.sp.gated_delta_net import (
            apply_gated_delta_net_prefix_continuation,
        )

        apply_gated_delta_net_prefix_continuation(model)
    if vllm_aligned is not None:
        from arctic_platform.model.implementations.vllm_aligned import ops

        # The matching sampler's linears run on cuBLASLt (arctic_platform.common.vllm_aligned_sampler); "0" keeps
        # vLLM's Triton matmul, for a sampler set up by hand without ARCTIC_VLLM_CUBLASLT_LINEAR.
        os.environ.setdefault(ops.CUBLASLT_ENV, "1")
        family, token_chunk_size, lm_head_fp32 = vllm_aligned
        if family == "nemotron_h":
            from arctic_platform.model.implementations.vllm_aligned.nemotron_h import apply_vllm_aligned_nemotron_h

            if options.vllm_aligned_prefill_chunk:
                raise ValueError("vllm_aligned_prefill_chunk is not covered for Nemotron-H")
            apply_vllm_aligned_nemotron_h(
                model,
                token_chunk_size=token_chunk_size,
                lm_head_fp32=lm_head_fp32,
                tensor_parallel=options.vllm_aligned_tensor_parallel,
            )
        elif family == "qwen3_5":
            from arctic_platform.model.implementations.vllm_aligned.qwen3_5 import apply_vllm_aligned_qwen3_5

            apply_vllm_aligned_qwen3_5(
                model,
                token_chunk_size=token_chunk_size,
                lm_head_fp32=lm_head_fp32,
                tensor_parallel=options.vllm_aligned_tensor_parallel,
                prefill_chunk=options.vllm_aligned_prefill_chunk,
                sp_group=groups.get("sp_group") if parallelism.sequence_parallel > 1 else None,
            )
        else:
            from arctic_platform.model.implementations.vllm_aligned.qwen3 import apply_vllm_aligned

            apply_vllm_aligned(
                model,
                token_chunk_size=token_chunk_size,
                lm_head_fp32=lm_head_fp32,
                tensor_parallel=options.vllm_aligned_tensor_parallel,
            )
        # The aligned forward computes logprobs itself; the chunked LM-head patch would wrap it with its own head.
        return LoadedModel(model=model, applied_patches=frozenset({"lm_head"}))
    return LoadedModel(model=model)
