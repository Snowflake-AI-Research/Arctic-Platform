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
    untie_word_embeddings: bool = Field(
        False,
        description=(
            "Clone tied input embeddings into an independent lm_head.weight parameter after loading and set"
            " tie_word_embeddings=False on the model config (and composite text_config when present), so the LM head"
            " trains independently and saved checkpoints persist it as a separate tensor. Idempotent on checkpoints"
            " whose embeddings are already untied."
        ),
    )

    @model_validator(mode="after")
    def _fp32_residual_needs_fp32_parity(self) -> HuggingfaceOptions:
        if self.fp32_residual and not self.fp32_parity:
            raise ValueError("fp32_residual requires fp32_parity: only the fp32 parity forward carries the residual")
        return self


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


def untie_word_embeddings(model: Any) -> bool:
    """Break input/output embedding weight sharing on a loaded HuggingFace model.

    When input and output embeddings share storage, clones the input embedding weight into an independent
    ``nn.Parameter`` on the output embedding module so ``lm_head.weight`` trains independently. Always sets
    ``tie_word_embeddings = False`` on the model config (and composite ``text_config`` when present) so later
    ``tie_weights()`` calls do not re-tie them and saved checkpoints persist both tensors.

    Returns ``True`` if tied weights were cloned into an independent parameter, or ``False`` if they were already
    separate (idempotent on already-untied checkpoints).
    """
    import torch.nn as nn

    get_in = getattr(model, "get_input_embeddings", None)
    get_out = getattr(model, "get_output_embeddings", None)
    in_emb = get_in() if callable(get_in) else None
    out_emb = get_out() if callable(get_out) else None
    in_weight = getattr(in_emb, "weight", None)
    out_weight = getattr(out_emb, "weight", None)
    if (
        in_emb is None
        or out_emb is None
        or not isinstance(in_weight, nn.Parameter)
        or not isinstance(out_weight, nn.Parameter)
    ):
        raise ValueError("untie_word_embeddings requires a model with nn.Parameter input and output embedding weights")

    tied = out_weight is in_weight or (
        out_weight.data_ptr() != 0
        and out_weight.data_ptr() == in_weight.data_ptr()
        and out_weight.shape == in_weight.shape
    )
    if tied:
        out_emb.weight = nn.Parameter(in_weight.detach().clone(), requires_grad=in_weight.requires_grad)

    config = getattr(model, "config", None)
    if config is not None:
        if hasattr(config, "tie_word_embeddings"):
            config.tie_word_embeddings = False
        get_text_config = getattr(config, "get_text_config", None)
        text_config = get_text_config() if callable(get_text_config) else getattr(config, "text_config", None)
        if text_config is not None and text_config is not config and hasattr(text_config, "tie_word_embeddings"):
            text_config.tie_word_embeddings = False

    return tied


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

    options = HuggingfaceOptions.model_validate(ctx.spec.loader_options)
    if options.untie_word_embeddings and "tie_word_embeddings" in ctx.spec.text_config_overrides:
        raise ValueError("untie_word_embeddings cannot be combined with text_config_overrides['tie_word_embeddings']")

    kwargs = {}
    if len(ctx.spec.text_config_overrides) > 0:
        config = AutoConfig.from_pretrained(ctx.spec.model_path_or_name)
        apply_text_config_overrides(config, ctx.spec.text_config_overrides)
        kwargs["config"] = config

    if options.fp32_parity and _is_local_qwen3_5_dense(str(ctx.spec.model_path_or_name)):
        from arctic_platform.model.implementations.gpu.qwen3_5_dense_parity import check_stock_classes

        # Fail before the weights load when the installed transformers is not the one the patch is verified for.
        check_stock_classes()
    model_type = _hf_model_type_for_load(ctx, kwargs.get("config"))
    model_cls = (
        AutoModelForImageTextToText if model_type and media_spec_for(model_type) is not None else AutoModelForCausalLM
    )
    model = model_cls.from_pretrained(
        ctx.spec.model_path_or_name,
        attn_implementation=ctx.spec.attn_implementation,
        dtype=ctx.spec.dtype,
        **kwargs,
    )
    if options.untie_word_embeddings:
        untie_word_embeddings(model)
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
    return LoadedModel(model=model)
