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
"""Loaders for GLM-5.3-Flash and Qwen3.8-Flash-Next.

These families use the shared DeepSpeed MoE lifecycle with their own adapters.
Qwen3.8 expert parallel must divide 512, and its weight sync stays on the
Hugging Face iterator.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import Field
from pydantic import field_validator

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.implementations.glm53 import GLM53_ATTN_BACKEND
from arctic_platform.model.implementations.glm53 import SPARSE_MLA_BACKENDS
from arctic_platform.model.implementations.qwen38 import QWEN38_ATTN_BACKEND
from arctic_platform.model.implementations.qwen38 import QWEN38_NUM_EXPERTS
from arctic_platform.model.implementations.qwen38.configuration_qwen4_moe import register_qwen4_moe_config
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader
from arctic_platform.model.loaders.generic_moe import GenericMoeOptions
from arctic_platform.model.loaders.qwen3_5_moe import Qwen3_5MoeOptions

register_qwen4_moe_config()

VLLM_ALIGNED_ENV_PREFIX = "ARCTIC_VLLM_ALIGNED_"


class FlashMoeOptions(GenericMoeOptions):
    """Validated ``loader_options`` for GLM-5.3-Flash and Qwen3.8-Flash-Next."""

    fp32_parity: bool = Field(
        True,
        description=(
            "Round once where vLLM does: GLM-5.3-Flash's RMSNorms multiply the weight in fp32 before rounding, and "
            "Qwen3.8-Flash-Next's QSA rotary embedding, softmax probabilities, P·V product, output gate and "
            "hyper-connection mix and injection run in fp32. False keeps the transformers order, which rounds each of "
            "them to the input dtype."
        ),
    )
    fp32_routed_weighting: bool = Field(
        False,
        description=(
            "BF16 experts multiply the down projection's fp32 accumulator by the routing weight and round once, as "
            "vLLM's Triton fused MoE kernel does, instead of rounding the expert output and then weighting it. It "
            "runs one fp32-output GEMM per local expert in place of the grouped GEMM: on H200 the routed experts' "
            "forward plus backward takes 16-19% longer. FP8 experts reject it."
        ),
    )


class Glm5NextOptions(FlashMoeOptions):
    """Validated ``loader_options`` for GLM-5.3-Flash."""

    vllm_aligned: bool = Field(
        False,
        description=(
            "Experimental, GLM-5.3-Flash only. Compute dss_compute_logprobs with the kernels the batch-invariant vLLM"
            " sampler runs (VLLM_BATCH_INVARIANT=1, ARCTIC_GLM5_BATCH_INVARIANT=1, enforce_eager, tensor parallelism"
            " 1), so trainer and sampler logprobs are bitwise equal at the same weights; the backward recomputes the"
            " stock layers. Covers prompts prefilled whole, up to index_topk tokens, for now (see"
            " arctic_platform.model.implementations.vllm_aligned.glm5_next)."
        ),
    )
    vllm_aligned_tensor_parallel: int = Field(
        1,
        ge=1,
        description=(
            "Experimental, with vllm_aligned. The sampler's tensor-parallel size: the trainer runs each rank's share"
            " of the split layers on its weight shard and sums the partials as vLLM's batch-invariant all-reduce does."
        ),
    )
    vllm_aligned_backward: Literal["stock", "vllm", "vllm_op"] = Field(
        "vllm",
        description=(
            "Experimental, with vllm_aligned. 'vllm' (default): each sublayer's gradient is taken at the aligned"
            " forward's exact values, through stock sublayers made to compute vLLM's math (replayed choices, bf16 MLA"
            " projections, FP8 activation quantization). 'stock': each layer's backward recomputes the stock layer on"
            " the layer's input (faster; its gradient differs from the other two by 1-3% per layer). 'vllm_op':"
            " each vLLM kernel's gradient is that of its reference math at the kernel's exact inputs (a reference,"
            " about 3x the time)."
        ),
    )
    vllm_aligned_prefill_chunk: int = Field(
        0,
        ge=0,
        description=(
            "Experimental, with vllm_aligned. The sampler's ARCTIC_PREFILL_CHUNK_ALIGN, its max_num_batched_tokens"
            " set to the same size: prompts are then prefilled that many tokens at a time, as the sampler cuts them."
        ),
    )
    vllm_aligned_env: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Experimental, with vllm_aligned. ARCTIC_VLLM_ALIGNED_* switches of the aligned forward, set in every"
            " trainer process at load; those that change the bits must match the sampler's."
        ),
    )

    @field_validator("vllm_aligned_env")
    @classmethod
    def _aligned_switches_only(cls, env: dict[str, str]) -> dict[str, str]:
        stray = sorted(k for k in env if not k.startswith(VLLM_ALIGNED_ENV_PREFIX))
        if stray:
            raise ValueError(f"vllm_aligned_env takes {VLLM_ALIGNED_ENV_PREFIX}* variables only, got {stray}")
        return env

    fp32_kda: bool = Field(
        False,
        description=(
            "Normalize KDA q and k in fp32 as in vLLM's decode, run FLA with fp32 q, k and v, and cast the output "
            "back to v's dtype. For BF16 inputs this doubles the storage for the saved q, k, v and chunk matrices."
        ),
    )


class Qwen4MoeOptions(FlashMoeOptions):
    """Validated ``loader_options`` for Qwen4-35B-A3B."""

    vllm_aligned: bool = Field(
        False,
        description=(
            "Experimental. Compute dss_compute_logprobs with the kernels the batch-invariant vLLM"
            " sampler runs (VLLM_BATCH_INVARIANT=1, ARCTIC_QWEN4_BATCH_INVARIANT=1, tensor parallelism 1), so trainer"
            " and sampler logprobs are bitwise equal at the same weights; their gradient is the stock model's,"
            " straight-through. Every rank gathers each layer's experts over the expert-parallel group (see"
            " arctic_platform.model.implementations.vllm_aligned.qwen4_exp)."
        ),
    )
    vllm_aligned_prefill_chunk: int = Field(
        0,
        ge=0,
        description=(
            "Experimental, with vllm_aligned. The sampler's ARCTIC_PREFILL_CHUNK_ALIGN, its max_num_batched_tokens"
            " set to the same size: prompts are then prefilled that many tokens at a time, as the sampler cuts them."
        ),
    )


def _apply_vllm_aligned_qwen4(ctx: LoaderContext, loaded: LoadedModel) -> LoadedModel:
    options = Qwen4MoeOptions.model_validate(ctx.spec.loader_options)
    if options.vllm_aligned:
        from arctic_platform.model.implementations.vllm_aligned.qwen4_exp import apply_vllm_aligned_qwen4

        chunk = options.fused_lm_head_token_chunk_size
        apply_vllm_aligned_qwen4(
            loaded.model,
            token_chunk_size=chunk if isinstance(chunk, int) else 1024,
            lm_head_fp32=options.fp32_lm_head,
            prefill_chunk=options.vllm_aligned_prefill_chunk,
            ep_group=(ctx.parallel_groups or {}).get("ep_group"),
        )
    return loaded


class _FlashLoadOptions(Qwen3_5MoeOptions):
    fp32_routed_weighting: bool = False
    vllm_aligned: bool = False
    vllm_aligned_tensor_parallel: int = 1
    vllm_aligned_backward: str = "vllm"
    vllm_aligned_prefill_chunk: int = 0
    vllm_aligned_env: dict[str, str] = {}
    fp32_kda: bool = False


def _matches(family: str):
    def matches(ctx: LoaderContext) -> bool:
        if ctx.spec.parallelism.expert_parallel <= 1:
            return False
        if ctx.hf_model_type == "qwen4_moe":
            return family == "qwen4_moe"
        return ctx.hf_model_family == family

    return matches


def _validate_common(
    spec: ModelSpec,
    family: str,
    *,
    default_attention: str = "sdpa",
    allow_sequence_parallel: bool = False,
) -> None:
    if spec.attn_implementation is None:
        spec.attn_implementation = default_attention
    if spec.dtype not in ("bfloat16", "float32"):
        raise ValueError(f"{family} dtype must be 'bfloat16' or 'float32'")
    if spec.parallelism.sequence_parallel > 1 and not allow_sequence_parallel:
        raise NotImplementedError(f"Sequence parallelism is not implemented for {family}.")
    if spec.patches.liger:
        raise ValueError(
            f"the {family} loader does not support the liger patch; "
            'use loader_options={"fused_cross_entropy": "liger"} for the LM head instead'
        )
    if (
        spec.patches.gradient_checkpointing
        or spec.patches.activation_offload
        or spec.patches.compile
        or spec.patches.tiled_mlp
        or spec.patches.lm_head
        or spec.patches.zorro_train
    ):
        raise ValueError(f"{family} uses loader_options.ac_config and does not support generic forward patches")


def _validate_glm5_next(spec: ModelSpec) -> None:
    _validate_common(
        spec,
        "GLM-5.3-Flash",
        default_attention=GLM53_ATTN_BACKEND,
        allow_sequence_parallel=True,
    )
    if spec.attn_implementation not in SPARSE_MLA_BACKENDS:
        raise ValueError(
            f"GLM-5.3-Flash training requires sparse MLA; got attn_implementation={spec.attn_implementation!r}"
        )


def _validate_qwen4(spec: ModelSpec, family: str, num_experts: int) -> None:
    _validate_common(
        spec,
        family,
        default_attention=QWEN38_ATTN_BACKEND,
        allow_sequence_parallel=True,
    )
    if spec.attn_implementation not in (QWEN38_ATTN_BACKEND, "flex_attention"):
        raise ValueError(
            f"{family} training requires QSA FlexAttention; got attn_implementation={spec.attn_implementation!r}"
        )
    ep_size = spec.parallelism.expert_parallel
    if num_experts % ep_size:
        raise ValueError(f"{family} has {num_experts} experts, so ep_size={ep_size} must divide {num_experts}.")


def _validate_qwen4_exp(spec: ModelSpec) -> None:
    _validate_qwen4(spec, "Qwen3.8-Flash-Next", QWEN38_NUM_EXPERTS)


def _validate_qwen4_moe(spec: ModelSpec) -> None:
    _validate_qwen4(spec, "Qwen4-35B-A3B", 256)


def _load(ctx: LoaderContext, load_model) -> LoadedModel:
    groups = ctx.parallel_groups or {}
    if groups.get("ep_group") is None:
        raise ValueError("flash MoE requires parallel_groups['ep_group'] from the runtime")
    if ctx.spec.parallelism.sequence_parallel > 1 and groups.get("sp_group") is None:
        raise ValueError("flash MoE requires parallel_groups['sp_group'] when sequence_parallel > 1")
    options = _FlashLoadOptions.model_validate(ctx.spec.loader_options)
    assert ctx.spec.attn_implementation is not None
    model = load_model(
        model_name=ctx.spec.model_path_or_name,
        optimization_dtype=ctx.spec.dtype,
        attn_implementation=ctx.spec.attn_implementation,
        ep_size=ctx.spec.parallelism.expert_parallel,
        sp_size=ctx.spec.parallelism.sequence_parallel,
        sp_group=groups.get("sp_group"),
        ep_group=groups["ep_group"],
        options=options,
    )
    return LoadedModel(model=model)


@register_loader(
    "glm5_next",
    matches=_matches("glm5_next"),
    options=Glm5NextOptions,
    validate_spec=_validate_glm5_next,
)
def load_glm5_next(ctx: LoaderContext) -> LoadedModel:
    from arctic_platform.model.implementations.glm53.deepspeed_integration import load_glm5_next_model

    loaded = _load(ctx, load_glm5_next_model)
    options = _FlashLoadOptions.model_validate(ctx.spec.loader_options)
    if options.vllm_aligned:
        from arctic_platform.model.implementations.vllm_aligned.glm5_next import apply_vllm_aligned_glm5_next

        os.environ.update(options.vllm_aligned_env)
        chunk = options.fused_lm_head_token_chunk_size
        apply_vllm_aligned_glm5_next(
            loaded.model,
            token_chunk_size=chunk if isinstance(chunk, int) else 1024,
            lm_head_fp32=options.fp32_lm_head,
            ep_group=(ctx.parallel_groups or {}).get("ep_group"),
            tensor_parallel=options.vllm_aligned_tensor_parallel,
            backward=options.vllm_aligned_backward,
            prefill_chunk=options.vllm_aligned_prefill_chunk,
        )
    return loaded


@register_loader(
    "qwen4_exp",
    matches=_matches("qwen4_exp"),
    options=FlashMoeOptions,
    validate_spec=_validate_qwen4_exp,
)
def load_qwen4_exp(ctx: LoaderContext) -> LoadedModel:
    from arctic_platform.model.implementations.qwen38.deepspeed_integration import load_qwen4_exp_model

    return _load(ctx, load_qwen4_exp_model)


@register_loader(
    "qwen4_moe",
    matches=_matches("qwen4_moe"),
    options=Qwen4MoeOptions,
    validate_spec=_validate_qwen4_moe,
)
def load_qwen4_moe(ctx: LoaderContext) -> LoadedModel:
    from packaging.version import Version
    from transformers import __version__ as transformers_version

    if Version(transformers_version) < Version("5.25.0"):
        raise RuntimeError("Qwen4-35B-A3B requires Transformers 5.25 or newer")
    from arctic_platform.model.implementations.qwen38.deepspeed_integration import load_qwen4_exp_model

    return _apply_vllm_aligned_qwen4(ctx, _load(ctx, load_qwen4_exp_model))
