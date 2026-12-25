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
"""DeepSpeed adapter for Qwen3.8-Flash-Next (``qwen4_exp``)."""

from __future__ import annotations

from dataclasses import replace

from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from arctic_platform.model.implementations.moe.deepspeed_integration import MoEDeepSpeedAdapter
from arctic_platform.model.implementations.moe.parallel_dims import ParallelDims
from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen_ds
from arctic_platform.model.implementations.qwen35.config import ModelConfig
from arctic_platform.model.implementations.qwen38 import QWEN38_ATTN_BACKEND
from arctic_platform.model.implementations.qwen38 import QWEN38_NUM_EXPERTS
from arctic_platform.model.implementations.qwen38.context_parallel import apply_context_parallelism
from arctic_platform.model.implementations.qwen38.qsa_flex import apply_qsa_flex
from arctic_platform.model.implementations.qwen38.qsa_flex import register_qsa_flex_backend
from arctic_platform.model.loaders.qwen3_5_moe import Qwen3_5MoeOptions


def _build_model_config(
    model_name: str,
    ep_size: int,
    dp_replicate: int,
    optimization_dtype: str,
    attn_implementation: str,
    options: Qwen3_5MoeOptions,
) -> ModelConfig:
    if attn_implementation not in (QWEN38_ATTN_BACKEND, "flex_attention"):
        raise ValueError(
            f"Qwen3.8-Flash-Next training requires the non-SDPA QSA FlexAttention backend; got {attn_implementation!r}"
        )
    register_qsa_flex_backend()
    if QWEN38_NUM_EXPERTS % ep_size:
        raise ValueError(
            f"Qwen3.8-Flash-Next has {QWEN38_NUM_EXPERTS} experts, "
            f"so ep_size={ep_size} must divide {QWEN38_NUM_EXPERTS}."
        )
    model_config = qwen_ds._build_model_config(
        model_name,
        ep_size,
        dp_replicate,
        optimization_dtype,
        QWEN38_ATTN_BACKEND,
        options,
    )
    model_config.attn = QWEN38_ATTN_BACKEND
    return model_config


def _validate_parallelism(sp_size: int, sp_group=None) -> None:
    if sp_size < 1:
        raise ValueError(f"Qwen3.8 context-parallel size must be positive, got {sp_size}")
    if sp_size > 1 and sp_group is None:
        raise ValueError("Qwen3.8 context parallelism requires an SP process group")


def _apply_sequence_parallelism(model: nn.Module, sp_size: int, sp_group) -> None:
    _validate_parallelism(sp_size, sp_group)
    apply_context_parallelism(model, sp_size, sp_group)


def _build_iter_full_hf_weights(model: nn.Module):
    ordinary = qwen_ds._build_iter_full_hf_weights_with_mtp(model)
    config = getattr(model.config, "text_config", model.config)
    parts = getattr(config, "split_ngram_parts", 1)
    if not isinstance(parts, int) or isinstance(parts, bool) or parts < 1:
        raise ValueError("Qwen3.8 split_ngram_parts must be a positive integer")

    def iterator(*, include_skipped: bool = False):
        for name, tensor in ordinary(include_skipped=include_skipped):
            if include_skipped and parts > 1 and name.endswith(".ple.ple_embedding.ngram_embedding.weight"):
                prefix = name.removesuffix(".weight")
                for index, shard in enumerate(tensor.chunk(parts, dim=0)):
                    # HF sizes shards by backing storage, so split views need independent storage.
                    yield f"{prefix}.shard_{index}.weight", shard.clone()
                    del shard
            else:
                yield name, tensor
            del tensor

    def weight_names(*, include_skipped: bool = False):
        names = ordinary.weight_names(include_skipped=include_skipped)
        if not include_skipped or parts == 1:
            return names
        return frozenset(
            exported
            for name in names
            for exported in (
                tuple(f"{name.removesuffix('.weight')}.shard_{index}.weight" for index in range(parts))
                if name.endswith(".ple.ple_embedding.ngram_embedding.weight")
                else (name,)
            )
        )

    setattr(iterator, "weight_names", weight_names)
    return iterator


def _adapter() -> MoEDeepSpeedAdapter:
    return replace(
        qwen_ds._generic_adapter(),
        build_model_config=_build_model_config,
        apply_sequence_parallelism=_apply_sequence_parallelism,
        vllm_weight_export=None,
        hf_weight_export=_build_iter_full_hf_weights,
    )


def load_qwen4_exp_model_for_deepspeed(
    model_config: ModelConfig,
    parallel_dims: ParallelDims,
    ep_mesh: DeviceMesh,
    ep_group_name: str,
    *,
    fused_cross_entropy: bool | str = False,
    tiled_mlp_token_chunk_size: int | None = None,
    sp_size: int = 1,
    sp_group=None,
) -> nn.Module:
    model = qwen_ds._load_moe_model_for_deepspeed(
        _adapter(),
        model_config,
        parallel_dims,
        ep_mesh,
        ep_group_name,
        fused_cross_entropy=fused_cross_entropy,
        tiled_mlp_token_chunk_size=tiled_mlp_token_chunk_size,
        sp_size=sp_size,
        sp_group=sp_group,
    )
    apply_qsa_flex(model, fp32_parity=model_config.fp32_parity)
    return model


def load_qwen4_exp_model(
    *,
    model_name: str,
    optimization_dtype: str,
    attn_implementation: str,
    ep_size: int,
    sp_size: int = 1,
    sp_group=None,
    ep_group=None,
    options: Qwen3_5MoeOptions,
) -> nn.Module:
    """Load Qwen3.8-Flash-Next. Weight sync stays on the Hugging Face iterator."""
    _validate_parallelism(sp_size, sp_group)
    model = qwen_ds._load_moe_model(
        _adapter(),
        load_qwen4_exp_model_for_deepspeed,
        model_name=model_name,
        optimization_dtype=optimization_dtype,
        attn_implementation=attn_implementation,
        ep_size=ep_size,
        sp_size=sp_size,
        sp_group=sp_group,
        ep_group=ep_group,
        options=options,
        patch_moe_detection=qwen_ds.patch_deepspeed_moe_detection,
        device_mesh_type=DeviceMesh,
    )
    qwen_ds.maybe_apply_row_invariant_projections(model, options.model_dump())
    if getattr(options, "fp32_vision", False):
        _enable_fp32_vision(model)
    return model


def _enable_fp32_vision(model: nn.Module) -> None:
    from .modeling_qwen4_exp import Qwen4ExpModelPrimeRL

    bodies = [module for module in model.modules() if isinstance(module, Qwen4ExpModelPrimeRL)]
    if not bodies:
        raise ValueError("fp32_vision needs Qwen3.8-Flash-Next's vision-language model; this one has no vision tower")
    for body in bodies:
        body.fp32_vision = True
