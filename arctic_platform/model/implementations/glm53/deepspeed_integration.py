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
"""DeepSpeed adapter for GLM-5.3-Flash (``glm5_next``)."""

from __future__ import annotations

import sys
from dataclasses import replace
from functools import partial

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from arctic_platform.model.implementations.glm53 import GLM53_ATTN_BACKEND
from arctic_platform.model.implementations.moe.deepspeed_integration import MoEDeepSpeedAdapter
from arctic_platform.model.implementations.moe.layers.moe import BCFeedForward
from arctic_platform.model.implementations.moe.parallel_dims import ParallelDims
from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen_ds
from arctic_platform.model.implementations.qwen35.config import ModelConfig
from arctic_platform.model.implementations.qwen35.mtp_weights import finish_preserved_weight_export
from arctic_platform.model.implementations.qwen35.mtp_weights import prepare_preserved_weights_for_export
from arctic_platform.model.loaders.qwen3_5_moe import Qwen3_5MoeOptions

from .auxiliary_weights import iter_preserved_auxiliary_weights
from .auxiliary_weights import preserved_auxiliary_names
from .auxiliary_weights import validate_preserved_auxiliary_weights
from .context_parallel import SPARSE_MLA_BACKENDS
from .context_parallel import apply_context_parallelism


def _build_model_config(
    model_name: str,
    ep_size: int,
    dp_replicate: int,
    optimization_dtype: str,
    attn_implementation: str,
    options: Qwen3_5MoeOptions,
) -> ModelConfig:
    if attn_implementation not in SPARSE_MLA_BACKENDS:
        raise ValueError(
            f"GLM-5.3-Flash training requires the non-SDPA sparse-MLA backend; got {attn_implementation!r}"
        )
    model_config = qwen_ds._build_model_config(
        model_name,
        ep_size,
        dp_replicate,
        optimization_dtype,
        attn_implementation,
        options,
    )
    return model_config


def _get_model(model_config: ModelConfig, device: torch.device, dtype: torch.dtype) -> nn.Module:
    # HF constructs eager attention; AP patches every sparse layer with the requested backend, including SP1.
    return qwen_ds._generic_adapter().get_model(replace(model_config, attn="eager"), device=device, dtype=dtype)


def _apply_sequence_parallelism(
    model: nn.Module, sp_size: int, sp_group, *, attn_implementation: str = GLM53_ATTN_BACKEND
) -> None:
    apply_context_parallelism(model, sp_size, sp_group, attn_implementation=attn_implementation)


def _shared_expert_forward(feed_forward: BCFeedForward, hidden_states: torch.Tensor) -> torch.Tensor:
    return BCFeedForward.forward(feed_forward, hidden_states)


def _widest(config) -> tuple:
    # String-valued constexprs, such as a dot precision, are not tile widths.
    widths = tuple(value for _, value in sorted(config.kwargs.items()) if isinstance(value, int))
    return widths, config.num_warps, -config.num_stages


def _pin_fla_autotuners(_config: ModelConfig) -> None:
    """Narrow every loaded flash-linear-attention Triton autotuner to one configuration, before any kernel runs.

    An autotuned kernel times its candidates on its first call per key in each process and keeps the fastest. The
    keys hold no sequence length, or only a coarse bucket of it, and the candidates differ in tile widths and warp
    counts, which set the floating-point reduction order; so two processes whose first calls had different shapes can
    reduce the same row differently. With one configuration Triton benchmarks nothing. The one kept has the widest
    tiles (so the widest reduction tile offered), then the most warps, then the fewest pipeline stages.
    """
    import fla.modules.fused_norm_gate  # noqa: F401  # the KDA output norm
    import fla.ops.kda  # noqa: F401  # every kernel chunk_kda launches
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.jit import KernelInterface

    for name, module in list(sys.modules.items()):
        if name.split(".")[0] != "fla":
            continue
        for kernel in vars(module).values():
            while isinstance(kernel, KernelInterface) and not isinstance(kernel, Autotuner):
                kernel = kernel.fn
            if isinstance(kernel, Autotuner):
                kernel.configs = [max(kernel.configs, key=_widest)]


def _build_iter_full_hf_weights_with_auxiliary(model: nn.Module):
    ordinary = qwen_ds._build_iter_full_hf_weights(model)

    def iterator(*, include_skipped: bool = False):
        preserved = (
            prepare_preserved_weights_for_export(
                model,
                iter_preserved_auxiliary_weights,
                description="GLM prediction layers",
                validate=validate_preserved_auxiliary_weights,
                names=preserved_auxiliary_names,
                live_names=lambda: ordinary.weight_names(include_skipped=True),
            )
            if include_skipped
            else None
        )
        emitted = set()
        collision = False
        for name, tensor in ordinary(include_skipped=include_skipped):
            emitted.add(name)
            collision = collision or (preserved is not None and name in preserved.names)
            if not collision:
                yield name, tensor
            del tensor
        if preserved is not None:
            yield from finish_preserved_weight_export(preserved, emitted, description="GLM prediction")

    def weight_names(*, include_skipped: bool = False):
        names = ordinary.weight_names(include_skipped=include_skipped)
        return names | frozenset(preserved_auxiliary_names(model)) if include_skipped else names

    setattr(iterator, "weight_names", weight_names)
    return iterator


def _adapter(attn_implementation: str = GLM53_ATTN_BACKEND) -> MoEDeepSpeedAdapter:
    return replace(
        qwen_ds._generic_adapter(),
        get_model=_get_model,
        configure_family_backend=_pin_fla_autotuners,
        shared_expert_type=BCFeedForward,
        shared_expert_forward=_shared_expert_forward,
        build_model_config=_build_model_config,
        apply_sequence_parallelism=partial(_apply_sequence_parallelism, attn_implementation=attn_implementation),
        hf_weight_export=_build_iter_full_hf_weights_with_auxiliary,
    )


def load_glm5_next_model_for_deepspeed(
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
    return qwen_ds._load_moe_model_for_deepspeed(
        _adapter(model_config.attn),
        model_config,
        parallel_dims,
        ep_mesh,
        ep_group_name,
        fused_cross_entropy=fused_cross_entropy,
        tiled_mlp_token_chunk_size=tiled_mlp_token_chunk_size,
        sp_size=sp_size,
        sp_group=sp_group,
    )


def load_glm5_next_model(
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
    """Load GLM-5.3-Flash with sparse MLA and context-parallel KDA."""
    model = qwen_ds._load_moe_model(
        _adapter(),
        load_glm5_next_model_for_deepspeed,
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
    return model
