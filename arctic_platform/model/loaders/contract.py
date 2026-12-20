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

"""Unified production loader for first-party in-tree contract models and admitted third-party model plugins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader
from arctic_platform.model_plugin.admission import JobRequest
from arctic_platform.model_plugin.admission import check_job_request
from arctic_platform.model_plugin.host import DEFAULT_LOGPROB_CHUNK
from arctic_platform.model_plugin.host import prepare_model
from arctic_platform.model_plugin.marks import cast_model
from arctic_platform.model_plugin.plugin import ModelPlugin
from arctic_platform.model_plugin.plugin import resolve_plugin
from arctic_platform.model_plugin.recompute import apply_activation_checkpointing
from arctic_platform.model_plugin.weights import load_hf_checkpoint
from arctic_platform.model_plugin.weights import load_sharded_hf_checkpoint


class ModelContractOptions(BaseModel):
    """Validated ``loader_options`` for the ``model_contract`` loader."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    activation_checkpointing: bool = Field(
        False,
        description="Checkpoint every decoder layer during backward (full-layer recompute with routing replay).",
    )
    fp32_lm_head: bool = Field(
        True,
        description="Evaluate log-probabilities in fp32 inside token_logprobs.",
    )
    fused_lm_head_token_chunk_size: int = Field(
        DEFAULT_LOGPROB_CHUNK,
        gt=0,
        description="Token chunk size used by token_logprobs / compute_logits.",
    )
    plugin_options: dict[str, Any] = Field(
        default_factory=dict,
        description="Job-time options forwarded to the contract model's own options schema.",
    )


def _resolve_for_context(ctx: LoaderContext) -> ModelPlugin | None:
    return resolve_plugin(ctx.hf_model_type) or resolve_plugin(ctx.hf_text_model_type)


def _matches(ctx: LoaderContext) -> bool:
    return _resolve_for_context(ctx) is not None


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"model_contract dtype must be bfloat16, float16, or float32; got {spec.dtype!r}")
    if (
        spec.patches.liger
        or spec.patches.activation_offload
        or spec.patches.compile
        or spec.patches.tiled_mlp
        or spec.patches.lm_head
        or spec.patches.peft
        or spec.patches.zorro_train
    ):
        raise ValueError(
            "model_contract models own their math through the shared contract and do not support legacy HF patches"
        )


@register_loader(
    "model_contract",
    matches=_matches,
    options=ModelContractOptions,
    validate_spec=_validate_spec,
)
def load_model_contract(ctx: LoaderContext) -> LoadedModel:
    """Build, admit, prepare (SP/EP), and load any 1P builtin or 3P plugin model on the shared contract."""
    plugin = _resolve_for_context(ctx)
    if plugin is None:
        raise ValueError(
            f"no registered contract model serves model_type={ctx.hf_model_type!r} / "
            f"text_model_type={ctx.hf_text_model_type!r}"
        )

    options = ModelContractOptions.model_validate(ctx.spec.loader_options)
    parallelism = ctx.spec.parallelism
    groups = ctx.parallel_groups or {}
    sp_group = groups.get("sp_group")
    ep_group = groups.get("ep_group")
    ep_group_name = groups.get("ep_group_name")
    zero3_config = groups.get("zero3_config")
    device = groups.get("device", "cpu")

    if parallelism.sequence_parallel > 1 and sp_group is None:
        raise ValueError("model_contract sequence parallelism requires parallel_groups['sp_group']")
    if parallelism.expert_parallel > 1 and ep_group is None:
        raise ValueError("model_contract expert parallelism requires parallel_groups['ep_group']")

    path = Path(ctx.spec.model_path_or_name)
    config = plugin.config_class.from_pretrained(path)
    check_job_request(
        plugin,
        config,
        JobRequest(
            job_type="training",
            sp_size=parallelism.sequence_parallel,
            ep_size=parallelism.expert_parallel,
            options=options.plugin_options,
        ),
    )

    if zero3_config is not None or ep_group is not None or sp_group is not None:
        _, model, binding = load_sharded_hf_checkpoint(
            plugin,
            path,
            sp_group=sp_group,
            ep_group=ep_group,
            ep_group_name=ep_group_name,
            zero3_config=zero3_config,
            options=options.plugin_options,
            device=device,
        )
    else:
        _, model = load_hf_checkpoint(plugin, path, options=options.plugin_options, device=device)
        binding = prepare_model(model, plugin, config)

    target_dtype = getattr(torch, ctx.spec.dtype)
    if zero3_config is None:
        cast_model(model, target_dtype)

    applied: set[str] = set()
    if options.activation_checkpointing or ctx.spec.patches.gradient_checkpointing:
        apply_activation_checkpointing(model)
        applied.add("gradient_checkpointing")

    setattr(model, "_ap_plugin", plugin)
    setattr(model, "_ap_binding", binding)
    return LoadedModel(model=model, applied_patches=frozenset(applied))
