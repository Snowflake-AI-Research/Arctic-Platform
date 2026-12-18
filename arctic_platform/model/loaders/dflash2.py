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
"""Loader for online DFlash2 draft training: a frozen target plus a trainable DFlash2 draft.

``model_path_or_name`` is the *target* checkpoint. The draft architecture comes from
``loader_options.draft_config`` (the content of a DFlash2 draft ``config.json``).

With ``expert_parallel == 1`` the target is a Hugging Face model replicated on every rank. With ``expert_parallel > 1`` it
is built by the loader Arctic Platform trains that model family with (``loader_options.target`` are that loader's
options), so its experts are sharded across the expert-parallel group and every optimization of that loader applies.
"""

from __future__ import annotations

import json
import os
from typing import Literal

import torch
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator
from transformers import AutoModelForCausalLM
from typing_extensions import Self

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.config import ParallelismConfig
from arctic_platform.model.config import Patches
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader
from arctic_platform.model.loader import resolve_loader_name


class DFlash2Options(BaseModel):
    """Validated ``loader_options`` for the dflash2 loader."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    draft_config: dict = Field(
        ..., description="Content of the DFlash2 draft config.json (architectures + dflash_config)."
    )
    init_from: str | None = Field(
        None, description="Existing draft directory (config.json + model.safetensors) to start from."
    )
    attention_backend: Literal["sdpa", "flex_attention", "eager"] = Field(
        "sdpa", description="Draft attention implementation (SpecForge's training.attention_backend)."
    )
    num_anchors: int = Field(512, gt=0, description="Anchor blocks sampled per sequence.")
    loss_decay_gamma: float | None = Field(
        7.0, gt=0, description="Per-slot loss decay exp(-(k-1)/gamma); null disables."
    )
    selector_loss_alpha: float = Field(
        1.0,
        ge=0,
        allow_inf_nan=False,
        description="Default weight of the selector CE (the client may override per step).",
    )
    selector_stop_gradient: bool = Field(
        False, description="Detach the selector's inputs so only its own parameters train on its CE."
    )
    objective_chunk_blocks: int = Field(
        128, gt=0, description="Blocks per vocabulary-projection chunk (bounds memory)."
    )
    seed: int = Field(0, description="Seed for draft initialization and anchor sampling.")
    target: dict = Field(
        default_factory=dict,
        description=(
            "``loader_options`` of the loader that builds the frozen target when ``expert_parallel > 1`` (for "
            "GLM-5.3-Flash, ``glm5_next``'s options). The target takes the spec's dtype, attention and parallelism."
        ),
    )

    @model_validator(mode="after")
    def _check_draft_config(self) -> Self:
        from arctic_platform.model.implementations.dflash2.config import build_draft_config

        build_draft_config(self.draft_config)  # raises ValueError on a malformed or serving-incompatible draft
        return self


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in ("bfloat16", "float32", "float16"):
        raise ValueError("dflash2 dtype must be bfloat16, float16 or float32")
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
        raise ValueError("the dflash2 loader does not support generic model patches; use loader_options instead")
    if spec.parallelism.sequence_parallel != 1:
        raise ValueError("the dflash2 loader does not support sequence parallelism (its size must be 1)")
    if spec.parallelism.expert_parallel == 1 and spec.loader_options.get("target"):
        raise ValueError("loader_options.target applies only with expert_parallel > 1")


# The LoRA hyper-parameters of a saved adapter pack that a spec's ``peft_config`` restates.
_LORA_PACK_KEYS = (
    "r",
    "lora_alpha",
    "lora_dropout",
    "bias",
    "target_modules",
    "exclude_modules",
    "use_rslora",
    "rank_pattern",
    "alpha_pattern",
    "target_parameters",
)


def adapter_pack_of(model_path: str) -> str | None:
    """The PEFT adapter pack of a fine-tuned LoRA checkpoint, or ``None`` for a model without one.

    A weights-only save of a LoRA job holds the frozen base weights at its root and the adapter under ``default/``,
    and a sampler started on it serves the base with that adapter applied. A frozen target must be the same model.
    """
    from arctic_platform.model.weight_export import checkpoint_peft_adapter_dir

    return checkpoint_peft_adapter_dir(model_path) if os.path.isdir(model_path) else None


def lora_config_of_pack(pack: str) -> dict:
    """The ``peft_config`` that rebuilds the adapter a saved pack holds."""
    with open(os.path.join(pack, "adapter_config.json"), encoding="utf-8") as handle:
        saved = json.load(handle)
    if str(saved.get("peft_type")).upper() != "LORA":
        raise ValueError(f"the adapter pack {pack!r} is a {saved.get('peft_type')!r} adapter; only LoRA is supported")
    return {"peft_type": "Lora", **{key: saved[key] for key in _LORA_PACK_KEYS if saved.get(key) is not None}}


def _pack_module_in(module: str, names: set[str]) -> str:
    """The name ``module`` of a saved adapter has in a model whose modules are ``names``.

    A checkpoint of a composite model (language model plus vision tower) names its decoder ``model.language_model.*``,
    while the same weights loaded as a causal LM name it ``model.*``; the adapter follows the model that trained it.
    """
    for candidate in (
        module,
        module.replace("language_model.", "", 1),
        module.replace("model.layers.", "model.language_model.layers.", 1),
    ):
        if candidate in names:
            return candidate
    raise ValueError(f"the adapter pack names a module the target does not have: {module!r}")


def load_adapter_pack(peft_model: torch.nn.Module, pack: str) -> None:
    """Copy a saved pack's tensors into the LoRA layers of ``peft_model``, which was built from the pack's config.

    Every tensor of the pack must land in a LoRA layer and every LoRA layer must get its tensors: PEFT only warns about
    a name it cannot place and keeps that layer's identity initialization, which would leave the target without the
    fine-tuning its pack carries.
    """
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(os.path.join(pack, "adapter_model.safetensors"))
    if not saved:
        raise ValueError(f"the adapter pack {pack!r} holds no tensors")
    names = {name for name, _ in peft_model.get_base_model().named_modules()}
    prefix = "base_model.model."
    state = {}
    for key, tensor in saved.items():
        path = key[len(prefix) :] if key.startswith(prefix) else key
        module, separator, factor = path.partition(".lora_")
        state[prefix + _pack_module_in(module, names) + separator + factor] = tensor
    result = set_peft_model_state_dict(peft_model, state, adapter_name="default")
    missing = [name for name in result.missing_keys if ".lora_" in name]
    if result.unexpected_keys or missing:
        raise ValueError(
            f"the adapter pack {pack!r} does not fit the target: {len(result.unexpected_keys)} tensors it has no place"
            f" for ({sorted(result.unexpected_keys)[:3]}) and {len(missing)} LoRA tensors it does not hold"
            f" ({missing[:3]})"
        )


def _load_dense_target(model_path: str, dtype: torch.dtype, attn_implementation: str | None) -> torch.nn.Module:
    """The frozen target of a data-parallel job: the checkpoint, with its LoRA adapter merged in when it has one."""
    target = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation=attn_implementation)
    pack = adapter_pack_of(model_path)
    if pack is not None:
        from peft import LoraConfig
        from peft import get_peft_model

        config = {key: value for key, value in lora_config_of_pack(pack).items() if key != "peft_type"}
        adapted = get_peft_model(target, LoraConfig(**config))
        load_adapter_pack(adapted, pack)
        target = adapted.merge_and_unload()
    return target


def _load_expert_parallel_target(ctx: LoaderContext, options: DFlash2Options) -> torch.nn.Module:
    """The frozen target, built by the loader that trains its model family with expert parallelism."""
    from arctic_platform.model.factory import build_model

    spec = ctx.spec
    pack = adapter_pack_of(spec.model_path_or_name)
    target_spec = ModelSpec(
        model_path_or_name=spec.model_path_or_name,
        dtype=spec.dtype,
        attn_implementation=spec.attn_implementation,
        parallelism=ParallelismConfig(
            expert_parallel=spec.parallelism.expert_parallel,
            sequence_parallel=spec.parallelism.sequence_parallel,
        ),
        loader_options=options.target,
        patches=Patches(peft=lora_config_of_pack(pack)) if pack is not None else Patches(),
        loader=resolve_loader_name(
            ModelSpec.model_construct(model_path_or_name=spec.model_path_or_name, parallelism=spec.parallelism)
        ),
    )
    if target_spec.loader in ("huggingface", "dflash2", "mtp"):
        raise ValueError(
            f"no expert-parallel loader matches {spec.model_path_or_name!r}: expert_parallel="
            f"{spec.parallelism.expert_parallel} needs a model family Arctic Platform trains with expert parallelism"
        )
    target = build_model(target_spec, parallel_groups=ctx.parallel_groups).model
    if pack is None:
        return target
    # The target's own LoRA patch wrapped the model; its layers keep the adapter once the wrapper is dropped.
    load_adapter_pack(target, pack)
    return target.get_base_model()


@register_loader("dflash2", options=DFlash2Options, validate_spec=_validate_spec)
def load_dflash2(ctx: LoaderContext) -> LoadedModel:
    from arctic_platform.model.implementations.dflash2.online import build_online_model

    options = DFlash2Options.model_validate(ctx.spec.loader_options)
    dtype = getattr(torch, ctx.spec.dtype)
    packed_target = ctx.spec.parallelism.expert_parallel > 1
    if packed_target:
        target = _load_expert_parallel_target(ctx, options)
    else:
        target = _load_dense_target(ctx.spec.model_path_or_name, dtype, ctx.spec.attn_implementation)
    model = build_online_model(
        target,
        options.draft_config,
        dtype=dtype,
        attention_backend=options.attention_backend,
        num_anchors=options.num_anchors,
        loss_decay_gamma=options.loss_decay_gamma,
        objective_chunk_blocks=options.objective_chunk_blocks,
        selector_loss_alpha=options.selector_loss_alpha,
        selector_stop_gradient=options.selector_stop_gradient,
        seed=options.seed,
        init_from=options.init_from,
        packed_target=packed_target,
    )
    return LoadedModel(model=model)
