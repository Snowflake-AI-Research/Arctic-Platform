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
"""Loader for training the pi0.5 vision-language-action policy (``lerobot/pi05_base``): LoRA or full weights.

The model is transformers' ``PI05ForConditionalGeneration``. Training only: no sampler and no ``/generate`` path.

``model_path_or_name`` is either a LeRobot checkpoint (its ``config.json`` has ``"type": "pi05"`` and no
``model_type``) or a transformers one (``"model_type": "pi05"``, as this loader's full-weight export writes). A LeRobot
config is checked field by field against ``PI05Config()``, whose defaults are the ``gemma_2b`` VLM and ``gemma_300m``
action expert of ``pi05_base``; its weights load through transformers' pi0 rename table, and the expert's unused
``lm_head`` is dropped on load. Any missing, unexpected or mismatched weight is refused.

Training forward. ``PI05Model`` hands the VLM prefix to the action expert through a KV cache: the VLM writes it, each
expert layer appends its action keys to it. The loader swaps in ``PI05TrainingModel``, whose forward gives the VLM a
cache that a recomputed (checkpointed) layer replays without appending, and the expert a view of it that concatenates
without storing. Without checkpointing it computes exactly what the stock forward computes. On the outer model a
forward pre-hook casts ``actions`` to the action projection's dtype and, when ``actions`` are given, draws ``noise``
and ``timestep`` that are not given, as the model's own forward would (seeded when ``noise_seed`` is passed); a
forward hook adds the flow-matching target ``noise - actions`` to the output as ``velocity_target`` so the loss can
mask it (``rl/processors/pi05_flow.py``).

Gradient checkpointing. Transformers' ``gradient_checkpointing_enable`` drops the cache (``use_cache=False`` on the
VLM, ``cache=None`` in each layer), so the generic patch would break the forward. This loader applies the patch
itself: non-reentrant checkpointing of the SigLIP, Gemma and expert layers (every Nth layer of each stack for an
integer), with the cache kept.

LoRA (``patches.peft``) needs ``peft_type`` LoRA and no ``task_type`` (the model is not a causal LM). Without
``target_modules`` or ``target_parameters`` it targets ``PI05_DEFAULT_LORA_TARGET_MODULES``, LeRobot's choice in the
transformers module names. Sequence and expert parallelism are refused, as are the other patches.

Exports. A LoRA run's adapter (``weight_export.save_peft_adapters``) is PEFT's format: ``adapter_config.json``
(``peft_type`` LORA, ``task_type`` null, the target regex) and ``adapter_model.safetensors`` with
``base_model.model.<module>.lora_{A,B}.weight``. Reload it with ``load_pi05_adapter`` over a
``PI05ForConditionalGeneration`` of the base checkpoint (see its docstring for why not ``PeftModel.from_pretrained``).
A full-weight run's checkpoint (``weight_export.save_hf_pretrained``) is a transformers one: ``config.json`` with
``"model_type": "pi05"`` and ``"architectures": ["PI05ForConditionalGeneration"]``, and safetensors that
``PI05ForConditionalGeneration.from_pretrained`` (or this loader) reads as they are.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import os
import re
from typing import Any

import torch
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from torch import nn

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader

logger = logging.getLogger(__name__)

PI05_MODEL_TYPE = "pi05"

# LeRobot's default LoRA targets for pi0.5 (``PI05Policy._get_default_peft_targets``, lerobot 0.4.4
# policies/pi05/modeling_pi05.py): the action expert's q_proj and v_proj, and the action and time projections. In
# transformers' names: ``gemma_expert`` is ``model.dit``, ``action_in_proj`` and the time MLPs sit under
# ``embed_action_time``, and pi0.5 has no ``state_proj``. LeRobot's regex names the time MLPs ``action_time_mlp_*``,
# which its pi0.5 module calls ``time_mlp_*``; they are targeted here as the regex intends.
PI05_DEFAULT_LORA_TARGET_MODULES = (
    r"model\.dit\.layers\.\d+\.self_attn\.(q|v)_proj"
    r"|embed_action_time\.(action_in_proj|time_mlp_in|time_mlp_out)"
    r"|action_out_proj"
)

# The forward kwarg that seeds the noise and timestep draw (popped by the pre-hook, never reaches the model).
NOISE_SEED_KWARG = "noise_seed"
# The output key the forward hook adds: the flow-matching target ``noise - actions``, in fp32.
VELOCITY_TARGET_KEY = "velocity_target"

_LORA_PEFT_TYPES = ("LORA", "Lora")
_SUPPORTED_DTYPES = ("bfloat16", "float32")
_SUPPORTED_ATTENTION = (None, "sdpa", "eager")

# LeRobot config.json fields that fix the model or the flow-matching objective, and must equal PI05Config's.
_LEROBOT_FIELDS = (
    "chunk_size",
    "max_action_dim",
    "num_inference_steps",
    "time_sampling_beta_alpha",
    "time_sampling_beta_beta",
    "time_sampling_scale",
    "time_sampling_offset",
    "min_period",
    "max_period",
)
# The variants PI05Config's default sub-configs are (lerobot policies/pi05 ``get_gemma_config``).
_LEROBOT_VARIANTS = dict(paligemma_variant="gemma_2b", action_expert_variant="gemma_300m")


class PI05Options(BaseModel):
    """Validated ``loader_options`` for the pi05 loader (LeRobot ``PI05Config`` training switches)."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    freeze_vision_encoder: bool = Field(
        False, description="Freeze the SigLIP vision tower (LeRobot freeze_vision_encoder)."
    )
    train_expert_only: bool = Field(
        False,
        description=(
            "Freeze the whole PaliGemma VLM; train the action expert and the action and time projections (LeRobot"
            " train_expert_only)."
        ),
    )


def _validate_peft(peft_config: dict) -> None:
    """Refuse a PEFT config the pi05 model cannot take, and fill LeRobot's default targets when none are named."""
    peft_type = peft_config.get("peft_type")
    if peft_type not in _LORA_PEFT_TYPES:
        raise ValueError(f"the pi05 loader supports LoRA only (peft.peft_type 'LORA'), got {peft_type!r}")
    if peft_config.get("task_type") is not None:
        raise ValueError(
            f"pi05 is not a causal LM: leave peft.task_type unset, got {peft_config['task_type']!r}; PEFT's task"
            " wrappers pass language-model arguments the action model does not take"
        )
    if not peft_config.get("target_modules") and not peft_config.get("target_parameters"):
        peft_config["target_modules"] = PI05_DEFAULT_LORA_TARGET_MODULES


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"pi05 dtype must be one of {list(_SUPPORTED_DTYPES)}, got {spec.dtype!r}")
    if spec.attn_implementation not in _SUPPORTED_ATTENTION:
        raise ValueError(
            "pi05 attn_implementation must be 'sdpa' or 'eager' (flash attention drops the bidirectional mask over"
            f" the action tokens), got {spec.attn_implementation!r}"
        )
    patches = spec.patches
    unsupported = dict(
        liger=patches.liger,
        activation_offload=patches.activation_offload,
        compile=patches.compile,
        tiled_mlp=patches.tiled_mlp,
        lm_head=patches.lm_head,
        zorro_train=patches.zorro_train,
        freeze_moe_router=patches.freeze_moe_router,
    )
    refused = [name for name, value in unsupported.items() if value]
    if refused:
        raise ValueError(
            f"the pi05 loader does not support patches {refused}; it supports peft and gradient_checkpointing only"
        )
    if spec.parallelism.sequence_parallel != 1:
        raise ValueError("the pi05 loader does not support sequence parallelism (sequence_parallel must be 1)")
    if spec.parallelism.expert_parallel != 1:
        raise ValueError("the pi05 loader does not support expert parallelism (expert_parallel must be 1): no experts")
    if patches.peft is not None:
        _validate_peft(patches.peft)


def _read_config_dict(model_path_or_name: str) -> dict[str, Any]:
    config_path = os.path.join(model_path_or_name, "config.json")
    if os.path.isfile(config_path):
        with open(config_path) as config_file:
            return json.load(config_file)
    from transformers import PretrainedConfig

    config, _ = PretrainedConfig.get_config_dict(model_path_or_name)
    return config


def pi05_config_from_lerobot(lerobot_config: dict[str, Any]):
    """``PI05Config()`` for a LeRobot pi05 ``config.json``, refusing any field that disagrees with it.

    Fields LeRobot leaves out take LeRobot's defaults, which are ``PI05Config``'s. Fields that only drive LeRobot's
    processor, inference or optimizer (state and tokenizer budgets, ``n_action_steps``, ``optimizer_*``, ``dtype``)
    are not part of the model and are not read.
    """
    from transformers import PI05Config

    if lerobot_config.get("type") != PI05_MODEL_TYPE:
        raise ValueError(f"not a LeRobot pi05 config: type is {lerobot_config.get('type')!r}, expected 'pi05'")
    config: Any = PI05Config()
    mismatched = []
    for name, expected in _LEROBOT_VARIANTS.items():
        if name in lerobot_config and lerobot_config[name] != expected:
            mismatched.append(f"{name}={lerobot_config[name]!r} (PI05Config is {expected!r})")
    for name in _LEROBOT_FIELDS:
        if name not in lerobot_config:
            continue
        value, expected = lerobot_config[name], getattr(config, name)
        if isinstance(expected, float):
            same = isinstance(value, (int, float)) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)
        else:
            same = value == expected
        if not same:
            mismatched.append(f"{name}={value!r} (PI05Config is {expected!r})")
    image_size = config.vlm_config.vision_config.image_size
    resolution = lerobot_config.get("image_resolution")
    if resolution is not None and list(resolution) != [image_size, image_size]:
        mismatched.append(f"image_resolution={list(resolution)} (PI05Config is {[image_size, image_size]})")
    if mismatched:
        raise ValueError("LeRobot pi05 config disagrees with transformers' PI05Config: " + "; ".join(mismatched))
    return config


def resolve_pi05_config(model_path_or_name: str):
    """The ``PI05Config`` of a transformers or LeRobot pi05 checkpoint."""
    from transformers import PI05Config

    raw = _read_config_dict(model_path_or_name)
    if raw.get("model_type") == PI05_MODEL_TYPE:
        return PI05Config.from_pretrained(model_path_or_name)
    if raw.get("model_type") is None and raw.get("type") == PI05_MODEL_TYPE:
        return pi05_config_from_lerobot(raw)
    raise ValueError(
        f"{model_path_or_name!r} is not a pi05 checkpoint: config.json has model_type={raw.get('model_type')!r},"
        f" type={raw.get('type')!r}"
    )


@functools.lru_cache(maxsize=1)
def _prefix_cache_classes():
    from transformers import DynamicCache

    class PrefixCache(DynamicCache):
        """The VLM prefix keys and values, written once per layer.

        A checkpointed VLM layer runs its forward again in the backward pass; its keys are already here, so that
        update returns them unchanged instead of appending a second copy.
        """

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            if layer_idx < len(self.layers) and self.layers[layer_idx].is_initialized:
                return key_states, value_states
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)

        def for_expert(self):
            """A view the action expert reads: same layers, an update that concatenates and stores nothing."""
            view = copy.copy(self)
            view.__class__ = ExpertPrefixCache
            return view

    class ExpertPrefixCache(DynamicCache):
        """The prefix as the action expert sees it: each update returns ``prefix + new`` and leaves the prefix as is.

        The stock cache stores the expert's action keys after the prefix; the attention reads the same tensors, so the
        forward is unchanged, and a recomputed expert layer sees the prefix it saw the first time.
        """

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            layer = self.layers[layer_idx]
            keys = torch.cat([layer.keys.to(key_states.device), key_states], dim=-2)
            values = torch.cat([layer.values.to(value_states.device), value_states], dim=-2)
            return keys, values

    return PrefixCache, ExpertPrefixCache


@functools.lru_cache(maxsize=1)
def _training_model_class():
    from transformers.models.pi05.modeling_pi05 import PI05Model

    PrefixCache, _ = _prefix_cache_classes()

    class PI05TrainingModel(PI05Model):
        """``PI05Model`` whose prefix cache survives a checkpointed recompute (see the module docstring)."""

        def forward(  # type: ignore[override]
            self,
            action_embeds,
            input_ids=None,
            pixel_values=None,
            attention_mask=None,
            pixel_attention_mask=None,
            position_ids=None,
            inputs_embeds=None,
            cache=None,
            **kwargs,
        ):
            if pixel_values is not None and cache is None:
                # The prefix pass of PI05Model.forward (modeling_pi05.py:484-499), into a PrefixCache.
                if attention_mask is not None and position_ids is None:
                    position_ids = attention_mask.cumsum(-1) - 1
                if inputs_embeds is None:
                    inputs_embeds = self.embed_prefix(input_ids, pixel_values, pixel_attention_mask)
                token_type_ids = torch.zeros_like(inputs_embeds)[:, :, 0]
                prefix = PrefixCache()
                self.vlm(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    token_type_ids=token_type_ids,
                    cache=prefix,
                    use_cache=True,
                )
                cache = prefix.for_expert()
                pixel_values = None
            return super().forward(
                action_embeds,
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                pixel_attention_mask=pixel_attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                cache=cache,
                **kwargs,
            )

    return PI05TrainingModel


def draw_noise_and_timestep(config, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The training draw of ``PI05ForConditionalGeneration.forward`` (modeling_pi05.py:586-601), from the global RNG.

    The same draws in the same order: ``randn`` noise ``[batch_size, chunk_size, max_action_dim]``, then the
    ``Beta(time_sampling_beta_alpha, time_sampling_beta_beta)`` timestep in fp32, scaled and offset. One deviation:
    the noise is drawn in fp32, as LeRobot's ``sample_noise`` does, where the stock forward draws it in the parameter
    dtype (``dtype=self.dtype``, modeling_pi05.py:587-593). For an fp32 model the draws are identical; for a bf16
    model the noise (and so the target ``noise - actions``) is not the stock forward's bf16 draw.
    """
    noise = torch.randn(batch_size, config.chunk_size, config.max_action_dim, device=device, dtype=torch.float32)
    alpha = torch.tensor(config.time_sampling_beta_alpha, dtype=torch.float32)
    beta = torch.tensor(config.time_sampling_beta_beta, dtype=torch.float32)
    time_beta = torch.distributions.Beta(alpha, beta).sample((batch_size,)).to(device)
    timestep = (time_beta * config.time_sampling_scale + config.time_sampling_offset).float()
    return noise, timestep


def _seeded_draw(config, batch_size: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``draw_noise_and_timestep`` from ``seed``, leaving the global RNG as it was."""
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)  # seeds the CUDA generators too
        return draw_noise_and_timestep(config, batch_size, device)


def _flow_pre_hook(module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    seed = kwargs.pop(NOISE_SEED_KWARG, None)
    actions = kwargs.get("actions")
    if actions is None:
        if seed is not None:
            raise ValueError(f"{NOISE_SEED_KWARG} seeds the training draw, which needs actions")
        return args, kwargs
    if args:
        raise ValueError("the pi05 training forward takes keyword arguments only")
    weight_dtype = module.embed_action_time.action_in_proj.weight.dtype
    if actions.is_floating_point() and actions.dtype != weight_dtype:
        kwargs["actions"] = actions = actions.to(weight_dtype)
    if kwargs.get("noise") is None or kwargs.get("timestep") is None:
        config = module.config
        if seed is None:
            noise, timestep = draw_noise_and_timestep(config, actions.shape[0], actions.device)
        else:
            noise, timestep = _seeded_draw(config, actions.shape[0], actions.device, int(seed))
        if kwargs.get("noise") is None:
            kwargs["noise"] = noise
        if kwargs.get("timestep") is None:
            kwargs["timestep"] = timestep
    return args, kwargs


def _flow_forward_hook(module: Any, args: tuple, kwargs: dict, output):
    actions = kwargs.get("actions")
    if actions is not None:
        output[VELOCITY_TARGET_KEY] = kwargs["noise"].float() - actions.float()
    return output


def install_flow_training(model: Any) -> Any:
    """Make a loaded ``PI05ForConditionalGeneration`` trainable here (see the module docstring). Idempotent."""
    from transformers.models.pi05.modeling_pi05 import PI05Model

    training_class = _training_model_class()
    inner = model.model
    if type(inner) is PI05Model:
        inner.__class__ = training_class
    elif type(inner) is not training_class:
        raise ValueError(f"pi05 inner model is {type(inner).__name__}, expected PI05Model")
    if not getattr(model, "_arctic_pi05_flow_hooks", False):
        model.register_forward_pre_hook(_flow_pre_hook, with_kwargs=True)
        model.register_forward_hook(_flow_forward_hook, with_kwargs=True)
        model._arctic_pi05_flow_hooks = True
    return model


def enable_gradient_checkpointing(model: Any, value: bool | int) -> None:
    """Checkpoint the SigLIP, Gemma and expert layers (every ``value``-th of each stack), keeping the prefix cache."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    frequency = 1 if value is True else int(value)
    if frequency < 1:
        raise ValueError(f"gradient_checkpointing must be True or a positive integer, got {value!r}")
    # Non-reentrant: the expert reads the prefix keys through the cache, not through a layer output, and a reentrant
    # checkpoint runs the layer without autograd, so their gradient would be lost.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    module: Any
    for module in model.modules():
        if isinstance(module, GradientCheckpointingLayer):
            # The prefix caches make the replay of a layer safe (PrefixCache, ExpertPrefixCache).
            module._can_checkpoint_with_cache = True
        elif getattr(module, "gradient_checkpointing", False):
            # A model-level flag makes transformers turn the VLM's use_cache off (utils/generic.py), and the
            # expert would get no prefix. The layers checkpoint on their own flags.
            module.gradient_checkpointing = False
    if frequency > 1:
        for module in model.modules():
            if isinstance(module, nn.ModuleList):
                layers = [layer for layer in module if isinstance(layer, GradientCheckpointingLayer)]
                layer: Any
                for index, layer in enumerate(layers):
                    layer.gradient_checkpointing = index % frequency == 0
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "use_cache"):
        config.use_cache = False


def apply_freezing(model: Any, options: PI05Options) -> None:
    vlm = model.model.vlm
    if options.train_expert_only:
        vlm.requires_grad_(False)
    elif options.freeze_vision_encoder:
        vlm.vision_tower.requires_grad_(False)


def load_pi05_model(model_path_or_name: str, config, *, dtype: torch.dtype, attn_implementation: str | None):
    """``PI05ForConditionalGeneration.from_pretrained`` with ``config``, refusing a checkpoint that does not fit it."""
    from transformers import PI05ForConditionalGeneration

    loaded: Any = PI05ForConditionalGeneration.from_pretrained(
        model_path_or_name,
        config=config,
        dtype=dtype,
        attn_implementation=attn_implementation,
        output_loading_info=True,
    )
    model, info = loaded
    report = {
        kind: sorted(str(key) for key in info.get(kind) or ())
        for kind in ("missing_keys", "unexpected_keys", "mismatched_keys")
    }
    # The load's outcome, for a run's log and for a caller holding the model: the line a smoke check reads.
    model._arctic_load_report = {"resolved": PI05_MODEL_TYPE, **report}
    logger.info(
        "pi05 loader: resolved=%s missing_keys=%d unexpected_keys=[%s]",
        PI05_MODEL_TYPE,
        len(report["missing_keys"]),
        ", ".join(report["unexpected_keys"]),
    )
    problems = {kind: keys for kind, keys in report.items() if keys}
    if problems:
        detail = "; ".join(f"{kind} {keys[:5]}{' ...' if len(keys) > 5 else ''}" for kind, keys in problems.items())
        raise ValueError(
            f"pi05 checkpoint {model_path_or_name!r} does not match PI05ForConditionalGeneration: {detail}"
        )
    return model


def load_pi05_adapter(model: nn.Module, adapter_dir: str, *, is_trainable: bool = False) -> Any:
    """``model`` wrapped with the LoRA adapter this loader's training saved in ``adapter_dir``, every tensor placed.

    Use this, not ``PeftModel.from_pretrained``: at peft 0.21.3 that applies transformers' pi0 renames to the
    adapter's names (``set_peft_model_state_dict``, utils/save_and_load.py:589-599), and the unanchored
    ``action_in_proj -> embed_action_time.action_in_proj`` rename (conversion_mapping.py, ``"pi0"``) turns
    ``embed_action_time.action_in_proj`` into a name no module has, so that adapter is left at its initialization
    with only a warning. The adapter is PEFT's own format (``adapter_config.json`` and ``adapter_model.safetensors``
    named ``base_model.model.<module>.lora_{A,B}.weight``); this loads it by those names and refuses any adapter
    tensor that has no place, or any place left without a tensor.
    """
    from peft import PeftConfig
    from peft import get_peft_model
    from peft.utils import load_peft_weights

    config = PeftConfig.from_pretrained(adapter_dir)
    config.inference_mode = not is_trainable
    peft_model = get_peft_model(model, config)
    saved = load_peft_weights(adapter_dir, device="cpu")
    state = {re.sub(r"\.(lora_[AB])\.weight$", r".\1.default.weight", name): tensor for name, tensor in saved.items()}
    adapters = {name for name, _ in peft_model.named_parameters() if ".lora_A." in name or ".lora_B." in name}
    unplaced, empty = sorted(set(state) - adapters), sorted(adapters - set(state))
    if unplaced or empty:
        raise ValueError(f"pi05 adapter {adapter_dir!r} does not fit the model: unplaced {unplaced}, empty {empty}")
    peft_model.load_state_dict(state, strict=False)
    peft_model.requires_grad_(False)
    if is_trainable:
        for name, parameter in peft_model.named_parameters():
            parameter.requires_grad_(name in adapters)
    return peft_model


# A literal, not PI05_MODEL_TYPE: tests/inference/streaming/test_chat_models.py reads
# the registered loader names from the source.
@register_loader("pi05", options=PI05Options, validate_spec=_validate_spec)
def load_pi05(ctx: LoaderContext) -> LoadedModel:
    options = PI05Options.model_validate(ctx.spec.loader_options)
    config = resolve_pi05_config(ctx.spec.model_path_or_name)
    model = load_pi05_model(
        ctx.spec.model_path_or_name,
        config,
        dtype=getattr(torch, ctx.spec.dtype),
        attn_implementation=ctx.spec.attn_implementation,
    )
    install_flow_training(model)
    apply_freezing(model, options)
    applied = set()
    if ctx.spec.patches.gradient_checkpointing:
        enable_gradient_checkpointing(model, ctx.spec.patches.gradient_checkpointing)
        applied.add("gradient_checkpointing")
    return LoadedModel(model=model, applied_patches=frozenset(applied))
