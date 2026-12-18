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
"""PEFT wrapping after model patches and before optimizer construction."""

from __future__ import annotations

import dataclasses
import re
import threading
from contextlib import contextmanager
from typing import Any
from typing import Literal

import torch
from torch import nn

from arctic_platform.common.config import validate_peft_config
from arctic_platform.model.implementations.moe.vlm import get_vision_encoder
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.patch import register_patch

# Tinker-style routed-expert LoRA factor sharing: share the residual-stream
# side across experts (`A` on gate/up `w1`/`w3`, `B` on down `w2`).
SHARED_EXPERT_LORA_FACTOR: dict[str, Literal["A", "B"]] = {
    "w1": "A",
    "w3": "A",
    "w2": "B",
}
_SHARED_EXPERT_LORA_STATE = threading.local()


def is_fp8_lora_dtype(dtype: Any) -> bool:
    return dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def model_has_fp8_weights(model: nn.Module) -> bool:
    return any(is_fp8_lora_dtype(param.dtype) for _, param in model.named_parameters())


def is_peft_lora_param(name: str, param: Any) -> bool:
    """Return whether this is a trainable LoRA A/B adapter parameter."""
    return bool(getattr(param, "requires_grad", False)) and (".lora_A." in name or ".lora_B." in name)


def is_shared_expert_lora_param(param: Any) -> bool:
    """Return whether this parameter is an expert-shared LoRA factor."""
    return bool(getattr(param, "_ap_shared_expert_lora", False))


def cast_trainable_params_off_fp8(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Cast trainables before optimizer construction, preserving frozen FP8 weights and parameter ties."""
    dtype = torch.bfloat16 if dtype is None else dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("FP8 PEFT optimization_dtype must be float16, bfloat16, or float32")
    count = 0
    for _, param in model.named_parameters():
        if not param.requires_grad or param.dtype == dtype:
            continue
        param.data = param.data.to(dtype=dtype)
        count += 1
    return count


def cast_lora_adapters_off_fp8(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Compatibility entry point; includes trainable biases, modules_to_save and other adapter types."""
    return cast_trainable_params_off_fp8(model, dtype)


@contextmanager
def _shared_expert_lora_context(enabled: bool):
    prev_enabled = getattr(_SHARED_EXPERT_LORA_STATE, "enabled", False)
    prev_count = getattr(_SHARED_EXPERT_LORA_STATE, "wrapped_count", 0)
    state = {"wrapped_count": 0}
    _SHARED_EXPERT_LORA_STATE.enabled = enabled
    _SHARED_EXPERT_LORA_STATE.wrapped_count = 0
    try:
        yield state
        state["wrapped_count"] = _SHARED_EXPERT_LORA_STATE.wrapped_count
    finally:
        _SHARED_EXPERT_LORA_STATE.enabled = prev_enabled
        _SHARED_EXPERT_LORA_STATE.wrapped_count = prev_count


def _unpack_shared_expert_ab(
    module: Any, adapter_name: str, shared_factor: Literal["A", "B"]
) -> tuple[torch.Tensor, torch.Tensor]:
    weight_a = module.lora_A[adapter_name].weight
    weight_b = module.lora_B[adapter_name].weight
    num_experts = module.num_experts
    if shared_factor == "A":
        a_3d = weight_a.unsqueeze(0).expand(num_experts, -1, -1)
        b_3d = weight_b.reshape(weight_b.shape[0], -1, num_experts).permute(2, 0, 1)
    else:
        a_3d = weight_a.reshape(num_experts, -1, weight_a.shape[-1])
        b_3d = weight_b.unsqueeze(0).expand(num_experts, -1, -1)
    return a_3d, b_3d


def install_shared_expert_lora_support() -> int:
    """Enable Tinker-style shared LoRA factors on PEFT 3-D expert ParamWrappers."""
    try:
        from peft.tuners.lora.layer import ALLOWED_COMPUTE_DTYPES
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return 0
    if getattr(ParamWrapper, "_ap_shared_expert_lora_patched", False):
        return 1

    original_update_layer = ParamWrapper.update_layer
    original_get_delta_factors = ParamWrapper.get_delta_factors
    original_get_delta_weight = ParamWrapper.get_delta_weight

    def update_layer(self, adapter_name, r, lora_alpha, config, **kwargs):
        sharing_enabled = bool(getattr(_SHARED_EXPERT_LORA_STATE, "enabled", False))
        is_3d_param = getattr(self, "_param_ndim", 0) == 3
        if sharing_enabled and is_3d_param:
            parameter_name = getattr(self, "parameter_name", None)
            if parameter_name not in SHARED_EXPERT_LORA_FACTOR:
                raise ValueError(
                    f"share_expert_lora_factors supports only {sorted(SHARED_EXPERT_LORA_FACTOR)}, "
                    f"got 3-D target parameter {parameter_name!r}"
                )
            init_lora_weights = getattr(config, "init_lora_weights", True)
            if isinstance(init_lora_weights, str) and init_lora_weights.lower() != "gaussian":
                raise ValueError(f"share_expert_lora_factors does not support init_lora_weights={init_lora_weights!r}")

        original_update_layer(self, adapter_name, r, lora_alpha, config, **kwargs)
        if not sharing_enabled or not is_3d_param:
            return

        shared_factor = SHARED_EXPERT_LORA_FACTOR[self.parameter_name]
        self._ap_shared_expert_factor = shared_factor
        if shared_factor == "A":
            old_linear = self.lora_A[adapter_name]
            new_linear = nn.Linear(self.in_features, r, bias=False, device="meta")
            new_linear.weight = nn.Parameter(
                old_linear.weight.detach()[:r].clone(),
                requires_grad=old_linear.weight.requires_grad,
            )
            new_linear.weight._ap_shared_expert_lora = True
            new_linear.weight._ap_shared_expert_num_local_experts = int(self.num_experts)
            self.lora_A[adapter_name] = new_linear
        else:
            old_linear = self.lora_B[adapter_name]
            new_linear = nn.Linear(r, self.out_features, bias=old_linear.bias is not None, device="meta")
            new_linear.weight = nn.Parameter(
                old_linear.weight.detach()[:, :r].clone(),
                requires_grad=old_linear.weight.requires_grad,
            )
            if old_linear.bias is not None:
                new_linear.bias = nn.Parameter(
                    old_linear.bias.detach().clone(),
                    requires_grad=old_linear.bias.requires_grad,
                )
            new_linear.weight._ap_shared_expert_lora = True
            new_linear.weight._ap_shared_expert_num_local_experts = int(self.num_experts)
            self.lora_B[adapter_name] = new_linear
        _SHARED_EXPERT_LORA_STATE.wrapped_count = getattr(_SHARED_EXPERT_LORA_STATE, "wrapped_count", 0) + 1

    def get_delta_factors(self, adapter_name):
        shared_factor = getattr(self, "_ap_shared_expert_factor", None)
        if shared_factor is None:
            return original_get_delta_factors(self, adapter_name)
        a_3d, b_3d = _unpack_shared_expert_ab(self, adapter_name, shared_factor)
        if not self._did_swap_in_out_features:
            lhs, rhs = a_3d.transpose(-2, -1), b_3d.transpose(-2, -1)
        else:
            lhs, rhs = b_3d, a_3d
        param = self.get_param()
        return lhs.to(param.dtype), rhs.to(param.dtype), self.scaling[adapter_name]

    def get_delta_weight(self, adapter_name, *args, **kwargs):
        shared_factor = getattr(self, "_ap_shared_expert_factor", None)
        if shared_factor is None:
            return original_get_delta_weight(self, adapter_name, *args, **kwargs)
        a_3d, b_3d = _unpack_shared_expert_ab(self, adapter_name, shared_factor)
        if not self._did_swap_in_out_features:
            delta_weight = torch.bmm(a_3d.transpose(-2, -1), b_3d.transpose(-2, -1)) * self.scaling[adapter_name]
        else:
            delta_weight = torch.bmm(b_3d, a_3d) * self.scaling[adapter_name]
        param = self.get_param()
        if param.dtype in ALLOWED_COMPUTE_DTYPES:
            delta_weight = delta_weight.to(param.device, param.dtype)
        else:
            delta_weight = delta_weight.to(param.device)
        return delta_weight

    ParamWrapper._ap_update_layer_original = original_update_layer
    ParamWrapper._ap_get_delta_factors_original = original_get_delta_factors
    ParamWrapper._ap_get_delta_weight_original = original_get_delta_weight
    ParamWrapper.update_layer = update_layer
    ParamWrapper.get_delta_factors = get_delta_factors
    ParamWrapper.get_delta_weight = get_delta_weight
    ParamWrapper._ap_shared_expert_lora_patched = True
    return 1


def install_unfused_expert_lora_activation() -> int:
    """Avoid materializing a fused ``[experts, out, in]`` LoRA delta."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return 0
    if getattr(ParamWrapper, "_ap_skip_fused_expert_delta", False):
        return 1

    original = ParamWrapper._activate_lora
    ParamWrapper._ap_activate_lora_original = original

    @contextmanager
    def activate_lora(self, active_adapters):
        if getattr(self, "num_experts", 1) > 1 or getattr(self, "_param_ndim", 0) == 3:
            yield
            return
        with original(self, active_adapters):
            yield

    ParamWrapper._activate_lora = activate_lora
    ParamWrapper._ap_skip_fused_expert_delta = True
    return 1


def attach_unfused_expert_lora_factors(model: nn.Module) -> int:
    """Attach expert LoRA A/B factors to AP grouped-expert modules."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return 0

    attached = 0
    for module in model.modules():
        if not isinstance(module, ParamWrapper):
            continue
        parameter_name = getattr(module, "parameter_name", None)
        if parameter_name not in ("w1", "w2", "w3") or (
            getattr(module, "num_experts", 1) <= 1 and getattr(module, "_param_ndim", 0) != 3
        ):
            continue
        adapter = getattr(module, "active_adapter", "default")
        if isinstance(adapter, (list, tuple)):
            if len(adapter) > 1:
                raise NotImplementedError(
                    f"unfused expert LoRA supports one active adapter, got {list(adapter)} on {parameter_name}"
                )
            adapter = adapter[0] if adapter else "default"
        if adapter not in module.lora_A or adapter not in module.lora_B:
            continue
        base = module.get_base_layer()
        factors = getattr(base, "_ap_lora_ab", None)
        if factors is None:
            factors = {}
            base._ap_lora_ab = factors
        factors[parameter_name] = (
            module.lora_A[adapter].weight,
            module.lora_B[adapter].weight,
            int(module.r[adapter]),
            float(module.scaling[adapter]),
        )
        attached += 1
    return attached


def _resolve_peft_config_class(peft_module: Any, peft_config: dict[str, Any]) -> Any:
    validate_peft_config(peft_config)
    peft_type = peft_config.get("peft_type")
    registry = getattr(peft_module, "PEFT_TYPE_TO_CONFIG_MAPPING", {})
    if peft_type in registry:
        return registry[peft_type]
    config_class_name = f"{peft_type}Config"
    if not hasattr(peft_module, config_class_name):
        raise ValueError(f"Unsupported PEFT type {peft_type!r}: peft.{config_class_name} is not available")
    return getattr(peft_module, config_class_name)


_LEADING_GLOBAL_FLAGS = re.compile(r"\(\?([aiLmsux]+)\)")


def _nestable(pattern: str) -> str:
    """``pattern`` as one group that can sit inside another regex: its leading global inline flags (``(?i)``),
    which Python only accepts at the start of a whole pattern, become the group's scoped flags."""
    flags = _LEADING_GLOBAL_FLAGS.match(pattern)
    if flags:
        return f"(?{flags.group(1)}:{pattern[flags.end():]})"
    return f"(?:{pattern})"


def vision_exclusion(prefix: str) -> str:
    """The ``exclude_modules`` regex for the vision tower at ``prefix``: the module and everything under it."""
    return f"(?:{re.escape(prefix)}(?:\\..*)?)"


def vision_exclusion_prefix(exclude_modules: Any) -> str | None:
    """The vision tower prefix when ``exclude_modules`` is exactly ``vision_exclusion(prefix)``, else None.

    ``exclude_vision_encoder`` adds that exclusion to every adapter of a model with a media spec; a caller comparing
    an adapter's config with the one it asked for (the correctness harness) reads the two alike through this.
    """
    head, tail = "(?:", vision_exclusion("")[len("(?:") :]
    if (
        not isinstance(exclude_modules, str)
        or not exclude_modules.startswith(head)
        or not exclude_modules.endswith(tail)
    ):
        return None
    prefix = re.sub(r"\\(.)", r"\1", exclude_modules[len(head) : len(exclude_modules) - len(tail)])
    return prefix if prefix and vision_exclusion(prefix) == exclude_modules else None


def exclude_vision_encoder(
    model: nn.Module, peft_config: dict[str, Any], *, supports_exclude_modules: bool = True
) -> dict[str, Any]:
    """Return ``peft_config`` so that no adapter lands on the vision encoder.

    For a model type with a media spec (``common.packing.media_spec``, the models this repo trains on images and
    video), adapters train the language model only; the vision tower stays frozen whatever the targets. Text-only
    models, and vision models with no media spec, get ``peft_config`` back unchanged, as before media specs.

    A PEFT type with ``exclude_modules`` (LoRA) gets the vision prefix there. PEFT matches a string
    ``exclude_modules`` as a full-name regex and a list by name suffix, so a caller's exclusion is folded into one
    regex alongside the vision prefix, its leading inline flags scoped to its own group. A PEFT type without
    ``exclude_modules`` (``supports_exclude_modules=False``, as VeRA) gets the prefix excluded from its
    ``target_modules`` instead, which PEFT matches the same way; ``"all-linear"`` cannot be narrowed so and is
    refused. PEFT does not apply ``exclude_modules`` to ``target_parameters``, so a suffix that also matches vision
    parameters is replaced by the full names of its language-model matches.
    """
    from arctic_platform.common.packing.media_spec import media_spec_for

    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if media_spec_for(model_type or "") is None:
        return peft_config
    vision = get_vision_encoder(model)
    if vision is None:
        return peft_config
    prefix = next((name for name, module in model.named_modules() if module is vision), None)
    if not prefix:
        return peft_config
    if supports_exclude_modules:
        patterns = [vision_exclusion(prefix)]
        excluded = peft_config.get("exclude_modules")
        if isinstance(excluded, str):
            patterns.append(_nestable(excluded))
        elif excluded:
            # ``LoraConfig.to_dict()`` gives a set; sort it so every rank builds (and saves) the same regex.
            names = sorted(excluded) if isinstance(excluded, (set, frozenset)) else excluded
            patterns.extend(rf"(?:(?:.*\.)?{re.escape(name)})" for name in names)
        peft_config = {**peft_config, "exclude_modules": "|".join(patterns)}
    else:
        peft_config = {**peft_config, "target_modules": _targets_outside(peft_config.get("target_modules"), prefix)}
    targets = peft_config.get("target_parameters")
    if targets:
        # PEFT's own match for target_parameters: the full name, or a suffix after a dot.
        matched = [
            name
            for name, _ in model.named_parameters()
            if any(name == target or name.endswith(f".{target}") for target in targets)
        ]
        kept = [name for name in matched if not name.startswith(f"{prefix}.")]
        if len(kept) < len(matched):
            if not kept:
                raise ValueError(f"peft.target_parameters={list(targets)} only match the frozen vision tower {prefix}")
            peft_config["target_parameters"] = kept
    return peft_config


def _targets_outside(target_modules: Any, prefix: str) -> Any:
    """``target_modules`` as one full-name regex that matches what it matched, except under ``prefix``."""
    if target_modules is None:
        return None
    if target_modules == "all-linear":
        raise ValueError(
            'peft.target_modules="all-linear" would reach the frozen vision tower, and this PEFT type has no'
            " exclude_modules to keep it out: name the language-model modules to target"
        )
    if isinstance(target_modules, str):
        targets = _nestable(target_modules)
    else:
        names = sorted(target_modules) if isinstance(target_modules, (set, frozenset)) else list(target_modules)
        # PEFT matches a list entry as the full name or a suffix after a dot.
        targets = "(?:" + "|".join(rf"(?:.*\.)?{re.escape(name)}" for name in names) + ")"
    return rf"(?!{re.escape(prefix)}(?:\.|$)){targets}"


def apply_peft(
    model: nn.Module,
    peft_config: dict[str, Any] | None,
    *,
    optimization_dtype: torch.dtype | None = None,
) -> nn.Module:
    """Wrap a model with PEFT and enable backward through frozen input embeddings.

    ``peft_type`` accepts PEFT's canonical registry names (e.g. ``LORA``) and
    legacy config-class names (e.g. ``Lora``). FP8 bases disable PEFT's adapter autocast and cast all trainable
    tensors to ``optimization_dtype`` (default bf16) before optimizer flat buffers are built.
    A model with a media spec gets no adapters on its vision encoder, whatever the targets (see
    ``exclude_vision_encoder``).
    Expert integration is installed by the registered patch after PEFT wraps the
    fully transformed model.
    """
    validate_peft_config(peft_config)
    if peft_config is None:
        return model

    share_expert_lora_factors = peft_config.get("share_expert_lora_factors", False)
    if not isinstance(share_expert_lora_factors, bool):
        raise ValueError("peft_config.share_expert_lora_factors must be a bool")
    if share_expert_lora_factors and not peft_config.get("target_parameters"):
        raise ValueError("peft_config.share_expert_lora_factors requires non-empty target_parameters")

    import peft

    peft_kwargs = {k: v for k, v in peft_config.items() if k != "share_expert_lora_factors"}
    config_class = _resolve_peft_config_class(peft, peft_kwargs)
    supports_exclude = "exclude_modules" in {field.name for field in dataclasses.fields(config_class)}
    peft_kwargs = exclude_vision_encoder(model, peft_kwargs, supports_exclude_modules=supports_exclude)
    config = config_class(**peft_kwargs)
    if share_expert_lora_factors:
        install_shared_expert_lora_support()
    with _shared_expert_lora_context(share_expert_lora_factors) as shared_state:
        if model_has_fp8_weights(model):
            model = peft.get_peft_model(model, config, autocast_adapter_dtype=False)
            cast_trainable_params_off_fp8(model, optimization_dtype)
        else:
            model = peft.get_peft_model(model, config)
    if share_expert_lora_factors and shared_state["wrapped_count"] == 0:
        raise ValueError("peft_config.share_expert_lora_factors is True, but no 3-D expert parameters were wrapped")
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    from arctic_platform.model.patches.tiled_mlp import register_tiled_mlp_peft_parameter_wrappers

    register_tiled_mlp_peft_parameter_wrappers(model)
    return model


@register_patch("peft")
def apply_peft_patch(model: nn.Module, ctx: LoaderContext) -> nn.Module:
    dtype = torch.bfloat16 if ctx.spec.dtype == "auto" else getattr(torch, ctx.spec.dtype)
    # Experts with ``unfused_expert_lora`` add the A/B factors themselves, at any base dtype.
    unfused = model_has_fp8_weights(model) or any(
        getattr(module, "unfused_expert_lora", False) for module in model.modules()
    )
    wrapped = apply_peft(model, ctx.spec.patches.peft, optimization_dtype=dtype)
    peft_config = ctx.spec.patches.peft or {}
    if unfused and peft_config.get("target_parameters"):
        install_unfused_expert_lora_activation()
        attached = attach_unfused_expert_lora_factors(wrapped)
        if attached == 0:
            raise RuntimeError("peft.target_parameters is set but no expert LoRA factors were attached")

    ep_size = ctx.spec.parallelism.expert_parallel
    if ep_size > 1 and peft_config.get("target_parameters"):
        from arctic_platform.model.implementations.moe.deepspeed_integration import (
            tag_expert_lora_adapters_for_deepspeed,
        )

        tag_expert_lora_adapters_for_deepspeed(wrapped, f"ep_size_{ep_size}")
    return wrapped
