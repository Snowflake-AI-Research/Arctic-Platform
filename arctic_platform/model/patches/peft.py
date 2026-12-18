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
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from arctic_platform.common.config import validate_peft_config
from arctic_platform.common.peft import GDN_QKV_FUSED_TARGET
from arctic_platform.common.peft import GDN_QKV_SEPARATE_TARGETS
from arctic_platform.common.peft import validate_gdn_qkv_target_modules
from arctic_platform.model.implementations.moe.vlm import get_vision_encoder
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.patch import register_patch

_GDN_QKV_LORA_HOOK_ATTR = "_ap_gdn_qkv_lora_hook"


def is_fp8_lora_dtype(dtype: Any) -> bool:
    return dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def model_has_fp8_weights(model: nn.Module) -> bool:
    return any(is_fp8_lora_dtype(param.dtype) for _, param in model.named_parameters())


def is_peft_lora_param(name: str, param: Any) -> bool:
    """Return whether this is a trainable LoRA A/B adapter parameter."""
    return bool(getattr(param, "requires_grad", False)) and (".lora_A." in name or ".lora_B." in name)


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


def install_unfused_expert_lora_activation() -> int:
    """Avoid materializing a fused ``[experts, out, in]`` LoRA delta."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return 0
    if getattr(ParamWrapper, "_ap_skip_fused_expert_delta", False):
        return 1

    from contextlib import contextmanager

    original = ParamWrapper._activate_lora
    ParamWrapper._ap_activate_lora_original = original

    @contextmanager
    def activate_lora(self, active_adapters):
        if getattr(self, "num_experts", 1) > 1:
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
        if parameter_name not in ("w1", "w2", "w3") or getattr(module, "num_experts", 1) <= 1:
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


class _GdnQkvProjectionSlice(nn.Linear):
    """Non-owning view over one Q, K, or V output slice of a fused GDN ``in_proj_qkv`` projection.

    Subclasses ``nn.Linear`` so PEFT attaches standard LoRA ``Linear`` adapters under
    ``in_proj_q``, ``in_proj_k``, and ``in_proj_v`` while keeping ``in_proj_qkv.weight`` as the
    sole base parameter (preserving HF export, FP8 blockwise storage, and bit-exact step-0 parity).
    """

    def __init__(self, fused_qkv: nn.Linear, start: int, end: int) -> None:
        nn.Module.__init__(self)
        self.in_features = fused_qkv.in_features
        self.out_features = end - start
        self._slice_start = start
        self._slice_end = end
        # Bypass nn.Module.__setattr__ so fused_qkv is not registered as a child submodule.
        self.__dict__["_fused_qkv"] = fused_qkv
        self.register_parameter("bias", None)

    @property
    def weight(self) -> torch.Tensor:  # type: ignore[override]
        fused_qkv: nn.Linear = self.__dict__["_fused_qkv"]
        return fused_qkv.weight[self._slice_start : self._slice_end]

    @property
    def _slice_bias(self) -> torch.Tensor | None:
        fused_qkv: nn.Linear = self.__dict__["_fused_qkv"]
        fused_bias = getattr(fused_qkv, "bias", None)
        if fused_bias is None:
            return None
        return fused_bias[self._slice_start : self._slice_end]

    def forward(self, input: torch.Tensor, *, base_slice: torch.Tensor | None = None) -> torch.Tensor:
        if base_slice is not None:
            return base_slice
        return F.linear(input, self.weight, self._slice_bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"slice=[{self._slice_start}:{self._slice_end}]"
        )


class _GdnQkvLoraHook:
    """Forward hook on fused ``in_proj_qkv`` that adds separate Q/K/V LoRA slice outputs."""

    def __init__(self, linear_attn: nn.Module, key_dim: int, value_dim: int) -> None:
        self.linear_attn = linear_attn
        self.split_sizes = [key_dim, key_dim, value_dim]

    def __call__(self, module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        q_mod = getattr(self.linear_attn, "in_proj_q", None)
        k_mod = getattr(self.linear_attn, "in_proj_k", None)
        v_mod = getattr(self.linear_attn, "in_proj_v", None)
        if q_mod is None and k_mod is None and v_mod is None:
            return output
        hidden_states = args[0]
        q_base, k_base, v_base = torch.split(output, self.split_sizes, dim=-1)
        q = q_mod(hidden_states, base_slice=q_base) if q_mod is not None else q_base
        k = k_mod(hidden_states, base_slice=k_base) if k_mod is not None else k_base
        v = v_mod(hidden_states, base_slice=v_base) if v_mod is not None else v_base
        return torch.cat((q, k, v), dim=-1)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _resolve_gdn_qkv_dims(module: nn.Module, module_name: str) -> tuple[int, int] | None:
    """Return ``(key_dim, value_dim)`` for a GatedDeltaNet module with fused ``in_proj_qkv``."""
    in_proj_qkv = getattr(module, "in_proj_qkv", None)
    if not isinstance(in_proj_qkv, nn.Linear):
        return None

    key_dim = _positive_int(getattr(module, "key_dim", None))
    if key_dim is None:
        num_k_heads = _positive_int(getattr(module, "num_k_heads", None))
        if num_k_heads is None:
            num_k_heads = _positive_int(getattr(module, "num_heads", None))
        head_k_dim = _positive_int(getattr(module, "head_k_dim", None))
        if num_k_heads is not None and head_k_dim is not None:
            key_dim = num_k_heads * head_k_dim

    value_dim = _positive_int(getattr(module, "value_dim", None))
    if value_dim is None:
        num_v_heads = _positive_int(getattr(module, "num_v_heads", None))
        head_v_dim = _positive_int(getattr(module, "head_v_dim", None))
        if num_v_heads is not None and head_v_dim is not None:
            value_dim = num_v_heads * head_v_dim

    if key_dim is None or value_dim is None:
        return None

    expected_out = 2 * key_dim + value_dim
    if in_proj_qkv.out_features != expected_out:
        raise ValueError(
            f"GatedDeltaNet module {module_name!r} has in_proj_qkv.out_features={in_proj_qkv.out_features}, "
            f"expected 2 * key_dim ({key_dim}) + value_dim ({value_dim}) = {expected_out}"
        )
    return key_dim, value_dim


def _as_peft_matcher_config(peft_config: Any) -> Any:
    if isinstance(peft_config, dict):
        return SimpleNamespace(
            target_modules=peft_config.get("target_modules"),
            exclude_modules=peft_config.get("exclude_modules"),
            modules_to_save=peft_config.get("modules_to_save"),
            layers_to_transform=peft_config.get("layers_to_transform"),
            layers_pattern=peft_config.get("layers_pattern"),
            target_parameters=peft_config.get("target_parameters"),
        )
    return peft_config


def prepare_separate_gdn_qkv_lora(model: nn.Module, peft_config: Any) -> int:
    """Attach virtual ``in_proj_{q,k,v}`` slice projections on GDN blocks when targeted separately.

    Keeping ``in_proj_qkv`` intact as a single frozen base GEMM preserves base checkpoint layout,
    block-FP8 compatibility, and bit-exact step-0 numerics while letting PEFT train independent
    LoRA adapters for Q, K, and/or V that match vLLM's 4-slice ``in_proj_qkvz`` layout.
    """
    matcher_config = _as_peft_matcher_config(peft_config)
    target_modules = getattr(matcher_config, "target_modules", None)
    validate_gdn_qkv_target_modules(target_modules)
    if target_modules is None or target_modules == "all-linear":
        return 0

    from peft.tuners.tuners_utils import check_target_module_exists

    gdn_modules: list[tuple[str, nn.Module, int, int]] = []
    for name, module in model.named_modules():
        dims = _resolve_gdn_qkv_dims(module, name)
        if dims is not None:
            gdn_modules.append((name, module, dims[0], dims[1]))

    prepared = 0
    for prefix, module, key_dim, value_dim in gdn_modules:
        fused_key = f"{prefix}.{GDN_QKV_FUSED_TARGET}" if prefix else GDN_QKV_FUSED_TARGET
        fused_matched = bool(check_target_module_exists(matcher_config, fused_key))

        slice_bounds = {
            "in_proj_q": (0, key_dim),
            "in_proj_k": (key_dim, 2 * key_dim),
            "in_proj_v": (2 * key_dim, 2 * key_dim + value_dim),
        }
        matched_slices = [
            slice_name
            for slice_name in GDN_QKV_SEPARATE_TARGETS
            if check_target_module_exists(matcher_config, f"{prefix}.{slice_name}" if prefix else slice_name)
        ]
        if not matched_slices:
            continue
        if fused_matched:
            if isinstance(target_modules, str):
                # A broad regex (e.g. ".*in_proj.*") matches fused in_proj_qkv; keep fused behavior.
                continue
            raise ValueError(
                f"peft_config.target_modules cannot target both fused {GDN_QKV_FUSED_TARGET!r} "
                f"and separate GDN projections ({matched_slices})"
            )

        fused_qkv = module.in_proj_qkv
        assert isinstance(fused_qkv, nn.Linear)
        for slice_name in matched_slices:
            existing = getattr(module, slice_name, None)
            if existing is not None and not isinstance(existing, _GdnQkvProjectionSlice):
                raise ValueError(
                    f"Cannot attach separate GDN LoRA slice {slice_name!r} on {prefix!r}: "
                    f"attribute already exists ({type(existing).__name__})"
                )
            if existing is None:
                start, end = slice_bounds[slice_name]
                setattr(module, slice_name, _GdnQkvProjectionSlice(fused_qkv, start, end))

        if _GDN_QKV_LORA_HOOK_ATTR not in fused_qkv.__dict__:
            handle = fused_qkv.register_forward_hook(_GdnQkvLoraHook(module, key_dim, value_dim))
            fused_qkv.__dict__[_GDN_QKV_LORA_HOOK_ATTR] = handle
        prepared += 1
    return prepared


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

    import peft

    config_class = _resolve_peft_config_class(peft, peft_config)
    supports_exclude = "exclude_modules" in {field.name for field in dataclasses.fields(config_class)}
    peft_config = exclude_vision_encoder(model, peft_config, supports_exclude_modules=supports_exclude)
    config = config_class(**peft_config)
    prepare_separate_gdn_qkv_lora(model, config)
    if model_has_fp8_weights(model):
        model = peft.get_peft_model(model, config, autocast_adapter_dtype=False)
        cast_trainable_params_off_fp8(model, optimization_dtype)
    else:
        model = peft.get_peft_model(model, config)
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
