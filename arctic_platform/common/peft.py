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
"""Validation for the LoRA config subset accepted by weight sync."""

from __future__ import annotations

import re
from typing import Any

INKLING2_EXPERT_LORA_METADATA = "arctic_inkling2_expert_lora_v1"
_INKLING2_EXPERT_LORA_NAME = re.compile(r"(.*\.experts)\.(w[123])\.lora_([AB])\.weight")


def reshape_expert_lora(local: Any, kind: str, rank: int, *, label: str) -> Any:
    """Unflatten PEFT's expert factors to per-expert matrices."""
    if kind not in ("A", "B"):
        raise ValueError(f"kind must be 'A' or 'B', got {kind!r} ({label})")
    if rank <= 0:
        raise ValueError(f"expert LoRA rank must be positive, got {rank} ({label})")
    if local.ndim != 2:
        raise ValueError(f"expected expert LoRA to be 2-D flat, got {tuple(local.shape)} ({label})")
    if kind == "A":
        if local.shape[0] % rank:
            raise ValueError(f"lora_A dim0={local.shape[0]} not divisible by r={rank} ({label})")
        return local.view(local.shape[0] // rank, rank, local.shape[1])
    if local.shape[1] % rank:
        raise ValueError(f"lora_B dim1={local.shape[1]} not divisible by r={rank} ({label})")
    return local.view(local.shape[0], rank, local.shape[1] // rank).permute(2, 0, 1).contiguous()


def inkling2_served_lora_tensors(tensors):
    """Pack Inkling 2's gate and up expert factors into vLLM's interleaved layout."""
    import torch
    import torch.nn.functional as F

    pending = {}
    for name, tensor in tensors:
        match = _INKLING2_EXPERT_LORA_NAME.fullmatch(name)
        if match is None:
            yield name, tensor
            continue
        prefix, projection, kind = match.groups()
        if projection == "w2":
            yield f"{prefix}.w2_weight.lora_{kind}.weight", tensor
            continue
        factors = pending.setdefault(prefix, {})
        factors[projection, kind] = tensor
        if len(factors) == 4:
            factors = pending.pop(prefix)
            rank = factors["w1", "A"].shape[1]
            gate, up = F.pad(factors["w1", "B"], (0, rank)), F.pad(factors["w3", "B"], (rank, 0))
            yield f"{prefix}.w13_weight.lora_A.weight", torch.cat((factors["w1", "A"], factors["w3", "A"]), 1)
            yield f"{prefix}.w13_weight.lora_B.weight", torch.stack((gate, up), 2).flatten(1, 2)
    if pending:
        raise ValueError(f"Inkling2 expert LoRA needs adapters on both w1 and w3: {sorted(pending)}")


PEFT_LORA_DEFAULT_R = 8
PEFT_LORA_DEFAULT_ALPHA = 8
PEFT_LORA_DEFAULT_DROPOUT = 0.0
PEFT_LORA_DEFAULT_BIAS = "none"
SUPPORTED_LORA_PEFT_CONFIG_KEYS = frozenset(
    {
        "peft_type",
        "task_type",
        "r",
        "lora_alpha",
        "lora_dropout",
        "bias",
        "target_modules",
        "target_parameters",
    }
)


def normalize_lora_peft_config(
    peft_config: dict[str, Any],
    *,
    location: str = "peft_config",
) -> dict[str, Any]:
    """Validate and normalize the LoRA subset supported by weight sync."""
    if not isinstance(peft_config, dict):
        raise ValueError(f"{location} must be an object, got {peft_config!r}")

    unsupported = sorted(set(peft_config) - SUPPORTED_LORA_PEFT_CONFIG_KEYS)
    if unsupported:
        supported = sorted(SUPPORTED_LORA_PEFT_CONFIG_KEYS)
        raise ValueError(f"{location} contains unsupported field(s): {unsupported}. Supported fields: {supported}")

    peft_type = peft_config.get("peft_type")
    if peft_type != "Lora":
        raise ValueError(f"{location}.peft_type must be 'Lora', got {peft_type!r}")

    task_type = peft_config.get("task_type", "CAUSAL_LM")
    if task_type != "CAUSAL_LM":
        raise ValueError(f"{location}.task_type must be 'CAUSAL_LM', got {task_type!r}")

    rank = peft_config.get("r", PEFT_LORA_DEFAULT_R)
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError(f"{location}.r must be a positive integer, got {rank!r}")

    lora_alpha = peft_config.get("lora_alpha", PEFT_LORA_DEFAULT_ALPHA)
    if not isinstance(lora_alpha, int) or isinstance(lora_alpha, bool) or lora_alpha < 0:
        raise ValueError(f"{location}.lora_alpha must be a non-negative integer, got {lora_alpha!r}")

    lora_dropout = peft_config.get("lora_dropout", PEFT_LORA_DEFAULT_DROPOUT)
    if not isinstance(lora_dropout, (int, float)) or isinstance(lora_dropout, bool) or not 0 <= lora_dropout <= 1:
        raise ValueError(f"{location}.lora_dropout must be a number in [0, 1], got {lora_dropout!r}")

    bias = peft_config.get("bias", PEFT_LORA_DEFAULT_BIAS)
    if bias not in {"none", "all", "lora_only"}:
        raise ValueError(f"{location}.bias must be one of 'none', 'all', or 'lora_only', got {bias!r}")
    if bias != "none":
        raise ValueError(f"{location}.bias={bias!r} is not supported by vLLM 0.26 LoRA. Use bias='none'.")

    target_modules = peft_config.get("target_modules", [])
    if isinstance(target_modules, str):
        if not target_modules:
            raise ValueError(f"{location}.target_modules cannot be empty")
    elif isinstance(target_modules, list):
        if any(not isinstance(value, str) or not value for value in target_modules):
            raise ValueError(f"{location}.target_modules must contain only non-empty strings")
        target_modules = list(target_modules)
    else:
        raise ValueError(f"{location}.target_modules must be a string or list of strings, got {target_modules!r}")

    target_parameters = peft_config.get("target_parameters", [])
    if not isinstance(target_parameters, list) or any(
        not isinstance(value, str) or not value for value in target_parameters
    ):
        raise ValueError(f"{location}.target_parameters must be a list of non-empty strings")
    target_parameters = list(target_parameters)

    if not target_modules and not target_parameters:
        raise ValueError(f"{location} must specify target_modules, target_parameters, or both")

    return {
        "peft_type": "Lora",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": float(lora_dropout),
        "bias": bias,
        "target_modules": target_modules,
        "target_parameters": target_parameters,
    }


def predates_served_expert_layout(names) -> str | None:
    """One Inkling 2 adapter tensor in PEFT's nested expert layout (``experts.lora_*`` around ``base_layer``), or None.

    Inkling 2 only: other MoE families serve PEFT's ``experts.base_layer`` names as they are. Inkling 2 checkpoints
    saved before the saver wrote LoRA weight sync's served layout (``experts.w13_weight`` ...) hold these
    ParamWrapper names. Their nest order maps to w1/w2/w3 only on the live trainer model, so they are not converted.
    """
    for name in sorted(names):
        if ".experts." in name and (".base_layer." in name or ".experts.lora_" in name):
            return name
    return None


def expert_lora_names(names) -> list[str]:
    """Adapter tensor names that target routed experts."""
    return sorted(name for name in names if ".experts." in name)


def expert_lora_refusal(adapter: str, names, served: dict) -> str | None:
    """Why an adapter with expert LoRA cannot be served, or None.

    ``served`` is a worker's ``served_expert_lora_support()``: the served model and its MoE modules whose experts take
    no LoRA (vLLM's ``experts.supports_lora`` False; Inkling 2's NVFP4 / MXFP8 experts).
    """
    experts = expert_lora_names(names)
    refused = served.get("experts_without_lora") or []
    if not experts or not refused:
        return None
    precisions = sorted({precision for _, precision in refused})
    modules = [module for module, _ in refused]
    return (
        f"LoRA adapter {adapter} has {len(experts)} expert LoRA tensor(s) (e.g. {experts[0]}), but model "
        f"{served.get('model')} ({served.get('architecture')}) serves {'/'.join(precisions)} experts that take no "
        f"LoRA in {len(modules)} module(s) (e.g. {', '.join(modules[:3])}). Expert LoRA needs BF16 experts: serve "
        "a BF16 checkpoint, or train the adapter without expert targets."
    )


def unbound_lora_refusal(adapter: str, unbound) -> str | None:
    """Error for adapter modules no served LoRA layer reads (vLLM drops them silently), or None."""
    unbound = sorted(unbound)
    if not unbound:
        return None
    return f"LoRA adapter {adapter} has {len(unbound)} module(s) that match no served module, e.g. {unbound[:3]}"
