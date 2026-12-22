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

"""First-class LoRA / PEFT support for shared-contract models via ``mark(module, lora_target=True)``."""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from typing import Literal
from typing import cast

import torch
from torch import nn

from arctic_platform.model_plugin.marks import lora_target_modules
from arctic_platform.model_plugin.plugin import ModelPlugin
from arctic_platform.model_plugin.weights import iter_hf_weights


def unwrap_contract_model(model: nn.Module) -> nn.Module:
    """Unwrap DeepSpeed/DDP ``.module``, ``ContractModelAdapter.inner``, and PEFT wrappers to the base ``CausalLM``."""
    cur: Any = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        get_base = getattr(cur, "get_base_model", None)
        if callable(get_base):
            cur = get_base()
            continue
        inner = getattr(cur, "inner", None)
        if isinstance(inner, nn.Module) and hasattr(cur, "_ap_plugin"):
            cur = inner
            continue
        mod = getattr(cur, "module", None)
        if isinstance(mod, nn.Module) and not isinstance(cur, nn.Module):
            cur = mod
            continue
        break
    return cur


def apply_lora(
    model: nn.Module,
    plugin: ModelPlugin,
    peft_config: Mapping[str, Any] | None = None,
) -> nn.Module:
    """Inject LoRA adapters onto ``mark(module, lora_target=True)`` submodules and freeze base weights.

    Validates ``plugin.manifest.capabilities.peft`` and derives default ``target_modules`` from the model's
    ``lora_target`` marks when not explicitly overridden in ``peft_config``.
    """
    if not plugin.manifest.capabilities.peft:
        raise ValueError(f"{plugin.manifest.name} does not declare capabilities.peft = true")
    cfg = dict(peft_config or {})
    marked = sorted(lora_target_modules(model))
    if "target_modules" not in cfg or not cfg["target_modules"]:
        if len(marked) == 0:
            raise ValueError(
                f"{plugin.manifest.name} declares peft=true but marks no modules with mark(mod, lora_target=True)"
            )
        # Use leaf attribute names (e.g. q_proj, k_proj, ...) so PEFT matches every decoder layer cleanly.
        cfg["target_modules"] = sorted({path.rsplit(".", 1)[-1] for path in marked})

    from peft import LoraConfig
    from peft import get_peft_model

    r = int(cfg.get("r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    lora_dropout = float(cfg.get("lora_dropout", 0.0))
    raw_bias = str(cfg.get("bias", "none"))
    if raw_bias not in ("none", "all", "lora_only"):
        raise ValueError(f"unsupported LoRA bias mode {raw_bias!r}")
    bias = cast(Literal["none", "all", "lora_only"], raw_bias)
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(cfg["target_modules"]),
        bias=bias,
    )
    peft_model = get_peft_model(model, lora_cfg)
    # Forward CausalLM / ComputesLogits / LinearLogitTransform hooks so host helpers work seamlessly on the wrapper.
    base = unwrap_contract_model(peft_model)
    for attr in ("ap_logit_scale", "ap_logit_softcap"):
        if hasattr(base, attr):
            setattr(peft_model, attr, getattr(base, attr))
    return peft_model


def iter_merged_hf_weights(
    model: nn.Module,
    plugin: ModelPlugin,
    *,
    for_sampler: bool,
    ep_group=None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield full HF-named tensors with LoRA adapters temporarily merged into base weights (non-destructive).

    Restores unmerged base weights on exit so trainer optimizer states stay intact.
    """
    merge = getattr(model, "merge_adapter", None)
    unmerge = getattr(model, "unmerge_adapter", None)
    if not (callable(merge) and callable(unmerge)):
        yield from iter_hf_weights(model, plugin, for_sampler=for_sampler, ep_group=ep_group)
        return
    base = unwrap_contract_model(model)
    merge()
    try:
        # Filter out LoRA adapter tensors and strip PEFT's ``.base_layer.`` segment during merged export.
        raw_stream = iter_hf_weights(base, plugin, for_sampler=for_sampler, ep_group=ep_group)
        for name, tensor in raw_stream:
            if "lora_" in name:
                continue
            clean = name.replace(".base_layer.", ".")
            # Clone merged adapter-wrapped tensors so ``unmerge()`` on exit never mutates already-yielded views.
            yield clean, tensor.detach().clone() if ".base_layer." in name else tensor
    finally:
        unmerge()


def save_lora_adapter(model: nn.Module, path: str | Path) -> Path:
    """Save LoRA adapter weights and ``adapter_config.json`` under ``path``."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    save_fn = getattr(model, "save_pretrained", None)
    if not callable(save_fn):
        raise ValueError("save_lora_adapter requires a PEFT-wrapped model")
    save_fn(str(out))
    return out
