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
"""Registry and pipeline for patches applied to a model after load."""

from __future__ import annotations

from typing import Callable

import torch.nn as nn

from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext

# Mutates in place or returns a replacement. Reads its settings (and any sibling
# patches it cares about) off ctx.spec.patches.
Patch = Callable[[nn.Module, LoaderContext], nn.Module | None]


# Canonical order (every registered patch must appear here).
# Kernel swaps run first, model features before forward replacement, and PEFT wraps last; freezing the MoE router
# follows PEFT so it also freezes any adapter PEFT put on the router.
# Note: ZoRRo's patched forward does not call `_gradient_checkpointing_func`, so GC
# under ZoRRo is a no-op for activation savings (same as the old inline worker path).
PATCH_ORDER: tuple[str, ...] = (
    "liger",
    "gradient_checkpointing",
    "activation_offload",
    "compile",
    "tiled_mlp",
    "lm_head",
    "zorro_train",
    "peft",
    "freeze_moe_router",
)

_PATCHES: dict[str, Patch] = {}


def register_patch(name: str) -> Callable[[Patch], Patch]:
    """Register a patch by name (must match a ``Patches`` field and be in PATCH_ORDER)."""

    def decorator(fn: Patch) -> Patch:
        if name not in PATCH_ORDER:
            raise RuntimeError(f"patch {name!r} missing from PATCH_ORDER")
        if name in _PATCHES:
            raise RuntimeError(f"patch {name!r} already registered")
        _PATCHES[name] = fn
        return fn

    return decorator


def apply_patches(loaded: LoadedModel, ctx: LoaderContext) -> None:
    """Apply enabled patches in canonical order, recording each on ``loaded.applied_patches``.

    Patches the loader already applied are skipped, so a second call is a no-op.
    """
    applied = set(loaded.applied_patches)
    for name in PATCH_ORDER:
        if name in applied:
            continue
        if not getattr(ctx.spec.patches, name, None):
            continue
        previous = loaded.model
        replacement = _PATCHES[name](previous, ctx)
        if replacement is not None:
            loaded.model = replacement
            if replacement is not previous:
                from arctic_platform.model.weight_export import transfer_weight_export

                transfer_weight_export(previous, replacement)
        applied.add(name)
    loaded.applied_patches = frozenset(applied)
