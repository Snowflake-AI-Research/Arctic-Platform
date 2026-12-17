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
"""Liger kernel patch."""

from __future__ import annotations

import torch.nn as nn

from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.patch import register_patch


@register_patch("liger")
def apply_liger(model: nn.Module, ctx: LoaderContext) -> None:
    from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

    from arctic_platform.model.patches.peft import peft_targets_lm_head

    # Liger's fused linear cross-entropy reads ``self.lm_head.weight`` directly, bypassing any PEFT wrapper on
    # ``lm_head``. Keep RMSNorm and SwiGLU fused, and fall back to standard lm_head forward when PEFT adapts it.
    fused_lce = not peft_targets_lm_head(model, ctx.spec.patches.peft)
    # Let each architecture choose its rotary implementation. Qwen3.5's Liger
    # patcher rejects an explicit fused-rope request instead of falling back.
    _apply_liger_kernel_to_instance(
        model=model,
        cross_entropy=False,
        fused_linear_cross_entropy=fused_lce,
        rms_norm=True,
        swiglu=True,
    )
