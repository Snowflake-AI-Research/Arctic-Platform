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

import logging

import torch.nn as nn

from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.patch import register_patch

logger = logging.getLogger(__name__)


@register_patch("liger")
def apply_liger(model: nn.Module, ctx: LoaderContext) -> None:
    from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

    # Let each architecture choose its rotary implementation. Qwen3.5's Liger
    # patcher rejects an explicit fused-rope request instead of falling back.
    options = dict(cross_entropy=False, rms_norm=True, swiglu=True)
    try:
        _apply_liger_kernel_to_instance(model=model, fused_linear_cross_entropy=True, **options)
    except NotImplementedError as exc:
        # Some architectures (Granite) have Liger norm and SwiGLU kernels but no fused linear cross-entropy. Keep the
        # kernels and drop only the fused loss; the loss then comes from the model's own head, or from the
        # hidden-state CE (``sft_ce`` with ``logits_optimization`` ``compute`` / ``memory``), which never builds the
        # full logits.
        logger.warning("liger: %s Applying the norm and SwiGLU kernels without the fused cross-entropy.", exc)
        _apply_liger_kernel_to_instance(model=model, fused_linear_cross_entropy=False, **options)
