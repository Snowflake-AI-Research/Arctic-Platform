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
"""Training arithmetic-precision controls."""

from __future__ import annotations

from typing import Any
from typing import Mapping

from .config import training_debug_config


def fp32_precision_enabled(training_config: Mapping[str, Any]) -> bool:
    value = training_debug_config(training_config).get("fp32_precision", False)
    if not isinstance(value, bool):
        raise TypeError(f"fp32_precision in the training debug config must be a bool, got {type(value).__name__}")
    return bool(value)


def configure_fp32_precision(training_config: Mapping[str, Any]) -> None:
    """Remove implicit reduced-precision matmul settings when requested."""
    if not fp32_precision_enabled(training_config):
        return

    import torch

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


MATMUL_PRECISIONS = ("highest", "high", "medium")


def configure_matmul_precision(training_config: Mapping[str, Any]) -> None:
    """Apply the requested PyTorch float32 matmul precision."""
    value = (training_config or {}).get("matmul_precision")
    if value is None:
        return
    if value not in MATMUL_PRECISIONS:
        raise ValueError(f"matmul_precision must be one of {MATMUL_PRECISIONS}, got {value!r}")

    import torch

    torch.set_float32_matmul_precision(value)
