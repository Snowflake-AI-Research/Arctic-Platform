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
"""Opt-in training diagnostics shared by worker implementations."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from importlib import import_module
from typing import Any
from typing import Callable

logger = logging.getLogger(__name__)


class MoEImbalance:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.maximum = self.total = self.dispatches = 0

    def record(self, count: int) -> None:
        self.maximum = max(self.maximum, count)
        self.total += count
        self.dispatches += 1

    def report(self, rank: int) -> None:
        import torch

        peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024**3)
        logger.info(
            "MOE_IMBALANCE rank=%d max_chunk_recv=%d total_recv=%d n_dispatch=%d "
            "peak_alloc_GiB=%.2f peak_reserved_GiB=%.2f",
            rank,
            self.maximum,
            self.total,
            self.dispatches,
            peak_alloc,
            peak_reserved,
        )
        self.reset()


_collector: MoEImbalance | None = None


def configure_moe_imbalance(enabled: bool) -> None:
    global _collector
    _collector = MoEImbalance() if enabled else None


def record_moe_received_tokens(count: int) -> None:
    if _collector is not None:
        _collector.record(count)


def reset_moe_imbalance() -> None:
    if _collector is not None:
        _collector.reset()


def report_moe_imbalance(rank: int) -> None:
    if _collector is not None:
        try:
            _collector.report(rank)
        except Exception:
            logger.warning("could not report MoE imbalance", exc_info=True)
            _collector.reset()


def _has_inf_or_nan(tensor, _unused_index=None):
    if tensor.numel() == 0:
        return False
    return tensor.amax().isfinite().logical_and(tensor.amin().isfinite()).logical_not()


def configure_zero_overflow_scan(enabled: bool) -> None:
    """Install or withdraw the optional, process-local ZeRO overflow scan."""
    module = sys.modules.get("deepspeed.runtime.zero.stage_1_and_2")
    if module is None:
        if not enabled:
            return
        module = import_module("deepspeed.runtime.zero.stage_1_and_2")
    cls = module.DeepSpeedZeroOptimizer
    original_name = "_ap_original_diagnostic_overflow_scan"
    if enabled:
        if original_name not in cls.__dict__:
            setattr(cls, original_name, cls.__dict__["_has_inf_or_nan"])
        cls._has_inf_or_nan = staticmethod(_has_inf_or_nan)
    elif original_name in cls.__dict__:
        if cls._has_inf_or_nan is _has_inf_or_nan:
            cls._has_inf_or_nan = cls.__dict__[original_name]
        delattr(cls, original_name)


def activation_inventory_observer(rank: int, emit: Callable[[str], None]) -> Callable[[Any, bool, int], None]:
    def observe(tensor: Any, staged: bool, slot_id: int) -> None:
        skip = ("activation_offload", "torch/autograd", "torch/utils", "torch/nn/functional")
        frames = []
        for frame in reversed(traceback.extract_stack()[:-2]):
            if any(marker in frame.filename.replace(os.sep, "/") for marker in skip):
                continue
            frames.append(f"{os.path.basename(frame.filename)}:{frame.lineno}:{frame.name}")
            if len(frames) == 4:
                break
        origin = " <- ".join(frames) or "?"
        mib = tensor.numel() * tensor.element_size() / (1024 * 1024)
        emit(
            f"[act-offload-slot] rank={rank} staged={int(staged)} slot={slot_id} "
            f"ptr={tensor.data_ptr():#x} shape={tuple(tensor.shape)} dtype={tensor.dtype} "
            f"size={mib:.1f}MiB from={origin}"
        )

    return observe


def configure_activation_inventory(model: Any, enabled: bool, rank: int, emit: Callable[[str], None]) -> None:
    if not enabled:
        return
    from arctic_platform.model.implementations.gpu.activation_offload import set_activation_offload_observer

    set_activation_offload_observer(model, activation_inventory_observer(rank, emit))
