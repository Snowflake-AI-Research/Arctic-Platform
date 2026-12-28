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
"""Provider-neutral training memory measurements."""

import os
from typing import Any
from typing import Mapping

from arctic_platform.model.implementations.debug.config import training_debug_config

_PEAK_MEMORY_FIELDS = ("gpu_peak", "cpu_peak")


def _memory_setting_enabled(
    training_config: Mapping[str, Any],
    setting_name: str,
    default: bool,
) -> bool:
    debug = training_debug_config(training_config)
    value = debug.get(setting_name)
    if value is not None and not isinstance(value, bool):
        raise TypeError(f"{setting_name} in the training debug config must be a bool")
    if value is None:
        value = training_config.get(setting_name)
    if value is None:
        return bool(default)
    return bool(value)


def cuda_memory_snapshot(torch_module: Any, device: int) -> dict[str, Any]:
    """Return best-effort CUDA allocator state for structured worker logs."""
    try:
        if not torch_module.cuda.is_available():
            return {"cuda_available": False}
        cuda_device = torch_module.device("cuda", device)
        free_bytes, total_bytes = torch_module.cuda.mem_get_info(cuda_device)
        return {
            "cuda_available": True,
            "device": int(device),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
            "allocated_bytes": int(torch_module.cuda.memory_allocated(cuda_device)),
            "reserved_bytes": int(torch_module.cuda.memory_reserved(cuda_device)),
            "max_allocated_bytes": int(torch_module.cuda.max_memory_allocated(cuda_device)),
            "max_reserved_bytes": int(torch_module.cuda.max_memory_reserved(cuda_device)),
        }
    except BaseException as exc:
        return {"cuda_available": None, "error": f"{type(exc).__name__}: {exc}"}


def current_host_rss_bytes() -> int:
    """Return the current process resident set size in bytes."""
    try:
        with open("/proc/self/statm") as statm:
            resident_pages = int(statm.read().split()[1])
    except (OSError, IndexError, ValueError):
        return 0
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


def local_peak_memory(torch_module: Any, device: int) -> dict[str, int]:
    """Return this rank's peak GPU allocation and current host RSS in bytes."""
    host_rss_bytes = current_host_rss_bytes()
    if not torch_module.cuda.is_available():
        return {"gpu_peak": 0, "cpu_peak": host_rss_bytes}
    cuda_device = torch_module.device("cuda", device)
    return {
        "gpu_peak": int(torch_module.cuda.max_memory_allocated(cuda_device)),
        "cpu_peak": host_rss_bytes,
    }


def peak_memory_across_ranks(torch_module: Any, device: int) -> dict[str, int]:
    """Return the job-wide maximum for each peak-memory field.

    Every distributed rank must call this function. It falls back to local values when distributed is
    unavailable or uninitialized.
    """
    import torch.distributed as dist

    local_memory = local_peak_memory(torch_module, device)
    if not (dist.is_available() and dist.is_initialized()):
        return local_memory
    tensor_device = (
        torch_module.device("cuda", device) if torch_module.cuda.is_available() else torch_module.device("cpu")
    )
    memory_tensor = torch_module.tensor(
        [local_memory[field] for field in _PEAK_MEMORY_FIELDS],
        dtype=torch_module.long,
        device=tensor_device,
    )
    dist.all_reduce(memory_tensor, op=dist.ReduceOp.MAX)
    return {field: int(value) for field, value in zip(_PEAK_MEMORY_FIELDS, memory_tensor.tolist())}


def step_peak_memory_enabled(training_config: Mapping[str, Any], default: bool) -> bool:
    """Resolve the per-job peak-memory setting over the system default."""
    return _memory_setting_enabled(training_config, "step_peak_memory_log", default)


def training_memory_telemetry_enabled(training_config: Mapping[str, Any], default: bool) -> bool:
    """Resolve the per-job structured memory-telemetry setting over the system default."""
    return _memory_setting_enabled(training_config, "training_memory_telemetry", default)
