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
"""Bounded, value-free worker fault diagnostics."""

from __future__ import annotations

import faulthandler
import json
import os
import stat
import tempfile
import traceback
from collections.abc import Mapping
from typing import Any
from typing import Callable

# Budgets include JSON string escaping. The event envelope has the remaining space.
FIELD_BYTES = 32 * 1024
MAX_BYTES = 256 * 1024


def _capture(read: Callable[[], str]) -> str:
    try:
        text = read()
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
    text = text[-FIELD_BYTES:]
    while len(json.dumps(text)) - 2 > FIELD_BYTES:
        text = text[len(text) // 2 :]
    return text


def _thread_stacks() -> str:
    with tempfile.TemporaryFile() as file:
        faulthandler.dump_traceback(file, all_threads=True)
        file.seek(max(file.tell() - FIELD_BYTES, 0))
        return file.read(FIELD_BYTES).decode("utf-8", "replace")


def _output_tail(fd: int) -> str:
    """The end of what this process wrote to *fd* (Ray's ``worker-*.out`` / ``.err``), native output included."""
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        return ""
    with open(f"/proc/self/fd/{fd}", "rb") as file:
        file.seek(max(file.seek(0, os.SEEK_END) - FIELD_BYTES, 0))
        return file.read(FIELD_BYTES).decode("utf-8", "replace")


def _structure(value: Any) -> Any:
    """Tensor shapes and dtypes, container sizes and type names: no values."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return f"{type(value).__name__}{list(value.shape)} {value.dtype}"
    if isinstance(value, Mapping):
        return {str(key): _structure(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        head = [_structure(item) for item in value[:2]]
        return head + ([f"... {len(value)} items"] if len(value) > 2 else [])
    return type(value).__name__


def build_fault_dump(exc: BaseException, request: Mapping, *, torch_module: Any, device: int) -> dict[str, str]:
    """This worker's fault dump: *exc* with its chain, every thread's stack, allocator state, *request*'s structure
    and the tails of the process's stdout and stderr, each read on its own so one that fails cannot lose the rest."""
    return {
        "exception": _capture(lambda: "".join(traceback.format_exception(exc))),
        "threads": _capture(_thread_stacks),
        "cuda_memory_summary": _capture(lambda: torch_module.cuda.memory_summary(device)),
        "request": _capture(lambda: json.dumps(_structure(request))),
        "stdout_tail": _capture(lambda: _output_tail(1)),
        "stderr_tail": _capture(lambda: _output_tail(2)),
    }
