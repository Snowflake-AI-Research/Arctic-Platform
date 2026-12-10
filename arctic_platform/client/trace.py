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
"""Opt-in timing and payload trace for client transports.

``ARCTIC_TRACE=1`` makes the Cortex and on-prem transports print one ``arctic-trace`` line per sizeable call, plus
one per retry or chunk-group restart. The lines carry no behaviour: they exist to compare where a call's time goes
and what it carried, across transports. Off by default, and then nothing here runs.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

_ENV = "ARCTIC_TRACE"
_MAX_DEPTH = 3
_MIN_LOGGED_BYTES = 1 << 20
_MIN_LOGGED_SECONDS = 5.0


def enabled() -> bool:
    return os.environ.get(_ENV, "").lower() in {"1", "true", "yes"}


def emit(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"arctic-trace {stamp} [{threading.current_thread().name}] {message}", file=sys.stderr, flush=True)


def should_log_call(nbytes: int, seconds: float) -> bool:
    """Skip the many small control calls (job polls, capacity); keep the ones that carry data or take long."""
    return nbytes >= _MIN_LOGGED_BYTES or seconds >= _MIN_LOGGED_SECONDS


def _is_tensor(value: Any) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "numel")


def _walk(value: Any, path: str, depth: int, out: list[tuple[str, Any]]) -> None:
    if _is_tensor(value):
        out.append((path, value))
    elif isinstance(value, dict) and depth < _MAX_DEPTH:
        for key, item in value.items():
            _walk(item, f"{path}.{key}" if path else str(key), depth + 1, out)


def describe(body: Any) -> str:
    """Shape of every tensor in a request body, its tensor bytes, and the real token count when a mask is present.

    Real tokens are the sum of the first ``attention_mask`` found, or ``0`` when none is. Tensor bytes are what the
    request carries before any framing, so the same figure is comparable across transports.
    """
    tensors: list[tuple[str, Any]] = []
    _walk(body, "", 0, tensors)
    if not tensors:
        return "tensors=none"
    parts = [f"{path}{list(t.shape)}:{str(t.dtype).replace('torch.', '')}" for path, t in tensors]
    nbytes = sum(int(t.numel()) * int(t.element_size()) for _, t in tensors if hasattr(t, "element_size"))
    mask = next((t for path, t in tensors if path.split(".")[-1] == "attention_mask"), None)
    real = int(mask.sum()) if mask is not None else 0
    return f"tensor_bytes={nbytes / 2**20:.0f}MiB real_tokens={real} tensors=[{' '.join(parts)}]"
