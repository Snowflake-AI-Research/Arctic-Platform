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

"""Aggregation helpers for router-replay cache statistics."""

from __future__ import annotations

import math
from numbers import Real
from typing import AbstractSet
from typing import Any
from typing import Dict
from typing import Iterable
from typing import Sequence


def _numeric_values(
    stats: Iterable[Dict[str, Any]],
    key: str,
) -> list[float]:
    values = []
    for item in stats:
        value = item.get(key)
        if not isinstance(value, Real) or isinstance(value, bool):
            continue
        try:
            converted = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(converted) and converted >= 0:
            values.append(converted)
    return values


def _finite_calculation(operation) -> float | None:
    try:
        value = float(operation())
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def aggregate_router_replay_stats(
    stats_list: Iterable[Dict[str, Any]],
    prefix: str,
) -> Dict[str, float]:
    """Aggregate current, configured, and lifetime-peak worker occupancy."""
    stats = [item for item in stats_list if isinstance(item, dict)]
    current = _numeric_values(stats, "bytes_in_use")
    if not current:
        return {}

    bytes_avg = _finite_calculation(lambda: math.fsum(current) / len(current))
    if bytes_avg is None:
        return {}
    result = {f"{prefix}_bytes_avg": bytes_avg}

    caps = _numeric_values(stats, "max_bytes")
    cap = max(caps) if caps else None
    if cap is not None:
        result[f"{prefix}_max_bytes"] = cap
        if cap > 0:
            pct_avg = _finite_calculation(lambda: 100.0 * bytes_avg / cap)
            if pct_avg is not None:
                result[f"{prefix}_pct_avg"] = pct_avg

    peaks = _numeric_values(stats, "peak_bytes_in_use")
    if peaks:
        bytes_peak = max(peaks)
        result[f"{prefix}_bytes_peak"] = bytes_peak
        if cap is not None and cap > 0:
            pct_peak = _finite_calculation(lambda: 100.0 * bytes_peak / cap)
            if pct_peak is not None:
                result[f"{prefix}_pct_peak"] = pct_peak

    return result


def router_replay_row_metrics(
    sample_ids: Sequence[str],
    row_tokens: Sequence[int] | None,
    fresh_sample_ids: AbstractSet[str],
) -> Dict[str, float]:
    """Replayed-vs-fresh row and token counts for one best-effort fwd-bwd request.

    Counted over the request's rows rather than per worker, so SP siblings that share a DP shard's rows are
    counted once. ``row_tokens`` is each row's valid token count; token keys are omitted without it.
    """
    fresh = [sample_id in fresh_sample_ids for sample_id in sample_ids]
    rows_sent = len(fresh)
    rows_fresh = sum(fresh)
    rows_replayed = rows_sent - rows_fresh
    result = {
        "router_replay/rows_sent": float(rows_sent),
        "router_replay/rows_replayed": float(rows_replayed),
        "router_replay/rows_fresh": float(rows_fresh),
        "router_replay/replayed_fraction": rows_replayed / rows_sent if rows_sent else 0.0,
    }
    if row_tokens is not None:
        result["router_replay/tokens_replayed"] = float(
            sum(tokens for tokens, is_fresh in zip(row_tokens, fresh, strict=True) if not is_fresh)
        )
        result["router_replay/tokens_fresh"] = float(
            sum(tokens for tokens, is_fresh in zip(row_tokens, fresh, strict=True) if is_fresh)
        )
    return result
