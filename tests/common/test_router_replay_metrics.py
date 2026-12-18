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

import math

from arctic_platform.common.router_replay.metrics import aggregate_router_replay_stats
from arctic_platform.common.router_replay.metrics import router_replay_row_metrics


def test_aggregate_router_replay_stats_uses_average_and_maximum_semantics():
    metrics = aggregate_router_replay_stats(
        [
            {"bytes_in_use": 20, "peak_bytes_in_use": 80, "max_bytes": 100},
            {"bytes_in_use": 40, "peak_bytes_in_use": 90, "max_bytes": 100},
        ],
        "router_replay/rx",
    )

    assert metrics == {
        "router_replay/rx_bytes_avg": 30.0,
        "router_replay/rx_max_bytes": 100.0,
        "router_replay/rx_pct_avg": 30.0,
        "router_replay/rx_bytes_peak": 90.0,
        "router_replay/rx_pct_peak": 90.0,
    }


def test_aggregate_router_replay_stats_omits_unavailable_peak():
    metrics = aggregate_router_replay_stats(
        [{"bytes_in_use": 20, "max_bytes": 100}],
        "router_replay/tx",
    )

    assert metrics == {
        "router_replay/tx_bytes_avg": 20.0,
        "router_replay/tx_max_bytes": 100.0,
        "router_replay/tx_pct_avg": 20.0,
    }


def test_aggregate_router_replay_stats_ignores_malformed_values():
    metrics = aggregate_router_replay_stats(
        [
            {"bytes_in_use": 20, "peak_bytes_in_use": math.nan, "max_bytes": 100},
            {"bytes_in_use": 40, "peak_bytes_in_use": 90, "max_bytes": 100},
            {
                "bytes_in_use": "60",
                "peak_bytes_in_use": math.inf,
                "max_bytes": True,
            },
            {"bytes_in_use": -1, "peak_bytes_in_use": -1, "max_bytes": -1},
        ],
        "router_replay/rx",
    )

    assert metrics == {
        "router_replay/rx_bytes_avg": 30.0,
        "router_replay/rx_max_bytes": 100.0,
        "router_replay/rx_pct_avg": 30.0,
        "router_replay/rx_bytes_peak": 90.0,
        "router_replay/rx_pct_peak": 90.0,
    }
    assert (
        aggregate_router_replay_stats(
            [{"bytes_in_use": None}, {"bytes_in_use": math.inf}],
            "router_replay/rx",
        )
        == {}
    )


def test_aggregate_router_replay_stats_ignores_unrepresentable_worker_values():
    oversized = 10**1000

    assert aggregate_router_replay_stats(
        [
            {
                "bytes_in_use": oversized,
                "peak_bytes_in_use": oversized,
                "max_bytes": oversized,
            },
            {"bytes_in_use": 20, "peak_bytes_in_use": 80, "max_bytes": 100},
        ],
        "router_replay/rx",
    ) == {
        "router_replay/rx_bytes_avg": 20.0,
        "router_replay/rx_max_bytes": 100.0,
        "router_replay/rx_pct_avg": 20.0,
        "router_replay/rx_bytes_peak": 80.0,
        "router_replay/rx_pct_peak": 80.0,
    }


def test_aggregate_router_replay_stats_ignores_aggregate_overflow():
    assert (
        aggregate_router_replay_stats(
            [{"bytes_in_use": 1e308}, {"bytes_in_use": 1e308}],
            "router_replay/tx",
        )
        == {}
    )

    assert aggregate_router_replay_stats(
        [
            {
                "bytes_in_use": 1e308,
                "peak_bytes_in_use": 1e308,
                "max_bytes": 5e-324,
            }
        ],
        "router_replay/tx",
    ) == {
        "router_replay/tx_bytes_avg": 1e308,
        "router_replay/tx_max_bytes": 5e-324,
        "router_replay/tx_bytes_peak": 1e308,
    }


def test_router_replay_row_metrics_counts_rows_and_tokens():
    metrics = router_replay_row_metrics(
        ["rr1:a", "rr1:b", "rr1:c", "rr1:d"],
        [10, 20, 30, 40],
        {"rr1:b", "rr1:d"},
    )

    assert metrics == {
        "router_replay/rows_sent": 4.0,
        "router_replay/rows_replayed": 2.0,
        "router_replay/rows_fresh": 2.0,
        "router_replay/replayed_fraction": 0.5,
        "router_replay/tokens_replayed": 40.0,
        "router_replay/tokens_fresh": 60.0,
    }


def test_router_replay_row_metrics_all_and_none_missing():
    ids = ["rr1:a", "rr1:b"]

    none_missing = router_replay_row_metrics(ids, [3, 4], set())
    all_missing = router_replay_row_metrics(ids, [3, 4], set(ids))

    assert none_missing["router_replay/rows_fresh"] == 0.0
    assert none_missing["router_replay/replayed_fraction"] == 1.0
    assert none_missing["router_replay/tokens_fresh"] == 0.0
    assert all_missing["router_replay/rows_replayed"] == 0.0
    assert all_missing["router_replay/replayed_fraction"] == 0.0
    assert all_missing["router_replay/tokens_fresh"] == 7.0


def test_router_replay_row_metrics_omits_tokens_without_row_geometry():
    metrics = router_replay_row_metrics([], None, set())

    assert metrics == {
        "router_replay/rows_sent": 0.0,
        "router_replay/rows_replayed": 0.0,
        "router_replay/rows_fresh": 0.0,
        "router_replay/replayed_fraction": 0.0,
    }
