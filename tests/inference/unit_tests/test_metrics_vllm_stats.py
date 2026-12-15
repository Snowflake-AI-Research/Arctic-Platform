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

"""The worker's stat logger on the stats objects the pinned vLLM builds (they import on CPU).

``cpu_sampling_counters.py`` drives the collector with stand-ins; these tests use vLLM's own ``IterationStats`` and
``SchedulerStats``, so a field vLLM moves or drops fails here rather than in the engine's output handler.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.inference.real_vllm import use_real_vllm

METRICS_PATH = Path(__file__).resolve().parents[3] / "arctic_platform/inference/server/metrics.py"


@pytest.fixture
def real_stats(monkeypatch):
    """vLLM's real stats module and a fresh copy of ``metrics.py`` loaded against it.

    ``metrics.py`` is loaded from its file so the server package (and Ray) is not imported.
    """
    use_real_vllm(monkeypatch, "vllm.v1.metrics.loggers", "vllm.v1.metrics.stats", "vllm.v1.spec_decode.metrics")
    from vllm.v1.metrics import stats
    from vllm.v1.spec_decode.metrics import SpecDecodingStats

    spec = importlib.util.spec_from_file_location("_arctic_metrics_under_test", METRICS_PATH)
    metrics = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, metrics)  # its dataclasses look their module up there
    spec.loader.exec_module(metrics)
    return metrics, stats, SpecDecodingStats


def _scheduler_stats(stats, spec_stats, **kwargs):
    return stats.SchedulerStats(
        num_running_reqs=3, num_waiting_reqs=2, kv_cache_usage=0.25, spec_decoding_stats=spec_stats, **kwargs
    )


def _iteration_stats(stats):
    iteration = stats.IterationStats()
    iteration.num_generation_tokens = 5
    iteration.prompt_token_stats.computed = 7
    return iteration


def test_record_reads_only_fields_the_real_stats_have(real_stats):
    metrics, stats, spec_decoding_stats = real_stats
    spec_stats = spec_decoding_stats.new(num_spec_tokens=2)
    spec_stats.num_drafts, spec_stats.num_draft_tokens, spec_stats.num_accepted_tokens = 2, 4, 3
    from vllm.v1.metrics.loggers import PerEngineStatLoggerAdapter

    collector = metrics.get_collector(0)
    collector.min_interval_s = 0
    # As vLLM's StatLoggerManager builds and calls a per-engine logger class passed in stat_loggers.
    logger = PerEngineStatLoggerAdapter(
        vllm_config=None, engine_indexes=[0], per_engine_stat_logger_factory=metrics.RingStatLogger
    )

    logger.record(_scheduler_stats(stats, spec_stats, num_preempted_reqs=2), _iteration_stats(stats))
    logger.record(_scheduler_stats(stats, None), _iteration_stats(stats))
    logger.record(None, _iteration_stats(stats))

    totals = collector.totals()
    assert {key: value for key, value in totals.items() if key != "started_at"} == dict(
        num_preempted_reqs=2, num_drafts=2, num_draft_tokens=4, num_accepted_tokens=3
    )
    assert collector.num_waiting_reqs == 2
    snapshots = collector.drain_snapshots()
    assert len(snapshots) == 2
    assert snapshots[0]["kv_cache_usage"] == 0.25
    assert snapshots[0]["num_running_reqs"] == 3
    assert snapshots[0]["num_waiting_reqs"] == 2
    assert snapshots[0]["num_tokens_in_step"] == 12


def test_preemptions_come_from_scheduler_stats(real_stats):
    metrics, stats, _ = real_stats
    assert not hasattr(stats.IterationStats(), "num_preempted_reqs")
    collector = metrics.WorkerMetricsCollector(min_interval_s=0)
    for preempted in (1, 0, 4):
        collector.push_snapshot(_scheduler_stats(stats, None, num_preempted_reqs=preempted), None)
    assert collector.totals()["num_preempted_reqs"] == 5


def test_request_stats_carry_the_phase_timestamps_the_worker_reads(real_stats):
    # worker._result_from_output reads these from RequestOutput.metrics (a RequestStateStats); unset phases are 0.0.
    _, stats, _ = real_stats
    request_stats = stats.RequestStateStats()
    for key in ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts"):
        assert getattr(request_stats, key) == 0.0
