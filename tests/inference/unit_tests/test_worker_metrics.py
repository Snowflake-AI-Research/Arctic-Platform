# Copyright 2026 Snowflake Inc.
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

from vllm.v1.metrics.stats import IterationStats, SchedulerStats

from arctic_platform.inference.server.metrics import WorkerMetricsCollector


def test_preemptions_are_counted_on_scheduler_updates():
    collector = WorkerMetricsCollector(min_interval_s=3600)
    iteration = IterationStats()
    iteration.num_generation_tokens = 3
    collector.push_snapshot(SchedulerStats(num_preempted_reqs=2, num_waiting_reqs=4), iteration)
    collector.push_snapshot(SchedulerStats(num_preempted_reqs=3, num_waiting_reqs=7), None)
    collector.push_snapshot(None, iteration)

    assert collector.totals()["num_preempted_reqs"] == 5
    assert collector.num_waiting_reqs == 7
    snapshots = collector.drain_snapshots()
    assert len(snapshots) == 1
    assert snapshots[0]["num_tokens_in_step"] == 3
    assert collector.totals()["num_preempted_reqs"] == 5
