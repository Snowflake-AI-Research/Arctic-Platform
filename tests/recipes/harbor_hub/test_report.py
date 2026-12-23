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
"""The Harbor Hub run report, on a hand-written run directory."""

from __future__ import annotations

import json

import chz

from recipes.rl.harbor_hub import report
from recipes.rl.harbor_hub.train import Config


def _write_eval(directory, rewards_by_task, errors=()):
    directory.mkdir(parents=True)
    for index, (task, rewards) in enumerate(rewards_by_task.items()):
        for repetition, reward in enumerate(rewards):
            payload = dict(total_reward=reward, reward_dict=dict(reward=reward), messages=[])
            (directory / f"{task}_{index}_{repetition}.json").write_text(json.dumps(payload))
    for stem, cause in errors:
        (directory / f"{stem}.error").write_text(f"Hub rollout r ended without a reward ({cause}). See https://hub/x")


def test_attempts_count_full_credit_and_name_why_rollouts_failed(tmp_path):
    directory = tmp_path / "trajectories" / "step_0" / "eval"
    _write_eval(directory, {"a": [1.0, 0.5], "b": [0.0, 1.0]}, errors=[("c_2_0", "AgentTimeoutError")])
    rewards, failures = report.attempts(directory)
    assert rewards == {"a": [1.0, 0.5], "b": [0.0, 1.0]}
    assert failures == {"AgentTimeoutError": 1}
    p, se, n = report.solved_share(rewards)
    assert (p, n) == (0.5, 4) and round(se, 3) == 0.25


def test_the_report_compares_each_eval_with_the_first(tmp_path, capsys):
    _write_eval(tmp_path / "trajectories" / "step_0" / "eval", {"a": [0.0, 0.0], "b": [1.0, 0.0]})
    _write_eval(tmp_path / "trajectories" / "step_5" / "eval", {"a": [1.0, 0.0], "b": [1.0, 1.0]})
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"step": 0, "eval/solved": 0.25, "time/eval": 60}) + "\n")
    config = chz.asdict(Config(dataset="org/tasks", max_turns=4, log_path=str(tmp_path)))
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "cortex_job").write_text("job-1")
    report.main(tmp_path)
    out = capsys.readouterr().out
    assert "org/tasks on Qwen/Qwen3.5-4B; changed from the defaults: max_turns=4\n" in out
    assert "Step 0 of 50" in out and "Cortex job job-1" in out
    assert "step_0: pass@1 0.250" in out and "step_5: pass@1 0.750" in out and "change +0.500" in out
