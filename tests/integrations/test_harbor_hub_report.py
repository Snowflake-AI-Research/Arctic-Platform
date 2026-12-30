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

import pytest

from arctic_platform.integrations.harbor import report


def _write_eval(directory, rewards_by_task, errors=()):
    directory.mkdir(parents=True)
    for index, (task, rewards) in enumerate(rewards_by_task.items()):
        for repetition, reward in enumerate(rewards):
            payload = dict(instance_id=task, total_reward=reward, reward_dict=dict(reward=reward), messages=[])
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


def test_the_report_compares_each_eval_with_the_first(tmp_path):
    _write_eval(tmp_path / "trajectories" / "step_0" / "eval", {"a": [0.0, 0.0], "b": [1.0, 0.0]})
    _write_eval(tmp_path / "trajectories" / "step_5" / "eval", {"a": [1.0, 0.0], "b": [1.0, 1.0]})
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"step": 0, "eval/solved": 0.25, "time/eval": 60}) + "\n")
    (tmp_path / "config.json").write_text(
        json.dumps(dict(dataset="org/tasks", model_name="Qwen/Qwen3.5-4B", max_turns=4))
    )
    (tmp_path / "cortex_job").write_text("job-1")
    (tmp_path / "checkpoints.jsonl").write_text(json.dumps(dict(job="job-1", checkpoint="cp_1")) + "\n")

    summary = report.summarize(tmp_path)
    assert summary["changed_settings"] == {"max_turns": 4}
    assert (summary["step"], summary["status"], summary["cortex_job"]) == (0, "not started", "job-1")
    assert [row["pass_at_1"] for row in summary["evals"]] == [0.25, 0.75]
    assert summary["evals"][1]["change"] == 0.5

    text = report.format_report(summary)
    assert text.startswith("org/tasks on Qwen/Qwen3.5-4B; changed from the defaults: max_turns=4\n")
    assert "step   5: pass@1 0.750" in text and "change +0.500" in text
    assert 'Last checkpoint: {"job": "job-1", "checkpoint": "cp_1"}' in text


def test_two_runs_compare_on_the_tasks_both_were_graded_on(tmp_path):
    # The tasks run from never to always solved, but each gains the same, so the change is certain.
    before = {"org/a": [0.0, 0.0], "org/b": [1.0, 0.0], "org/only-before": [1.0]}
    after = {"org/a": [1.0, 0.0], "org/b": [1.0, 1.0], "org/only-after": [0.0]}
    _write_eval(
        tmp_path / "one" / "trajectories" / "step_0" / "eval", {k.replace("/", "-"): v for k, v in before.items()}
    )
    _write_eval(
        tmp_path / "two" / "trajectories" / "step_9" / "eval", {k.replace("/", "-"): v for k, v in after.items()}
    )
    result = report.compare(tmp_path / "two", tmp_path / "one")
    assert (result["step"], result["other_step"], result["tasks"]) == (9, 0, 2)
    assert (result["change"], result["standard_error"]) == (0.5, 0.0)
    with pytest.raises(ValueError, match="no graded evaluation"):
        report.compare(tmp_path / "two", tmp_path / "three")


def test_a_run_on_several_datasets_reports_each(tmp_path):
    _write_eval(tmp_path / "trajectories" / "step_0" / "eval", {"a": [1.0, 1.0], "b": [0.0]})
    split = {name: dict(train=[], eval=[[task, ""]]) for name, task in (("org/one", "a"), ("org/two", "b"))}
    (tmp_path / "tasks.json").write_text(json.dumps(split))
    (tmp_path / "config.json").write_text(json.dumps(dict(dataset="org/one,org/two", eval_group_size=2)))
    summary = report.summarize(tmp_path)
    assert summary["evals"][0]["by_dataset"] == {
        "org/one": dict(pass_at_1=1.0, graded=1.0),
        "org/two": dict(pass_at_1=0.0, graded=0.5),
    }
    assert "pass@1 0.000, 50% graded: org/two" in report.format_report(summary)


def test_a_directory_that_is_not_a_run_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not a Harbor Hub run directory"):
        report.summarize(tmp_path)
