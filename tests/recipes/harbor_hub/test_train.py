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
"""The Harbor Hub training recipe's steps, short of Cortex and Hub."""

from __future__ import annotations

import concurrent.futures
import itertools

import pytest

from arctic_platform.integrations.harbor.hub import HubError
from arctic_platform.integrations.harbor.hub import HubRollout
from arctic_platform.integrations.harness.episodes import Episode
from arctic_platform.integrations.harness.generator import Grade
from recipes.recipe_utils import IGNORE_INDEX

train = pytest.importorskip("recipes.rl.harbor_hub.train", reason="needs recipes/rl/harbor_hub/requirements.txt")


def _episode(prompt, response, extended=False):
    return Episode(list(prompt), list(response), None, {}, extended)


def _graded(reward, episodes, exhausted=False):
    return HubRollout(episodes, None if exhausted else reward), Grade(reward, dict(reward=reward), exhausted)


def test_a_rollout_trains_on_the_tokens_it_sampled_with_its_group_centered_reward():
    one_turn = [_episode([1, 2, 3], [4, 5])]
    group = [_graded(1.0, one_turn), _graded(0.0, one_turn)]
    (solved, failed) = train.sequences_for([group])
    assert solved.input_ids == [1, 2, 3, 4, 5]
    # Cortex scores position t as the prediction of token t + 1.
    assert solved.labels == [IGNORE_INDEX, IGNORE_INDEX, 4, 5, IGNORE_INDEX]
    assert (solved.advantage, failed.advantage) == (0.5, -0.5)


def test_tool_output_between_turns_is_not_trained_on():
    turns = [_episode([1, 2], [3]), _episode([1, 2, 3, 9, 9], [4], extended=True)]
    (sequence, _) = train.sequences_for([[_graded(1.0, turns), _graded(0.0, turns)]])
    assert sequence.input_ids == [1, 2, 3, 9, 9, 4]
    assert sequence.labels == [IGNORE_INDEX, 3, IGNORE_INDEX, IGNORE_INDEX, 4, IGNORE_INDEX]


def test_equal_groups_train_with_no_advantage_and_masked_rollouts_add_no_sequence():
    turn = [_episode([1], [2])]
    # They still count toward the step's token mean, so the update's size doesn't depend on how many groups were
    # solved or failed outright.
    all_solved = [_graded(1.0, turn), _graded(1.0, turn)]
    # The runner gives an ungraded rollout the mean of the graded ones, so it leaves their advantages as they were.
    with_masked = [_graded(1.0, turn), _graded(0.0, turn), _graded(0.5, turn, exhausted=True)]
    sequences = train.sequences_for([all_solved, with_masked])
    assert [s.advantage for s in sequences] == [0.0, 0.0, 0.5, -0.5]


def test_the_loss_asks_cortex_for_the_log_probs_it_needs():
    # Cortex refuses a GRPO step that does not request them.
    processing = train.grpo_processing(12)
    assert processing["loss_fn"] == "grpo" and processing["post"] == ["compute_logprobs"]
    assert processing["config"]["global_batch_size"] == 12


class _FlakyRunner:
    """Answers ``submit`` with a Hub outage ``failures`` times, then with each task graded."""

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def submit(self, groups, name):
        self.calls += 1
        future = concurrent.futures.Future()
        if self.calls <= self.failures:
            future.set_exception(HubError(f"Harbor Hub graded no rollout of {name}"))
        else:
            future.set_result([[_graded(1.0, [])] * group.n for group in groups])
        return future


def test_a_step_hub_graded_none_of_runs_again(tmp_path):
    runner = _FlakyRunner(failures=1)
    groups = train.run_groups(runner, [("org/task", "sha256:a")], 2, "arctic-step1", tmp_path, retry_delays_s=(0,))
    assert runner.calls == 2 and len(groups[0]) == 2
    assert sorted(path.name for path in tmp_path.iterdir()) == ["task_0_0.json", "task_0_1.json"]
    with pytest.raises(HubError, match="graded no rollout"):
        train.run_groups(
            _FlakyRunner(failures=2), [("org/task", "")], 2, "arctic-step1", tmp_path, retry_delays_s=(0,)
        )


def test_only_numeric_cortex_metrics_are_kept():
    fwd_bwd = dict(metrics=dict(entropy=0.5, rank=0, skipped=True, shape=[1, 2]))
    assert train.cortex_metrics(fwd_bwd, dict(metrics=None)) == {"cortex/entropy": 0.5, "cortex/rank": 0.0}


def test_held_out_tasks_are_never_trained_on_and_the_split_is_repeatable():
    tasks = [(f"org/task-{i}", f"sha256:{i}") for i in range(10)]
    train_tasks, eval_tasks = train.split_tasks(tasks, 3)
    assert len(eval_tasks) == 3 and not set(train_tasks) & set(eval_tasks)
    assert sorted(train_tasks + eval_tasks) == sorted(tasks)
    assert train.split_tasks(tasks, 3) == (train_tasks, eval_tasks)
    with pytest.raises(ValueError, match="leaves none"):
        train.split_tasks(tasks, 10)


def test_batches_cover_every_task_before_repeating_one():
    tasks = [(f"org/task-{i}", "") for i in range(6)]
    first_pass = list(itertools.chain.from_iterable(itertools.islice(train.batches(tasks, 3, seed=0), 2)))
    assert sorted(first_pass) == sorted(tasks)
    small = list(itertools.islice(train.batches(tasks[:2], 3, seed=0), 4))
    assert all(len(batch) == 3 for batch in small)


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(group_size=1), "group_size"),
        (dict(max_tokens=32768), "max_tokens"),
        (dict(groups_per_batch=64), "128 MiB"),
        (dict(num_eval_tasks=8, eval_dataset="org/other"), "not both"),
        (dict(max_steps=0), "only evaluates"),
    ],
)
def test_settings_that_would_fail_after_provisioning_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        train.check(train.Config(dataset="org/name", **overrides))
    train.check(train.Config(dataset="org/name"))
