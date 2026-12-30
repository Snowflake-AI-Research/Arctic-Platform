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
"""Harbor Hub training's steps, short of Cortex and Hub."""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import os
import types

import pytest

from arctic_platform.client import CortexConfig
from arctic_platform.client.base import _resolve_weight_format
from arctic_platform.client.training_loop import IGNORE_INDEX
from arctic_platform.client.transports.cortex import CortexTransport
from arctic_platform.integrations.harbor import training as train
from arctic_platform.integrations.harbor.hub import HubError
from arctic_platform.integrations.harbor.hub import HubRollout
from arctic_platform.integrations.harbor.hub import RewardNameError
from arctic_platform.integrations.harness.episodes import Episode
from arctic_platform.integrations.harness.generator import Grade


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


def test_every_turn_trains_when_the_template_rewrites_the_ones_before_it():
    # Without thinking, Qwen3's template drops the empty think block from earlier turns, so no prompt continues the last.
    turns = [_episode([1, 2, 7], [3]), _episode([1, 2, 3, 9, 7], [4])]
    first, second, *_ = train.sequences_for([[_graded(1.0, turns), _graded(0.0, turns)]])
    assert (first.input_ids, second.input_ids) == ([1, 2, 7, 3], [1, 2, 3, 9, 7, 4])
    assert [label for label in first.labels + second.labels if label != IGNORE_INDEX] == [3, 4]
    assert (first.advantage, second.advantage) == (0.5, 0.5)


def _sequence(length, advantage=1.0):
    return train.TrainSequence(list(range(length)), [IGNORE_INDEX] * (length - 1) + [1], advantage)


def test_a_step_over_the_response_cap_becomes_several_updates(monkeypatch):
    sequences = [_sequence(100, advantage=float(i)) for i in range(7)]
    assert train.minibatches(sequences, ranks=2) == [sequences]
    monkeypatch.setattr(train, "_RESPONSE_CAP_BYTES", 3 * 100 * train._RESPONSE_BYTES_PER_TOKEN)
    batches = train.minibatches(sequences, ranks=2)
    assert [len(batch) for batch in batches] == [3, 2, 2]
    assert sorted(s.advantage for batch in batches for s in batch) == [float(i) for i in range(7)]


def test_a_batch_smaller_than_the_ranks_is_filled_with_sequences_that_carry_no_loss():
    ((first, second, *fillers),) = train.minibatches([_sequence(4), _sequence(5)], ranks=4)
    assert (first.advantage, second.advantage) == (1.0, 1.0)
    assert len(fillers) == 2
    assert all(s.advantage == 0.0 and set(s.labels) == {IGNORE_INDEX} for s in fillers)


def test_data_parallel_ranks_leave_out_sequence_parallelism():
    backend = CortexConfig(base_url="http://x")
    dense = train.build_client_config(train.HubTrainingConfig(training_gpus=2), backend)
    assert train.data_parallel_ranks(types.SimpleNamespace(config=dense)) == 2
    moe = train.build_client_config(train.HubTrainingConfig(), backend, _catalog_job())
    assert train.data_parallel_ranks(types.SimpleNamespace(config=moe)) == 1


class _ReplayClient:
    """Records what a router-replay job is sent."""

    def __init__(self, router_replay):
        job = _catalog_job()
        job["sub_job_configs"][0]["training_config"]["router_replay"] = router_replay
        self.config = types.SimpleNamespace(to_cortex=lambda: job["sub_job_configs"])
        self.jobs = types.SimpleNamespace(sampling="j:sampling:0")
        self.sent = []

    def bootstrap_router_replay(self, max_cache_bytes):
        self.sent.append(("bootstrap", max_cache_bytes))

    def router_replay_discard(self, sample_ids):
        self.sent.append(("discard", sample_ids))

    def fwd_bwd(self, batch, *, processing, router_replay):
        self.sent.append(("fwd_bwd", batch.get("rr_sample_ids"), router_replay))
        return {}

    def step(self, *, learning_rate):
        return {}


def test_an_moe_job_trains_each_sequence_with_the_routing_it_was_sampled_with():
    client = _ReplayClient(dict(enabled=True, max_cache_bytes=5))
    replay = train.RouterReplay(client, tokenizer=None)
    params, first = replay.tag(dict(max_tokens=4))
    assert params == dict(max_tokens=4, dss_sample_id=first)
    (_, last), (_, unused) = replay.tag({}), replay.tag({})
    turns = [_episode([1, 2], [3]), _episode([1, 2, 3, 9], [4], extended=True)]
    turns[0].sample_id, turns[1].sample_id = first, last
    sequence, _ = train.sequences_for([[_graded(1.0, turns), _graded(0.0, turns)]])
    # The last call was prompted with every token before it, so its routing is the sequence's.
    assert sequence.sample_id == last
    train.train_step(client, {}, sample_ids=replay.sample_ids([sequence]))
    replay.discard_unused()
    replay.discard_unused()
    assert client.sent == [
        ("bootstrap", 5),
        ("fwd_bwd", [last], dict(sampling_job_id="j:sampling:0")),
        ("discard", sorted([first, unused])),
    ]


def test_a_dense_job_has_no_router_replay():
    client = _ReplayClient(None)
    replay = train.RouterReplay(client, tokenizer=None)
    assert replay.tag(dict(max_tokens=4)) == (dict(max_tokens=4), None)
    train.train_step(client, {}, sample_ids=replay.sample_ids([_sequence(3)]))
    replay.discard_unused()
    assert client.sent == [("fwd_bwd", None, None)]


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


def test_scores_without_a_named_reward_stop_the_run_at_once(tmp_path):
    class _Unnamed:
        calls = 0

        def submit(self, groups, name):
            self.calls += 1
            future = concurrent.futures.Future()
            future.set_exception(RewardNameError("its verifier reported accuracy, style and none is named reward"))
            return future

    runner = _Unnamed()
    with pytest.raises(RewardNameError):
        train.run_groups(runner, [("org/task", "")], 2, "arctic-step1", tmp_path, retry_delays_s=(0,))
    assert runner.calls == 1


def test_only_numeric_cortex_metrics_are_kept():
    fwd_bwd = dict(metrics=dict(entropy=0.5, rank=0, skipped=True, shape=[1, 2]))
    assert train.cortex_metrics(fwd_bwd, dict(metrics=None)) == {"cortex/entropy": 0.5, "cortex/rank": 0.0}


def test_held_out_tasks_are_never_trained_on_and_the_split_is_repeatable():
    tasks = [(f"org/task-{i}", f"sha256:{i}") for i in range(10)]
    train_tasks, eval_tasks = train.split_tasks(tasks, 3)
    assert len(eval_tasks) == 3 and not set(train_tasks) & set(eval_tasks)
    assert sorted(train_tasks + eval_tasks) == sorted(tasks)
    assert train.split_tasks(tasks, 3) == (train_tasks, eval_tasks)
    assert train.split_tasks(tasks, 10)[0] == []


def test_batches_cover_every_task_before_repeating_one():
    tasks = [(f"org/task-{i}", "") for i in range(6)]
    first_pass = list(itertools.chain.from_iterable(itertools.islice(train.batches(tasks, 3, seed=0), 2)))
    assert sorted(first_pass) == sorted(tasks)
    small = list(itertools.islice(train.batches(tasks[:2], 3, seed=0), 4))
    assert all(len(batch) == 3 for batch in small)


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(group_size=1), "group_size: Input should be greater than or equal to 2"),
        (dict(max_tokens=32768), "max_tokens"),
        (dict(groups_per_batch=64), "128 MiB"),
        (dict(num_eval_tasks=8, eval_dataset="org/other"), "not both"),
        (dict(max_steps=0), "only evaluates"),
        (dict(training_gpus=0), "training_gpus=0 can only evaluate"),
        (dict(max_steps=0, num_eval_tasks=8, imitate="run"), "nothing to imitate for"),
        (dict(learning_rat=1e-5), "learning_rat: not a setting; did you mean learning_rate?"),
        (dict(start_from=dict(job="j")), "start_from"),
    ],
)
def test_settings_that_would_fail_after_provisioning_are_refused(tmp_path, settings, message):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match=message):
        train.load_config(path)


def test_a_run_that_only_evaluates_has_no_training_response_to_fit():
    assert train.HubTrainingConfig(max_steps=0, num_eval_tasks=8, max_seq_len=131072).max_seq_len == 131072


def test_an_empty_config_keeps_every_default(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{}")
    assert train.load_config(path) == train.HubTrainingConfig()
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        train.load_config(path)


def test_excluded_tasks_leave_the_rest_of_the_held_out_set_alone():
    tasks = [(f"org/task-{i}", f"sha256:{i}") for i in range(10)]
    _, eval_tasks = train.split_tasks(tasks, 3)
    dropped = eval_tasks[0][0]
    # By org/name or by name alone.
    assert train.without(eval_tasks, [dropped]) == eval_tasks[1:]
    assert train.without(eval_tasks, [dropped.split("/")[1]]) == eval_tasks[1:]


@pytest.fixture
def datasets(monkeypatch):
    listed = {
        "org/a": [(f"org/a{i}", "") for i in range(10)],
        "org/b": [("org/a0", "")] + [(f"org/b{i}", "") for i in range(4)],
    }

    async def dataset_tasks(name):
        return listed[name]

    monkeypatch.setattr(train, "dataset_tasks", dataset_tasks)
    return listed


def _names(tasks):
    return {name for name, _ in tasks}


def test_several_datasets_hold_out_tasks_of_each_and_share_none(datasets):
    split = train.dataset_split("org/a,org/b", train.HubTrainingConfig(num_eval_tasks=2))
    assert [(len(part["train"]), len(part["eval"])) for part in split.values()] == [(8, 2), (2, 2)]
    everything = [name for part in split.values() for tasks in part.values() for name, _ in tasks]
    assert len(everything) == len(set(everything)) == 14
    # Each dataset holds out what it would alone.
    alone = train.dataset_split("org/a", train.HubTrainingConfig(num_eval_tasks=2))
    assert split["org/a"] == alone["org/a"]


def test_a_task_is_excluded_from_whichever_part_has_it(datasets):
    config = train.HubTrainingConfig(num_eval_tasks=2, exclude_tasks=["org/a3", "a5"])
    part = train.dataset_split("org/a", config)["org/a"]
    assert not {"org/a3", "org/a5"} & (_names(part["train"]) | _names(part["eval"]))
    with pytest.raises(ValueError, match="doesn't have: org/nope"):
        train.dataset_split("org/a", train.HubTrainingConfig(exclude_tasks=["org/nope"]))


def test_a_screened_run_trains_on_the_tasks_solved_only_sometimes(tmp_path, datasets):
    scores = {"org/a0": [0.0, 1.0], "org/a1": [1.0, 1.0], "org/a2": [0.0, 0.0], "org/a3": [0.0, 1.0, 0.5]}
    group = [[_graded(score, [])[0] for score in task_scores] for task_scores in scores.values()]
    for index, (task, rollouts) in enumerate(zip(scores, group)):
        for repetition, rollout in enumerate(rollouts):
            stem = f"{task.split('/')[1]}_{index}_{repetition}"
            train.save_rollout(tmp_path / "trajectories/step_0/eval", stem, task, rollout, Grade(rollout.reward, {}))
    kept = train.solved_sometimes(datasets["org/a"], str(tmp_path))
    assert _names(kept) == {"org/a0", "org/a3"}
    with pytest.raises(ValueError, match="only some of the time"):
        train.solved_sometimes(datasets["org/b"][1:], str(tmp_path))
    with pytest.raises(ValueError, match="screened_by: .*no graded evaluation"):
        train.solved_sometimes(datasets["org/a"], str(tmp_path / "nope"))


def test_a_run_directory_starts_the_next_run_from_its_last_checkpoint(tmp_path):
    lines = [train.Checkpoint(job="j1", checkpoint=c).model_dump_json() for c in ("cp_1", "cp_2")]
    (tmp_path / "checkpoints.jsonl").write_text("\n".join(lines) + "\n")
    assert train.resolve_start(str(tmp_path)) == train.Checkpoint(job="j1", checkpoint="cp_2")
    with pytest.raises(ValueError, match="lists no checkpoints"):
        train.resolve_start(str(tmp_path / "missing"))


def test_a_saved_checkpoint_is_named_by_its_stage_path():
    saved = dict(stage_path="s3://stage/x/checkpoints/cp_0a1b-2c/global_step1/")
    assert train.checkpoint_id(saved) == "cp_0a1b-2c"
    assert train.checkpoint_id(dict(checkpoint_id="cp_9")) == "cp_9"
    with pytest.raises(ValueError, match="without naming it"):
        train.checkpoint_id(dict(stage_path="s3://stage/x"))


def test_starting_from_a_checkpoint_starts_with_a_fresh_optimizer():
    backend = CortexConfig(base_url="http://localhost:1")
    fresh = train.build_client_config(train.HubTrainingConfig(), backend)
    assert "load_optimizer_states" not in fresh.to_cortex()[-1]["training_config"]
    training = train.build_client_config(train.HubTrainingConfig(), backend, load_optimizer=False).to_cortex()[-1]
    training = training["training_config"]
    assert training["load_optimizer_states"] is False


def test_a_run_can_choose_its_gpu_type_and_hears_when_it_would_queue():
    backend = CortexConfig(base_url="http://localhost:1")
    default = train.build_client_config(train.HubTrainingConfig(), backend)
    chosen = train.build_client_config(train.HubTrainingConfig(hardware="b300"), backend)
    assert chosen.cortex_job == dict(hardware="B300", sub_job_configs=default.to_cortex())

    free = dict(H200=0, B300=40)
    warning = train.queue_warning(free, train.HubTrainingConfig())
    assert "needs 6 H200s and 0 are free. 40 B300s are free; set hardware" in warning
    assert train.queue_warning(free, train.HubTrainingConfig(hardware="b300")) == ""


def _catalog_job():
    """A model catalog job: fields the client config has no setting for, and the hardware to run on."""
    training = dict(n_gpus=8, max_seq_len=65536, sp_size=8, ep_size=4, peft_config=dict(r=32))
    return dict(
        hardware="H200",
        sub_job_configs=[
            dict(job_type="training", model_name="org/moe", training_config=training),
            dict(job_type="sampling", model_name="org/moe", inference_config=dict(n_gpus=8, max_seq_len=65536)),
        ],
    )


def test_a_catalog_job_is_created_as_it_is(monkeypatch):
    job = _catalog_job()
    config = train.HubTrainingConfig(model_name="org/moe", training_gpus=8, sampling_gpus=8, max_seq_len=65536)
    client_config = train.build_client_config(config, CortexConfig(base_url="http://x", job_comment="me"), job)
    sent = []
    transport = CortexTransport(client_config.backend)
    monkeypatch.setattr(transport, "call", lambda request: sent.append(request.body) or dict(job_id="j"))
    transport.start(client_config)
    assert sent == [dict(job, comment="me")]


def test_a_catalog_job_syncs_its_adapter_or_its_full_weights():
    # Cortex refuses to sync a LoRA job's weights in the full-weights format, and stops the sampler.
    backend, job = CortexConfig(base_url="http://x"), _catalog_job()
    client = train.build_client_config(train.HubTrainingConfig(), backend, job)
    assert _resolve_weight_format(client, None) == "lora"
    del job["sub_job_configs"][0]["training_config"]["peft_config"]
    client = train.build_client_config(train.HubTrainingConfig(lora_rank=0), backend, job)
    assert _resolve_weight_format(client, None) is None


def test_a_catalog_job_starting_from_a_checkpoint_starts_with_a_fresh_optimizer():
    job = _catalog_job()
    backend = CortexConfig(base_url="http://x")
    client = train.build_client_config(train.HubTrainingConfig(), backend, job, load_optimizer=False)
    (training, _) = client.to_cortex()
    assert training["training_config"]["load_optimizer_states"] is False
    assert job == _catalog_job()


def test_the_cortex_job_outlasts_a_hub_queue_unless_the_connection_says_otherwise(monkeypatch):
    planned = []
    monkeypatch.setattr(train, "plan", lambda dataset, config, backend, split: planned.append(backend) or _Plan())
    config = train.HubTrainingConfig(idle_timeout_minutes=90)
    train.run("org/data", config, CortexConfig(base_url="http://localhost:1"), check=True)
    train.run("org/data", config, CortexConfig(base_url="http://localhost:1", idle_timeout_seconds=600), check=True)
    assert [backend.idle_timeout_seconds for backend in planned] == [5400, 600]


class _Tokenizer:
    """One token per character. ``rewrites`` drops earlier assistant turns' thinking, as Qwen3's template does."""

    def __init__(self, rewrites=False):
        self.rewrites = rewrites

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False):
        text = f"({','.join(t['function']['name'] for t in tools or [])})"
        for index, message in enumerate(messages):
            content = message["content"]
            if self.rewrites and message["role"] == "assistant" and index < len(messages) - 1:
                content = content.replace("hm ", "")
            text += f"<{message['role'][0]}>{content}|"
        return text + ("<a>" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def _trained_text(sequence):
    return "".join(chr(label) if label != IGNORE_INDEX else "." for label in sequence.labels)


@pytest.mark.parametrize(
    "rewrites, trained",
    [(False, ["........hm ls|.......done|"]), (True, ["........hm ls|", "...................done|"])],
)
def test_imitation_trains_the_assistant_turns_of_solved_rollouts(tmp_path, rewrites, trained):
    messages = [
        dict(role="user", content="q"),
        dict(role="assistant", content="hm ls"),
        dict(role="tool", content=""),
        dict(role="assistant", content="done"),
    ]
    for stem, task, reward in (("a", "org/a", 1.0), ("b", "org/failed", 0.0), ("c", "org/held-out", 1.0)):
        rollout = HubRollout([], reward, {}, messages=messages, tools=[dict(function=dict(name="b"))])
        train.save_rollout(tmp_path / "trajectories/step_0/eval", stem, task, rollout, Grade(reward, {}))
    found = train.imitation_sequences(str(tmp_path), {"org/held-out"}, _Tokenizer(rewrites), {}, 100)
    # Only the assistant turns are trained, each once, whether or not the template rewrites the turns before it.
    texts = [_trained_text(sequence) for sequence in found]
    assert [text.strip(".") for text in texts] == [text.strip(".") for text in trained]
    assert "".join(texts).replace(".", "") == "hm ls|done|"
    assert all(sequence.advantage == 1.0 for sequence in found)
    with pytest.raises(ValueError, match="no solved rollout"):
        train.imitation_sequences(str(tmp_path), {"org/held-out", "org/a"}, _Tokenizer(), {}, 100)


class _Runner:
    """Grades every group half right, and remembers which tasks each training step ran."""

    def __init__(self):
        self.trained = {}

    def submit(self, groups, name):
        if "eval" not in name:
            self.trained[name] = [group.task for group in groups]
        future = concurrent.futures.Future()
        future.set_result([[_graded(float(i % 2), [_episode([1], [2])]) for i in range(g.n)] for g in groups])
        return future


class _TrainingClient:
    """Saves checkpoints until step ``dies_after``, then fails its next training step."""

    def __init__(self, dies_after=None):
        self.transport = types.SimpleNamespace(job_id="job-1")
        self.steps, self.dies_after = 0, dies_after

    def sync_weights(self):
        self.steps += 1

    def save_checkpoint(self):
        return dict(checkpoint_id=f"cp_{self.steps}")


@pytest.fixture
def fake_step(monkeypatch):
    def step(client, *args, **kwargs):
        if client.steps == client.dies_after:
            raise RuntimeError("the Cortex job died")
        return dict(avg_loss=0.0), {}

    monkeypatch.setattr(train, "train_step", step)


def _run_loop(run_dir, config, client, done=0):
    run_dir.mkdir(exist_ok=True)
    settings = dict(dataset="org/data", **config.model_dump(mode="json"))
    (run_dir / "config.json").write_text(json.dumps(settings))
    tasks = [(f"org/t{i}", "") for i in range(7)]
    plan = types.SimpleNamespace(dataset="org/data", train_tasks=tasks, eval_tasks=[("org/held-out", "")])
    runner = _Runner()
    try:
        train.train(config, client, runner, 0, plan, run_dir, done=done)
    except RuntimeError:
        pass
    return runner.trained


def test_a_resumed_run_trains_the_steps_the_crash_cost_and_no_others(tmp_path, fake_step):
    config = train.HubTrainingConfig(num_eval_tasks=1, groups_per_batch=2, group_size=2, max_steps=8, save_every=3)
    whole = _run_loop(tmp_path / "whole", config, _TrainingClient())

    run_dir = tmp_path / "crashed"
    before = _run_loop(run_dir, config, _TrainingClient(dies_after=5))
    progress = train.saved_progress(run_dir, "org/data", config)
    assert (progress.step, progress.checkpoint.checkpoint) == (3, "cp_3")
    train.set_aside_after(run_dir, progress)
    after = _run_loop(run_dir, config, _TrainingClient(), done=progress.step)

    assert list(after) == [f"arctic-step{step}" for step in range(4, 9)]
    assert {**before, **after} == whole
    assert [json.loads(row)["step"] for row in (run_dir / "metrics.jsonl").open()] == list(range(9))
    # The rollouts of the steps that ran twice are kept, apart from the run's own.
    assert {path.name for path in run_dir.glob("set-aside/*/*")} == {"step_4", "step_5", "step_6"}


def test_a_run_that_stopped_before_its_first_checkpoint_starts_over(tmp_path, fake_step):
    config = train.HubTrainingConfig(num_eval_tasks=1, groups_per_batch=2, group_size=2, max_steps=8, save_every=3)
    _run_loop(tmp_path / "run", config, _TrainingClient(dies_after=1))
    train.set_aside_after(tmp_path / "run", train.saved_progress(tmp_path / "run", "org/data", config))
    assert (tmp_path / "run/metrics.jsonl").read_text() == ""
    assert not list((tmp_path / "run/trajectories").iterdir())
    assert {path.name for path in (tmp_path / "run").glob("set-aside/*/*")} >= {"step_0", "step_1"}


def test_a_new_run_imitates_before_it_evaluates_and_a_resumed_one_does_not(tmp_path, monkeypatch):
    sizes = []
    monkeypatch.setattr(
        train, "train_step", lambda c, kwargs, **k: sizes.append(len(kwargs["input_ids"])) or ({"avg_loss": 0.0}, {})
    )
    config = train.HubTrainingConfig(max_steps=1, groups_per_batch=2, group_size=2, num_eval_tasks=1)
    plan = types.SimpleNamespace(dataset="org/data", train_tasks=[("org/t", "")], eval_tasks=[("org/held-out", "")])
    sequences = [_sequence(4) for _ in range(9)]
    train.train(config, _TrainingClient(), _Runner(), 0, plan, tmp_path, ranks=2, imitation=sequences)
    # The ninth is too few for two ranks, so it joins the last full batch.
    assert sizes[:2] == [4, 5]
    sizes.clear()
    train.train(config, _TrainingClient(), _Runner(), 0, plan, tmp_path, ranks=2, imitation=sequences, done=1)
    assert sizes == []


def test_only_the_same_run_can_be_resumed_and_only_once_it_stopped(tmp_path):
    config = train.HubTrainingConfig()
    assert train.saved_progress(tmp_path, "org/data", config) == train.Progress()
    _run_loop(tmp_path, config.model_copy(update={"max_steps": 0}), _TrainingClient())
    # Training longer is the same run; training on other data, or at another rate, isn't.
    assert train.saved_progress(tmp_path, "org/data", config).step == 0
    with pytest.raises(ValueError, match="dataset, learning_rate changed"):
        train.saved_progress(tmp_path, "org/other", config.model_copy(update={"learning_rate": 1e-3}))
    (tmp_path / "pid").write_text(str(os.getpid()))
    with pytest.raises(ValueError, match="is still running"):
        train.saved_progress(tmp_path, "org/data", config)
    with pytest.raises(ValueError, match="already holds a run"):
        train.run("org/data", config, CortexConfig(base_url="http://x"), tmp_path)


class _Plan:
    def summary(self, config):
        return {}


def test_lora_settings_compare_as_cortex_reports_a_job_s_adapter():
    # A start_from checkpoint is refused unless its job's peft_config matches these.
    assert train.HubTrainingConfig().lora == (32, "all-linear")
    assert train.HubTrainingConfig(lora_rank=8, lora_target_modules="q_proj,v_proj").lora == (8, ["q_proj", "v_proj"])
    assert train.HubTrainingConfig(lora_target_modules="q_proj").lora == (32, ["q_proj"])
    assert train.HubTrainingConfig(lora_target_modules=r".*\.(q_a|kv)_proj$").lora == (32, r".*\.(q_a|kv)_proj$")
    assert train.HubTrainingConfig(lora_rank=0).lora == (0, None)
