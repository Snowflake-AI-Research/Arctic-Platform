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

"""Router replay on Cortex: the job bodies, the sample ids of the sampler's generations, and the
training rows that replay them. Nothing reaches Cortex."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic_config.cli import ConfigFileError

from arctic_platform.integrations.prime_rl import jobs as jobs_module
from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.config import CortexWorkerConfig
from arctic_platform.integrations.prime_rl.jobs import job_body
from arctic_platform.integrations.prime_rl.jobs import training_sub_job
from arctic_platform.integrations.prime_rl.replay import REPLAY_ID_PREFIX
from arctic_platform.integrations.prime_rl.replay import REPLAY_META_FIELDS
from arctic_platform.integrations.prime_rl.replay import TRAJECTORY_ID_PREFIX

from .test_payload import micro_batches
from .test_payload import opd_sample

pytest.importorskip("i3_math")
pytest.importorskip("i3_logic")

SAMPLE_LINE_EXAMPLE = "qwen3.6-35b-a3b/math-logic-mopd-router-replay.toml"


@pytest.fixture
def replay_dict(example_dict):
    """An opd run of an MoE with router replay on."""
    if SAMPLE_LINE:
        data = example_dict(SAMPLE_LINE_EXAMPLE)
    else:
        data = example_dict("qwen3.5-4b/math-i3-opd.toml")
        data["model"] = {"name": "Qwen/Qwen3.6-35B-A3B"}
        data["trainer"]["model"].update(ep=8, attn="flash_attention_3", freeze_moe_router=False)
        data["trainer"]["enable_router_replay"] = True
        data["cortex"]["training"].update(model_provider="arctic", num_gpus=8, sp_size=4, zero_stage=2)
    data["cortex"].pop("checkpoint", None)
    return data


def test_the_jobs_capture_and_replay_routing(load_config, replay_dict):
    replay_dict["cortex"]["router_replay"] = {"mode": "best_effort", "sampling_cache_bytes": 1 << 30}
    config = load_config(replay_dict)
    training = training_sub_job(config)["training_config"]
    assert training["router_replay"] == {"enabled": True, "mode": "best_effort", "max_cache_bytes": 5 << 30}
    sampling = next(sub for sub in job_body(config)["sub_job_configs"] if sub["job_type"] == "sampling")
    assert sampling["inference_config"]["router_replay"] == {"enabled": True, "max_cache_bytes": 1 << 30}


def test_without_router_replay_the_jobs_capture_nothing(load_config, replay_dict):
    replay_dict["trainer"]["enable_router_replay"] = False
    config = load_config(replay_dict)
    assert "router_replay" not in training_sub_job(config)["training_config"]
    sampling = next(sub for sub in job_body(config)["sub_job_configs"] if sub["job_type"] == "sampling")
    assert "router_replay" not in sampling["inference_config"]


def test_router_replay_needs_the_moe_provider(load_config, replay_dict):
    replay_dict["trainer"]["model"]["ep"] = 1
    replay_dict["cortex"]["training"].update(model_provider="liger", sp_size=1)
    with pytest.raises(ConfigFileError, match="needs the MoE"):
        load_config(replay_dict)


def test_the_horizon_covers_the_off_policy_window(load_config, replay_dict):
    replay_dict["orchestrator"]["max_off_policy_steps"] = 3
    config = load_config(replay_dict)
    assert config.router_replay_horizon == 3 + (getattr(config.orchestrator, "max_async_level", None) or 1) + 2


class FakeSampler:
    """The sampling sub-job: completes every prompt with the next queued completion, and records the
    capture of a request with a replay id the way the inference server does."""

    def __init__(self) -> None:
        self.completions: list[list[int]] = []
        self.params: list[dict] = []
        self.routing_keys: list[str | None] = []
        self.discarded: list[list[str]] = []
        self.captures: dict[str, int] = {}
        self.fail = False
        self.marker = True

    async def generate(self, prompts, *, sampling_params, routing_key) -> list[dict]:
        [prompt], [params] = prompts, sampling_params
        self.params.append(params)
        self.routing_keys.extend(routing_key)
        if self.fail:
            raise ConnectionError("the sampler died")
        completion = self.completions.pop(0)
        result = {"token_ids": completion, "logprobs": [-0.5] * len(completion), "finish_reason": "stop"}
        replay_id = params.get("dss_router_replay_id")
        if replay_id is not None and self.marker:
            prefix_id = (params.get("extra_args") or {}).get("dss_router_replay_prefix_id")
            capture_len = len(prompt) + len(completion) - 1
            self.captures[replay_id] = capture_len
            result["router_replay"] = {
                "sample_id": replay_id,
                "replay_id": replay_id,
                "trajectory_id": params["dss_sample_id"],
                "request_id": f"req-{len(self.params)}",
                "replica": "replica-0",
                "prompt_len": len(prompt),
                "generation_len": len(completion),
                "capture_len": capture_len,
                "prefix_len": self.captures.get(prefix_id, 0) if prefix_id else 0,
            }
        return [result]

    async def router_replay_discard(self, sample_ids: list[str]) -> None:
        self.discarded.append(list(sample_ids))
        for sample_id in sample_ids:
            self.captures.pop(sample_id, None)


class FakeTraining:
    def __init__(self) -> None:
        self.jobs = SimpleNamespace(sampling="JOB:sampling:0", require=lambda kind: f"JOB:{kind}:0")
        self.transport = self
        self.fwd_bwd_calls: list[tuple[dict, dict | None]] = []
        self.sync_result: dict = {}

    def fwd_bwd(self, payload: dict, processing: dict, router_replay: dict | None = None) -> dict:
        self.fwd_bwd_calls.append((payload, router_replay))
        context = payload["context"]
        covered = (np.isfinite(context["teacher_log_probs_shifted"].numpy()) & context["loss_mask"].numpy()).sum()
        return {
            "metrics": {"teacher_term_token_count": float(covered), "teacher_log_ratio_sum": -0.5},
            "avg_loss": 0.1,
        }

    def step(self) -> dict:
        return {"grad_norm": 1.0, "last_lr": [2e-6]}

    def call(self, request) -> dict:
        return self.sync_result


class Batches:
    def __init__(self, *batches) -> None:
        self.batches = list(batches)

    def can_receive(self) -> bool:
        return bool(self.batches)

    def receive(self):
        return self.batches.pop(0)


def make_worker(w, monkeypatch, config, **overrides) -> Any:
    worker = w.CortexWorker(
        CortexWorkerConfig(
            cortex=config.cortex,
            job_id="JOB",
            trainer=config.trainer,
            max_model_len=config.orchestrator.seq_len,
            renderer=config.orchestrator.renderer,
            loss_components=config.loss_components,
            run_dir=Path(config.output_dir) / "run",
            router_replay_horizon=config.router_replay_horizon,
            **overrides,
        )
    )
    worker.output_dir.mkdir(parents=True, exist_ok=True)
    worker.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [ord(char) for char in text])
    worker.sampler = FakeSampler()
    worker.training = FakeTraining()
    worker.logged_steps = []

    async def log(metrics: dict, step: int) -> None:
        worker.logged = metrics
        worker.logged_steps.append(metrics)

    monkeypatch.setattr(worker.monitors, "log", log)
    return worker


async def acknowledge(w, output_dir: Path) -> None:
    """The pinned prime-rl's orchestrator side of the broadcast handshake."""
    if SAMPLE_LINE:
        return
    broadcast_dir = w.get_broadcast_dir(output_dir)
    while True:
        for ready in broadcast_dir.glob(f"step_*/{w.SENDER_READY_MARKER}"):
            (ready.parent / w.RECEIVER_READY_MARKER).touch()
        await asyncio.sleep(0.01)


async def train(w, worker) -> None:
    acknowledger = asyncio.create_task(acknowledge(w, worker.output_dir))
    try:
        await worker.train()
    finally:
        acknowledger.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await acknowledger


async def sample(worker, row, prompt_len: int, *, session: str | None = None, **params) -> dict:
    worker.sampler.completions.append(row.token_ids[prompt_len:])
    return await worker.generate(row.token_ids[:prompt_len], params, session, replay=True)


def test_generations_carry_replay_ids_and_token_stops(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    row = opd_sample(4, 3)
    asyncio.run(sample(worker, row, 4, session="rollout-1", stop=["</s>", 7], max_tokens=8))
    [params] = worker.sampler.params
    assert params["dss_sample_id"].startswith(TRAJECTORY_ID_PREFIX)
    assert params["dss_router_replay_id"].startswith(REPLAY_ID_PREFIX)
    assert "extra_args" not in params  # a first turn continues no capture
    assert params["dss_stop_token_sequences"] == [[ord(char) for char in "</s>"]]
    # The sampler is picked by the trajectory, so later turns find this capture on it.
    assert worker.sampler.routing_keys == [params["dss_sample_id"]]
    # A generation outside the token route (chat completions, keepalive) captures no routing.
    worker.sampler.completions.append([5])
    asyncio.run(worker.generate([1, 2], {}, "rollout-1"))
    assert not {"dss_sample_id", "dss_router_replay_id"} & set(worker.sampler.params[1])
    assert worker.sampler.routing_keys[1] == "rollout-1"


def test_later_turns_continue_the_previous_capture(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    full = opd_sample(5, 6, seed=1)
    for prompt_len, end in ((5, 7), (8, 9), (10, 11)):
        worker.sampler.completions.append(full.token_ids[prompt_len:end])
        asyncio.run(worker.generate(full.token_ids[:prompt_len], {}, "rollout-1", replay=True))
    turn1, turn2, turn3 = worker.sampler.params
    assert len({turn1["dss_sample_id"], turn2["dss_sample_id"], turn3["dss_sample_id"]}) == 1
    assert len({turn1["dss_router_replay_id"], turn2["dss_router_replay_id"], turn3["dss_router_replay_id"]}) == 3
    assert turn2["extra_args"] == {"dss_router_replay_prefix_id": turn1["dss_router_replay_id"]}
    assert turn3["extra_args"] == {"dss_router_replay_prefix_id": turn2["dss_router_replay_id"]}
    assert set(worker.sampler.routing_keys) == {turn1["dss_sample_id"]}
    # The superseded captures wait for the next discard; the last turn's covers the row.
    assert worker.replay.take_discards() == [turn1["dss_router_replay_id"], turn2["dss_router_replay_id"]]
    [capture] = worker.replay.match([np.asarray(full.token_ids[:11])])
    assert capture.replay_id == turn3["dss_router_replay_id"]
    assert capture.meta["capture_len"] == 10 and capture.meta["trajectory_id"] == turn1["dss_sample_id"]
    assert worker.replay.prefix_misses == 0


def test_a_prompt_that_rewrites_the_context_starts_a_new_trajectory(
    worker_module, load_config, replay_dict, monkeypatch
):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    first, second = opd_sample(5, 2, seed=1), opd_sample(6, 2, seed=2)
    asyncio.run(sample(worker, first, 5, session="rollout-1"))
    asyncio.run(sample(worker, second, 6, session="rollout-1"))
    turn1, turn2 = worker.sampler.params
    assert turn2["dss_sample_id"] != turn1["dss_sample_id"] and "extra_args" not in turn2
    assert worker.replay.take_discards() == []
    matched = worker.replay.match([np.asarray(first.token_ids), np.asarray(second.token_ids)])
    assert [capture.replay_id for capture in matched] == [turn1["dss_router_replay_id"], turn2["dss_router_replay_id"]]


def test_superseded_captures_are_discarded_eagerly(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    monkeypatch.setattr(worker_module, "DISCARD_EAGERLY", 2)
    full = opd_sample(3, 6, seed=1)

    async def turns() -> None:
        for prompt_len in (3, 5, 7):
            worker.sampler.completions.append(full.token_ids[prompt_len : prompt_len + 2])
            await worker.generate(full.token_ids[:prompt_len], {}, "rollout-1", replay=True)
        await worker.discarding

    asyncio.run(turns())
    ids = [params["dss_router_replay_id"] for params in worker.sampler.params]
    assert worker.sampler.discarded == [ids[:2]]
    assert list(worker.sampler.captures) == ids[2:]


def test_a_failed_generation_is_discarded(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    worker.sampler.fail = True
    with pytest.raises(ConnectionError):
        asyncio.run(sample(worker, opd_sample(4, 3), 4))
    assert worker.replay.take_discards(0) == [worker.sampler.params[0]["dss_router_replay_id"]]


def test_a_generation_without_a_capture_record_is_not_replayed(worker_module, load_config, replay_dict, monkeypatch):
    replay_dict["max_steps"] = 1
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    worker.sampler.marker = False
    rows = opd_sample(5, 4, seed=1), opd_sample(3, 3, seed=2)
    for row, prompt_len in zip(rows, (5, 3)):
        asyncio.run(sample(worker, row, prompt_len))
    assert worker.replay.missing_records == 2
    worker.receiver = Batches(micro_batches(*rows))
    with pytest.raises(RuntimeError, match="2 generation\\(s\\) came back without a valid router-replay record"):
        asyncio.run(train(w, worker))


def multi_turn_rows(worker) -> tuple[Any, Any, list[str]]:
    """Two rollouts through the worker: a two-turn one and a one-turn one; their capture ids."""
    first, second = opd_sample(5, 4, seed=1), opd_sample(3, 3, seed=2)
    turn1 = opd_sample(5, 2, seed=1)
    asyncio.run(sample(worker, turn1, 5, session="rollout-1"))
    first.token_ids[:7] = turn1.token_ids
    asyncio.run(sample(worker, first, 7, session="rollout-1"))
    asyncio.run(sample(worker, second, 3, session="rollout-2"))
    return first, second, [params["dss_router_replay_id"] for params in worker.sampler.params]


def test_training_rows_replay_the_capture_of_their_last_turn(worker_module, load_config, replay_dict, monkeypatch):
    replay_dict["max_steps"] = 1
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    first, second, (turn1_id, first_id, second_id) = multi_turn_rows(worker)
    worker.receiver = Batches(micro_batches(first, second))

    asyncio.run(train(w, worker))

    [(payload, router_replay)] = worker.training.fwd_bwd_calls
    assert router_replay == {"sampling_job_id": "JOB:sampling:0", "identity_version": 1}
    rows = payload["context"]["input_ids"].numpy()
    lengths = [int((row != 0).sum()) for row in rows]
    assert dict(zip(lengths, payload["rr_sample_ids"])) == {
        len(first.token_ids): first_id,
        len(second.token_ids): second_id,
    }
    # Each row sends the sampler's record of its capture, which covers the row but its last token.
    for length, sample_id, meta in zip(lengths, payload["rr_sample_ids"], payload["rr_replay_meta"]):
        assert set(meta) == set(REPLAY_META_FIELDS)
        assert meta["replay_id"] == meta["sample_id"] == sample_id and meta["capture_len"] == length - 1
    assert payload["rr_discard"] is True
    assert worker.sampler.discarded == [[turn1_id]]
    assert worker.logged["router_replay/unmatched_samples"] == 0.0
    assert worker.logged["router_replay/prefix_misses"] == 0.0


def test_an_off_policy_row_trains_steps_after_its_generation(worker_module, load_config, replay_dict, monkeypatch):
    replay_dict["max_steps"] = 3
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    assert worker.replay.horizon >= 3
    first, second, (_, first_id, second_id) = multi_turn_rows(worker)
    late, other = opd_sample(4, 4, seed=5), opd_sample(6, 2, seed=6)
    for row, prompt_len in ((late, 4), (other, 6)):
        asyncio.run(sample(worker, row, prompt_len))
    late_id = worker.sampler.params[-2]["dss_router_replay_id"]
    # Policy v0's rollout of `late` trains at step 3, two policies later.
    filler = [opd_sample(5, 3, seed=10 + index) for index in range(4)]
    for row in filler:
        asyncio.run(sample(worker, row, 5))
    worker.receiver = Batches(
        micro_batches(first, second), micro_batches(filler[0], filler[1]), micro_batches(late, other)
    )

    asyncio.run(train(w, worker))

    assert late_id in worker.training.fwd_bwd_calls[2][0]["rr_sample_ids"]
    # The two filler captures no row trained are still held within the horizon.
    assert [len(ids) for ids in worker.replay.by_tokens.values()] == [1, 1]


def test_a_capture_no_row_trains_expires(worker_module, load_config, replay_dict, monkeypatch):
    """A filtered rollout never reaches the worker: its capture is discarded after the horizon."""
    replay_dict["max_steps"] = 1
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    first, second, _ = multi_turn_rows(worker)
    filtered = opd_sample(4, 4, seed=7)
    asyncio.run(sample(worker, filtered, 4, session="rollout-3"))
    filtered_id = worker.sampler.params[-1]["dss_router_replay_id"]
    worker.receiver = Batches(micro_batches(first, second))
    asyncio.run(train(w, worker))
    assert filtered_id in worker.replay.captures
    worker.replay.horizon = 1
    assert worker.replay.take_discards(1) == [filtered_id]
    assert "rollout-3" not in worker.replay.sessions


def test_a_strict_run_fails_on_a_row_without_routing(worker_module, load_config, replay_dict, monkeypatch):
    replay_dict["max_steps"] = 1
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    worker.receiver = Batches(micro_batches(opd_sample(5, 4, seed=1), opd_sample(3, 3, seed=2)))
    with pytest.raises(RuntimeError, match="match no capture of the sampler"):
        asyncio.run(train(w, worker))
    assert worker.training.fwd_bwd_calls == []


def test_a_best_effort_run_routes_a_row_without_routing_with_the_gate(
    worker_module, load_config, replay_dict, monkeypatch
):
    replay_dict["max_steps"] = 1
    replay_dict["cortex"]["router_replay"] = {"mode": "best_effort"}
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    known, unknown = opd_sample(5, 4, seed=1), opd_sample(3, 3, seed=2)
    asyncio.run(sample(worker, known, 5))
    known_id = worker.sampler.params[0]["dss_router_replay_id"]
    worker.receiver = Batches(micro_batches(known, unknown))

    asyncio.run(train(w, worker))

    [(payload, _)] = worker.training.fwd_bwd_calls
    ids = payload["rr_sample_ids"]
    assert known_id in ids
    [placeholder] = set(ids) - {known_id}
    # Cortex takes only exact ids in an exact batch: the placeholder is one, with a record of the row.
    assert placeholder.startswith(REPLAY_ID_PREFIX) and placeholder.endswith("-unmatched")
    meta = payload["rr_replay_meta"][ids.index(placeholder)]
    assert meta["replay_id"] == placeholder and meta["capture_len"] == len(unknown.token_ids) - 1
    assert meta["prompt_len"] + meta["generation_len"] - 1 == meta["capture_len"]
    assert worker.logged["router_replay/unmatched_samples"] == 1.0


def test_the_weight_sync_reports_whether_it_cleared_the_cache(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict), recompute_kv_on_update=True)
    worker.training.sync_result = {
        "targets": [{"recv": {"strategy": "pause", "pause_mode": "keep", "clear_cache": True}}]
    }
    assert asyncio.run(worker.sync_weights())["weight_sync/clear_cache"] == 1.0
    worker.training.sync_result = {"status": "ok"}
    assert "weight_sync/clear_cache" not in asyncio.run(worker.sync_weights())
    worker.training.sync_result = {"targets": [{"recv": {"clear_cache": False}}]}
    with pytest.raises(RuntimeError, match="kept its prefix cache"):
        asyncio.run(worker.sync_weights())
    # Without recompute_kv_on_update a sync that keeps the cache is only reported.
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    worker.training.sync_result = {"targets": [{"recv": {"clear_cache": False}}]}
    assert asyncio.run(worker.sync_weights())["weight_sync/clear_cache"] == 0.0


class RecordingLogger:
    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []

    def __getattr__(self, level: str):
        return lambda message: self.records.append((level, message))


SYNC_TARGET = ("info", "Weight sync from JOB:training:0 to JOB:sampling:0")


def test_every_weight_sync_logs_its_source_and_target(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    worker.logger = RecordingLogger()
    worker.training.sync_result = {"status": "ok"}
    asyncio.run(worker.sync_weights())
    asyncio.run(worker.sync_weights())
    assert [record for record in worker.logger.records if record[0] == "info"] == [SYNC_TARGET, SYNC_TARGET]


def test_the_first_weight_sync_logs_the_cache_answer(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict), recompute_kv_on_update=True)
    worker.logger = RecordingLogger()
    worker.training.sync_result = {"targets": [{"recv": {"clear_cache": True}}]}
    asyncio.run(worker.sync_weights())
    asyncio.run(worker.sync_weights())
    assert worker.logger.records == [
        SYNC_TARGET,
        ("info", "The weight sync cleared the sampler's prefix cache"),
        SYNC_TARGET,
    ]
    # A sampler that does not say leaves recompute_kv_on_update unchecked, which the worker warns about once.
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict), recompute_kv_on_update=True)
    worker.logger = RecordingLogger()
    worker.training.sync_result = {"status": "ok"}
    asyncio.run(worker.sync_weights())
    asyncio.run(worker.sync_weights())
    [(level, message)] = [record for record in worker.logger.records if record != SYNC_TARGET]
    assert level == "warning" and "recompute_kv_on_update cannot be checked" in message


def test_a_job_that_terminates_before_running_fails_the_wait(monkeypatch):
    cortex_jobs = object.__new__(jobs_module.CortexJobs)
    monkeypatch.setattr(cortex_jobs, "get", lambda job_id: {"status": "TERMINATED", "sub_jobs": []}, raising=False)
    with pytest.raises(RuntimeError, match="ended terminated before running"):
        cortex_jobs.wait_running("JOB", timeout=60.0)
