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

from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.config import CortexWorkerConfig
from arctic_platform.integrations.prime_rl.jobs import job_body
from arctic_platform.integrations.prime_rl.jobs import training_sub_job
from arctic_platform.integrations.prime_rl.replay import SAMPLE_ID_PREFIX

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
    """The sampling sub-job: completes every prompt with the next queued completion."""

    def __init__(self) -> None:
        self.completions: list[list[int]] = []
        self.params: list[dict] = []
        self.discarded: list[list[str]] = []
        self.fail = False

    async def generate(self, prompts, *, sampling_params, routing_key) -> list[dict]:
        self.params.append(sampling_params[0])
        if self.fail:
            raise ConnectionError("the sampler died")
        completion = self.completions.pop(0)
        return [{"token_ids": completion, "logprobs": [-0.5] * len(completion), "finish_reason": "stop"}]

    async def router_replay_discard(self, sample_ids: list[str]) -> None:
        self.discarded.append(list(sample_ids))


class FakeTraining:
    def __init__(self) -> None:
        self.jobs = SimpleNamespace(sampling="JOB:sampling:0", require=lambda kind: f"JOB:{kind}:0")
        self.transport = self
        self.fwd_bwd_calls: list[tuple[dict, dict | None]] = []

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
        return {}


class Batches:
    def __init__(self, *batches) -> None:
        self.batches = list(batches)

    def can_receive(self) -> bool:
        return bool(self.batches)

    def receive(self):
        return self.batches.pop(0)


def make_worker(w, monkeypatch, config) -> Any:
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
        )
    )
    worker.output_dir.mkdir(parents=True, exist_ok=True)
    worker.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [ord(char) for char in text])
    worker.sampler = FakeSampler()
    worker.training = FakeTraining()

    async def log(metrics: dict, step: int) -> None:
        worker.logged = metrics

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


def test_generations_carry_a_sample_id_and_token_stops(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    row = opd_sample(4, 3)
    asyncio.run(sample(worker, row, 4, stop=["</s>", 7], max_tokens=8))
    [params] = worker.sampler.params
    assert params["dss_sample_id"].startswith(SAMPLE_ID_PREFIX)
    assert params["dss_stop_token_sequences"] == [[ord(char) for char in "</s>"]]
    # A generation outside the token route (chat completions, keepalive) captures no routing.
    worker.sampler.completions.append([5])
    asyncio.run(worker.generate([1, 2], {}, None))
    assert "dss_sample_id" not in worker.sampler.params[1]


def test_a_failed_generation_is_discarded(worker_module, load_config, replay_dict, monkeypatch):
    worker = make_worker(worker_module, monkeypatch, load_config(replay_dict))
    worker.sampler.fail = True
    with pytest.raises(ConnectionError):
        asyncio.run(sample(worker, opd_sample(4, 3), 4))
    assert worker.replay.take_discards(0) == [worker.sampler.params[0]["dss_sample_id"]]


def test_training_rows_replay_their_generations(worker_module, load_config, replay_dict, monkeypatch):
    replay_dict["max_steps"] = 1
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    first, second = opd_sample(5, 4, seed=1), opd_sample(3, 3, seed=2)
    # A two-turn branch: the first turn's generation is superseded by the second's, which the row replays.
    turn1 = opd_sample(5, 2, seed=1)
    asyncio.run(sample(worker, turn1, 5, session="branch-1"))
    turn1_id = worker.sampler.params[0]["dss_sample_id"]
    first.token_ids[:7] = turn1.token_ids
    asyncio.run(sample(worker, first, 7, session="branch-1"))
    asyncio.run(sample(worker, second, 3, session="branch-2"))
    first_id, second_id = (params["dss_sample_id"] for params in worker.sampler.params[1:])
    worker.receiver = Batches(micro_batches(first, second))

    asyncio.run(train(w, worker))

    [(payload, router_replay)] = worker.training.fwd_bwd_calls
    assert router_replay == {"sampling_job_id": "JOB:sampling:0"}
    rows = payload["context"]["input_ids"].numpy()
    lengths = [int((row != 0).sum()) for row in rows]
    by_length = dict(zip(lengths, payload["rr_sample_ids"]))
    assert by_length == {len(first.token_ids): first_id, len(second.token_ids): second_id}
    assert payload["rr_discard"] is True
    assert worker.sampler.discarded == [[turn1_id]]
    assert worker.logged["router_replay/unmatched_samples"] == 0.0


def test_a_strict_run_fails_on_a_row_without_routing(worker_module, load_config, replay_dict, monkeypatch):
    replay_dict["max_steps"] = 1
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    worker.receiver = Batches(micro_batches(opd_sample(5, 4, seed=1), opd_sample(3, 3, seed=2)))
    with pytest.raises(RuntimeError, match="match no generation of the sampler"):
        asyncio.run(train(w, worker))


def test_a_best_effort_run_routes_a_row_without_routing_with_the_gate(
    worker_module, load_config, replay_dict, monkeypatch
):
    replay_dict["max_steps"] = 1
    replay_dict["cortex"]["router_replay"] = {"mode": "best_effort"}
    w = worker_module
    worker = make_worker(w, monkeypatch, load_config(replay_dict))
    known, unknown = opd_sample(5, 4, seed=1), opd_sample(3, 3, seed=2)
    asyncio.run(sample(worker, known, 5))
    known_id = worker.sampler.params[0]["dss_sample_id"]
    worker.receiver = Batches(micro_batches(known, unknown))

    asyncio.run(train(w, worker))

    [(payload, _)] = worker.training.fwd_bwd_calls
    ids = set(payload["rr_sample_ids"])
    assert known_id in ids
    [placeholder] = ids - {known_id}
    assert placeholder.endswith("-unmatched")
    assert worker.logged["router_replay/unmatched_samples"] == 1.0
