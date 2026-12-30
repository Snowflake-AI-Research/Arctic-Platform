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

"""The proof record (``cortex.proof_dir``) of a multi-teacher OPD run with router replay.

``simulated_run`` drives the worker's token route and training loop and one teacher proxy per
domain the way the orchestrator does: multi-turn rollouts with thinking, scored by their domain's
teacher, trained one step off-policy. Cortex is the fake sampler and training sub-job of
``test_router_replay``; the teachers' samplers are fakes too.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import orjson
import pytest
from prime_rl.orchestrator.algo.routing import stamp_loss_routing

from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.config import CortexTeacherProxyConfig
from arctic_platform.integrations.prime_rl.jobs import job_body
from arctic_platform.integrations.prime_rl.proof import CALLS_DIR
from arctic_platform.integrations.prime_rl.proof import DISCARDS_FILE
from arctic_platform.integrations.prime_rl.proof import JOB_FILE
from arctic_platform.integrations.prime_rl.proof import RUN_FILE
from arctic_platform.integrations.prime_rl.proof import STEPS_DIR
from arctic_platform.integrations.prime_rl.proof import TEACHERS_DIR
from arctic_platform.integrations.prime_rl.proof import ProofRecorder
from arctic_platform.integrations.prime_rl.proof import check_fresh
from arctic_platform.integrations.prime_rl.proof import from_f32
from arctic_platform.integrations.prime_rl.proof import run_record
from arctic_platform.integrations.prime_rl.proof import sequence_id
from arctic_platform.integrations.prime_rl.teacher import TeacherProxy

from .test_payload import TrainingSample
from .test_payload import micro_batches
from .test_router_replay import SAMPLE_LINE_EXAMPLE
from .test_router_replay import Batches
from .test_router_replay import FakeTraining
from .test_router_replay import acknowledge
from .test_router_replay import make_worker

DOMAINS = ("math", "logic", "trivia")
TURNS = {"math": 3, "logic": 2, "trivia": 1}
THINK, THINK_END, EOS = 1001, 1002, 1003
STEPS = 4


class FakeRequest:
    def __init__(self, body: dict, headers: dict | None = None) -> None:
        self.body = body
        self.headers = headers or {}

    async def json(self, loads=orjson.loads) -> dict:
        return loads(orjson.dumps(self.body))


class FakeTeacherSampler:
    """A teacher's Cortex sampling job: prompt log-probs that differ from teacher to teacher."""

    def __init__(self, offset: int) -> None:
        self.offset = offset

    async def generate(self, prompts, sampling_params, routing_key) -> list[dict]:
        [prompt] = prompts
        positions = [
            {str(token): {"logprob": -((token * 7 + index + self.offset) % 50) / 10.0 - 0.01, "rank": 1}}
            for index, token in enumerate(prompt[1:], start=1)
        ]
        return [{"token_ids": [0], "finish_reason": "length", "prompt_logprobs": [None, *positions]}]


class ProofTraining(FakeTraining):
    def __init__(self, job: dict) -> None:
        super().__init__()
        self.job = job

    def get_job(self) -> dict:
        return self.job


def mopd_dict(example_dict, proof_dir: Path | None) -> dict:
    """A router-replay OPD run of three domains, each with its own teacher proxy."""
    if SAMPLE_LINE:
        data = example_dict(SAMPLE_LINE_EXAMPLE)
        envs = data["orchestrator"]["train"]["env"]
    else:
        data = example_dict("qwen3.6-35b-a3b/math-logic-trivia-mopd.toml")
        data["trainer"]["enable_router_replay"] = True
        envs = data["orchestrator"]["train"]["source"]
    template_env, template_teacher = envs[0], data["cortex"]["teachers"][0]
    envs.clear()
    data["cortex"]["teachers"] = []
    for index, domain in enumerate(DOMAINS):
        port = 8101 + index
        url = f"http://localhost:{port}/v1"
        env = copy.deepcopy(template_env)
        env["name"] = domain
        env["algo"]["teacher"] = {"name": f"teacher-{domain}", "base_url": [url] if SAMPLE_LINE else url}
        envs.append(env)
        data["cortex"]["teachers"].append({**template_teacher, "name": f"teacher-{domain}", "port": port})
    data["cortex"].pop("checkpoint", None)
    data["max_steps"] = STEPS
    data["trainer"]["optim"].update(lr=2e-6, betas2=0.98, weight_decay=0.0)
    if proof_dir is not None:
        data["cortex"]["proof_dir"] = str(proof_dir)
    return data


def teacher_proxies(config) -> dict[str, TeacherProxy]:
    proxies = {}
    for offset, teacher in enumerate(config.cortex.teachers):
        proxy_config = CortexTeacherProxyConfig(
            cortex=config.cortex,
            teacher=teacher,
            job_id=f"TEACHER-JOB-{offset}",
            max_model_len=config.teacher_max_seq_len(teacher),
        )
        proxies[teacher.name.removeprefix("teacher-")] = TeacherProxy(proxy_config, sampler=FakeTeacherSampler(offset))
    return proxies


async def rollout(worker, rng, session: str, turns: int) -> tuple[list[int], list[bool], list[float]]:
    """One rollout through the token route: each turn reasons, closes the reasoning and answers; the
    next turn's prompt is the whole conversation so far plus an env response."""
    tokens = rng.integers(1, 1000, int(rng.integers(6, 12))).tolist()
    mask, logprobs = [False] * len(tokens), [0.0] * len(tokens)
    for turn in range(turns):
        completion = [
            *rng.integers(1, 1000, int(rng.integers(2, 5))).tolist(),
            THINK_END,
            *rng.integers(1, 1000, int(rng.integers(1, 4))).tolist(),
            EOS,
        ]
        worker.sampler.completions.append(completion)
        body = {"token_ids": tokens, "sampling_params": {"temperature": 1.0, "max_tokens": 64}}
        response = await worker.handle_generate(FakeRequest(body, {"X-Session-ID": session}))
        choice = orjson.loads(response.body)["choices"][0]
        tokens = tokens + choice["token_ids"]
        mask += [True] * len(choice["token_ids"])
        logprobs += [entry["logprob"] for entry in choice["logprobs"]["content"]]
        if turn < turns - 1:
            env_response = rng.integers(1, 1000, int(rng.integers(2, 5))).tolist()
            tokens += env_response
            mask += [False] * len(env_response)
            logprobs += [0.0] * len(env_response)
    return tokens, mask, logprobs


async def teacher_scores(proxy: TeacherProxy, tokens: list[int]) -> list[float]:
    """prime-rl's ref_logprobs of a sample: the teacher's prefill scores, 0.0 for the leading token."""
    body = {
        "model": proxy.teacher.name,
        "token_ids": tokens,
        "sampling_params": {"max_tokens": 1, "prompt_logprobs": 1},
    }
    response = orjson.loads((await proxy.handle_generate(FakeRequest(body))).body)
    return [0.0] + [next(iter(position.values()))["logprob"] for position in response["prompt_logprobs"][1:]]


async def simulated_run(w, worker, proxies: dict[str, TeacherProxy], *, per_domain: int = 2, seed: int = 0) -> None:
    """STEPS training steps of ``per_domain`` rollouts per domain, each batch sampled one policy before
    the one it trains, plus a rollout no step trains and an eval generation."""
    rng = np.random.default_rng(seed)
    sessions = itertools.count()

    async def batch() -> list:
        samples = []
        for domain in DOMAINS:
            for _ in range(per_domain):
                tokens, mask, logprobs = await rollout(worker, rng, f"rollout-{next(sessions)}", TURNS[domain])
                sample = TrainingSample(
                    token_ids=tokens, mask=mask, logprobs=logprobs, temperatures=[1.0] * len(tokens), env_name=domain
                )
                stamp_loss_routing(sample, "ref_kl")
                sample.ref_logprobs = await teacher_scores(proxies[domain], tokens)
                samples.append(sample)
        return samples

    await worker.record_job()
    worker.receiver = Batches()
    acknowledger = asyncio.create_task(acknowledge(w, worker.output_dir))
    train = asyncio.create_task(worker.train())
    try:
        pending = [await batch()]
        await rollout(worker, rng, "rollout-filtered", 2)
        worker.sampler.completions.append([7, THINK_END, 8, EOS])
        await worker.generate([1, 2, 3], {"max_tokens": 4}, "eval-0", route="chat")
        for step in range(1, STEPS + 1):
            if step < STEPS:
                pending.append(await batch())
            worker.receiver.batches.append(micro_batches(*pending.pop(0)))
            while worker.last_synced_step < step:
                if train.done():
                    train.result()
                await asyncio.sleep(0.01)
        await train
    finally:
        train.cancel()
        acknowledger.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await acknowledger
    await worker.discard_remaining()


def proof_worker(w, monkeypatch, config):
    worker = make_worker(w, monkeypatch, config)
    worker.training = ProofTraining(
        {"job_id": "JOB", "status": "JOB_STATE_RUNNING", "sub_jobs": job_body(config)["sub_job_configs"]}
    )
    worker.tokenizer = SimpleNamespace(
        encode=worker.tokenizer.encode,
        convert_tokens_to_ids=lambda token: {"<think>": THINK, "</think>": THINK_END}.get(token),
        unk_token_id=None,
    )
    return worker


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def prompts(calls: list[dict]) -> dict[int, list[int]]:
    """Every call's prompt, decoded from the delta encoding."""
    full: dict[int, list[int]] = {}
    out: dict[int, list[int]] = {}
    for call in sorted(calls, key=lambda call: call["call"]):
        prompt = call["prompt"] if call["base"] is None else full[call["base"]][: call["base_len"]] + call["prompt"]
        assert len(prompt) == call["prompt_len"]
        out[call["call"]] = prompt
        full[call["call"]] = prompt + (call["completion"] or [])
    return out


@pytest.fixture
def proof_run(worker_module, load_config, example_dict, monkeypatch, tmp_path):
    proof_dir = tmp_path / "proof"
    config = load_config(mopd_dict(example_dict, proof_dir))
    ProofRecorder(proof_dir).write_json(RUN_FILE, run_record(config))
    worker = proof_worker(worker_module, monkeypatch, config)
    asyncio.run(simulated_run(worker_module, worker, teacher_proxies(config)))
    return proof_dir, worker


def test_without_a_proof_dir_nothing_is_recorded(worker_module, load_config, example_dict, monkeypatch, tmp_path):
    config = load_config(mopd_dict(example_dict, None))
    assert config.cortex.proof_dir is None
    worker = proof_worker(worker_module, monkeypatch, config)
    proxies = teacher_proxies(config)
    assert worker.proof is None and all(proxy.proof is None for proxy in proxies.values())
    worker.record_job = lambda: asyncio.sleep(0)
    asyncio.run(simulated_run(worker_module, worker, proxies))
    assert len(worker.training.fwd_bwd_calls) == STEPS
    assert not any(path.name == "proof" for path in tmp_path.rglob("*"))


def test_the_run_record_names_each_envs_teacher(load_config, example_dict, tmp_path):
    config = load_config(mopd_dict(example_dict, tmp_path / "proof"))
    record = run_record(config)
    assert {env: entry["teacher"] for env, entry in record["envs"].items()} == {d: f"teacher-{d}" for d in DOMAINS}
    assert record["max_off_policy_steps"] == config.orchestrator.max_off_policy_steps
    assert record["optimizer"]["lr"] == config.trainer.optim.lr
    assert record["router_replay"] == {"enabled": True, "mode": "strict"}
    assert config.cortex.proof_dir == tmp_path / "proof"


def test_a_proof_dir_must_be_new(tmp_path):
    check_fresh(tmp_path / "missing")
    check_fresh(tmp_path)
    (tmp_path / "run.json").write_text("{}")
    with pytest.raises(ValueError, match="not empty"):
        check_fresh(tmp_path)


def test_every_generation_is_recorded_with_its_replay_ids(proof_run):
    proof_dir, worker = proof_run
    calls = sorted(
        (call for path in (proof_dir / CALLS_DIR).glob("*.jsonl") for call in read_lines(path)),
        key=lambda call: call["call"],
    )
    token = [call for call in calls if call["route"] == "token"]
    generations = STEPS * sum(2 * TURNS[domain] for domain in DOMAINS) + 2
    assert len(token) == generations and len(worker.sampler.params) == generations + 1
    assert [call["replay_id"] for call in token] == [
        params["dss_router_replay_id"] for params in worker.sampler.params if "dss_router_replay_id" in params
    ]
    [chat] = [call for call in calls if call["route"] == "chat"]
    assert chat["replay_id"] is None and chat["session"] == "eval-0"
    # A later turn is its session's previous generation plus the new tokens, and continues its capture.
    decoded = prompts(calls)
    by_index = {call["call"]: call for call in calls}
    later = [call for call in token if call["base"] is not None]
    assert later and all(call["prefix_id"] == by_index[call["base"]]["replay_id"] for call in later)
    for call in later:
        base = by_index[call["base"]]
        assert decoded[call["call"]][: call["base_len"]] == decoded[base["call"]] + base["completion"]
        assert call["sampler_prefix_len"] == base["replay_meta"]["capture_len"]
    # Rollouts sampled before the first step ran on policy v0, the last ones on v2.
    assert {call["version_start"] for call in token} == {0, 1, 2}
    assert all(len(from_f32(call["logprobs"])) == len(call["completion"]) for call in token)


def test_every_training_row_is_recorded_as_the_server_sees_it(proof_run):
    proof_dir, worker = proof_run
    steps = sorted((proof_dir / STEPS_DIR).glob("step_*.jsonl"))
    assert [path.name for path in steps] == [f"step_{step:06d}.jsonl" for step in range(1, STEPS + 1)]
    for step, (path, (payload, router_replay)) in enumerate(zip(steps, worker.training.fwd_bwd_calls), start=1):
        *rows, summary = read_lines(path)
        assert summary["kind"] == "step" and summary["trained_on"] == step - 1
        assert summary["router_replay"] == router_replay
        assert summary["metrics"]["cortex/teacher_term_token_count"] == sum(len(row["loss_positions"]) for row in rows)
        assert [row["replay_id"] for row in rows] == payload["rr_sample_ids"]
        assert sorted(row["env"] for row in rows) == sorted(DOMAINS * 2)
        for row in rows:
            assert row["loss_positions"] == row["teacher_positions"]
            assert row["replay_meta"]["capture_len"] == len(row["ids"]) - 1
            assert len(from_f32(row["teacher_logprobs"])) == len(row["teacher_positions"])


def test_teachers_discards_and_the_job_are_recorded(proof_run):
    proof_dir, worker = proof_run
    rows = [
        row for path in (proof_dir / STEPS_DIR).glob("*.jsonl") for row in read_lines(path) if row["kind"] == "row"
    ]
    for domain in DOMAINS:
        scored = read_lines(proof_dir / TEACHERS_DIR / f"teacher-{domain}.jsonl")
        assert {record["sequence"] for record in scored} == {
            sequence_id(row["ids"]) for row in rows if row["env"] == domain
        }
        assert all(record["unscored"] == [0] for record in scored)
    discards = read_lines(proof_dir / DISCARDS_FILE)
    discarded = [replay_id for record in discards for replay_id in record["ids"]]
    assert discarded == [replay_id for ids in worker.sampler.discarded for replay_id in ids]
    assert discards[-1] == {"ids": [], "version": STEPS, "final": True}
    job = json.loads((proof_dir / JOB_FILE).read_text())
    [optimizer] = [value for path, value in job["settings"].items() if path.endswith("/optimizer")]
    assert optimizer["betas"] == [0.9, 0.98] and optimizer["lr"] == 2e-6 and optimizer["weight_decay"] == 0.0
    # The micro-batch line's AdamW config has no eps: Cortex gets torch's default.
    assert optimizer["eps"] == (1e-15 if SAMPLE_LINE else 1e-8)
    assert job["think_token_ids"] == [THINK, THINK_END] and job["sampling_job_id"] == "JOB:sampling:0"


def test_the_proof_holds_no_credentials(proof_run):
    proof_dir, _ = proof_run
    for path in proof_dir.rglob("*"):
        if path.is_file():
            assert b"test-pat" not in path.read_bytes()


def test_a_failed_generation_is_recorded_with_its_replay_id(
    worker_module, load_config, example_dict, monkeypatch, tmp_path
):
    config = load_config(mopd_dict(example_dict, tmp_path / "proof"))
    worker = proof_worker(worker_module, monkeypatch, config)
    worker.sampler.fail = True
    with pytest.raises(ConnectionError):
        asyncio.run(worker.generate([1, 2, 3], {}, "rollout-1", replay=True, route="token"))
    [call] = read_lines(tmp_path / "proof" / CALLS_DIR / "v000000.jsonl")
    assert call["error"] == "ConnectionError" and call["replay_id"] == worker.sampler.params[0]["dss_router_replay_id"]
    assert call["completion"] is None
