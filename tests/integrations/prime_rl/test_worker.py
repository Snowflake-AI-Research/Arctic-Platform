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

"""The Cortex worker's training loop and its resume, against a fake Cortex.

The fake training sub-job keeps its weights as a digest chain over the batches it trained on, so
two runs make the same Cortex calls from a step on only if they hold the same weights there and
train on the same batches. It counts its optimizer steps, which a checkpoint saves with the weights,
and a fake sampler scores the log-prob probe from the weights last synced to it. A fake orchestrator
ships deterministic batches and saves its state at the checkpoint steps. Nothing reaches Cortex.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import uuid
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from arctic_platform.integrations.prime_rl import rl
from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.checkpoint import ORCHESTRATOR_STATE
from arctic_platform.integrations.prime_rl.checkpoint import SUPERSEDED_CHECKPOINTS_FILE
from arctic_platform.integrations.prime_rl.checkpoint import orchestrator_state_path
from arctic_platform.integrations.prime_rl.checkpoint import read_records
from arctic_platform.integrations.prime_rl.checkpoint import record_files
from arctic_platform.integrations.prime_rl.checkpoint import sha256_file
from arctic_platform.integrations.prime_rl.checkpoint import snapshot_dir
from arctic_platform.integrations.prime_rl.config import CortexWorkerConfig
from arctic_platform.integrations.prime_rl.config import CortexWorkerResume

from .test_payload import micro_batches
from .test_payload import opd_sample
from .test_payload import rl_sample

pytestmark = pytest.mark.skipif(
    SAMPLE_LINE, reason="Cortex resume and its examples need the pinned prime-rl; test_sample_line.py covers this one"
)

pytest.importorskip("i3_math")

OPD = "qwen3.5-4b/math-i3-opd.toml"
RL = "qwen3.5-4b/math-i3.toml"
INTERVAL = 2
MAX_STEPS = 6
STEPS = ("--max-steps", str(MAX_STEPS), "--cortex.checkpoint.interval", str(INTERVAL))


def digest(*parts: bytes | str) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(part if isinstance(part, bytes) else part.encode())
    return hasher.hexdigest()[:16]


def batch(kind: str, step: int):
    if kind == "opd":
        return micro_batches(opd_sample(4 + step % 3, 5, seed=step), opd_sample(3, 4 + step % 2, seed=100 + step))
    return micro_batches(
        rl_sample(4 + step % 3, 5, advantage=0.5, seed=step), rl_sample(3, 4, advantage=-0.5, seed=100 + step)
    )


def orchestrator_state(step: int) -> bytes:
    return f"orchestrator state after shipping step {step}".encode()


class FakeOrchestrator:
    """The batch receiver: ships the batch of every step from ``start``, saving its state at the
    checkpoint steps as the orchestrator does once it has shipped one."""

    def __init__(self, kind: str, output_dir: Path, start: int, last: int) -> None:
        self.kind, self.output_dir, self.step, self.last = kind, output_dir, start, last

    def can_receive(self) -> bool:
        return self.step <= self.last

    def receive(self):
        step = self.step
        self.step += 1
        if step % INTERVAL == 0 or step == self.last:
            state = orchestrator_state_path(self.output_dir, step)
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_bytes(orchestrator_state(step))
        return batch(self.kind, step)


@dataclass
class FakeCortex:
    """The checkpoint stores of all jobs: checkpoint id -> (job id, checkpoint type, weights), and the
    optimizer step count each checkpoint saved."""

    store: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    global_steps: dict[str, int] = field(default_factory=dict)
    deleted: list[tuple[str, str]] = field(default_factory=list)

    def delete_checkpoint(self, job_id: str, checkpoint_id: str) -> None:
        assert self.store.pop(checkpoint_id)[0] == job_id
        self.deleted.append((job_id, checkpoint_id))

    def close(self) -> None:
        pass


class FakeTraining:
    """The ArcticRLClient of one job's training sub-job. Dies at forward-backward ``fail_at``. With
    ``drop_optimizer`` a load restores the weights only."""

    def __init__(
        self, cortex: FakeCortex, job_id: str, fail_at: int | None = None, drop_optimizer: bool = False
    ) -> None:
        self.cortex, self.job_id, self.fail_at, self.drop_optimizer = cortex, job_id, fail_at, drop_optimizer
        self.weights = "initial"
        self.synced = "initial"
        self.global_steps = 0
        self.pending: str | None = None
        self.calls: list[tuple[Any, ...]] = []
        self.jobs = SimpleNamespace(require=lambda kind: f"{job_id}:{kind}:0")
        self.transport = self
        self.session = SimpleNamespace(close=lambda: None)

    def fwd_bwd(self, payload: dict, processing: dict, router_replay: dict | None = None) -> dict:
        if self.fail_at is not None and sum(call[0] == "fwd_bwd" for call in self.calls) + 1 == self.fail_at:
            raise ConnectionError("the worker died")
        context = payload["context"]
        trained = digest(*(np.ascontiguousarray(context[key].numpy()).tobytes() for key in sorted(context)))
        self.pending = digest(self.weights, trained)
        self.calls.append(("fwd_bwd", trained, self.weights))
        metrics = {}
        if "teacher_log_probs_shifted" in context:
            covered = np.isfinite(context["teacher_log_probs_shifted"].numpy()) & context["loss_mask"].numpy()
            metrics = {"teacher_term_token_count": float(covered.sum()), "teacher_log_ratio_sum": -0.5}
        return {"metrics": metrics, "avg_loss": int(self.pending[:4], 16) / 65536}

    def step(self) -> dict:
        self.weights, self.pending = self.pending, None
        self.global_steps += 1
        self.calls.append(("step", self.weights))
        return {"grad_norm": 1.0, "last_lr": [1e-6], "global_steps": self.global_steps}

    def call(self, request) -> dict:
        assert request.body["operation_type"] == "weight-sync"
        self.synced = self.weights
        self.calls.append(("weight-sync", self.weights))
        return {}

    def save_checkpoint(self, checkpoint_type: str) -> dict:
        checkpoint_id = f"cp_{uuid.uuid4()}"
        self.cortex.store[checkpoint_id] = (self.job_id, checkpoint_type, self.weights)
        self.cortex.global_steps[checkpoint_id] = self.global_steps
        self.calls.append(("save", checkpoint_type, self.weights))
        return {"stage_path": f"@DB.SCHEMA.STAGE/jobs/{self.job_id}/checkpoints/{checkpoint_id}/weights/"}

    def load_checkpoint(self, *, checkpoint_id: str, source_job_id: str | None) -> dict:
        job_id, _, weights = self.cortex.store[checkpoint_id]
        assert job_id == (source_job_id or self.job_id), "loaded from another job's checkpoint store"
        self.weights = weights
        if not self.drop_optimizer:
            self.global_steps = self.cortex.global_steps.get(checkpoint_id, 0)
        self.calls.append(("load", weights))
        return {}


class FakeSampler:
    """The sampler sub-job: scores a prompt's tokens from the weights last synced from ``training``."""

    def __init__(self, training: FakeTraining) -> None:
        self.training = training
        self.transport = SimpleNamespace(aclose=self.aclose)

    async def aclose(self) -> None:
        pass

    async def generate(self, prompts, *, sampling_params, routing_key) -> list[dict]:
        [token_ids] = prompts
        assert sampling_params == [{"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0}]
        weights = self.training.synced
        scored = [
            {str(token): {"logprob": -int(digest(weights, str(token))[:4], 16) / 4096}} for token in token_ids[1:]
        ]
        return [{"prompt_logprobs": [None, *scored]}]


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(char) for char in text]


@dataclass
class Harness:
    worker: Any
    training: FakeTraining
    offered: list[tuple[int, bool]] = field(default_factory=list)
    logged: list[dict] = field(default_factory=list)


def make_worker(w, monkeypatch, config, kind: str, training: FakeTraining, resume=None) -> Harness:
    worker = w.CortexWorker(
        CortexWorkerConfig(
            cortex=config.cortex,
            job_id=training.job_id,
            trainer=config.trainer,
            max_model_len=config.orchestrator.seq_len,
            renderer=config.orchestrator.renderer,
            loss_components=config.loss_components,
            resume=resume,
        )
    )
    worker.output_dir.mkdir(parents=True, exist_ok=True)
    worker.training = training
    worker.sampler = FakeSampler(training)
    worker.tokenizer = FakeTokenizer()
    worker.receiver = FakeOrchestrator(kind, worker.output_dir, worker.start_step, config.trainer.max_steps)
    harness = Harness(worker, training)

    offer = worker.offer

    async def recording_offer(step: int, *, sync: bool) -> dict:
        timings = await offer(step, sync=sync)
        harness.offered.append((step, sync))
        return timings

    async def log(metrics: dict, step: int) -> None:
        assert metrics["step"] == step
        harness.logged.append(metrics)

    worker.offer = recording_offer
    monkeypatch.setattr(worker.monitors, "log", log)
    return harness


async def acknowledge(w, output_dir: Path) -> None:
    """The orchestrator's side of the broadcast handshake: acknowledge every offered policy."""
    broadcast_dir = w.get_broadcast_dir(output_dir)
    while True:
        for ready in broadcast_dir.glob(f"step_*/{w.SENDER_READY_MARKER}"):
            (ready.parent / w.RECEIVER_READY_MARKER).touch()
        await asyncio.sleep(0.01)


async def train(w, harness: Harness, *, restore: bool = False) -> None:
    """``run()``'s order without the HTTP server: restore, then the training loop."""
    acknowledger = asyncio.create_task(acknowledge(w, harness.worker.output_dir))
    try:
        if restore:
            await harness.worker.restore()
        await harness.worker.train()
    finally:
        acknowledger.cancel()


@pytest.mark.parametrize("example, kind", [(OPD, "opd"), (RL, "rl")])
def test_an_interrupted_run_resumes_on_the_uninterrupted_trajectory(
    worker_module, load_config, monkeypatch, example, kind
):
    w = worker_module
    cortex = FakeCortex()

    full = make_worker(
        w, monkeypatch, load_config(example, "--run.name", "full", *STEPS), kind, FakeTraining(cortex, "JOB_FULL")
    )
    asyncio.run(train(w, full))
    assert full.offered == [(0, False), *((step, True) for step in range(1, MAX_STEPS + 1))]
    assert [record["step"] for record in read_records(full.worker.output_dir)] == [2, 4, 6]

    # The run dies training step 5, after its checkpoint of step 4.
    config = load_config(example, "--run.name", "crashed", *STEPS)
    crashed = make_worker(w, monkeypatch, config, kind, FakeTraining(cortex, "JOB_1", fail_at=5))
    with pytest.raises(ConnectionError):
        asyncio.run(train(w, crashed))
    assert crashed.training.calls == full.training.calls[: len(crashed.training.calls)]
    run_dir = config.run_dir
    # The orchestrator ran ahead to step 6 and, exiting, rewrote step 4 from its moved-on state.
    for step in (4, 6):
        orchestrator_state_path(run_dir, step).parent.mkdir(parents=True, exist_ok=True)
        orchestrator_state_path(run_dir, step).write_bytes(b"moved on")

    config = load_config(example, "--run.name", "crashed", *STEPS, "--cortex.resume.checkpoint", "latest")
    plan = rl.plan_resume(config)
    assert (plan.step, plan.restores_optimizer, plan.record["job_id"]) == (4, True, "JOB_1")
    assert len(plan.record["probe"]["logprobs"]) == w.PROBE_TOKENS
    assert rl.drop_state_past(run_dir, plan.step) == ([6], [])
    rl.configure_orchestrator(config, plan)
    assert config.orchestrator.resume.dir == snapshot_dir(run_dir, 4)
    assert (config.orchestrator.resume.dir / ORCHESTRATOR_STATE).read_bytes() == orchestrator_state(4)
    assert config.orchestrator.ckpt.interval == INTERVAL

    resume = plan.worker_resume("JOB_2")
    assert resume == CortexWorkerResume(
        step=4, checkpoint_id=plan.record["checkpoint_id"], source_job_id="JOB_1", probe=plan.record["probe"]
    )
    resumed = make_worker(w, monkeypatch, config, kind, FakeTraining(cortex, "JOB_2"), resume=resume)
    asyncio.run(train(w, resumed, restore=True))

    saves = [index for index, call in enumerate(full.training.calls) if call[0] == "save"]
    weights_at_4 = full.training.calls[saves[1]][2]
    assert resumed.training.calls[:2] == [("load", weights_at_4), ("weight-sync", weights_at_4)]
    assert resumed.training.calls[2:] == full.training.calls[saves[1] + 1 :]
    assert resumed.offered == [(4, False), (5, True), (6, True)]
    assert [metrics["step"] for metrics in resumed.logged] == [5, 6]
    losses = [metrics["loss/mean"] for metrics in full.logged]
    assert [metrics["loss/mean"] for metrics in resumed.logged] == losses[4:]

    records = read_records(run_dir)
    assert [(record["step"], record["job_id"]) for record in records] == [(2, "JOB_1"), (4, "JOB_1"), (6, "JOB_2")]
    full_records = read_records(full.worker.output_dir)
    assert record_files(records[2]["orchestrator"]) == record_files(full_records[2]["orchestrator"])
    assert records[2]["probe"] == full_records[2]["probe"], "the resumed run reaches the uninterrupted weights"
    assert (snapshot_dir(run_dir, 6) / ORCHESTRATOR_STATE).read_bytes() == orchestrator_state(6)
    state_dir, files = record_files(records[1]["orchestrator"])
    [(name, sha)] = files.items()
    assert sha256_file(run_dir / state_dir / name) == sha


def test_a_resumed_worker_loads_and_syncs_before_serving(worker_module, load_config, monkeypatch):
    w = worker_module
    config = load_config(OPD, *STEPS)
    cortex = FakeCortex({"cp_00000004-0000-0000-0000-000000000000": ("JOB_1", "resumable", "step 4")})
    training = FakeTraining(cortex, "JOB_2")
    resume = CortexWorkerResume(step=4, checkpoint_id="cp_00000004-0000-0000-0000-000000000000", source_job_id="JOB_1")
    harness = make_worker(w, monkeypatch, config, "opd", training, resume=resume)
    worker = harness.worker

    receivers: list[int] = []

    def batch_receiver(output_dir, current_step, transport):
        receivers.append(current_step)
        return FakeOrchestrator("opd", output_dir, current_step, last=0)

    class Site:
        def __init__(self, runner, host, port) -> None:
            pass

        async def start(self) -> None:
            training.calls.append(("serve",))

    async def noop(*args, **kwargs) -> None:
        return None

    sampler = SimpleNamespace(transport=SimpleNamespace(aclose=noop))
    worker.client_config = lambda: None
    worker.renderer_for = lambda key: None
    monkeypatch.setattr(w, "ArcticRLClient", lambda client_config: training)
    monkeypatch.setattr(w, "AsyncArcticRLClient", lambda client_config: sampler)
    monkeypatch.setattr(w, "load_tokenizer", lambda name: None)
    monkeypatch.setattr(w, "batch_receiver", batch_receiver)
    monkeypatch.setattr(worker.monitors, "setup", noop)
    monkeypatch.setattr(worker.monitors, "finalize", noop)
    monkeypatch.setattr(w.web, "TCPSite", Site)
    # A stale broadcast of the interrupted run, past the resume point.
    stale = w.get_step_path(w.get_broadcast_dir(worker.output_dir), 5)
    stale.mkdir(parents=True)

    async def scenario() -> None:
        acknowledger = asyncio.create_task(acknowledge(w, worker.output_dir))
        run = asyncio.create_task(worker.run())
        try:
            async with asyncio.timeout(30):
                while not harness.offered:
                    await asyncio.sleep(0.01)
        finally:
            run.cancel()
            acknowledger.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run

    asyncio.run(scenario())
    assert training.calls == [("load", "step 4"), ("weight-sync", "step 4"), ("serve",)]
    assert harness.offered == [(4, False)], "the first policy offered is the checkpoint's"
    assert receivers == [5]
    assert worker.last_synced_step == 4
    assert not stale.exists()


def test_a_fresh_worker_offers_the_initial_policy(worker_module, load_config, monkeypatch):
    w = worker_module
    config = load_config(OPD, "--max-steps", "1", "--cortex.checkpoint.interval", str(INTERVAL))
    harness = make_worker(w, monkeypatch, config, "opd", FakeTraining(FakeCortex(), "JOB_1"))
    assert harness.worker.start_step == 1
    asyncio.run(train(w, harness))
    assert harness.offered == [(0, False), (1, True)]
    assert [call[0] for call in harness.training.calls] == ["fwd_bwd", "step", "weight-sync", "save"]


def test_a_checkpoint_without_orchestrator_state_is_recorded_as_not_resumable(worker_module, load_config, monkeypatch):
    w = worker_module
    monkeypatch.setattr(w, "ORCHESTRATOR_STATE_TIMEOUT", 0.0)
    harness = make_worker(w, monkeypatch, load_config(OPD, *STEPS), "opd", FakeTraining(FakeCortex(), "JOB_1"))
    asyncio.run(harness.worker.save_checkpoint(3))
    [record] = read_records(harness.worker.output_dir)
    assert record["orchestrator"] is None
    assert record["job_id"] == "JOB_1"
    assert record["shape"]["model"] == harness.worker.model_name


def resume_from(cortex: FakeCortex, step: int, weights: str, *, global_steps: int | None = None) -> str:
    checkpoint_id = f"cp_0000000{step}-0000-0000-0000-000000000000"
    cortex.store[checkpoint_id] = ("JOB_1", "resumable", weights)
    cortex.global_steps[checkpoint_id] = step if global_steps is None else global_steps
    return checkpoint_id


async def probe_of(w, weights: str) -> dict:
    training = FakeTraining(FakeCortex(), "PROBE")
    training.synced = weights
    probe = SimpleNamespace(
        sampler=FakeSampler(training), tokenizer=FakeTokenizer(), cortex_request=contextlib.nullcontext
    )
    return await w.CortexWorker.probe(probe)


@pytest.mark.parametrize("served, fails", [("step 4", False), ("other weights", True)])
def test_a_restore_checks_the_loaded_policy_against_the_recorded_probe(
    worker_module, load_config, monkeypatch, served, fails
):
    w = worker_module
    cortex = FakeCortex()
    checkpoint_id = resume_from(cortex, 4, served)
    resume = CortexWorkerResume(
        step=4, checkpoint_id=checkpoint_id, source_job_id="JOB_1", probe=asyncio.run(probe_of(w, "step 4"))
    )
    harness = make_worker(
        w, monkeypatch, load_config(OPD, *STEPS), "opd", FakeTraining(cortex, "JOB_2"), resume=resume
    )
    if fails:
        with pytest.raises(RuntimeError, match="does not serve the checkpoint's policy"):
            asyncio.run(harness.worker.restore())
        assert harness.worker.last_synced_step != 4, "a policy that fails its probe is never served"
    else:
        asyncio.run(harness.worker.restore())
        assert harness.worker.last_synced_step == 4
    assert harness.training.calls == [("load", served), ("weight-sync", served)]


@pytest.mark.parametrize(
    "drop_optimizer, restores_optimizer, fails", [(False, True, False), (True, True, True), (True, False, False)]
)
def test_the_first_step_after_a_resume_continues_the_restored_step_count(
    worker_module, load_config, monkeypatch, drop_optimizer, restores_optimizer, fails
):
    w = worker_module
    cortex = FakeCortex()
    checkpoint_id = resume_from(cortex, 4, "step 4")
    resume = CortexWorkerResume(
        step=4, checkpoint_id=checkpoint_id, source_job_id="JOB_1", restores_optimizer=restores_optimizer
    )
    training = FakeTraining(cortex, "JOB_2", drop_optimizer=drop_optimizer)
    harness = make_worker(w, monkeypatch, load_config(OPD, *STEPS), "opd", training, resume=resume)
    if fails:
        with pytest.raises(RuntimeError, match="brought the training sub-job to global step 1, not 5"):
            asyncio.run(train(w, harness, restore=True))
        assert not harness.logged
    else:
        asyncio.run(train(w, harness, restore=True))
        assert [metrics["step"] for metrics in harness.logged] == [5, 6]


@pytest.mark.parametrize("flaky", [False, True])
def test_keep_last_and_keep_interval_prune_cortex_checkpoints_after_each_save(
    worker_module, load_config, monkeypatch, flaky
):
    w = worker_module
    cortex = FakeCortex()
    delete = cortex.delete_checkpoint
    attempts: list[str] = []

    def delete_checkpoint(job_id: str, checkpoint_id: str) -> None:
        attempts.append(checkpoint_id)
        if flaky and len(attempts) == 1:
            raise ConnectionError("Cortex is unreachable")
        delete(job_id, checkpoint_id)

    cortex.delete_checkpoint = delete_checkpoint
    monkeypatch.setattr(w, "CortexJobs", lambda connection, timeout: cortex)
    config = load_config(
        OPD,
        "--max-steps",
        "8",
        "--cortex.checkpoint.interval",
        str(INTERVAL),
        "--cortex.checkpoint.keep-last",
        "1",
        "--cortex.checkpoint.keep-interval",
        "4",
    )
    harness = make_worker(w, monkeypatch, config, "opd", FakeTraining(cortex, "JOB_1"))
    asyncio.run(train(w, harness))

    output_dir = harness.worker.output_dir
    assert [record["step"] for record in read_records(output_dir)] == [4, 8]
    superseded = [json.loads(line) for line in (output_dir / SUPERSEDED_CHECKPOINTS_FILE).read_text().splitlines()]
    assert [record["step"] for record in superseded] == [2, 6]
    assert all("pruned_at" in record for record in superseded)
    assert sorted(cortex.deleted) == sorted(("JOB_1", record["checkpoint_id"]) for record in superseded)
    assert len(attempts) == (3 if flaky else 2), "a failed delete is retried after the next save"
    assert {record["checkpoint_id"] for record in read_records(output_dir)} == set(cortex.store)
    for step in (2, 6):
        assert not snapshot_dir(output_dir, step).exists()
        assert not orchestrator_state_path(output_dir, step).parent.exists()
    assert snapshot_dir(output_dir, 4).exists()


def test_step_metrics_reports_peak_memory():
    from arctic_platform.integrations.prime_rl.worker import step_metrics

    gib = 2**30
    optim_step = {"grad_norm": 0.5, "last_lr": [2e-6], "peak_memory": {"gpu_peak": 200 * gib, "cpu_peak": 50 * gib}}
    metrics = step_metrics({"avg_loss": -0.1, "metrics": {}}, optim_step)
    assert metrics["cortex/peak_memory/gpu_gib"] == 200.0
    assert metrics["cortex/host_rss_gib"] == 50.0
    assert "cortex/peak_memory/gpu_gib" not in step_metrics({"metrics": {}}, {"grad_norm": 0.5})
