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

"""The launcher's jobs: written on a dry run, created or attached, and cancelled on exit; and a
resume's record, job, and orchestrator and worker configs.

The Cortex control plane is a fake that records calls; nothing reaches Cortex.
"""

from __future__ import annotations

import json
from threading import Event

import httpx
import pytest
from pydantic_config.cli import ConfigFileError

from arctic_platform.client.credentials import StaticPatProvider
from arctic_platform.integrations.prime_rl import checkpoint
from arctic_platform.integrations.prime_rl import rl
from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.config import CortexTeacherConfig
from arctic_platform.integrations.prime_rl.jobs import CortexJobs

pinned_examples = pytest.mark.skipif(
    SAMPLE_LINE, reason="the examples use the pinned prime-rl's config schema; test_sample_line.py covers this one"
)

pytest.importorskip("i3_math")
pytest.importorskip("i3_logic")

MOPD = "qwen3.5-4b/math-logic-i3-mopd.toml"


class FakeJobs:
    """CortexJobs that creates job ids in order and fails waiting on ``fail_on``."""

    instances: list["FakeJobs"] = []
    fail_on: str | None = None

    def __init__(self, connection, request_timeout) -> None:
        self.created: list[dict] = []
        self.waited: list[str] = []
        self.cancelled: list[str] = []
        self.closed = False
        FakeJobs.instances.append(self)

    def create(self, body: dict) -> str:
        self.created.append(body)
        return f"JOB_{len(self.created)}"

    def wait_running(self, job_id: str, timeout: float) -> dict:
        self.waited.append(job_id)
        if job_id == FakeJobs.fail_on:
            raise RuntimeError(f"Cortex job {job_id} ended failed before running")
        return {}

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)
        if job_id == "JOB_1":
            raise RuntimeError("cancel failed")

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_cortex(monkeypatch):
    FakeJobs.instances = []
    FakeJobs.fail_on = None
    monkeypatch.setattr(rl, "CortexJobs", FakeJobs)
    monkeypatch.setattr(rl, "snapshot_download", lambda **kwargs: None)
    monkeypatch.setattr(rl.signal, "signal", lambda *args: None)
    return FakeJobs


@pinned_examples
def test_dry_run_writes_the_teacher_job_bodies(load_config, fake_cortex):
    config = load_config(MOPD, "--dry-run")
    rl.cortex_rl(config)
    assert fake_cortex.instances == [], "a dry run creates no Cortex client"
    [config_dir] = config.run_dir.glob("configs/attempt_*")
    bodies = sorted(path.name for path in config_dir.rglob("teachers/*_job_body.json"))
    assert bodies == ["logic-teacher_job_body.json", "math-teacher_job_body.json"]


@pinned_examples
def test_created_jobs_are_cancelled_and_attached_ones_kept(load_config, example_dict, fake_cortex):
    data = example_dict(MOPD)
    logic = data["cortex"]["teachers"][1]
    del logic["model"], logic["external_stage_path"]
    logic["job_id"] = "ATTACHED"
    config = load_config(data)
    fake_cortex.fail_on = "JOB_2"  # the math teacher's job

    with pytest.raises(RuntimeError, match="ended failed before running"):
        rl.cortex_rl(config)

    [jobs] = fake_cortex.instances
    assert [body["sub_job_configs"][0]["job_type"] for body in jobs.created] == ["training", "sampling"]
    assert jobs.created[1]["sub_job_configs"][0]["model_name"] == "Qwen/Qwen3.8-27B"
    assert jobs.waited == ["JOB_1", "JOB_2"]
    # Every created job is cancelled, even after one cancel fails; the attached one is not.
    assert jobs.cancelled == ["JOB_1", "JOB_2"]
    assert jobs.closed
    record = json.loads((config.run_dir / rl.CORTEX_JOB).read_text())
    assert record.pop("run_id")
    assert record == {
        "job_id": "JOB_1",
        "created": True,
        "teachers": {
            "math-teacher": {"job_id": "JOB_2", "created": True, "cancelled": True},
            "logic-teacher": {"job_id": "ATTACHED", "created": False},
        },
        "resumed_from": None,
    }


@pinned_examples
def test_keep_job_cancels_nothing(load_config, fake_cortex):
    config = load_config(MOPD, "--cortex.keep-job")
    fake_cortex.fail_on = "JOB_3"
    with pytest.raises(RuntimeError):
        rl.cortex_rl(config)
    [jobs] = fake_cortex.instances
    assert len(jobs.created) == 3
    assert jobs.cancelled == []


class LaunchStopped(Exception):
    pass


class StopAtProcesses:
    """Stands in for the ProcessGroup: the launch stops once every config is written."""

    def __enter__(self):
        raise LaunchStopped

    def __exit__(self, *exc_info):
        return False


@pytest.fixture
def resume_launch(fake_cortex, monkeypatch):
    monkeypatch.setattr(rl, "ProcessGroup", StopAtProcesses)
    monkeypatch.setattr(rl, "ensure_dashboard", lambda *args: None)
    # Recorded, so the run id the launcher sets is undone after the test.
    monkeypatch.setenv("PRL_RUN_ID", "unset")
    monkeypatch.delenv("PRL_RUN_ID")
    return fake_cortex


RESUME_ARGS = ("--run.name", "resumed", "--cortex.checkpoint.interval", "10")


def previous_launch(config, steps=(10, 20, 30), *, job_record: dict | None = None, **shape) -> None:
    """The run dir a previous launch left: records of ``steps`` saved by job OLD, and its cortex_job.json."""
    run_dir = config.run_dir
    for step in steps:
        state = checkpoint.orchestrator_state_path(run_dir, step)
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_bytes(f"state {step}".encode())
        record = checkpoint.checkpoint_record(
            step,
            "resumable",
            {"stage_path": f"@S/jobs/OLD/checkpoints/cp_{step:08x}-0000-0000-0000-000000000000/"},
            job_id="OLD",
            shape={**checkpoint.training_shape(config.cortex, config.trainer), **shape},
            orchestrator=checkpoint.snapshot_orchestrator_state(run_dir, step),
        )
        checkpoint.append_record(run_dir, record)
    record = job_record or {
        "job_id": "OLD",
        "created": True,
        "teachers": {
            "math-teacher": {"job_id": "OLD_MATH", "created": True},
            "logic-teacher": {"job_id": "OLD_LOGIC", "created": True, "cancelled": True},
        },
        "run_id": "RUN_OLD",
    }
    (run_dir / rl.CORTEX_JOB).write_text(json.dumps(record))


def written_configs(config) -> tuple[dict | None, dict]:
    """The worker config (written once the jobs run) and the orchestrator config of the launch."""
    [config_dir] = config.run_dir.glob("configs/attempt_*/resolved")
    worker = config_dir / rl.CORTEX_WORKER_CONFIG
    orchestrator = json.loads((config_dir / rl.ORCHESTRATOR_CONFIG).read_text())
    return (json.loads(worker.read_text()) if worker.exists() else None), orchestrator


@pinned_examples
def test_resume_into_a_new_job(load_config, resume_launch):
    previous_launch(load_config(MOPD, *RESUME_ARGS))
    config = load_config(MOPD, *RESUME_ARGS, "--cortex.resume.checkpoint", "20")
    with pytest.raises(LaunchStopped):
        rl.cortex_rl(config)

    [jobs] = resume_launch.instances
    # The policy job and both (frozen) teachers are created anew.
    assert len(jobs.created) == 3
    assert "load_optimizer_states" not in jobs.created[0]["sub_job_configs"][0]["training_config"]
    worker, orchestrator = written_configs(config)
    checkpoint_id = "cp_00000014-0000-0000-0000-000000000000"
    assert worker["job_id"] == "JOB_1"
    assert worker["resume"] == {
        "step": 20,
        "checkpoint_id": checkpoint_id,
        "source_job_id": "OLD",
        "restores_optimizer": True,
        "probe": None,
    }
    assert orchestrator["resume"] == {"step": None, "dir": str(checkpoint.snapshot_dir(config.run_dir, 20))}
    assert orchestrator["ckpt"]["interval"] == 10
    assert orchestrator["ckpt"]["wait_for_weights_timeout"] == int(config.cortex.poll_timeout)

    # The state past step 20 is dropped: the record of step 30 and the orchestrator's checkpoint of it.
    assert [record["step"] for record in checkpoint.read_records(config.run_dir)] == [10, 20]
    assert not checkpoint.orchestrator_state_path(config.run_dir, 30).exists()
    assert (config.run_dir / checkpoint.SUPERSEDED_CHECKPOINTS_FILE).exists()

    record = json.loads((config.run_dir / rl.CORTEX_JOB).read_text())
    assert record["run_id"] == "RUN_OLD", "the resumed run logs to the same W&B run"
    assert record["resumed_from"] == {"step": 20, "checkpoint_id": checkpoint_id}
    # JOB_1's cancel fails (see FakeJobs): only the cancelled jobs are marked, for a later attach.
    assert jobs.cancelled == ["JOB_1", "JOB_2", "JOB_3"]
    assert "cancelled" not in record
    assert all(teacher["cancelled"] for teacher in record["teachers"].values())


@pinned_examples
@pytest.mark.parametrize(
    ("args", "expected"),
    [((), 5400), (("--cortex.job-ready-timeout", "7200.5"), 9001), (("--cortex.idle-timeout-seconds", "0"), 0)],
)
def test_created_jobs_outlast_the_wait_for_the_others(load_config, fake_cortex, args, expected):
    # Nothing keeps a running job alive until every job runs, so each must outlast the wait for the rest.
    config = load_config(MOPD, *args)
    fake_cortex.fail_on = "JOB_2"

    with pytest.raises(RuntimeError, match="ended failed before running"):
        rl.cortex_rl(config)

    [jobs] = fake_cortex.instances
    assert [body["idle_timeout_seconds"] for body in jobs.created] == [expected] * len(jobs.created)


def test_idle_timeout_range(load_config):
    with pytest.raises(ConfigFileError, match="idle_timeout_seconds must be 0 or between 300 and 604800"):
        load_config(MOPD, "--cortex.idle-timeout-seconds", "60")


@pinned_examples
def test_resume_attaches_to_the_previous_launch_jobs(load_config, resume_launch):
    previous_launch(load_config(MOPD, *RESUME_ARGS))
    config = load_config(MOPD, *RESUME_ARGS, "--cortex.resume.job", "attach")
    with pytest.raises(LaunchStopped):
        rl.cortex_rl(config)

    [jobs] = resume_launch.instances
    # Only the logic teacher, whose previous job was cancelled, is created.
    [created] = jobs.created
    assert created["sub_job_configs"][0]["job_type"] == "sampling"
    assert jobs.waited == ["OLD", "OLD_MATH", "JOB_1"]
    worker, orchestrator = written_configs(config)
    assert worker["job_id"] == "OLD"
    assert worker["resume"]["step"] == 30 and worker["resume"]["source_job_id"] is None
    assert orchestrator["resume"]["dir"] == str(checkpoint.snapshot_dir(config.run_dir, 30))
    # The attached jobs this run created are its own: cancelled on exit, as the new one.
    assert jobs.cancelled == ["OLD", "OLD_MATH", "JOB_1"]


@pinned_examples
def test_attach_needs_a_job_left_running(load_config, resume_launch):
    previous_launch(load_config(MOPD, *RESUME_ARGS), job_record={"job_id": "OLD", "created": True, "cancelled": True})
    config = load_config(MOPD, *RESUME_ARGS, "--cortex.resume.job", "attach")
    with pytest.raises(ValueError, match="found no job of a previous launch left running"):
        rl.cortex_rl(config)
    assert resume_launch.instances == []


@pinned_examples
def test_another_training_gpu_count_resumes_into_a_job_that_skips_the_optimizer(load_config, resume_launch):
    previous_launch(load_config(MOPD, *RESUME_ARGS), num_gpus=16)
    config = load_config(MOPD, *RESUME_ARGS, "--cortex.resume.allow-weights-only")
    with pytest.raises(LaunchStopped):
        rl.cortex_rl(config)
    [jobs] = resume_launch.instances
    assert jobs.created[0]["sub_job_configs"][0]["training_config"]["load_optimizer_states"] is False


@pinned_examples
def test_resume_without_records_fails_before_any_job(load_config, resume_launch):
    config = load_config(MOPD, *RESUME_ARGS, "--cortex.resume.checkpoint", "latest")
    with pytest.raises(checkpoint.CheckpointRecordError, match="No Cortex checkpoint records"):
        rl.cortex_rl(config)
    assert resume_launch.instances == []


@pinned_examples
def test_a_resume_dry_run_drops_nothing(load_config, resume_launch):
    previous_launch(load_config(MOPD, *RESUME_ARGS))
    config = load_config(MOPD, *RESUME_ARGS, "--cortex.resume.checkpoint", "10", "--dry-run")
    rl.cortex_rl(config)
    assert [record["step"] for record in checkpoint.read_records(config.run_dir)] == [10, 20, 30]
    assert checkpoint.orchestrator_state_path(config.run_dir, 30).exists()
    worker, orchestrator = written_configs(config)
    assert worker is None
    assert orchestrator["resume"]["dir"] == str(checkpoint.snapshot_dir(config.run_dir, 10))


class FakeProcesses:
    def __init__(self, exited: bool, name: str = "teacher t") -> None:
        self.error_queue: list[Exception] = []
        event = Event()
        if exited:
            event.set()
        self.stop_events = {name: event}


def test_wait_for_teachers_fails_when_a_proxy_exits():
    teacher = CortexTeacherConfig(name="t", model="m", port=1)
    with pytest.raises(RuntimeError, match="exited before serving"):
        rl.wait_for_teachers(FakeProcesses(exited=True), [teacher], timeout=5.0)


def test_wait_for_teachers_times_out():
    teacher = CortexTeacherConfig(name="t", model="m", port=1)
    with pytest.raises(TimeoutError, match=r"\['t'\] did not become healthy"):
        rl.wait_for_teachers(FakeProcesses(exited=False), [teacher], timeout=0.0)


def test_wait_for_training_returns_once_the_worker_marks_the_last_step(tmp_path):
    marker = tmp_path / rl.TRAINING_FINISHED
    marker.touch()
    rl.wait_for_training(FakeProcesses(exited=False, name="cortex"), marker, timeout=0.0)


def test_wait_for_training_fails_when_the_worker_exits(tmp_path):
    with pytest.raises(RuntimeError, match="exited before training the last step"):
        rl.wait_for_training(FakeProcesses(exited=True, name="cortex"), tmp_path / rl.TRAINING_FINISHED, timeout=5.0)


def test_wait_for_training_times_out(tmp_path):
    with pytest.raises(TimeoutError, match="did not train the last step"):
        rl.wait_for_training(FakeProcesses(exited=False, name="cortex"), tmp_path / rl.TRAINING_FINISHED, timeout=0.0)


def test_deleting_a_checkpoint_already_gone_succeeds():
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        return httpx.Response({"cp_gone": 404, "cp_held": 409}.get(request.url.path.rsplit("/", 1)[-1], 200))

    jobs = object.__new__(CortexJobs)
    jobs.prefix = "https://cortex.example/api/v2/databases/D/schemas/S/endpoint"
    jobs.credentials = StaticPatProvider("pat")
    jobs.client = httpx.Client(transport=httpx.MockTransport(handler))
    jobs.delete_checkpoint("JOB", "cp_kept")
    jobs.delete_checkpoint("JOB", "cp_gone")
    with pytest.raises(httpx.HTTPStatusError, match="returned 409"):
        jobs.delete_checkpoint("JOB", "cp_held")
    prefix = "/api/v2/databases/D/schemas/S/endpoint/JOB/checkpoints"
    assert requests == [
        ("DELETE", f"{prefix}/cp_kept"),
        ("DELETE", f"{prefix}/cp_gone"),
        ("DELETE", f"{prefix}/cp_held"),
    ]
