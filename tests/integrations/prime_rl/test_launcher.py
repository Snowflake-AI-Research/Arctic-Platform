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

"""The launcher's teacher jobs: written on a dry run, created or attached, and cancelled on exit.

The Cortex control plane is a fake that records calls; nothing reaches Cortex.
"""

from __future__ import annotations

import json
from threading import Event

import pytest

from arctic_platform.integrations.prime_rl import rl
from arctic_platform.integrations.prime_rl.config import CortexTeacherConfig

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


def test_dry_run_writes_the_teacher_job_bodies(load_config, fake_cortex):
    config = load_config(MOPD, "--dry-run")
    rl.cortex_rl(config)
    assert fake_cortex.instances == [], "a dry run creates no Cortex client"
    [config_dir] = config.run_dir.glob("configs/attempt_*")
    bodies = sorted(path.name for path in config_dir.rglob("teachers/*_job_body.json"))
    assert bodies == ["logic-teacher_job_body.json", "math-teacher_job_body.json"]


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
    assert record == {
        "job_id": "JOB_1",
        "created": True,
        "teachers": {
            "math-teacher": {"job_id": "JOB_2", "created": True},
            "logic-teacher": {"job_id": "ATTACHED", "created": False},
        },
    }


def test_keep_job_cancels_nothing(load_config, fake_cortex):
    config = load_config(MOPD, "--cortex.keep-job")
    fake_cortex.fail_on = "JOB_3"
    with pytest.raises(RuntimeError):
        rl.cortex_rl(config)
    [jobs] = fake_cortex.instances
    assert len(jobs.created) == 3
    assert jobs.cancelled == []


class FakeProcesses:
    def __init__(self, exited: bool) -> None:
        self.error_queue: list[Exception] = []
        event = Event()
        if exited:
            event.set()
        self.stop_events = {"teacher t": event}


def test_wait_for_teachers_fails_when_a_proxy_exits():
    teacher = CortexTeacherConfig(name="t", model="m", port=1)
    with pytest.raises(RuntimeError, match="exited before serving"):
        rl.wait_for_teachers(FakeProcesses(exited=True), [teacher], timeout=5.0)


def test_wait_for_teachers_times_out():
    teacher = CortexTeacherConfig(name="t", model="m", port=1)
    with pytest.raises(TimeoutError, match=r"\['t'\] did not become healthy"):
        rl.wait_for_teachers(FakeProcesses(exited=False), [teacher], timeout=0.0)
