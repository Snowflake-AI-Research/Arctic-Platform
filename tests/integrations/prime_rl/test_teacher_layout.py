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

"""``cortex.teacher_layout``: the teachers in jobs of their own (``separate``), or as sampling sub-jobs of
the policy's job (``same_job``): its body, the sub-job each client attaches to, and the one job a launch
creates, waits for, records and cancels.

The Cortex control plane is a fake that records calls; nothing reaches Cortex.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from prime_rl.utils.config import cli
from pydantic_config.cli import ConfigFileError

from arctic_platform.client.requests import generate_request
from arctic_platform.client.requests import sync_weights_request
from arctic_platform.client.transports.cortex import CortexTransport
from arctic_platform.integrations.prime_rl import rl
from arctic_platform.integrations.prime_rl import teacher as teacher_module
from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.config import CortexTeacherProxyConfig
from arctic_platform.integrations.prime_rl.jobs import job_body
from arctic_platform.integrations.prime_rl.jobs import sub_job_table
from arctic_platform.integrations.prime_rl.jobs import teacher_job_body
from arctic_platform.integrations.prime_rl.jobs import teacher_sub_job
from arctic_platform.integrations.prime_rl.jobs import teacher_sub_job_indices
from arctic_platform.integrations.prime_rl.serving import arctic_client_config

pytest.importorskip("i3_math")
pytest.importorskip("i3_logic")

MOPD = "qwen3.6-35b-a3b/math-logic-mopd-router-replay.toml" if SAMPLE_LINE else "qwen3.5-4b/math-logic-i3-mopd.toml"
SAME_JOB = ("--cortex.teacher-layout", "same_job")
sample_line = pytest.mark.skipif(not SAMPLE_LINE, reason="the resume fixtures are test_sample_line.py's")


def _sub_job_types(body: dict) -> list[str]:
    return [sub["job_type"] for sub in body["sub_job_configs"]]


def _without_sub_jobs(body: dict) -> dict:
    return {key: value for key, value in body.items() if key != "sub_job_configs"}


def test_separate_is_the_default_and_gives_each_teacher_a_job(load_config):
    config = load_config(MOPD)
    assert config.cortex.teacher_layout == "separate"
    assert teacher_sub_job_indices(config) == {}
    assert _sub_job_types(job_body(config)) == ["training", "sampling"]
    for teacher in config.cortex.teachers:
        body = teacher_job_body(config, teacher)
        assert body["sub_job_configs"] == [teacher_sub_job(config, teacher)]
        assert _without_sub_jobs(body) == _without_sub_jobs(job_body(config))


def test_same_job_appends_each_teacher_sampler_in_teacher_order(load_config):
    separate = load_config(MOPD, "--cortex.hardware", "B300")
    config = load_config(MOPD, "--cortex.hardware", "B300", *SAME_JOB)
    teachers = config.cortex.teachers
    assert len(teachers) >= 2
    assert teacher_sub_job_indices(config) == {teacher.name: index for index, teacher in enumerate(teachers, 1)}

    body, policy = job_body(config), job_body(separate)
    assert _sub_job_types(body) == ["training", "sampling", *["sampling"] * len(teachers)]
    assert body["sub_job_configs"][:2] == policy["sub_job_configs"]
    # Each teacher's sub-job is its separate job's only one: its own model, GPUs, window and weights.
    assert body["sub_job_configs"][2:] == [
        teacher_job_body(separate, teacher)["sub_job_configs"][0] for teacher in separate.cortex.teachers
    ]
    for sub_job, teacher in zip(body["sub_job_configs"][2:], teachers):
        assert sub_job["model_name"] == teacher.model
        assert sub_job["inference_config"]["n_gpus"] == teacher.num_gpus
        assert sub_job["inference_config"]["max_seq_len"] == config.teacher_max_seq_len(teacher)
    # Job-level settings, the hardware among them, are the policy job's.
    assert _without_sub_jobs(body) == _without_sub_jobs(policy)
    assert body["hardware"] == "B300"
    weights_only = job_body(config, load_optimizer_states=False)["sub_job_configs"]
    assert weights_only[0]["training_config"]["load_optimizer_states"] is False
    assert weights_only[2:] == body["sub_job_configs"][2:]


def test_same_job_without_teachers_is_the_policy_job(load_config):
    config = load_config(MOPD, *SAME_JOB)
    config.cortex.teachers = []
    assert teacher_sub_job_indices(config) == {}
    assert job_body(config) == job_body(load_config(MOPD))


def test_the_gpu_table_lists_every_sub_job(load_config):
    config = load_config(MOPD, *SAME_JOB)
    first, second = config.cortex.teachers[:2]
    rows = sub_job_table(config)
    assert rows[:4] == [
        ("policy", "training:0", "training", config.cortex.training.num_gpus),
        ("policy", "sampling:0", "policy", config.cortex.sampling.num_gpus),
        ("policy", "sampling:1", first.name, first.num_gpus),
        ("policy", "sampling:2", second.name, second.num_gpus),
    ]
    assert {row[0] for row in rows} == {"policy"}
    assert "(1 jobs," in rl.sub_job_message(config)
    separate = sub_job_table(load_config(MOPD))
    assert [row[:2] for row in separate[2:4]] == [
        (f"teacher {first.name}", "sampling:0"),
        (f"teacher {second.name}", "sampling:0"),
    ]


def test_a_same_job_teacher_cannot_attach_to_a_job_of_its_own(load_config, example_dict):
    data = example_dict(MOPD)
    teacher = data["cortex"]["teachers"][1]
    for key in ("model", "external_stage_path", "checkpoint_id", "source_job_id"):
        teacher.pop(key, None)
    teacher["job_id"] = "ATTACHED"
    assert load_config(data).cortex.teachers[1].job_id == "ATTACHED"
    data["cortex"]["teacher_layout"] = "same_job"
    with pytest.raises(
        ConfigFileError, match=rf"teachers \['{teacher['name']}'\] cannot attach to a job of their own"
    ):
        load_config(data)


def test_an_unknown_layout_is_rejected(load_config):
    with pytest.raises(ConfigFileError, match="(?s)teacher-layout.*'separate' or 'same_job'"):
        load_config(MOPD, "--cortex.teacher-layout", "shared")


class FakeJobs:
    instances: list["FakeJobs"] = []

    def __init__(self, connection, request_timeout) -> None:
        self.created: list[dict] = []
        self.waited: list[str] = []
        self.cancelled: list[str] = []
        FakeJobs.instances.append(self)

    def create(self, body: dict) -> str:
        self.created.append(body)
        return f"JOB_{len(self.created)}"

    def wait_running(self, job_id: str, timeout: float) -> dict:
        self.waited.append(job_id)
        return {}

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)

    def close(self) -> None:
        pass


class LaunchStopped(Exception):
    pass


class StopAtProcesses:
    """Stands in for the ProcessGroup: the launch stops once every config is written."""

    def __enter__(self):
        raise LaunchStopped

    def __exit__(self, *exc_info):
        return False


@pytest.fixture
def launch(monkeypatch):
    FakeJobs.instances = []
    monkeypatch.setattr(rl, "CortexJobs", FakeJobs)
    monkeypatch.setattr(rl, "ProcessGroup", StopAtProcesses)
    monkeypatch.setattr(rl, "snapshot_download", lambda **kwargs: None)
    monkeypatch.setattr(rl.signal, "signal", lambda *args: None)
    monkeypatch.setattr(rl, "ensure_dashboard", lambda *args: None, raising=False)
    monkeypatch.setenv("ARCTIC_CORTEX_PAT", "test-pat")
    # Recorded, so the run id the launcher sets is undone after the test.
    monkeypatch.setenv("PRL_RUN_ID", "unset")
    monkeypatch.delenv("PRL_RUN_ID")
    return FakeJobs


def _proxy_configs(config) -> dict[str, CortexTeacherProxyConfig]:
    paths = [
        path for path in Path(config.output_dir).rglob(f"{rl.TEACHERS_DIR}/*.json") if "_job_body" not in path.name
    ]
    proxies = [cli(CortexTeacherProxyConfig, args=["@", str(path)]) for path in paths]
    return {proxy.teacher.name: proxy for proxy in proxies}


def _record(config) -> dict:
    return json.loads((rl._prime_rl.run_dir(config) / rl.CORTEX_JOB).read_text())


def _proxy_sampler(proxy: CortexTeacherProxyConfig, monkeypatch) -> str:
    """The sampling sub-job the teacher proxy's Cortex client is configured with."""
    seen = []

    def client(client_config):
        seen.append(client_config)
        raise LaunchStopped

    monkeypatch.setattr(teacher_module, "AsyncArcticRLClient", client)
    with pytest.raises(LaunchStopped):
        asyncio.run(teacher_module.TeacherProxy(proxy).run())
    [client_config] = seen
    assert client_config.training_job_id is None
    return client_config.sampling_job_id


def test_a_dry_run_writes_one_job_body_with_the_teachers(load_config, launch):
    config = load_config(MOPD, *SAME_JOB, "--dry-run")
    rl.cortex_rl(config)
    assert launch.instances == [], "a dry run creates no Cortex client"
    [path] = Path(config.output_dir).rglob(rl.CORTEX_JOB_BODY)
    assert json.loads(path.read_text()) == json.loads(json.dumps(job_body(config)))
    assert list(Path(config.output_dir).rglob(f"{rl.TEACHERS_DIR}/*_job_body.json")) == []


def test_same_job_creates_waits_for_records_and_cancels_one_job(load_config, launch, monkeypatch):
    config = load_config(MOPD, *SAME_JOB)
    with pytest.raises(LaunchStopped):
        rl.cortex_rl(config)

    [jobs] = launch.instances
    assert jobs.created == [json.loads(json.dumps(job_body(config)))]
    assert jobs.waited == ["JOB_1"]
    assert jobs.cancelled == ["JOB_1"]
    indices = teacher_sub_job_indices(config)
    record = _record(config)
    assert (record["job_id"], record["created"], record["cancelled"]) == ("JOB_1", True, True)
    assert record["teachers"] == {
        name: {"job_id": "JOB_1", "sub_job": f"sampling:{index}", "created": True, "cancelled": True}
        for name, index in indices.items()
    }
    proxies = _proxy_configs(config)
    assert {name: (proxy.job_id, proxy.sub_job_index) for name, proxy in proxies.items()} == {
        name: ("JOB_1", index) for name, index in indices.items()
    }
    for name, index in indices.items():
        assert _proxy_sampler(proxies[name], monkeypatch) == f"JOB_1:sampling:{index}"


def test_separate_records_and_routes_as_before(load_config, launch, monkeypatch):
    config = load_config(MOPD)
    with pytest.raises(LaunchStopped):
        rl.cortex_rl(config)

    [jobs] = launch.instances
    teachers = config.cortex.teachers
    assert len(jobs.created) == 1 + len(teachers)
    job_ids = [f"JOB_{index}" for index in range(1, len(jobs.created) + 1)]
    assert jobs.waited == jobs.cancelled == job_ids
    record = _record(config)
    assert record["teachers"] == {
        teacher.name: {"job_id": job_id, "created": True, "cancelled": True}
        for teacher, job_id in zip(teachers, job_ids[1:])
    }
    proxies = _proxy_configs(config)
    for teacher, job_id in zip(teachers, job_ids[1:]):
        assert proxies[teacher.name].sub_job_index == 0
        assert _proxy_sampler(proxies[teacher.name], monkeypatch) == f"{job_id}:sampling:0"


def test_weight_syncs_target_the_policy_sampler_only(load_config, monkeypatch):
    """The worker's and the proxies' clients attach to the one job: each keeps its own sampler, and the
    weight sync names the policy's ``sampling:0`` alone."""
    config = load_config(MOPD, *SAME_JOB)
    monkeypatch.setenv("ARCTIC_CORTEX_PAT", "test-pat")
    sub_jobs = []
    for sub_job in job_body(config)["sub_job_configs"]:
        index = sum(sub["job_type"] == sub_job["job_type"] for sub in sub_jobs)
        sub_jobs.append({"job_type": sub_job["job_type"], "sub_job_id": f"JOB_1:{sub_job['job_type']}:{index}"})

    async def send(self, method, url, **kwargs):
        assert method == "GET", "attaching creates nothing"
        return {
            "status": "JOB_STATE_RUNNING",
            "sub_jobs": [{**sub, "job_type": f"JOB_TYPE_{sub['job_type'].upper()}"} for sub in sub_jobs],
        }

    monkeypatch.setattr(CortexTransport, "_send", send)

    def attach(client_config) -> CortexTransport:
        transport = CortexTransport(client_config.backend)
        transport.start(client_config)
        transport.wait_until_ready()
        monkeypatch.setattr(transport, "_deliver", lambda route, request, url, sends: sends)
        monkeypatch.setattr(transport, "_on_loop", lambda value: value)
        return transport

    cortex = config.cortex
    model, seq_len = config.trainer.model.name, config.orchestrator.seq_len
    worker = attach(
        arctic_client_config(
            cortex,
            job_id="JOB_1",
            model_name=model,
            max_seq_len=seq_len,
            training_gpus=cortex.training.num_gpus,
            sampling_gpus=cortex.sampling.num_gpus,
        )
    )
    payload = sync_weights_request(worker.jobs).body["payload"]
    assert payload["source_sub_job_id"] == "JOB_1:training:0"
    assert payload["target_sub_job_ids"] == ["JOB_1:sampling:0"]
    [send] = worker._submit(generate_request(worker.jobs, [[1, 2]]))[1]
    assert send["params"] == {"sub_job_id": "JOB_1:sampling:0"}

    for teacher, index in zip(cortex.teachers, teacher_sub_job_indices(config).values()):
        proxy = attach(
            arctic_client_config(
                cortex,
                job_id="JOB_1",
                model_name=teacher.model,
                max_seq_len=config.teacher_max_seq_len(teacher),
                sampling_gpus=teacher.num_gpus,
                sampling_index=index,
            )
        )
        assert (proxy.jobs.training, proxy.jobs.sampling) == (None, f"JOB_1:sampling:{index}")
        [send] = proxy._submit(generate_request(proxy.jobs, [[1, 2]]))[1]
        assert send["params"] == {"sub_job_id": f"JOB_1:sampling:{index}"}


if SAMPLE_LINE:
    from .test_sample_line import DONE
    from .test_sample_line import RESUME_ARGS
    from .test_sample_line import previous_launch


@pytest.fixture
def done_marker(monkeypatch):
    """An orchestrator that marks its complete step checkpoints, as resume needs."""
    monkeypatch.setattr(rl._prime_rl, "ORCHESTRATOR_DONE_MARKER", DONE)
    monkeypatch.setattr(rl, "ORCHESTRATOR_DONE_MARKER", DONE)


def _previous_record(run_dir: Path, teachers: dict[str, dict]) -> None:
    record = {"job_id": "OLD", "created": True, "teachers": teachers, "run_id": "RUN_OLD"}
    (run_dir / rl.CORTEX_JOB).write_text(json.dumps(record))


@sample_line
def test_an_attaching_resume_takes_the_teachers_with_the_policy_job(load_config, launch, done_marker, monkeypatch):
    config = load_config(MOPD, *SAME_JOB, *RESUME_ARGS, "--cortex.resume.job", "attach")
    indices = teacher_sub_job_indices(config)
    run_dir = previous_launch(load_config(MOPD, *SAME_JOB, *RESUME_ARGS))
    _previous_record(
        run_dir,
        {name: {"job_id": "OLD", "sub_job": f"sampling:{index}", "created": True} for name, index in indices.items()},
    )
    with pytest.raises(LaunchStopped):
        rl.cortex_rl(config)

    [jobs] = launch.instances
    assert jobs.created == []
    assert jobs.waited == ["OLD"]
    # The previous launch created the job, so this one owns it: cancelled once, for every teacher with it.
    assert jobs.cancelled == ["OLD"]
    record = _record(config)
    assert record["job_id"] == "OLD" and record["cancelled"]
    assert record["teachers"] == {
        name: {"job_id": "OLD", "sub_job": f"sampling:{index}", "created": True, "cancelled": True}
        for name, index in indices.items()
    }
    proxies = _proxy_configs(config)
    for name, index in indices.items():
        assert _proxy_sampler(proxies[name], monkeypatch) == f"OLD:sampling:{index}"


@sample_line
@pytest.mark.parametrize("layout", ["separate", "same_job"])
def test_an_attaching_resume_keeps_the_previous_layout(load_config, launch, done_marker, layout):
    run_dir = previous_launch(load_config(MOPD, *RESUME_ARGS))
    config = load_config(MOPD, *RESUME_ARGS, "--cortex.resume.job", "attach", "--cortex.teacher-layout", layout)
    names = [teacher.name for teacher in config.cortex.teachers]
    if layout == "separate":
        previous = {
            name: {"job_id": "OLD", "sub_job": f"sampling:{i}", "created": True} for i, name in enumerate(names, 1)
        }
        where = "sub-job sampling:1 of the policy's job"
    else:
        previous = {name: {"job_id": f"OLD_{i}", "created": True} for i, name in enumerate(names, 1)}
        where = "a job of its own"
    _previous_record(run_dir, previous)
    with pytest.raises(ValueError, match=f"served teacher '{names[0]}' from {where}"):
        rl.cortex_rl(config)
    assert launch.instances == []


@sample_line
def test_a_new_job_resume_after_separate_creates_one_job(load_config, launch, done_marker):
    run_dir = previous_launch(load_config(MOPD, *RESUME_ARGS))
    names = [teacher.name for teacher in load_config(MOPD).cortex.teachers]
    _previous_record(run_dir, {name: {"job_id": f"OLD_{i}", "created": True} for i, name in enumerate(names, 1)})
    config = load_config(MOPD, *SAME_JOB, *RESUME_ARGS, "--cortex.resume.checkpoint", "20")
    with pytest.raises(LaunchStopped):
        rl.cortex_rl(config)
    [jobs] = launch.instances
    assert len(jobs.created) == 1 and len(jobs.created[0]["sub_job_configs"]) == 2 + len(names)
    assert jobs.waited == jobs.cancelled == ["JOB_1"]
