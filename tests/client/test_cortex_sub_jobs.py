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
"""A job with several sampling sub-jobs: the client keeps the one its config names and names it on every
generate, which SnowAPI otherwise rejects; a job with one sampler is addressed exactly as before."""

from __future__ import annotations

import pytest

from arctic_platform.client import ArcticClientConfig
from arctic_platform.client.config import CortexConfig
from arctic_platform.client.requests import generate_request
from arctic_platform.client.requests import generate_stream_request
from arctic_platform.client.requests import sync_weights_request
from arctic_platform.client.transports.cortex import CortexTransport

JOB = "job-1"


def _job(samplers: int) -> dict:
    sub_jobs = [{"job_type": "JOB_TYPE_TRAINING", "sub_job_id": f"{JOB}:training:0"}]
    sub_jobs += [{"job_type": "JOB_TYPE_SAMPLING", "sub_job_id": f"{JOB}:sampling:{i}"} for i in range(samplers)]
    return {"status": "JOB_STATE_RUNNING", "sub_jobs": sub_jobs}


def _attach(monkeypatch, samplers: int, **config) -> CortexTransport:
    async def send(self, method, url, **kwargs):
        assert method == "GET", "attaching creates nothing"
        return _job(samplers)

    monkeypatch.setattr(CortexTransport, "_send", send)
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.start(ArcticClientConfig(model_name="m", backend=transport.config, **config))
    transport.wait_until_ready()
    return transport


def _sends(transport: CortexTransport, monkeypatch, request) -> list[dict]:
    monkeypatch.setattr(transport, "_deliver", lambda route, request, url, sends: sends)
    monkeypatch.setattr(transport, "_on_loop", lambda value: value)
    return transport._submit(request)[1]


def test_each_client_keeps_the_sampler_its_config_names(monkeypatch):
    policy = _attach(
        monkeypatch,
        4,
        training_gpus=1,
        sampling_gpus=1,
        training_job_id=f"{JOB}:training:0",
        sampling_job_id=f"{JOB}:sampling:0",
    )
    teacher = _attach(monkeypatch, 4, sampling_gpus=1, sampling_job_id=f"{JOB}:sampling:2")
    assert (policy.jobs.training, policy.jobs.sampling) == (f"{JOB}:training:0", f"{JOB}:sampling:0")
    assert (teacher.jobs.training, teacher.jobs.sampling) == (None, f"{JOB}:sampling:2")

    payload = sync_weights_request(policy.jobs).body["payload"]
    assert payload == {"source_sub_job_id": f"{JOB}:training:0", "target_sub_job_ids": [f"{JOB}:sampling:0"]}

    for transport, sampler in [(policy, f"{JOB}:sampling:0"), (teacher, f"{JOB}:sampling:2")]:
        for build in (generate_request, generate_stream_request):
            sends = _sends(transport, monkeypatch, build(transport.jobs, [[1, 2]]))
            assert sends and all(send["params"] == {"sub_job_id": sampler} for send in sends)
    # Training ops and polls address the job as before.
    assert "params" not in _sends(policy, monkeypatch, sync_weights_request(policy.jobs))[0]


def test_a_single_sampler_is_addressed_as_before(monkeypatch):
    transport = _attach(monkeypatch, 1, sampling_gpus=1, sampling_job_id=f"{JOB}:sampling:0")
    assert transport.jobs.sampling == f"{JOB}:sampling:0"
    sends = _sends(transport, monkeypatch, generate_request(transport.jobs, [[1, 2]]))
    assert all("params" not in send for send in sends)


@pytest.mark.parametrize("sampling_job_id", [None, f"{JOB}:sampling:9"])
def test_an_unnamed_or_unknown_sampler_of_several_is_refused(monkeypatch, sampling_job_id):
    with pytest.raises(RuntimeError, match="has 3 sampling sub-jobs"):
        _attach(
            monkeypatch,
            3,
            training_gpus=1,
            sampling_gpus=1,
            training_job_id=f"{JOB}:training:0",
            sampling_job_id=sampling_job_id,
        )
