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
"""``ARCTIC_TRACE``: off is silent, on prints one line per sizeable call and per retry or restart."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import torch

from arctic_platform import wire
from arctic_platform.client import CortexConfig
from arctic_platform.client import JobHandles
from arctic_platform.client import trace
from arctic_platform.client.requests import fwd_bwd_request
from arctic_platform.client.requests import fwd_no_grad_request
from arctic_platform.client.transports import cortex as cortex_module
from arctic_platform.client.transports.cortex import CortexTransport

JOB = "job-1"


def _batch(rows: int = 4, cols: int = 20_000) -> dict:
    mask = torch.zeros(rows, cols, dtype=torch.long)
    mask[:, : cols // 2] = 1
    return {
        "batch": {"input_ids": torch.arange(rows * cols).reshape(rows, cols), "attention_mask": mask},
        "meta": {},
        "processing": {},
    }


def _transport(send) -> CortexTransport:
    transport = CortexTransport(CortexConfig(base_url="http://gs.test"))
    transport.job_id = JOB
    transport.jobs = JobHandles(training=f"{JOB}:training:0", log_prob=f"{JOB}:log_probability:0")
    transport._send = send  # type: ignore[method-assign]
    return transport


def _forward_server():
    """Answers a chunked forward upload, and every GET as done."""

    async def send(method: str, url: str, **kwargs):
        if method == "GET":
            return {"status": "REQUEST_STATE_DONE", "result": {}}
        frame = base64.b64decode(kwargs["json"]["payload"]["payload_b64"])
        chunk = wire.read_byte_chunk_metadata(frame)
        if chunk is not None and chunk["chunk_idx"] < chunk["total_chunks"] - 1:
            return {"chunk_cached": True}
        return {"request_id": "req-1"}

    return send


def test_nothing_is_printed_when_tracing_is_off(monkeypatch, capsys):
    monkeypatch.delenv("ARCTIC_TRACE", raising=False)
    monkeypatch.setattr(cortex_module, "_OPERATION_MAX_JSON_BYTES", 64 * 1024)
    send = _forward_server()
    transport = _transport(send)
    transport.call(fwd_no_grad_request(transport.jobs, _batch()))

    assert capsys.readouterr().err == ""


def test_a_forward_call_prints_its_phases_and_payload_shape(monkeypatch, capsys):
    monkeypatch.setenv("ARCTIC_TRACE", "1")
    monkeypatch.setattr(cortex_module, "_OPERATION_MAX_JSON_BYTES", 64 * 1024)
    send = _forward_server()
    transport = _transport(send)
    transport.call(fwd_no_grad_request(transport.jobs, _batch()))

    (line,) = [row for row in capsys.readouterr().err.splitlines() if "op=forward" in row]
    assert line.startswith("arctic-trace ")
    assert "restarts=0" in line and "gets=1" in line
    # 4 rows x 20000 columns of int64 input_ids and attention_mask (1.2 MiB), half of each row real.
    assert "real_tokens=40000" in line
    assert "input_ids[4, 20000]" in line and "attention_mask[4, 20000]" in line
    assert "tensor_bytes=1MiB" in line
    posts = int(line.split("posts=")[1].split()[0])
    assert posts > 1


def test_small_control_calls_are_not_traced(monkeypatch, capsys):
    monkeypatch.setenv("ARCTIC_TRACE", "1")

    async def send(method: str, url: str, **kwargs):
        return {"job_id": JOB, "status": "RUNNING"}

    transport = _transport(send)
    transport.call(cortex_module.get_job_request(JOB))

    assert capsys.readouterr().err == ""


def test_a_chunk_group_restart_is_reported_and_counted(monkeypatch, capsys):
    monkeypatch.setenv("ARCTIC_TRACE", "1")
    monkeypatch.setattr(cortex_module, "_MAX_OCTET_BYTES", 64 * 1024)
    rejected = {"done": False}

    async def send(method: str, url: str, **kwargs):
        if method == "GET":
            return {"status": "REQUEST_STATE_DONE", "result": {}}
        frame = kwargs["data"]
        chunk = wire.read_byte_chunk_metadata(frame)
        if chunk["chunk_idx"] == 1 and not rejected["done"]:
            rejected["done"] = True
            raise cortex_module._ChunkGroupError({"code": cortex_module._CHUNK_GROUP_RESTART_REQUIRED})
        if chunk["chunk_idx"] < chunk["total_chunks"] - 1:
            return {"chunk_cached": True}
        return {"request_id": "req-1"}

    transport = _transport(send)
    transport.call(fwd_bwd_request(transport.jobs, _batch()))

    err = capsys.readouterr().err
    assert "chunk-group restart" in err
    assert "restarts=1" in err


def test_a_retry_is_reported_with_its_attempt_and_error(capsys):
    log = cortex_module._trace_retry("POST", "https://h/api/v2/jobs/j/operation")
    state = SimpleNamespace(
        outcome=SimpleNamespace(exception=lambda: RuntimeError("503")),
        next_action=SimpleNamespace(sleep=1.5),
        attempt_number=2,
    )
    log(state)

    err = capsys.readouterr().err
    assert "retry POST" in err and "attempt=2" in err and "sleep=1.5s" in err and "503" in err


def test_describe_counts_real_tokens_from_the_attention_mask():
    body = {"kwargs": {"attention_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]), "input_ids": torch.zeros(2, 3)}}

    text = trace.describe(body)

    assert "real_tokens=3" in text
    assert trace.describe({"prompts": [[1, 2]]}) == "tensors=none"


def test_a_packed_body_is_described_by_its_frame():
    from arctic_platform.common.packed_rows import pack_request

    rows, cols = 4, 20_000
    body = _batch(rows, cols)
    body["batch"]["input_ids"] = body["batch"]["input_ids"] * body["batch"]["attention_mask"]  # padding is one value
    body["batch"]["prompts"] = torch.randint(5, 9, (rows, 8_000))  # not the ids' left slice: stays dense
    described = trace.describe(pack_request(body))

    assert described.startswith("packed_bytes=")
    assert f"rows={rows} width={cols} real_tokens={rows * cols // 2}" in described
    assert "batch.input_ids:ids:" in described
    assert "batch.prompts:dense:0.2MiB" in described  # the field that stayed dense is named
    assert "batch.attention_mask" not in described  # runs of ones cost nothing worth listing
    assert trace.describe(body).startswith("tensor_bytes=")
