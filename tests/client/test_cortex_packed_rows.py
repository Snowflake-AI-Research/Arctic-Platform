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

import base64

import pytest
import torch

from arctic_platform import wire
from arctic_platform.client.config import CortexConfig
from arctic_platform.client.transport import Request
from arctic_platform.client.transports import cortex as cortex_module
from arctic_platform.client.transports.cortex import CortexTransport
from arctic_platform.common import packed_rows

ROWS, COLUMNS = 4, 64


def _transport(packed_requests):
    result = object.__new__(CortexTransport)
    result.config = CortexConfig(base_url="http://gs.test", packed_requests=packed_requests)
    result._router_replay_sampling_ids = {}
    return result


def _rows():
    lengths = torch.tensor([10, 64, 3, 40])
    mask = (torch.arange(COLUMNS) < lengths[:, None]).long()
    input_ids = torch.randint(1, 1000, (ROWS, COLUMNS)).masked_fill(mask == 0, 0)
    position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    return {"input_ids": input_ids, "attention_mask": mask, "position_ids": position_ids, "loss_mask": mask.clone()}


def _body(operation):
    rows = _rows()
    if operation == "forward-backward":
        return {"batch": rows}
    return {"args": (), "kwargs": rows, "context": {"input_ids": rows["input_ids"].clone()}}


def _sent_frame(transport, monkeypatch, operation, body):
    captured = []
    monkeypatch.setattr(transport, "_deliver", lambda route, request, url, sends: captured.extend(sends))
    monkeypatch.setattr(transport, "_on_loop", lambda result: result)
    transport._submit(Request(op=operation, body=body, job_id="training"), cortex_module._route(operation))
    frames = [
        send["data"] if operation == "forward-backward" else base64.b64decode(send["json"]["payload"]["payload_b64"])
        for send in captured
    ]
    return wire.decode_byte_chunks(frames, kind="request") if operation == "forward-backward" else frames[0]


def _assert_same(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            _assert_same(actual[key], expected[key])
    elif isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype and torch.equal(actual, expected)
    else:
        assert actual == expected


def test_packed_requests_is_off_unless_asked_for(monkeypatch):
    assert CortexConfig(base_url="http://gs.test").packed_requests is False
    monkeypatch.setenv("ARCTIC_CORTEX_PACKED_REQUESTS", "1")
    assert CortexConfig(base_url="http://gs.test").packed_requests is True


@pytest.mark.parametrize("operation", ["forward", "forward-backward"])
def test_packed_requests_sends_packed_rows_that_decode_to_the_dense_body(monkeypatch, operation):
    body = _body(operation)
    decoded = wire.loads(_sent_frame(_transport(True), monkeypatch, operation, body))
    assert packed_rows.is_packed(decoded)
    _assert_same(packed_rows.unpack_request(decoded), body)


@pytest.mark.parametrize("operation", ["forward", "forward-backward"])
def test_by_default_rows_are_sent_dense(monkeypatch, operation):
    body = _body(operation)
    decoded = wire.loads(_sent_frame(_transport(False), monkeypatch, operation, body))
    assert not packed_rows.is_packed(decoded)
    _assert_same(decoded, body)


def test_other_operations_are_never_packed(monkeypatch):
    captured = []
    transport = _transport(True)
    monkeypatch.setattr(transport, "_deliver", lambda route, request, url, sends: captured.append(request.body))
    monkeypatch.setattr(transport, "_on_loop", lambda result: result)
    body = {"batch": _rows()}
    transport._submit(Request(op="step", body=body, job_id="training"), cortex_module._route("step"))
    assert captured == [body]


def test_router_replay_stays_in_the_frame_metadata_when_packed(monkeypatch):
    body = {**_body("forward-backward"), "router_replay": {"sampling_job_id": "sampling", "identity_version": 1}}
    frame = _sent_frame(_transport(True), monkeypatch, "forward-backward", body)
    assert wire.read_metadata(frame)["router_replay"] == {"sampling_job_id": "sampling", "identity_version": 1}
    decoded = wire.loads(frame)
    assert "router_replay" not in decoded and packed_rows.is_packed(decoded)
