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
"""``packed_requests`` is one client setting for every backend: the same packed body goes to either transport."""

import asyncio
import base64

import pytest
import torch

from arctic_platform import wire
from arctic_platform.client.base import ArcticClient
from arctic_platform.client.base import AsyncArcticClient
from arctic_platform.client.config import ArcticClientConfig
from arctic_platform.client.config import CortexConfig
from arctic_platform.client.config import OnPremConfig
from arctic_platform.client.transport import JobHandles
from arctic_platform.client.transport import Request
from arctic_platform.client.transports import cortex as cortex_module
from arctic_platform.client.transports.cortex import CortexTransport
from arctic_platform.common import packed_rows
from arctic_platform.rl.config import ArcticRLClientConfig
from arctic_platform.rl.ray_client import ArcticRLRayClient

ROWS, COLUMNS = 4, 64
BACKENDS = {"onprem": lambda: OnPremConfig(), "cortex": lambda: CortexConfig(base_url="http://gs.test")}


def _rows():
    lengths = torch.tensor([10, 64, 3, 40])
    mask = (torch.arange(COLUMNS) < lengths[:, None]).long()
    input_ids = torch.randint(1, 1000, (ROWS, COLUMNS)).masked_fill(mask == 0, 0)
    position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    return {"input_ids": input_ids, "attention_mask": mask, "position_ids": position_ids, "loss_mask": mask.clone()}


def _body(shape):
    """The two request layouts: on-prem's ``{batch, meta, processing}`` and Cortex's ``{args, kwargs, context}``."""
    rows = _rows()
    if shape == "batch":
        return {"batch": rows, "meta": {"max_prompt_len": 8}, "processing": {"loss_fn": "grpo"}}
    return {"args": (), "kwargs": rows, "context": {"input_ids": rows["input_ids"].clone()}}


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


class _Recorder:
    def __init__(self):
        self.requests = []

    def call(self, request):
        self.requests.append(request)
        return {}

    async def acall(self, request):
        return self.call(request)


def _client(cls, backend, packed):
    client = object.__new__(cls)
    client.config = ArcticClientConfig(
        model_name="m", training_gpus=1, log_prob_gpus=1, packed_requests=packed, backend=BACKENDS[backend]()
    )
    client.transport = _Recorder()
    client.jobs = JobHandles(training=1, log_prob=2)
    return client


def test_packed_requests_defaults_on_for_cortex_and_off_for_on_prem(monkeypatch):
    monkeypatch.delenv("ARCTIC_PACKED_REQUESTS", raising=False)
    for backend, default in (("onprem", False), ("cortex", True)):

        def make(**kw):
            return ArcticClientConfig(model_name="m", training_gpus=1, backend=BACKENDS[backend](), **kw)

        assert make().packed_requests is default
        assert make(packed_requests=not default).packed_requests is not default
        monkeypatch.setenv("ARCTIC_PACKED_REQUESTS", "1")
        assert make().packed_requests is True
        monkeypatch.setenv("ARCTIC_PACKED_REQUESTS", "0")
        assert make().packed_requests is False
        assert make(packed_requests=True).packed_requests is True
        monkeypatch.delenv("ARCTIC_PACKED_REQUESTS")


def test_the_legacy_config_leaves_the_backend_default_to_the_client(monkeypatch):
    from arctic_platform.integrations._cortex_dispatch import _to_unified_config

    monkeypatch.delenv("ARCTIC_PACKED_REQUESTS", raising=False)
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://gs.test")
    legacy = ArcticRLClientConfig(model_name="m", training_gpus=1)
    assert legacy.packed_requests is None
    assert _to_unified_config(legacy).packed_requests is True
    assert _to_unified_config(legacy.model_copy(update={"packed_requests": False})).packed_requests is False


def test_the_legacy_config_setting_reaches_the_unified_client(monkeypatch):
    from arctic_platform.integrations._cortex_dispatch import _to_unified_config

    monkeypatch.delenv("ARCTIC_PACKED_REQUESTS", raising=False)
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://gs.test")
    for packed in (True, False):
        legacy = ArcticRLClientConfig(model_name="m", training_gpus=1, packed_requests=packed)
        assert _to_unified_config(legacy).packed_requests is packed


@pytest.mark.parametrize("op", ["forward-backward", "forward"])
@pytest.mark.parametrize("shape", ["batch", "kwargs"])
def test_both_backends_are_sent_the_same_packed_body(op, shape):
    body = _body(shape)
    sent = {}
    for backend in BACKENDS:
        client = _client(ArcticClient, backend, packed=True)
        call = client.fwd_bwd if op == "forward-backward" else client.fwd_no_grad
        call(dict(body))
        (request,) = client.transport.requests
        assert request.op == op and packed_rows.is_packed(request.body)
        _assert_same(packed_rows.unpack_request(request.body), body)
        sent[backend] = request.body
    _assert_same(sent["onprem"], sent["cortex"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_async_client_packs_the_same_way(backend):
    client = _client(AsyncArcticClient, backend, packed=True)
    body = _body("batch")
    asyncio.run(client.fwd_bwd(dict(body)))
    (request,) = client.transport.requests
    assert packed_rows.is_packed(request.body)
    _assert_same(packed_rows.unpack_request(request.body), body)


@pytest.mark.parametrize("backend", BACKENDS)
def test_without_the_setting_rows_are_sent_dense(backend):
    client = _client(ArcticClient, backend, packed=False)
    body = _body("batch")
    client.fwd_bwd(dict(body))
    (request,) = client.transport.requests
    assert not packed_rows.is_packed(request.body)
    _assert_same(request.body, body)


@pytest.mark.parametrize("backend", BACKENDS)
def test_other_operations_are_never_packed(backend):
    client = _client(ArcticClient, backend, packed=True)
    body = {"batch": _rows()}
    client._call(Request(op="generate", job_id=1, body=body))
    assert client.transport.requests[0].body is body


def _transport():
    result = object.__new__(CortexTransport)
    result.config = CortexConfig(base_url="http://gs.test")
    result._router_replay_sampling_ids = {}
    return result


def _cortex_frame(monkeypatch, operation, body):
    """The bytes the Cortex transport puts on the wire for ``body``, which the client has already packed."""
    captured = []
    transport = _transport()
    monkeypatch.setattr(transport, "_deliver", lambda route, request, url, sends: captured.extend(sends))
    monkeypatch.setattr(transport, "_on_loop", lambda result: result)
    transport._submit(Request(op=operation, body=body, job_id="training"), cortex_module._route(operation))
    frames = [
        send["data"] if operation == "forward-backward" else base64.b64decode(send["json"]["payload"]["payload_b64"])
        for send in captured
    ]
    return wire.decode_byte_chunks(frames, kind="request") if operation == "forward-backward" else frames[0]


@pytest.mark.parametrize("operation", ["forward", "forward-backward"])
def test_cortex_puts_the_packed_body_on_the_wire_as_it_is(monkeypatch, operation):
    body = _body("batch" if operation == "forward-backward" else "kwargs")
    client = _client(ArcticClient, "cortex", packed=True)
    (client.fwd_bwd if operation == "forward-backward" else client.fwd_no_grad)(dict(body))
    packed = client.transport.requests[0].body
    decoded = wire.loads(_cortex_frame(monkeypatch, operation, packed))
    assert packed_rows.is_packed(decoded)
    _assert_same(packed_rows.unpack_request(decoded), body)


def test_router_replay_stays_in_the_frame_metadata_when_packed(monkeypatch):
    body = {**_body("batch"), "router_replay": {"sampling_job_id": "sampling", "identity_version": 1}}
    client = _client(ArcticClient, "cortex", packed=True)
    client.fwd_bwd(dict(body))
    frame = _cortex_frame(monkeypatch, "forward-backward", client.transport.requests[0].body)
    assert wire.read_metadata(frame)["router_replay"] == {"sampling_job_id": "sampling", "identity_version": 1}
    decoded = wire.loads(frame)
    assert "router_replay" not in decoded and packed_rows.is_packed(decoded)


class _RecordingServer:
    def __init__(self):
        self.bodies = []

    async def forward_backward(self, job_id, body):
        self.bodies.append(body)
        return {}

    async def forward(self, job_id, body):
        self.bodies.append(body)
        return {}


@pytest.mark.parametrize("packed", [True, False])
def test_the_legacy_on_prem_client_honors_the_same_setting(packed):
    client = object.__new__(ArcticRLRayClient)
    client.config = ArcticRLClientConfig(model_name="m", training_gpus=1, packed_requests=packed)
    client._training_job_id = 1
    client._arctic_rl_ray_server = server = _RecordingServer()
    body = _body("batch")
    asyncio.run(client.fwd_bwd(dict(body)))
    asyncio.run(client.fwd_no_grad(dict(body), reference_model=False))
    assert len(server.bodies) == 2
    for sent in server.bodies:
        assert packed_rows.is_packed(sent) is packed
        _assert_same(packed_rows.unpack_if_packed(sent), body)


def test_the_legacy_on_prem_client_sends_dense_rows_unless_asked(monkeypatch):
    monkeypatch.delenv("ARCTIC_PACKED_REQUESTS", raising=False)
    client = object.__new__(ArcticRLRayClient)
    client.config = ArcticRLClientConfig(model_name="m", training_gpus=1)
    body = _body("batch")
    assert client._request_body(body) is body
    monkeypatch.setenv("ARCTIC_PACKED_REQUESTS", "1")
    assert packed_rows.is_packed(client._request_body(body))


def test_a_cortex_forward_body_packs_its_left_aligned_prompts_to_a_length_per_row():
    """``to_cortex_fwd_payload`` left-aligns the rows, so ``prompts`` is no longer a slice of ``input_ids``: it must
    still cost a length per row, not its tokens."""
    from arctic_platform.integrations._cortex_shared import to_cortex_fwd_payload

    groups, samples, prompt_width, response_width, pad = 4, 4, 40, 12, 151643
    rows = groups * samples
    ids = torch.full((rows, prompt_width + response_width), pad)
    mask = torch.zeros_like(ids)
    prompts = torch.full((rows, prompt_width), pad)
    generator = torch.Generator().manual_seed(0)
    for group in range(groups):
        prompt = torch.randint(0, 1000, (int(torch.randint(10, prompt_width + 1, (1,), generator=generator)),))
        for row in range(group * samples, (group + 1) * samples):  # left-padded prompt, right-padded response
            response = torch.randint(0, 1000, (int(torch.randint(1, response_width + 1, (1,), generator=generator)),))
            ids[row, prompt_width - len(prompt) : prompt_width] = prompt
            ids[row, prompt_width : prompt_width + len(response)] = response
            mask[row, prompt_width - len(prompt) : prompt_width + len(response)] = 1
            prompts[row, prompt_width - len(prompt) :] = prompt
    position_ids = (mask.cumsum(1) - 1).masked_fill(mask == 0, 1)
    body = {
        "batch": {"input_ids": ids, "attention_mask": mask, "prompts": prompts, "position_ids": position_ids},
        "meta": {"max_prompt_len": prompt_width},
    }
    payload = to_cortex_fwd_payload(body)
    assert not torch.equal(payload["kwargs"]["prompts"], payload["kwargs"]["input_ids"][:, :prompt_width])

    packed = packed_rows.pack_request(payload)
    assert packed["frame"]["fields"]["kwargs.prompts"]["kind"] == "tail"
    restored = packed_rows.unpack_request(packed)
    for section in ("kwargs", "context"):
        for key, value in payload[section].items():
            if torch.is_tensor(value):
                assert torch.equal(restored[section][key], value), (section, key)
