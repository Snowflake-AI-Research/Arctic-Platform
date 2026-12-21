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
"""A reply cut off mid-body: a poll reads its page again, a submit is not re-sent.

The server is a raw HTTP/1.1 socket so it can promise a Content-Length and close
the connection early, which aiohttp reports as `ClientPayloadError` ("Response
payload is not completed"), as a proxy truncating a large reply does.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from urllib.parse import parse_qs
from urllib.parse import urlsplit

import aiohttp
import pytest
import torch

from arctic_platform import wire
from arctic_platform.client import CortexConfig
from arctic_platform.client import JobHandles
from arctic_platform.client import requests as client_requests
from arctic_platform.client.transports import cortex as cortex_module
from arctic_platform.client.transports.cortex import CortexTransport

JOB = "job-1"
TRAINING = f"{JOB}:training:0"
LOGPROBS = torch.arange(40_000, dtype=torch.float32) / 7


def _result_pages() -> tuple[list[dict], dict]:
    """The zone's chunked fwd-bwd result: one cursor-addressed event per page, and the envelope."""
    frame = wire.dumps({"loss": 0.5, "post_process_outputs": {"logprobs": LOGPROBS}})
    chunks = wire.encode_byte_chunks(frame, kind="result", max_bytes=64 * 1024)
    assert len(chunks) >= 3
    events = [
        {
            "type": "result_chunk",
            "chunk_idx": index,
            "total_chunks": len(chunks),
            "payload_b64": base64.b64encode(chunk).decode("ascii"),
            "payload_sha256": hashlib.sha256(chunk).hexdigest(),
        }
        for index, chunk in enumerate(chunks)
    ]
    envelope = {"encoding": "chunked", "wire_format": wire.WIRE_FORMAT_VERSION, "chunk_count": len(chunks)}
    return events, envelope


class Zone:
    """Answers the submit with a request_id and each poll with the page its cursor names.

    `truncate(method, cursor, n)` decides whether the n-th such request (1-based) gets
    a reply cut off halfway.
    """

    def __init__(self, truncate, chunked: bool = False) -> None:
        self.truncate = truncate
        self.chunked = chunked
        self.seen: list[tuple[str, str | None]] = []
        self.events, self.envelope = _result_pages()

    def reply(self, method: str, target: str) -> bytes:
        if method == "POST":
            return json.dumps({"request_id": "req-1"}).encode()
        cursor = parse_qs(urlsplit(target).query).get("cursor", [None])[0]
        start = int(cursor) if cursor else 0
        page: dict = {"request_id": "req-1", "status": "completed", "events": [self.events[start]]}
        page["result"] = self.envelope
        if start + 1 < len(self.events):
            page["next_cursor"] = str(start + 1)
        return json.dumps(page).encode()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
        method, target, _ = head[0].split(" ", 2)
        headers = dict(line.split(": ", 1) for line in head[1:] if ": " in line)
        length = int(next((v for k, v in headers.items() if k.lower() == "content-length"), "0"))
        if length:
            await reader.readexactly(length)
        cursor = parse_qs(urlsplit(target).query).get("cursor", [None])[0]
        self.seen.append((method, cursor))
        body = self.reply(method, target)
        n = sum(1 for seen in self.seen if seen == (method, cursor))
        truncated = self.truncate(method, cursor, n)
        sent = body[: len(body) // 2] if truncated else body
        head_out = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
        if self.chunked:
            # One chunk announcing the whole body; a truncated reply stops inside it.
            framed = f"{len(body):x}\r\n".encode() + sent + (b"" if truncated else b"\r\n0\r\n\r\n")
            writer.write(head_out + b"Transfer-Encoding: chunked\r\n\r\n" + framed)
        else:
            writer.write(head_out + f"Content-Length: {len(body)}\r\n\r\n".encode() + sent)
        await writer.drain()
        writer.close()


@pytest.fixture
def zone_at():
    started: list[tuple[CortexTransport, asyncio.base_events.Server]] = []

    def start(truncate, *, max_retries: int = 10, chunked: bool = False) -> tuple[CortexTransport, Zone]:
        zone = Zone(truncate, chunked)
        probe = CortexTransport(CortexConfig(base_url="http://127.0.0.1:1"))
        server = probe._on_loop(asyncio.start_server(zone.handle, "127.0.0.1", 0)).result(10)
        port = server.sockets[0].getsockname()[1]
        transport = CortexTransport(
            CortexConfig(base_url=f"http://127.0.0.1:{port}", database="db", schema="schema", max_retries=max_retries)
        )
        transport.job_id = JOB
        transport.jobs = JobHandles(training=TRAINING)
        transport.poll_interval = 0.01
        started.append((probe, server))
        started.append((transport, None))
        return transport, zone

    yield start
    for transport, server in started:
        if server is not None:
            server.close()
            transport._on_loop(server.wait_closed()).result(10)
        transport.close()


def _fwd_bwd(transport: CortexTransport):
    batch = {"batch": {"input_ids": torch.arange(4).reshape(1, -1)}, "meta": {}, "processing": {}}
    return transport.call(client_requests.fwd_bwd_request(JobHandles(training=TRAINING), batch))


@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "transfer-encoding-chunked"])
def test_a_truncated_result_page_is_read_again_and_the_op_is_not_resubmitted(zone_at, chunked):
    transport, zone = zone_at(lambda method, cursor, n: method == "GET" and cursor == "1" and n == 1, chunked=chunked)

    result = _fwd_bwd(transport)

    assert result["loss"] == 0.5
    assert torch.equal(result["batch"]["logprobs"], LOGPROBS)
    pages = [cursor for method, cursor in zone.seen if method == "GET"]
    assert [method for method, _ in zone.seen].count("POST") == 1
    assert pages == [None, "1", "1", *[str(i) for i in range(2, len(zone.events))]]


def test_a_truncated_reply_to_the_submit_is_not_resent(zone_at):
    transport, zone = zone_at(lambda method, cursor, n: method == "POST")

    with pytest.raises(aiohttp.ClientPayloadError):
        _fwd_bwd(transport)

    assert zone.seen == [("POST", None)]


def test_a_page_truncated_past_the_retry_budget_raises(zone_at):
    transport, zone = zone_at(lambda method, cursor, n: method == "GET", max_retries=1)

    with pytest.raises(aiohttp.ClientPayloadError):
        _fwd_bwd(transport)

    assert zone.seen == [("POST", None), ("GET", None), ("GET", None)]


def test_only_polls_retry_a_truncated_reply():
    truncated = aiohttp.ClientPayloadError("Response payload is not completed")
    assert cortex_module._is_transient_poll(truncated)
    assert not cortex_module._is_transient(truncated)
    assert cortex_module._ROUTES["forward-backward"].policy.retry_on is cortex_module._is_transient
