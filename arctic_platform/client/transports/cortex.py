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
"""Cortex (cortex-training) transport over SnowAPI.

Each op is one `_Route`: its URL, how its body becomes HTTP sends, whether it
polls, whether it may be replayed, and how its reply is normalized. The
transport only executes those sends, on its own event loop, so sync and async
callers share one implementation. Cortex-specific request and response shapes
are translated here until the servers share one API. Log-probs is unsupported.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from urllib.parse import quote

from tenacity import AsyncRetrying
from tenacity import retry_if_exception
from tenacity import stop_after_attempt
from tenacity import wait_exponential_jitter

from arctic_platform import wire
from arctic_platform.client.config import ArcticClientConfig
from arctic_platform.client.config import CortexConfig
from arctic_platform.client.config import JobId
from arctic_platform.client.credentials import CredentialProvider
from arctic_platform.client.credentials import CredentialRefreshError
from arctic_platform.client.credentials import is_auth_expired
from arctic_platform.client.credentials import iter_error_dicts as _iter_error_dicts
from arctic_platform.client.credentials import json_body
from arctic_platform.client.credentials import provider_for
from arctic_platform.client.credentials import worth_checking_for_expiry
from arctic_platform.client.requests import cancel_job_request
from arctic_platform.client.requests import get_job_request
from arctic_platform.client.transport import JOB_TYPES
from arctic_platform.client.transport import JobHandles
from arctic_platform.client.transport import Request
from arctic_platform.client.transport import Transport

logger = logging.getLogger(__name__)

_MAX_OCTET_BYTES = 60 * 1024 * 1024  # matches the SnowAPI per-request cap
# HTTP statuses worth retrying: the request was well-formed, so the same call may
# succeed once transient load/infra clears (429 rate-limit, 5xx, plus 404/409 seen
# while GS/ZMD restart). Other 4xx are client errors that won't fix themselves.
_TRANSIENT_STATUSES = {429, 500, 502, 503, 504, 404, 409}
_OCTET_HEADERS = {"Content-Type": "application/octet-stream"}
_CHUNKED_RESULTS = {"response_options": {"format": "dssst1", "delivery": "chunked"}}
# `forward` has no octet endpoint on SnowAPI, so it travels as an /operation RPC
# whose payload is the base64'd DSSST1 frame. The control plane's REST surface
# marshals that RPC as JSON, so the frame inflates 4/3 on the way in and the
# budget below is a JSON-body budget, not a frame budget. 16 MiB is dss_client's
# conservative default, not a measured server limit.
_OPERATION_MAX_JSON_BYTES = 16 * 1024 * 1024
# Room for the envelope's keys, the operation type and the sub-job token.
_OPERATION_ENVELOPE_OVERHEAD_BYTES = 4096
_CHUNK_GROUP_RESTART_REQUIRED = "chunk_group_restart_required"
_CHUNK_GROUP_ERROR_CODES = {_CHUNK_GROUP_RESTART_REQUIRED, "chunk_group_conflict", "chunk_group_missing_chunks"}
_JOB_NOT_FOUND_CODE = "517601"
_JOB_TERMINAL = ("failed", "done", "cancelled", "canceled", "terminated")
_REQUEST_DONE = ("completed", "done", "succeeded")
_REQUEST_FAILED = ("failed", "cancelled", "canceled")
# JobHandles role -> Cortex sub-job job_type name.
_SUB_JOB_KEY = {"training": "training", "sampling": "sampling", "log_prob": "log_probability"}

Send = dict[str, Any]  # keyword arguments for one HTTP request


def _parent_id(job_id: JobId) -> str:
    return str(job_id).split(":", 1)[0]


# ── encoders: a filtered body -> the HTTP sends that deliver it ─────────────
def _no_body(request: Request, body: dict) -> list[Send]:
    return [{}]


def _json(request: Request, body: dict) -> list[Send]:
    return [{"json": body}]


def _query(request: Request, body: dict) -> list[Send]:
    return [{"params": body}]


def _capacity_query(request: Request, body: dict) -> list[Send]:
    breakdown = body.get("breakdown")
    if breakdown is not None and not isinstance(breakdown, str):
        body = {**body, "breakdown": ",".join(breakdown)}
    return _query(request, body)


def _octet(wire_op: str, *, force_chunk: bool = False) -> Callable[[Request, dict], list[Send]]:
    """DSSST1 octet bodies, one send per chunk; ``wire_op`` labels the chunk envelope."""

    def encode(request: Request, body: dict) -> list[Send]:
        frame = _training_frame(body) if wire_op == "fwd-bwd" else wire.dumps(body, metadata=_CHUNKED_RESULTS)
        chunks = wire.encode_byte_chunks(
            frame, kind="request", operation=wire_op, max_bytes=_MAX_OCTET_BYTES, force_chunk=force_chunk
        )
        return [{"data": chunk, "headers": _OCTET_HEADERS} for chunk in chunks]

    return encode


def _generate_body(body: dict) -> dict:
    return {**body, "prompts": wire.pack_token_prompts(body["prompts"])}


_generate_octet = _octet("generate")


def _generate(request: Request, body: dict) -> list[Send]:
    return _generate_octet(request, _generate_body(body))


def _unchunked_octet(request: Request, body: dict) -> list[Send]:
    """One DSSST1 octet body; the route has no chunk reassembly, so an oversized frame is refused."""
    frame = wire.dumps(body, metadata=_CHUNKED_RESULTS)
    if len(frame) > _MAX_OCTET_BYTES:
        raise ValueError(
            f"cortex {request.op} body is {len(frame) / 2**20:.1f} MiB, over the "
            f"{_MAX_OCTET_BYTES // 2**20} MiB cap; send fewer or shorter prompts"
        )
    return [{"data": frame, "headers": _OCTET_HEADERS}]


def _generate_stream(request: Request, body: dict) -> list[Send]:
    return _unchunked_octet(request, _generate_body(body))


def _status_query(request: Request, body: dict) -> list[Send]:
    return [{"params": {"max_events": body["max_events"]}}]


def _operation_chunk_max_bytes(max_json_bytes: int) -> int:
    return max(1, (max_json_bytes - _OPERATION_ENVELOPE_OVERHEAD_BYTES) * 3 // 4)


def _operation_body_json_bytes(body: dict) -> int:
    payload = body.get("payload")
    raw = payload.get("payload_b64") if isinstance(payload, dict) else None
    if not isinstance(raw, str):
        return len(json.dumps(body).encode())
    empty = {**body, "payload": {**payload, "payload_b64": ""}}
    return len(json.dumps(empty).encode()) + len(raw)


def _forward(request: Request, body: dict) -> list[Send]:
    """One /operation envelope per slice of the forward frame.

    Unlike the octet routes, chunking here happens *inside* the envelope: each
    POST is a complete, valid `/operation` call whose payload is one slice of
    the frame, and the zone stages them until the last one arrives. Only that
    final POST answers with a request_id -- the earlier ones report the chunk
    was cached -- so they must be posted in order and the last reply kept.
    """
    frame = _training_frame(body)
    max_json_bytes = _OPERATION_MAX_JSON_BYTES
    chunks = wire.encode_byte_chunks(
        frame,
        kind="request",
        operation="forward",
        max_bytes=_operation_chunk_max_bytes(max_json_bytes),
    )
    sends = [
        {
            "json": {
                "operation_type": "forward",
                "sub_job_id": str(request.job_id),
                "payload": {
                    "content_type": "application/octet-stream",
                    "payload_b64": base64.b64encode(chunk).decode("ascii"),
                },
            }
        }
        for chunk in chunks
    ]
    if any(_operation_body_json_bytes(send["json"]) > max_json_bytes for send in sends):
        raise ValueError(f"cortex forward operation body exceeds the {max_json_bytes}-byte JSON limit")
    return sends


def _save(request: Request, body: dict) -> list[Send]:
    payload = {key: body[key] for key in ("checkpoint_id", "checkpoint_type") if key in body}
    return [{"json": payload}]


# ── normalizers: a Cortex reply -> the canonical result ─────────────────────
def _identity(value: Any) -> Any:
    return value


def _capacity_result(result: dict) -> dict:
    totals = {
        "has_reservation": bool(result.get("has_reservation", False)),
        "max_total_gpus": int(result.get("max_total_gpus", 0)),
        "reserved_gpus": int(result.get("reserved_gpus", 0)),
        "in_use_gpus": int(result.get("in_use_gpus", 0)),
        "pending_gpus": int(result.get("pending_gpus", 0)),
        "available_gpus": int(result.get("available_gpus", 0)),
    }
    return {**result, **totals}


def _fwd_bwd_result(result: dict) -> dict:
    if "post_process_outputs" not in result:
        return result
    if "batch" in result:
        raise ValueError("Cortex fwd-bwd returned both 'batch' and 'post_process_outputs'")

    import torch

    batch = dict(result["post_process_outputs"] or {})
    for key in ("logprobs", "entropy"):
        if key in batch and batch[key] is not None:
            batch[key] = torch.as_tensor(batch[key])
    canonical = dict(result)
    canonical.pop("post_process_outputs")
    canonical["batch"] = batch
    return canonical


def _request_status(status: dict) -> dict:
    """A poll reply -> ``{"state": "running"|"done"|"failed", "error", "events"}`` with results decoded."""
    state = _short(status.get("status"))
    events = [
        {**event, "result": _to_python(_decode_result(event["result"]))} if event.get("type") == "result" else event
        for event in status.get("events") or []
    ]
    return {
        "state": "done" if state in _REQUEST_DONE else "failed" if state in _REQUEST_FAILED else "running",
        "error": status.get("error", ""),
        "events": events,
    }


def _to_python(obj: Any) -> Any:
    import torch

    if torch.is_tensor(obj):
        return obj.cpu().tolist()
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    return obj


def _is_transient(exc: BaseException) -> bool:
    """Retry connection/timeout errors and transient HTTP statuses (safe for reads)."""
    import aiohttp

    if isinstance(exc, (aiohttp.ClientConnectionError, asyncio.TimeoutError)):
        return True
    if isinstance(exc, aiohttp.ClientResponseError):
        if _is_job_not_found(exc):
            return False
        return exc.status in _TRANSIENT_STATUSES
    return False


def _is_transient_poll(exc: BaseException) -> bool:
    """`_is_transient`, plus a reply cut off mid-body, which only a read may re-send."""
    import aiohttp

    return _is_transient(exc) or isinstance(exc, aiohttp.ClientPayloadError)


def _is_job_not_found(exc: BaseException) -> bool:
    import aiohttp

    return isinstance(exc, aiohttp.ClientResponseError) and getattr(exc, "error_code", None) == _JOB_NOT_FOUND_CODE


def _tail_logs_eof(request: Request, exc: BaseException) -> dict | None:
    if request.body.get("operation_type") == "tail-logs" and _is_job_not_found(exc):
        return {"entries": [], "next_cursor": None, "eof": True}
    return None


def _is_transient_during_job_visibility(exc: BaseException) -> bool:
    return _is_job_not_found(exc) or _is_transient(exc)


def _is_connect_error(exc: BaseException) -> bool:
    """Only failures proving the request never reached the server (safe for mutating POSTs)."""
    import aiohttp

    return isinstance(exc, (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError))


@dataclass(frozen=True)
class _SendPolicy:
    retry_on: Callable[[BaseException], bool] = _is_transient
    max_retries: int | None = None  # None: config.max_retries
    timeout: float | None = None  # caps config.request_timeout


_DEFAULT = _SendPolicy()
# Only failures before the request reached the server; a replay would duplicate it.
_NO_REPLAY = _SendPolicy(retry_on=_is_connect_error)
# Control-plane read: answer fast or fail, as cortex-training does.
_QUICK_READ = _SendPolicy(max_retries=0, timeout=30.0)
# A newly created job may briefly be absent from the read path.
_JOB_VISIBILITY_READ = _SendPolicy(retry_on=_is_transient_during_job_visibility)
# Polling a submitted request reads it and never re-runs it. The zone keeps a chunked
# result's pages, addressed by cursor, until the last one is read, so a page whose
# reply was truncated in transit is read again with the same cursor.
_POLL = _SendPolicy(retry_on=_is_transient_poll)


@dataclass(frozen=True, kw_only=True)
class _Route:
    method: str
    # Under the prefix. `{job}` is the parent of request.job_id; other fields come from the body.
    path: str
    encode: Callable[[Request, dict], list[Send]] = _json
    poll: bool = False
    policy: _SendPolicy = _DEFAULT
    # Re-post the whole chunk group once on `chunk_group_restart_required`. Only endpoints
    # that stage chunks on the job's actor (forward-backward) send that code; it is not a
    # general retry flag.
    restartable: bool = False
    # `operation_type`s that may answer in the POST reply instead of with a request_id.
    inline_types: frozenset[str] = frozenset()
    # The URL names only the parent job: on a job with several sub-jobs of the target's type,
    # SnowAPI rejects the request unless every POST names the sub-job (`?sub_job_id=`).
    names_sub_job: bool = False
    normalize: Callable[[Any], Any] = _identity
    recover: Callable[[Request, BaseException], dict | None] | None = None

    def prepare(self, prefix: str, request: Request) -> tuple[str, list[Send]]:
        body = {k: v for k, v in request.body.items() if v is not None}
        job = None if request.job_id is None else _parent_id(request.job_id)
        return prefix + self.path.format_map(body | {"job": job}), self.encode(request, body)

    def submitted(self, request: Request, reply: dict) -> str | dict:
        """The request_id to poll, or the reply itself for an inline type.

        A missing request_id anywhere else raises: it would otherwise read as a
        finished op that was never waited on.
        """
        if reply.get("request_id") is not None:
            return str(reply["request_id"])
        operation_type = request.body.get("operation_type")
        if operation_type in self.inline_types:
            return reply
        raise RuntimeError(f"cortex {operation_type or request.op} response carried no request_id: {reply}")

    def finish(self, chunks: list[bytes], result: dict) -> Any:
        return self.normalize(_decode_result(result, chunks))


class _NoopRoute(_Route):
    """Sends nothing and answers `{}`, whatever the body's shape."""

    def prepare(self, prefix: str, request: Request) -> tuple[str, list[Send]]:
        return "", []


# Neutrino never colocates training and sampling on the same GPUs, so it exposes no
# sleep/wake surface. These send nothing rather than erroring, which keeps shared
# client flows like sync_weights() (wake → operation → wake → reset) portable.
_NOOP = _NoopRoute(method="NOOP", path="")

_ROUTES = {
    "sleep-inference": _NOOP,
    "wake-inference": _NOOP,
    "sleep-training": _NOOP,
    "wake-training": _NOOP,
    # A replayed create would spawn a second job.
    "create-job": _Route(method="POST", path="", policy=_NO_REPLAY),
    "list-jobs": _Route(method="GET", path="", encode=_query, normalize=lambda reply: reply.get("jobs", [])),
    "get-job": _Route(method="GET", path="/{job}", encode=_no_body),
    "get-experiment-run": _Route(method="GET", path="/{job}/experiment-run", encode=_no_body),
    "cancel-job": _Route(method="POST", path="/{job}:cancel", encode=_no_body),
    "capacity": _Route(
        method="GET", path="/capacity", encode=_capacity_query, policy=_QUICK_READ, normalize=_capacity_result
    ),
    "list-checkpoints": _Route(
        method="GET",
        path="/{job}/checkpoints",
        encode=_no_body,
        normalize=lambda reply: reply.get("checkpoints", []),
    ),
    "export-checkpoint": _Route(method="POST", path="/{job}/checkpoints/{checkpoint_id}:export", encode=_no_body),
    # A replayed delete answers 404 for a checkpoint the first send already removed.
    "delete-checkpoint": _Route(
        method="DELETE", path="/{job}/checkpoints/{checkpoint_id}", encode=_no_body, policy=_NO_REPLAY
    ),
    # forward-backward always carries a chunk envelope, even when the frame fits: its
    # chunk_group_id is the server's idempotency key. A mid-stream chunk-group desync
    # (GS restart) is recoverable only by re-posting the whole group.
    "forward-backward": _Route(
        method="POST",
        path="/{job}/forward-backward",
        encode=_octet("fwd-bwd", force_chunk=True),
        poll=True,
        restartable=True,
        normalize=_fwd_bwd_result,
    ),
    # SnowAPI requires DSSST1 octet bodies here even though generate carries no tensors.
    "generate": _Route(
        method="POST", path="/{job}/generate", encode=_generate, poll=True, names_sub_job=True, normalize=_to_python
    ),
    # Answers {request_id, count} at once; events are read with request-status. A replay
    # would start a second generation nobody reads.
    "generate-stream": _Route(
        method="POST", path="/{job}/generate-stream", encode=_generate_stream, policy=_NO_REPLAY, names_sub_job=True
    ),
    # Each poll drains the events it returns from the server.
    "request-status": _Route(
        method="GET", path="/{job}/requests/{request_id}", encode=_status_query, normalize=_request_status
    ),
    # An /operation that is never polled: its acknowledgement may name the cancelled request.
    "cancel-request": _Route(method="POST", path="/{job}/operation"),
    "forward": _Route(method="POST", path="/{job}/operation", encode=_forward, poll=True),
    "step": _Route(method="POST", path="/{job}/step", poll=True),
    "save": _Route(method="POST", path="/{job}/save", encode=_save, poll=True),
    "load-checkpoint": _Route(method="POST", path="/{job}/load", poll=True),
    # /operation is polymorphic: weight-sync is polled, the rest answer inline.
    "operation": _Route(
        method="POST",
        path="/{job}/operation",
        poll=True,
        inline_types=frozenset(
            {"reset-prefix-cache", "tail-logs", "bootstrap-router-replay", "router-replay-discard"}
        ),
        recover=_tail_logs_eof,
    ),
}


def _route(op: str) -> _Route:
    if op not in _ROUTES:
        raise NotImplementedError(f"cortex has no {op}")
    return _ROUTES[op]


class _ChunkGroupError(Exception):
    """A SnowAPI chunk-group error (missing/conflict/restart).

    No retry predicate matches it: re-posting one chunk cannot fix the group,
    only re-posting the whole group can.
    """

    def __init__(self, detail: dict) -> None:
        super().__init__(f"cortex chunk group error: {detail}")
        self.detail = detail

    @property
    def restart_required(self) -> bool:
        return self.detail["code"] == _CHUNK_GROUP_RESTART_REQUIRED


def _chunk_group_detail(body: Any) -> dict | None:
    """The chunk-group error dict in an error body, else None."""
    for candidate in _iter_error_dicts(body):
        if candidate.get("code") in _CHUNK_GROUP_ERROR_CODES:
            return candidate
        if (
            candidate.get("chunk_group_id")
            and str(candidate.get("message") or "") == "request chunk group is missing chunks"
        ):
            return {**candidate, "code": "chunk_group_missing_chunks"}
    return None


def _response_error_code(body: Any) -> str | None:
    for candidate in _iter_error_dicts(body):
        code = candidate.get("code") or candidate.get("error_code")
        if code is not None:
            return str(code)
    return None


def _response_error_message(body: Any) -> str | None:
    for candidate in _iter_error_dicts(body):
        message = candidate.get("message")
        if isinstance(message, str) and message.strip():
            return message
    return None


async def _raise_for_status(resp: Any) -> None:
    """Raise for an error response, keeping the server's error body in the message.

    GS explains a 4xx in the response body; the stock error shows only the status
    line, which turns an actionable rejection into a guessing game. Stays a
    `ClientResponseError` (carrying `status`) so `_is_transient` keeps classifying
    it. A chunk-group error raises `_ChunkGroupError` instead.

    The error also carries the body's ``error_code`` and ``error_message``, so a
    caller can report the server's explanation without the request URL.
    """
    import aiohttp

    body = (await resp.text()).strip()
    detail = _chunk_group_detail(body)
    if detail is not None:
        raise _ChunkGroupError(detail)
    message = f"{resp.reason}: {body[:2000]}" if body else (resp.reason or "")
    error = aiohttp.ClientResponseError(
        resp.request_info,
        resp.history,
        status=resp.status,
        message=message,
        headers=resp.headers,
    )
    error.error_code = _response_error_code(body)
    error.error_message = _response_error_message(body)
    raise error


def job_create_payload(sub_job_configs: list[dict], config: CortexConfig) -> dict:
    """Job-create body. Unset fields and an empty comment are omitted."""
    payload: dict[str, Any] = {"sub_job_configs": sub_job_configs}
    if config.job_comment is not None and config.job_comment != "":
        payload["comment"] = config.job_comment
    for key in ("idle_timeout_seconds", "pending_timeout_seconds"):
        value = getattr(config, key)
        if value is not None:
            payload[key] = value
    return payload


class CortexTransport(Transport):
    def __init__(self, config: CortexConfig) -> None:
        self.config = config
        self.jobs = JobHandles()
        self.job_id: str | None = None
        self._roles: list[str] = []
        self._reconnect = JobHandles()
        # Handles that share their job with other sub-jobs of the same type.
        self._shared_sub_jobs: set[str] = set()
        self._owns_job = False
        self._awaiting_job_visibility = False
        self._router_replay_sampling_ids: dict[tuple[str, str], str] = {}
        self.poll_interval = 0.5
        self._start_loop()

    # Every HTTP exchange runs on this transport's own loop thread, so sync and async
    # callers share one implementation and one aiohttp session. Encoding (`prepare`)
    # and decoding (`finish`) stay on the caller's thread so a large frame never
    # stalls the loop for other callers.
    def _start_loop(self) -> None:
        self._session = None  # aiohttp.ClientSession, built on the loop at first send
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="cortex-transport", daemon=True).start()

    def _on_loop(self, coro) -> Future:
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    # A loop and its thread are not picklable; the receiving side starts its own.
    # The credential provider is rebuilt from `config` on first use, so the pickle
    # carries no more credentials than `config` already does.
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        del state["_loop"], state["_session"]
        state.pop("_credentials", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._start_loop()

    # ── lifecycle ──────────────────────────────────────────────────────────
    def initialize(self, client_config: ArcticClientConfig) -> JobHandles:
        self.start(client_config)
        return self.wait_until_ready()

    def start(self, client_config: ArcticClientConfig) -> JobHandles:
        self._roles = [role for role in JOB_TYPES if client_config.gpus_for(role) > 0]
        reconnect = self._reconnect = JobHandles.from_config(client_config)
        if reconnect.any_set:  # reattach; a sub-job token embeds its parent job id
            self.job_id = _parent_id(reconnect.require_any())
        else:
            body = job_create_payload(client_config.to_cortex(), self.config)
            self.job_id = self.call(Request("create-job", body=body))["job_id"]
            self._owns_job = True
            self._awaiting_job_visibility = True
            # Logged before the wait: a job can stay PLACING for a long time.
            logger.info("created cortex job %s", self.job_id)
        return self.jobs

    def wait_until_ready(self) -> JobHandles:
        self._wait_running()
        sub_jobs = self._capture_sub_jobs()
        # JobHandles holds each role's sub-job token, so the client's op bodies
        # (e.g. weight-sync source/target) already carry Cortex-correct ids with no
        # transport-side rewrite -- exactly as on-prem does with plain job ids.
        for role in self._roles:
            self.jobs.set(role, sub_jobs[_SUB_JOB_KEY[role]])
        return self.jobs

    def _pick_sub_job(self, role: str, listed: list[str]) -> str:
        """The role's sub-job: the job's only one of its type, else the one the client config names."""
        if len(listed) == 1:
            return listed[0]
        if not listed:
            return f"{self.job_id}:{_SUB_JOB_KEY[role]}:0"
        wanted = getattr(self._reconnect, role)
        if wanted is None or str(wanted) not in listed:
            raise RuntimeError(
                f"cortex job {self.job_id} has {len(listed)} {_SUB_JOB_KEY[role]} sub-jobs {listed}; "
                f"set {role}_job_id to one of them (got {wanted!r})"
            )
        self._shared_sub_jobs.add(str(wanted))
        return str(wanted)

    def shutdown(self) -> None:
        import aiohttp

        if self._owns_job and self.job_id is not None:
            # Best-effort teardown, tolerating failure (the job may be gone).
            with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError):
                self.call(cancel_job_request(self.job_id))
            self.job_id = None
            self._owns_job = False
            self._awaiting_job_visibility = False
        self.close()

    def close(self) -> None:
        """Close the HTTP session and leave the job alone; the next call opens a new session."""
        self._on_loop(self._close_session()).result()

    # ── deliver one op ───────────────────────────────────────────────────────
    def call(self, request: Request) -> Any:
        return self._call(request)

    def _call(self, request: Request, route: _Route | None = None) -> Any:
        route, future = self._submit(request, route)
        return self._finish(request, route, *future.result())

    async def acall(self, request: Request) -> Any:
        route, future = self._submit(request)
        return self._finish(request, route, *await asyncio.wrap_future(future))

    def _submit(self, request: Request, route: _Route | None = None) -> tuple[_Route, Future]:
        route = route or _route(request.op)
        request = self._router_replay_request(request)
        url, sends = route.prepare(self._prefix, request)
        if str(request.job_id) in self._shared_sub_jobs and route.names_sub_job:
            name = {"sub_job_id": str(request.job_id)}
            sends = [{**send, "params": {**(send.get("params") or {}), **name}} for send in sends]
        return route, self._on_loop(self._deliver(route, request, url, sends))

    async def _deliver(self, route: _Route, request: Request, url: str, sends: list[Send]) -> tuple[list[bytes], dict]:
        try:
            reply = await self._send_group(route, url, sends)
            if not route.poll:
                return [], reply
            return await self._poll(route.submitted(request, reply))
        except Exception as exc:
            recovered = route.recover(request, exc) if route.recover is not None else None
            if recovered is None:
                raise
            return [], recovered

    async def _send_group(self, route: _Route, url: str, sends: list[Send]) -> dict:
        try:
            return await self._send_each(route, url, sends)
        except _ChunkGroupError as exc:
            if not (route.restartable and exc.restart_required):
                raise
        return await self._send_each(route, url, sends)

    async def _send_each(self, route: _Route, url: str, sends: list[Send]) -> dict:
        """Post every send in order; the last reply is the op's answer."""
        reply: dict = {}
        for index, kwargs in enumerate(sends):
            reply = await self._send(route.method, url, policy=route.policy, **kwargs)
            if index < len(sends) - 1 and reply.get("request_id") is not None:
                raise RuntimeError(f"cortex chunk {index} unexpectedly returned request_id")
        return reply

    def _request_url(self, request_id: str, cursor: str | None) -> tuple[str, dict | None]:
        url = f"{self._prefix}/{self.job_id}/requests/{request_id}"
        return url, ({"cursor": cursor} if cursor else None)

    async def _poll(self, submitted: str | dict) -> tuple[list[bytes], dict]:
        """The finished request's result chunks and inline result, left for the caller to decode."""
        # Inline types (`_Route.inline_types`) return their body from POST.
        if isinstance(submitted, dict):
            return [], submitted
        request_id = submitted
        deadline = time.monotonic() + self.config.poll_timeout
        delay = self.poll_interval
        chunks: list[bytes] = []
        cursor: str | None = None
        while time.monotonic() < deadline:
            url, params = self._request_url(request_id, cursor)
            reply = await self._send("GET", url, params=params, policy=_POLL)
            action, value = _poll_progress(reply, chunks, request_id)
            if action == "done":
                return chunks, value
            if action == "drain":
                cursor = value  # more result chunks queued; re-poll without backing off
                continue
            await asyncio.sleep(delay)
            delay = _next_delay(delay)
        raise TimeoutError(f"cortex request {request_id} did not complete within {self.config.poll_timeout}s")

    def _wait_running(self) -> None:
        deadline = time.monotonic() + self.config.job_ready_timeout
        delay = self.poll_interval
        started = time.monotonic()
        announced: str | None = None
        last_note = 0.0
        while time.monotonic() < deadline:
            job = self._job()
            state = _short(job.get("status")) or "pending"
            elapsed = time.monotonic() - started
            if state != announced:
                announced = state
                last_note = elapsed
                if state == "running":
                    logger.info("Cortex job is running (%s).", _clock(elapsed))
                else:
                    logger.info(
                        "Cortex job is %s. Workers are starting and loading the model.",
                        state,
                    )
            elif state != "running" and elapsed - last_note >= 15:
                last_note = elapsed
                logger.info("Still %s (%s).", state, _clock(elapsed))
            if state == "running":
                return
            if state in _JOB_TERMINAL:
                # Surface the server-side reason and any per-sub-job status so
                # callers can distinguish rate limits, allowlist rejections,
                # capacity exhaustion, and genuine sub-job crashes.
                reason = job.get("reason") or "(no reason)"
                sub_states = ", ".join(
                    f"{_short(sj.get('job_type', ''), 'job_type_')}={_short(sj.get('status'))}"
                    for sj in (job.get("sub_jobs") or [])
                )
                detail = f" reason={reason!r}"
                if sub_states:
                    detail += f" sub_jobs=[{sub_states}]"
                raise RuntimeError(f"cortex job {self.job_id} reached terminal state '{state}';{detail}")
            time.sleep(delay)
            delay = _next_delay(delay)
        raise TimeoutError(f"cortex job {self.job_id} did not become running within {self.config.job_ready_timeout}s")

    def _capture_sub_jobs(self) -> dict[str, str]:
        listed: dict[str, list[str]] = {}
        for sub in self._job().get("sub_jobs", []) or []:
            listed.setdefault(_short(sub.get("job_type"), "job_type_"), []).append(str(sub["sub_job_id"]))
        return {
            key: self._pick_sub_job(role, listed.get(key, []))
            for role, key in _SUB_JOB_KEY.items()
            if role in self._roles
        }

    # ── HTTP + auth ──────────────────────────────────────────────────────────
    @property
    def _prefix(self) -> str:
        cx = self.config
        base = (cx.base_url or f"https://{cx.host}").rstrip("/")
        database, schema = quote(cx.database, safe="$"), quote(cx.schema_, safe="$")
        return f"{base}/api/v2/databases/{database}/schemas/{schema}/{cx.endpoint}"

    @property
    def credentials(self) -> CredentialProvider:
        provider = self.__dict__.get("_credentials")
        if provider is None:  # built from config on first use, and again after unpickling
            provider = self._credentials = provider_for(self.config.base_url, self.config.pat)
        return provider

    def _auth_headers(self) -> dict[str, str]:
        # Asked on every request, so a provider can rotate its token between two.
        return self.credentials.headers()

    def _job(self) -> dict:
        route = replace(_route("get-job"), policy=_JOB_VISIBILITY_READ) if self._awaiting_job_visibility else None
        job = self._call(get_job_request(self.job_id), route)
        self._awaiting_job_visibility = False
        return job

    async def _send(self, method: str, url: str, *, policy: _SendPolicy = _DEFAULT, **kwargs: Any) -> dict:
        # Every SnowAPI call goes through here so transient 429/5xx/connection blips
        # are retried with exponential-jitter backoff (the neutrino client's policy).
        import aiohttp

        if self._session is None:
            connector = aiohttp.TCPConnector(ssl=self.config.verify_ssl)
            self._session = aiohttp.ClientSession(connector=connector)
        session = self._session
        retries = self.config.max_retries if policy.max_retries is None else policy.max_retries
        timeout = min(self.config.request_timeout, policy.timeout or self.config.request_timeout)
        kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout)

        # An expired token is a sign-in rejection before the request reaches the
        # training service, so the server did no work and one auth retry is safe on
        # every route, polls, generate-stream and the _NO_REPLAY ones included.
        # It is separate from the transient retries below and happens at most once
        # per request, so it can never loop.
        refreshed = False

        async def exchange(auth: dict[str, str]) -> tuple[bool, Any]:
            """Send once; return whether the answer is an expired token, and today's
            outcome for it: the decoded reply, or the error to raise."""
            headers = {**(kwargs.get("headers") or {}), **auth}
            async with session.request(method, url, **{**kwargs, "headers": headers}) as resp:
                body = await resp.read()
                decoded = None
                expired = False
                if not refreshed and worth_checking_for_expiry(self.credentials, resp.status, len(body)):
                    decoded = json_body(getattr(resp, "content_type", None), body)
                    expired = is_auth_expired(resp.status, decoded)
                if resp.status >= 400:
                    try:
                        await _raise_for_status(resp)
                    except Exception as error:
                        return expired, error
                # `:cancel` answers 200 with an empty body. Decoding that as JSON
                # would report an already-completed release as a failure.
                if decoded is not None:
                    return expired, decoded
                return expired, json.loads(body) if body.strip() else {}

        def settle(outcome: Any) -> dict:
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        async def attempt() -> dict:
            nonlocal refreshed
            sent = self._auth_headers()
            expired, outcome = await exchange(sent)
            if not expired:
                return settle(outcome)
            refreshed = True
            try:
                # A real provider signs in again here, so keep it off the loop.
                fresh = await asyncio.to_thread(self.credentials.refresh, sent)
            except CredentialRefreshError:
                return settle(outcome)  # nothing else to try: the original answer stands
            return settle((await exchange(fresh))[1])

        retryer = AsyncRetrying(
            retry=retry_if_exception(policy.retry_on),
            stop=stop_after_attempt(1 + retries),
            wait=wait_exponential_jitter(initial=0.5, max=10.0),
            reraise=True,
        )
        return await retryer(attempt)

    async def _close_session(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _finish(self, request: Request, route: _Route, chunks: list[bytes], result: dict) -> Any:
        reply = route.finish(chunks, result)
        if request.op == "operation" and request.body.get("operation_type") == "bootstrap-router-replay":
            sampling_id = reply.get("sampling_job_id")
            if sampling_id:
                payload = request.body["payload"]
                pair = (str(payload["target_sub_job_id"]), str(payload["source_sub_job_id"]))
                self._router_replay_sampling_ids[pair] = str(sampling_id)
        return reply

    def _router_replay_request(self, request: Request) -> Request:
        if request.op not in {"forward-backward", "forward"}:
            return request
        replay = request.body.get("router_replay")
        if not isinstance(replay, dict) or not replay.get("sampling_job_id"):
            return request
        pair = (str(request.job_id), str(replay["sampling_job_id"]))
        sampling_id = self._router_replay_sampling_ids.get(pair)
        if sampling_id is None:
            return request
        # Bootstrap resolves public Cortex tokens to zone IDs; the frame must use that same pair.
        return replace(request, body={**request.body, "router_replay": {**replay, "sampling_job_id": sampling_id}})


def _clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60}:{total % 60:02d}"


def _next_delay(delay: float) -> float:
    """Poll backoff: 1.25x growth capped at 6s."""
    return min(delay * 1.25, 6.0)


def _poll_progress(status: dict, chunks: list[bytes], request_id: str) -> tuple[str, Any]:
    """Fold one poll response into an action, mutating `chunks` with any result chunks.

    Returns ``("drain", next_cursor)`` (more chunks queued — re-poll now),
    ``("done", inline_result)`` (finished; `chunks` holds any chunked result), or
    ``("wait", None)`` (still running — back off). Raises ``RuntimeError`` if the
    request ended failed.
    """
    chunks.extend(c for c in map(_result_chunk, status.get("events") or []) if c is not None)
    if status.get("next_cursor"):
        return "drain", status["next_cursor"]
    state = _short(status.get("status"))
    if state in _REQUEST_DONE:
        return "done", status.get("result") or {}
    if state in _REQUEST_FAILED:
        raise RuntimeError(f"cortex request {request_id} ended '{state}': {status.get('error', '')}")
    return "wait", None


def _short(status: Any, prefix: str = "request_state_") -> str:
    """Full enum names (``REQUEST_STATE_DONE``/``JOB_STATE_RUNNING``) -> short form."""
    text = str(status or "").lower()
    return text.removeprefix(prefix).removeprefix("job_state_")


def _result_chunk(event: Any) -> bytes | None:
    if not isinstance(event, dict) or event.get("type") != "result_chunk":
        return None
    payload = base64.b64decode(event["payload_b64"])
    expected = event.get("payload_sha256")
    if expected and hashlib.sha256(payload).hexdigest() != expected:
        raise RuntimeError("cortex result_chunk payload_sha256 mismatch")
    return payload


def _decode_result(result: dict, chunks: Sequence[bytes] = ()) -> Any:
    """A result envelope plus any result chunks -> the decoded result; plain JSON passes through.

    The zone attaches its own transport metrics (router-replay tx stats) to the
    JSON envelope instead of re-encoding the DSSST1 frame, so they are folded
    into the payload's `metrics` here; envelope keys win.
    """
    if chunks:
        decoded = wire.decode_result_chunks(chunks)
    elif result.get("wire_format") == wire.WIRE_FORMAT_VERSION:
        decoded = wire.loads(base64.b64decode(result["payload_b64"]))
    else:
        return result
    if "metrics" in result:
        decoded["metrics"] = {**decoded.get("metrics", {}), **result["metrics"]}
    return decoded


def _training_frame(body: dict) -> bytes:
    """Keep replay coordination in the metadata the zone reads, outside the model batch."""
    batch = dict(body)
    metadata = dict(_CHUNKED_RESULTS)
    replay = batch.pop("router_replay", None)
    if replay is not None:
        metadata["router_replay"] = replay
    return wire.dumps(batch, metadata=metadata)
