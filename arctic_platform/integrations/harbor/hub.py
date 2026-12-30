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
"""Harbor rollouts on Harbor Hub, trained on Cortex (``HARBOR_ENV=hub``).

Hub starts each task's sandbox, runs a registered Harbor agent in it, and
grades it. The agent's model calls come back over Hub's inference relay:

1. :class:`HubRunner` registers a relay session and holds one
   WebSocket to it (:class:`RelayConnector`). Nothing here has to be reachable
   from the internet, and the sandbox never holds a Cortex credential.
2. Each prompt's ``n`` rollouts run as one Hub job.
3. The connector forwards every relayed call to
   :class:`~arctic_platform.integrations.harness.proxy.ChatCompletionsProxy`
   under Hub's rollout id, so the proxy records that rollout's sampled tokens
   and Cortex routes its turns to the same sampler.
4. When the job ends, each rollout's tokens are joined with the reward Hub's
   verifier gave it.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import json
import logging
import math
import os
import re
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.parse import urlencode
from urllib.parse import urlsplit

import aiohttp

from arctic_platform.integrations.harbor.adapter import CLOSE_TIMEOUT_S
from arctic_platform.integrations.harbor.adapter import _LoopThread
from arctic_platform.integrations.harness.generator import Grade
from arctic_platform.integrations.harness.generator import _detail_means
from arctic_platform.integrations.harness.generator import rows_for_rollout
from arctic_platform.integrations.harness.generator import trajectory_payload

logger = logging.getLogger(__name__)

HUB_ENV = "hub"
HUB_URL = "https://api.harborframework.com/functions/v1/api"
HUB_JOBS_URL = "https://hub.harborframework.com/jobs"
# Hub keeps serving each dated version, so this moves only when the calls below do.
API_VERSION = "2026-12-07.websocket-trial-summary-relay-url"
DEFAULT_HUB_AGENT = "pi"
# The API each agent calls its model with; the rest use chat completions. The proxy serves all three.
MODEL_API_FORMATS = {"claude-code": "anthropic_messages", "codex": "openai_responses"}
# What each agent that can limit its turns calls the limit. Hub starts the sandbox before it refuses an option that an
# agent doesn't have, so the others, such as codex, are sent none.
TURN_LIMITS = {
    **dict.fromkeys(("pi", "terminus-2", "claude-code", "goose", "grok-build", "hermes", "vibe"), "max_turns"),
    **dict.fromkeys(("openhands", "openhands-sdk"), "max_iterations"),
    "trae-agent": "max_steps",
}
TERMINAL_STATES = frozenset({"finished", "cancelled"})

# Hub gives each API key 600 request tokens a minute: 10 per job submit, 1 per other call.
_TOKENS_PER_MINUTE = 540
_BURST_TOKENS = 270
_SUBMIT_TOKENS = 10
_RETRY_DELAYS = (1, 2, 4, 8)
_MAX_RETRY_AFTER_S = 60
_PREFLIGHT_TASKS = 100

# Seconds before each rerun of rollouts that ended before their first model call.
RERUN_DELAYS = (30, 60, 120)
# Share of a group's rollouts that must be graded for the group to be trained on.
MIN_GROUP_FRACTION = 0.75

_MAX_MESSAGE_BYTES = 40 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024
_HEARTBEAT_S = 15
_IDLE_TIMEOUT_S = 1800
_CONFLICT_RETRY_DELAYS = (1, 2, 4, 8)
_STRIPPED_HEADERS = frozenset(
    {
        "connection",
        "host",
        "content-length",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "keep-alive",
        "proxy-connection",
        "proxy-authenticate",
        "proxy-authorization",
        "authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "cookie",
        "set-cookie",
    }
)


# The task names a Hub job accepts. Some datasets also list archives (``....tar.gz``), which jobs refuse.
_TASK_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*")


class HubError(RuntimeError):
    """Harbor Hub refused a call, or the run can't use Hub as configured."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def refused(self) -> bool:
        """Hub answered with a final no, such as a bad config or an organization out of credits."""
        return self.status is not None and 400 <= self.status < 500


class RewardNameError(HubError):
    """The dataset's verifiers report several scores, and none of them is the reward."""


def hub_api_key() -> str:
    key = os.environ.get("HARBOR_API_KEY", "").strip()
    if not key:
        raise HubError(
            "Harbor Hub needs HARBOR_API_KEY, a Harbor Hub API key (sk-harbor-...). "
            "Create one at https://hub.harborframework.com."
        )
    return key


def job_url(job_id: str) -> str:
    return f"{HUB_JOBS_URL}/{job_id}"


def trial_reward(rewards: dict[str, float]) -> float | None:
    """The reward Harbor scores a trial on: ``reward``, or the only value its verifier reported, whatever its name."""
    if "reward" in rewards:
        return rewards["reward"]
    return next(iter(rewards.values())) if len(rewards) == 1 else None


@dataclass(frozen=True)
class HubSettings:
    """What every Hub job of a run shares."""

    model_name: str
    organization: str | None = None
    agent: str = DEFAULT_HUB_AGENT
    max_turns: int = 10
    hub_url: str = HUB_URL
    # Scales each task's [agent] timeout_sec. Tasks written for API models can time a self-hosted policy out.
    agent_timeout_multiplier: float | None = None
    # Hub's relay refuses a session's model calls with 429 once about 130 are pending, and the agent then gives up,
    # so the rollout scores 0 without the policy having answered. None admits every job at once.
    max_concurrent_rollouts: int | None = 64
    # Tokens the policy's context holds, for agents that must be told.
    context_window: int | None = None

    def __post_init__(self) -> None:
        if ":" in self.agent:
            raise HubError(
                f"HARBOR_AGENT={self.agent!r} is a Python import path. Harbor Hub runs only its registered "
                f"agents, such as {DEFAULT_HUB_AGENT}, terminus-2, or mini-swe-agent."
            )


def _agent_options(settings: HubSettings) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if settings.agent in TURN_LIMITS:
        options[TURN_LIMITS[settings.agent]] = settings.max_turns
    if settings.agent == "mini-swe-agent" and settings.context_window:
        # It looks a model's context up in LiteLLM's list, and stops before its first call if the model isn't there.
        options["config"] = dict(model=dict(context_window=settings.context_window))
    return options


def job_config(settings: HubSettings, task: str, n: int, ref: str | None = None) -> dict[str, Any]:
    """The Hub job that runs ``n`` rollouts of registry task ``task`` (``org/name``)."""
    task_cfg: dict[str, Any] = dict(name=task)
    if ref:
        task_cfg["ref"] = ref
    timeouts = {}
    if settings.agent_timeout_multiplier is not None:
        timeouts["agent_timeout_multiplier"] = settings.agent_timeout_multiplier
    return dict(
        **timeouts,
        tasks=[task_cfg],
        agents=[
            dict(
                name=settings.agent,
                model_name=settings.model_name,
                model_api_format=MODEL_API_FORMATS.get(settings.agent, "openai_chat_completions"),
                skip_model_parsing=True,
                kwargs=_agent_options(settings),
            )
        ],
        n_attempts=n,
        n_concurrent_trials=n,
        # A retried trial would be a new rollout the trainer never asked for.
        retry=dict(max_retries=0),
    )


class _Budget:
    """The Hub request tokens every client on one event loop shares."""

    def __init__(self) -> None:
        self._tokens = float(_BURST_TOKENS)
        self._updated = time.monotonic()

    async def take(self, tokens: int) -> None:
        now = time.monotonic()
        refill = (now - self._updated) * _TOKENS_PER_MINUTE / 60
        self._tokens = min(_BURST_TOKENS, self._tokens + refill) - tokens
        self._updated = now
        if self._tokens < 0:
            await asyncio.sleep(-self._tokens * 60 / _TOKENS_PER_MINUTE)


def _retry_after(response: aiohttp.ClientResponse) -> float:
    try:
        return min(float(response.headers.get("Retry-After", 0)), _MAX_RETRY_AFTER_S)
    except ValueError:
        return 0.0


class HarborHub:
    """The Harbor Hub API calls a training run makes."""

    def __init__(self, session: aiohttp.ClientSession, base_url: str = HUB_URL) -> None:
        self._session = session
        self._base = f"{base_url.rstrip('/')}/v1/"
        self._headers = {"Authorization": f"Bearer {hub_api_key()}", "Harbor-API-Version": API_VERSION}
        self._budget = _Budget()
        self.organization_id: str | None = None

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call Hub, retrying transport errors, 429, and 5xx. Retries reuse the write's idempotency key."""
        headers = dict(self._headers)
        if method == "POST":
            headers["Idempotency-Key"] = str(uuid.uuid4())
        tokens = _SUBMIT_TOKENS if path == "jobs/submit" else 1
        delays = iter(_RETRY_DELAYS)
        unauthorized = False
        while True:
            delay = next(delays, None)
            await self._budget.take(tokens)
            try:
                async with self._session.request(
                    method, self._base + path, params=params, json=body, headers=headers
                ) as response:
                    text = await response.text()
                    transient = response.status == 429 or response.status >= 500
                    # Hub has answered a valid key with a single 401, so only a second one is reported.
                    if response.status == 401 and not unauthorized:
                        unauthorized = transient = True
                    if delay is None or not transient:
                        if response.status >= 400:
                            raise HubError(
                                f"Harbor Hub {method} {path} failed with HTTP {response.status}: {text}",
                                status=response.status,
                            )
                        return json.loads(text) if text else {}
                    delay = max(delay, _retry_after(response))
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if delay is None:
                    raise HubError(f"Harbor Hub {method} {path} failed: {exc!r}") from exc
            await asyncio.sleep(delay)

    async def use_organization(self, name: str | None) -> None:
        """Submit jobs to organization ``name``, or to the caller's personal workspace when None."""
        if name is None:
            self.organization_id = None
            return
        try:
            org = await self.request("GET", f"organizations/by-name/{quote(name, safe='')}")
        except HubError as exc:
            if exc.status != 404:
                raise
            raise HubError(f"Harbor Hub has no organization {name!r}.", exc.status) from exc
        if org.get("viewer_role") is None:
            raise HubError(f"Your Harbor Hub account is not a member of the organization {name!r}.")
        self.organization_id = str(org["id"])

    def _owned(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.organization_id is not None:
            body["organization_id"] = self.organization_id
        return body

    async def create_session(self, session_id: str) -> str:
        """Register a relay session and return the URL its connector attaches to."""
        return str((await self.request("POST", "sessions", params=dict(session_id=session_id)))["relay_url"])

    async def submit(self, config: dict[str, Any], *, session_id: str, dry_run: bool = False) -> dict[str, Any]:
        body = dict(config=config, relay_inference=True, session_id=session_id)
        if dry_run:
            body["dry_run"] = True
        return await self.request("POST", "jobs/submit", body=self._owned(body))

    async def job_state(self, job_id: str) -> str:
        return str((await self.request("GET", f"jobs/{job_id}"))["job"]["state"])

    async def cancel(self, job_id: str) -> None:
        await self.request("POST", f"jobs/{job_id}/cancel", body=dict(force=True))

    async def rollouts(self, job_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        params = dict(job_ids=job_id)
        while True:
            page = await self.request("GET", "rollouts", params=params)
            rows.extend(page.get("items") or [])
            if not page.get("next_cursor"):
                return rows
            params = dict(job_ids=job_id, cursor=str(page["next_cursor"]))

    async def dataset_tasks(self, dataset: str) -> list[tuple[str, str]]:
        """``(org/name, content hash)`` of each task of dataset ``org/name[@version]``, in the dataset's order."""
        name, _, version = dataset.partition("@")
        org, _, package = name.partition("/")
        if not org or not package or "/" in package:
            raise HubError(
                f"A Harbor Hub dataset is org/name[@version], like terminal-bench/terminal-bench-2; got {dataset!r}"
            )
        org, package, version = (quote(part, safe="") for part in (org, package, version or "latest"))
        try:
            manifest = await self.request("GET", f"packages/{org}/{package}/versions/{version}/manifest")
        except HubError as exc:
            raise HubError(f"Harbor Hub has no dataset {dataset!r} visible to this key: {exc}", exc.status) from exc
        tasks, refused = [], []
        for item in manifest.get("tasks") or []:
            name = f"{item.get('organization_name') or ''}/{item.get('task_name')}"
            runnable = _TASK_NAME.fullmatch(name) and not name.endswith(".tar.gz")
            (tasks if runnable else refused).append((name, f"sha256:{item.get('content_hash')}"))
        if refused:
            problem = f"Harbor Hub refuses {len(refused)} of {dataset}'s tasks for their names, like {refused[0][0]!r}"
            if not tasks:
                raise HubError(f"{problem}.")
            logger.warning("%s; leaving them out.", problem)
        if not tasks:
            raise HubError(f"Harbor Hub dataset {dataset!r} has no tasks.")
        return tasks

    async def secret_requirements(self, config: dict[str, Any]) -> list[dict[str, Any]]:
        """The environment variables the tasks of ``config`` need, and whether Hub can supply each."""
        preflight = await self.request("POST", "secrets/preflight", body=self._owned(dict(config=config)))
        return list(preflight.get("task_requirements") or [])


async def dataset_tasks(dataset: str, hub_url: str = HUB_URL) -> list[tuple[str, str]]:
    """``(org/name, content hash)`` of each task of Hub dataset ``org/name[@version]``."""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        return await HarborHub(session, hub_url).dataset_tasks(dataset)


async def preflight(settings: HubSettings, tasks: list[tuple[str, str | None]], n: int) -> str:
    """Check, without starting a sandbox, that Hub accepts this run's jobs. Raises :class:`HubError` if not.

    Covers the API key, organization membership, the first task and the agent
    with relay inference, and the secrets every task needs.
    """
    if not tasks:
        raise HubError("No Harbor Hub tasks to train on.")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        hub = HarborHub(session, settings.hub_url)
        await hub.use_organization(settings.organization)
        session_id = f"arctic-preflight-{uuid.uuid4().hex}"
        await hub.create_session(session_id)
        task, ref = tasks[0]
        await hub.submit(job_config(settings, task, n, ref), session_id=session_id, dry_run=True)
        names = sorted({name for name, _ in tasks})
        missing: dict[str, str] = {}
        reserved: dict[str, str] = {}
        for start in range(0, len(names), _PREFLIGHT_TASKS):
            config = dict(
                job_config(settings, names[start], n),
                tasks=[dict(name=t) for t in names[start : start + _PREFLIGHT_TASKS]],
            )
            for req in await hub.secret_requirements(config):
                if req.get("configured") and req.get("supplyable", True):
                    continue
                example = "".join(f" (needed by {t})" for t in (req.get("sample_tasks") or [])[:1])
                (missing if req.get("supplyable", True) else reserved).setdefault(str(req["env_var"]), example)
    problems = []
    if missing:
        add = "harbor hub secrets add <NAME>" + (f" --org {settings.organization}" if settings.organization else "")
        problems.append(
            f"Harbor Hub has no secret for {', '.join(k + v for k, v in missing.items())}. Add each with `{add}`."
        )
    if reserved:
        problems.append(
            f"Harbor Hub cannot give tasks {', '.join(k + v for k, v in reserved.items())}: reserved name."
        )
    if problems:
        raise HubError(" ".join(problems))
    where = f"organization {settings.organization}" if settings.organization else "your personal workspace"
    accepted = f"Harbor Hub accepts {settings.agent} rollouts of {len(names)} tasks in {where}."
    if settings.agent not in TURN_LIMITS:
        accepted += (
            f" {settings.agent} has no turn limit, so max_turns is ignored: only the task's timeout ends a rollout."
        )
    return accepted


def _forwarded(headers: list) -> list[tuple[str, str]]:
    blocked = _STRIPPED_HEADERS | {
        item.strip().lower() for name, value in headers if name.lower() == "connection" for item in value.split(",")
    }
    return [
        (name.lower(), value)
        for name, value in headers
        if name.lower() not in blocked and not name.lower().startswith("x-harbor-")
    ]


def relative_target(target: str) -> str:
    """The relayed request path, refused if it could leave the rollout's URL."""
    parts = urlsplit(target)
    if (
        not target.startswith("/")
        or target.startswith("//")
        or parts.scheme
        or parts.netloc
        or parts.fragment
        or "\\" in parts.path
        or any(part in {".", ".."} for part in parts.path.split("/"))
    ):
        raise ValueError(f"expected a relative inference path, got {target!r}")
    return target


def _wants_sse(method: str, target: str, body: bytes) -> bool:
    if method != "POST" or urlsplit(target).path != "/v1/chat/completions":
        return False
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return False
    return isinstance(payload, dict) and payload.get("stream") is True


class RelayConnector:
    """The training side of a Hub relay session, after Harbor's reference connector.

    Each relayed request goes to ``{proxy_url}/r/{rollout_id}{target}`` with the
    bearer key ``key_for(rollout_id)``. A rollout with no key is refused.
    Requests are never replayed after a reconnect.
    """

    def __init__(
        self,
        relay_url: str,
        *,
        session_id: str,
        proxy_url: str,
        key_for: Callable[[str], str | None],
        session: aiohttp.ClientSession,
    ) -> None:
        parts = urlsplit(relay_url.rstrip("/"))
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError(f"relay URL must be HTTP(S), got {relay_url!r}")
        scheme = "wss" if parts.scheme == "https" else "ws"
        self.url = f"{scheme}://{parts.netloc}{parts.path}/connect?{urlencode(dict(session_id=session_id))}"
        self._proxy_url = proxy_url.rstrip("/")
        self._key_for = key_for
        self._session = session
        self._headers = {"X-Harbor-Connector-Id": str(uuid.uuid4()), "Authorization": f"Bearer {hub_api_key()}"}
        self.ready = asyncio.Event()

    async def run(self) -> None:
        """Run until cancelled. Reconnects after a drop; raises if the first connect fails."""
        connected_before = False
        conflicts = 0
        while True:
            try:
                async with self._session.ws_connect(
                    self.url, headers=self._headers, max_msg_size=_MAX_MESSAGE_BYTES, heartbeat=30, timeout=30
                ) as socket:
                    connected_before = True
                    conflicts = 0
                    self.ready.set()
                    try:
                        await self._serve(socket)
                    finally:
                        self.ready.clear()
                    if socket.close_code in {1002, 1003, 1007, 1008, 1009}:
                        raise HubError(f"Harbor relay closed the connection with protocol error {socket.close_code}")
            except aiohttp.WSServerHandshakeError as exc:
                # After a drop, a relay that has not noticed the old socket answers 409.
                if not connected_before or exc.status != 409 or conflicts == len(_CONFLICT_RETRY_DELAYS):
                    raise HubError(f"Harbor relay refused the connection (HTTP {exc.status})") from exc
                await asyncio.sleep(_CONFLICT_RETRY_DELAYS[conflicts])
                conflicts += 1
                continue
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if not connected_before:
                    raise
                logger.warning("Harbor relay connection dropped; reconnecting", exc_info=True)
            await asyncio.sleep(1)

    async def _serve(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        send_lock = asyncio.Lock()
        tasks: dict[str, asyncio.Task] = {}
        try:
            async for message in socket:
                if message.type != aiohttp.WSMsgType.TEXT:
                    if message.type not in {
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    }:
                        await socket.close(code=1003, message=b"expected_text")
                    return
                try:
                    envelope = json.loads(message.data)
                    kind, request_id = envelope["type"], str(envelope["request_id"])
                except (ValueError, KeyError, TypeError):
                    await socket.close(code=1008, message=b"invalid_message")
                    return
                if kind == "cancel":
                    if (task := tasks.get(request_id)) is not None:
                        task.cancel()
                    continue
                if kind != "request" or request_id in tasks:
                    await socket.close(code=1008, message=b"invalid_message")
                    return
                task = asyncio.create_task(self._forward(socket, send_lock, envelope))
                tasks[request_id] = task
                task.add_done_callback(lambda _, key=request_id: tasks.pop(key, None))
        finally:
            for task in list(tasks.values()):
                task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)

    async def _forward(self, socket: aiohttp.ClientWebSocketResponse, lock: asyncio.Lock, envelope: dict) -> None:
        request_id = str(envelope["request_id"])

        async def send(**message: Any) -> None:
            async with lock:
                await socket.send_str(json.dumps(dict(request_id=request_id, **message)))

        async def send_body(data: bytes) -> None:
            for offset in range(0, len(data), _CHUNK_BYTES):
                chunk = base64.b64encode(data[offset : offset + _CHUNK_BYTES]).decode("ascii")
                await send(type="response_chunk", body_b64=chunk)

        try:
            target = relative_target(str(envelope["target"]))
            body = base64.b64decode(envelope.get("body_b64") or "", validate=True)
            method = str(envelope["method"]).upper()
            rollout_id = str(envelope["rollout_id"])
            key = self._key_for(rollout_id)
            if key is None:
                await send(type="error", code="unknown_rollout", message="This trainer is not running that rollout.")
                return
            headers = dict(_forwarded(envelope.get("headers") or []))
            headers["Authorization"] = f"Bearer {key}"
            pending = asyncio.ensure_future(
                self._session.request(
                    method,
                    f"{self._proxy_url}/r/{rollout_id}{target}",
                    data=body,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=None, sock_read=_IDLE_TIMEOUT_S),
                )
            )
            started = False
            try:
                # The proxy answers only when generation is done; keep a streaming agent's connection alive meanwhile.
                while _wants_sse(method, target, body) and not pending.done():
                    done, _ = await asyncio.wait({pending}, timeout=_HEARTBEAT_S)
                    if done:
                        break
                    if not started:
                        await send(
                            type="response_start",
                            status=200,
                            headers=[["content-type", "text/event-stream"], ["cache-control", "no-cache"]],
                        )
                        started = True
                    await send_body(b": keep-alive\n\n")
                response = await pending
                try:
                    if not started:
                        await send(
                            type="response_start",
                            status=response.status,
                            headers=[list(h) for h in _forwarded(list(response.headers.items()))],
                        )
                    elif response.status != 200 or response.content_type != "text/event-stream":
                        error = await _error_payload(response)
                        await send_body(f"data: {json.dumps(dict(error=error))}\n\n".encode())
                        await send(type="response_end")
                        return
                    async for data in response.content.iter_chunked(_CHUNK_BYTES):
                        await send_body(data)
                finally:
                    response.release()
            finally:
                if not pending.done():
                    pending.cancel()
            await send(type="response_end")
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Relay request %s failed: %r", request_id, exc)
            code = "upstream_timeout" if isinstance(exc, asyncio.TimeoutError) else "upstream_error"
            try:
                await send(type="error", code=code, message=f"Forwarding failed ({type(exc).__name__}).")
            except (aiohttp.ClientError, ConnectionError, RuntimeError):
                pass
        except (ConnectionError, RuntimeError):
            # The socket closed under us; the relay fails the agent's request itself.
            pass


async def _error_payload(response: aiohttp.ClientResponse) -> dict[str, Any]:
    fallback = dict(type="api_error", message=f"The proxy returned HTTP {response.status}.")
    try:
        error = json.loads(await response.text()).get("error")
    except (ValueError, AttributeError):
        return fallback
    return error if isinstance(error, dict) and isinstance(error.get("message"), str) else fallback


@dataclass
class HubRollout:
    """One Hub rollout: the turns the proxy recorded for it and what Hub's verifier said."""

    episodes: list[Any]
    reward: float | None
    reward_detail: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    links: dict[str, str] = field(default_factory=dict)
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    # Its verifier did score it, but on several counts without saying which is the reward.
    reward_unnamed: bool = False


@dataclass(frozen=True)
class HubGroup:
    """``n`` rollouts of registry task ``task`` (``org/name``), pinned to content hash ``ref`` when given."""

    task: str
    n: int
    ref: str | None = None


@dataclass
class _Group:
    indices: list[int]
    task: str
    ref: str | None
    instance_id: str


class _Slots:
    """Admits whole jobs while their rollouts fit under ``limit``; a job larger than ``limit`` runs alone."""

    def __init__(self, limit: int | None) -> None:
        self._limit = limit
        self._used = 0
        self._changed = asyncio.Condition()

    @contextlib.asynccontextmanager
    async def hold(self, n: int):
        if self._limit is None:
            yield
            return
        async with self._changed:
            await self._changed.wait_for(lambda: self._used == 0 or self._used + n <= self._limit)
            self._used += n
        try:
            yield
        finally:
            async with self._changed:
                self._used -= n
                self._changed.notify_all()


class HubRunner:
    """Runs groups of Hub rollouts through one relay session and grades each group.

    Each group is one Hub job. Rollouts that end before their first model call
    are rerun after ``RERUN_DELAYS``. A rollout Hub did not grade is masked out
    of the loss; so is every rollout of a group with fewer than
    ``MIN_GROUP_FRACTION`` graded.
    """

    def __init__(
        self,
        proxy: Any,
        settings: HubSettings,
        *,
        poll_interval_s: float = 5.0,
        rerun_delays: tuple[float, ...] = RERUN_DELAYS,
        min_group_fraction: float = MIN_GROUP_FRACTION,
        connect_timeout_s: float = 60.0,
    ) -> None:
        self._proxy = proxy
        self._settings = settings
        self._poll_interval_s = poll_interval_s
        self._rerun_delays = tuple(rerun_delays)
        self._min_group_fraction = min_group_fraction
        self._connect_timeout_s = connect_timeout_s
        # The trainer's loop blocks during training steps, so the relay socket lives on its own loop.
        self._loop = _LoopThread(max_workers=4)
        self._http: aiohttp.ClientSession | None = None
        self._hub: HarborHub | None = None
        self._session_id: str | None = None
        self._connector: asyncio.Task | None = None
        self._keys: dict[str, str] = {}
        self._finished: set[str] = set()
        self._active_jobs: set[str] = set()
        self._slots = _Slots(settings.max_concurrent_rollouts)

    def start(self) -> None:
        """Connect to Hub's relay. Call before the first step so a refused key fails early."""
        self._loop.submit(self._start()).result(timeout=self._connect_timeout_s + 180)

    async def _start(self) -> None:
        self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120))
        self._hub = HarborHub(self._http, self._settings.hub_url)
        await self._hub.use_organization(self._settings.organization)
        await self._connect()

    async def _connect(self) -> None:
        session_id = f"arctic-{uuid.uuid4().hex}"
        relay_url = await self._hub.create_session(session_id)
        connector = RelayConnector(
            relay_url, session_id=session_id, proxy_url=self._proxy.base_url, key_for=self._key_for, session=self._http
        )
        running = asyncio.create_task(connector.run())
        ready = asyncio.create_task(connector.ready.wait())
        done, _ = await asyncio.wait(
            {running, ready}, timeout=self._connect_timeout_s, return_when=asyncio.FIRST_COMPLETED
        )
        ready.cancel()
        if running in done:
            raise HubError(f"Harbor relay connector stopped while connecting: {running.exception()!r}")
        if ready not in done:
            running.cancel()
            raise HubError(f"Harbor relay connector did not connect within {self._connect_timeout_s:.0f}s")
        self._session_id, self._connector = session_id, running
        logger.info("Harbor Hub relay session %s connected", session_id)

    def _key_for(self, rollout_id: str) -> str | None:
        if rollout_id in self._finished:
            return None
        if rollout_id not in self._keys:
            self._keys[rollout_id] = self._proxy.issue(rollout_id)
        return self._keys[rollout_id]

    def _take(self, row: dict[str, Any], job_id: str) -> HubRollout:
        """Collect a finished Hub rollout and forget its proxy session."""
        rollout_id = str(row["id"])
        self._finished.add(rollout_id)
        self._keys.pop(rollout_id, None)
        episodes = self._proxy.episodes(rollout_id)
        seen = dict(messages=self._proxy.messages(rollout_id), tools=self._proxy.tools(rollout_id))
        self._proxy.drop(rollout_id)
        links = dict(hub_job_id=job_id, hub_rollout_id=rollout_id, hub_url=job_url(job_id))
        rewards = {k: float(v) for k, v in (row.get("rewards") or {}).items() if isinstance(v, (int, float))}
        reward = trial_reward(rewards)
        if row.get("state") == "finished" and reward is not None:
            return HubRollout(episodes, reward, rewards, links=links, **seen)
        unnamed = len(rewards) > 1 and "reward" not in rewards
        if unnamed:
            cause = f"its verifier reported {', '.join(sorted(rewards))} and none is named reward"
        else:
            cause = str(row.get("error_type") or row.get("state"))
        error = f"Hub rollout {rollout_id} ended without a reward ({cause}). See {links['hub_url']}"
        return HubRollout(episodes, None, error=error, links=links, reward_unnamed=unnamed, **seen)

    async def _run_job(self, group: HubGroup, n: int, name: str) -> list[HubRollout]:
        if self._connector is None or self._connector.done():
            if self._connector is not None:
                logger.warning(
                    "Harbor relay connector stopped (%r); opening a new session", self._connector.exception()
                )
            await self._connect()
        config = dict(job_config(self._settings, group.task, n, group.ref), job_name=name)
        job_id = str((await self._hub.submit(config, session_id=self._session_id))["job_id"])
        logger.info("Harbor Hub job %s: %d rollouts of %s (%s)", job_id, n, group.task, job_url(job_id))
        self._active_jobs.add(job_id)
        try:
            while await self._hub.job_state(job_id) not in TERMINAL_STATES:
                if self._connector.done():
                    raise HubError(f"Harbor relay connector stopped during job {job_id}")
                await asyncio.sleep(self._poll_interval_s)
        except BaseException:
            try:
                await self._hub.cancel(job_id)
                for row in await self._hub.rollouts(job_id):
                    self._take(row, job_id)
            except Exception:
                logger.exception("Couldn't cancel Harbor Hub job %s (%s)", job_id, job_url(job_id))
            raise
        finally:
            self._active_jobs.discard(job_id)
        return [self._take(row, job_id) for row in await self._hub.rollouts(job_id)]

    async def _run_group(self, group: HubGroup, name: str) -> list[HubRollout]:
        n = group.n
        rollouts: list[HubRollout] = []
        delays = iter(self._rerun_delays)
        last_error = "no rollout ran"
        while True:
            try:
                async with self._slots.hold(n - len(rollouts)):
                    finished = await self._run_job(group, n - len(rollouts), name)
            except HubError as exc:
                if exc.refused:
                    raise
                finished, last_error = [], traceback.format_exc()
            for rollout in finished:
                # A rollout the policy never acted in is rerun; dropping it would favor the ones that went well.
                if rollout.episodes:
                    rollouts.append(rollout)
                else:
                    last_error = rollout.error or f"Hub rollout {rollout.links['hub_rollout_id']} made no model call"
            pending = n - len(rollouts)
            delay = next(delays, None)
            if pending == 0 or delay is None:
                break
            logger.warning("%s: %d rollouts made no model call; rerunning in %ss", group.task, pending, delay)
            await asyncio.sleep(delay)
        rollouts.extend(HubRollout([], None, error=last_error) for _ in range(n - len(rollouts)))
        return rollouts

    def submit(self, groups: list[HubGroup], name: str) -> concurrent.futures.Future:
        """Run ``groups`` as Hub jobs named after ``name``.

        The future holds ``(rollout, grade)`` for each rollout of each group, in
        order. It raises ``HubError`` if Hub graded no rollout at all.
        """
        return self._loop.submit(self._run_groups(groups, name))

    async def _run_groups(self, groups: list[HubGroup], name: str) -> list[list[tuple[HubRollout, Grade]]]:
        results = await asyncio.gather(
            *(self._run_group(g, f"{name}-{g.task.rsplit('/', 1)[-1]}"[:120]) for g in groups),
            return_exceptions=True,
        )
        graded: list[list[tuple[HubRollout, Grade]]] = []
        for group, result in zip(groups, results):
            if isinstance(result, BaseException):
                error = str(result) if isinstance(result, HubError) else "".join(traceback.format_exception(result))
                result = [HubRollout([], None, error=error) for _ in range(group.n)]
            graded.append(list(zip(result, self._grade_group(result))))
        rollouts = [rollout for group in graded for rollout, _ in group]
        if all(rollout.reward is None for rollout in rollouts):
            first = next(rollout.error for rollout in rollouts if rollout.error)
            # Running the tasks again can't change what their verifiers report.
            kind = RewardNameError if any(rollout.reward_unnamed for rollout in rollouts) else HubError
            raise kind(f"Harbor Hub graded no rollout of {name}:\n{first}")
        return graded

    def _grade_group(self, rollouts: list[HubRollout]) -> list[Grade]:
        graded = [r.reward for r in rollouts if r.reward is not None]
        viable = len(graded) >= math.ceil(self._min_group_fraction * len(rollouts))
        # A masked rollout carries the group's mean reward, so it doesn't move GRPO's baseline.
        baseline = sum(graded) / len(graded) if graded else 0.0
        grades = []
        for rollout in rollouts:
            if viable and rollout.reward is not None:
                grades.append(Grade(rollout.reward, dict(rollout.reward_detail), exhausted=False))
            else:
                grades.append(Grade(baseline, dict(reward=baseline), exhausted=True))
        return grades

    def close(self, timeout_s: float = CLOSE_TIMEOUT_S) -> None:
        """Cancel this run's unfinished Hub jobs, leave the relay, and stop the loop."""
        try:
            self._loop.submit(self._shutdown()).result(timeout=timeout_s)
        except Exception:
            logger.warning("Harbor Hub shutdown did not finish cleanly", exc_info=True)
        finally:
            self._loop.close(timeout_s)

    async def _shutdown(self) -> None:
        if self._hub is not None:
            # All at once: a stopped run may be killed seconds into shutdown, and any job left keeps billing.
            jobs = list(self._active_jobs)
            results = await asyncio.gather(*(self._hub.cancel(job_id) for job_id in jobs), return_exceptions=True)
            for job_id, result in zip(jobs, results):
                if isinstance(result, Exception):
                    logger.warning("Couldn't cancel Harbor Hub job %s (%s): %r", job_id, job_url(job_id), result)
        if self._connector is not None:
            self._connector.cancel()
            await asyncio.gather(self._connector, return_exceptions=True)
        if self._http is not None:
            await self._http.close()


def save_rollout(directory: Path, stem: str, instance_id: str, rollout: HubRollout, grade: Grade) -> None:
    """Write ``stem.json`` with the rollout's messages, reward, and Hub links, or ``stem.error`` if it failed."""
    directory.mkdir(parents=True, exist_ok=True)
    if rollout.error:
        (directory / f"{stem}.error").write_text(rollout.error, encoding="utf-8")
        return
    if rollout.reward is not None:
        # What Hub scored, rather than the group mean a masked rollout carries.
        grade = Grade(rollout.reward, dict(rollout.reward_detail), grade.exhausted)
    payload = trajectory_payload(
        instance_id, grade, dict(rollout.links, messages=rollout.messages, tools=rollout.tools)
    )
    (directory / f"{stem}.json").write_text(json.dumps(payload, default=str), encoding="utf-8")


class HarborHubGenerator(HubRunner):
    """SkyRL ``GeneratorInterface`` that runs each prompt group as one Harbor Hub job.

    Rows name their task in ``harbor_hub_task`` (``org/name``) and may pin its
    content hash in ``harbor_hub_ref``. Keyword arguments other than
    ``step_wise`` go to :class:`HubRunner`.
    """

    def __init__(
        self, tokenizer: Any, proxy: Any, traj_dir: str, settings: HubSettings, *, step_wise: bool = False, **kwargs
    ) -> None:
        super().__init__(proxy, settings, **kwargs)
        self._tokenizer = tokenizer
        self._traj_dir = traj_dir
        self._step_wise = step_wise

    async def generate(self, input_batch: dict) -> dict:
        from skyrl.train.generators.utils import get_rollout_metrics

        metadata = input_batch["batch_metadata"]
        phase = getattr(metadata.training_phase, "value", str(metadata.training_phase))
        trajectory_ids = input_batch["trajectory_ids"]
        groups = _groups(input_batch["env_extras"], trajectory_ids)
        results = await asyncio.wrap_future(
            self.submit(
                [HubGroup(g.task, len(g.indices), g.ref) for g in groups], f"arctic-{phase}-step{metadata.global_step}"
            )
        )
        per_trajectory: list[Any] = [None] * len(trajectory_ids)
        for group, result in zip(groups, results):
            for index, graded in zip(group.indices, result):
                per_trajectory[index] = graded

        rows, row_ids, is_last_step = [], [], []
        for trajectory, env_extra, (rollout, grade) in zip(trajectory_ids, input_batch["env_extras"], per_trajectory):
            rollout_rows = rows_for_rollout(rollout.episodes, grade, self._tokenizer, self._step_wise)
            for index, row in enumerate(rollout_rows):
                row["reward"] = grade.reward
                rows.append(row)
                row_ids.append(trajectory)
                is_last_step.append(index == len(rollout_rows) - 1)
            if self._traj_dir:
                # A task listed more than once can land twice in one step; SkyRL's row id keeps their files apart.
                instance_id = str(env_extra.get("instance_id", "unknown"))
                stem = f"{instance_id}_{trajectory.instance_id}_{trajectory.repetition_id}"
                save_rollout(
                    Path(self._traj_dir) / f"step_{metadata.global_step}" / phase, stem, instance_id, rollout, grade
                )
        if not self._step_wise and len(rows) != len(trajectory_ids):
            raise RuntimeError(
                "a rollout produced more than one context, and generator.step_wise_trajectories is false"
            )

        rewards = [r.reward for r, _ in per_trajectory if r.reward is not None]
        metrics = get_rollout_metrics(
            [row["response_ids"] for row in rows],
            [row["reward"] for row in rows],
            loss_masks=[row["loss_mask"] for row in rows],
        )
        metrics.update(_detail_means([r.reward_detail for r, _ in per_trajectory if r.reward is not None]))
        metrics["harbor_hub/pass_rate"] = sum(rewards) / len(rewards)
        metrics["harbor_hub/graded_fraction"] = len(rewards) / len(trajectory_ids)
        return dict(
            trajectory_ids=row_ids if self._step_wise else trajectory_ids,
            prompt_token_ids=[row["prompt_token_ids"] for row in rows],
            response_ids=[row["response_ids"] for row in rows],
            rewards=[row["reward"] for row in rows],
            loss_masks=[row["loss_mask"] for row in rows],
            stop_reasons=[row["stop_reason"] for row in rows],
            rollout_metrics=metrics,
            rollout_logprobs=None,
            is_last_step=is_last_step if self._step_wise else None,
        )


def _groups(env_extras: list[dict], trajectory_ids: list[Any]) -> list[_Group]:
    """SkyRL's samples of one prompt share an instance id and arrive together."""
    groups: list[_Group] = []
    for index, (env_extra, trajectory) in enumerate(zip(env_extras, trajectory_ids)):
        if groups and groups[-1].instance_id == trajectory.instance_id:
            groups[-1].indices.append(index)
            continue
        task = env_extra.get("harbor_hub_task")
        if not task:
            raise HubError("HARBOR_ENV=hub needs a 'harbor_hub_task' column. Rebuild the data with prepare_data.py.")
        groups.append(_Group([index], str(task), env_extra.get("harbor_hub_ref") or None, str(trajectory.instance_id)))
    return groups
