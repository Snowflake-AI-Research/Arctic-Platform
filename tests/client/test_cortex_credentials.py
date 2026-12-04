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
"""Auth headers come from a credential provider on every request, for both Cortex clients."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import logging
import pickle
import sys
import threading
import types
from types import SimpleNamespace
from typing import Any

import aiohttp
import httpx
import pytest
from aiohttp import web
from pydantic import BaseModel

from arctic_platform.client.config import CortexConfig
from arctic_platform.client.credentials import EXPIRY_CHECK_MAX_BYTES
from arctic_platform.client.credentials import CortexTrainingProvider
from arctic_platform.client.credentials import CredentialProvider
from arctic_platform.client.credentials import CredentialRefreshError
from arctic_platform.client.credentials import NoAuthProvider
from arctic_platform.client.credentials import StaticPatProvider
from arctic_platform.client.credentials import env_for_child
from arctic_platform.client.credentials import is_auth_expired
from arctic_platform.client.credentials import json_body
from arctic_platform.client.credentials import provider_for
from arctic_platform.client.credentials import references_env_var
from arctic_platform.client.transports import cortex as cortex_transport
from arctic_platform.client.transports.cortex import _NO_REPLAY
from arctic_platform.client.transports.cortex import CortexTransport

PAT = "synthetic-not-a-credential"
PAT_HEADERS = {
    "Authorization": f"Bearer {PAT}",
    "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
}


class RotatingProvider:
    """Hands out a new token on every `headers()` call."""

    can_refresh = False

    def __init__(self) -> None:
        self.calls = 0

    def headers(self) -> dict[str, str]:
        self.calls += 1
        return {"Authorization": f'Snowflake Token="token-{self.calls}"'}

    def refresh(self, sent_headers):
        raise CredentialRefreshError("not used")


# ─── providers ──────────────────────────────────────────────────────────────


def test_static_pat_provider_sends_todays_headers():
    assert StaticPatProvider(PAT).headers() == PAT_HEADERS


def test_base_url_sends_no_headers():
    provider = provider_for("http://gs.test", PAT)
    assert isinstance(provider, NoAuthProvider)
    assert provider.headers() == {}


def test_providers_satisfy_the_protocol():
    assert isinstance(StaticPatProvider(PAT), CredentialProvider)
    assert isinstance(NoAuthProvider(), CredentialProvider)
    assert isinstance(RotatingProvider(), CredentialProvider)


@pytest.mark.parametrize("provider", [StaticPatProvider(PAT), NoAuthProvider()])
def test_static_providers_cannot_refresh(provider):
    with pytest.raises(CredentialRefreshError):
        provider.refresh(provider.headers())


def test_an_empty_pat_is_refused():
    with pytest.raises(ValueError, match="no PAT"):
        StaticPatProvider("")


def test_the_pat_is_not_in_repr_or_logs(caplog):
    provider = StaticPatProvider(PAT)
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("test").info("provider %r", provider)
    assert PAT not in repr(provider) and PAT not in str(provider)
    assert PAT not in caplog.text


# ─── CortexTransport ────────────────────────────────────────────────────────


@pytest.fixture
def server():
    """A local server on its own loop that records each request's Authorization header."""
    seen: list[dict[str, str]] = []

    async def handle(request: web.Request) -> web.Response:
        seen.append(
            {k: v for k, v in request.headers.items() if k.lower().startswith(("authorization", "x-snowflake"))}
        )
        return web.json_response({"ok": True})

    transport = CortexTransport(CortexConfig(host="account.invalid", pat=PAT, database="db", schema="schema"))
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)

    async def start() -> int:
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return site._server.sockets[0].getsockname()[1]

    port = transport._on_loop(start()).result(10)
    yield transport, f"http://127.0.0.1:{port}", seen
    transport._on_loop(transport._close_session()).result(10)
    transport._on_loop(runner.cleanup()).result(10)


def _get(transport: CortexTransport, url: str, **kwargs) -> dict:
    return transport._on_loop(transport._send("GET", url, **kwargs)).result(10)


def test_the_session_holds_no_auth_headers(server):
    transport, url, _ = server
    _get(transport, url)
    assert "Authorization" not in transport._session.headers


def test_each_request_sends_the_pat_headers(server):
    transport, url, seen = server
    _get(transport, url)
    _get(transport, url)
    assert seen == [PAT_HEADERS, PAT_HEADERS]


def test_a_changed_provider_is_picked_up_on_the_next_request(server):
    transport, url, seen = server
    transport._credentials = RotatingProvider()
    _get(transport, url)
    _get(transport, url)
    assert [s["Authorization"] for s in seen] == ['Snowflake Token="token-1"', 'Snowflake Token="token-2"']


def test_request_headers_are_kept_next_to_the_auth_headers(server):
    transport, url, seen = server
    assert _get(transport, url, headers={"Content-Type": "application/octet-stream"}) == {"ok": True}
    assert seen == [PAT_HEADERS]


def test_a_mock_base_url_sends_no_auth():
    transport = CortexTransport(CortexConfig(base_url="http://gs.test", pat=PAT))
    assert transport._auth_headers() == {}


def test_pickling_carries_no_extra_credentials():
    transport = CortexTransport(CortexConfig(host="account.invalid", pat=PAT, database="db", schema="schema"))
    transport._auth_headers()  # builds the provider
    state = transport.__getstate__()
    assert "_credentials" not in state
    restored = pickle.loads(pickle.dumps(transport))
    assert restored._auth_headers() == PAT_HEADERS


def test_a_transport_built_without_init_still_finds_its_credentials():
    transport = object.__new__(CortexTransport)
    transport.config = CortexConfig(host="account.invalid", pat=PAT, database="db", schema="schema")
    assert transport._auth_headers() == PAT_HEADERS


# ─── prime-rl CortexJobs ────────────────────────────────────────────────────


@pytest.fixture
def jobs_module(monkeypatch):
    """`arctic_platform.integrations.prime_rl.jobs`, imported with stand-ins for prime-rl itself."""

    class Base(BaseModel):
        model_config = {"extra": "allow"}

    stand_ins = {
        "prime_rl": {},
        "prime_rl.configs": {},
        "prime_rl.utils": {},
        "prime_rl.configs.rl": {"RLConfig": Base},
        "prime_rl.configs.trainer": {
            name: type(name, (Base,), {})
            for name in (
                "AdamWConfig",
                "CISPOLossConfig",
                "ConstantSchedulerConfig",
                "IPOLossConfig",
                "TrainerConfig",
            )
        },
        "prime_rl.utils.config": {"BaseConfig": Base},
        "prime_rl.utils.logger": {"get_logger": lambda: logging.getLogger("prime_rl")},
        "renderers": {"RendererConfig": Base},
    }
    if importlib.util.find_spec("prime_rl") is None:
        for name, attrs in stand_ins.items():
            module = types.ModuleType(name)
            module.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, module)
    for name in [n for n in sys.modules if n.startswith("arctic_platform.integrations.prime_rl")]:
        monkeypatch.delitem(sys.modules, name)
    return importlib.import_module("arctic_platform.integrations.prime_rl.jobs")


def _jobs(module, monkeypatch, handler):
    monkeypatch.setenv("ARCTIC_CORTEX_PAT", PAT)
    connection = SimpleNamespace(
        pat_env_var="ARCTIC_CORTEX_PAT",
        host="account.invalid",
        database="db",
        schema_name="schema",
        endpoint="cortex-training",
    )
    jobs = module.CortexJobs(connection, request_timeout=5)
    assert "authorization" not in {k.lower() for k in jobs.client.headers}
    jobs.client = httpx.Client(transport=httpx.MockTransport(handler), timeout=5)
    return jobs


def test_cortex_jobs_sends_the_pat_headers_on_each_request(jobs_module, monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        assert request.headers["X-Snowflake-Authorization-Token-Type"] == "PROGRAMMATIC_ACCESS_TOKEN"
        return httpx.Response(200, json={"status": "RUNNING"})

    jobs = _jobs(jobs_module, monkeypatch, handler)
    jobs.get("job-1")
    jobs.get("job-1")
    assert seen == [f"Bearer {PAT}", f"Bearer {PAT}"]


def test_cortex_jobs_picks_up_a_changed_provider(jobs_module, monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={})

    jobs = _jobs(jobs_module, monkeypatch, handler)
    jobs.credentials = RotatingProvider()
    jobs.get("job-1")
    jobs.get("job-1")
    assert seen == ['Snowflake Token="token-1"', 'Snowflake Token="token-2"']


def test_cortex_jobs_still_requires_the_pat(jobs_module, monkeypatch):
    monkeypatch.delenv("ARCTIC_CORTEX_PAT", raising=False)
    connection = SimpleNamespace(pat_env_var="ARCTIC_CORTEX_PAT")
    with pytest.raises(ValueError, match=r"programmatic access token in \$ARCTIC_CORTEX_PAT"):
        jobs_module.CortexJobs(connection, request_timeout=5)


# ─── correctness harness ───────────────────────────────────────────────────


def test_the_native_gateway_path_sends_auth_on_a_session_send_created(server):
    from arctic_platform.correctness.harness.cortex import CorrectnessCortexTransport

    transport, url, seen = server
    transport.__class__ = CorrectnessCortexTransport  # same state; adds `_native_http`
    transport._credentials = RotatingProvider()
    _get(transport, url)  # `_send` creates the shared session, without auth headers
    transport._on_loop(transport._native_http("GET", url)).result(10)
    assert [s["Authorization"] for s in seen] == ['Snowflake Token="token-1"', 'Snowflake Token="token-2"']


# ─── refresh once and retry (2b) ────────────────────────────────────────────


class RefreshingProvider:
    """Rotates its token on refresh, once per rotation however many callers saw it expire."""

    can_refresh = True

    def __init__(self) -> None:
        self.token = 1
        self.refreshed_with: list[dict[str, str]] = []
        self.sign_ins = 0
        self._lock = threading.Lock()

    def headers(self) -> dict[str, str]:
        return {"Authorization": f'Snowflake Token="token-{self.token}"'}

    def refresh(self, sent_headers):
        with self._lock:
            self.refreshed_with.append(dict(sent_headers))
            if dict(sent_headers) == self.headers():  # nobody refreshed since this was sent
                self.token += 1
                self.sign_ins += 1
            return self.headers()


class CannotRefresh(RefreshingProvider):
    def refresh(self, sent_headers):
        self.refreshed_with.append(dict(sent_headers))
        raise CredentialRefreshError("no")


EXPIRED_BODY = {"code": "390112", "message": "Your session has expired. Please login again."}


@pytest.fixture
def scripted():
    """A local server answering from a script: the next `(status, body)` per request, else 200."""
    script: list[tuple[int, Any]] = []
    seen: list[str] = []

    async def handle(request: web.Request) -> web.Response:
        seen.append(request.headers.get("Authorization", ""))
        status, body = script.pop(0) if script else (200, {"ok": True})
        if isinstance(body, bytes):
            return web.Response(status=status, body=body, content_type="application/octet-stream")
        return web.json_response(body, status=status)

    transport = CortexTransport(CortexConfig(host="account.invalid", pat=PAT, database="db", schema="schema"))
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)

    async def start() -> int:
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return site._server.sockets[0].getsockname()[1]

    port = transport._on_loop(start()).result(10)
    yield transport, f"http://127.0.0.1:{port}", script, seen
    transport._on_loop(transport._close_session()).result(10)
    transport._on_loop(runner.cleanup()).result(10)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, {}),  # a bare 401
        (401, EXPIRED_BODY),
        (200, {"error_code": "390114"}),  # expiry can come in a 200's body
        (403, {"message": json.dumps({"code": "390111"})}),  # service-wrapped
    ],
)
def test_is_auth_expired(status, body):
    assert is_auth_expired(status, body)


@pytest.mark.parametrize(
    ("status", "body"),
    [(401, {"code": "390144", "message": "JWT token is invalid."}), (403, {}), (200, {"ok": True}), (500, None)],
)
def test_is_not_auth_expired(status, body):
    assert not is_auth_expired(status, body)


def test_json_body_skips_non_json():
    assert json_body("application/octet-stream", b'{"code": "390112"}') is None
    assert json_body("application/json", b"not json") is None
    assert json_body("application/json; charset=utf-8", b'{"code": "390112"}') == {"code": "390112"}


@pytest.mark.parametrize(("status", "body"), [(401, {}), (401, EXPIRED_BODY), (200, EXPIRED_BODY)])
def test_an_expired_answer_refreshes_once_and_retries(scripted, status, body):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    script.append((status, body))
    assert _get(transport, url) == {"ok": True}
    assert seen == ['Snowflake Token="token-1"', 'Snowflake Token="token-2"']
    assert provider.refreshed_with == [{"Authorization": 'Snowflake Token="token-1"'}]


def test_expired_twice_is_not_retried_again(scripted):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    script.extend([(401, EXPIRED_BODY), (401, EXPIRED_BODY)])
    with pytest.raises(aiohttp.ClientResponseError) as raised:
        _get(transport, url)
    assert raised.value.status == 401
    assert len(seen) == 2 and provider.sign_ins == 1


def test_a_401_with_another_code_is_not_refreshed(scripted):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    script.append((401, {"code": "390144", "message": "JWT token is invalid."}))
    with pytest.raises(aiohttp.ClientResponseError) as raised:
        _get(transport, url)
    assert raised.value.status == 401 and raised.value.error_code == "390144"
    assert len(seen) == 1 and provider.refreshed_with == []


def test_a_provider_that_cannot_refresh_raises_the_original_error(scripted):
    transport, url, script, seen = scripted
    transport._credentials = provider = CannotRefresh()
    script.append((401, EXPIRED_BODY))
    with pytest.raises(aiohttp.ClientResponseError) as raised:
        _get(transport, url)
    assert raised.value.status == 401 and raised.value.error_code == "390112"
    assert "Your session has expired" in str(raised.value)
    assert provider.refreshed_with == [{"Authorization": 'Snowflake Token="token-1"'}]
    assert len(seen) == 1  # not sent again


def test_a_rejected_pat_fails_as_today(scripted):
    transport, url, script, seen = scripted  # StaticPatProvider from the config
    script.append((401, {}))
    with pytest.raises(aiohttp.ClientResponseError) as raised:
        _get(transport, url)
    assert raised.value.status == 401 and seen == [f"Bearer {PAT}"]


def test_an_octet_stream_body_is_never_read_as_expiry(scripted):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    script.append((500, b'{"code": "390112"}'))
    with pytest.raises(aiohttp.ClientResponseError):
        transport._on_loop(transport._send("GET", url, policy=_NO_REPLAY)).result(10)
    assert provider.refreshed_with == []


def test_concurrent_expired_requests_pass_the_headers_they_sent(scripted):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    script.extend([(401, EXPIRED_BODY)] * 5)

    async def all_at_once():
        return await asyncio.gather(*(transport._send("GET", url) for _ in range(5)))

    assert transport._on_loop(all_at_once()).result(10) == [{"ok": True}] * 5
    assert provider.refreshed_with == [{"Authorization": 'Snowflake Token="token-1"'}] * 5
    assert provider.sign_ins == 1
    assert seen.count('Snowflake Token="token-2"') == 5


def test_cortex_jobs_refreshes_once_and_retries(jobs_module, monkeypatch):
    answers = [httpx.Response(401, json=EXPIRED_BODY)]
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return answers.pop(0) if answers else httpx.Response(200, json={"status": "RUNNING"})

    jobs = _jobs(jobs_module, monkeypatch, handler)
    jobs.credentials = provider = RefreshingProvider()
    assert jobs.get("job-1") == {"status": "RUNNING"}
    assert seen == ['Snowflake Token="token-1"', 'Snowflake Token="token-2"']
    assert provider.sign_ins == 1


@pytest.mark.parametrize(
    ("provider_cls", "body", "sent"),
    [
        (CannotRefresh, EXPIRED_BODY, 1),  # can't refresh: the original 401 stands
        (RefreshingProvider, {"code": "390144"}, 1),  # another code: no refresh
        (RefreshingProvider, EXPIRED_BODY, 2),  # expired again after the refresh: no second one
    ],
)
def test_cortex_jobs_never_loops_and_keeps_the_original_error(jobs_module, monkeypatch, provider_cls, body, sent):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return httpx.Response(401, json=body)

    jobs = _jobs(jobs_module, monkeypatch, handler)
    jobs.credentials = provider_cls()
    with pytest.raises(httpx.HTTPStatusError, match="returned 401"):
        jobs.get("job-1")
    assert len(seen) == sent


def test_static_providers_say_they_cannot_refresh():
    assert StaticPatProvider(PAT).can_refresh is False
    assert NoAuthProvider().can_refresh is False


@pytest.fixture
def expiry_checks(monkeypatch):
    """Counts how often each client reads a response for an expired token."""
    calls = []

    def spy(status, body):
        calls.append(status)
        return is_auth_expired(status, body)

    monkeypatch.setattr(cortex_transport, "is_auth_expired", spy)
    return calls


def test_a_large_success_body_is_not_read_for_expiry(scripted, expiry_checks):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    big = {"code": "390112", "text": "x" * (EXPIRY_CHECK_MAX_BYTES + 1)}
    script.append((200, big))
    assert _get(transport, url) == big
    assert expiry_checks == [] and provider.refreshed_with == [] and len(seen) == 1


def test_an_error_body_of_any_size_is_read_for_expiry(scripted, expiry_checks):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    script.append((401, {**EXPIRED_BODY, "text": "x" * (EXPIRY_CHECK_MAX_BYTES + 1)}))
    assert _get(transport, url) == {"ok": True}
    assert provider.sign_ins == 1


@pytest.mark.parametrize(("status", "body"), [(200, {"ok": True}), (401, EXPIRED_BODY)])
def test_a_pat_provider_never_looks_for_expiry(scripted, expiry_checks, status, body):
    transport, url, script, seen = scripted  # StaticPatProvider from the config
    script.append((status, body))
    if status >= 400:
        with pytest.raises(aiohttp.ClientResponseError):
            _get(transport, url)
    else:
        assert _get(transport, url) == body
    assert expiry_checks == [] and len(seen) == 1


def test_cortex_jobs_skips_the_check_for_a_pat_and_for_large_successes(jobs_module, monkeypatch):
    calls = []
    real = jobs_module.is_auth_expired
    monkeypatch.setattr(
        jobs_module, "is_auth_expired", lambda status, body: calls.append(status) or real(status, body)
    )
    big = {"code": "390112", "text": "x" * (EXPIRY_CHECK_MAX_BYTES + 1)}
    jobs = _jobs(jobs_module, monkeypatch, lambda request: httpx.Response(200, json=big))
    assert jobs.get("job-1") == big  # StaticPatProvider: never checked
    jobs.credentials = RefreshingProvider()
    assert jobs.get("job-1") == big  # can refresh, but the success is too large to read
    assert calls == []


QUOTED = '{"code": "390112", "message": "Your session has expired."}'


@pytest.mark.parametrize(
    "body",
    [
        {"text": f"The API answered {QUOTED} when the token expired."},  # generated text
        {"choices": [{"message": {"content": QUOTED}}]},
        {"data": {"code": "390112"}},  # nested data, not the reply's own code
        {"message": QUOTED},
    ],
)
def test_a_success_that_only_quotes_an_expired_code_is_not_expiry(body):
    assert not is_auth_expired(200, body)


@pytest.mark.parametrize("body", [{"code": "390112"}, {"error_code": "390114"}, {"error": {"code": "390111"}}])
def test_a_success_with_a_top_level_expired_code_is_expiry(body):
    assert is_auth_expired(200, body)


def test_a_service_wrapped_401_is_still_read_deeply():
    assert is_auth_expired(401, {"message": QUOTED})
    assert is_auth_expired(403, {"detail": {"inner": QUOTED}})


def test_a_reply_quoting_the_code_is_returned_without_a_refresh(scripted):
    transport, url, script, seen = scripted
    transport._credentials = provider = RefreshingProvider()
    reply = {"text": f"The API answered {QUOTED}."}
    script.append((200, reply))
    assert _get(transport, url) == reply
    assert provider.refreshed_with == [] and len(seen) == 1


# ─── a Snowflake connection through cortex-training (2c) ────────────────────


class FakeCortexTrainingCredentials:
    """Stands in for `cortex_training.credentials.CredentialProvider`; can't be pickled, like it."""

    made: list["FakeCortexTrainingCredentials"] = []

    def __init__(self, connection, database=None, schema=None) -> None:
        self.connection = connection
        self.base_url = "https://acme-profile.invalid"
        self.database = database or "PROFILE_DB"
        self.schema = schema or "PROFILE_SCHEMA"
        self.token = 1
        self.closed = False
        FakeCortexTrainingCredentials.made.append(self)

    def headers(self):
        return {"Authorization": f'Snowflake Token="session-{self.token}"'}

    def refresh(self, sent):
        if dict(sent) == self.headers():
            self.token += 1
        return self.headers()

    async def aheaders(self):
        return await asyncio.to_thread(self.headers)

    async def arefresh(self, sent):
        return await asyncio.to_thread(self.refresh, sent)

    def close(self):
        self.closed = True

    def __reduce__(self):
        raise TypeError("holds a live session")

    def __repr__(self):
        return "<CredentialProvider kind='session'>"


class FakePatRejectedError(Exception):
    pass


@pytest.fixture
def cortex_training_module(monkeypatch):
    """A fake `cortex_training.credentials`, whether or not cortex-training is installed."""
    FakeCortexTrainingCredentials.made = []
    package = types.ModuleType("cortex_training")
    credentials = types.ModuleType("cortex_training.credentials")
    credentials.credential_provider = lambda connection=None, *, database=None, schema=None: (
        FakeCortexTrainingCredentials(connection, database, schema)
    )
    credentials.PatRejectedError = FakePatRejectedError
    package.credentials = credentials
    monkeypatch.setitem(sys.modules, "cortex_training", package)
    monkeypatch.setitem(sys.modules, "cortex_training.credentials", credentials)
    return credentials


@pytest.fixture
def no_cortex_training(monkeypatch):
    monkeypatch.setitem(sys.modules, "cortex_training", None)
    monkeypatch.setitem(sys.modules, "cortex_training.credentials", None)


def test_a_connection_needs_no_pat_host_database_or_schema(monkeypatch):
    for name in ("ARCTIC_CORTEX_PAT", "ARCTIC_CORTEX_HOST", "ARCTIC_CORTEX_DATABASE", "ARCTIC_CORTEX_SCHEMA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ARCTIC_CORTEX_CONNECTION", "training")
    assert CortexConfig().connection == "training"


def test_a_connection_and_a_base_url_are_refused():
    with pytest.raises(ValueError, match="connection .* or base_url .*, not both"):
        CortexConfig(connection="training", base_url="http://gs.test")


def test_a_blank_connection_is_unset():
    assert CortexConfig(connection=" ", host="account.invalid", pat=PAT, database="db", schema="s").connection is None


def test_a_connection_builds_the_cortex_training_provider(cortex_training_module):
    transport = CortexTransport(CortexConfig(connection="training"))
    assert isinstance(transport.credentials, CortexTrainingProvider)
    assert transport.credentials.can_refresh is True
    made = FakeCortexTrainingCredentials.made
    assert [(m.connection, m.database, m.schema) for m in made] == [("training", "PROFILE_DB", "PROFILE_SCHEMA")]
    assert (
        transport._prefix
        == "https://acme-profile.invalid/api/v2/databases/PROFILE_DB/schemas/PROFILE_SCHEMA/cortex-training"
    )


def test_a_connection_keeps_a_database_and_schema_set_in_the_config(cortex_training_module):
    transport = CortexTransport(CortexConfig(connection="training", database="MY_DB", schema="MY_SCHEMA"))
    made = FakeCortexTrainingCredentials.made[0]
    assert (made.database, made.schema) == ("MY_DB", "MY_SCHEMA")
    assert "/databases/MY_DB/schemas/MY_SCHEMA/" in transport._prefix


def test_a_connection_wins_over_the_pat(cortex_training_module, monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_PAT", PAT)
    transport = CortexTransport(CortexConfig(connection="training"))
    assert transport._auth_headers() == {"Authorization": 'Snowflake Token="session-1"'}


def test_the_pat_path_needs_no_cortex_training(no_cortex_training):
    transport = CortexTransport(CortexConfig(host="account.invalid", pat=PAT, database="db", schema="schema"))
    assert isinstance(transport.credentials, StaticPatProvider)
    assert transport._auth_headers() == PAT_HEADERS


def test_a_connection_without_cortex_training_fails_clearly(no_cortex_training):
    with pytest.raises(ImportError, match=r"pip install 'arctic-platform\[cortex-training\]'"):
        CortexTransport(CortexConfig(connection="training"))


def test_after_a_pickle_the_provider_signs_in_again_from_the_name(cortex_training_module):
    transport = CortexTransport(CortexConfig(connection="training"))
    data = pickle.dumps(transport)
    assert b"session-1" not in data
    restored = pickle.loads(data)
    made = FakeCortexTrainingCredentials.made
    assert len(made) == 2 and made[1].connection == "training"
    assert restored.credentials._provider is made[1]


def test_the_adapter_pickles_by_name(cortex_training_module):
    provider = CortexTrainingProvider("training", database="MY_DB")
    restored = pickle.loads(pickle.dumps(provider))
    assert (restored.connection, restored.database) == ("training", "MY_DB")
    assert len(FakeCortexTrainingCredentials.made) == 2


def test_no_token_in_the_adapter_or_config_repr(cortex_training_module):
    config = CortexConfig(connection="training")
    transport = CortexTransport(config)
    assert "session-1" not in repr(transport.credentials) and "session-1" not in repr(config)


def test_a_rejected_ci_pat_cannot_be_refreshed(cortex_training_module):
    provider = CortexTrainingProvider("training")

    def rejected(sent):
        raise FakePatRejectedError("CI's PAT can't be refreshed")

    provider._provider.refresh = rejected
    with pytest.raises(CredentialRefreshError, match="can't be refreshed"):
        provider.refresh({})


def test_a_connection_refreshes_on_expiry_through_the_async_methods(scripted, cortex_training_module):
    transport, url, script, seen = scripted
    transport._credentials = CortexTrainingProvider("training")
    script.append((401, EXPIRED_BODY))
    assert _get(transport, url) == {"ok": True}
    assert seen == ['Snowflake Token="session-1"', 'Snowflake Token="session-2"']


def test_the_adapter_matches_cortex_trainings_api():
    """What the adapter calls exists in the installed cortex-training (skipped without it)."""
    credentials = pytest.importorskip("cortex_training.credentials")
    assert issubclass(credentials.PatRejectedError, Exception)
    assert {"connection", "database", "schema"} <= set(inspect.signature(credentials.credential_provider).parameters)
    for method in ("headers", "refresh", "aheaders", "arefresh", "close"):
        assert callable(getattr(credentials.CredentialProvider, method))
    assert {"base_url", "database", "schema"} <= set(inspect.signature(credentials.CredentialProvider).parameters)


def test_shutdown_closes_the_connections_session_once(cortex_training_module):
    transport = CortexTransport(CortexConfig(connection="training"))
    session = FakeCortexTrainingCredentials.made[0]
    transport.shutdown()
    assert session.closed is True
    transport.shutdown()  # idempotent: nothing left to close, and no new sign-in
    assert len(FakeCortexTrainingCredentials.made) == 1


def test_shutdown_with_a_pat_has_nothing_to_close():
    transport = CortexTransport(CortexConfig(host="account.invalid", pat=PAT, database="db", schema="schema"))
    transport._auth_headers()
    transport.shutdown()
    transport.shutdown()


# ─── child processes sign in themselves (2d) ────────────────────────────────


def test_a_child_env_drops_the_pat_when_a_connection_is_set():
    env = {"ARCTIC_CORTEX_CONNECTION": "training", "ARCTIC_CORTEX_PAT": PAT, "MY_PAT": PAT, "PATH": "/bin"}
    assert env_for_child(env, "MY_PAT") == {"ARCTIC_CORTEX_CONNECTION": "training", "PATH": "/bin"}


@pytest.mark.parametrize("connection", [None, "", "  "])
def test_a_child_env_keeps_the_pat_without_a_connection(connection):
    env = {"ARCTIC_CORTEX_PAT": PAT, "PATH": "/bin"}
    if connection is not None:
        env["ARCTIC_CORTEX_CONNECTION"] = connection
    assert env_for_child(env) == env


def _connection_config(jobs_module, **fields):
    return jobs_module.CortexConnectionConfig(**{"host": None, "database": None, "schema_name": None, **fields})


def test_prime_rl_takes_a_connection_alone(jobs_module, monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_CONNECTION", "training")
    for name in ("ARCTIC_CORTEX_HOST", "ARCTIC_CORTEX_DATABASE", "ARCTIC_CORTEX_SCHEMA", "ARCTIC_CORTEX_PAT"):
        monkeypatch.delenv(name, raising=False)
    connection = jobs_module.CortexConnectionConfig()
    assert connection.connection == "training" and connection.host is None


def test_prime_rl_still_needs_the_coordinates_without_a_connection(jobs_module, monkeypatch):
    monkeypatch.delenv("ARCTIC_CORTEX_CONNECTION", raising=False)
    with pytest.raises(ValueError, match="Cortex connection is missing"):
        _connection_config(jobs_module)


def test_cortex_jobs_signs_in_with_the_connection_and_refreshes_once(jobs_module, cortex_training_module, monkeypatch):
    monkeypatch.delenv("ARCTIC_CORTEX_PAT", raising=False)
    jobs = jobs_module.CortexJobs(_connection_config(jobs_module, connection="training"), request_timeout=5)
    assert isinstance(jobs.credentials, CortexTrainingProvider)
    assert (
        jobs.prefix
        == "https://acme-profile.invalid/api/v2/databases/PROFILE_DB/schemas/PROFILE_SCHEMA/cortex-training"
    )
    answers = [httpx.Response(401, json=EXPIRED_BODY)]
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return answers.pop(0) if answers else httpx.Response(200, json={"status": "RUNNING"})

    jobs.client = httpx.Client(transport=httpx.MockTransport(handler), timeout=5)
    assert jobs.get("job-1") == {"status": "RUNNING"}
    assert seen == ['Snowflake Token="session-1"', 'Snowflake Token="session-2"']
    assert "session-" not in repr(jobs.credentials)


def test_cortex_jobs_keeps_set_coordinates_with_a_connection(jobs_module, cortex_training_module):
    connection = _connection_config(jobs_module, connection="training", host="other.invalid", database="MY_DB")
    jobs = jobs_module.CortexJobs(connection, request_timeout=5)
    assert jobs.prefix == "https://other.invalid/api/v2/databases/MY_DB/schemas/PROFILE_SCHEMA/cortex-training"


def test_the_worker_gets_the_connection_name_and_no_pat(jobs_module, cortex_training_module, monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_PAT", PAT)
    options = jobs_module.backend_options(_connection_config(jobs_module, connection="training"))
    assert options["connection"] == "training" and "pat" not in options
    backend = CortexConfig(**options)
    assert backend.connection == "training" and backend.pat is None


def test_the_worker_keeps_todays_pat_without_a_connection(jobs_module, monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_PAT", PAT)
    monkeypatch.delenv("ARCTIC_CORTEX_CONNECTION", raising=False)
    connection = _connection_config(jobs_module, host="account.invalid", database="db", schema_name="schema")
    options = jobs_module.backend_options(connection)
    assert options["pat"] == PAT and "connection" not in options
    assert CortexConfig(**options).pat.get_secret_value() == PAT


def test_a_connection_config_holds_no_pat_even_with_one_in_the_env(monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_PAT", PAT)
    config = CortexConfig(connection="training")
    assert config.pat is None
    assert PAT.encode() not in pickle.dumps(config)


def test_a_child_env_drops_the_pat_for_a_configured_connection():
    env = {"ARCTIC_CORTEX_PAT": PAT, "PATH": "/bin"}
    assert env_for_child(env, connection="training") == {"PATH": "/bin"}


JUDGE_ENV = '{"REWARDKIT_JUDGE": "openai/judge", "OPENAI_API_KEY": "${ARCTIC_CORTEX_PAT}"}'


@pytest.mark.parametrize("text", ["${ARCTIC_CORTEX_PAT}", "x $ARCTIC_CORTEX_PAT y", '"$ARCTIC_CORTEX_PAT"'])
def test_references_env_var(text):
    assert references_env_var(text, "ARCTIC_CORTEX_PAT")


@pytest.mark.parametrize("text", ["", "ARCTIC_CORTEX_PAT", "$ARCTIC_CORTEX_PAT_FILE", "${ARCTIC_CORTEX_PATH}"])
def test_does_not_reference_env_var(text):
    assert not references_env_var(text, "ARCTIC_CORTEX_PAT")


def test_the_ray_env_keeps_the_pat_for_a_harbor_judge_that_uses_it(caplog):
    from arctic_platform.integrations._cortex_shared import ray_task_env

    env = {"ARCTIC_CORTEX_CONNECTION": "training", "ARCTIC_CORTEX_PAT": PAT, "HARBOR_VERIFIER_ENV": JUDGE_ENV}
    with caplog.at_level(logging.INFO):
        assert ray_task_env(env) == env
    assert "Keeping ARCTIC_CORTEX_PAT for the LLM judge" in caplog.text and PAT not in caplog.text


def test_the_ray_env_drops_the_pat_with_a_connection_and_no_judge_using_it():
    from arctic_platform.integrations._cortex_shared import ray_task_env

    env = {"ARCTIC_CORTEX_CONNECTION": "training", "ARCTIC_CORTEX_PAT": PAT, "HARBOR_VERIFIER_ENV": '{"A": "b"}'}
    assert ray_task_env(env) == {"ARCTIC_CORTEX_CONNECTION": "training", "HARBOR_VERIFIER_ENV": '{"A": "b"}'}


def test_the_ray_env_is_unchanged_without_a_connection():
    from arctic_platform.integrations._cortex_shared import ray_task_env

    env = {"ARCTIC_CORTEX_PAT": PAT, "HARBOR_VERIFIER_ENV": JUDGE_ENV}
    assert ray_task_env(env) == env


def test_env_for_child_keeps_named_variables():
    env = {"ARCTIC_CORTEX_CONNECTION": "training", "ARCTIC_CORTEX_PAT": PAT, "MY_PAT": PAT}
    assert env_for_child(env, "MY_PAT", keep=("ARCTIC_CORTEX_PAT",)) == {
        "ARCTIC_CORTEX_CONNECTION": "training",
        "ARCTIC_CORTEX_PAT": PAT,
    }


def test_the_adapter_passes_endpoint_jwt_through(cortex_training_module):
    provider = CortexTrainingProvider("training")
    calls = []
    provider._provider.endpoint_jwt = lambda lifetime=3600: calls.append(lifetime) or "jwt"
    assert provider.endpoint_jwt(1800) == "jwt" and calls == [1800]
