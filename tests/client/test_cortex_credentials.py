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

import importlib
import logging
import pickle
import sys
import types
from types import SimpleNamespace

import httpx
import pytest
from aiohttp import web
from pydantic import BaseModel

from arctic_platform.client.config import CortexConfig
from arctic_platform.client.credentials import CredentialProvider
from arctic_platform.client.credentials import CredentialRefreshError
from arctic_platform.client.credentials import NoAuthProvider
from arctic_platform.client.credentials import StaticPatProvider
from arctic_platform.client.credentials import provider_for
from arctic_platform.client.transports.cortex import CortexTransport

PAT = "synthetic-not-a-credential"
PAT_HEADERS = {
    "Authorization": f"Bearer {PAT}",
    "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
}


class RotatingProvider:
    """Hands out a new token on every `headers()` call."""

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
