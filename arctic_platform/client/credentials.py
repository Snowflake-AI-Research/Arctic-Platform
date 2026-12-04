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
"""Where the Cortex clients get their auth headers.

Both Cortex clients (`CortexTransport` and prime-rl's `CortexJobs`) ask a
provider for the headers on every request instead of fixing them when the HTTP
session is created, so a provider can hand out new headers after a token
rotates. Nothing here imports `cortex_training`.

`headers()` is called on the request path, including on `CortexTransport`'s
event loop, so it must return quickly from what the provider already holds.
`refresh()` may block (a new sign-in), so an async caller runs it in a thread.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Collection
from collections.abc import Iterator
from collections.abc import Mapping
from typing import Any
from typing import Protocol
from typing import runtime_checkable

from pydantic import SecretStr

PAT_TOKEN_TYPE = "PROGRAMMATIC_ACCESS_TOKEN"

# Snowflake's "session or master token expired" codes. Mirrors cortex-training's
# is_auth_expired (snowflakedb/cortex-training#303), so both agree on what expiry is.
SESSION_EXPIRED_CODES = frozenset({"390111", "390112", "390114"})

# Expiry answers are tiny. A larger success body (generate output, events) is never
# read for one, so big replies don't pay a second decode.
EXPIRY_CHECK_MAX_BYTES = 64 * 1024


class CredentialRefreshError(RuntimeError):
    """The provider has no other credential to offer."""


@runtime_checkable
class CredentialProvider(Protocol):
    # False when refresh() can never offer anything new (a fixed PAT, no auth): the
    # clients then skip looking for an expired token, and answer exactly as before.
    can_refresh: bool

    def headers(self) -> dict[str, str]:
        """The auth headers for the next request."""
        ...

    def refresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        """New headers after the server rejected `sent_headers`.

        Returns the current headers without a new sign-in if they already differ
        from `sent_headers` (another caller refreshed first). Raises
        `CredentialRefreshError` when there is nothing else to try.
        """
        ...


class NoAuthProvider:
    """A direct or mock `base_url`: no auth headers."""

    can_refresh = False

    def headers(self) -> dict[str, str]:
        return {}

    def refresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        raise CredentialRefreshError("cortex: base_url sends no credentials, so there is nothing to refresh.")

    def __repr__(self) -> str:
        return "NoAuthProvider()"


class StaticPatProvider:
    """A fixed programmatic access token, sent as today's `Bearer` header."""

    can_refresh = False

    def __init__(self, pat: SecretStr | str) -> None:
        secret = pat if isinstance(pat, SecretStr) else SecretStr(pat)
        if not secret.get_secret_value():
            raise ValueError("cortex: no PAT — set `pat` or ARCTIC_CORTEX_PAT for host auth.")
        self._pat = secret

    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._pat.get_secret_value()}",
            "X-Snowflake-Authorization-Token-Type": PAT_TOKEN_TYPE,
        }

    def refresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        # A PAT doesn't renew: the server's rejection stands, as it does today.
        raise CredentialRefreshError("cortex: a programmatic access token can't be refreshed; generate a new one.")

    def __repr__(self) -> str:
        return "StaticPatProvider(pat=**********)"

    # Pickle only what the caller passes in, never more: the PAT, as a SecretStr.
    def __reduce__(self):
        return (StaticPatProvider, (self._pat,))


class CortexTrainingProvider:
    """Sign-in through cortex-training's provider for a Snowflake connection profile.

    Signs in when built, so build it off any event loop. On the loop, the
    transport uses `aheaders()` and `arefresh()`, which run in a worker thread.
    It can't carry its session to another process: pickling it signs in again
    there, from the connection name.
    """

    can_refresh = True

    def __init__(self, connection: str, *, database: str | None = None, schema: str | None = None) -> None:
        try:
            from cortex_training.credentials import credential_provider
        except ImportError as exc:
            raise ImportError(
                f"cortex: connection={connection!r} signs in through cortex-training, which isn't installed; "
                "pip install 'arctic-platform[cortex-training]'"
            ) from exc
        self.connection = connection
        self._database, self._schema = database, schema
        self._provider = credential_provider(connection, database=database, schema=schema)

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def database(self) -> str:
        return self._provider.database

    @property
    def schema(self) -> str:
        return self._provider.schema

    def headers(self) -> dict[str, str]:
        return self._provider.headers()

    def refresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        from cortex_training.credentials import PatRejectedError

        try:
            return self._provider.refresh(sent_headers)
        except PatRejectedError as exc:  # the CI PAT fallback: nothing to refresh
            raise CredentialRefreshError(str(exc)) from exc

    async def aheaders(self) -> dict[str, str]:
        return await self._provider.aheaders()

    async def arefresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        from cortex_training.credentials import PatRejectedError

        try:
            return await self._provider.arefresh(sent_headers)
        except PatRejectedError as exc:
            raise CredentialRefreshError(str(exc)) from exc

    def endpoint_jwt(self, lifetime: int = 3600) -> str:
        """A short-lived key-pair JWT for a model endpoint (an LLM judge). Raises for
        a profile that doesn't sign in with a key pair."""
        return self._provider.endpoint_jwt(lifetime)

    def close(self) -> None:
        self._provider.close()

    def __repr__(self) -> str:
        return f"CortexTrainingProvider(connection={self.connection!r})"

    def __reduce__(self):
        return (_rebuild_cortex_training_provider, (self.connection, self._database, self._schema))


def _rebuild_cortex_training_provider(connection: str, database: str | None, schema: str | None):
    return CortexTrainingProvider(connection, database=database, schema=schema)


async def provider_headers(provider: CredentialProvider) -> dict[str, str]:
    """`headers()`, through `aheaders()` when the provider has one (it may sign in)."""
    aheaders = getattr(provider, "aheaders", None)
    return await aheaders() if aheaders is not None else provider.headers()


async def provider_refresh(provider: CredentialProvider, sent_headers: Mapping[str, str]) -> dict[str, str]:
    """`refresh()`, kept off the event loop: `arefresh()` when there is one, else a thread."""
    arefresh = getattr(provider, "arefresh", None)
    if arefresh is not None:
        return await arefresh(sent_headers)
    return await asyncio.to_thread(provider.refresh, sent_headers)


def provider_for_config(config: Any) -> CredentialProvider:
    """The provider a `CortexConfig` implies: its connection, else `provider_for`."""
    if config.connection:
        return CortexTrainingProvider(
            config.connection, database=config.database or None, schema=config.schema_ or None
        )
    return provider_for(config.base_url, config.pat)


CONNECTION_ENV = "ARCTIC_CORTEX_CONNECTION"
PAT_ENV = "ARCTIC_CORTEX_PAT"


def references_env_var(text: str, name: str) -> bool:
    """Whether `text` refers to the environment variable `name` (``$NAME`` or ``${NAME}``)."""
    return re.search(rf"\$(\{{{re.escape(name)}\}}|{re.escape(name)}(?![A-Za-z0-9_]))", text) is not None


def env_for_child(
    env: Mapping[str, str], *pat_env_vars: str, connection: str | None = None, keep: Collection[str] = ()
) -> dict[str, str]:
    """`env` for a process this one starts, without a PAT when a connection is set.

    With a connection (`connection`, else ``ARCTIC_CORTEX_CONNECTION`` in `env`),
    the child signs in itself from the connection name (so cortex-training must
    be installed where it runs), and ``ARCTIC_CORTEX_PAT`` plus any
    `pat_env_vars` are left out: a token never travels to another process,
    except the names in `keep`, which the child still needs. Without a
    connection, `env` is passed on as is.
    """
    child = dict(env)
    if (connection or child.get(CONNECTION_ENV) or "").strip():
        for name in {PAT_ENV, *pat_env_vars} - set(keep):
            child.pop(name, None)
    return child


def provider_for(base_url: str | None, pat: SecretStr | str | None) -> CredentialProvider:
    """The provider today's settings imply: no auth for `base_url`, else the PAT."""
    if base_url is not None:
        return NoAuthProvider()
    if pat is None:
        raise ValueError("cortex: no PAT — set `pat` or ARCTIC_CORTEX_PAT for host auth.")
    return StaticPatProvider(pat)


def iter_error_dicts(value: Any, *, depth: int = 0) -> Iterator[dict]:
    """Yield error dicts from direct or GS-wrapped (JSON-in-string) error bodies."""
    if depth > 8:
        return
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from iter_error_dicts(child, depth=depth + 1)
    elif isinstance(value, list):
        for child in value:
            yield from iter_error_dicts(child, depth=depth + 1)
    elif isinstance(value, str):
        decoder = json.JSONDecoder()
        for index, char in enumerate(value):
            if char in "[{":
                try:
                    decoded, _ = decoder.raw_decode(value[index:])
                except ValueError:
                    continue
                yield from iter_error_dicts(decoded, depth=depth + 1)


def worth_checking_for_expiry(provider: CredentialProvider, status: int, size: int) -> bool:
    """Whether to read a response for an expired token: only when `provider` can
    refresh, and for a success only when its body is small."""
    return provider.can_refresh and (status >= 400 or size <= EXPIRY_CHECK_MAX_BYTES)


def _top_level_codes(body: Any) -> list[Any]:
    """``code`` / ``error_code`` of the body itself, and of a top-level ``error`` object."""
    if not isinstance(body, dict):
        return []
    codes = [body.get("code") or body.get("error_code")]
    error = body.get("error")
    if isinstance(error, dict):
        codes.append(error.get("code") or error.get("error_code"))
    return [code for code in codes if code is not None]


def is_auth_expired(status: int, body: Any) -> bool:
    """Whether a response says the sent token expired, so one refresh may help.

    For an error status (400 and up): an expired code (``code`` or ``error_code``,
    also inside a service-wrapped body) anywhere in the JSON body, or a bare 401
    with no error code; a 401 with another code is a real rejection, never a
    refresh. For a success, only a top-level code (or a top-level ``error``
    object's code) counts: a normal reply whose text or data merely quotes an
    expired code must not trigger a refresh and a duplicate request. Mirrors
    cortex-training's rule. ``body`` is the decoded JSON, or None.
    """
    if status < 400:
        return any(str(code) in SESSION_EXPIRED_CODES for code in _top_level_codes(body))
    code_seen = False
    for candidate in iter_error_dicts(body):
        code = candidate.get("code") or candidate.get("error_code")
        if code is None:
            continue
        code_seen = True
        if str(code) in SESSION_EXPIRED_CODES:
            return True
    return status == 401 and not code_seen


def json_body(content_type: str | None, raw: bytes) -> Any:
    """The decoded JSON body, or None for an empty, non-JSON or undecodable one."""
    if not raw.strip() or "json" not in (content_type or "").lower():
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None
