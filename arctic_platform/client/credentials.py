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

from collections.abc import Mapping
from typing import Protocol
from typing import runtime_checkable

from pydantic import SecretStr

PAT_TOKEN_TYPE = "PROGRAMMATIC_ACCESS_TOKEN"


class CredentialRefreshError(RuntimeError):
    """The provider has no other credential to offer."""


@runtime_checkable
class CredentialProvider(Protocol):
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

    def headers(self) -> dict[str, str]:
        return {}

    def refresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        raise CredentialRefreshError("cortex: base_url sends no credentials, so there is nothing to refresh.")

    def __repr__(self) -> str:
        return "NoAuthProvider()"


class StaticPatProvider:
    """A fixed programmatic access token, sent as today's `Bearer` header."""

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


def provider_for(base_url: str | None, pat: SecretStr | str | None) -> CredentialProvider:
    """The provider today's settings imply: no auth for `base_url`, else the PAT."""
    if base_url is not None:
        return NoAuthProvider()
    if pat is None:
        raise ValueError("cortex: no PAT — set `pat` or ARCTIC_CORTEX_PAT for host auth.")
    return StaticPatProvider(pat)
