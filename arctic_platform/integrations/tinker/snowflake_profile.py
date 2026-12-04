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
"""Which Snowflake connection profile the Tinker client signs in with.

``ARCTIC_CORTEX_*`` stays the explicit connection. When none of those variables
is set, cortex-training picks the profile, as ``cortex-training login`` and
``CortexTrainingClient.from_configs()`` do (the saved profile, else the Snowflake
default), and the client signs in with it through ``CortexConfig.connection``,
whatever authenticator the profile uses. Nothing here reads a token itself.
"""

from __future__ import annotations

import os

_ENV_KEYS = (
    "ARCTIC_CORTEX_CONNECTION",
    "ARCTIC_CORTEX_HOST",
    "ARCTIC_CORTEX_BASE_URL",
    "ARCTIC_CORTEX_PAT",
    "ARCTIC_CORTEX_DATABASE",
    "ARCTIC_CORTEX_SCHEMA",
)


def env_configured() -> bool:
    """Whether any ``ARCTIC_CORTEX_*`` connection variable is set."""
    return any(os.environ.get(key) for key in _ENV_KEYS)


def profile_name() -> str | None:
    """The profile cortex-training would sign in with, or None when there is none.

    None also when cortex-training isn't installed. A profile that is set up
    wrong (a saved or default name that doesn't exist) raises cortex-training's
    error, since signing in would fail the same way.
    """
    try:
        from cortex_training import _picker
    except ImportError:
        return None
    if not _picker.snowflake_profiles()[2]:  # no profile at all: keep the env path
        return None
    return _picker.resolve().profile
