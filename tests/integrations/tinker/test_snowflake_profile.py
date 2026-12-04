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

"""The Tinker client signs in with the profile cortex-training picks (#618 2e)."""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest

from arctic_platform.integrations.tinker.job import TinkerJobConfig
from arctic_platform.integrations.tinker.job import client_config

_CORTEX_ENV = (
    "ARCTIC_CORTEX_CONNECTION",
    "ARCTIC_CORTEX_HOST",
    "ARCTIC_CORTEX_BASE_URL",
    "ARCTIC_CORTEX_PAT",
    "ARCTIC_CORTEX_DATABASE",
    "ARCTIC_CORTEX_SCHEMA",
)


class FakePickerError(ValueError):
    pass


@pytest.fixture
def picker(monkeypatch):
    """A fake `cortex_training._picker`; set `.profiles` / `.picked` / `.error`, read `.resolved`."""
    for key in _CORTEX_ENV:
        monkeypatch.delenv(key, raising=False)
    state = SimpleNamespace(profiles={"training": {}}, picked="training", error=None, resolved=0)

    def resolve(**kwargs):
        state.resolved += 1
        if state.error:
            raise FakePickerError(state.error)
        return SimpleNamespace(profile=state.picked)

    module = types.ModuleType("cortex_training._picker")
    module.snowflake_profiles = lambda: ("default", "no default is set", state.profiles)
    module.resolve = resolve
    module.PickerError = FakePickerError
    package = types.ModuleType("cortex_training")
    package._picker = module
    monkeypatch.setitem(sys.modules, "cortex_training", package)
    monkeypatch.setitem(sys.modules, "cortex_training._picker", module)
    return state


def test_the_picked_profile_becomes_a_connection(picker):
    backend = client_config(TinkerJobConfig()).backend
    assert backend.connection == "training"
    assert backend.pat is None and backend.host is None and backend.base_url is None


def test_any_profile_kind_is_named_not_read(picker, tmp_path, monkeypatch):
    # A connections.toml with a token is never read here: cortex-training signs in with it.
    monkeypatch.setenv("SNOWFLAKE_HOME", str(tmp_path))
    (tmp_path / "connections.toml").write_text('[training]\ntoken = "pat-in-a-file"\n', encoding="utf-8")
    backend = client_config(TinkerJobConfig()).backend
    assert backend.connection == "training" and backend.pat is None


def test_env_wins_over_the_profile(picker, monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://cortex.test")
    backend = client_config(TinkerJobConfig()).backend
    assert (backend.base_url, backend.connection, picker.resolved) == ("http://cortex.test", None, 0)


def test_arctic_cortex_connection_names_the_profile_itself(picker, monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_CONNECTION", "other")
    backend = client_config(TinkerJobConfig()).backend
    assert (backend.connection, picker.resolved) == ("other", 0)


def test_no_profile_leaves_cortex_config_to_its_own_check(picker):
    picker.profiles = {}
    with pytest.raises(ValueError, match="(?s)cortex: set connection .*run `cortex-training login`"):
        client_config(TinkerJobConfig())
    assert picker.resolved == 0


def test_without_cortex_training_the_error_says_how_to_use_a_profile(monkeypatch):
    for key in _CORTEX_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(sys.modules, "cortex_training", None)
    monkeypatch.setitem(sys.modules, "cortex_training._picker", None)
    with pytest.raises(ValueError, match=r"pip install 'arctic-platform\[cortex-training\]'"):
        client_config(TinkerJobConfig())


def test_a_profile_set_up_wrong_says_so(picker):
    picker.error = "Snowflake default profile 'gone' does not exist; known profiles: training."
    with pytest.raises(FakePickerError, match="'gone' does not exist"):
        client_config(TinkerJobConfig())


def test_a_json_config_file_skips_the_picker(picker, tmp_path):
    path = tmp_path / "conn.json"
    path.write_text(json.dumps({"base_url": "http://cortex.test"}), encoding="utf-8")
    backend = client_config(TinkerJobConfig(config=str(path))).backend
    assert (backend.base_url, picker.resolved) == ("http://cortex.test", 0)
