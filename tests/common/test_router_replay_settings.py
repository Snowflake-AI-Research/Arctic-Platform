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

import pytest
from pydantic import ValidationError

from arctic_platform.common.router_replay.settings import RouterReplaySettings
from arctic_platform.common.router_replay.settings import router_replay_sampling_engine_kwargs


def test_router_replay_settings_defaults_and_validation():
    assert RouterReplaySettings().model_dump() == {
        "enabled": False,
        "max_cache_bytes": 16 * 1024**3,
        "mode": "strict",
        "cache_device": None,
    }
    assert RouterReplaySettings(enabled=True, mode="best_effort").mode == "best_effort"
    with pytest.raises(ValidationError, match="requires router_replay.enabled=true"):
        RouterReplaySettings(mode="best_effort")
    with pytest.raises(ValidationError, match="max_cache_bytes"):
        RouterReplaySettings(max_cache_bytes=0)
    with pytest.raises(ValidationError, match="cache_device"):
        RouterReplaySettings(cache_device="gpu")
    assert RouterReplaySettings.model_validate({"future_option": 1}).model_extra == {"future_option": 1}


def test_router_replay_sampling_engine_translation():
    assert router_replay_sampling_engine_kwargs(None) == {}
    assert router_replay_sampling_engine_kwargs(RouterReplaySettings(cache_device="cpu")) == {}
    settings = RouterReplaySettings(enabled=True, max_cache_bytes=123, cache_device="cpu")
    assert router_replay_sampling_engine_kwargs(settings) == {
        "enable_return_routed_experts": True,
        "enable_prefix_caching": True,
        "router_replay_max_cache_bytes": 123,
        "router_replay_cache_device": "cpu",
    }
    settings.cache_device = None
    assert "router_replay_cache_device" not in router_replay_sampling_engine_kwargs(settings)
