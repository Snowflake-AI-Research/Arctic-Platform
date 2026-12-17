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

"""Router-replay settings and their sampling-engine translation."""

from __future__ import annotations

from typing import Any
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator


class RouterReplaySettings(BaseModel):
    """Settings shared by training and sampling jobs."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    max_cache_bytes: int = Field(default=16 * 1024**3, gt=0)
    mode: Literal["strict", "best_effort"] = "strict"
    cache_device: Literal["cuda", "cpu"] | None = None

    @model_validator(mode="after")
    def _reject_best_effort_without_replay(self):
        if self.mode == "best_effort" and not self.enabled:
            raise ValueError("router_replay.mode='best_effort' requires router_replay.enabled=true")
        return self


def router_replay_sampling_engine_kwargs(settings: RouterReplaySettings | None) -> dict[str, Any]:
    """Engine options needed to capture and retain sampler routes."""
    if settings is None or not settings.enabled:
        return {}
    kwargs = {
        "enable_return_routed_experts": True,
        "enable_prefix_caching": True,
        "router_replay_max_cache_bytes": int(settings.max_cache_bytes),
    }
    if settings.cache_device is not None:
        kwargs["router_replay_cache_device"] = settings.cache_device
    return kwargs
