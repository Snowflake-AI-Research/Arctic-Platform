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
"""Typed training-engine settings translated to the shared engine spec.

Imports nothing beyond Pydantic and the option registry, so config validation can use it without loading model
code.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PositiveInt

from arctic_platform.common.optimizer import OptimizerSettings


class TrainingEngineSettings(BaseModel):
    """Optimizer and DeepSpeed settings that ``training_engine_spec`` turns into a ``TrainingEngineSpec``.

    ``optimizer=None`` is a frozen model. ``ds_config`` is shallow-merged over the built DeepSpeed config.
    """

    model_config = ConfigDict(extra="forbid")

    optimizer: OptimizerSettings | None = Field(default_factory=OptimizerSettings)
    gradient_clipping: float = Field(1.0, ge=0.0)
    fp32_masters: bool = Field(
        False, description="Keep fp32 master weights and optimizer states for a bf16 job; the default is bf16."
    )
    zero_bucket_size: PositiveInt | None = Field(
        None, description="ZeRO reduce and allgather bucket size, in elements."
    )
    ds_config: dict[str, Any] | None = Field(
        None,
        description="DeepSpeed config-json merged over the built config (zero_optimization, scheduler, ...).",
    )
