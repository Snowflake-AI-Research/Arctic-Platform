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
"""Forward/backward request model shared by the clients and the service.

Producers validate their inputs here once, and the service validates each
request at its boundary with :func:`validate_forward_backward_request`. Code
behind those checks trusts the values. This module imports only pydantic, so a
dispatcher can use it without torch or the ``common.utils`` package init.
"""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StrictBool
from pydantic import StrictInt
from pydantic import StrictStr
from pydantic import model_validator
from typing_extensions import Self

# Scalars the ZoRRo splitter reads when balancing is on. ``rollout_n`` may
# stand in for ``zorro_train_max_rollouts``.
ZORRO_BALANCE_KEYS = ("max_response_len", "max_token_len_per_gpu")


class ForwardBackwardMeta(BaseModel):
    """On-prem ``meta`` or Cortex ``context``.

    Undeclared keys, including tensors and legacy balancer keys, pass through
    unvalidated. Declared fields are strict, so a validated value is the value
    that was sent.
    """

    model_config = ConfigDict(extra="allow")

    # False keeps arrival order. True or missing balances.
    balance_batch: StrictBool | None = None
    zorro_train_enable: StrictBool | None = None
    post_output_rows: list[StrictInt] | None = None

    @model_validator(mode="after")
    def _require_zorro_keys(self) -> Self:
        if self.zorro_train_enable is not True:
            return self
        required = ["max_prompt_len"]
        if self.balance_batch is not False:
            required.extend(ZORRO_BALANCE_KEYS)
        missing = [key for key in required if getattr(self, key, None) is None]
        if self.balance_batch is not False and all(
            getattr(self, key, None) is None for key in ("zorro_train_max_rollouts", "rollout_n")
        ):
            missing.append("rollout_n or zorro_train_max_rollouts")
        if missing:
            raise ValueError("ZoRRo meta is missing " + ", ".join(missing))
        return self


class ForwardBackwardProcessing(BaseModel):
    """``processing`` of a call that runs a backward. ``post`` and ``config`` pass through."""

    model_config = ConfigDict(extra="allow")

    # A registered name or a dotted import path.
    loss_fn: StrictStr


class ForwardBackwardRequest(BaseModel):
    """One forward/backward request: ``{batch, meta, processing}`` or ``{args, kwargs, context, processing}``."""

    model_config = ConfigDict(extra="allow")

    meta: ForwardBackwardMeta = Field(
        default_factory=ForwardBackwardMeta, validation_alias=AliasChoices("meta", "context")
    )
    processing: ForwardBackwardProcessing


def validate_forward_backward_request(request: dict[str, Any]) -> dict[str, Any]:
    """Validate ``request`` at the service boundary and return it unchanged.

    Raises ``pydantic.ValidationError``, a ``ValueError``. Declared fields do not
    coerce, so the caller's dict is already what the model would dump.
    """
    ForwardBackwardRequest.model_validate(request)
    return request
