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
"""Forward/backward and forward-only request models shared by the clients and the service.

Producers validate their inputs here once, and the service validates each
request at its boundary with :func:`validate_forward_backward_request` or
:func:`validate_forward_request`. Code behind those checks trusts the values. This module imports only pydantic, so a
dispatcher can use it without torch or the ``common.utils`` package init.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from typing import Optional

from pydantic import AliasChoices
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StrictBool
from pydantic import StrictInt
from pydantic import StrictStr
from pydantic import TypeAdapter
from pydantic import ValidationError
from pydantic import ValidationInfo
from pydantic import model_validator
from typing_extensions import Self

# Scalars the ZoRRo splitter reads when balancing is on. ``rollout_n`` may
# stand in for ``zorro_train_max_rollouts``.
ZORRO_BALANCE_KEYS = ("max_response_len", "max_token_len_per_gpu")

# False keeps arrival order. True or missing balances. This is the one definition of the rule: the model field below,
# ``validate_balance_batch`` and every caller of either use it.
BalanceBatch = Optional[StrictBool]
_BALANCE_BATCH = TypeAdapter(BalanceBatch)


def validate_balance_batch(value: Any, name: str = "balance_batch") -> bool | None:
    """Return ``value`` if it is a boolean or None, else raise ``ValueError`` naming ``name``.

    For code that holds a bare ``balance_batch`` rather than a whole request: a client argument, a config entry, or
    one place of a request that sends it twice (pass the place as ``name``, for example ``context.balance_batch``).
    Nothing is coerced, so ``0``, ``"false"`` and a 0-d tensor are refused.
    """
    try:
        return _BALANCE_BATCH.validate_python(value)
    except ValidationError as exc:
        raise ValueError(f"{name} must be a boolean or null, got {type(value).__name__} {value!r}") from exc


class _RequestMeta(BaseModel):
    """On-prem ``meta`` or Cortex ``context``, the rules both calls share.

    Undeclared keys, including tensors and legacy balancer keys, pass through
    unvalidated. Declared fields are strict, so a validated value is the value
    that was sent.

    A request can send the same key in more than one place (see
    :func:`validate_meta_places`). Each place is checked on its own with the
    validation context ``{"partial": True}``, which skips the ZoRRo rule: the
    keys it requires may be in another place.
    """

    model_config = ConfigDict(extra="allow")

    balance_batch: BalanceBatch = None
    zorro_train_enable: StrictBool | None = None

    @model_validator(mode="after")
    def _require_zorro_keys(self, info: ValidationInfo) -> Self:
        if (info.context or {}).get("partial") or self.zorro_train_enable is not True:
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


class ForwardBackwardMeta(_RequestMeta):
    """``meta`` / ``context`` of a call that runs a backward."""


class ForwardMeta(_RequestMeta):
    """``meta`` / ``context`` of a forward-only call. Same fields and rules as :class:`ForwardBackwardMeta`."""


class ForwardBackwardProcessing(BaseModel):
    """``processing`` of a call that runs a backward. ``post`` and ``config`` pass through."""

    model_config = ConfigDict(extra="allow")

    # A registered name or a dotted import path.
    loss_fn: StrictStr
    # Request rows whose post outputs are returned; None means all rows.
    post_output_rows: list[StrictInt] | None = None

    @model_validator(mode="before")
    @classmethod
    def _require_loss_fn(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "loss_fn" not in data:
                raise ValueError("processing.loss_fn is required for forward/backward; name the loss to train")
            if data["loss_fn"] is None:
                raise ValueError(
                    "processing.loss_fn must not be null for forward/backward; name the loss to train, "
                    "or call the forward endpoint for log-probs only"
                )
        return data


class ForwardProcessing(BaseModel):
    """``processing`` of a forward-only call. ``post`` and ``config`` pass through.

    ``loss_fn`` is optional: a forward pass may still report a loss. ``post_output_rows`` selects rows of a
    backward's post outputs and has no meaning here.
    """

    model_config = ConfigDict(extra="allow")

    loss_fn: StrictStr | None = None
    post_output_rows: Any = None

    @model_validator(mode="after")
    def _refuse_post_output_rows(self) -> Self:
        if self.post_output_rows is not None:
            raise ValueError("processing.post_output_rows is only supported by forward/backward")
        return self


class ForwardBackwardRequest(BaseModel):
    """One forward/backward request: ``{batch, meta, processing}`` or ``{args, kwargs, context, processing}``."""

    model_config = ConfigDict(extra="allow")

    meta: ForwardBackwardMeta = Field(
        default_factory=ForwardBackwardMeta, validation_alias=AliasChoices("meta", "context")
    )
    processing: ForwardBackwardProcessing


class ForwardRequest(BaseModel):
    """One forward-only request, in the same two shapes. ``processing`` may be omitted."""

    model_config = ConfigDict(extra="allow")

    meta: ForwardMeta = Field(default_factory=ForwardMeta, validation_alias=AliasChoices("meta", "context"))
    processing: ForwardProcessing = Field(default_factory=ForwardProcessing)


def validate_forward_backward_request(request: dict[str, Any]) -> dict[str, Any]:
    """Validate ``request`` at the service boundary and return it unchanged.

    Raises ``pydantic.ValidationError``, a ``ValueError``. Declared fields do not
    coerce, so the caller's dict is already what the model would dump.
    """
    ForwardBackwardRequest.model_validate(request)
    return request


def validate_forward_request(request: dict[str, Any]) -> dict[str, Any]:
    """:func:`validate_forward_backward_request` for a forward-only request."""
    ForwardRequest.model_validate(request)
    return request


def validate_meta_places(
    places: Mapping[str, Mapping[str, Any]], model: type[_RequestMeta] = ForwardBackwardMeta
) -> _RequestMeta:
    """Validate a request that sends its meta in several places, such as flat keys and ``context``.

    ``places`` maps a label to the dict sent there, in priority order: for a key sent in several places the first
    non-null value wins, as in ``reconcile_duplicate_request_keys``. Use ``""`` as the label of the top level, so
    an error names the key alone, or ``"context.<key>"`` for the others.

    Every place is checked as sent, so a bad value is refused, and named, where the client put it even when another
    place's valid value would win. The merged view then gets the full check, including the ZoRRo keys, which may be
    spread over the places. Raises ``ValueError`` for the first problem. Returns the merged meta.
    """
    for label, place in places.items():
        try:
            model.model_validate(place, context={"partial": True})
        except ValidationError as exc:
            error = exc.errors()[0]
            where = ".".join([label, *map(str, error["loc"])]).strip(".")
            raise ValueError(
                f"{where}: {error['msg']}, got {type(error['input']).__name__} {error['input']!r}"
            ) from exc
    merged: dict[str, Any] = {}
    for place in places.values():
        for key, value in place.items():
            if value is not None and merged.get(key) is None:
                merged[key] = value
    return model.model_validate(merged)
