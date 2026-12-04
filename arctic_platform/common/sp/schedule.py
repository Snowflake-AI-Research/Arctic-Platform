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

"""The request-wide model-call schedule every worker path follows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelCall:
    """One model call a shard runs for a request.

    ``source_index`` names the prepared call this entry forwards. Padding entries repeat the shard's last
    prepared call and must contribute no loss, gradient, metric or output row.
    """

    call_index: int
    source_index: int
    is_padding: bool
    is_gradient_accumulation_boundary: bool


def build_model_call_schedule(
    shard_call_count: int,
    request_call_count: Optional[int] = None,
) -> list[ModelCall]:
    """Schedule a request's model calls over a shard that prepared ``shard_call_count`` of them.

    Token budgets are applied per data-parallel shard, so equal row counts do not imply equal call counts:
    rows of different lengths fill a budget differently. A rank that runs out of work early leaves its peers
    alone in collectives that span data-parallel shards -- ZeRO reduces dense gradients over the whole
    sequence-data-parallel world, and an expert-parallel group spans shards -- so the request fixes one call
    count and a shard with less work repeats its last prepared call. For the same reason every rank marks the
    same final call as the gradient-accumulation boundary.

    A ``request_call_count`` below what this shard prepared is treated as absent, since the shard cannot drop
    work it was given. A shard that prepared nothing has no call to repeat, so its schedule is empty.
    """
    if shard_call_count <= 0:
        return []
    call_count = max(shard_call_count, int(request_call_count or shard_call_count))
    return [
        ModelCall(
            call_index=call_index,
            source_index=min(call_index, shard_call_count - 1),
            is_padding=call_index >= shard_call_count,
            is_gradient_accumulation_boundary=call_index == call_count - 1,
        )
        for call_index in range(call_count)
    ]
