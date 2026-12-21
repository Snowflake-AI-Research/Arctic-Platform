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

"""Receive and consume training replay captures."""

from __future__ import annotations

import inspect
from typing import Any
from typing import List

from arctic_platform.common.router_replay.validation import router_replay_capture_validation


def require_best_effort_router_replay_group(group_cls) -> None:
    """Reject receiver implementations that cannot exchange best-effort captures."""
    if "allow_missing" not in inspect.signature(group_cls.recv).parameters:
        raise RuntimeError(
            "training_config.router_replay.mode='best_effort' requires an Arctic Platform inference runtime whose "
            "RouterReplayGroup.recv accepts allow_missing; the installed one predates it. "
            "Deploy the newer Arctic Platform first, or use router_replay.mode='strict'."
        )


class TrainingRouterReplayReceiver:
    """Receive and consume the captures for one training worker."""

    def __init__(self) -> None:
        self.dropped_sample_ids: frozenset[str] = frozenset()

    def receive(
        self,
        group: Any,
        cache: Any,
        sample_ids: List[str],
        *,
        rank: int,
        best_effort: bool,
        discard: bool = True,
        replay_meta: List[dict] | None = None,
        token_ranges: List[Any] | None = None,
    ) -> dict:
        if group is None or cache is None:
            raise RuntimeError("router-replay receiver is not initialized")
        recv_kwargs = {}
        accepts_ranges = "token_ranges" in inspect.signature(group.recv).parameters
        if token_ranges is not None and accepts_ranges:
            recv_kwargs["token_ranges"] = dict(zip(sample_ids, map(tuple, token_ranges), strict=True))
        if best_effort:
            recv_kwargs["allow_missing"] = True
        result = group.recv(cache, needed_sample_ids=sample_ids, discard=discard, **recv_kwargs)
        self.dropped_sample_ids = frozenset(result["dropped_sample_ids"]) if best_effort else frozenset()
        slices = result.get("capture_slices", {})
        validations = []
        if replay_meta:
            for row, sample_id in enumerate(sample_ids):
                metadata = replay_meta[row] if row < len(replay_meta) else {}
                validations.append(
                    router_replay_capture_validation(
                        sample_id=sample_id,
                        row=row,
                        rank=rank,
                        metadata=metadata,
                        cache_metadata=cache.peek(sample_id),
                        capture_slices=slices,
                        dropped=sample_id in self.dropped_sample_ids,
                    )
                )
        result["validations"] = validations
        result["rx_stats"] = cache.stats()
        return result

    def consume(self, batch: dict, cache: Any) -> None:
        sample_ids = batch.pop("rr_sample_ids", None)
        batch.pop("rr_replay_meta", None)
        batch.pop("rr_discard", None)
        batch.pop("rr_token_ranges", None)
        if not sample_ids:
            return
        if cache is None:
            raise RuntimeError("router-replay RX cache is not initialized")
        dropped, self.dropped_sample_ids = self.dropped_sample_ids, frozenset()
        batch["routed_experts_list"] = [
            None if sample_id in dropped else cache.pop(sample_id) for sample_id in sample_ids
        ]
