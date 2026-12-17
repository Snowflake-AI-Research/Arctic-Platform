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

from arctic_platform.common.training_router_replay import TrainingRouterReplayReceiver
from arctic_platform.common.training_router_replay import require_best_effort_router_replay_group


class Cache(dict):
    def peek(self, sample_id):
        value = self.get(sample_id)
        return None if value is None else {"shape": value}

    def stats(self):
        return {"bytes_in_use": len(self)}


class LegacyGroup:
    def __init__(self):
        self.calls = []

    def recv(self, cache, *, needed_sample_ids, discard):
        self.calls.append((needed_sample_ids, discard))
        cache["a"] = [4, 2, 1]
        return {"tensors_recv": 1}


class SlicingGroup:
    def __init__(self):
        self.calls = []

    def recv(self, cache, *, needed_sample_ids, discard, allow_missing=False, token_ranges=None):
        self.calls.append((needed_sample_ids, discard, allow_missing, token_ranges))
        cache["a"] = [2, 2, 1]
        return {"tensors_recv": 1, "dropped_sample_ids": ["b"], "capture_slices": {"a": (2, 4)}}


def test_legacy_receive_ignores_unsupported_ranges_and_preserves_strict_call():
    receiver, group, cache = TrainingRouterReplayReceiver(), LegacyGroup(), Cache()
    result = receiver.receive(
        group,
        cache,
        ["a"],
        rank=3,
        best_effort=False,
        discard=False,
        replay_meta=[{"capture_len": 4}],
        token_ranges=[(2, 4)],
    )
    assert group.calls == [(["a"], False)]
    assert result["validations"][0]["shape"] == [4, 2, 1]
    assert result["validations"][0]["valid"]
    assert receiver.dropped_sample_ids == frozenset()
    require_best_effort_router_replay_group(SlicingGroup)
    with pytest.raises(RuntimeError, match="accepts allow_missing"):
        require_best_effort_router_replay_group(LegacyGroup)


def test_receive_and_consume_best_effort_slices_once():
    receiver, group, cache = TrainingRouterReplayReceiver(), SlicingGroup(), Cache()
    result = receiver.receive(
        group,
        cache,
        ["a", "b"],
        rank=2,
        best_effort=True,
        replay_meta=[{"capture_len": 4}, {"capture_len": 3}],
        token_ranges=[(2, 4), (0, 3)],
    )
    assert group.calls == [(["a", "b"], True, True, {"a": (2, 4), "b": (0, 3)})]
    assert result["validations"][0]["shape"] == [4, 2, 1]
    assert result["validations"][1]["fresh"] is True
    assert result["rx_stats"] == {"bytes_in_use": 1}
    batch = {"rr_sample_ids": ["a", "b"], "rr_discard": True, "rr_replay_meta": [{}], "rr_token_ranges": []}
    receiver.consume(batch, cache)
    assert batch == {"routed_experts_list": [[2, 2, 1], None]}
    assert not receiver.dropped_sample_ids and not cache
    with pytest.raises(KeyError):
        receiver.consume({"rr_sample_ids": ["b"]}, cache)


def test_invalid_ranges_do_not_start_exchange_and_missing_cache_does_not_consume_dropped():
    receiver, group = TrainingRouterReplayReceiver(), SlicingGroup()
    with pytest.raises(ValueError):
        receiver.receive(group, Cache(), ["a", "b"], rank=0, best_effort=True, token_ranges=[(0, 2)])
    assert not group.calls
    receiver.dropped_sample_ids = frozenset({"b"})
    batch = {"rr_sample_ids": ["b"], "rr_replay_meta": [{}]}
    with pytest.raises(RuntimeError, match="RX cache is not initialized"):
        receiver.consume(batch, None)
    assert batch == {} and receiver.dropped_sample_ids == frozenset({"b"})


def test_failed_exchange_keeps_prior_dropped_ids_and_successful_strict_exchange_clears_them():
    class FailingGroup:
        def recv(self, cache, *, needed_sample_ids, discard):
            raise RuntimeError("exchange failed")

    receiver = TrainingRouterReplayReceiver()
    receiver.dropped_sample_ids = frozenset({"old"})
    with pytest.raises(RuntimeError, match="exchange failed"):
        receiver.receive(FailingGroup(), Cache(), ["a"], rank=0, best_effort=False)
    assert receiver.dropped_sample_ids == frozenset({"old"})
    receiver.receive(LegacyGroup(), Cache(), ["a"], rank=0, best_effort=False)
    assert receiver.dropped_sample_ids == frozenset()
