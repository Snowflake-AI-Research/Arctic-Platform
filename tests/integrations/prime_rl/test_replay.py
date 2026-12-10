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

"""The router-replay ledger: which sampler generation each training row replays, and what to discard."""

from __future__ import annotations

import numpy as np

from arctic_platform.integrations.prime_rl.replay import SAMPLE_ID_PREFIX
from arctic_platform.integrations.prime_rl.replay import RouterReplayLedger


def row(*token_ids: int) -> np.ndarray:
    return np.asarray(token_ids, dtype=np.int32)


def test_a_row_replays_the_generation_of_its_tokens():
    ledger = RouterReplayLedger(horizon=4)
    a, b = ledger.new_id(), ledger.new_id()
    assert a.startswith(SAMPLE_ID_PREFIX) and a != b
    ledger.record(a, [1, 2], [3, 4], step=0, session=None)
    ledger.record(b, [1, 2], [5], step=0, session=None)
    assert ledger.match([row(1, 2, 5), row(1, 2, 3, 4), row(1, 2, 3)]) == [b, a, None]
    # Matched generations leave the ledger: Cortex drops their routing once the rows train.
    assert ledger.match([row(1, 2, 3, 4)]) == [None]
    assert ledger.take_discards(1) == []


def test_identical_generations_replay_one_each():
    ledger = RouterReplayLedger(horizon=4)
    first, second = ledger.new_id(), ledger.new_id()
    for sample_id in (first, second):
        ledger.record(sample_id, [7], [8, 9], step=0, session=None)
    assert ledger.match([row(7, 8, 9), row(7, 8, 9), row(7, 8, 9)]) == [first, second, None]


def test_a_later_turn_of_the_session_supersedes_the_earlier_one():
    ledger = RouterReplayLedger(horizon=4)
    turn1, turn2, other = ledger.new_id(), ledger.new_id(), ledger.new_id()
    ledger.record(turn1, [1, 2], [3], step=0, session="rollout-1")
    ledger.record(other, [1, 2], [3], step=0, session="rollout-2")
    # Turn 2's prompt is turn 1's prompt and completion plus the env's reply.
    ledger.record(turn2, [1, 2, 3, 10, 11], [4], step=0, session="rollout-1")
    assert ledger.take_discards(0) == [turn1]
    assert ledger.match([row(1, 2, 3, 10, 11, 4), row(1, 2, 3)]) == [turn2, other]


def test_a_session_that_starts_over_keeps_both_branches():
    ledger = RouterReplayLedger(horizon=4)
    first, second = ledger.new_id(), ledger.new_id()
    ledger.record(first, [1, 2], [3], step=0, session="rollout-1")
    ledger.record(second, [1, 9], [4], step=0, session="rollout-1")
    assert ledger.take_discards(0) == []
    assert ledger.match([row(1, 2, 3), row(1, 9, 4)]) == [first, second]


def test_unmatched_generations_expire_after_the_horizon():
    ledger = RouterReplayLedger(horizon=3)
    old, new = ledger.new_id(), ledger.new_id()
    ledger.record(old, [1], [2], step=1, session="s")
    ledger.record(new, [5], [6], step=3, session=None)
    assert ledger.take_discards(3) == []
    assert ledger.take_discards(4) == [old]
    assert ledger.last_turn == {}
    assert ledger.take_discards(6) == [new]
    assert ledger.generations == {} and ledger.by_tokens == {}


def test_a_failed_generation_is_discarded():
    ledger = RouterReplayLedger(horizon=3)
    recorded, unrecorded = ledger.new_id(), ledger.new_id()
    ledger.record(recorded, [1], [2], step=0, session=None)
    ledger.forget(recorded)
    ledger.forget(unrecorded)
    assert ledger.take_discards(0) == [recorded, unrecorded]
    assert ledger.match([row(1, 2)]) == [None]


def test_the_end_of_the_run_discards_everything_held():
    ledger = RouterReplayLedger(horizon=3)
    ids = [ledger.new_id() for _ in range(3)]
    for index, sample_id in enumerate(ids):
        ledger.record(sample_id, [index], [index], step=0, session=f"s{index}")
    ledger.forget("prl-failed")
    assert sorted(ledger.take_all()) == sorted([*ids, "prl-failed"])
    assert ledger.take_all() == []
    assert ledger.last_turn == {}
