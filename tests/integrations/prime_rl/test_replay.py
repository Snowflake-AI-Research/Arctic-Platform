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

"""The router-replay ledger: the replay ids of each generation, the capture each training row
replays, and what to discard."""

from __future__ import annotations

import numpy as np
import pytest

from arctic_platform.integrations.prime_rl.replay import REPLAY_ID_PREFIX
from arctic_platform.integrations.prime_rl.replay import REPLAY_META_FIELDS
from arctic_platform.integrations.prime_rl.replay import TRAJECTORY_ID_PREFIX
from arctic_platform.integrations.prime_rl.replay import RouterReplayLedger
from arctic_platform.integrations.prime_rl.replay import replay_meta


def row(*token_ids: int) -> np.ndarray:
    return np.asarray(token_ids, dtype=np.int32)


def marker(turn, prompt: list[int], completion: list[int], prefix_len: int = 0) -> dict:
    """The sampler's record of a capture, as the generate result carries it."""
    return {
        "sample_id": turn.replay_id,
        "replay_id": turn.replay_id,
        "trajectory_id": turn.trajectory_id,
        "request_id": "req",
        "replica": "replica-0",
        "prompt_len": len(prompt),
        "generation_len": len(completion),
        "capture_len": len(prompt) + len(completion) - 1,
        "prefix_len": prefix_len,
    }


def generate(ledger, prompt: list[int], completion: list[int], *, session=None, step=0, prefix_len=None):
    """One generation through the ledger, as the worker runs it."""
    turn = ledger.start(prompt, session)
    if prefix_len is None:
        prefix_len = len(prompt) - 1 if turn.prefix_id is not None else 0
    meta = replay_meta(
        {"router_replay": marker(turn, prompt, completion, prefix_len)}, turn.replay_id, len(prompt), len(completion)
    )
    ledger.record(turn, prompt, completion, meta, step=step, prefix_len=prefix_len)
    return turn


def test_every_generation_has_its_own_replay_id():
    ledger = RouterReplayLedger(horizon=4)
    a, b = ledger.start([1, 2], None), ledger.start([1, 2], None)
    assert a.replay_id.startswith(REPLAY_ID_PREFIX) and a.replay_id != b.replay_id
    assert a.trajectory_id.startswith(TRAJECTORY_ID_PREFIX) and a.trajectory_id != b.trajectory_id
    assert a.prefix_id is None and b.prefix_id is None


def test_a_row_replays_the_capture_of_its_tokens():
    ledger = RouterReplayLedger(horizon=4)
    a = generate(ledger, [1, 2], [3, 4])
    b = generate(ledger, [1, 2], [5])
    matched = ledger.match([row(1, 2, 5), row(1, 2, 3, 4), row(1, 2, 3)])
    assert [capture and capture.replay_id for capture in matched] == [b.replay_id, a.replay_id, None]
    assert matched[1].meta["capture_len"] == 3 and set(matched[1].meta) == set(REPLAY_META_FIELDS)
    # Matched captures leave the ledger: Cortex drops their routing once the rows train.
    assert ledger.match([row(1, 2, 3, 4)]) == [None]
    assert ledger.take_discards(1) == []


def test_identical_generations_replay_one_each():
    ledger = RouterReplayLedger(horizon=4)
    first, second = (generate(ledger, [7], [8, 9]) for _ in range(2))
    matched = ledger.match([row(7, 8, 9), row(7, 8, 9), row(7, 8, 9)])
    assert [capture and capture.replay_id for capture in matched] == [first.replay_id, second.replay_id, None]


def test_a_later_turn_continues_the_capture_of_the_earlier_one():
    ledger = RouterReplayLedger(horizon=4)
    turn1 = generate(ledger, [1, 2], [3], session="rollout-1")
    other = generate(ledger, [1, 2], [3], session="rollout-2")
    # Turn 2's prompt is turn 1's prompt and completion plus the env's reply.
    turn2 = generate(ledger, [1, 2, 3, 10, 11], [4], session="rollout-1")
    assert turn2.prefix_id == turn1.replay_id
    assert turn2.trajectory_id == turn1.trajectory_id != other.trajectory_id
    assert turn2.replay_id != turn1.replay_id
    # The prefix capture is superseded: turn 2's capture covers its rows.
    assert ledger.take_discards() == [turn1.replay_id]
    matched = ledger.match([row(1, 2, 3, 10, 11, 4), row(1, 2, 3)])
    assert [capture.replay_id for capture in matched] == [turn2.replay_id, other.replay_id]
    assert matched[0].meta["trajectory_id"] == turn1.trajectory_id
    assert ledger.prefix_misses == 0


def test_a_three_turn_chain_names_each_previous_turn():
    ledger = RouterReplayLedger(horizon=4)
    turn1 = generate(ledger, [1], [2], session="s")
    turn2 = generate(ledger, [1, 2, 3], [4], session="s")
    turn3 = generate(ledger, [1, 2, 3, 4, 5], [6, 7], session="s")
    assert (turn2.prefix_id, turn3.prefix_id) == (turn1.replay_id, turn2.replay_id)
    assert len({turn1.trajectory_id, turn2.trajectory_id, turn3.trajectory_id}) == 1
    assert ledger.take_discards() == [turn1.replay_id, turn2.replay_id]
    [capture] = ledger.match([row(1, 2, 3, 4, 5, 6, 7)])
    assert capture.replay_id == turn3.replay_id and capture.meta["capture_len"] == 6


def test_a_branch_split_starts_a_new_trajectory_and_keeps_both_branches():
    ledger = RouterReplayLedger(horizon=4)
    first = generate(ledger, [1, 2], [3], session="rollout-1")
    # The prompt rewrites the context: it does not extend the previous turn's tokens.
    second = generate(ledger, [1, 9], [4], session="rollout-1")
    assert second.prefix_id is None and second.trajectory_id != first.trajectory_id
    assert ledger.take_discards() == []
    matched = ledger.match([row(1, 2, 3), row(1, 9, 4)])
    assert [capture.replay_id for capture in matched] == [first.replay_id, second.replay_id]
    # The new branch continues from its own capture.
    third = ledger.start([1, 9, 4, 5], "rollout-1")
    assert third.prefix_id is None  # the second branch's capture trained
    ledger2 = RouterReplayLedger(horizon=4)
    generate(ledger2, [1, 2], [3], session="r")
    split = generate(ledger2, [1, 9], [4], session="r")
    assert ledger2.start([1, 9, 4, 5], "r").prefix_id == split.replay_id


def test_a_prefix_the_sampler_did_not_find_is_counted():
    ledger = RouterReplayLedger(horizon=4)
    generate(ledger, [1], [2], session="s")
    generate(ledger, [1, 2, 3], [4], session="s", prefix_len=0)
    assert ledger.prefix_misses == 1


def test_a_failed_turn_keeps_the_previous_capture_for_a_retry():
    ledger = RouterReplayLedger(horizon=4)
    turn1 = generate(ledger, [1], [2], session="s")
    failed = ledger.start([1, 2, 3], "s")
    ledger.forget(failed)
    # The sampler may hold the cancelled generation's capture.
    assert ledger.take_discards() == [failed.replay_id]
    retry = ledger.start([1, 2, 3], "s")
    assert retry.prefix_id == turn1.replay_id


def test_captures_survive_until_the_horizon_then_expire():
    ledger = RouterReplayLedger(horizon=3)
    old = generate(ledger, [1], [2], session="s", step=1)
    new = generate(ledger, [5], [6], step=3)
    # Off-policy rows of policy v1 still train at steps 2 and 3.
    assert ledger.take_discards(3) == []
    assert ledger.take_discards(4) == [old.replay_id]
    assert ledger.sessions == {}
    assert ledger.take_discards(6) == [new.replay_id]
    assert ledger.captures == {} and ledger.by_tokens == {}


def test_an_off_policy_row_trains_steps_after_its_capture():
    ledger = RouterReplayLedger(horizon=4)
    turn = generate(ledger, [1], [2, 3], step=0)
    for step in (1, 2, 3):
        assert ledger.take_discards(step) == []
    [capture] = ledger.match([row(1, 2, 3)])
    assert capture.replay_id == turn.replay_id


def test_take_all_discards_everything_held():
    ledger = RouterReplayLedger(horizon=4)
    a = generate(ledger, [1], [2], session="s")
    b = generate(ledger, [5], [6])
    assert sorted(ledger.take_all()) == sorted([a.replay_id, b.replay_id])
    assert ledger.captures == {} and ledger.sessions == {}


def test_a_record_must_cover_the_request():
    ledger = RouterReplayLedger(horizon=4)
    turn = ledger.start([1, 2], None)
    with pytest.raises(ValueError, match="no 'router_replay' record"):
        replay_meta({}, turn.replay_id, 2, 1)
    with pytest.raises(ValueError, match="recorded"):
        replay_meta({"router_replay": {**marker(turn, [1, 2], [3]), "replay_id": "rr1:other"}}, turn.replay_id, 2, 1)
    short = {**marker(turn, [1, 2], [3]), "capture_len": 3}
    with pytest.raises(ValueError, match="capture_len"):
        replay_meta({"router_replay": short}, turn.replay_id, 2, 1)
    meta = replay_meta({"router_replay": {**marker(turn, [1, 2], [3]), "routed_experts": [[1]]}}, turn.replay_id, 2, 1)
    assert set(meta) == set(REPLAY_META_FIELDS)
