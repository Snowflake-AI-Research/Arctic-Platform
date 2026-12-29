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

"""``plan_calls``: which rows share a model call, with prompt prefixes stored once per call."""

import random

import pytest
import torch

from arctic_platform.common.packing import CallGroup
from arctic_platform.common.packing import PackedLayout
from arctic_platform.common.packing import plan_calls
from arctic_platform.common.packing import plan_shard_calls
from arctic_platform.common.packing import schedule_calls
from arctic_platform.common.packing import shared_lengths
from arctic_platform.common.packing import token_budget_microbatch_groups
from arctic_platform.common.packing.plan import _split_to_count


def _batch(lengths):
    mask = torch.zeros(len(lengths), max(lengths), dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, :length] = 1
    return {"input_ids": torch.zeros_like(mask), "attention_mask": mask}


@pytest.mark.parametrize("seed", range(20))
def test_unshared_plan_matches_token_budget_microbatch_groups(seed):
    rng = random.Random(seed)
    # Rows without valid tokens are left out: the one place the plans differ (see the all-pad tests below).
    lengths = [rng.randint(1, 300) for _ in range(rng.randint(1, 24))]
    budget = rng.choice([64, 256, 600, 4096])
    min_calls = rng.randint(0, len(lengths) + 2)
    want = token_budget_microbatch_groups(_batch(lengths), budget, min_groups=min_calls)
    got = plan_shard_calls(lengths, budget, min_calls=min_calls)
    assert [list(call.rows) for call in got] == want
    singletons = [[row] for row in range(len(lengths))]
    grouped = plan_shard_calls(
        lengths, budget, prompt_groups=singletons, shared=[0] * len(lengths), min_calls=min_calls
    )
    assert [list(call.rows) for call in grouped] == want
    unshared_groups = plan_shard_calls(lengths, budget, prompt_groups=[list(range(len(lengths)))], shared=[0])
    assert [list(call.rows) for call in unshared_groups] == token_budget_microbatch_groups(_batch(lengths), budget)


def _random_shard(rng):
    """Rows in consecutive prompt groups, some all-pad, with each group's tokens identical by position."""
    lengths, groups, reads = [], [], []
    while not any(lengths):
        lengths, groups, reads = [], [], []
        for _ in range(rng.randint(1, 6)):
            rows = list(range(len(lengths), len(lengths) + rng.randint(1, 4)))
            groups.append(rows)
            for _ in rows:
                length = 0 if rng.random() < 0.15 else rng.randint(1, 300)
                lengths.append(length)
                reads.append(rng.randint(0, max(length - 1, 0)))
    live = [[row for row in rows if lengths[row]] for rows in groups]
    for rows in live:
        if len(rows) > 1:
            cap = min(lengths[row] for row in rows) - 1
            for row in rows:
                reads[row] = min(reads[row], cap)
    chunk = rng.choice([None, 16, 64])
    shared = shared_lengths(reads, live, chunk=chunk, min_shared=rng.choice([1, 3]))
    return lengths, groups, shared


def _layout_tokens(lengths, groups, call):
    mask = torch.zeros(len(lengths), max(lengths), dtype=torch.long)
    ids = torch.zeros_like(mask)
    for index, rows in enumerate(groups):
        for row in rows:
            mask[row, : lengths[row]] = 1
            ids[row, : lengths[row]] = torch.arange(lengths[row]) + 1000 * (index + 1)
    rows = torch.tensor(call.rows)
    local_groups, local_shared = call.local_groups()
    layout = PackedLayout.build(mask[rows], local_groups, local_shared, input_ids=ids[rows])
    return layout.num_tokens


@pytest.mark.parametrize("seed", range(40))
def test_random_shared_plans_keep_the_planners_invariants(seed):
    rng = random.Random(seed)
    shards = [_random_shard(rng) for _ in range(rng.randint(1, 3))]
    budget = rng.choice([None, 64, 200, 600, 4096])
    min_calls = rng.randint(1, 5) if budget is None else rng.randint(0, 5)
    plans = plan_calls(
        [lengths for lengths, _, _ in shards],
        budget,
        shard_prompt_groups=[groups for _, groups, _ in shards],
        shard_shared=[shared for _, _, shared in shards],
        min_calls=min_calls,
    )
    assert len({len(plan) for plan in plans}) == 1
    assert len(plans[0]) >= min_calls
    for (lengths, groups, shared), plan in zip(shards, plans):
        real = [call for call in plan if not call.is_padding]
        assert sorted(row for call in real for row in call.all_rows) == list(range(len(lengths)))
        assert [call.is_boundary for call in plan] == [False] * (len(plan) - 1) + [True]
        if len(real) < len(plan):
            # Padded only once nothing could split: every real call is one row of tokens.
            assert all(len(call.rows) == 1 for call in real)
        for call in real:
            assert call.rows and call.tokens > 0
            assert _layout_tokens(lengths, groups, call) == call.tokens
            if budget is not None and call.tokens > budget:
                (group,) = call.groups
                assert len(group.rows) == 1 and not group.is_shared
        if budget is None:
            unshared = plan_shard_calls(lengths, None, min_calls=min_calls)
            balanced = plan_shard_calls(lengths, None, prompt_groups=groups, shared=shared, min_calls=min_calls)
            assert max(call.tokens for call in balanced) <= max(call.tokens for call in unshared)


def test_shared_group_is_billed_its_unique_tokens():
    lengths = [100, 110, 120, 130]
    (call,) = plan_shard_calls(lengths, 200, prompt_groups=[[0, 1, 2, 3]], shared=[90])
    assert call.groups == (CallGroup(rows=(0, 1, 2, 3), shared=90),)
    assert call.tokens == 90 + 10 + 20 + 30 + 40
    assert call.has_sharing
    assert call.local_groups() == ([[0, 1, 2, 3]], [90])


def test_group_too_big_for_one_call_copies_its_root_into_every_fragment():
    lengths = [100, 110, 120, 130, 140]
    calls = plan_shard_calls(lengths, 160, prompt_groups=[[0, 1, 2, 3, 4]], shared=[90])
    assert sorted(row for call in calls for row in call.rows) == [0, 1, 2, 3, 4]
    for call in calls:
        assert call.tokens <= 160
        for group in call.groups:
            assert group.shared in (0, 90)
            assert group.is_shared == (len(group.rows) > 1)
    shared_fragments = [group for call in calls for group in call.groups if group.is_shared]
    assert len(shared_fragments) >= 2
    for call in calls:
        billed = sum(
            (
                group.shared + sum(lengths[row] - group.shared for row in group.rows)
                if group.is_shared
                else sum(lengths[row] for row in group.rows)
            )
            for group in call.groups
        )
        assert call.tokens == billed


def test_row_too_long_for_a_root_and_its_continuation_is_left_unshared():
    lengths = [100, 400]
    calls = plan_shard_calls(lengths, 300, prompt_groups=[[0, 1]], shared=[90])
    assert sorted(call.rows for call in calls) == [(0,), (1,)]
    assert not any(call.has_sharing for call in calls)


def test_shared_and_unshared_groups_fill_calls_together():
    lengths = [100, 100, 100, 50, 60]
    (call,) = plan_shard_calls(lengths, 400, prompt_groups=[[0, 1, 2], [3], [4]], shared=[80, 0, 0])
    assert call.rows == (0, 1, 2, 3, 4)
    assert call.tokens == 80 + 3 * 20 + 50 + 60
    assert call.local_groups() == ([[0, 1, 2], [3], [4]], [80, 0, 0])


def test_split_to_count_moves_whole_groups_before_splitting_one():
    lengths = [100, 100, 100, 50, 60]
    calls = plan_shard_calls(lengths, 400, prompt_groups=[[0, 1, 2], [3], [4]], shared=[80, 0, 0], min_calls=2)
    assert len(calls) == 2
    assert any(call.groups == (CallGroup(rows=(0, 1, 2), shared=80),) for call in calls)


def test_split_to_count_splits_a_lone_shared_group_and_keeps_the_rest_shared():
    lengths = [100, 110, 120]
    calls = plan_shard_calls(lengths, 1000, prompt_groups=[[0, 1, 2]], shared=[90], min_calls=2)
    assert sorted(call.rows for call in calls) == [(0, 1), (2,)]
    by_rows = {call.rows: call for call in calls}
    assert by_rows[(0, 1)].groups == (CallGroup(rows=(0, 1), shared=90),)
    assert not by_rows[(2,)].has_sharing
    three = plan_shard_calls(lengths, 1000, prompt_groups=[[0, 1, 2]], shared=[90], min_calls=3)
    assert sorted(call.rows for call in three) == [(0,), (1,), (2,)]
    assert not any(call.has_sharing for call in three)


def test_request_plan_gives_every_shard_the_same_call_count():
    shard_lengths = [[100, 100, 100, 100], [100], [100, 100]]
    plans = plan_calls(
        shard_lengths,
        150,
        shard_prompt_groups=[[[0, 1, 2, 3]], [[0]], [[0], [1]]],
        shard_shared=[[0], [0], [0, 0]],
    )
    assert [len(plan) for plan in plans] == [4, 4, 4]
    for plan in plans:
        assert [call.is_boundary for call in plan] == [False, False, False, True]
    assert [call.is_padding for call in plans[1]] == [False, True, True, True]
    assert {call.source_index for call in plans[1]} == {0}
    assert [call.is_padding for call in plans[2]] == [False, False, True, True]


def test_shared_request_plan_splits_short_shards_before_padding():
    plans = plan_calls(
        [[100, 110, 120], [300, 300]],
        320,
        shard_prompt_groups=[[[0, 1, 2]], [[0], [1]]],
        shard_shared=[[90], [0, 0]],
    )
    assert [len(plan) for plan in plans] == [2, 2]
    assert not any(call.is_padding for plan in plans for call in plan)
    assert any(call.has_sharing for call in plans[0])


def test_request_plan_pads_to_min_calls_when_no_shard_can_split_that_far():
    plans = plan_calls([[100], [100, 100]], 1000, min_calls=4)
    assert [len(plan) for plan in plans] == [4, 4]
    assert [call.is_padding for call in plans[0]] == [False, True, True, True]
    assert [call.is_padding for call in plans[1]] == [False, False, True, True]


def test_a_schedule_refuses_what_would_give_ranks_different_call_counts():
    (call,) = plan_shard_calls([5], 10)
    with pytest.raises(ValueError, match="at least one call"):
        schedule_calls([], 3)
    with pytest.raises(ValueError, match="cannot schedule 2"):
        schedule_calls([call, call], 1)
    with pytest.raises(ValueError, match="no rows"):
        plan_calls([[], [5]], 10)
    with pytest.raises(ValueError, match="at least one shard"):
        plan_calls([], 10)
    with pytest.raises(ValueError, match="min_calls must be an integer"):
        plan_shard_calls([5, 5], 10, min_calls=2.5)
    with pytest.raises(ValueError, match="max_tokens_per_mb must be a positive integer"):
        plan_shard_calls([5, 5], True)
    for bad in (None, "2", [2]):
        with pytest.raises(ValueError, match="min_calls must be an integer"):
            plan_shard_calls([5, 5], 10, min_calls=bad)
    # A whole-number float is the integer it equals.
    assert len(plan_shard_calls([5, 5, 5], None, min_calls=2.0)) == 2


def test_shared_lengths_cap_at_one_short_of_the_shortest_row_when_given_the_lengths():
    # Rows that read to their end (first_weighted == length) would otherwise leave no continuation token.
    assert shared_lengths([10, 10], [[0, 1]], row_lengths=[10, 12]) == [9]
    assert shared_lengths([10, 10], [[0, 1]], chunk=4, row_lengths=[10, 12]) == [8]
    assert shared_lengths([1, 1], [[0, 1]], row_lengths=[1, 5]) == [0]
    # An all-pad row takes no part: it does not veto its group's sharing.
    assert shared_lengths([10, 10, 0], [[0, 1, 2]], row_lengths=[10, 12, 0]) == [9]
    assert shared_lengths([10, 0, 0], [[0, 1, 2]], row_lengths=[10, 0, 0]) == [0]


def test_shared_lengths_round_to_the_chunk_and_drop_short_prefixes():
    first_weighted = [130, 140, 200, 63, 70, 500]
    groups = [[0, 1], [2], [3, 4], [5]]
    assert shared_lengths(first_weighted, groups) == [130, 0, 63, 0]
    assert shared_lengths(first_weighted, groups, chunk=64) == [128, 0, 0, 0]
    assert shared_lengths(first_weighted, [[0, 1]], min_shared=200) == [0]


def test_plan_rejects_bad_groups():
    with pytest.raises(ValueError, match="partition"):
        plan_shard_calls([10, 10], 100, prompt_groups=[[0]], shared=[0])
    with pytest.raises(ValueError, match="continuation"):
        plan_shard_calls([10, 10], 100, prompt_groups=[[0, 1]], shared=[10])
    with pytest.raises(ValueError, match="one value per prompt group"):
        plan_shard_calls([10, 10], 100, prompt_groups=[[0, 1]], shared=None)
    with pytest.raises(ValueError, match="non-negative"):
        plan_shard_calls([10, -1], 100)
    with pytest.raises(ValueError, match="need the prompt groups"):
        plan_shard_calls([10, 10], 100, shared=[5])
    with pytest.raises(ValueError, match="shared length must be >= 0"):
        plan_shard_calls([10, 10], 100, prompt_groups=[[0, 1]], shared=[-1])


def test_plan_rejects_bad_budgets_and_counts():
    for budget in (0, -5, 99.5):
        with pytest.raises(ValueError, match="max_tokens_per_mb must be a positive integer"):
            plan_shard_calls([10, 10], budget)
    with pytest.raises(ValueError, match="min_calls must be an integer >= 0"):
        plan_shard_calls([10, 10], 100, min_calls=-1)
    with pytest.raises(ValueError, match="one entry per shard"):
        plan_calls([[10], [10]], 100, shard_prompt_groups=[[[0]]], shard_shared=[[0], [0]])
    with pytest.raises(ValueError, match="cannot reduce 2"):
        _split_to_count([[CallGroup(rows=(0,), shared=0)], [CallGroup(rows=(1,), shared=0)]], [10, 10], 1)


def test_a_root_longer_than_the_budget_leaves_its_group_unshared():
    calls = plan_shard_calls([200, 210, 220], 150, prompt_groups=[[0, 1, 2]], shared=[160])
    assert not any(call.has_sharing for call in calls)
    assert sorted(row for call in calls for row in call.rows) == [0, 1, 2]


def test_all_pad_row_rides_in_a_call_but_is_never_packed_or_shared():
    calls = plan_shard_calls([0, 100, 110], 1000, prompt_groups=[[0, 1, 2]], shared=[90])
    (call,) = calls
    assert call.empty_rows == (0,)
    assert call.rows == (1, 2)
    assert call.all_rows == (0, 1, 2)
    assert call.groups == (CallGroup(rows=(1, 2), shared=90),)
    assert call.tokens == 90 + 10 + 20


def test_a_planned_call_goes_straight_into_packed_layout_build():
    lengths = [0, 100, 110]
    ids = torch.arange(1, 111).repeat(3, 1)
    mask = torch.zeros(3, 110, dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, :length] = 1
    (call,) = plan_shard_calls(lengths, 1000, prompt_groups=[[0, 1, 2]], shared=[90])
    rows = torch.as_tensor(call.rows)
    groups, shared = call.local_groups()
    layout = PackedLayout.build(mask[rows], groups, shared, input_ids=ids[rows])
    assert layout.num_tokens == call.tokens


@pytest.mark.parametrize("sharing", [False, True])
def test_an_all_pad_row_is_never_split_into_a_call_of_its_own(sharing):
    groups = dict(shard_prompt_groups=[[[0, 1, 2]], [[0], [1], [2]]], shard_shared=[[5], [0, 0, 0]]) if sharing else {}
    plans = plan_calls([[0, 6, 6], [6, 6, 6]], 6, **groups)
    assert [len(plan) for plan in plans] == [3, 3]
    assert all(call.tokens > 0 for plan in plans for call in plan)
    assert [call.is_padding for call in plans[0]] == [False, False, True]
    assert sorted(row for call in plans[0] if not call.is_padding for row in call.all_rows) == [0, 1, 2]
    assert plans[0][-1].is_boundary and plans[1][-1].is_boundary


@pytest.mark.parametrize("lengths", [[150, 0], [0, 150], [150, 0, 120]])
def test_an_all_pad_row_joins_a_call_even_when_every_call_is_over_budget(lengths):
    calls = plan_shard_calls(lengths, 100)
    assert all(call.tokens > 0 and call.rows for call in calls)
    assert sorted(row for call in calls for row in call.all_rows) == list(range(len(lengths)))
    # ``token_budget_groups`` gives the all-pad row a call of its own, one with nothing to run.
    oracle = token_budget_microbatch_groups(_batch(lengths), 100)
    assert len(oracle) == len(calls) + 1
    assert all(len(call.empty_rows) <= 1 for call in calls) and sum(len(c.empty_rows) for c in calls) == 1


def test_no_budget_balances_tokens_over_exactly_min_calls():
    plans = plan_calls([[100] * 16, [700] + [100] * 9], None, min_calls=4)
    assert [len(plan) for plan in plans] == [4, 4]
    assert [call.tokens for call in plans[0]] == [400] * 4
    assert sorted(call.tokens for call in plans[1]) == [300, 300, 300, 700]
    assert not any(call.is_padding for plan in plans for call in plan)


def test_no_budget_splits_one_shared_group_evenly():
    lengths = [100 + row for row in range(16)]
    (plan,) = plan_calls([lengths], None, shard_prompt_groups=[[list(range(16))]], shard_shared=[[90]], min_calls=4)
    assert [len(call.rows) for call in plan] == [4, 4, 4, 4]
    assert not any(call.is_padding for call in plan)
    assert all(call.has_sharing for call in plan)
    assert max(call.tokens for call in plan) <= 1.15 * min(call.tokens for call in plan)


def test_no_budget_halves_of_one_group_in_the_same_call_share_their_root_again():
    # Unshared, the two cheapest rows would sit together in a 24-token call; as a group they cost 2 + 6 + 14.
    plan = plan_shard_calls([8, 29, 22, 16], None, prompt_groups=[[0, 1, 2, 3]], shared=[2], min_calls=3)
    assert [(call.rows, call.tokens) for call in plan] == [((1,), 29), ((2,), 22), ((0, 3), 22)]
    assert [group.shared for group in plan[-1].groups] == [2]


def test_no_budget_cuts_a_dominant_shared_group_so_no_call_is_wider_than_unshared():
    lengths = [1100] * 16 + [1000] * 3
    groups = [list(range(16)), [16], [17], [18]]
    (shared,) = plan_calls([lengths], None, shard_prompt_groups=[groups], shard_shared=[[100, 0, 0, 0]], min_calls=4)
    (unshared,) = plan_calls([lengths], None, min_calls=4)
    assert len(shared) == 4
    assert max(call.tokens for call in shared) <= max(call.tokens for call in unshared)
    assert sum(call.has_sharing for call in shared) >= 3


def test_a_budgeted_split_of_one_shared_group_comes_out_even_too():
    lengths = [100] * 12
    calls = plan_shard_calls(lengths, 10_000, prompt_groups=[list(range(12))], shared=[90], min_calls=3)
    assert sorted(len(call.rows) for call in calls) == [4, 4, 4]


def test_a_budgeted_split_with_other_splittable_calls_cuts_one_group_in_two():
    # Two shared groups of 130 unique tokens in a 140 budget: a third call cuts one of them, not both.
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    calls = plan_shard_calls([100] * 8, 140, prompt_groups=groups, shared=[90, 90], min_calls=3)
    assert sorted(len(call.rows) for call in calls) == [2, 2, 4]
    assert all(call.tokens <= 140 for call in calls)
    assert all(group.shared == 90 for call in calls for group in call.groups if len(group.rows) > 1)


def test_no_budget_splits_a_shared_group_and_pads_only_when_nothing_is_left_to_split():
    plans = plan_calls(
        [[100, 110, 120, 0], [50]],
        None,
        shard_prompt_groups=[[[0, 1, 2], [3]], [[0]]],
        shard_shared=[[90, 0], [0]],
        min_calls=3,
    )
    assert [call.is_padding for call in plans[0]] == [False, False, False]
    assert all(call.tokens > 0 for call in plans[0])
    assert [call.is_padding for call in plans[1]] == [False, True, True]


def test_no_budget_orders_every_shard_by_one_request_wide_scale():
    # Calls {100} (100 tokens, attention 10000) and {40, 40, 40} (120 tokens, attention 4800): alone the shard weighs
    # tokens by its own 220, so the long row goes first; beside a 1000-token shard, tokens weigh more and it goes last.
    short, wide = [100, 40, 40, 40], [500, 500]
    (alone,) = plan_calls([short], None, min_calls=2)
    assert [call.rows for call in alone] == [(0,), (1, 2, 3)]
    together = plan_calls([short, wide], None, min_calls=2)
    assert [call.rows for call in together[0]] == [(1, 2, 3), (0,)]
    assert [call.rows for call in together[1]] == [(0,), (1,)]


def test_no_budget_needs_a_call_count():
    with pytest.raises(ValueError, match="min_calls"):
        plan_shard_calls([5, 5], None)


def test_a_shard_of_only_all_pad_rows_is_refused():
    with pytest.raises(ValueError, match="all-pad"):
        plan_shard_calls([0, 0], 100)
    with pytest.raises(ValueError, match="all-pad"):
        plan_calls([[0, 0], [6, 6]], 100)
