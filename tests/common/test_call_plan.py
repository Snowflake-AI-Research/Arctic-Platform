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

"""The request-wide model-call plan: budget, sharing, and every shard's call schedule."""

import pytest
import torch
from torch import nn

from arctic_platform.common.call_plan import CALL_PLAN_KEY
from arctic_platform.common.call_plan import CallPlanSettings
from arctic_platform.common.call_plan import batch_prompt_groups
from arctic_platform.common.call_plan import call_budget
from arctic_platform.common.call_plan import first_weighted_positions
from arctic_platform.common.call_plan import plan_request_calls
from arctic_platform.common.call_plan import request_prompt_group_ids
from arctic_platform.common.call_plan import require_unpacked_request
from arctic_platform.common.call_plan import shard_sharing
from arctic_platform.common.packing import prefix_sharing_alignment
from arctic_platform.common.packing.layout import PREFIX_ALIGNMENT_ATTR
from arctic_platform.common.utils.batch import _split_batch

SHARING = CallPlanSettings(prefix_sharing=True)


def _verl_batch(prompts, responses):
    """verl's layout: prompts left-padded to one width, responses right-padded after them."""
    prompt_width = max(len(prompt) for prompt in prompts)
    response_width = max(len(response) for response in responses)
    rows = len(prompts)
    prompt_ids = torch.zeros(rows, prompt_width, dtype=torch.long)
    response_ids = torch.zeros(rows, response_width, dtype=torch.long)
    mask = torch.zeros(rows, prompt_width + response_width, dtype=torch.long)
    for row, (prompt, response) in enumerate(zip(prompts, responses)):
        prompt_ids[row, prompt_width - len(prompt) :] = torch.tensor(prompt)
        response_ids[row, : len(response)] = torch.tensor(response)
        mask[row, prompt_width - len(prompt) : prompt_width + len(response)] = 1
    return {
        "input_ids": torch.cat([prompt_ids, response_ids], dim=1),
        "attention_mask": mask,
        "prompts": prompt_ids,
        "responses": response_ids,
    }


def test_budget_is_the_job_budget_then_the_request_budget_then_gas_calls():
    assert call_budget(CallPlanSettings(max_tokens_per_mb=4096), {"max_token_len_per_gpu": 2048}) == (4096, 0)
    assert call_budget(CallPlanSettings(), {"max_token_len_per_gpu": 2048}) == (2048, 0)
    assert call_budget(CallPlanSettings(gradient_accumulation_steps=3), {}) == (None, 3)
    with pytest.raises(ValueError, match="max_token_len_per_gpu must be positive"):
        call_budget(CallPlanSettings(), {"max_token_len_per_gpu": 0})
    with pytest.raises(ValueError, match="max_tokens_per_mb must be positive"):
        CallPlanSettings(max_tokens_per_mb=0)
    with pytest.raises(ValueError, match="prefix_chunk must be positive"):
        CallPlanSettings(prefix_sharing=True, prefix_chunk=0)
    with pytest.raises(ValueError, match="at least 1"):
        CallPlanSettings(gradient_accumulation_steps=0, max_tokens_per_mb=4096)


def test_first_weighted_position_is_the_last_prompt_token_or_the_first_loss_cell():
    batch = _verl_batch([[5, 6, 7], [5, 6]], [[8, 9], [8]])
    assert first_weighted_positions(batch) == [2, 1]
    loss_mask = torch.zeros_like(batch["attention_mask"])
    loss_mask[0, 1] = 1
    assert first_weighted_positions({**batch, "loss_mask": loss_mask}) == [1, 1]
    # Any [B, S] *_mask is a loss mask, as pack_with_layout reads it.
    assert first_weighted_positions({**batch, "completion_mask": loss_mask}) == [1, 1]
    assert first_weighted_positions({**batch, "attention_mask_copy": loss_mask}) == [2, 1]
    del batch["prompts"]
    assert first_weighted_positions(batch) is None
    # One before the first scored label: right for shifted labels, one token short for aligned ones.
    labels = torch.full_like(batch["attention_mask"], -100)
    labels[0, 3] = 8
    labels[1, 2] = 8
    assert first_weighted_positions({**batch, "labels": labels}) == [2, 0]


def test_prompt_groups_come_from_group_ids_else_identical_prompts():
    batch = _verl_batch([[1, 2], [1, 2], [3], [1, 2]], [[4], [5], [6], [7]])
    assert batch_prompt_groups(batch) == [[0, 1, 3], [2]]
    ids = torch.tensor([7, 8, 7, 8])
    assert batch_prompt_groups({**batch, "prompt_group_ids": ids}) == [[0, 2], [1, 3]]
    assert request_prompt_group_ids(batch).tolist() == [0, 0, 1, 0]
    assert batch_prompt_groups({"attention_mask": batch["attention_mask"]}) is None
    # Ids that are not one per row name no groups, as the DP cut reads them; the prompts decide instead.
    assert batch_prompt_groups({**batch, "prompt_group_ids": torch.tensor([7, 8])}) == [[0, 1, 3], [2]]
    assert batch_prompt_groups({"attention_mask": batch["attention_mask"], "prompt_group_ids": ids}) == [
        [0, 2],
        [1, 3],
    ]


def test_zero_width_prompts_name_no_groups_and_no_read_positions():
    # TRL's wire shape: [B, 0] prompts beside a [B, S] loss mask.
    mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]])
    batch = {"input_ids": torch.ones_like(mask), "attention_mask": mask, "prompts": mask[:, :0]}
    assert batch_prompt_groups(batch) is None
    loss_mask = torch.zeros_like(mask)
    loss_mask[:, 2:] = 1
    with_ids = {**batch, "loss_mask": loss_mask, "prompt_group_ids": torch.tensor([0, 0, 1])}
    assert first_weighted_positions(with_ids) == [2, 2, 2]
    assert shard_sharing(with_ids, SHARING) == ([[0, 1], [2]], [2, 0])


def test_a_packed_request_is_refused():
    require_unpacked_request({"max_token_len_per_gpu": 8})
    with pytest.raises(ValueError, match="cu_seqlens"):
        require_unpacked_request({"cu_seqlens": [0, 4]})


def test_a_group_shares_its_agreed_unread_prefix_rounded_to_the_chunk():
    prompt = list(range(10, 20))
    batch = _verl_batch([prompt, prompt, [1, 2, 3]], [[30, 31], [40], [50]])
    assert shard_sharing(batch, SHARING) == ([[0, 1], [2]], [9, 0])
    assert shard_sharing(batch, CallPlanSettings(prefix_sharing=True, prefix_chunk=4)) == ([[0, 1], [2]], [8, 0])
    assert shard_sharing(batch, CallPlanSettings(prefix_sharing=True, min_shared=10)) == ([[0, 1], [2]], [0, 0])
    ids = torch.tensor([0, 0, 1])
    disagree = _verl_batch([prompt, prompt[:4] + [99] + prompt[5:], [1, 2, 3]], [[30], [40], [50]])
    assert shard_sharing({**disagree, "prompt_group_ids": ids}, SHARING) == ([[0, 1], [2]], [4, 0])


@pytest.mark.parametrize("key", ["position_ids", "routed_experts", "inputs_embeds"])
def test_a_group_shares_only_the_prefix_its_positions_routes_and_embeddings_agree_on(key):
    prompt = list(range(10, 20))
    batch = _verl_batch([prompt, prompt, [1, 2, 3]], [[30, 31], [40], [50]])
    mask = batch["attention_mask"]
    positions = (mask.cumsum(-1) - 1).clamp(min=0) * mask
    agreeing = {
        "position_ids": positions,
        "routed_experts": positions[..., None, None].expand(-1, -1, 2, 3),
        "inputs_embeds": positions[..., None].expand(-1, -1, 4).float(),
    }[key]
    assert shard_sharing({**batch, key: agreeing}, SHARING) == ([[0, 1], [2]], [9, 0])
    value = agreeing.clone()
    if key == "position_ids":
        value[1, mask[1].nonzero()[6:].flatten()] += 1
    elif key == "routed_experts":
        value[1, mask[1].nonzero()[6, 0], 1, 2] = 99
    else:
        value[1, mask[1].nonzero()[6, 0], 2] = 99
    assert shard_sharing({**batch, key: value}, SHARING) == ([[0, 1], [2]], [6, 0])


def test_prompts_that_are_not_the_leading_columns_leave_the_row_reading_from_its_start():
    # Left-aligned rows: the prompt starts at column 0, so ``prompts`` no longer says where it ends.
    prompts = torch.tensor([[0, 0, 11, 12, 13]] * 2)
    batch = {
        "input_ids": torch.tensor([[11, 12, 13, 30, 31, 0], [11, 12, 13, 40, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]]),
        "prompts": prompts,
        "prompt_group_ids": torch.tensor([0, 0]),
    }
    assert first_weighted_positions(batch) == [0, 0]
    assert shard_sharing(batch, SHARING) == ([[0, 1]], [0])


def test_an_all_pad_row_leaves_its_group_sharing_to_the_rows_with_tokens():
    prompt = list(range(10, 20))
    batch = _verl_batch([prompt, prompt, prompt], [[30], [40], [50]])
    batch["attention_mask"][1] = 0
    assert shard_sharing(batch, SHARING) == ([[0, 1, 2]], [9])
    batch["attention_mask"][2] = 0
    assert shard_sharing(batch, SHARING) == ([[0, 1, 2]], [0])


def test_identical_rows_that_nothing_reads_keep_a_continuation_each():
    tokens = torch.arange(1, 11).repeat(2, 1)
    batch = {
        "input_ids": tokens,
        "attention_mask": torch.ones_like(tokens),
        "loss_mask": torch.zeros_like(tokens),
        "prompt_group_ids": torch.tensor([0, 0]),
    }
    assert shard_sharing(batch, SHARING) == ([[0, 1]], [9])
    (plan,) = plan_request_calls([batch], {"max_token_len_per_gpu": 100}, SHARING)
    assert [call.tokens for call in plan] == [11]


def test_request_plan_gives_every_shard_gas_calls_without_a_budget():
    shards = [_verl_batch([[1, 2]] * 3, [[3], [4], [5, 6]]), _verl_batch([[7]], [[8]])]
    plans = plan_request_calls(shards, {}, CallPlanSettings(gradient_accumulation_steps=2))
    assert [len(plan) for plan in plans] == [2, 2]
    assert [call.is_padding for call in plans[1]] == [False, True]
    assert sorted(row for call in plans[0] for row in call.rows) == [0, 1, 2]
    assert not any(call.has_sharing for plan in plans for call in plan)


def test_request_plan_reads_row_lengths_off_position_ids_when_there_is_no_attention_mask():
    positions = torch.tensor([[0, 1, 2, 3, 0, 0], [0, 1, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5]])
    plans = plan_request_calls([{"position_ids": positions}], {"max_token_len_per_gpu": 6}, CallPlanSettings())
    assert sorted(call.tokens for call in plans[0]) == [6, 6]


def test_request_plan_balances_a_shared_prompt_over_gas_calls_without_a_budget():
    prompt = list(range(1, 9))
    shards = [_verl_batch([prompt] * 16, [[20 + row] for row in range(16)])]
    plans = plan_request_calls(shards, {}, CallPlanSettings(gradient_accumulation_steps=4, prefix_sharing=True))
    assert [len(call.rows) for call in plans[0]] == [4] * 4
    assert not any(call.is_padding for call in plans[0])


def test_request_plan_balances_tokens_over_gas_calls_without_a_budget():
    shards = [_verl_batch([[1, 2]] * 16, [[3, 4]] * 16)]
    plans = plan_request_calls(shards, {}, CallPlanSettings(gradient_accumulation_steps=4))
    assert [call.tokens for call in plans[0]] == [16] * 4


def test_request_plan_shares_prompts_within_the_budget():
    prompt = list(range(1, 9))
    shards = [_verl_batch([prompt] * 4, [[20], [21], [22], [23]]), _verl_batch([[1]], [[2]])]
    plans = plan_request_calls(shards, {"max_token_len_per_gpu": 16}, SHARING)
    assert [len(plan) for plan in plans] == [1, 1]
    assert plans[0][0].has_sharing and plans[0][0].tokens == 7 + 4 * 2
    unshared = plan_request_calls(shards, {"max_token_len_per_gpu": 16}, CallPlanSettings())
    assert [len(plan) for plan in unshared] == [4, 4]


def _request(batch, **meta):
    return {"batch": dict(batch), "meta": meta, "processing": {"loss_fn": "ap_grpo"}}


def test_split_batch_attaches_one_plan_per_shard_only_when_given_settings():
    batch = _verl_batch([[1, 2], [3], [4, 5, 6], [7]], [[8], [9, 10], [11], [12, 13, 14]])
    shards, _ = _split_batch(_request(batch, balance_batch=False), 2)
    assert all(CALL_PLAN_KEY not in shard for shard in shards)
    shards, _ = _split_batch(_request(batch, balance_batch=False), 2, call_plan=CallPlanSettings())
    assert [len(shard[CALL_PLAN_KEY]) for shard in shards] == [1, 1]
    for shard in shards:
        rows = shard["batch"]["input_ids"].shape[0]
        assert sorted(row for call in shard[CALL_PLAN_KEY] for row in call.rows) == list(range(rows))


def test_split_batch_leaves_zorro_requests_unplanned_and_refuses_them_on_a_sharing_job():
    batch = _verl_batch([[1, 2], [1, 2]], [[3], [4]])
    request = _request(batch, balance_batch=False, zorro_train_enable=True)
    shards, _ = _split_batch(request, 2, call_plan=CallPlanSettings())
    assert all(CALL_PLAN_KEY not in shard for shard in shards)
    with pytest.raises(ValueError, match="zorro_train_enable"):
        _split_batch(_request(batch, balance_batch=False, zorro_train_enable=True), 2, call_plan=SHARING)
    with pytest.raises(ValueError, match="must be a bool"):
        _split_batch(_request(batch, balance_batch=False, zorro_train_enable=1), 2, call_plan=CallPlanSettings())


def test_sharing_job_keeps_each_prompt_group_on_one_shard():
    prompts = [[1, 2, 3]] * 2 + [[4, 5]] * 2 + [[6]] * 2 + [[7, 8, 9, 10]] * 2
    responses = [[11] * n for n in (1, 9, 2, 8, 3, 7, 4, 6)]
    unshared, _ = _split_batch(_request(_verl_batch(prompts, responses)), 2, call_plan=CallPlanSettings())
    assert any(len(rows) == 1 for shard in unshared for rows in batch_prompt_groups(shard["batch"]))
    shards, _ = _split_batch(_request(_verl_batch(prompts, responses)), 2, call_plan=SHARING)
    for shard in shards:
        groups = batch_prompt_groups(shard["batch"])
        assert all(len(rows) == 2 for rows in groups)
        assert any(call.has_sharing for call in shard[CALL_PLAN_KEY])


class _GatedDeltaNet(nn.Module):
    def __init__(self, chunk, kernel):
        super().__init__()
        setattr(self, PREFIX_ALIGNMENT_ATTR, (chunk, kernel - 1))


class _Attention(nn.Module):
    pass


def test_alignment_is_every_mixers_chunk_and_longest_minimum():
    assert prefix_sharing_alignment(nn.Sequential(_Attention())) == (None, 1)
    model = nn.Sequential(_GatedDeltaNet(64, 4), _Attention(), _GatedDeltaNet(48, 6))
    assert prefix_sharing_alignment(model) == (192, 5)


def _token_aligned_mask(batch, key="response_mask"):
    """verl's mask: nonzero on each response token itself."""
    mask = batch["attention_mask"].clone()
    mask[:, : batch["prompts"].shape[1]] = 0
    return {**batch, key: mask}


def test_a_declared_frame_finds_the_first_read_position_from_the_mask_alone():
    batch = _token_aligned_mask(_verl_batch([[5, 6, 7], [5, 6]], [[8, 9], [8]]))
    with_prompts = first_weighted_positions(batch)
    assert with_prompts == [2, 1]
    # With no declared frame and no prompts the mask is read as predict-next: one position late for verl.
    without = {key: value for key, value in batch.items() if key != "prompts"}
    assert first_weighted_positions(without) == [3, 2]
    # Declared token-aligned, the read position is one before the first marked token.
    assert first_weighted_positions(without, "token_aligned") == with_prompts
    # Declared predict-next, the mask is already on the logits, so the prompt rule is not needed or applied.
    moved = {**without, "response_mask": torch.roll(batch["response_mask"], -1, dims=1)}
    assert first_weighted_positions(moved, "predict_next") == with_prompts
    assert first_weighted_positions({**batch, "response_mask": moved["response_mask"]}, "predict_next") == with_prompts


def test_a_token_aligned_row_with_no_marked_token_reads_nothing_and_a_first_token_reads_the_first():
    batch = _token_aligned_mask(_verl_batch([[5, 6, 7], [5, 6]], [[8, 9], [8]]))
    mask = batch["response_mask"].clone()
    mask[1] = 0
    batch = {**batch, "response_mask": mask}
    assert first_weighted_positions({k: v for k, v in batch.items() if k != "prompts"}, "token_aligned") == [2, 3]
    first_cell = torch.zeros_like(mask)
    first_cell[:, 0] = 1
    batch = {**batch, "response_mask": first_cell}
    # Row 0's column 0 is its first token (nothing scores it, so it reads position 0); row 1's is padding.
    assert first_weighted_positions({k: v for k, v in batch.items() if k != "prompts"}, "token_aligned") == [0, 3]


def test_a_request_declares_its_frame_on_meta_and_the_planner_shares_one_token_less_than_the_legacy_guess():
    prompt = list(range(10, 20))
    batch = _token_aligned_mask(_verl_batch([prompt, prompt, [1, 2, 3]], [[30, 31], [40], [50]]))
    batch = {key: value for key, value in batch.items() if key != "prompts"}
    batch["prompt_group_ids"] = torch.tensor([0, 0, 1])
    meta = {"max_token_len_per_gpu": 100}
    legacy = shard_sharing(batch, SHARING)
    declared = shard_sharing(batch, SHARING, "token_aligned")
    # Read as predict-next, the first response token (column 10) puts the boundary on the logit that scores it.
    assert legacy[1][0] == 10 and declared[1][0] == 9
    (plan,) = plan_request_calls([batch], {**meta, "loss_frame": "token_aligned"}, SHARING)
    assert [call.local_groups()[1] for call in plan if call.has_sharing] == [[9, 0]]
    assert sum(call.has_sharing for call in plan) == 1
    (plan_legacy,) = plan_request_calls([batch], meta, SHARING)
    assert [call.tokens for call in plan] != [call.tokens for call in plan_legacy]
    with pytest.raises(ValueError, match="loss_frame must be one of"):
        plan_request_calls([batch], {**meta, "loss_frame": "bogus"}, SHARING)


def test_a_declared_frame_with_prompts_present_reads_the_mask_not_the_prompt_rule():
    prompt = list(range(10, 20))
    batch = _token_aligned_mask(_verl_batch([prompt, prompt], [[30, 31, 32], [40, 41, 42]]))
    batch["prompt_group_ids"] = torch.tensor([0, 0])
    # The first response token is not marked: the loss starts at the second one.
    late = batch["response_mask"].clone()
    late[:, 10] = 0
    batch["response_mask"] = late
    meta = {"max_token_len_per_gpu": 100}
    (legacy,) = plan_request_calls([batch], meta, SHARING)
    (declared,) = plan_request_calls([batch], {**meta, "loss_frame": "token_aligned"}, SHARING)
    # Legacy with prompts reads the last prompt token (9); declared reads the logit before the first marked token (10).
    assert legacy[0].local_groups()[1] == [9] and declared[0].local_groups()[1] == [10]


def test_a_declared_predict_next_request_with_prompts_present_does_not_apply_the_prompt_rule():
    prompt = list(range(10, 20))
    batch = _token_aligned_mask(_verl_batch([prompt, prompt], [[30, 31, 32], [40, 41, 42]]))
    # The predict-next mask is the token-aligned one a column left, and it skips the first response token's logit.
    mask = torch.roll(batch["response_mask"], -1, dims=1)
    mask[:, 9] = 0
    batch["response_mask"] = mask
    # Undeclared, the last prompt token (9) is counted as read because `prompts` is present; declared, only the mask is.
    assert first_weighted_positions(batch) == [9, 9]
    assert first_weighted_positions(batch, "predict_next") == [10, 10]
