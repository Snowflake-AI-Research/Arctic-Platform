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

from arctic_platform.common import call_plan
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


@pytest.fixture(autouse=True)
def _log_again():
    """The planner logs each of these once per process; a test that looks for a line needs it to log again."""
    call_plan._WARNED_ACCUMULATION.clear()
    call_plan._WARNED_SHARING_OFF.clear()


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
    with pytest.raises(ValueError, match="max_token_len_per_gpu must be a positive integer"):
        call_budget(CallPlanSettings(), {"max_token_len_per_gpu": 0})
    with pytest.raises(ValueError, match="max_token_len_per_gpu must be a positive integer"):
        call_budget(CallPlanSettings(), {"max_token_len_per_gpu": 2048.5})
    with pytest.raises(ValueError, match="max_tokens_per_mb must be a positive integer"):
        CallPlanSettings(max_tokens_per_mb=0)
    with pytest.raises(ValueError, match="max_tokens_per_mb must be a positive integer"):
        CallPlanSettings(max_tokens_per_mb=4096.5)
    with pytest.raises(ValueError, match="prefix_chunk must be a positive integer"):
        CallPlanSettings(prefix_sharing=True, prefix_chunk=0)
    with pytest.raises(ValueError, match="min_shared must be a positive integer"):
        CallPlanSettings(prefix_sharing=True, min_shared=0)
    for steps in (0, 2.5):
        with pytest.raises(ValueError, match="gradient_accumulation_steps must be a positive integer"):
            CallPlanSettings(gradient_accumulation_steps=steps, max_tokens_per_mb=4096)


def test_a_sequence_parallel_job_scales_the_requests_per_gpu_budget_but_not_its_own():
    assert call_budget(CallPlanSettings(sequence_parallel_size=2), {"max_token_len_per_gpu": 2048}) == (4096, 0)
    assert call_budget(CallPlanSettings(sequence_parallel_size=1), {"max_token_len_per_gpu": 2048}) == (2048, 0)
    assert call_budget(CallPlanSettings(max_tokens_per_mb=4096, sequence_parallel_size=4), {}) == (4096, 0)
    assert call_budget(CallPlanSettings(sequence_parallel_size=2, gradient_accumulation_steps=3), {}) == (None, 3)
    for bad in (0, 2.5):
        with pytest.raises(ValueError, match="sequence_parallel_size must be a positive integer"):
            CallPlanSettings(sequence_parallel_size=bad)


def test_a_job_budget_that_overrides_gas_says_so(caplog):
    with caplog.at_level("WARNING", logger="arctic_platform.common.call_plan"):
        settings = CallPlanSettings(gradient_accumulation_steps=3, max_tokens_per_mb=2048)
    assert call_budget(settings, {}) == (2048, 0)
    assert "gradient_accumulation_steps=3 is not used: mb_spec.max_tokens_per_mb=2048" in caplog.text


def test_a_request_budget_that_overrides_gas_says_so(caplog):
    with caplog.at_level("WARNING", logger="arctic_platform.common.call_plan"):
        assert call_budget(CallPlanSettings(gradient_accumulation_steps=7), {"max_token_len_per_gpu": 1531}) == (
            1531,
            0,
        )
    assert "gradient_accumulation_steps=7 is not used" in caplog.text


def test_a_varying_request_budget_warns_once_per_gas(caplog):
    settings = CallPlanSettings(gradient_accumulation_steps=5)
    with caplog.at_level("WARNING", logger="arctic_platform.common.call_plan"):
        for budget in (1000, 2000, 3000):
            call_budget(settings, {"max_token_len_per_gpu": budget})
    assert caplog.text.count("gradient_accumulation_steps=5 is not used") == 1


@pytest.mark.parametrize("bad", [True, float("inf"), float("nan"), "abc", [1], {"a": 1}])
def test_a_budget_that_is_not_an_integer_names_its_field(bad):
    with pytest.raises(ValueError, match="max_token_len_per_gpu must be a positive integer"):
        call_budget(CallPlanSettings(), {"max_token_len_per_gpu": bad})


def test_a_shard_that_shares_nothing_says_why_once(caplog):
    batch = _verl_batch([[1, 2, 3], [1, 2, 3]], [[4], [5]])
    with caplog.at_level("WARNING", logger="arctic_platform.common.call_plan"):
        for _ in range(2):
            assert shard_sharing({**batch, "pixel_values": torch.zeros(4, 8)}, SHARING) == (None, None)
    assert caplog.text.count("the shard carries media leaves") == 1


def test_group_ids_or_prompts_that_do_not_match_the_rows_share_nothing():
    batch = _verl_batch([[1, 2, 3], [1, 2, 3]], [[4], [5]])
    wrong_ids = {**batch, "prompts": torch.zeros(2, 0, dtype=torch.long), "prompt_group_ids": torch.tensor([0, 0, 1])}
    assert shard_sharing(wrong_ids, SHARING) == (None, None)
    short_prompts = {**batch, "prompts": batch["prompts"][:1]}
    assert batch_prompt_groups(short_prompts) is None


def test_a_nested_rl_shard_plans_like_a_flat_one():
    flat = _verl_batch([[1, 2, 3, 4], [1, 2, 3, 4]], [[5, 6], [7, 8]])
    nested = {"context": flat}
    assert shard_sharing(nested, SHARING) == shard_sharing(flat, SHARING)
    assert shard_sharing(flat, SHARING)[1] == [3]
    assert first_weighted_positions(nested) == first_weighted_positions(flat)
    assert batch_prompt_groups(nested) == batch_prompt_groups(flat)


def test_a_top_level_none_does_not_hide_the_nested_tensor():
    flat = _verl_batch([[1, 2, 3, 4], [1, 2, 3, 4]], [[5, 6], [7, 8]])
    ids = torch.tensor([0, 0])
    nested = {"attention_mask": None, "prompt_group_ids": None, "context": {**flat, "prompt_group_ids": ids}}
    assert shard_sharing(nested, SHARING) == shard_sharing({**flat, "prompt_group_ids": ids}, SHARING)
    assert batch_prompt_groups(nested) == [[0, 1]]


def test_rows_whose_prompts_are_not_leading_say_why(caplog):
    prompts = torch.tensor([[0, 0, 11, 12, 13]] * 2)
    batch = {
        "input_ids": torch.tensor([[11, 12, 13, 30, 31, 0], [11, 12, 13, 40, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]]),
        "prompts": prompts,
        "prompt_group_ids": torch.tensor([0, 0]),
    }
    with caplog.at_level("WARNING", logger="arctic_platform.common.call_plan"):
        assert first_weighted_positions(batch) == [0, 0]
    assert "not the leading columns of its input_ids" in caplog.text


def test_prefix_sharing_must_be_a_bool():
    for bad in ("false", 1, None):
        with pytest.raises(ValueError, match="prefix_sharing must be a bool"):
            CallPlanSettings(prefix_sharing=bad)


def test_a_nested_request_plans_its_lengths_and_sharing_from_the_same_tensors():
    flat = _verl_batch([[1, 2, 3, 4], [1, 2, 3, 4]], [[5, 6], [7, 8]])
    nested = {"attention_mask": None, "context": {**flat, "prompt_group_ids": torch.tensor([0, 0])}}
    (plan,) = plan_request_calls([nested], {"max_token_len_per_gpu": 100}, SHARING)
    assert any(call.has_sharing for call in plan)


def test_a_job_budget_warning_is_not_repeated_for_the_same_settings(caplog):
    with caplog.at_level("WARNING", logger="arctic_platform.common.call_plan"):
        for _ in range(3):
            CallPlanSettings(gradient_accumulation_steps=4, max_tokens_per_mb=512)
    assert caplog.text.count("gradient_accumulation_steps=4 is not used") == 1


def test_a_batch_with_ids_but_no_mask_or_positions_still_gives_its_groups():
    ids = torch.tensor([0, 0, 1])
    assert batch_prompt_groups({"prompt_group_ids": ids}) == [[0, 1], [2]]


def test_first_weighted_position_is_the_last_prompt_token_or_the_first_loss_cell():
    batch = _verl_batch([[5, 6, 7], [5, 6]], [[8, 9], [8]])
    assert first_weighted_positions(batch) == [2, 1]
    loss_mask = torch.zeros_like(batch["attention_mask"])
    loss_mask[0, 1] = 1
    assert first_weighted_positions({**batch, "loss_mask": loss_mask}) == [1, 1]
    # Any [B, S] *_mask is a loss mask, as pack_with_layout reads it.
    assert first_weighted_positions({**batch, "completion_mask": loss_mask}) == [1, 1]
    assert first_weighted_positions({**batch, "attention_mask_copy": loss_mask}) == [2, 1]
    # A [B, S, K] loss mask counts a cell when any of its entries is nonzero, as the packer checks it.
    per_vocab = torch.zeros(*loss_mask.shape, 3)
    per_vocab[0, 1, 2] = 1
    assert first_weighted_positions({**batch, "loss_mask": per_vocab}) == [1, 1]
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


def test_a_shard_with_media_or_multi_axis_positions_shares_nothing():
    prompt = list(range(10, 20))
    batch = _verl_batch([prompt, prompt, [1, 2, 3]], [[30, 31], [40], [50]])
    assert shard_sharing({**batch, "pixel_values": torch.zeros(4, 8)}, SHARING) == (None, None)
    mask = batch["attention_mask"]
    positions = ((mask.cumsum(-1) - 1).clamp(min=0) * mask).expand(3, -1, -1)
    assert shard_sharing({**batch, "position_ids": positions}, SHARING) == (None, None)
    (plan,) = plan_request_calls(
        [{**batch, "pixel_values": torch.zeros(4, 8)}], {"max_token_len_per_gpu": 100}, SHARING
    )
    assert not any(call.has_sharing for call in plan)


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
    # A list of microbatches takes the worker's loop, which is no way around the refusal.
    listed = {"batch": [dict(batch)], "meta": {"zorro_train_enable": True}, "processing": {"loss_fn": "ap_grpo"}}
    with pytest.raises(ValueError, match="zorro_train_enable"):
        _split_batch(listed, 2, call_plan=SHARING)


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


def test_a_fractional_job_budget_is_refused_not_truncated():
    from arctic_platform.common.deepspeed_worker import _job_max_tokens_per_mb

    budget = _job_max_tokens_per_mb({"training_config": {"mb_spec": {"max_tokens_per_mb": 24.5}}})
    assert budget == 24.5
    with pytest.raises(ValueError, match="max_tokens_per_mb"):
        CallPlanSettings(max_tokens_per_mb=budget)
