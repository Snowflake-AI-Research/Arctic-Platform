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

"""Vocabulary ``action_masks`` on planned calls: each call packs its own rows' masks, or the request is refused."""

from types import SimpleNamespace

import pytest
import torch

from arctic_platform.common.packing import plan_calls
from arctic_platform.common.packing import shared_lengths
from arctic_platform.model.implementations.gpu.action_masks import action_mask_entries
from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries
from arctic_platform.model.implementations.gpu.lm_head import enable_chunked_lm_head_logprobs
from arctic_platform.rl.processors.execute import _take_row_action_masks
from arctic_platform.rl.processors.execute import execute_calls

VOCAB = 16
PROCESSING = {"loss_fn": None, "post": [], "config": {}}
META = {"pad_token_id": 0}
# Left-padded rows of 5, 3, 4 and 6 valid tokens.
VALID = torch.tensor(
    [
        [0, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
    ]
)


class _TokenwiseLM(torch.nn.Module):
    """No attention, so a row scores the same in any packed call as alone."""

    def __init__(self) -> None:
        super().__init__()

        class _Backbone(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(VOCAB, 4)

            def forward(self, input_ids=None, **_kwargs):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))

        self.model = _Backbone()
        self.lm_head = torch.nn.Linear(4, VOCAB, bias=False)
        self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace())

    def forward(self, input_ids=None, **_kwargs):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids=input_ids).last_hidden_state))


class _Engine:
    global_rank = 0

    def __init__(self):
        torch.manual_seed(0)
        self.module = _TokenwiseLM()
        enable_chunked_lm_head_logprobs(self.module, token_chunk_size=2, vocab_chunk_size=5, fp32_lm_head=True)
        self.calls: list[dict] = []
        self.logprobs: list[torch.Tensor] = []

    def __call__(self, *args, **kwargs):
        self.calls.append(dict(kwargs))
        out = self.module(input_ids=kwargs["input_ids"], labels=kwargs["labels"], **_mask_kwargs(kwargs))
        self.logprobs.append(out["logprobs"])
        return out

    def train(self):
        pass

    def eval(self):
        pass


def _mask_kwargs(kwargs: dict) -> dict:
    return {key: kwargs[key] for key in ("action_masks", "dss_compute_logprobs") if key in kwargs}


def _shard(row_masks, **extra) -> dict:
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(1, VOCAB, VALID.shape, generator=generator) * VALID
    labels = torch.full_like(ids, -100)
    for row in range(VALID.shape[0]):
        cols = VALID[row].nonzero().flatten()
        labels[row, cols[:-1]] = ids[row, cols[1:]]
    return {
        "input_ids": ids,
        "attention_mask": VALID.clone(),
        "position_ids": (VALID.cumsum(1) - 1).clamp(min=0) * VALID,
        "labels": labels,
        "action_masks": row_masks,
        "dss_compute_logprobs": True,
        **extra,
    }


def _row_tokens(batch: dict, row: int) -> list[int]:
    return batch["input_ids"][row][VALID[row].bool()].tolist()


def _allowing_own_tokens(batch: dict, row: int, positions: list[int]) -> dict:
    """A mask whose set at each position allows the token the row holds there, plus one other."""
    tokens = _row_tokens(batch, row)
    entries = [(p, True, (tokens[p], (tokens[p] % (VOCAB - 1)) + 1)) for p in positions]
    return action_masks_from_entries(seq_len=len(tokens), vocab_size=VOCAB, entries=entries)


def _two_call_plan():
    (plan,) = plan_calls([[int(n) for n in VALID.sum(1)]], 9)
    assert len(plan) == 2
    return plan


def _execute(batch, plan, meta=META):
    engine = _Engine()
    execute_calls(engine, batch, meta, PROCESSING, plan, backward=False, device="cpu", return_tensors=True)
    return engine


def _masked_shard():
    batch = _shard(None)
    # Row 0 includes position 0, which has no source logit in its row.
    batch["action_masks"] = [
        _allowing_own_tokens(batch, 0, [0, 2, 4]),
        None,
        _allowing_own_tokens(batch, 2, [1, 3]),
        None,
    ]
    return batch


def test_each_call_gets_its_own_rows_masks_at_their_packed_offsets():
    batch = _masked_shard()
    plan = _two_call_plan()
    engine = _execute(batch, plan)

    lengths = [int(n) for n in VALID.sum(1)]
    for call, kwargs in zip(plan, engine.calls):
        expected, offset = [], 0
        for row in call.rows:
            masks = batch["action_masks"][row]
            if masks is not None:
                expected += [offset + p for p, _, _ in action_mask_entries(masks) if p]
            offset += lengths[row]
        got = kwargs.get("action_masks")
        assert ([p for p, _, _ in action_mask_entries(got)] if got else []) == expected


def test_chunked_head_scores_each_call_as_it_scores_its_rows_alone():
    batch = _masked_shard()
    plan = _two_call_plan()
    engine = _execute(batch, plan)

    model = engine.module
    for call, logprobs in zip(plan, engine.logprobs):
        alone = []
        for row in call.rows:
            valid = VALID[row].bool()
            kwargs = {"dss_compute_logprobs": True}
            if batch["action_masks"][row] is not None:
                kwargs["action_masks"] = batch["action_masks"][row]
            alone.append(
                model(
                    input_ids=batch["input_ids"][row][valid].unsqueeze(0),
                    labels=batch["labels"][row][valid].unsqueeze(0),
                    **kwargs,
                )["logprobs"]
            )
        torch.testing.assert_close(logprobs, torch.cat(alone, dim=1))


def test_masks_change_the_scores_they_constrain():
    batch = _masked_shard()
    plan = _two_call_plan()
    masked = torch.cat(_execute(batch, plan).logprobs, dim=1)
    plain = torch.cat(_execute(_shard([None] * 4), plan).logprobs, dim=1)

    assert not torch.allclose(masked, plain)


def test_unconstrained_shard_sends_no_masks():
    engine = _execute(_shard([None] * 4), _two_call_plan())

    assert all(kwargs.get("action_masks") is None for kwargs in engine.calls)


@pytest.mark.parametrize("case", ["no-chunked-head", "sharing"])
def test_an_unconstrained_row_list_is_not_refused(case):
    batch, plan = _shard([None] * 4), _two_call_plan()
    if case == "no-chunked-head":
        batch["dss_compute_logprobs"] = False
    else:
        plan = _sharing_plan()

    assert _take_row_action_masks(batch, META, plan, 4) is None
    assert "action_masks" not in batch


def _sharing_plan():
    groups, first_weighted = [[0, 1], [2, 3]], [1, 1, 1, 1]
    (plan,) = plan_calls(
        [[int(n) for n in VALID.sum(1)]],
        4096,
        shard_prompt_groups=[groups],
        shard_shared=[shared_lengths(first_weighted, groups)],
    )
    assert any(call.has_sharing for call in plan)
    return plan


@pytest.mark.parametrize(
    "case, message",
    [
        ("no-chunked-head", "chunked LM head"),
        ("on-meta", "not on meta"),
        ("sharing", "prefix sharing"),
        ("not-a-list", "row-aligned list"),
        ("row-count", "3 entries for 4 rows"),
        ("past-row-end", "past the row's 3 valid tokens"),
    ],
)
def test_masks_no_call_would_apply_are_refused_before_any_forward(case, message):
    batch, meta, plan = _masked_shard(), META, _two_call_plan()
    if case == "no-chunked-head":
        batch["dss_compute_logprobs"] = False
    elif case == "on-meta":
        meta = {**META, "action_masks": batch.pop("action_masks")}
    elif case == "sharing":
        plan = _sharing_plan()
    elif case == "not-a-list":
        batch["action_masks"] = batch["action_masks"][0]
    elif case == "row-count":
        batch["action_masks"] = batch["action_masks"][:3]
    elif case == "past-row-end":
        batch["action_masks"][1] = action_masks_from_entries(seq_len=4, vocab_size=VOCAB, entries=[(3, True, (1,))])

    engine = _Engine()
    with pytest.raises(ValueError, match=message):
        execute_calls(engine, batch, meta, PROCESSING, plan, backward=False, device="cpu")
    assert not engine.calls
