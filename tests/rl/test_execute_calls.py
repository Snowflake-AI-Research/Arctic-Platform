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

"""``execute_calls`` on a tiny float64 LM: today's GAS loop, sharing on vs off, split groups, padding, backward."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arctic_platform.common.packing import cu_seqlens_from_position_ids
from arctic_platform.common.packing import layout as layout_module
from arctic_platform.common.packing import plan_calls
from arctic_platform.common.packing import select_rows
from arctic_platform.common.packing import shared_lengths
from arctic_platform.common.packing.layout import get_active_packed_layout
from arctic_platform.common.packing.layout import get_stashed_layout
from arctic_platform.common.packing.layout import prefix_varlen_args
from arctic_platform.common.packing.layout import register_native_prefix_attention
from arctic_platform.common.utils.batch import combine_metric_microbatches
from arctic_platform.rl.processors import apply_packed_loss_reduction
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors import resolve_packed_loss_reduction
from arctic_platform.rl.processors import run_pipeline
from arctic_platform.rl.processors.execute import execute_calls
from arctic_platform.rl.processors.execute import pack_call
from arctic_platform.testing_utils import flash_attn_varlen_reference
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import torch_assert_close

VOCAB = 32
PROMPT_WIDTH = 6
RESPONSE_WIDTH = 5
PROCESSING = {"loss_fn": "ap_grpo", "post": ["compute_logprobs"], "config": {"loss_agg_mode": "token-mean"}}
META = {"pad_token_id": 0}
ATOL = 1e-10
# The log-prob post works in float32, which CPU and GPU kernels round differently.
GPU_ATOL = 1e-5


@pytest.fixture(autouse=True)
def _reference_flash_attn(monkeypatch):
    monkeypatch.setattr(layout_module, "_installed_version", {"flash_attn": (2, 8)}.get)


@register_native_prefix_attention
class FlashAttention(nn.Module):
    def __init__(self, hidden=16, heads=4, kv_heads=2):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, hidden // heads
        self.q = nn.Linear(hidden, heads * self.head_dim, bias=False)
        self.kv = nn.Linear(hidden, 2 * kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self._flash_attn_version = 2

    def forward(self, hidden, position_ids):
        cu = cu_seqlens_from_position_ids(position_ids, get_stashed_layout(self))
        max_len = int(cu.diff().max())
        q = self.q(hidden).view(-1, self.heads, self.head_dim)
        k, v = self.kv(hidden).view(-1, 2 * self.kv_heads, self.head_dim).chunk(2, dim=1)
        k, v, cu_q, cu_k, _, _ = prefix_varlen_args(k, v, cu, max_len, get_stashed_layout(self))
        return self.o(flash_attn_varlen_reference(q, k, v, cu_q, cu_k, causal=True).flatten(1))


class TinyLM(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, hidden)
        self.pos = nn.Embedding(64, hidden)
        self.attn = FlashAttention(hidden)
        self.head = nn.Linear(hidden, VOCAB)
        # The tiled `memory` head projects hidden states itself, through ``lm_head``.
        self.lm_head = self.head
        self.config = SimpleNamespace(vocab_size=VOCAB)
        self.head_rows: list[int] = []
        self.head.register_forward_hook(
            lambda _module, args, _out: self.head_rows.append(args[0].reshape(-1, args[0].shape[-1]).shape[0])
        )

    def forward(
        self, input_ids, position_ids, use_cache=False, output_hidden_states=False, logits_to_keep=0, **_kwargs
    ):
        ids, pos = input_ids.reshape(-1), position_ids.reshape(-1)
        hidden = self.embed(ids) + self.pos(pos)
        hidden = hidden + self.attn(hidden, pos)
        self.seen = {"output_hidden_states": output_hidden_states, "logits_to_keep": logits_to_keep}
        out = {"logits": self.head(hidden[-logits_to_keep:] if logits_to_keep else hidden).unsqueeze(0)}
        if output_hidden_states:
            out["hidden_states"] = (hidden.unsqueeze(0),)
        return out


class Engine:
    global_rank = 0

    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.module = TinyLM().double()
        self.boundaries: list[bool] = []
        self.backwards = 0

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def backward(self, loss, scale_wrt_gas=False):
        assert scale_wrt_gas is False
        self.backwards += 1
        loss.backward()

    def set_gradient_accumulation_boundary(self, boundary):
        self.boundaries.append(bool(boundary))

    def grads(self):
        return {name: p.grad.clone() for name, p in self.module.named_parameters() if p.grad is not None}


def _shard(prompt_lengths, response_lengths, seed=1):
    """verl-shaped rows: left-padded prompts, right-padded responses, ``loss_mask`` in the predict-next frame."""
    generator = torch.Generator().manual_seed(seed)
    rows = sum(len(group) for group in response_lengths)
    width = PROMPT_WIDTH + RESPONSE_WIDTH
    ids = torch.zeros(rows, width, dtype=torch.long)
    mask = torch.zeros(rows, width, dtype=torch.long)
    loss_mask = torch.zeros(rows, width)
    groups, first_weighted, row = [], [], 0
    for prompt_len, responses in zip(prompt_lengths, response_lengths):
        prompt = torch.randint(1, VOCAB, (prompt_len,), generator=generator)
        group = []
        for response_len in responses:
            start = PROMPT_WIDTH - prompt_len
            ids[row, start:PROMPT_WIDTH] = prompt
            ids[row, PROMPT_WIDTH : PROMPT_WIDTH + response_len] = torch.randint(
                1, VOCAB, (response_len,), generator=generator
            )
            mask[row, start : PROMPT_WIDTH + response_len] = 1
            loss_mask[row, PROMPT_WIDTH - 1 : PROMPT_WIDTH + response_len - 1] = 1
            first_weighted.append(prompt_len - 1)
            group.append(row)
            row += 1
        groups.append(group)
    position_ids = (mask.cumsum(1) - 1).clamp(min=0) * mask
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "position_ids": position_ids,
        "loss_mask": loss_mask,
        "advantages": torch.randn(rows, 1, generator=generator, dtype=torch.float64).expand(-1, width).clone(),
        "old_log_probs_shifted": -torch.rand(rows, width, generator=generator, dtype=torch.float64),
    }
    return batch, groups, first_weighted


PROMPTS = (5, 4, 6)
RESPONSES = ((3, 5, 2), (4, 1), (2,))


def _lengths(batch):
    return [int(n) for n in batch["attention_mask"].sum(1)]


def _plan(batch, groups=None, first_weighted=None, budget=4096, call_count=None):
    shared = shared_lengths(first_weighted, groups) if groups is not None else None
    (plan,) = plan_calls(
        [_lengths(batch)], budget, shard_prompt_groups=[groups] if groups else None, shard_shared=[shared]
    )
    if call_count is not None and call_count > len(plan):
        from arctic_platform.common.packing import schedule_calls

        plan = schedule_calls([call for call in plan if not call.is_padding], call_count)
    return plan


def _execute(batch, plan, backward=True, seed=0, **kwargs):
    engine = Engine(seed)
    result = execute_calls(
        engine, batch, META, PROCESSING, plan, backward=backward, device="cpu", return_tensors=True, **kwargs
    )
    return engine, result


def _todays_worker(batch, gas, seed=0):
    """The on-prem worker's loop: contiguous GAS chunks, each unpadded by ``run_pipeline``."""
    engine = Engine(seed)
    rows = int(batch["input_ids"].shape[0])
    bounds = torch.arange(rows).tensor_split(gas)
    chunks = [select_rows(batch, index, rows) for index in bounds]
    reduction = resolve_packed_loss_reduction(
        PROCESSING, [{**META, **chunk} for chunk in chunks], require_declared=False
    )
    losses, logprobs = [], []
    for i, chunk in enumerate(chunks):
        out = run_pipeline(
            engine,
            (),
            dict(chunk),
            dict(META),
            PROCESSING,
            "cpu",
            backward="loss_only",
            return_tensors=True,
        )
        apply_packed_loss_reduction(engine, out.pop("loss_tensor"), reduction.loss_scales[i], backward=True)
        losses.append(out["avg_loss"])
        logprobs.append(out["batch"]["logprobs"])
    from arctic_platform.rl.processors import combine_packed_losses

    return engine, combine_packed_losses(losses, reduction), torch.cat(logprobs)


def _weighted(values, batch):
    return values[batch["loss_mask"].bool()]


def _assert_same(engine_a, engine_b, atol=ATOL):
    grads_a, grads_b = engine_a.grads(), engine_b.grads()
    assert grads_a.keys() == grads_b.keys()
    for name in grads_a:
        torch_assert_close(grads_a[name], grads_b[name], atol=atol, rtol=0, msg=name)


@pytest.mark.parametrize("gas", [1, 2, 3])
def test_unshared_execute_matches_todays_worker(gas):
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    ref_engine, ref_loss, ref_logprobs = _todays_worker(batch, gas)
    engine, result = _execute(batch, _plan(batch, budget=24))
    assert len({call.source_index for call in _plan(batch, budget=24)}) > 1
    assert result["avg_loss"] == pytest.approx(ref_loss, abs=ATOL)
    torch_assert_close(
        _weighted(result["batch"]["logprobs"], batch), _weighted(ref_logprobs, batch), atol=ATOL, rtol=0
    )
    _assert_same(engine, ref_engine)


def test_an_all_pad_row_rides_along_and_comes_back_as_pad():
    """The planner keeps an all-pad row out of every call (``empty_rows``): its outputs are pad, the rest are unchanged."""
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    rows = int(batch["input_ids"].shape[0])
    empty = 2
    padded = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
    for key in ("input_ids", "attention_mask", "position_ids", "loss_mask"):
        padded[key][empty] = 0
    kept = torch.tensor([row for row in range(rows) if row != empty])
    plan = _plan(padded)
    assert any(empty in call.empty_rows for call in plan)
    assert all(empty not in call.rows for call in plan)

    engine, result = _execute(padded, plan)
    reference_engine, reference = _execute(select_rows(padded, kept, rows), _plan(select_rows(padded, kept, rows)))

    assert result["batch"]["logprobs"].shape[0] == rows
    assert torch.all(result["batch"]["logprobs"][empty] == META["pad_token_id"])
    torch_assert_close(result["batch"]["logprobs"][kept], reference["batch"]["logprobs"], atol=ATOL, rtol=0)
    torch_assert_close(torch.tensor(result["avg_loss"]), torch.tensor(reference["avg_loss"]), atol=ATOL, rtol=0)
    for name, grad in reference_engine.grads().items():
        torch_assert_close(engine.grads()[name], grad, atol=ATOL, rtol=0)


def test_sharing_matches_no_sharing():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    shared_plan = _plan(batch, groups, first_weighted)
    assert any(call.has_sharing for call in shared_plan)
    assert sum(call.tokens for call in shared_plan) < sum(_lengths(batch))
    off_engine, off = _execute(batch, _plan(batch))
    on_engine, on = _execute(batch, shared_plan)
    assert on["avg_loss"] == pytest.approx(off["avg_loss"], abs=ATOL)
    torch_assert_close(
        _weighted(on["batch"]["logprobs"], batch), _weighted(off["batch"]["logprobs"], batch), atol=ATOL, rtol=0
    )
    _assert_same(on_engine, off_engine)


def test_sharing_without_the_prefix_gather_does_not_match(monkeypatch):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    _, off = _execute(batch, _plan(batch))
    monkeypatch.setattr(
        sys.modules[__name__],
        "prefix_varlen_args",
        lambda k, v, cu, max_len, _layout: (k, v, cu, cu, max_len, max_len),
    )
    _, on = _execute(batch, _plan(batch, groups, first_weighted))
    gap = (_weighted(on["batch"]["logprobs"], batch) - _weighted(off["batch"]["logprobs"], batch)).abs().max()
    assert gap > 1e-3


def test_split_group_with_copied_roots_matches_one_call():
    batch, groups, first_weighted = _shard((6,), ((5, 4, 3, 5),))
    whole = _plan(batch, groups, first_weighted)
    assert len(whole) == 1 and whole[0].has_sharing
    split = _plan(batch, groups, first_weighted, budget=17)
    fragments = [group for call in split for group in call.groups if group.is_shared]
    assert len(split) == 2 and len(fragments) == 2
    one_engine, one = _execute(batch, whole)
    split_engine, out = _execute(batch, split)
    assert out["avg_loss"] == pytest.approx(one["avg_loss"], abs=ATOL)
    torch_assert_close(
        _weighted(out["batch"]["logprobs"], batch), _weighted(one["batch"]["logprobs"], batch), atol=ATOL, rtol=0
    )
    _assert_same(split_engine, one_engine)


def test_padding_calls_add_no_gradient_and_only_the_last_call_is_the_boundary():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    padded = _plan(batch, groups, first_weighted, call_count=len(plan) + 2)
    assert [call.is_padding for call in padded][-2:] == [True, True]
    engine, result = _execute(batch, plan)
    padded_engine, padded_result = _execute(batch, padded)
    assert padded_result["avg_loss"] == pytest.approx(result["avg_loss"], abs=ATOL)
    _assert_same(padded_engine, engine)
    assert padded_engine.boundaries == [False] * (len(padded) - 1) + [True]
    assert padded_engine.backwards == len(padded)


def _counting_routes(engine):
    attention = engine.module.attn
    attention.register_buffer("tokens_per_expert", torch.zeros((), dtype=torch.long))
    attention.register_forward_hook(lambda module, args, out: module.tokens_per_expert.add_(args[0].shape[0]))
    return attention.tokens_per_expert


@pytest.mark.parametrize("backward", [False, True])
def test_padding_calls_leave_the_routing_counts_as_the_real_calls_left_them(backward):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    padded = _plan(batch, groups, first_weighted, call_count=len(plan) + 2)
    engine, padded_engine = Engine(), Engine()
    counts, padded_counts = _counting_routes(engine), _counting_routes(padded_engine)
    execute_calls(engine, batch, META, PROCESSING, plan, backward=backward, device="cpu")
    execute_calls(padded_engine, batch, META, PROCESSING, padded, backward=backward, device="cpu")
    assert int(counts) == sum(call.tokens for call in plan) > 0
    assert int(padded_counts) == int(counts)


def test_backward_runs_inside_the_calls_layout_context():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    engine = Engine()
    seen = []
    engine.module.attn.q.weight.register_hook(lambda grad: seen.append(get_active_packed_layout()))
    starts = []
    execute_calls(
        engine,
        batch,
        META,
        PROCESSING,
        plan,
        backward=True,
        device="cpu",
        on_backward_start=lambda: starts.append(get_active_packed_layout()),
    )
    assert len(starts) == len(plan) and all(layout is not None for layout in starts)
    assert len(seen) == len(plan) and all(layout is not None and layout.has_sharing for layout in seen)
    assert get_active_packed_layout() is None


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpointed_attention_recomputes_inside_the_calls_layout(use_reentrant):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    assert any(call.has_sharing for call in plan)
    plain_engine, plain = _execute(batch, plan)
    engine = Engine()
    attention = engine.module.attn
    forward = attention.forward
    seen = []

    def run(hidden, position_ids):
        seen.append(get_active_packed_layout())
        return forward(hidden, position_ids)

    attention.forward = lambda hidden, position_ids: torch.utils.checkpoint.checkpoint(
        run, hidden, position_ids, use_reentrant=use_reentrant
    )
    result = execute_calls(engine, batch, META, PROCESSING, plan, backward=True, device="cpu", return_tensors=True)
    assert len(seen) == 2 * len(plan)
    assert all(layout is not None and layout.has_sharing == call.has_sharing for layout, call in zip(seen[::2], plan))
    assert [layout is seen[2 * i] for i, layout in enumerate(seen[1::2])] == [True] * len(plan)
    assert result["avg_loss"] == pytest.approx(plain["avg_loss"], abs=ATOL)
    torch_assert_close(
        _weighted(result["batch"]["logprobs"], batch), _weighted(plain["batch"]["logprobs"], batch), atol=ATOL, rtol=0
    )
    _assert_same(engine, plain_engine)


def test_a_failure_before_backward_does_not_reach_on_backward_start():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    engine = Engine()

    def broken_forward(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("forward OOM")

    engine.module.forward = broken_forward
    starts = []
    with pytest.raises(torch.cuda.OutOfMemoryError):
        execute_calls(
            engine,
            batch,
            META,
            PROCESSING,
            _plan(batch, groups, first_weighted),
            backward=True,
            device="cpu",
            on_backward_start=lambda: starts.append(True),
        )
    assert starts == []
    assert get_active_packed_layout() is None


def test_every_call_is_validated_before_the_first_forward():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted, budget=24)
    assert len({call.source_index for call in plan}) > 1
    engine = Engine()
    forwards, starts, validated = [], [], []
    engine.module.register_forward_hook(lambda *_: forwards.append(True))
    loss_object = resolve_loss(PROCESSING["loss_fn"])

    def reject_the_last_call(context, config):
        validated.append(context["cu_seqlens"])
        if len(validated) == len({call.source_index for call in plan}):
            raise ValueError("bad window")

    loss_object.validation_callback = reject_the_last_call
    with pytest.raises(ValueError, match="bad window"):
        execute_calls(
            engine,
            batch,
            META,
            PROCESSING,
            plan,
            backward=True,
            device="cpu",
            loss_object=loss_object,
            on_backward_start=lambda: starts.append(True),
        )
    assert forwards == [] and starts == [] and engine.backwards == 0


def _vote_run(batch, plan, vote, *, reject=False, record=None, meta=META):
    engine = Engine()
    forwards = []
    if record is not None:  # a run that raises returns nothing, so the caller reads what ran from here
        record.update(engine=engine, forwards=forwards)
    engine.module.register_forward_hook(lambda *_: forwards.append(True))
    loss_object = resolve_loss(PROCESSING["loss_fn"])
    if reject:

        def refuse(context, config):
            raise ValueError("this shard's calls are refused")

        loss_object.validation_callback = refuse
    execute_calls(
        engine,
        batch,
        meta,
        PROCESSING,
        plan,
        backward=True,
        device="cpu",
        loss_object=loss_object,
        preflight_vote=vote,
    )
    return forwards


def test_a_rank_that_passed_its_checks_stops_when_another_rank_refused():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    seen = []
    ran = {}

    def a_peer_refused(failed):
        seen.append(failed)
        return True

    with pytest.raises(RuntimeError, match="another rank refused"):
        _vote_run(batch, plan, a_peer_refused, record=ran)
    assert seen == [False]
    assert ran["forwards"] == [] and ran["engine"].backwards == 0


def test_a_rank_that_refused_raises_its_own_error_after_voting():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    seen = []

    def vote(failed):
        seen.append(failed)
        return failed

    with pytest.raises(ValueError, match="this shard's calls are refused"):
        _vote_run(batch, plan, vote, reject=True)
    assert seen == [True]


def test_a_missing_loss_name_refusal_is_voted_like_any_other():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    seen = []

    def vote(failed):
        seen.append(failed)
        return failed

    engine = Engine()
    with pytest.raises(ValueError, match="requires 'loss_fn'"):
        execute_calls(engine, batch, META, {"loss_fn": None}, plan, backward=True, device="cpu", preflight_vote=vote)
    assert seen == [True]


def test_a_vote_error_does_not_replace_a_refusals_own_cause():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    original = KeyError("the lower-level error")

    def refuse(context, config):
        raise ValueError("refused") from original

    def broken_collective(failed):
        raise TimeoutError("collective timed out")

    loss_object = resolve_loss(PROCESSING["loss_fn"])
    loss_object.validation_callback = refuse
    with pytest.raises(ValueError, match="refused") as refused:
        execute_calls(
            Engine(),
            batch,
            META,
            PROCESSING,
            plan,
            backward=True,
            device="cpu",
            loss_object=loss_object,
            preflight_vote=broken_collective,
        )
    assert refused.value.__cause__ is original


def test_a_loss_frame_refusal_is_voted_like_any_other():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    seen = []

    def vote(failed):
        seen.append(failed)
        return failed

    # Every rank reaches this refusal, but a rank that voted early (its own preparation failed) waits in the vote.
    with pytest.raises(ValueError, match="predict-next frame"):
        _vote_run(batch, plan, vote, meta={**META, "loss_frame": "token_aligned"})
    assert seen == [True]


def test_a_peer_refusal_is_told_apart_from_a_refusal_by_its_type():
    from arctic_platform.rl.processors.execute import PeerRefusal

    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    with pytest.raises(PeerRefusal) as stopped:
        _vote_run(batch, plan, lambda failed: True)
    assert stopped.value.is_peer_refusal is True
    with pytest.raises(ValueError) as refused:
        _vote_run(batch, plan, lambda failed: failed, reject=True)
    assert not getattr(refused.value, "is_peer_refusal", False)


def test_a_vote_that_fails_keeps_the_ranks_own_refusal():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)

    def broken_collective(failed):
        raise TimeoutError("collective timed out")

    with pytest.raises(ValueError, match="this shard's calls are refused") as refused:
        _vote_run(batch, plan, broken_collective, reject=True)
    assert isinstance(refused.value.__cause__, TimeoutError)
    with pytest.raises(TimeoutError):
        _vote_run(batch, plan, broken_collective)


def test_every_rank_votes_once_even_when_nothing_failed():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted, budget=24)
    assert len(plan) > 1, "the vote must be once per request, not once per call"
    seen = []

    def vote(failed):
        seen.append(failed)
        return failed

    forwards = _vote_run(batch, plan, vote)
    assert seen == [False] and forwards


def test_forward_only_matches_and_runs_no_backward():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    processing = {"loss_fn": None, "post": ["compute_logprobs"], "config": {}}
    engine = Engine()
    on = execute_calls(
        engine,
        batch,
        META,
        processing,
        _plan(batch, groups, first_weighted),
        backward=False,
        device="cpu",
        return_tensors=True,
    )
    off = execute_calls(
        Engine(), batch, META, processing, _plan(batch), backward=False, device="cpu", return_tensors=True
    )
    assert engine.backwards == 0 and engine.boundaries == []
    assert "avg_loss" not in on
    torch_assert_close(
        _weighted(on["batch"]["logprobs"], batch), _weighted(off["batch"]["logprobs"], batch), atol=ATOL, rtol=0
    )
    assert on["batch"]["logprobs"].shape == batch["input_ids"].shape


def _tiny_hf_sdpa_model():
    from transformers import Qwen3Config
    from transformers import Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config).double()


def test_hf_sdpa_keeps_an_unshared_packed_call_within_each_row():
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    model = _tiny_hf_sdpa_model()
    weights = torch.randn(
        *batch["input_ids"].shape, VOCAB, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    )
    mask = batch["attention_mask"].bool()

    packed_loss = 0.0
    packed_logits = torch.zeros(*batch["input_ids"].shape, VOCAB, dtype=torch.float64)
    plan = _plan(batch, budget=24)
    assert sum(1 for call in plan if len(call.rows) > 1) >= 1
    for call in plan:
        packed = pack_call(batch, META, call, "cpu")
        assert "attention_mask" not in packed.model_batch
        logits = model(
            input_ids=packed.model_batch["input_ids"], position_ids=packed.model_batch["position_ids"], use_cache=False
        ).logits
        rows = list(call.rows)
        call_logits = packed.layout.unpack(logits)
        packed_loss = packed_loss + (call_logits * weights[rows])[mask[rows]].sum()
        packed_logits[rows] = call_logits.detach()
    packed_grads = torch.autograd.grad(packed_loss, list(model.parameters()))

    row_loss = 0.0
    for row in range(batch["input_ids"].shape[0]):
        valid = mask[row]
        logits = model(input_ids=batch["input_ids"][row, valid][None], use_cache=False).logits[0]
        torch_assert_close(packed_logits[row, valid], logits.detach(), atol=ATOL, rtol=0)
        row_loss = row_loss + (logits * weights[row, valid]).sum()
    row_grads = torch.autograd.grad(row_loss, list(model.parameters()))
    for packed_grad, row_grad in zip(packed_grads, row_grads):
        torch_assert_close(packed_grad, row_grad, atol=ATOL, rtol=0)


def _verl_request(batch):
    """The verl adapter's update_actor rows: response tensors left-padded to the full width, global token count."""
    rows = int(batch["input_ids"].shape[0])
    response_mask = batch["attention_mask"].clone()
    response_mask[:, :PROMPT_WIDTH] = 0
    generator = torch.Generator().manual_seed(3)
    verl = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "position_ids": batch["position_ids"],
        "prompts": batch["input_ids"][:, :PROMPT_WIDTH],
        "response_mask": response_mask,
        "old_log_probs": (
            -torch.rand(rows, response_mask.shape[1], generator=generator, dtype=torch.float64) * response_mask
        ),
        "advantages": batch["advantages"] * response_mask,
    }
    meta = {
        **META,
        "actor_config": {"loss_agg_mode": "token-mean", "entropy_coeff": 0.0, "use_kl_loss": False},
        "policy_loss_config": {},
        "dp_size": 1,
        "batch_num_tokens": int(response_mask.sum()),
        "global_batch_size": rows,
    }
    return verl, meta


VERL_PROCESSING = {"loss_fn": "verl_grpo", "post": ["compute_logprobs"], "config": {}}


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum", "seq-mean-token-mean"])
@pytest.mark.parametrize("sharing", [False, True])
def test_verl_grpo_planned_calls_match_todays_gas_loop_gradients_and_total_loss(sharing, mode):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": mode}
    reference = Engine()
    losses, metrics = [], []
    n_rows = int(batch["input_ids"].shape[0])
    # run_pipeline unpads a padded chunk to one packed row without segment boundaries, so a per-sequence mode reads
    # a chunk of several rows as one sequence; one row per chunk is today's loop for those.
    for rows in torch.arange(n_rows).tensor_split(2 if mode == "token-mean" else n_rows):
        chunk = select_rows(verl, rows, n_rows)
        out = run_pipeline(reference, (), dict(chunk), dict(meta), VERL_PROCESSING, "cpu", return_tensors=True)
        losses.append(out["avg_loss"])
        metrics.append(out["metrics"])
    plan = _plan(batch, groups, first_weighted, budget=24) if sharing else _plan(batch, budget=24)
    assert len({call.source_index for call in plan}) > 1
    assert any(call.has_sharing for call in plan) == sharing
    engine = Engine()
    result = execute_calls(engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    # A per-sequence mode's reference runs one row per chunk, so its float32 log-probs round differently.
    tolerance = 1e-9 if mode == "token-mean" else 1e-7
    _assert_same(engine, reference, atol=ATOL if mode == "token-mean" else 1e-7)
    # verl_grpo divides by the request's token count, so each call's loss is its share and the reported loss their sum.
    assert sum(losses) == pytest.approx(result["avg_loss"], abs=tolerance)
    want = combine_metric_microbatches(metrics)
    assert result["metrics"].keys() == want.keys()
    for key, value in want.items():
        assert result["metrics"][key] == pytest.approx(value, abs=tolerance), key


def test_verl_seq_mean_token_sum_norm_on_a_packed_call_needs_a_scale_factor():
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": "seq-mean-token-sum-norm"}
    with pytest.raises(ValueError, match="needs a loss_scale_factor"):
        execute_calls(Engine(), verl, meta, VERL_PROCESSING, _plan(batch), backward=True, device="cpu")


@pytest.mark.parametrize(
    "mode, total", [("token-mean", "batch_num_tokens"), ("seq-mean-token-mean", "global_batch_size")]
)
def test_verl_grpo_refuses_a_request_without_the_total_it_divides_by(mode, total):
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": mode}
    meta[total] = None
    with pytest.raises(ValueError, match=f"needs the request's {total}"):
        run_pipeline(Engine(), (), dict(verl), meta, VERL_PROCESSING, "cpu", return_tensors=True)


def test_a_budget_refuses_an_undeclared_reduction_unless_the_loss_normalizes_by_request_tokens():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    plan = _plan(batch, groups, first_weighted, budget=24)
    assert len({call.source_index for call in plan}) > 1
    execute_calls(Engine(), verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu", budgeted=True)
    undeclared = resolve_loss("verl_grpo")
    undeclared.capabilities = frozenset()
    kwargs = dict(backward=True, device="cpu", loss_object=undeclared)
    engine = Engine()
    with pytest.raises(ValueError, match="declares no packed reduction"):
        execute_calls(engine, verl, meta, VERL_PROCESSING, plan, budgeted=True, **kwargs)
    assert engine.backwards == 0
    execute_calls(Engine(), verl, meta, VERL_PROCESSING, plan, budgeted=False, **kwargs)


def test_a_loss_that_does_not_normalize_by_request_tokens_reports_the_calls_mean():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    plan = _plan(batch, groups, first_weighted, budget=24)
    sources = len({call.source_index for call in plan})
    assert sources > 1
    shares = execute_calls(Engine(), verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    undeclared = resolve_loss("verl_grpo")
    undeclared.capabilities = frozenset()
    mean = execute_calls(
        Engine(), verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu", loss_object=undeclared
    )
    assert mean["avg_loss"] * sources == pytest.approx(shares["avg_loss"], abs=1e-9)


def test_before_backward_sees_each_real_calls_loss_and_can_stop_the_step():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted, budget=24, call_count=8)
    real = [call for call in plan if not call.is_padding]
    assert len(real) < len(plan)
    seen = []
    _execute(batch, plan, before_backward=seen.append)
    assert len(seen) == len(real)
    assert all(loss.requires_grad for loss in seen)

    def stop(loss):
        raise FloatingPointError("non-finite loss")

    engine, starts = Engine(), []
    with pytest.raises(FloatingPointError):
        execute_calls(
            engine,
            batch,
            META,
            PROCESSING,
            plan,
            backward=True,
            device="cpu",
            before_backward=stop,
            on_backward_start=lambda: starts.append(True),
        )
    assert engine.backwards == 0
    assert engine.grads() == {}
    assert starts == []  # the accumulation cycle was not broken


def test_before_backward_stopping_a_later_call_leaves_the_earlier_calls_gradients():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted, budget=24)
    assert sum(not call.is_padding for call in plan) > 1
    seen = []

    def stop_on_the_second(loss):
        seen.append(loss)
        if len(seen) == 2:
            raise FloatingPointError("non-finite loss")

    engine, starts = Engine(), []
    with pytest.raises(FloatingPointError):
        execute_calls(
            engine,
            batch,
            META,
            PROCESSING,
            plan,
            backward=True,
            device="cpu",
            before_backward=stop_on_the_second,
            on_backward_start=lambda: starts.append(True),
        )
    assert engine.backwards == 1 and starts == [True]


@require_torch_gpu
@pytest.mark.parametrize("sharing", [False, True])
def test_pack_call_of_a_batch_on_gpu_stays_on_gpu(sharing):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    plan = _plan(batch, groups, first_weighted, budget=24) if sharing else _plan(batch, budget=24)
    on_gpu = {key: value.cuda() for key, value in verl.items()}
    for call in plan:
        want = pack_call(verl, meta, call, "cpu")
        got = pack_call(on_gpu, meta, call, "cuda")
        for part in ("model_batch", "context"):
            for key, value in getattr(got, part).items():
                if torch.is_tensor(value):
                    assert value.is_cuda, (part, key)
                    assert torch.equal(value.cpu(), getattr(want, part)[key]), (part, key)


@require_torch_gpu
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("sharing", [False, True])
def test_verl_grpo_planned_calls_on_gpu_match_cpu(sharing, backward):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    plan = _plan(batch, groups, first_weighted, budget=24) if sharing else _plan(batch, budget=24)
    on_cpu, on_gpu = Engine(), Engine()
    on_gpu.module.cuda()
    kwargs = dict(backward=backward, return_tensors=True)
    want = execute_calls(on_cpu, verl, meta, VERL_PROCESSING, plan, device="cpu", **kwargs)
    got = execute_calls(
        on_gpu,
        {key: value.cuda() for key, value in verl.items()},
        meta,
        VERL_PROCESSING,
        plan,
        device="cuda",
        **kwargs,
    )
    torch_assert_close(got["batch"]["logprobs"].cpu(), want["batch"]["logprobs"], atol=GPU_ATOL, rtol=0)
    if backward:
        assert got["avg_loss"] == pytest.approx(want["avg_loss"], abs=GPU_ATOL)
        want_grads = on_cpu.grads()
        for name, grad in on_gpu.grads().items():
            torch_assert_close(grad.cpu(), want_grads[name], atol=GPU_ATOL, rtol=0)


# --- reduction by logical row under sharing -------------------------------------------------------------------------

LOSS_MODES = ("token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm", "seq-mean-token-mean", "prompt-mean")


def _with_prompt_token_counts(batch, groups):
    """Each prompt's total policy-token count, repeated on its rows, as the client stamps it."""
    counts = torch.zeros(int(batch["input_ids"].shape[0]), dtype=torch.float64)
    for group in groups:
        counts[list(group)] = float(batch["loss_mask"][list(group)].sum())
    return {**batch, "prompt_token_counts": counts}


def _with_row_vectors(batch, groups, weights=False):
    """Per-row ``[B]`` vectors a per-sequence loss reads, as a client sends them."""
    rows = int(batch["input_ids"].shape[0])
    ids = torch.zeros(rows, dtype=torch.long)
    for number, group in enumerate(groups):
        ids[list(group)] = 10 + number
    out = {**batch, "prompt_group_ids": ids}
    if weights:
        out["sequence_loss_weights"] = 0.5 + torch.arange(rows, dtype=torch.float64) / rows
    return out


def _run_mode(batch, plan, mode, backward=True, meta=None, **config):
    processing = {**PROCESSING, "config": {"loss_agg_mode": mode, **config}}
    engine = Engine()
    result = execute_calls(
        engine, batch, meta or META, processing, plan, backward=backward, device="cpu", return_tensors=True
    )
    return engine, result


def _assert_sharing_matches(batch, groups, first_weighted, mode, *, budget=4096, meta=None, **config):
    shared_plan = _plan(batch, groups, first_weighted, budget=budget)
    assert any(call.has_sharing for call in shared_plan)
    off_engine, off = _run_mode(batch, _plan(batch, budget=budget), mode, meta=meta, **config)
    on_engine, on = _run_mode(batch, shared_plan, mode, meta=meta, **config)
    assert float(off["avg_loss"]) != 0.0
    assert on["avg_loss"] == pytest.approx(off["avg_loss"], abs=ATOL)
    torch_assert_close(
        _weighted(on["batch"]["logprobs"], batch), _weighted(off["batch"]["logprobs"], batch), atol=ATOL, rtol=0
    )
    _assert_same(on_engine, off_engine)
    return on["avg_loss"], off["avg_loss"]


@pytest.mark.parametrize("mode", LOSS_MODES)
def test_every_loss_agg_mode_reduces_by_row_under_sharing(mode):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    _assert_sharing_matches(_with_row_vectors(batch, groups), groups, first_weighted, mode)


@pytest.mark.parametrize("mode", ["seq-mean-token-sum", "seq-mean-token-mean"])
def test_sharing_matches_when_the_planner_splits_calls_and_the_request_total_is_global(mode):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    meta = {**META, "global_batch_size": 6}
    assert len(_plan(batch, groups, first_weighted, budget=24)) > 1
    _assert_sharing_matches(_with_row_vectors(batch, groups), groups, first_weighted, mode, budget=24, meta=meta)


def test_prompt_mean_with_sequence_loss_weights_follows_each_row_under_sharing():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    _assert_sharing_matches(_with_row_vectors(batch, groups, weights=True), groups, first_weighted, "prompt-mean")


def test_prompt_mean_with_weights_on_a_split_group_matches_one_call_under_sharing():
    batch, groups, first_weighted = _shard((6,), ((5, 4, 3, 5),))
    batch = _with_row_vectors(batch, groups, weights=True)
    split = _plan(batch, groups, first_weighted, budget=17)
    assert len(split) == 2 and all(call.has_sharing for call in split)
    one_engine, one = _run_mode(batch, _plan(batch), "prompt-mean")
    split_engine, out = _run_mode(batch, split, "prompt-mean")
    assert out["avg_loss"] == pytest.approx(one["avg_loss"], abs=ATOL)
    _assert_same(split_engine, one_engine)


def test_an_all_pad_row_does_not_shift_the_per_row_vectors_of_the_rows_after_it():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    batch = _with_row_vectors(batch, groups, weights=True)
    # Row 1 loses every token; it gets no segment, so the later rows' weights must still land on their own rows.
    for key in ("attention_mask", "loss_mask", "input_ids", "position_ids"):
        batch[key][1] = 0
    plan = _plan(batch, groups, first_weighted)
    assert any(call.has_sharing for call in plan)
    _, on = _run_mode(batch, plan, "prompt-mean")
    _, off = _run_mode(batch, _plan(batch), "prompt-mean")
    assert on["avg_loss"] == pytest.approx(off["avg_loss"], abs=ATOL)


def _near_policy(batch, seed=3):
    """Behavior log-probs near the tiny LM's (about ``-log(VOCAB)``), so ratio masks keep some tokens and drop others."""
    generator = torch.Generator().manual_seed(seed)
    old = -torch.log(torch.tensor(float(VOCAB))) + 0.4 * torch.randn(batch["loss_mask"].shape, generator=generator)
    return {**batch, "old_log_probs_shifted": old.double()}


def _with_echo(batch, groups):
    """Turn each row's last policy token into an observation token that also trains with NLL (``sft_mask``)."""
    out = _with_row_vectors(batch, groups)
    loss_mask = out["loss_mask"].clone()
    observation = torch.zeros_like(loss_mask)
    for row in range(int(loss_mask.shape[0])):
        cols = loss_mask[row].nonzero().flatten()
        if cols.numel() > 1:
            loss_mask[row, cols[-1]] = 0
            observation[row, cols[-1]] = 1
    out.update(
        loss_mask=loss_mask,
        sft_mask=observation.clone(),
        echo_observation_mask=observation,
        echo_observation_token_counts=observation.sum(1),
    )
    return out


SEQUENCE_LEVEL_CONFIGS = {
    "gspo": {"importance_sampling_level": "sequence"},
    "gspo_sapo": {"importance_sampling_level": "sequence", "use_sapo_loss": True},
    "cispo_ratio_masks": {
        "use_cispo_loss": True,
        "ratio_stats": True,
        "ratio_mask_bounds_pos": [0.7, 1.4],
        "ratio_mask_bounds_neg": [0.7, 1.4],
        "seq_mask_bounds_pos": [-0.3, 0.3],
        "seq_mask_bounds_neg": [-0.3, 0.3],
    },
    "cispo_m2": {"use_cispo_loss": True, "ratio_m2_threshold": 1e-3},
    "cispo_mean_k3": {
        "use_cispo_loss": True,
        "seq_mask_stat": "mean_k3",
        "seq_mask_bounds_pos": [-0.3, 0.3],
        "seq_mask_bounds_neg": [-0.3, 0.3],
    },
}


@pytest.mark.parametrize("name", sorted(SEQUENCE_LEVEL_CONFIGS))
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean"])
def test_sequence_level_losses_match_without_sharing(name, mode):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    _assert_sharing_matches(
        _near_policy(_with_row_vectors(batch, groups)), groups, first_weighted, mode, **SEQUENCE_LEVEL_CONFIGS[name]
    )


def test_sequence_level_metrics_count_each_row_once_under_sharing():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    batch = _near_policy(_with_row_vectors(batch, groups))
    config = SEQUENCE_LEVEL_CONFIGS["cispo_ratio_masks"]
    _, on = _run_mode(batch, _plan(batch, groups, first_weighted), "token-mean", **config)
    _, off = _run_mode(batch, _plan(batch), "token-mean", **config)
    counted = [key for key in off["metrics"] if "sequence_count" in key]
    assert float(off["metrics"]["seq_mask_dropped_sequence_count"]) > 0
    assert sum(float(off["metrics"][key]) for key in counted if "seq_stat_bin" in key) == 6
    for key in counted:
        assert float(on["metrics"][key]) == pytest.approx(float(off["metrics"][key])), key


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean", "prompt-mean"])
def test_echo_matches_without_sharing(mode):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    batch = _with_echo(batch, groups)
    rows = int(batch["input_ids"].shape[0])
    processing = {
        "loss_fn": "ap_grpo_echo_v1",
        "post": ["compute_logprobs"],
        "config": {"loss_agg_mode": mode, "aux_ce_weight": 0.3, "echo_global_num_sequences": rows},
    }
    if mode == "prompt-mean":
        batch["sequence_loss_weights"] = torch.ones(rows, dtype=torch.float64)
    results = []
    for plan in (_plan(batch), _plan(batch, groups, first_weighted)):
        engine = Engine()
        result = execute_calls(engine, batch, META, processing, plan, backward=True, device="cpu", return_tensors=True)
        results.append((engine, result))
    (off_engine, off), (on_engine, on) = results
    assert any(call.has_sharing for call in _plan(batch, groups, first_weighted))
    assert on["avg_loss"] == pytest.approx(off["avg_loss"], abs=ATOL)
    _assert_same(on_engine, off_engine)
    for key, value in off["metrics"].items():
        assert float(on["metrics"][key]) == pytest.approx(float(value), rel=1e-5, abs=1e-9), key


@pytest.mark.parametrize("mode", ["seq-mean-token-sum", "seq-mean-token-mean"])
def test_verl_grpo_sharing_matches_no_sharing(mode):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": mode}
    runs = []
    for plan in (_plan(batch, budget=24), _plan(batch, groups, first_weighted, budget=24)):
        engine = Engine()
        result = execute_calls(engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
        runs.append((engine, result, any(call.has_sharing for call in plan)))
    (off_engine, off, _), (on_engine, on, shared) = runs
    assert shared
    _assert_same(on_engine, off_engine)
    assert on["avg_loss"] == pytest.approx(off["avg_loss"], abs=1e-9)


@require_torch_gpu
@pytest.mark.parametrize("sharing", [False, True])
def test_pack_call_orders_per_row_vectors_by_segment_on_gpu(sharing):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    batch = _with_row_vectors(batch, groups, weights=True)
    plan = _plan(batch, groups, first_weighted) if sharing else _plan(batch)
    on_gpu = {key: value.cuda() for key, value in batch.items()}
    for call in plan:
        want = pack_call(batch, META, call, "cpu")
        got = pack_call(on_gpu, META, call, "cuda")
        for key in ("prompt_group_ids", "sequence_loss_weights"):
            assert got.context[key].is_cuda and got.context[key].shape[0] == want.layout.num_segments
            assert torch.equal(got.context[key].cpu(), want.context[key]), key


def test_prompt_mean_with_prompt_token_counts_follows_each_prompt_under_sharing():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    batch = _with_prompt_token_counts(_with_row_vectors(batch, groups), groups)
    # A prompt's count is its own, not what the plain sum over its rows would give: scale one prompt's.
    batch["prompt_token_counts"][list(groups[0])] *= 2.0
    _assert_sharing_matches(batch, groups, first_weighted, "prompt-mean")


def test_pack_call_gives_a_shared_root_its_group_value_or_a_neutral_weight():
    batch, groups, first_weighted = _shard((6,), ((5, 4, 3, 5),))
    batch = _with_prompt_token_counts(_with_row_vectors(batch, groups, weights=True), groups)
    batch["prompt_token_counts"] += 0.5
    split = _plan(batch, groups, first_weighted, budget=17)
    assert len(split) == 2 and all(call.has_sharing for call in split)
    for call in split:
        packed = pack_call(batch, META, call, "cpu")
        layout = packed.layout
        roots = layout.shared_roots
        assert roots.sum() == 1
        rows = torch.as_tensor(call.rows)[layout.segment_row]
        # Weights follow each continuation's own row, a root carries none.
        assert torch.equal(
            packed.context["sequence_loss_weights"][~roots], batch["sequence_loss_weights"][rows[~roots]]
        )
        assert float(packed.context["sequence_loss_weights"][roots]) == 0.0
        # A prompt's count and id are the group's on every segment, root included.
        assert torch.equal(packed.context["prompt_token_counts"], batch["prompt_token_counts"][rows])
        assert torch.equal(packed.context["prompt_group_ids"], batch["prompt_group_ids"][rows])


def test_prompt_mean_refuses_group_ids_that_are_not_one_per_segment():
    from arctic_platform.rl.processors.functional import agg_loss

    loss_mat, loss_mask = torch.ones(7), torch.ones(7)
    cu_seqlens = torch.tensor([0, 2, 4, 7], dtype=torch.int32)
    with pytest.raises(ValueError, match="one value per sequence.*got 2 for 3"):
        agg_loss(loss_mat, loss_mask, "prompt-mean", cu_seqlens=cu_seqlens, prompt_group_ids=torch.tensor([0, 1]))
    out = agg_loss(loss_mat, loss_mask, "prompt-mean", cu_seqlens=cu_seqlens, prompt_group_ids=torch.tensor([0, 0, 1]))
    assert float(out) == pytest.approx(1.0)


def test_verl_seq_mean_token_sum_norm_runs_with_an_actor_scale_factor():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": "seq-mean-token-sum-norm", "loss_scale_factor": 7}
    runs = []
    for plan in (_plan(batch), _plan(batch, groups, first_weighted)):
        engine = Engine()
        result = execute_calls(engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
        runs.append((engine, result))
    (off_engine, off), (on_engine, on) = runs
    _assert_same(on_engine, off_engine)
    assert on["avg_loss"] == pytest.approx(off["avg_loss"], abs=1e-9)
    # seq-mean-token-sum / 7: the same request with plain token-sum and no norm is 7 times the loss.
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": "seq-mean-token-sum"}
    plain = execute_calls(Engine(), verl, meta, VERL_PROCESSING, _plan(batch), backward=True, device="cpu")
    assert plain["avg_loss"] == pytest.approx(7 * off["avg_loss"], abs=1e-8)


def _predict_next_request(verl, meta, groups):
    """The same verl request after the client moved it onto the logits (no ``prompts``), and its planned calls."""
    from arctic_platform.common.call_plan import CallPlanSettings
    from arctic_platform.common.call_plan import plan_request_calls
    from arctic_platform.integrations.verl.update_frame import update_to_predict_next

    payload = {"batch": {key: value for key, value in verl.items() if key != "prompts"}, "meta": dict(meta)}
    group_ids = torch.zeros(int(verl["input_ids"].shape[0]), dtype=torch.long)
    for number, group in enumerate(groups):
        group_ids[group] = number
    payload["batch"]["prompt_group_ids"] = group_ids
    update_to_predict_next(payload)
    (plan,) = plan_request_calls([payload["batch"]], payload["meta"], CallPlanSettings(prefix_sharing=True))
    return payload["batch"], payload["meta"], plan


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum", "seq-mean-token-mean"])
def test_verl_predict_next_request_without_prompts_matches_the_token_aligned_one(mode):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": mode}
    reference = Engine()
    want = execute_calls(reference, verl, meta, VERL_PROCESSING, _plan(batch), backward=True, device="cpu")
    moved, moved_meta, plan = _predict_next_request(verl, meta, groups)
    assert moved_meta["loss_frame"] == "predict_next" and "prompts" not in moved
    assert "old_log_probs" not in moved and "old_log_probs_shifted" in moved
    assert any(call.has_sharing for call in plan)
    engine = Engine()
    got = execute_calls(engine, moved, moved_meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    _assert_same(engine, reference)
    assert got["avg_loss"] == pytest.approx(want["avg_loss"], abs=1e-9)


def test_verl_predict_next_request_with_a_kl_term_matches_the_token_aligned_one():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "use_kl_loss": True, "kl_loss_coef": 0.3}
    generator = torch.Generator().manual_seed(11)
    verl["ref_log_prob"] = -torch.rand(verl["input_ids"].shape, generator=generator, dtype=torch.float64)
    reference = Engine()
    want = execute_calls(reference, verl, meta, VERL_PROCESSING, _plan(batch), backward=True, device="cpu")
    moved, moved_meta, plan = _predict_next_request(verl, meta, groups)
    engine = Engine()
    got = execute_calls(engine, moved, moved_meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    assert (
        want["avg_loss"]
        != execute_calls(
            Engine(),
            verl,
            {**meta, "actor_config": {**meta["actor_config"], "use_kl_loss": False}},
            VERL_PROCESSING,
            _plan(batch),
            backward=True,
            device="cpu",
        )["avg_loss"]
    )
    _assert_same(engine, reference)
    assert got["avg_loss"] == pytest.approx(want["avg_loss"], abs=1e-9)


def test_a_token_aligned_verl_request_without_prompts_says_what_it_needs():
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    bare = {key: value for key, value in verl.items() if key != "prompts"}
    with pytest.raises(ValueError, match="needs 'prompts'.*loss_frame='predict_next'"):
        execute_calls(
            Engine(),
            bare,
            {**meta, "loss_frame": "token_aligned"},
            VERL_PROCESSING,
            _plan(batch),
            backward=True,
            device="cpu",
        )


def test_a_predict_next_declaration_runs_on_a_loss_that_does_not_read_the_frame():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    declared = execute_calls(
        Engine(),
        batch,
        {**META, "loss_frame": "predict_next"},
        {"loss_fn": "ap_grpo", "post": ["compute_logprobs"], "config": {}},
        plan,
        backward=True,
        device="cpu",
    )
    undeclared = execute_calls(
        Engine(),
        batch,
        META,
        {"loss_fn": "ap_grpo", "post": ["compute_logprobs"], "config": {}},
        plan,
        backward=True,
        device="cpu",
    )
    assert declared["avg_loss"] == undeclared["avg_loss"]


def test_verl_grpo_names_the_missing_snapshot_key_for_the_declared_frame():
    from arctic_platform.integrations.verl.grpo_loss import verl_grpo_loss

    _, meta = _verl_request(_shard(PROMPTS, RESPONSES)[0])
    batch = {"response_mask": torch.ones(4), "old_log_probs": torch.zeros(4), "advantages": torch.zeros(4)}
    with pytest.raises(KeyError, match="old_log_probs_shifted.*predict_next"):
        verl_grpo_loss({"logprobs": torch.zeros(1, 4)}, batch, {**meta, "loss_frame": "predict_next"}, {}, "cpu")


def test_pack_call_reads_the_declared_frame_when_it_checks_the_shared_prefix():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    plan = _plan(batch, groups, first_weighted)
    call = next(call for call in plan if call.has_sharing)
    # Token-aligned, the first response token's logit is the last prompt cell, which every row of a group shares.
    # Move the weight one token earlier and the guard must see a weight on a shared logit.
    early = verl["response_mask"].clone()
    early[:, PROMPT_WIDTH - 1] = verl["attention_mask"][:, PROMPT_WIDTH - 1]
    request = {**verl, "loss_mask": early}
    pack_call(request, meta, call, "cpu", loss=True)
    with pytest.raises(ValueError, match="shared prefix"):
        pack_call(request, {**meta, "loss_frame": "token_aligned"}, call, "cpu", loss=True)


def test_a_token_aligned_declaration_is_refused_by_a_predict_next_loss_and_read_by_verl_grpo():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    with pytest.raises(ValueError, match="predict-next frame"):
        execute_calls(
            Engine(),
            batch,
            {**META, "loss_frame": "token_aligned"},
            {"loss_fn": "ap_grpo", "post": ["compute_logprobs"], "config": {}},
            plan,
            backward=True,
            device="cpu",
        )
    verl, meta = _verl_request(batch)
    reference = execute_calls(Engine(), verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    declared = execute_calls(
        Engine(), verl, {**meta, "loss_frame": "token_aligned"}, VERL_PROCESSING, plan, backward=True, device="cpu"
    )
    assert declared["avg_loss"] == reference["avg_loss"]


def test_verl_grpo_refuses_predict_next_with_zorro_train_enable():
    from arctic_platform.integrations.verl.grpo_loss import verl_grpo_loss

    _, meta = _verl_request(_shard(PROMPTS, RESPONSES)[0])
    meta = {**meta, "zorro_train_enable": True, "loss_frame": "predict_next"}
    with pytest.raises(ValueError, match="token-aligned"):
        verl_grpo_loss(
            {"logprobs": torch.zeros(1, 4)},
            {"response_mask": torch.ones(4), "old_log_probs": torch.zeros(4), "advantages": torch.zeros(4)},
            meta,
            {},
            "cpu",
        )


# --- the tiled `memory` logits head ---------------------------------------------------------------------------
# The head works in float32 like the compute_logprobs post it replaces.
HEAD_ATOL = 1e-5
ROWS_PER_TILE = 5


def _memory_meta(**extra):
    peak_gib = ROWS_PER_TILE * VOCAB * 4 / 2**30
    return {**META, "logits_optimization": "memory", "logits_optimization_peak_mem_size_in_gib": peak_gib, **extra}


def _execute_with(batch, plan, meta):
    engine = Engine(0)
    result = execute_calls(engine, batch, meta, PROCESSING, plan, backward=True, device="cpu", return_tensors=True)
    return engine, result


def test_memory_head_matches_compute_and_never_builds_the_logits():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted)
    ref_engine, ref = _execute_with(batch, plan, {**META, "logits_optimization": "compute"})
    engine, result = _execute_with(batch, plan, _memory_meta())
    assert result["avg_loss"] == pytest.approx(ref["avg_loss"], abs=HEAD_ATOL)
    torch_assert_close(
        _weighted(result["batch"]["logprobs"], batch),
        _weighted(ref["batch"]["logprobs"], batch),
        atol=HEAD_ATOL,
        rtol=0,
    )
    _assert_same(engine, ref_engine, atol=HEAD_ATOL)
    module = engine.module
    assert module.seen == {"output_hidden_states": True, "logits_to_keep": 1}
    # Tiles are cut at the budget, the single kept position is the only other projection, and backward replays them.
    assert max(module.head_rows) <= ROWS_PER_TILE
    assert sum(rows > 1 for rows in module.head_rows) >= 2 * sum(call.tokens > ROWS_PER_TILE for call in plan)
    assert max(ref_engine.module.head_rows) == max(call.tokens for call in plan)


def test_memory_head_needs_a_logprob_post_and_no_zorro():
    from arctic_platform.rl.processors.pipeline import _uses_tiled_head

    meta = _memory_meta()
    assert _uses_tiled_head(meta, ["compute_logprobs"])
    assert _uses_tiled_head(meta, ["apply_temperature", "compute_entropy_and_logprobs"])
    assert not _uses_tiled_head(meta, [])
    assert not _uses_tiled_head(meta, ["identity", "compute_entropy"])
    assert not _uses_tiled_head({**meta, "zorro_train_enable": True}, ["compute_logprobs"])
    assert not _uses_tiled_head({**meta, "logits_optimization": "compute"}, ["compute_logprobs"])


@pytest.mark.parametrize(
    ("posts", "temperature", "entropy", "with_labels"),
    [
        (["compute_logprobs"], 1.0, False, True),
        (["compute_logprobs"], 0.7, False, False),
        (["apply_temperature", "compute_entropy_and_logprobs"], 0.7, True, False),
        (["compute_entropy_and_logprobs"], 0.7, True, True),
    ],
)
def test_memory_head_scores_what_the_post_it_replaces_scores(posts, temperature, entropy, with_labels):
    """Temperature only with ``apply_temperature``; labels only for ``compute_logprobs``; ``-100`` scores zero."""
    from arctic_platform.rl.processors.pipeline import POST_PROCESSORS
    from arctic_platform.rl.processors.pipeline import _resolve_fn
    from arctic_platform.rl.processors.pipeline import _tiled_head_outputs

    torch.manual_seed(3)
    engine = Engine(0)
    module = engine.module.float()
    ids = torch.randint(1, VOCAB, (1, 12))
    labels = torch.randint(1, VOCAB, (1, 12))
    labels[0, 3:6] = -100
    batch = {"input_ids": ids, **({"labels": labels} if with_labels else {})}
    meta = _memory_meta(temperature=temperature, calculate_entropy=entropy)
    hidden = torch.randn(1, 12, 16)
    logits = module.head(hidden)

    reference = {"logits": logits.clone()}
    post_meta = {**meta, "logits_optimization": "none"}
    for name in posts:
        reference.update(_resolve_fn(POST_PROCESSORS, name)(reference, batch, post_meta, "cpu"))
    outputs = _tiled_head_outputs(engine, {"hidden_states": (hidden,)}, batch, meta, posts)

    torch_assert_close(outputs["logprobs"], reference["logprobs"], atol=HEAD_ATOL, rtol=0)
    if entropy:
        torch_assert_close(outputs["entropy"], reference["entropy"], atol=HEAD_ATOL, rtol=0)
    else:
        assert "entropy" not in outputs
    if with_labels and "compute_logprobs" in posts:
        assert bool((outputs["logprobs"][labels == -100] == 0).all())
        assert bool((outputs["logprobs"][labels != -100] != 0).all())


def test_memory_head_asks_for_hidden_states():
    from arctic_platform.rl.processors.pipeline import _tiled_head_outputs

    with pytest.raises(ValueError, match="hidden_states"):
        _tiled_head_outputs(
            Engine(0),
            {"logits": torch.zeros(1)},
            {"input_ids": torch.zeros(1, 2, dtype=torch.long)},
            _memory_meta(),
            ["compute_logprobs"],
        )


def test_memory_head_rejects_labels_of_the_wrong_size():
    from arctic_platform.rl.processors.pipeline import _tiled_head_outputs

    batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long), "labels": torch.zeros(1, 3, dtype=torch.long)}
    with pytest.raises(ValueError, match="incompatible"):
        _tiled_head_outputs(
            Engine(0), {"hidden_states": (torch.zeros(1, 4, 16),)}, batch, _memory_meta(), ["compute_logprobs"]
        )


def test_memory_head_syncs_the_tile_count_across_ranks(monkeypatch):
    from arctic_platform.common.utils import tiled_logits

    seen = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op: tensor.fill_(7))
    monkeypatch.setattr(
        tiled_logits.TiledLogProbEntropy,
        "apply",
        lambda *args: seen.append(args[6]) or (torch.zeros(4), None),
    )
    tiled_logits.memory_logprobs_entropy_from_hidden(
        Engine(0).module, torch.zeros(1, 4, 16, dtype=torch.double), torch.zeros(1, 4, dtype=torch.long)
    )
    assert seen == [7]


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_memory_head_is_refused_under_sequence_parallelism(sequence_parallel):
    from arctic_platform.rl.processors.pipeline import check_request_logits_optimization

    batch, _, _ = _shard(PROMPTS, RESPONSES)
    request = {"batch": batch, "meta": _memory_meta(), "processing": PROCESSING}
    if sequence_parallel:
        with pytest.raises(ValueError, match="sequence parallelism"):
            check_request_logits_optimization(request, sequence_parallel=True)
        zorro = {**request, "meta": _memory_meta(zorro_train_enable=True)}
        check_request_logits_optimization(zorro, sequence_parallel=True)
    else:
        check_request_logits_optimization(request, sequence_parallel=False)
