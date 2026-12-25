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
from arctic_platform.rl.processors import execute as execute_module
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

    def forward(self, input_ids, position_ids, use_cache=False, **_kwargs):
        ids, pos = input_ids.reshape(-1), position_ids.reshape(-1)
        hidden = self.embed(ids) + self.pos(pos)
        hidden = hidden + self.attn(hidden, pos)
        return {"logits": self.head(hidden).unsqueeze(0)}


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


def test_a_call_whose_replayed_routes_unshare_a_group_is_refused_rather_than_run_over_its_budget():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    (call,) = [call for call in _plan(batch, groups, first_weighted) if call.has_sharing][:1]
    routes = torch.zeros(*batch["input_ids"].shape, 2, 1, dtype=torch.long)
    pack_call({**batch, "routed_experts": routes}, META, call, "cpu")
    row = call.groups[0].rows[1]
    routes[row, batch["attention_mask"][row].nonzero()[0, 0], 0, 0] = 1
    with pytest.raises(ValueError, match="replayed routed_experts disagree"):
        pack_call({**batch, "routed_experts": routes}, META, call, "cpu")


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


@pytest.mark.parametrize("sharing", [False, True])
def test_verl_grpo_planned_calls_match_todays_gas_loop(sharing):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    reference = Engine()
    losses, metrics = [], []
    for rows in torch.arange(int(batch["input_ids"].shape[0])).tensor_split(2):
        chunk = select_rows(verl, rows, int(batch["input_ids"].shape[0]))
        out = run_pipeline(reference, (), dict(chunk), dict(meta), VERL_PROCESSING, "cpu", return_tensors=True)
        losses.append(out["avg_loss"])
        metrics.append(out["metrics"])
    plan = _plan(batch, groups, first_weighted, budget=24) if sharing else _plan(batch, budget=24)
    assert len({call.source_index for call in plan}) > 1
    assert any(call.has_sharing for call in plan) == sharing
    engine = Engine()
    result = execute_calls(engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    _assert_same(engine, reference)
    # verl_grpo divides by the request's token count: each call reports its share, the request's loss is their sum.
    assert sum(losses) == pytest.approx(result["avg_loss"], abs=1e-9)
    want = combine_metric_microbatches(metrics)
    assert result["metrics"].keys() == want.keys()
    for key, value in want.items():
        assert result["metrics"][key] == pytest.approx(value, abs=1e-9), key


@pytest.mark.parametrize(
    "mode, total", [("token-mean", "batch_num_tokens"), ("seq-mean-token-sum", "global_batch_size")]
)
def test_verl_grpo_refuses_a_request_without_the_total_it_divides_by(mode, total):
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": mode}
    meta[total] = None
    with pytest.raises(ValueError, match=f"needs the request's {total}"):
        run_pipeline(Engine(), (), dict(verl), meta, VERL_PROCESSING, "cpu", return_tensors=True)


class _CountingEngine(Engine):
    forwards = 0

    def __call__(self, *args, **kwargs):
        type(self).forwards += 1
        return super().__call__(*args, **kwargs)


@pytest.mark.parametrize(
    "mode, sharing, refusal",
    [
        # A packed call is one [T] row to verl's agg_loss: these two modes would change with how a budget cuts calls.
        ("seq-mean-token-mean", False, "does not support loss_agg_mode='seq-mean-token-mean'"),
        ("seq-mean-token-sum-norm", False, "does not support loss_agg_mode='seq-mean-token-sum-norm'"),
        # A sharing layout supports token-mean only; the refusal comes before the first forward, agreed with the rest.
        ("seq-mean-token-sum", True, "prefix sharing does not support loss_agg_mode='seq-mean-token-sum'"),
    ],
)
def test_verl_grpo_refuses_what_a_packed_call_cannot_aggregate_before_any_forward(mode, sharing, refusal):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": mode}
    plan = _plan(batch, groups, first_weighted, budget=24) if sharing else _plan(batch)
    assert any(call.has_sharing for call in plan) is sharing
    _CountingEngine.forwards = 0
    with pytest.raises(ValueError, match=refusal):
        execute_calls(_CountingEngine(), verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    assert _CountingEngine.forwards == 0


@pytest.mark.parametrize(
    "config, refusal",
    [
        (
            {"loss_agg_mode": "seq-mean-token-mean"},
            "prefix sharing does not support loss_agg_mode='seq-mean-token-mean'",
        ),
        ({"importance_sampling_level": "sequence"}, "importance_sampling_level='sequence'"),
        ({"use_cispo_loss": True, "ratio_stats": True}, "prefix sharing does not support ratio masks"),
        ({"use_cispo_loss": True, "ratio_mask_bounds_pos": [0.5, 2.0]}, "prefix sharing does not support ratio masks"),
        ({"aux_ce_weight": 0.1}, r"prefix sharing does not support ECHO \(aux_ce_weight\)"),
    ],
)
def test_grpo_refuses_what_a_sharing_layout_cannot_total_before_any_forward(config, refusal):
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted, budget=24)
    assert any(call.has_sharing for call in plan)
    processing = {**PROCESSING, "config": {"loss_agg_mode": "token-mean", **config}}
    _CountingEngine.forwards = 0
    with pytest.raises(ValueError, match=refusal):
        execute_calls(_CountingEngine(), batch, META, processing, plan, backward=True, device="cpu")
    assert _CountingEngine.forwards == 0


def test_an_empty_schedule_is_refused_with_the_other_pre_forward_refusals(monkeypatch):
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    peers = _PeerRanks()
    monkeypatch.setattr(execute_module, "dist", peers)
    with pytest.raises(ValueError, match="needs at least one call"):
        execute_calls(Engine(), batch, META, PROCESSING, [], backward=True, device="cpu")
    assert peers.calls == 1 and peers.flags == [1]


def test_verl_grpo_refuses_a_missing_request_total_before_any_forward():
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    meta["batch_num_tokens"] = None
    _CountingEngine.forwards = 0
    with pytest.raises(ValueError, match="needs the request's batch_num_tokens"):
        execute_calls(_CountingEngine(), verl, meta, VERL_PROCESSING, _plan(batch), backward=True, device="cpu")
    assert _CountingEngine.forwards == 0


def test_verl_grpo_still_runs_token_mean_and_seq_mean_token_sum_on_packed_calls():
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    for mode in ("token-mean", "seq-mean-token-sum"):
        verl, meta = _verl_request(batch)
        meta["actor_config"] = {**meta["actor_config"], "loss_agg_mode": mode}
        engine = Engine()
        execute_calls(engine, verl, meta, VERL_PROCESSING, _plan(batch), backward=True, device="cpu")
        assert engine.backwards == 1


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


def test_a_normalizing_loss_reports_the_same_loss_however_many_calls_cut_the_shard():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    whole = _plan(batch)
    cut = _plan(batch, groups, first_weighted, budget=24)
    assert len(whole) == 1 and len(cut) > 1
    one = execute_calls(Engine(), verl, meta, VERL_PROCESSING, whole, backward=True, device="cpu", budgeted=True)
    many = execute_calls(Engine(), verl, meta, VERL_PROCESSING, cut, backward=True, device="cpu", budgeted=True)
    assert many["avg_loss"] == pytest.approx(one["avg_loss"], abs=1e-9)


def test_trl_grpo_reports_the_same_loss_metric_however_many_calls_cut_the_shard():
    import arctic_platform.integrations.trl.loss  # noqa: F401  registers trl_grpo

    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    rows = int(batch["input_ids"].shape[0])
    trl = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "position_ids": batch["position_ids"],
        "loss_mask": batch["loss_mask"],
        "advantages": batch["advantages"],
        "old_log_probs": batch["old_log_probs_shifted"],
    }
    meta = {
        **META,
        "epsilon_low": 0.2,
        "epsilon_high": 0.2,
        "batch_num_tokens": int(batch["loss_mask"].sum()),
        "dp_size": 1,
    }
    processing = {"loss_fn": "trl_grpo", "post": ["compute_logprobs"], "config": {}}
    whole = _plan(batch)
    cut = _plan(batch, groups, first_weighted, budget=24)
    assert len(whole) == 1 and len(cut) > 1 and rows > 1
    one = execute_calls(Engine(), trl, meta, processing, whole, backward=True, device="cpu", budgeted=True)
    many = execute_calls(Engine(), trl, meta, processing, cut, backward=True, device="cpu", budgeted=True)
    assert many["avg_loss"] == pytest.approx(one["avg_loss"], abs=1e-9)
    assert many["metrics"]["loss"] == pytest.approx(one["metrics"]["loss"], abs=1e-9)
    assert many["metrics"]["loss"] == pytest.approx(many["avg_loss"], abs=1e-9)


def test_a_rank_with_a_standing_refusal_stops_every_rank_before_its_first_forward(monkeypatch):
    verl, meta, plan = _two_rank_request()
    peers = _PeerRanks()
    monkeypatch.setattr(execute_module, "dist", peers)
    engine = Engine()
    with pytest.raises(RuntimeError, match="holds partial gradients"):
        execute_calls(
            engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu", refusal="holds partial gradients"
        )
    assert peers.flags == [1] and engine.backwards == 0


def test_a_refusal_after_the_first_forward_leaves_the_boundary_flag_alone(monkeypatch):
    verl, meta, plan = _two_rank_request()
    assert len(plan) > 1
    monkeypatch.setattr(execute_module, "dist", _PeerRanks(fails_on=2))
    engine = Engine()
    with pytest.raises(RuntimeError, match="another rank refused"):
        execute_calls(engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    assert engine.boundaries == [] and engine.backwards == 0


def test_a_budget_that_leaves_one_call_runs_an_undeclared_reduction():
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    whole = _plan(batch)
    assert len([call for call in whole if not call.is_padding]) == 1
    undeclared = resolve_loss("verl_grpo")
    undeclared.capabilities = frozenset()
    for plan in (whole, _plan(batch, call_count=3)):
        engine = Engine()
        execute_calls(
            engine,
            verl,
            meta,
            VERL_PROCESSING,
            plan,
            backward=True,
            device="cpu",
            loss_object=undeclared,
            budgeted=True,
        )
        assert engine.backwards == len(plan)


def test_an_undeclared_loss_is_refused_when_padding_calls_unbalance_its_shard():
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    undeclared = resolve_loss("verl_grpo")
    undeclared.capabilities = frozenset()

    def run(plan, loss_object, **kwargs):
        engine = Engine()
        execute_calls(
            engine,
            verl,
            meta,
            VERL_PROCESSING,
            plan,
            device="cpu",
            loss_object=loss_object,
            budgeted=False,
            **kwargs,
        )
        return engine

    padded = _plan(batch, call_count=3)
    assert any(call.is_padding for call in padded)
    # Without a token budget, padding calls beside an undeclared loss weigh this shard's rows against its peers'.
    with pytest.raises(ValueError, match="fewer rows with tokens than gradient_accumulation_steps"):
        run(padded, undeclared, backward=True)
    engine = run(padded, undeclared, backward=False)
    assert engine.backwards == 0
    # A loss that divides by the request's tokens, and a shard with no padding, are unaffected.
    assert run(padded, resolve_loss("verl_grpo"), backward=True).backwards == len(padded)
    assert run(_plan(batch), undeclared, backward=True).backwards == 1


def test_a_forward_only_request_runs_an_undeclared_reduction_under_a_budget():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    plan = _plan(batch, groups, first_weighted, budget=24)
    undeclared = resolve_loss("verl_grpo")
    undeclared.capabilities = frozenset()
    result = execute_calls(
        Engine(),
        verl,
        meta,
        VERL_PROCESSING,
        plan,
        backward=False,
        device="cpu",
        loss_object=undeclared,
        budgeted=True,
    )
    assert "batch" in result


class _PeerRanks:
    """Stands in for ``torch.distributed`` with one peer that reports a failure on its ``fails_on``-th agreement."""

    ReduceOp = torch.distributed.ReduceOp

    def __init__(self, fails_on=None):
        self.fails_on, self.calls, self.flags = fails_on, 0, []

    def is_available(self):
        return True

    def is_initialized(self):
        return True

    def get_world_size(self):
        return 2

    def all_reduce(self, tensor, op=None):
        assert op == self.ReduceOp.MAX
        self.calls += 1
        self.flags.append(int(tensor))
        if self.fails_on == self.calls:
            tensor.fill_(1)


def _two_rank_request():
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    verl, meta = _verl_request(batch)
    return verl, meta, _plan(batch, groups, first_weighted, budget=24)


def test_ranks_agree_before_the_first_forward_so_a_peers_refusal_stops_this_rank_too(monkeypatch):
    verl, meta, plan = _two_rank_request()
    peers = _PeerRanks(fails_on=1)
    monkeypatch.setattr(execute_module, "dist", peers)
    engine = Engine()
    with pytest.raises(RuntimeError, match="another rank refused"):
        execute_calls(engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    assert peers.calls == 1 and engine.backwards == 0


def test_a_rank_that_refuses_alone_reports_it_to_its_peers_and_raises_its_own_error(monkeypatch):
    verl, meta, plan = _two_rank_request()
    undeclared = resolve_loss("verl_grpo")
    undeclared.capabilities = frozenset()
    peers = _PeerRanks()
    monkeypatch.setattr(execute_module, "dist", peers)
    engine = Engine()
    with pytest.raises(ValueError, match="declares no packed reduction"):
        execute_calls(
            engine,
            verl,
            meta,
            VERL_PROCESSING,
            plan,
            backward=True,
            device="cpu",
            loss_object=undeclared,
            budgeted=True,
        )
    assert peers.flags == [1] and engine.backwards == 0


def test_ranks_agree_after_every_call_so_a_peers_late_refusal_stops_the_backward(monkeypatch):
    verl, meta, plan = _two_rank_request()
    peers = _PeerRanks(fails_on=3)
    monkeypatch.setattr(execute_module, "dist", peers)
    engine = Engine()
    with pytest.raises(RuntimeError, match="another rank refused"):
        execute_calls(engine, verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    assert peers.calls == 3 and engine.backwards == 1
    clean = _PeerRanks()
    monkeypatch.setattr(execute_module, "dist", clean)
    execute_calls(Engine(), verl, meta, VERL_PROCESSING, plan, backward=True, device="cpu")
    assert clean.calls == 1 + len(plan) and set(clean.flags) == {0}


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
