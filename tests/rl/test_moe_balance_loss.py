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
"""``moe_balance_loss_coef``: the sequence-level expert-balance term of the GRPO losses.

Every test enters at ``run_pipeline`` with a packed call, as packed dispatch makes it, on a small MoE language
model: two ``MoE`` layers (sigmoid gate, top-2 of 8 experts, normalized and scaled weights) behind the Arctic Platform
LM head, replaying recorded routes. Its tokens do not mix, so a token window of the call is an exact sequence-parallel
shard.
"""

from __future__ import annotations

import math
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from arctic_platform.common.registry import LOSS_FNS
from arctic_platform.common.registry import register_loss_fn
from arctic_platform.model.config import ActivationCheckpointConfig
from arctic_platform.model.implementations.deepseek_v4.moe import DeepseekV4HashRouter
from arctic_platform.model.implementations.moe.layers.lm_head import inject_prime_lm_head
from arctic_platform.model.implementations.moe.layers.moe import MoE
from arctic_platform.model.implementations.moe.layers.moe import MoEArgs
from arctic_platform.model.implementations.moe.layers.moe import _RowScoreSums
from arctic_platform.model.implementations.moe.layers.moe import arm_balance_stats
from arctic_platform.model.implementations.qwen35 import model_builder as qwen35_builder
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors.grpo import grpo_loss
from arctic_platform.rl.processors.pipeline import run_pipeline
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

EXPERTS, TOP_K, DIM, VOCAB, LAYERS = 8, 2, 16, 32, 2
ROWS = (5, 4, 3)
# Expert 7 is never picked; the last token of row 0 is a replay pad row (all zeros) in every layer.
ROUTES = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [0, 0], [4, 5], [5, 6], [6, 0], [0, 2], [1, 3], [2, 4], [3, 5]])
IDS = torch.arange(sum(ROWS)) * 7 % VOCAB
ADVANTAGES = torch.linspace(-1.0, 1.0, sum(ROWS))
_HISTC = torch.histc


def _float_histc(values, *args, **kwargs):
    # The router counts tokens per expert with torch.histc on int64 ids, which only CUDA runs, returning int64.
    return _HISTC(values.float(), *args, **kwargs).to(values.dtype)


@pytest.fixture(autouse=True)
def _cpu_integer_histc(monkeypatch):
    monkeypatch.setattr(torch, "histc", _float_histc)


class _Layer(nn.Module):
    def __init__(self, index: int):
        super().__init__()
        self.index = index
        args = MoEArgs(
            num_experts=EXPERTS,
            num_shared_experts=1,
            score_func="sigmoid",
            route_norm=True,
            route_scale=2.5,
            score_before_experts=False,
            top_k=TOP_K,
            use_grouped_mm=False,
            load_balance_coeff=None,
        )
        self.mlp = MoE(args, dim=DIM, hidden_dim=8)
        self.mlp.ep_comm_backend = "local"

    def forward(self, hidden_states, routed_experts=None):
        routes = None if routed_experts is None else routed_experts[:, :, self.index]
        return hidden_states + self.mlp(hidden_states, routed_experts=routes)


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.layers = nn.ModuleList(_Layer(index) for index in range(LAYERS))

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None, routed_experts=None, **_kwargs):
        hidden_states = self.embed(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, routed_experts)
        return SimpleNamespace(last_hidden_state=hidden_states)


def _model(ac: bool = False, self_replay: bool = False) -> nn.Module:
    torch.manual_seed(0)
    model = nn.Module()
    model.config = SimpleNamespace()
    model.model = _Backbone()
    model.lm_head = nn.Linear(DIM, VOCAB, bias=False)
    for layer in model.model.layers:
        layer.mlp.init_weights(0.5, buffer_device=torch.device("cpu"))
    inject_prime_lm_head(model)
    if ac:
        config = ActivationCheckpointConfig(mode="full", freq=1, router_replay_recompute=self_replay)
        qwen35_builder.apply_ac(model, config)
    return model


class _Engine:
    global_rank = 0

    def __init__(self, model: nn.Module):
        self.module = model

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def backward(self, loss, scale_wrt_gas=True):
        loss.backward()


def _routers(model: nn.Module):
    return [module.router for module in model.modules() if isinstance(module, MoE)]


def _call(first=0, rows=ROWS, pad=0, window=slice(None), advantages=ADVANTAGES):
    """One packed call of ``rows`` from request token ``first``, as packed dispatch makes it: right-padded by ``pad``
    tokens (position 0, zero routes, no loss) folded into the last row, then cut to ``window``; one boundary per
    row."""
    tokens = slice(first, first + sum(rows))
    input_ids = torch.cat([IDS[tokens], torch.zeros(pad, dtype=IDS.dtype)])[window]
    positions = torch.cat([*(torch.arange(length) for length in rows), torch.zeros(pad, dtype=torch.long)])[window]
    # Prediction-aligned: a row's last token predicts nothing of its own row.
    trained = torch.cat([*(torch.arange(length) < length - 1 for length in rows), torch.zeros(pad, dtype=torch.bool)])
    routes = torch.cat([ROUTES[tokens], torch.zeros(pad, TOP_K, dtype=ROUTES.dtype)])[window]
    advantages = torch.cat([advantages[tokens], torch.zeros(pad)])[window]
    start = range(sum(rows) + pad)[window].start
    boundaries = torch.tensor([0, *torch.tensor(rows).cumsum(0).tolist()])
    cu_seqlens = (boundaries.clamp(min=start, max=start + input_ids.numel()) - start).to(torch.int32)
    cu_seqlens[-1] = input_ids.numel()
    batch = dict(
        input_ids=input_ids[None],
        position_ids=positions[None],
        routed_experts=routes[None, :, None, :].expand(1, -1, LAYERS, TOP_K).contiguous(),
    )
    meta = dict(cu_seqlens=cu_seqlens, loss_mask=trained[window], advantages=advantages)
    return batch, meta


def _config(coef=None, **extra):
    config = dict(batch_num_tokens=float(sum(length - 1 for length in ROWS)), dp_size=1, global_batch_size=len(ROWS))
    if coef is not None:
        config["moe_balance_loss_coef"] = coef
    return {**config, **extra}


def _run(model, config, call=None, loss_fn="ap_grpo", backward=True):
    batch, meta = _call() if call is None else call
    processing = dict(loss_fn=loss_fn, post=["compute_logprobs"], config=config)
    model.zero_grad(set_to_none=True)
    result = run_pipeline(_Engine(model), (), batch, meta, processing, "cpu", backward=backward, pack=False)
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return result, grads


def _reference_balance(model, rows=ROWS, routes=ROUTES):
    """Σ over rows of the layer-mean of Σ_i f_i P_i, in float64 from each layer's gate input."""
    inputs = []
    hooks = [router.register_forward_hook(lambda m, args, out: inputs.append(args[0])) for router in _routers(model)]
    with torch.no_grad():
        batch, _ = _call()
        model.model(**batch)
    for hook in hooks:
        hook.remove()
    total = 0.0
    for router, x in zip(_routers(model), inputs):
        scores = torch.sigmoid(x.double() @ router.gate.weight.double().T)
        start = 0
        for length in rows:
            picks, kept = routes[start : start + length], []
            for offset in range(length):
                if picks[offset, 0] != picks[offset, 1]:
                    kept.append(start + offset)
            start += length
            if not kept:
                continue
            load = torch.zeros(EXPERTS, dtype=torch.float64)
            for token in kept:
                load[routes[token]] += EXPERTS / (TOP_K * len(kept))
            mean_score = (scores[kept] / scores[kept].sum(-1, keepdim=True)).mean(0)
            total += float((load * mean_score).sum().detach()) / LAYERS
    return total


def test_absent_and_zero_coefficient_train_bit_identically_and_build_nothing():
    model = _model()
    absent, absent_grads = _run(model, _config())
    assert all(router.balance_rows is None and router.balance_stats == [] for router in _routers(model))
    zero, zero_grads = _run(model, _config(0.0))
    assert all(router.balance_rows is None for router in _routers(model))
    assert zero["avg_loss"] == absent["avg_loss"]
    assert absent_grads.keys() == zero_grads.keys()
    for name in absent_grads:
        torch_assert_equal(zero_grads[name], absent_grads[name], msg=name)
    assert not any(key.startswith(("moe_balance", "loss_term_moe")) for key in zero["metrics"])


def test_term_matches_the_published_formula_and_its_reported_parts():
    model = _model()
    coef = 0.25
    off, _ = _run(model, _config())
    on, _ = _run(model, _config(coef))
    metrics = on["metrics"]
    # 3 rows, float32 sums of at most 5 tokens x 8 experts: ~1e-6 from the float64 oracle; a lost pad-row
    # exclusion or a wrong row boundary moves the sum by > 1e-2.
    assert math.isclose(metrics["moe_balance_loss_sum"], _reference_balance(model), rel_tol=0, abs_tol=1e-5)
    assert metrics["moe_balance_sequence_count"] == len(ROWS)
    assert metrics["moe_balance_loss_coef"] == coef
    assert metrics["loss_term_moe_balance"] == pytest.approx(coef * metrics["moe_balance_loss_sum"] / len(ROWS))
    assert on["avg_loss"] - off["avg_loss"] == pytest.approx(metrics["loss_term_moe_balance"], abs=1e-6)
    # The objective consumed its model output: nothing of it reaches the response batch.
    assert "moe_balance_stats" not in on.get("batch", {})


def test_term_gradient_matches_finite_differences():
    model = _model()
    batch, meta = _call(advantages=torch.zeros(sum(ROWS)))
    config = _config(1.0)
    _, grads = _run(model, config, (batch, meta))
    weight = model.model.layers[1].mlp.router.gate.weight
    analytic = grads["model.layers.1.mlp.router.gate.weight"]
    eps = 1e-2
    for row, column in ((0, 0), (3, 5), (7, 2), (7, 9)):
        values = []
        for sign in (1.0, -1.0):
            with torch.no_grad():
                weight[row, column] += sign * eps
            result, _ = _run(model, config, (batch, meta), backward="loss_only")
            values.append(result["avg_loss"])
            with torch.no_grad():
                weight[row, column] -= sign * eps
        numeric = (values[0] - values[1]) / (2 * eps)
        # Zero advantages leave the balance term alone; float32 loss values over 2 * eps bound the error near 1e-5.
        assert math.isclose(float(analytic[row, column]), numeric, rel_tol=1e-3, abs_tol=2e-5), (row, column)


def test_term_reaches_the_gate_rows_of_experts_no_token_picked():
    model = _model()
    _, without = _run(model, _config())
    _, with_term = _run(model, _config(0.5))
    for layer in range(LAYERS):
        name = f"model.layers.{layer}.mlp.router.gate.weight"
        torch_assert_equal(without[name][EXPERTS - 1], torch.zeros(DIM))
        assert with_term[name][EXPERTS - 1].abs().max() > 1e-4


@pytest.mark.parametrize("self_replay", [False, True])
def test_activation_checkpointing_matches_and_records_each_router_call_once(self_replay):
    from arctic_platform.model.implementations.moe.layers.moe import collect_balance_stats

    plain, checkpointed = _model(), _model(ac=True, self_replay=self_replay)
    batch, meta = _call(advantages=torch.zeros(sum(ROWS)))
    if self_replay:
        del batch["routed_experts"]
    reference, reference_grads = _run(plain, _config(0.5), (batch, meta))
    collected = []

    def collect(routers):
        collected.append(collect_balance_stats(routers))
        return collected[-1]

    with patch("arctic_platform.model.implementations.moe.layers.lm_head.collect_balance_stats", collect):
        result, grads = _run(checkpointed, _config(0.5), (batch, meta))
    assert [stats[0].shape[0] for stats in collected] == [LAYERS]
    # The recompute ran the same ops and recorded nothing: no statistics are left over after the backward.
    assert all(router.balance_stats == [] for router in _routers(checkpointed))
    assert result["avg_loss"] == pytest.approx(reference["avg_loss"], abs=1e-7)
    assert result["metrics"]["loss_term_moe_balance"] == pytest.approx(
        reference["metrics"]["loss_term_moe_balance"], abs=1e-9
    )
    for name, grad in reference_grads.items():
        checkpointed_name = name.replace("model.layers.0.", "model.layers.0._checkpoint_wrapped_module.").replace(
            "model.layers.1.", "model.layers.1._checkpoint_wrapped_module."
        )
        torch_assert_close(grads[checkpointed_name], grad, rtol=0, atol=1e-6, msg=name)


def test_checkpointed_balance_backward_after_another_forward():
    plain, checkpointed = _model(), _model(ac=True)
    _, reference = _run(plain, _config(0.5))
    result, _ = _run(checkpointed, _config(0.5), backward="loss_only")
    _run(checkpointed, _config(), _call(rows=ROWS[:1]), backward="loss_only")
    result["loss_tensor"].backward()
    for name, parameter in checkpointed.named_parameters():
        name = name.replace("_checkpoint_wrapped_module.", "")
        assert (parameter.grad is not None) == (name in reference)
        if name in reference:
            torch_assert_close(parameter.grad, reference[name], rtol=0, atol=1e-6, msg=name)


def test_forward_only_calls_build_nothing_and_the_loss_call_disarms_the_routers():
    model = _model()
    batch, meta = _call()
    before = run_pipeline(_Engine(model), (), batch, meta, dict(post=["compute_logprobs"]), "cpu", backward=False)
    _run(model, _config(0.5))
    assert all(router.balance_rows is None for router in _routers(model))
    after = run_pipeline(_Engine(model), (), batch, meta, dict(post=["compute_logprobs"]), "cpu", backward=False)
    assert all(router.balance_rows is None and router.balance_stats == [] for router in _routers(model))
    torch_assert_equal(after["batch"]["logprobs"], before["batch"]["logprobs"])


def test_top_one_native_routes_support_training_and_no_grad_loss_with_self_replay():
    model = _model(ac=True, self_replay=True)
    for module in model.modules():
        if isinstance(module, MoE):
            module.router.top_k = module.reorderer.top_k = 1
    batch, meta = _call(advantages=torch.zeros(sum(ROWS)))
    replay = batch.pop("routed_experts")[..., :1]
    result, grads = _run(model, _config(0.5), (batch, meta))
    assert result["metrics"]["moe_balance_sequence_count"] == len(ROWS)
    assert any(grad.abs().max() > 0 for name, grad in grads.items() if name.endswith("router.gate.weight"))
    evaluated, grads = _run(model, _config(0.5), (batch, meta), backward=False)
    assert evaluated["avg_loss"] == pytest.approx(result["avg_loss"], abs=1e-7)
    assert not grads
    with pytest.raises(NotImplementedError, match="replay pad"):
        _run(model, _config(0.5), ({**batch, "routed_experts": replay}, meta))


def test_zero_score_replay_pad_has_zero_balance_gradient():
    model = _model()
    pad_id = IDS[4]
    with torch.no_grad():
        model.model.embed.weight[pad_id].fill_(-100)
        _routers(model)[0].gate.weight.fill_(1)
    result, grads = _run(model, _config(0.5), _call(advantages=torch.zeros(sum(ROWS))))
    assert math.isfinite(result["avg_loss"])
    assert all(grad.isfinite().all() for grad in grads.values())
    assert grads["model.embed.weight"][pad_id].count_nonzero() == 0


def test_underflowed_routed_scores_have_neutral_loss_and_zero_gradient():
    scores = torch.tensor([[0.0] * 4, [1e-32, 2e-32, 0.0, 0.0], [1e-26, 2e-26, 3e-26, 4e-26]], requires_grad=True)
    sums = _RowScoreSums.apply(scores, torch.tensor([0, 1, 2]), 4)
    torch_assert_equal(sums[:2], torch.full((2, 4), 0.25))
    torch_assert_close(sums[2], torch.tensor([0.1, 0.2, 0.3, 0.4]), rtol=0, atol=1e-7)
    (sums * torch.arange(4)).sum().backward()
    torch_assert_equal(scores.grad[:2], torch.zeros((2, 4)))
    assert scores.grad.isfinite().all()
    assert scores.grad[2].abs().max() > 0


def test_underflowed_routed_token_keeps_grpo_loss_and_gradients_finite():
    model = _model()
    with torch.no_grad():
        model.model.embed.weight.fill_(1.0)
        _routers(model)[0].gate.weight.fill_(-100.0)
    result, grads = _run(model, _config(0.5), _call(advantages=torch.zeros(sum(ROWS))))
    assert math.isfinite(result["avg_loss"])
    assert all(grad.isfinite().all() for grad in grads.values())


def test_hash_router_is_excluded_from_balance_statistics():
    hash_router = DeepseekV4HashRouter(
        vocab_size=VOCAB,
        dim=DIM,
        num_experts=EXPERTS,
        top_k=TOP_K,
        score_func="sqrtsoftplus",
        route_norm=True,
        route_scale=1.0,
    )
    model = _model()
    model.model.layers[0].mlp.router = hash_router
    native_router = _routers(model)[1]
    rows = (torch.tensor([0]), 1)
    assert arm_balance_stats(nn.ModuleList([hash_router, native_router]), rows, replay=False) == [native_router]
    assert hash_router.balance_rows is None
    with pytest.raises(ValueError, match="score-routed"):
        arm_balance_stats(nn.ModuleList([hash_router]), rows, replay=False)

    from arctic_platform.model.implementations.moe.layers.moe import collect_balance_stats

    recorded = []

    def collect(routers):
        recorded.extend(routers)
        return collect_balance_stats(routers)

    with patch("arctic_platform.model.implementations.moe.layers.lm_head.collect_balance_stats", collect):
        result, _ = _run(model, _config(0.5))
    assert recorded == [native_router]
    assert math.isfinite(result["avg_loss"])


def test_replay_only_discards_a_pick_repeated_in_every_slot():
    model = _model()
    for module in model.modules():
        if isinstance(module, MoE):
            module.router.top_k = module.reorderer.top_k = 3
    batch, meta = _call(rows=(1,))
    batch["routed_experts"] = torch.tensor([1, 1, 2]).expand(1, 1, LAYERS, 3)
    result, _ = _run(model, _config(0.5, global_batch_size=1), (batch, meta))
    assert result["metrics"]["moe_balance_sequence_count"] == 1
    assert result["avg_loss"] > 0


def test_two_data_parallel_ranks_average_to_the_single_rank_gradient():
    # Zero advantages leave the balance term as the whole objective; the policy term's DP and SP splits are tested
    # with grpo_loss itself.
    model = _model()
    zero = torch.zeros(sum(ROWS))
    full, reference = _run(model, _config(0.5), _call(advantages=zero))
    total = {}
    reported = 0.0
    for first, rows in ((0, ROWS[:2]), (9, ROWS[2:])):
        shard, grads = _run(model, _config(0.5, dp_size=2), _call(first, rows, advantages=zero))
        reported += shard["metrics"]["loss_term_moe_balance"]
        for name, grad in grads.items():
            total[name] = total.get(name, 0) + grad / 2
    assert reported == pytest.approx(full["avg_loss"], abs=1e-6)
    for name, grad in reference.items():
        torch_assert_close(total[name], grad, rtol=0, atol=1e-6, msg=name)


def _sequence_parallel_worker(rank, init_file):
    torch.set_num_threads(1)
    torch.histc = _float_histc
    model = _model()
    zero = torch.zeros(sum(ROWS))
    reference, reference_grads = _run(model, _config(0.5), _call(advantages=zero))
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", world_size=4, rank=rank, timeout=timedelta(seconds=60)
    )
    try:
        groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
        # DP rank 0 holds rows 0 and 1 (9 tokens, padded to 10), DP rank 1 holds row 2 (3 tokens, padded to 4); each
        # SP rank gets a contiguous window, with the tail padding folded into the last row (window_cu_seqlens).
        dp_rank, sp_rank = divmod(rank, 2)
        first, rows = ((0, ROWS[:2]), (9, ROWS[2:]))[dp_rank]
        pad = (-sum(rows)) % 2
        width = (sum(rows) + pad) // 2
        batch, meta = _call(first, rows, pad, slice(sp_rank * width, (sp_rank + 1) * width), zero)
        group = groups[dp_rank]
        with (
            patch("arctic_platform.rl.processors.grpo._get_sequence_parallel_group", return_value=group),
            patch("arctic_platform.rl.processors.functional._get_sequence_parallel_group", return_value=group),
        ):
            result, grads = _run(model, _config(0.5, dp_size=2), (batch, meta))
        names = sorted(reference_grads)
        stacked = torch.cat([grads[name].reshape(-1) for name in names])
        dist.all_reduce(stacked)
        expected = torch.cat([reference_grads[name].reshape(-1) for name in names])
        # DeepSpeed averages over the two DP ranks; each SP rank's tokens are distinct.
        torch_assert_close(stacked / 2, expected, rtol=0, atol=1e-6)
        totals = torch.tensor(
            [result["metrics"][key] for key in ("moe_balance_loss_sum", "moe_balance_sequence_count")],
            dtype=torch.float64,
        )
        dist.all_reduce(totals)
        assert math.isclose(totals[0].item(), reference["metrics"]["moe_balance_loss_sum"], abs_tol=1e-5)
        assert totals[1].item() == len(ROWS)
    finally:
        dist.destroy_process_group()


def test_sequence_parallel_two_matches_one(tmp_path):
    mp.spawn(_sequence_parallel_worker, args=(str(tmp_path / "init"),), nprocs=4, join=True)


@pytest.mark.parametrize(
    "config, message",
    [
        (dict(moe_balance_loss_coef=-0.01), "moe_balance_loss_coef must be a finite non-negative number"),
        (dict(moe_balance_loss_coef=float("inf")), "moe_balance_loss_coef must be a finite non-negative number"),
        (dict(moe_balance_loss_coef=True), "moe_balance_loss_coef must be a finite non-negative number"),
        (dict(moe_balance_loss_coef=0.1, global_batch_size=None), "requires config 'global_batch_size'"),
        (dict(moe_balance_loss_coef=0.1, loss_agg_mode="prompt-mean"), "does not support loss_agg_mode"),
    ],
)
def test_invalid_configs_fail_before_the_forward(config, message):
    model = _model()
    with pytest.raises(ValueError, match=message):
        _run(model, {**_config(), **config})
    assert all(router.balance_stats == [] for router in _routers(model))


def test_a_model_without_balance_statistics_is_refused():
    batch, meta = _call()
    logprobs = torch.zeros(1, sum(ROWS), requires_grad=True)
    with pytest.raises(ValueError, match="returned no 'moe_balance_stats'"):
        grpo_loss(dict(logprobs=logprobs), {**batch, **meta}, {}, _config(0.1), "cpu")


def test_disabled_balance_preserves_post_processor_outputs():
    batch, meta = _call()
    probe = torch.ones(1, sum(ROWS))
    outputs = dict(logprobs=torch.zeros_like(probe), moe_balance_stats=probe)
    grpo_loss(outputs, {**batch, **meta}, {}, _config(0.0), "cpu")
    assert outputs["moe_balance_stats"] is probe


def test_function_losses_pass_their_model_forward_callback_and_others_are_unchanged():
    seen = []

    def ask(model_kwargs, context, config, output_keys):
        seen.append(config)
        model_kwargs["probe"] = 1
        output_keys.append("probe_output")

    @register_loss_fn("_moe_balance_probe", model_forward_callback=ask)
    def probe(model_outputs, batch, meta, config, device):
        raise AssertionError("not called")

    kwargs, keys = {}, ["logits"]
    resolve_loss("_moe_balance_probe").model_forward_callback(kwargs, {}, {"x": 1}, keys)
    assert (kwargs, keys, seen) == ({"probe": 1}, ["logits", "probe_output"], [{"x": 1}])
    kwargs, keys = {}, ["logits"]
    resolve_loss("weighted_logprob_sum").model_forward_callback(kwargs, {}, {}, keys)
    assert (kwargs, keys) == ({}, ["logits"])
    del LOSS_FNS["_moe_balance_probe"]

    # Both GRPO entry points ask for the statistics only when the term is on: the plain function loss and the
    # ``grpo`` class that adds grouped distillation.
    batch, meta = _call()
    for name in ("ap_grpo", "grpo"):
        for coef, expected in ((0.0, []), (0.5, ["moe_balance_stats"])):
            kwargs, keys = dict(batch), []
            resolve_loss(name).model_forward_callback(kwargs, {**meta, **batch}, _config(coef), keys)
            assert keys == expected, (name, coef)
            assert ("moe_balance_rows" in kwargs) == bool(expected)


@pytest.mark.parametrize("name", ["grpo", "ap_grpo"])
def test_balance_accepts_the_global_sequence_count_in_context(name):
    model = _model()
    config = _config(0.25)
    reference, reference_grads = _run(model, config, loss_fn=name)
    batch, meta = _call()
    meta["global_batch_size"] = config.pop("global_batch_size")
    result, grads = _run(model, config, (batch, meta), loss_fn=name)
    assert result["avg_loss"] == reference["avg_loss"]
    for param in reference_grads:
        torch_assert_equal(grads[param], reference_grads[param], msg=param)


@pytest.mark.parametrize(
    "config, missing",
    [
        ({"loss_agg_mode": "token-mean", "batch_num_tokens": None}, "batch_num_tokens"),
        ({"loss_agg_mode": "seq-mean-token-sum-norm"}, "packed_loss_scale_factor"),
    ],
)
def test_distributed_balance_requires_a_global_policy_divisor(config, missing):
    model = _model()
    with pytest.raises(ValueError, match=missing):
        _run(model, _config(0.25, dp_size=2, **config))


def test_empty_policy_shard_skips_proximal_math_and_trains_balance():
    model = _model()
    batch, meta = _call()
    meta["loss_mask"].zero_()
    meta["prox_logp_shifted"] = torch.full_like(meta["advantages"], float("nan"))
    result, grads = _run(model, _config(0.25), (batch, meta))
    assert result["avg_loss"] == pytest.approx(0.25 * _reference_balance(model) / len(ROWS), abs=1e-6)
    assert grads["model.layers.1.mlp.router.gate.weight"].abs().max() > 0
