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
"""The opt-in expert-bias update: what a request counts, the step's arithmetic, and where the new bias goes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from arctic_platform.common.callbacks import CallbackRunner
from arctic_platform.common.callbacks import Reduce
from arctic_platform.common.callbacks import merge_metrics
from arctic_platform.model.expert_bias import ExpertLoadCallback
from arctic_platform.model.expert_bias import expert_bias_update_rate
from arctic_platform.model.expert_bias import update_expert_bias
from arctic_platform.model.implementations.moe.layers.moe import MoE
from arctic_platform.model.implementations.moe.layers.moe import MoEArgs

EXPERTS, TOP_K, DIM = 4, 2, 8
RATE = 1e-2


@pytest.fixture(autouse=True)
def cpu_histc(monkeypatch):
    """The router histograms integer expert ids, which ``torch.histc`` supports only on CUDA."""
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda ids, **kwargs: histc(ids.float(), **kwargs))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: pytest.fail("ran a collective"))


def _model(layers=2, top_k=TOP_K, biased=True):
    torch.manual_seed(0)
    args = MoEArgs(EXPERTS, 0, "sigmoid", True, top_k=top_k, load_balance_coeff=1e-3 if biased else None)
    model = torch.nn.ModuleDict({f"moe{i}": MoE(args, DIM, DIM) for i in range(layers)})
    if biased:
        for moe in model.values():
            moe.expert_bias.normal_(5.0, 0.1)
    return model


def _installed(model, rate=RATE):
    trainer = SimpleNamespace(model=model, rank=0, moe_expert_load_mask=None)
    runner = CallbackRunner((ExpertLoadCallback,), {"moe_expert_bias_update_rate": rate}, rank=0)
    runner.run("post_init", trainer)
    return runner, trainer


def _load(runner, trainer):
    runner.run("post_fwd_bwd", trainer, {})
    reduce, load = runner.flush()["moe_expert_load"]
    assert reduce is Reduce.SUM
    return load


@pytest.mark.parametrize("config", [{}, {"moe_expert_bias_update_rate": None}, {"moe_expert_bias_update_rate": 0}])
def test_absent_none_or_zero_installs_nothing(config):
    model = _model()
    runner = CallbackRunner((ExpertLoadCallback,), config, rank=0)
    runner.run("post_init", SimpleNamespace(model=model, rank=0))

    assert runner.callbacks == []
    assert not [m for m in model.modules() if m._forward_hooks or m._forward_pre_hooks]


@pytest.mark.parametrize("rate", [-1e-3, float("nan"), float("inf")])
def test_a_negative_or_non_finite_rate_is_refused(rate):
    with pytest.raises(ValueError, match="moe_expert_bias_update_rate"):
        expert_bias_update_rate({"moe_expert_bias_update_rate": rate})


def test_the_step_is_the_sign_rule_centred_and_lands_in_the_fp32_buffer():
    model = _model()
    before = {name: moe.expert_bias.clone() for name, moe in model.items()}
    load = {"moe0": np.array([10, 0, 3, 3]), "moe1": np.array([2, 2, 2, 2])}

    updated = update_expert_bias(model, load, RATE)

    for name, counts in load.items():
        step = RATE * np.sign(counts.mean() - counts)
        step = step - step.mean()
        want = before[name].numpy() + step.astype(np.float32)
        assert updated[name].dtype == np.float32 and (updated[name] == want).all()
        assert torch.equal(model[name].expert_bias, torch.from_numpy(want))
    assert (updated["moe0"] - before["moe0"].numpy()).argmin() == 0, "the busiest expert moves down"
    assert (updated["moe1"] == before["moe1"].numpy()).all(), "an even load moves nothing"
    model["moe0"].expert_bias.zero_()
    assert updated["moe0"].any(), "the reply holds a copy, not the live buffer"


def test_a_request_counts_routed_tokens_once_without_pad_rows_padding_calls_recompute_or_forward_only():
    model = _model(layers=1)
    runner, trainer = _installed(model)
    router, bias = model["moe0"].router, model["moe0"].expert_bias
    x = torch.randn(5, DIM, requires_grad=True)
    replayed = torch.tensor([[1, 2], [3, 0], [2, 1], [0, 0], [0, 0]])  # two zero-filled pad rows

    runner.run("pre_fwd_bwd", trainer)
    runner.run("pre_fwd_bwd_microbatch", trainer, False)
    rerun = lambda t: router(t, bias, routed_experts=replayed)[0] * t[:, :TOP_K].exp()  # noqa: E731
    torch.utils.checkpoint.checkpoint(rerun, x, use_reentrant=False).sum().backward()
    runner.run("post_fwd_bwd_microbatch", trainer, False)
    runner.run("pre_fwd_bwd_microbatch", trainer, True)
    router(x, bias, routed_experts=replayed)
    runner.run("post_fwd_bwd_microbatch", trainer, True)
    router(x, bias)  # outside any microbatch

    assert _load(runner, trainer)["moe0"].tolist() == [1, 2, 2, 1]

    runner.run("pre_fwd_only", trainer)
    runner.run("pre_fwd_only_microbatch", trainer, False)
    router(x, bias)
    runner.run("post_fwd_only", trainer, {})
    reduce, load = runner.flush()["moe_expert_load"]
    assert reduce is Reduce.SUM and not load["moe0"].any(), "a forward-only request reports zeros"


@pytest.mark.parametrize("replay", [False, True])
def test_token_mask_excludes_padding_with_and_without_replay(replay):
    model = _model(layers=1)
    runner, trainer = _installed(model)
    router, bias = model["moe0"].router, model["moe0"].expert_bias
    with torch.no_grad():
        bias.zero_()
        router.gate.weight.zero_()
        router.gate.weight[:, 0] = torch.tensor([2.0, 2.0, -2.0, -2.0])
    x = torch.zeros(8, DIM)
    x[:3, 0] = 1
    x[3:, 0] = -1
    routed = torch.tensor([[0, 1]] * 3 + [[2, 3]] * 4 + [[0, 0]]) if replay else None
    trainer.moe_expert_load_mask = torch.tensor([[True] * 3 + [False] * 5])

    runner.run("pre_fwd_bwd", trainer)
    runner.run("pre_fwd_bwd_microbatch", trainer, False)
    _, selected, _ = router(x, bias, routed_experts=routed)
    runner.run("post_fwd_bwd_microbatch", trainer, False)
    load = _load(runner, trainer)

    assert selected[:3].sort(dim=-1).values.tolist() == [[0, 1]] * 3
    assert load["moe0"].tolist() == [3, 3, 0, 0]
    update_expert_bias(model, load, RATE)
    assert torch.equal(bias, torch.tensor([-RATE, -RATE, RATE, RATE]))


@pytest.mark.parametrize("reentrant", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_checkpoint_recompute_does_not_change_mixed_microbatch_load(reentrant, use_mask):
    model = _model(layers=1)
    runner, trainer = _installed(model)
    router, bias = model["moe0"].router, model["moe0"].expert_bias
    bias.zero_()
    runner.run("pre_fwd_bwd", trainer)

    for picks, checkpointed in [([[0, 1]] * 2, True), ([[2, 3]] * 3, False)]:
        if use_mask:
            picks = picks + [[0, 1]]
        x = torch.randn(len(picks), DIM, requires_grad=True)
        selected = torch.tensor(picks)
        trainer.moe_expert_load_mask = torch.tensor([True] * (len(picks) - 1) + [False]) if use_mask else None
        runner.run("pre_fwd_bwd_microbatch", trainer, False)
        forward = lambda t: router(t, bias, routed_experts=selected)[0] * t[:, :TOP_K].exp()  # noqa: E731
        output = torch.utils.checkpoint.checkpoint(forward, x, use_reentrant=reentrant) if checkpointed else forward(x)
        output.sum().backward()
        runner.run("post_fwd_bwd_microbatch", trainer, False)

    load = _load(runner, trainer)
    assert load["moe0"].tolist() == [2, 2, 3, 3]
    update_expert_bias(model, load, RATE)
    assert torch.equal(bias, torch.tensor([RATE, RATE, -RATE, -RATE]))


def test_missing_invalid_and_mismatched_token_masks_are_rejected():
    model = _model(layers=1)
    runner, trainer = _installed(model)
    runner.run("pre_fwd_bwd", trainer)
    del trainer.moe_expert_load_mask
    runner.run("pre_fwd_bwd_microbatch", trainer, True)
    with pytest.raises(ValueError, match="must be set"):
        runner.run("pre_fwd_bwd_microbatch", trainer, False)
    trainer.moe_expert_load_mask = torch.ones(3, dtype=torch.int64)
    with pytest.raises(ValueError, match="boolean tensor"):
        runner.run("pre_fwd_bwd_microbatch", trainer, False)
    trainer.moe_expert_load_mask = torch.ones(2, dtype=torch.bool)
    runner.run("pre_fwd_bwd_microbatch", trainer, False)
    with pytest.raises(ValueError, match="token count"):
        model["moe0"].router(torch.randn(3, DIM), model["moe0"].expert_bias)


def test_a_request_starts_from_zero_whatever_a_failed_one_left():
    model = _model(layers=1)
    runner, trainer = _installed(model)
    x = torch.randn(6, DIM)
    runner.run("pre_fwd_bwd", trainer)
    runner.run("pre_fwd_bwd_microbatch", trainer, False)
    model["moe0"].router(x, model["moe0"].expert_bias)  # this request then fails before its post hook

    runner.run("pre_fwd_bwd", trainer)
    runner.run("pre_fwd_only", trainer)  # a forward-only request after the failure counts nothing either
    model["moe0"].router(x, model["moe0"].expert_bias)
    runner.run("pre_fwd_bwd_microbatch", trainer, False)
    model["moe0"].router(x, model["moe0"].expert_bias)
    clean = _load(runner, trainer)["moe0"]

    assert clean.sum() == len(x) * TOP_K


def test_ranks_reports_sum_to_the_load_of_one_rank_holding_every_token():
    x = torch.randn(10, DIM)

    def load(shards):
        reports = []
        for shard in shards:
            model = _model(layers=1)
            runner, trainer = _installed(model)
            runner.run("pre_fwd_bwd", trainer)
            runner.run("pre_fwd_bwd_microbatch", trainer, False)
            model["moe0"].router(shard, model["moe0"].expert_bias)
            runner.run("post_fwd_bwd", trainer, {})
            reports.append(runner.flush())
        return merge_metrics(reports)["moe_expert_load"]["moe0"]

    one, two = load([x]), load([x[:3], x[3:]])
    assert one.dtype == np.int64 and one.sum() == len(x) * TOP_K and (one == two).all()


def test_a_steps_counts_stay_exact_past_the_fp32_integer_range(monkeypatch):
    """One call's histogram is at most its token count, but a step sums calls, requests and ranks past 2**24."""
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda ids, **kwargs: histc(ids, **kwargs) + 2**23)
    model = _model(layers=1)
    runner, trainer = _installed(model)
    runner.run("pre_fwd_bwd", trainer)
    runner.run("pre_fwd_bwd_microbatch", trainer, False)
    picks = [model["moe0"].router(torch.randn(1, DIM), model["moe0"].expert_bias)[1] for _ in range(3)]
    report = _load(runner, trainer)["moe0"]

    want = 3 * 2**23 + np.bincount(torch.cat(picks).flatten().numpy(), minlength=EXPERTS)
    assert report.dtype == np.int64 and (report == want).all() and want.max() > 2**24 and (want % 2).any()
    assert (merge_metrics([{"load": (Reduce.SUM, report)}] * 2)["load"] == 2 * want).all()


@pytest.mark.parametrize(
    "model,error",
    [
        (lambda: torch.nn.Linear(DIM, DIM), "no MoE layer with an expert_bias"),
        (lambda: _model(biased=False), "no MoE layer with an expert_bias"),
        (lambda: _model(top_k=1), "top-1 replay pad row"),
        (lambda: _model().bfloat16(), "fp32 expert_bias"),
    ],
)
def test_a_model_the_update_cannot_serve_is_refused_at_init(model, error):
    with pytest.raises((ValueError, NotImplementedError), match=error):
        _installed(model())


def _glm53():
    """A MoE at the path GLM-5.3's PrimeRL model gives its first sparse layer (pinned in ``test_glm5_next``)."""
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.language_model = torch.nn.Module()
    sparse = torch.nn.Module()
    sparse.mlp = _model(layers=1)["moe0"]
    root.model.language_model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)] + [sparse])
    return root


def test_weight_sync_sends_the_updated_bias_as_the_samplers_correction_bias():
    from arctic_platform.model.implementations.glm53.vllm_weights import convert_glm5_next_layer_to_vllm
    from arctic_platform.model.implementations.moe.vllm_weights import named_weight_sync_tensors

    model = _glm53()
    prefix = "model.language_model.layers.3"
    updated = update_expert_bias(model, {f"{prefix}.mlp": np.array([9, 1, 1, 1])}, RATE)[f"{prefix}.mlp"]
    layer = {name: t for name, t in named_weight_sync_tensors(model) if name.startswith(f"{prefix}.")}
    convert_glm5_next_layer_to_vllm(layer, 3)

    sent = layer[f"{prefix}.mlp.gate.e_score_correction_bias"]
    assert sent.dtype == torch.float32 and sent.tolist() == updated.tolist() and updated.any()
    assert sent.data_ptr() == model.model.language_model.layers[3].mlp.expert_bias.data_ptr()


def test_the_updated_bias_is_module_state_a_restore_brings_back_and_the_hf_export_names():
    from arctic_platform.model.implementations.glm53.converting_glm5_next import convert_prime_layer_to_hf

    model = _glm53()
    prefix = "model.language_model.layers.3"
    updated = update_expert_bias(model, {f"{prefix}.mlp": np.array([9, 1, 1, 1])}, RATE)[f"{prefix}.mlp"]
    restored = _glm53()
    restored.load_state_dict(model.state_dict(), strict=True)
    layer = {k: v for k, v in model.state_dict().items() if k.startswith(f"{prefix}.mlp.")}
    convert_prime_layer_to_hf(layer, 3)

    assert restored.model.language_model.layers[3].mlp.expert_bias.tolist() == updated.tolist()
    assert layer[f"{prefix}.mlp.gate.e_score_correction_bias"].tolist() == updated.tolist()


def test_a_router_frozen_by_moe_freeze_router_refuses_the_update():
    from arctic_platform.model.loader import freeze_moe_router

    model = _model()
    freeze_moe_router(model)
    before = {name: moe.expert_bias.clone() for name, moe in model.items()}

    with pytest.raises(ValueError, match="moe.freeze_router froze its router"):
        _installed(model)
    with pytest.raises(ValueError, match="moe.freeze_router froze its router"):
        update_expert_bias(model, {name: np.array([9, 1, 1, 1]) for name in model}, RATE)
    for name, moe in model.items():
        assert torch.equal(moe.expert_bias, before[name])


def test_a_router_left_without_gradients_otherwise_still_takes_the_update():
    model = _model()
    for moe in model.values():
        moe.router.requires_grad_(False)

    _installed(model)
    updated = update_expert_bias(model, {name: np.array([9, 1, 1, 1]) for name in model}, RATE)
    assert all(bias.any() for bias in updated.values())
