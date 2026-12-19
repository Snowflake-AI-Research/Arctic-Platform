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
"""Per-request router health statistics, read off merged callback metrics the way a caller sees them."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from arctic_platform.common.callbacks import Reduce
from arctic_platform.common.callbacks import merge_metrics
from arctic_platform.model.implementations.debug.config import router_stats_strides
from arctic_platform.model.implementations.moe.layers.moe import ROUTER_REPLAY_FRESH
from arctic_platform.model.implementations.moe.layers.moe import TokenChoiceTopKRouter
from arctic_platform.model.implementations.moe.router_stats import MARGIN_EDGES
from arctic_platform.model.loaders.glm_moe_dsa import GlmMoeDsaDebugOptions
from arctic_platform.model.loaders.qwen3_5_moe import DebugModelOptions
from arctic_platform.model.router_stats import RouterStatsCallback
from arctic_platform.model.router_stats import RouterStatsStrides

EXPERTS, TOP_K, DIM = 4, 2, 8


@pytest.fixture(autouse=True)
def cpu_histc(monkeypatch):
    """The router histograms integer expert ids, which ``torch.histc`` supports only on CUDA."""
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda ids, **kwargs: histc(ids.float(), **kwargs))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: pytest.fail("ran a collective"))


def _training_config(stride: int = 1, call_stride: int = 1) -> dict:
    return {"debug": {"router_stats_sample_stride": stride, "router_stats_call_stride": call_stride}}


def _hooked(stride: int, call_stride: int = 1, score_func: str = "softmax", rank: int = 0):
    torch.manual_seed(0)
    model = torch.nn.Module()
    router = TokenChoiceTopKRouter(DIM, EXPERTS, TOP_K, score_func, route_norm=True, route_scale=1.0)
    model.add_module("router", router)
    trainer = SimpleNamespace(model=model, rank=rank)
    callback = RouterStatsCallback(_training_config(stride, call_stride))
    callback.post_init(trainer)
    return model, callback, trainer


def _reported(callback: RouterStatsCallback) -> dict:
    callback.post_fwd_bwd(SimpleNamespace(rank=0), {})
    merged = merge_metrics([callback.pending])
    callback.pending.clear()
    return merged["router_stats"]["router"]


def test_a_step_counts_each_routed_token_once_and_skips_replay_pad_rows():
    model, hooked, trainer = _hooked(stride=1)
    x = torch.randn(5, DIM)
    replayed = torch.tensor([[1, 2], [3, 0], [2, 1], [0, 0], [0, 0]])
    model.router(x, None, routed_experts=replayed)
    hooked.pre_fwd_bwd_microbatch(trainer, is_padding=True)
    model.router(x, None, routed_experts=replayed)

    stats = _reported(hooked)

    assert stats["tokens_per_expert"] == pytest.approx([1.0, 2.0, 2.0, 1.0])
    assert stats["sampled_tokens"] == stats["replayed_tokens"] == pytest.approx(3.0)
    own = torch.topk(torch.softmax(model.router.gate(x[:3]), -1), TOP_K).indices
    agreement = sum(len(set(o.tolist()) & set(r.tolist())) / TOP_K for o, r in zip(own, replayed[:3], strict=True))
    assert stats["replay_agreement_sum"] == pytest.approx(agreement)
    hooked.pre_fwd_bwd(trainer)
    assert not _reported(hooked)["tokens_per_expert"].any(), "the next request must start from zero"


@pytest.mark.parametrize("rank", [0, 1])
def test_every_rank_reports_its_own_request_totals_as_arrays_and_ranks_sum(rank):
    model = torch.nn.ModuleDict(
        {
            name: TokenChoiceTopKRouter(DIM, experts, TOP_K, "softmax", True, 1.0)
            for name, experts in (("router", 4), ("other", 6))
        }
    )
    trainer = SimpleNamespace(model=model, rank=rank)
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(trainer)
    hooked.pre_fwd_only(trainer)
    for router in model.values():
        router(torch.randn(4, DIM))
    hooked.post_fwd_only(trainer, {})

    reduce, local = hooked.pending["router_stats"]
    assert reduce is Reduce.SUM
    reports = merge_metrics([hooked.pending, hooked.pending])["router_stats"]
    for name, router in model.items():
        assert local[name]["sampled_tokens"] == 4.0 and reports[name]["sampled_tokens"] == 8.0
        assert reports[name]["tokens_per_expert"].shape == (router.num_experts,)
        assert reports[name]["tokens_per_expert"].dtype.name == "float32"
        assert (reports[name]["tokens_per_expert"] == 2 * local[name]["tokens_per_expert"]).all()


@pytest.mark.parametrize("padding_calls", [0, 1])
@pytest.mark.parametrize("tokens", [2, 10])
@pytest.mark.parametrize("call_stride", [1, 2])
def test_the_strided_sample_covers_every_token_once_over_stride_calls(padding_calls, tokens, call_stride):
    """Every ``call_stride``-th counted call is observed and its offset advances."""
    x = torch.randn(tokens, DIM)
    full_model, full, _full_trainer = _hooked(stride=1)
    full_model.router(x)
    strided_model, strided, strided_trainer = _hooked(stride=4, call_stride=call_stride)
    for _ in range(4 * call_stride):
        strided.pre_fwd_bwd_microbatch(strided_trainer, is_padding=False)
        strided_model.router(x)
        strided.pre_fwd_bwd_microbatch(strided_trainer, is_padding=True)
        for _ in range(padding_calls):
            strided_model.router(x)

    every, sampled = _reported(full), _reported(strided)

    assert sampled["sampled_tokens"] == every["sampled_tokens"] == pytest.approx(float(tokens))
    assert sampled["entropy_sum"] == pytest.approx(every["entropy_sum"], rel=1e-5)
    assert (sampled["margin_histogram"] == every["margin_histogram"]).all()
    assert sum(sampled["tokens_per_expert"]) == 4 * sum(every["tokens_per_expert"]), "counts come from observed calls"
    assert sampled["replayed_tokens"] == 0.0, "a router that chose its own experts replayed nothing"


def test_a_non_finite_total_is_refused_rather_than_reported():
    """A NaN gate row on an expert the replay never selects leaves the routed output finite but the entropy NaN."""
    model, hooked, trainer = _hooked(stride=1, score_func="sigmoid")
    with torch.no_grad():
        model.router.gate.weight[-1].fill_(torch.nan)
    weights, _, _ = model.router(torch.ones(1, DIM), routed_experts=torch.tensor([[0, 1]]))
    assert weights.isfinite().all()
    with pytest.raises(FloatingPointError, match="non-finite router statistics"):
        hooked.post_fwd_only(trainer, {})


def test_a_saturated_sigmoid_router_still_reports_its_entropy():
    model = torch.nn.Module()
    model.add_module("router", TokenChoiceTopKRouter(DIM, EXPERTS, TOP_K, "sigmoid", route_norm=True, route_scale=1.0))
    torch.nn.init.constant_(model.router.gate.weight, -1000.0)
    trainer = SimpleNamespace(model=model, rank=0)
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(trainer)
    model.router(torch.ones(3, DIM))

    assert _reported(hooked)["entropy_sum"] == pytest.approx(3 * math.log(EXPERTS), rel=1e-4)


@pytest.mark.parametrize("score_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("biased", [False, True])
def test_replaying_the_routers_own_near_tied_choices_agrees_fully(score_func, biased):
    model = torch.nn.Module()
    model.add_module("router", TokenChoiceTopKRouter(EXPERTS, EXPERTS, TOP_K, score_func, True, 1.0))
    with torch.no_grad():
        model.router.gate.weight.copy_(torch.eye(EXPERTS))
    x = torch.randn(32, EXPERTS, generator=torch.Generator().manual_seed(49)) * 1e-7
    bias = torch.tensor([0.0, 0.0, 0.0, -0.1]) if biased else None
    selected = model.router(x, bias)[1]
    trainer = SimpleNamespace(model=model, rank=0)
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(trainer)
    model.router(x, bias, routed_experts=selected)

    stats = _reported(hooked)
    assert stats["replay_agreement_sum"] == stats["replayed_tokens"] == len(x)


def test_a_router_with_fp32_logits_agrees_with_its_own_routing():
    """The statistics read the gate as routing does: fp32 logits from bf16 operands when ``fp32_logits`` is set."""
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.add_module("router", TokenChoiceTopKRouter(64, 64, 8, "sigmoid", True, 1.0, fp32_logits=True).bfloat16())
    x, bias = torch.randn(256, 64, dtype=torch.bfloat16), torch.zeros(64)
    selected = model.router(x, bias)[1]
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(SimpleNamespace(model=model, rank=0))
    model.router(x, bias, routed_experts=selected)

    stats = _reported(hooked)
    assert stats["replay_agreement_sum"] == stats["replayed_tokens"] == len(x)


def _identity_router(score_func: str) -> torch.nn.Module:
    """A router whose gate logits are its input, so a test chooses every score."""
    model = torch.nn.Module()
    model.add_module("router", TokenChoiceTopKRouter(EXPERTS, EXPERTS, TOP_K, score_func, True, 1.0))
    with torch.no_grad():
        model.router.gate.weight.copy_(torch.eye(EXPERTS))
    return model


def test_a_biased_sqrtsoftplus_router_replaying_its_own_choice_agrees_fully():
    """The statistics rank experts by the router's own score function; a softmax would pick experts 0 and 2 here."""
    model = _identity_router("sqrtsoftplus")
    x, bias = torch.tensor([[3.0, 1.0, 0.0, 0.0]]), torch.tensor([0.0, 0.0, 0.15, 0.0])
    selected = model.router(x, bias)[1]
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(SimpleNamespace(model=model, rank=0))
    model.router(x, bias, routed_experts=selected)

    assert sorted(selected[0].tolist()) == [0, 1]
    assert _reported(hooked)["replay_agreement_sum"] == 1.0


def test_the_margin_histogram_counts_each_sampled_tokens_biased_top_k_margin():
    """The margin is the top_k-th minus the next score as routing ranks them, bias included; pad rows are left out."""
    model = _identity_router("sigmoid")
    bias = torch.tensor([0.0, 0.0, 0.0, 0.3])
    margins = [0.231, 5e-5, 5e-4, 5e-3, 3e-7]
    scores = torch.tensor(
        [[0.9, 0.731, 0.5, 0.0], [0.95, 0.5, 0.5 - 5e-5, 0.0], [0.95, 0.5, 0.5 - 5e-4, 0.0]]
        + [[0.95, 0.5, 0.5 - 5e-3, 0.0], [0.95, 0.5, 0.0, 0.2 - 3e-7], [0.9, 0.8, 0.1, 0.0]],
        dtype=torch.float64,
    ).clamp(1e-6, 1 - 1e-6)
    x = torch.logit(scores).float()
    replayed = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 0]])  # the last row is a pad row
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(SimpleNamespace(model=model, rank=0))
    model.router(x, bias, routed_experts=replayed)

    stats = _reported(hooked)
    histogram = stats["margin_histogram"]
    assert histogram.shape == (len(MARGIN_EDGES) + 1,) and histogram.sum() == stats["sampled_tokens"] == len(margins)
    for threshold in (1e-4, 1e-3, 1e-2):
        below = histogram[: MARGIN_EDGES.index(threshold) + 1].sum()
        assert below == sum(margin < threshold for margin in margins), threshold
    assert histogram[0] == 1, "expert 3's bias makes the fifth token's margin 3e-7, not 0.3"


@pytest.mark.parametrize("rank", [0, 1])
def test_rank_zero_reports_each_gates_drift_from_its_post_init_copy_after_every_step(rank):
    model, hooked, trainer = _hooked(stride=1, score_func="sigmoid", rank=rank)
    loaded = model.router.gate.weight.detach().clone()
    hooked.post_step(trainer)
    still = hooked.pending.pop("router_gate_drift", None)
    with torch.no_grad():
        model.router.gate.weight[1].neg_()
    hooked.post_step(trainer)

    if rank:
        assert still is None and not hooked.pending, "only rank 0 keeps a copy and reports"
        return
    reduce, still = still
    assert reduce is Reduce.RANK0 and still["steps_since_reference"] == 1 and list(still["routers"]) == ["router"]
    assert still["routers"]["router"]["relative_distance"] == 0.0, "an unmoved gate has drifted exactly 0"
    assert still["routers"]["router"] == pytest.approx(dict(relative_distance=0.0, row_cosine_min=1, row_cosine_p05=1))
    reduce, moved = hooked.pending["router_gate_drift"]
    assert reduce is Reduce.RANK0 and moved["steps_since_reference"] == 2
    # Row cosines sorted are [-1, 1, 1, 1]; the 5th percentile interpolates 15% of the way from -1 to 1.
    distance = 2 * loaded[1].norm().item() / loaded.norm().item()
    want = dict(relative_distance=distance, row_cosine_min=-1.0, row_cosine_p05=-0.7)
    assert moved["routers"]["router"] == pytest.approx(want, rel=1e-5)


def test_zero_reference_gate_has_finite_drift_and_reports_undefined_relative_change():
    model = torch.nn.Module()
    model.add_module("router", TokenChoiceTopKRouter(DIM, EXPERTS, TOP_K, "softmax", True, 1.0))
    torch.nn.init.zeros_(model.router.gate.weight)
    trainer = SimpleNamespace(model=model, rank=0)
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(trainer)

    hooked.post_step(trainer)
    still = hooked.pending.pop("router_gate_drift")[1]
    assert still["routers"]["router"] == dict(relative_distance=0.0, row_cosine_min=1.0, row_cosine_p05=1.0)
    json.dumps(still, allow_nan=False)

    with torch.no_grad():
        model.router.gate.weight[1].fill_(1.0)
    hooked.post_step(trainer)
    moved = hooked.pending.pop("router_gate_drift")[1]
    assert moved["routers"]["router"]["relative_distance"] is None
    assert moved["routers"]["router"]["row_cosine_min"] == 0.0
    assert moved["routers"]["router"]["row_cosine_p05"] == pytest.approx(0.15)
    json.dumps(moved, allow_nan=False)


def test_unchanged_zero_rows_have_unit_similarity_in_a_nonzero_gate():
    model = torch.nn.Module()
    model.add_module("router", TokenChoiceTopKRouter(DIM, EXPERTS, TOP_K, "softmax", True, 1.0))
    with torch.no_grad():
        model.router.gate.weight[0].zero_()
    trainer = SimpleNamespace(model=model, rank=0)
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(trainer)
    hooked.post_step(trainer)
    drift = hooked.pending["router_gate_drift"][1]["routers"]["router"]
    assert drift == pytest.approx(dict(relative_distance=0.0, row_cosine_min=1.0, row_cosine_p05=1.0))


class _Adapted(torch.nn.Module):
    """A gate wrapped the way an adapter wraps it: the base weight stays reachable, the module is not nn.Linear."""

    def __init__(self, base: torch.nn.Linear) -> None:
        super().__init__()
        self.base_layer, self.in_features = base, base.in_features
        self.weight = base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x)


@pytest.mark.parametrize("gate", ["zero-3 partition", "adapter"])
def test_a_gate_that_is_not_a_whole_linear_is_refused_at_construction(gate):
    model, _hooked_callback, trainer = _hooked(stride=1)
    if gate == "adapter":
        model.router.gate = _Adapted(model.router.gate)
    else:
        model.router.gate.weight.data = torch.empty(0)
    with pytest.raises(NotImplementedError, match="whole nn.Linear"):
        RouterStatsCallback(_training_config(stride=1)).post_init(trainer)


def test_a_margin_just_below_a_decimal_edge_counts_below_it():
    """float32(0.01) is just below 0.01: the bins compare against the edges as published, not their float32 copies."""
    model = _identity_router("sigmoid")
    torch.nn.init.constant_(model.router.gate.weight, -1000.0)  # every score saturates to exactly 0
    hooked = RouterStatsCallback(_training_config(stride=1))
    hooked.post_init(SimpleNamespace(model=model, rank=0))
    model.router(torch.ones(1, EXPERTS), torch.tensor([1.0, 0.01, 0.0, 0.0]))

    histogram = _reported(hooked)["margin_histogram"]
    assert histogram[: MARGIN_EDGES.index(1e-2) + 1].sum() == 1


def test_fresh_replay_rows_do_not_inflate_replay_agreement():
    """ROUTER_REPLAY_FRESH rows become the router's own top-k in output[1]; agreement must ignore them."""
    model, hooked, trainer = _hooked(stride=1)
    model.router.enable_fresh_replay_routing()
    x = torch.randn(4, DIM, generator=torch.Generator().manual_seed(7))
    # Rows 0-1: deliberate wrong replay (should disagree). Rows 2-3: FRESH (would agree by construction).
    wrong = torch.tensor(
        [[0, 1], [1, 2], [ROUTER_REPLAY_FRESH, ROUTER_REPLAY_FRESH], [ROUTER_REPLAY_FRESH, ROUTER_REPLAY_FRESH]]
    )
    model.router(x, None, routed_experts=wrong)

    stats = _reported(hooked)
    assert stats["sampled_tokens"] == pytest.approx(4.0)
    assert stats["replayed_tokens"] == pytest.approx(2.0), "only the non-FRESH rows count as replayed"
    own = torch.topk(torch.softmax(model.router.gate(x[:2]), -1), TOP_K).indices
    agreement = sum(len(set(o.tolist()) & set(r.tolist())) / TOP_K for o, r in zip(own, wrong[:2], strict=True))
    assert stats["replay_agreement_sum"] == pytest.approx(agreement)
    assert stats["replay_agreement_sum"] < stats["replayed_tokens"], "wrong replay must not look perfect"


def test_enabled_stride_with_no_token_choice_router_raises():
    trainer = SimpleNamespace(model=torch.nn.Linear(DIM, DIM))
    callback = RouterStatsCallback(_training_config(stride=1))
    with pytest.raises(ValueError, match="no TokenChoiceTopKRouter"):
        callback.post_init(trainer)


def test_an_activation_checkpoint_rerun_of_the_router_is_not_counted_again():
    model, hooked, _trainer = _hooked(stride=1)
    x = torch.randn(6, DIM, requires_grad=True)
    rerun = lambda t: model.router(t)[0] * t[:, :TOP_K].exp()  # noqa: E731
    torch.utils.checkpoint.checkpoint(rerun, x, use_reentrant=False).sum().backward()

    stats = _reported(hooked)
    assert sum(stats["tokens_per_expert"]) == stats["sampled_tokens"] * TOP_K == float(len(x)) * TOP_K


def test_enabled_tracks_router_stats_sample_stride():
    assert RouterStatsCallback.enabled(_training_config(stride=1))
    assert not RouterStatsCallback.enabled(_training_config(stride=0))


@pytest.mark.parametrize("hook", ["pre_fwd_bwd_microbatch", "pre_fwd_only_microbatch"])
def test_microbatch_hooks_forward_to_counting(hook):
    model, callback, trainer = _hooked(stride=1)
    x = torch.randn(5, DIM)
    getattr(callback, hook)(trainer, is_padding=False)
    model.router(x)
    getattr(callback, hook)(trainer, is_padding=True)
    model.router(x)

    callback.post_fwd_only(trainer, {})

    reduce, report = callback.pending["router_stats"]
    assert reduce is Reduce.SUM
    assert report["router"]["sampled_tokens"] == pytest.approx(float(len(x)))
    assert report["router"]["replayed_tokens"] == 0.0, "padding call must not double count"


def test_padding_does_not_suppress_the_next_router_call():
    model, callback, trainer = _hooked(stride=1)
    x = torch.randn(4, DIM)

    callback.pre_fwd_only_microbatch(trainer, is_padding=True)
    model.router(x)
    callback.post_fwd_only_microbatch(trainer, is_padding=True)
    model.router(x)

    callback.post_fwd_only(trainer, {})
    _reduce, report = callback.pending["router_stats"]
    assert report["router"]["sampled_tokens"] == pytest.approx(float(len(x)))


@pytest.mark.parametrize("request_kind", ["fwd_bwd", "fwd_only"])
def test_a_request_starts_from_zero_whatever_a_failed_one_left(request_kind):
    """A request that raised on this rank never reached its post hook; the next request's report holds only its own."""
    x = torch.randn(5, DIM)
    clean_model, clean, _trainer = _hooked(stride=1)
    clean_model.router(x)
    model, callback, trainer = _hooked(stride=2, call_stride=2)
    pre, microbatch = getattr(callback, f"pre_{request_kind}"), getattr(callback, f"pre_{request_kind}_microbatch")
    pre(trainer)
    microbatch(trainer, is_padding=False)
    model.router(x)
    model.router(x)
    microbatch(trainer, is_padding=True)
    model.router(x)  # the failed request stopped inside a padding call

    pre(trainer)
    model.router(x)
    getattr(callback, f"post_{request_kind}")(trainer, {})

    _reduce, report = callback.pending["router_stats"]
    # The failed request's two counted calls moved this one to the sample's second offset: positions 1 and 3.
    assert report["router"]["sampled_tokens"] == 2
    assert (report["router"]["tokens_per_expert"] == _reported(clean)["tokens_per_expert"]).all()


@pytest.mark.parametrize(
    "config",
    [
        {"debug": {"router_stats_sample_stride": True}},
        {"debug": {"router_stats_sample_stride": "3"}},
        {"debug": {"router_stats_call_stride": 2.7}},
        {"debug": {"router_stats_call_stride": 0}},
    ],
)
def test_strides_reject_invalid_values_with_validation_error(config):
    with pytest.raises(ValidationError):
        router_stats_strides(config)


def test_a_request_logs_even_an_all_zero_report():
    _model, callback, trainer = _hooked(stride=1)
    callback.pre_fwd_only(trainer)
    callback.post_fwd_only(trainer, {})
    assert "router_stats" in callback.pending, "per-router zeros are still a report"


def test_public_facade_exports_the_callback_and_stride_schema():
    from arctic_platform.model import router_stats as facade
    from arctic_platform.model.implementations.debug import config as debug_config
    from arctic_platform.model.implementations.moe import router_stats as impl

    assert facade.RouterStatsCallback is impl.RouterStatsCallback
    assert facade.RouterStatsStrides is debug_config.RouterStatsStrides
    assert RouterStatsStrides is facade.RouterStatsStrides


def test_public_recompute_facade_shares_one_idempotent_detector():
    import torch.utils.checkpoint as ckpt

    from arctic_platform.model import recompute as facade
    from arctic_platform.model.implementations.gpu import router_replay_recompute as impl

    assert facade.in_recompute is impl._in_recompute
    assert facade.install_recompute_detector is impl._install_recompute_detector

    facade.install_recompute_detector()
    first_hook = ckpt._recomputation_hook
    first_local = ckpt._recompute_thread_local
    facade.install_recompute_detector()
    impl._install_recompute_detector()
    assert ckpt._recomputation_hook is first_hook
    assert ckpt._recompute_thread_local is first_local
    assert facade.in_recompute() is False


def test_loader_debug_options_reject_router_stats_strides():
    """Training-only strides are not loader options; DSS filters them before ModelSpec."""
    with pytest.raises(ValidationError, match="router_stats_sample_stride"):
        DebugModelOptions(router_stats_sample_stride=4)
    with pytest.raises(ValidationError, match="router_stats_call_stride"):
        GlmMoeDsaDebugOptions(router_stats_call_stride=2)
