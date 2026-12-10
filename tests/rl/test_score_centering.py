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

"""Score centering in loss_fns ``grpo`` and ``ap_grpo`` against an independent float64 reference of its formula."""

from __future__ import annotations

import hashlib
import math
import re
from functools import partial

import pytest
import torch

from arctic_platform.common.packing.pack import pack_microbatch
from arctic_platform.common.packing.pack import pad_packed_microbatch
from arctic_platform.common.packing.windows import token_shard
from arctic_platform.common.packing.windows import window_cu_seqlens
from arctic_platform.common.utils.batch import combine_metric_shards
from arctic_platform.model.implementations.moe.layers.lm_head import FusedOutputLinear
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors.functional import SCORE_CENTERING_METRICS
from arctic_platform.rl.processors.functional import RatioMasks
from arctic_platform.rl.processors.functional import _ratio_mask_keep
from arctic_platform.rl.processors.functional import _score_centering_weight
from arctic_platform.rl.processors.functional import cispo_weight
from arctic_platform.rl.processors.grouped_distillation import _student_groups_from_logits

_B, _S, _V, _K, _H = 2, 7, 12, 4, 5
_WEIGHTS = {
    "uncapped": dict(is_weight_clip_max=1e9),
    "cap": dict(is_weight_clip_max=1.5),
    "cap_band": dict(is_weight_clip_max=1.5, ratio_mask_bounds_pos=[0.5, 2.0], ratio_mask_bounds_neg=[0.5, 2.0]),
    "cap_signed_bands": dict(
        is_weight_clip_max=5.0, ratio_mask_bounds_pos=[0.2, 1.25], ratio_mask_bounds_neg=[0.8, 5.0]
    ),
    "eps_band": dict(eps_clip=0.2, eps_clip_higher=0.28),
    "cap5_band": dict(is_weight_clip_max=5.0, ratio_mask_bounds_pos=[0.2, 5.0], ratio_mask_bounds_neg=[0.2, 5.0]),
}


def _f(log_ratio: float, advantage: float, config: dict) -> float:
    ratio = math.exp(min(max(log_ratio, -20.0), 20.0))
    if "is_weight_clip_max" in config:
        weight = min(ratio, config["is_weight_clip_max"])
    else:
        weight = min(max(ratio, 1 - config["eps_clip"]), 1 + config["eps_clip_higher"])
    low, high = config.get("ratio_mask_bounds_pos" if advantage >= 0 else "ratio_mask_bounds_neg", (0.0, math.inf))
    return weight if (low == 0 or log_ratio >= math.log(low)) and log_ratio <= math.log(high) else 0.0


def _reference(logits: torch.Tensor, frame: dict, config: dict) -> tuple[torch.Tensor, dict]:
    """Token-mean loss and the summed metrics, written from the contract's formula in float64."""
    log_probs = logits.double().log_softmax(-1)
    loss = log_probs.new_zeros(())
    sums = dict.fromkeys(SCORE_CENTERING_METRICS, 0.0)
    for b, t in frame["loss_mask"].nonzero().tolist():
        advantage, sampled = float(frame["advantages"][b, t]), int(frame["labels"][b, t])
        old, logp = float(frame["old_log_probs_shifted"][b, t]), log_probs[b, t]
        token = -advantage * _f(float(logp[sampled]) - old, advantage, config) * logp[sampled]
        ids = frame["sampler_topk_token_ids"][b, t].tolist()
        sampler = frame["sampler_topk_log_probs"][b, t].tolist()
        head = [(v, logq) for v, logq in zip(ids, sampler) if v >= 0]
        q_tail = max(1 - sum(math.exp(logq) for _, logq in head), 1e-6)
        p_tail = max(1 - sum(math.exp(float(logp[v])) for v, _ in head), 1e-6)
        alpha = q_tail / p_tail * _f(-math.log(q_tail / p_tail), advantage, config)
        sums["score_centering_token_count"] += 1
        for v, logq in head:
            sums["score_centering_sampler_head_mass_sum"] += math.exp(logq)
            if v == sampled:
                sums["score_centering_sampled_in_head_count"] += 1
                sums["score_centering_sampled_logq_gap_sum"] += abs(logq - old)
            if not math.isfinite(float(logp[v])):
                continue
            coef = math.exp(logq) * _f(float(logp[v]) - logq, advantage, config) - alpha * math.exp(float(logp[v]))
            token = token + advantage * coef * logp[v]
            sums["score_centering_coef_abs_sum"] += abs(coef)
            sums["score_centering_term_sum"] += advantage * coef * float(logp[v])
            sums["score_centering_trainer_head_mass_sum"] += math.exp(float(logp[v]))
            sums["score_centering_head_kl_sum"] += math.exp(logq) * (logq - float(logp[v]))
        loss = loss + token
    return loss / config["batch_num_tokens"], sums


def _frame(input_ids: torch.Tensor, logits: torch.Tensor, k: int, seed: int = 0) -> dict:
    """A sampler that differs from the trainer, its top-k head (float32, one pad slot) and the sampled tokens."""
    generator = torch.Generator().manual_seed(seed)
    sampler = logits.detach().double() + torch.randn(logits.shape, generator=generator, dtype=torch.float64)
    sampler = sampler.log_softmax(-1)
    head = sampler.topk(k, -1)
    ids, logq = head.indices.int(), head.values.float()
    ids[0, 1, -1], logq[0, 1, -1] = -1, -math.inf
    labels = torch.roll(input_ids, -1, dims=-1)
    loss_mask = torch.ones(_B, _S, dtype=torch.bool)
    loss_mask[:, 0] = loss_mask[:, -1] = loss_mask[1, -2] = False
    return dict(
        input_ids=input_ids,
        labels=labels,
        loss_mask=loss_mask,
        advantages=torch.linspace(-1.5, 1.0, _B * _S).reshape(_B, _S),
        old_log_probs_shifted=sampler.gather(-1, labels[..., None].long()).squeeze(-1).float(),
        sampler_topk_token_ids=ids,
        sampler_topk_log_probs=logq,
    )


def _config(frame: dict, weights: dict, k: int) -> dict:
    tokens = float(frame["loss_mask"].sum())
    return dict(use_cispo_loss=True, dp_size=1, batch_num_tokens=tokens, score_centering_topk=k) | weights


def _dense_loss(frame: dict, config: dict, logits: torch.Tensor):
    """``grpo`` through its callbacks, with the grouped head's output built densely from ``logits``."""
    loss_object = resolve_loss("grpo")
    loss_object.validation_callback(frame, config)
    model_kwargs, output_keys = {"dss_compute_logprobs": True}, []
    loss_object.model_forward_callback(model_kwargs, frame, config, output_keys)
    logits = logits.detach().clone().requires_grad_(True)
    log_probs = logits.log_softmax(-1)
    outputs = {"logprobs": log_probs.gather(-1, frame["labels"][..., None].long()).squeeze(-1)}
    if "group_token_ids" in model_kwargs:
        ids = model_kwargs["group_token_ids"].flatten(0, 1).long()
        groups = _student_groups_from_logits(logits.flatten(0, 1), ids, ~frame["loss_mask"].flatten())
        outputs["group_log_probs"] = groups.reshape(*logits.shape[:-1], -1)
    loss, metrics = loss_object.loss(outputs, {}, frame, config, "cpu")
    loss.backward()
    return loss, logits.grad, metrics


def _trainer(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, _V, (_B, _S), generator=generator), 2 * torch.randn(_B, _S, _V, generator=generator)


@pytest.mark.parametrize("k", [_K, _V])
@pytest.mark.parametrize("weights", list(_WEIGHTS))
def test_loss_gradient_and_metrics_match_float64_reference(weights, k):
    input_ids, logits = _trainer()
    frame = _frame(input_ids, logits, k)
    # A head token the trainer cannot emit: its slot must add nothing, and no NaN.
    logits[1, 3, frame["sampler_topk_token_ids"][1, 3, 1]] = -math.inf
    config = _config(frame, _WEIGHTS[weights], k)
    reference_logits = logits.double().requires_grad_(True)
    expected, expected_sums = _reference(reference_logits, frame, config)
    expected.backward()

    loss, grad, metrics = _dense_loss(frame, config, logits)

    hits = expected_sums["score_centering_sampled_in_head_count"]
    assert 0 < hits and (hits < expected_sums["score_centering_token_count"]) == (k < _V)
    assert metrics["score_centering_sampled_logq_gap_sum"] == 0.0
    assert loss.item() == pytest.approx(expected.item(), rel=0, abs=2e-5)
    torch.testing.assert_close(grad.double(), reference_logits.grad, rtol=0, atol=1e-5)
    assert {key: metrics[key] for key in expected_sums} == pytest.approx(expected_sums, rel=1e-5, abs=1e-5)


def _one_token(sampler, ids, sampled=0, advantage=1.0):
    old = sampler[sampled].reshape(1, 1)
    labels = torch.tensor([[sampled]])
    return dict(
        input_ids=labels,
        labels=labels,
        loss_mask=torch.ones_like(labels, dtype=torch.bool),
        advantages=torch.full_like(old, advantage),
        old_log_probs_shifted=old,
        sampler_topk_token_ids=ids.int().reshape(1, 1, -1),
        sampler_topk_log_probs=sampler[ids].reshape(1, 1, -1),
    )


@pytest.mark.parametrize("k", [_K, _V])
@pytest.mark.parametrize("weights", ["cap", "cap_signed_bands", "cap5_band"])
@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_expected_gradient_over_the_sampler_vanishes_only_with_the_term(advantage, weights, k):
    """With an exact tail, the centered gradient at a constant advantage vanishes in expectation over the draw."""
    generator = torch.Generator().manual_seed(3)
    logits = 2 * torch.randn(1, 1, _V, generator=generator, dtype=torch.float64)
    trainer = logits.log_softmax(-1)[0, 0]
    sampler = (trainer + 3 * torch.randn(_V, generator=generator, dtype=torch.float64)).log_softmax(-1)
    ids = sampler.topk(k).indices
    tail = torch.ones(_V, dtype=torch.bool)
    tail[ids] = False
    if k < _V:
        sampler[tail] = trainer[tail] + sampler[tail].logsumexp(0) - trainer[tail].logsumexp(0)
    norms = {}
    for topk in (k, 0):
        expected = torch.zeros_like(logits)
        for sampled in range(_V):
            frame = _one_token(sampler, ids, sampled, advantage)
            _, grad, _ = _dense_loss(frame, _config(frame, _WEIGHTS[weights], topk), logits)
            expected += sampler[sampled].exp() * grad
        norms[topk] = expected.abs().max().item()
    assert norms[k] < 1e-12
    assert norms[0] > 1e-3


def test_head_uses_the_policy_float32_band_edge():
    logits = torch.tensor([0.0] + [-math.log(4)] * 4).reshape(1, 1, 5)
    frame = _one_token(torch.tensor([0.25] + [0.1875] * 4).log(), torch.tensor([0]))
    config = _config(frame, dict(is_weight_clip_max=4, ratio_mask_bounds_pos=[0, 2]), 1)
    _, _, metrics = _dense_loss(frame, config, logits)
    assert metrics["ratio_mask_pos_high_drop_count"] == 0
    assert metrics["score_centering_coef_abs_sum"] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_nearly_certain_grouped_head_matches_logit_gradient(dtype):
    head = FusedOutputLinear(1, 2, 1, fp32_lm_head=True)
    head.weight = torch.nn.Parameter(torch.tensor([[100.0], [86.0]]))
    frame = _one_token(torch.full((2,), math.log(0.5)), torch.tensor([0]))
    config = _config(frame, _WEIGHTS["eps_band"], 1)
    ref = head.weight.detach().double().reshape(1, 1, 2).requires_grad_(True)
    expected, sums = _reference(ref, frame, config)
    expected.backward()
    outputs = head(torch.ones(1, 1, 1), frame["labels"], group_token_ids=frame["sampler_topk_token_ids"])
    groups = outputs["group_log_probs"].to(dtype)
    loss, metrics = resolve_loss("grpo").loss(outputs | dict(group_log_probs=groups), {}, frame, config, "cpu")
    loss.backward()
    expected_term = -sums["score_centering_coef_abs_sum"] * groups[0, 0, 0].item()
    assert metrics["score_centering_term_sum"] == pytest.approx(expected_term, rel=1e-6)
    torch.testing.assert_close(
        head.weight.grad.double().reshape_as(ref), ref.grad, rtol=torch.finfo(dtype).eps, atol=1e-6
    )


_OFF_CASES = {
    "cap_and_bands": dict(
        is_weight_clip_max=1.5, ratio_mask_bounds_pos=[0.5, 2.0], ratio_mask_bounds_neg=[0.8, 5.0], ratio_stats=True
    ),
    "eps_band_and_other_masks": dict(
        eps_clip=0.2, eps_clip_higher=0.28, prob_diff_mask_max_pos=0.05, seq_mask_bounds_neg=[-0.5, 0.5]
    ),
    "sequence_level": dict(
        importance_sampling_level="sequence", is_weight_clip_max=2.0, ratio_mask_bounds_pos=[0.5, 2.0]
    ),
}
# sha256 of the loss, its gradient, the sorted metrics and the forward kwargs, captured from the code before score
# centering (Arctic-Platform main 89e84bfe) with this file's _off_path_digest.
_OFF_DIGESTS = {
    "cap_and_bands": "f3a3dff470e0be28f1f656153792613f915139d5d73caf42d388fe613faba589",
    "eps_band_and_other_masks": "c0f41002259fe89af16a414036369f38e80df12feadd5b3d306ac2c393bfb174",
    "sequence_level": "4e94a5e9fa87bf266f2e0c0e556d9f03c133172e0e7be71578c76cec612f72ad",
}


def _off_path_digest(case: str, extra: dict) -> str:
    generator = torch.Generator().manual_seed(5)
    logprobs = (torch.randn(_B, _S, generator=generator, dtype=torch.float64) - 2).requires_grad_(True)
    loss_mask = torch.ones(_B, _S, dtype=torch.bool)
    loss_mask[1, -2:] = False
    context = dict(
        input_ids=torch.zeros(_B, _S, dtype=torch.long),
        loss_mask=loss_mask,
        advantages=torch.linspace(-1.5, 1.0, _B * _S, dtype=torch.float64).reshape(_B, _S),
        old_log_probs_shifted=logprobs.detach() + torch.randn(_B, _S, generator=generator, dtype=torch.float64),
        rollout_is_weights=torch.linspace(0.5, 1.5, _B * _S, dtype=torch.float64).reshape(_B, _S),
    )
    config = dict(use_cispo_loss=True, dp_size=1, batch_num_tokens=float(loss_mask.sum())) | _OFF_CASES[case] | extra
    loss_object = resolve_loss("grpo")
    loss_object.validation_callback(context, config)
    model_kwargs, output_keys = {"dss_compute_logprobs": True}, ["logprobs"]
    loss_object.model_forward_callback(model_kwargs, context, config, output_keys)
    loss, metrics = loss_object.loss({"logprobs": logprobs}, {}, context, config, "cpu")
    loss.backward()
    assert model_kwargs == {"dss_compute_logprobs": True}
    record = repr((sorted(metrics.items()), sorted(model_kwargs), output_keys)).encode()
    return hashlib.sha256(loss.detach().numpy().tobytes() + logprobs.grad.numpy().tobytes() + record).hexdigest()


@pytest.mark.parametrize("extra", [{}, {"score_centering_topk": 0}])
@pytest.mark.parametrize("case", list(_OFF_CASES))
def test_off_is_bitwise_the_loss_and_metrics_before_score_centering(case, extra):
    assert _off_path_digest(case, extra) == _OFF_DIGESTS[case]


@pytest.mark.parametrize(
    ("key", "config", "context"),
    [
        ("use_cispo_loss", dict(use_cispo_loss=False), {}),
        ("importance_sampling_level", dict(importance_sampling_level="sequence"), {}),
        ("prox_logp_method", dict(prox_logp_method="loglinear"), {}),
        ("prox_logp_shifted", {}, dict(prox_logp_shifted=torch.zeros(_B, _S))),
        ("rollout_is_weights", {}, dict(rollout_is_weights=torch.ones(_B, _S))),
        ("m2_threshold", dict(m2_threshold=0.1), {}),
        ("c_clip", dict(c_clip=3.0), {}),
        ("behav_imp_weight_cap", dict(behav_imp_weight_cap=5.0), {}),
        ("current_version", dict(current_version=1), {}),
        ("teacher_tau", dict(teacher_tau=0.5, teacher_clip=1.0), dict(teacher_log_probs_shifted=torch.zeros(_B, _S))),
        ("prob_diff_mask_max_pos", dict(prob_diff_mask_max_pos=0.1), {}),
        ("prob_diff_mask_max_neg", dict(prob_diff_mask_max_neg=0.1), {}),
        ("seq_mask_bounds_pos", dict(seq_mask_bounds_pos=[-1.0, 1.0]), {}),
        ("seq_mask_bounds_neg", dict(seq_mask_bounds_neg=[-1.0, 1.0]), {}),
        ("ratio_m2_threshold", dict(ratio_m2_threshold=0.1), {}),
        ("ratio_mask_rebalance", dict(ratio_mask_rebalance=True), {}),
        ("temperature", {}, dict(temperature=1.0 + 1e-9)),
        ("kd_coef", dict(kd_coef=0.5, kd_batch_num_tokens=0), dict(kd_mask=torch.zeros(_B, _S))),
        ("score_centering_topk", dict(score_centering_topk=21), {}),
        ("old_log_probs_shifted", {}, dict(old_log_probs_shifted=None)),
        ("sampler_topk_log_probs", {}, dict(sampler_topk_log_probs=None)),
        ("sampler_topk_token_ids", {}, dict(sampler_topk_token_ids=torch.zeros(_B, _S, _K + 1, dtype=torch.int32))),
    ],
)
def test_each_refusal_names_its_key(key, config, context):
    frame = _frame(*_trainer(), _K)
    context = {name: value for name, value in (frame | context).items() if value is not None}
    config = _config(frame, _WEIGHTS["cap"], _K) | config
    loss = resolve_loss("grpo")
    request = dict(context=context, processing=dict(config=config))
    for check in (lambda: loss.validation_callback(context, config), lambda: loss.batching_callback(request)):
        with pytest.raises(ValueError, match=re.escape(key)) as refusal:
            check()
        assert "score_centering_topk" in str(refusal.value)


@pytest.mark.parametrize("loss_fn", ["grpo", "ap_grpo"])
def test_forward_without_the_grouped_head_is_refused_by_name(loss_fn):
    frame = _frame(*_trainer(), _K)
    with pytest.raises(ValueError, match="score_centering_topk.*dss_compute_logprobs"):
        resolve_loss(loss_fn).model_forward_callback({}, frame, _config(frame, _WEIGHTS["cap"], _K), [])


@pytest.mark.parametrize("prefix", ["", "ap_"])
@pytest.mark.parametrize(
    ("loss_fn", "config", "context"),
    [
        ("grpo_mixed_v1", {}, dict(nll_mask=torch.zeros(_B, _S, dtype=torch.bool))),
        ("grpo_echo_v1", dict(aux_ce_weight=0.1, echo_global_num_sequences=_B), {}),
    ],
)
def test_mixed_and_echo_variants_refuse_score_centering(prefix, loss_fn, config, context):
    loss_fn = prefix + loss_fn
    frame = _frame(*_trainer(), _K) | context
    with pytest.raises(ValueError, match=f"score_centering_topk.*loss_fn={loss_fn!r}"):
        resolve_loss(loss_fn).validation_callback(frame, _config(frame, _WEIGHTS["cap"], _K) | config)


def _sequence_parallel_windows(loss_fn: str, frame: dict, config: dict, embedding, weight, shard_count: int):
    """Run the real grouped head and loss callbacks on each packed token window."""
    lengths = torch.tensor([_S, _S - 1])
    attention_mask = torch.arange(_S) < lengths[:, None]
    batch = frame | dict(attention_mask=attention_mask, position_ids=torch.arange(_S).expand(_B, _S))
    packed, metadata = pad_packed_microbatch(*pack_microbatch(batch), shard_count)
    loss_object, head = resolve_loss(loss_fn), FusedOutputLinear(_H, _V, 3, fp32_lm_head=True)
    total, window_metrics = 0.0, []
    for index in range(shard_count):
        window = token_shard(packed, metadata, shard_count, index)
        window["cu_seqlens"] = window_cu_seqlens(metadata, shard_count, index)
        loss_object.validation_callback(window, config)
        model_kwargs, output_keys = {"dss_compute_logprobs": True}, ["logprobs"]
        loss_object.model_forward_callback(model_kwargs, window, config, output_keys)
        assert output_keys == ["logprobs", "group_log_probs"]
        untrained = ~window["loss_mask"].bool()
        assert (window["sampler_topk_token_ids"][untrained] >= 0).all()
        assert (model_kwargs["group_token_ids"][untrained] == -1).all()
        outputs = torch.func.functional_call(
            head,
            {"weight": weight},
            (embedding[window["input_ids"]], window["labels"]),
            {"group_token_ids": model_kwargs["group_token_ids"]},
        )
        outputs = {key: outputs[key] for key in output_keys}
        loss, metrics = loss_object.loss(outputs, {}, window, config, "cpu")
        loss_object.output_callback(outputs)
        assert set(outputs) == {"logprobs"}
        loss.backward()
        total += loss.item()
        window_metrics.append(metrics)
    return total, window_metrics


@pytest.mark.parametrize("weights", ["cap", "cap_signed_bands"])
@pytest.mark.parametrize("loss_fn", ["grpo", "ap_grpo"])
def test_real_grouped_head_over_sequence_parallel_windows_matches_reference(loss_fn, weights):
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, _V, (_B, _S), generator=generator)
    embedding, weight = torch.randn(_V, _H, generator=generator), torch.randn(_V, _H, generator=generator)
    frame = _frame(input_ids, embedding[input_ids] @ weight.T, _K)
    # Shift only the drawn-token column to expose any sampled-slot substitution.
    frame["old_log_probs_shifted"] = frame["old_log_probs_shifted"] + 0.25
    config = _config(frame, _WEIGHTS[weights], _K)
    config["batch_num_tokens"] *= 3  # One frame of a three-frame step.
    reference = [tensor.double().requires_grad_(True) for tensor in (embedding, weight)]
    expected, expected_sums = _reference(reference[0][input_ids] @ reference[1].T, frame, config)
    expected.backward()

    for shard_count in (1, 2, 4):
        parameters = [tensor.clone().requires_grad_(True) for tensor in (embedding, weight)]
        loss, window_metrics = _sequence_parallel_windows(loss_fn, frame, config, *parameters, shard_count)
        assert loss == pytest.approx(expected.item(), rel=0, abs=2e-5)
        for parameter, truth in zip(parameters, reference):
            torch.testing.assert_close(parameter.grad.double(), truth.grad, rtol=0, atol=2e-5)
        if shard_count == 4:
            assert all(window_metrics[-1][key] == 0 for key in SCORE_CENTERING_METRICS)
        pooled = combine_metric_shards(window_metrics)
        resolve_loss(loss_fn).metrics_callback(window_metrics, pooled)
        assert {key: pooled[key] for key in expected_sums} == pytest.approx(expected_sums, rel=1e-5, abs=1e-5)
        assert pooled["score_centering_sampled_logq_gap_mean"] == pytest.approx(0.25)
        tokens = expected_sums["score_centering_token_count"]
        assert (
            pooled["score_centering_sampled_in_head_frac"]
            == expected_sums["score_centering_sampled_in_head_count"] / tokens
        )
        for stat in ("coef_abs", "term", "head_kl", "sampler_head_mass", "trainer_head_mass"):
            assert pooled[f"score_centering_{stat}_mean"] == pytest.approx(
                expected_sums[f"score_centering_{stat}_sum"] / tokens, abs=1e-5
            )


def test_band_is_the_policy_terms_on_the_unclamped_log_ratio_with_edges_kept():
    low, high = math.exp(-22.0), math.exp(22.0)
    masks = RatioMasks.from_config(dict(ratio_mask_bounds_pos=[low, high], ratio_mask_bounds_neg=[0.5, 2.0]))
    # Beyond +-20 the weight's exponent is clamped; the band must still see -23 and 23 outside [-22, 22].
    pos = [-23.0, math.log(low), -21.0, 0.0, 21.0, math.log(high), 23.0]
    neg = [math.log(0.5) - 1e-9, math.log(0.5), math.log(2.0), math.log(2.0) + 1e-9]
    log_ratio = torch.tensor(pos + neg, dtype=torch.float64)
    advantages = torch.tensor([1.0] * len(pos) + [-1.0] * len(neg), dtype=torch.float64)
    clip = partial(cispo_weight, is_weight_clip_max=1e12, eps_clip=0.2, eps_clip_higher=None)

    weight = _score_centering_weight(log_ratio, advantages, clip, masks)
    mask = torch.ones_like(advantages, dtype=torch.bool)
    keep, _ = _ratio_mask_keep(masks, log_ratio, torch.zeros_like(log_ratio), advantages, mask, None, None)

    assert keep.tolist() == [False, True, True, True, True, True, False, False, True, True, False]
    assert torch.equal(weight > 0, keep)
    assert torch.equal(weight[keep], clip(log_ratio[keep].clamp(min=-20.0, max=20.0).exp()))
