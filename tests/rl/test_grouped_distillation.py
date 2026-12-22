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

"""Grouped class losses against full-vocabulary float64 references."""

from __future__ import annotations

import math

import pytest
import torch

from arctic_platform.model.implementations.gpu.lm_head import chunked_lm_head_logprobs
from arctic_platform.model.implementations.moe.layers.lm_head import FusedOutputLinear
from arctic_platform.rl.processors import LOSS_FNS
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors.grouped_distillation import Divergence
from arctic_platform.rl.processors.grouped_distillation import grouped_divergence
from arctic_platform.testing_utils import run_token_budget_calls
from arctic_platform.rl.processors.grpo import _request_grpo_contexts
from arctic_platform.testing_utils import set_seed

_B, _S, _V, _M = 2, 6, 40, 4
_KD_COEF = 0.7
_POLICY = dict(use_cispo_loss=True, is_weight_clip_max=5.0, dp_size=1)
_TEACHER = ("teacher_token_ids", "teacher_log_probs", "teacher_tail_log_prob")
_CONTEXT = ("labels", "old_log_probs_shifted", "advantages", "loss_mask", "kd_mask", *_TEACHER)
# The implementation intentionally performs model projection/log-softmax in
# float32 before the grouped objective compares against this float64 reference.
_FLOAT32_REFERENCE_ATOL = 2e-5
_FLOAT32_GRADIENT_ATOL = 3e-6


def _frame():
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randperm(_V, generator=generator)[: _B * _S].reshape(_B, _S)
    table = torch.randn(_V, _V, generator=generator) * 2
    teacher_logits = torch.randn(_B, _S, _V, generator=generator, dtype=torch.float64) * 2
    teacher_logits[0, 1] = -table[input_ids[0, 1]].double() * 3
    ids = teacher_logits.topk(_M, dim=-1).indices.int()
    table[input_ids[0, 2], ids[0, 2, 0]] = 40.0
    ids[1, 0, 2:] = -1
    teacher_probs = torch.softmax(teacher_logits, -1)
    teacher_log_probs = teacher_probs.gather(-1, ids.clamp(min=0)).log().masked_fill(ids < 0, math.nan).float()
    in_group = (torch.arange(_V) == ids[..., None]).any(-2)
    teacher_tail_log_prob = teacher_probs.masked_fill(in_group, 0.0).sum(-1).log().float()
    # Inactive rows deliberately carry unusable teacher data.
    ids[0, 4] = 7
    teacher_log_probs[0, 4] = math.nan
    teacher_tail_log_prob[:, 5] = math.nan
    return dict(
        table=table,
        teacher_probs=teacher_probs,
        input_ids=input_ids,
        attention_mask=torch.ones(_B, _S, dtype=torch.long),
        labels=torch.roll(input_ids, -1, dims=-1),
        old_log_probs_shifted=torch.full((_B, _S), -1.0),
        advantages=torch.linspace(-1, 1, _B * _S).reshape(_B, _S),
        loss_mask=torch.tensor([[1, 1, 1, 1, 1, 0], [1, 0, 1, 1, 0, 0]], dtype=torch.bool),
        kd_mask=torch.tensor([[1.0, 0.5, 1.0, 0.25, 0.0, 0.0], [1.0, 1.0, 0.75, 1.0, 1.0, 0.0]]),
        teacher_token_ids=ids,
        teacher_log_probs=teacher_log_probs,
        teacher_tail_log_prob=teacher_tail_log_prob,
    )


def _divergence(teacher, student, divergence, beta):
    def kl(left, right):
        values = left * (left / right).log()
        return values.masked_fill(left == 0, 0.0).sum()

    if divergence == "jsd":
        mixture = beta * teacher + (1 - beta) * student
        return beta * kl(teacher, mixture) + (1 - beta) * kl(student, mixture)
    return beta * kl(teacher, student) + (1 - beta) * kl(student, teacher)


def _reference(student_logits, frame, weights, divergence, beta):
    student_probs = torch.softmax(student_logits.double(), -1)
    kd_sum = student_tail = teacher_tail = 0.0
    for index in map(tuple, (weights > 0).nonzero().tolist()):
        slots = frame["teacher_token_ids"][index].long()
        slots = slots[slots >= 0]
        outside = torch.ones(student_probs.shape[-1], dtype=torch.bool)
        outside[slots] = False
        teacher, student = (
            torch.cat([probs[index][slots], probs[index][outside].sum()[None]])
            for probs in (frame["teacher_probs"], student_probs)
        )
        weight = float(weights[index])
        kd_sum = kd_sum + weight * _divergence(teacher, student, divergence, beta)
        teacher_tail += weight * float(teacher[-1])
        student_tail += weight * float(student[-1].detach())
    return kd_sum, teacher_tail, student_tail


class _Bigram:
    global_rank = 0

    def __init__(self, table, grouped=False):
        self.table = torch.nn.Parameter(table.clone())
        self.grouped = grouped
        self.forward_calls = 0

    def __call__(self, input_ids=None, labels=None, group_token_ids=None, **kwargs):
        self.forward_calls += 1
        logits = self.table[input_ids]
        if not self.grouped:
            assert group_token_ids is None
            return {"logits": logits}
        assert kwargs["dss_compute_logprobs"] is True
        log_probs = logits.log_softmax(-1)
        in_group = (torch.arange(logits.shape[-1]) == group_token_ids[..., None]).any(-2)
        head = log_probs.gather(-1, group_token_ids.clamp(min=0)).masked_fill(group_token_ids < 0, -math.inf)
        tail = log_probs.masked_fill(in_group, -math.inf).logsumexp(-1, keepdim=True)
        return {
            "logprobs": log_probs.gather(-1, labels[..., None]).squeeze(-1),
            "group_log_probs": torch.cat([head, tail], -1),
        }

    def train(self):
        pass

    def eval(self):
        pass

    def backward(self, loss, scale_wrt_gas=False):
        assert scale_wrt_gas is False
        loss.backward()


def _run(frame, config, *, loss_fn="grpo", max_tokens_per_mb=12, context_extra=None, engine=None):
    engine = engine or _Bigram(frame["table"])
    context = {key: frame[key] for key in _CONTEXT} | (context_extra or {})
    result = run_token_budget_calls(
        engine,
        {key: frame[key] for key in ("input_ids", "attention_mask")}
        | {key: value for key, value in context.items() if value is not None}
        | ({"dss_compute_logprobs": True} if engine.grouped else {}),
        {"pad_token_id": 0},
        {
            "loss_fn": loss_fn,
            "post": [] if engine.grouped else ["compute_logprobs"],
            "config": config,
        },
        max_tokens_per_mb=max_tokens_per_mb or 10_000,
    )
    return engine, result


def _grpo_config(frame, **extra):
    return {
        **_POLICY,
        "batch_num_tokens": float(frame["loss_mask"].sum()),
        **extra,
    }


def _family(divergence, beta, prefix):
    return {} if (divergence, beta) == ("kl", 1.0) else {f"{prefix}divergence": divergence, f"{prefix}beta": beta}


def _kd_config(frame, divergence="kl", beta=1.0):
    normalizer = float(frame["kd_mask"].sum()) + 1.5
    return dict(
        kd_coef=_KD_COEF,
        kd_batch_num_tokens=normalizer,
        **_family(divergence, beta, "kd_"),
    )


@pytest.mark.parametrize(
    ("divergence", "beta", "grouped_head", "max_tokens_per_mb"),
    [
        ("kl", 1.0, True, None),
        ("kl", 0.0, False, 12),
        ("jsd", 0.5, True, 6),
        ("kl", 0.6, False, 6),
    ],
)
def test_grouped_distillation_matches_float64_value_metrics_and_gradient(
    divergence, beta, grouped_head, max_tokens_per_mb
):
    frame = _frame()
    weights = frame["kd_mask"]
    table = frame["table"].double().requires_grad_()
    logits = table[frame["input_ids"]]
    kd_sum, teacher_tail, _ = _reference(logits, frame, weights, divergence, beta)
    nll = -(weights * logits.log_softmax(-1).gather(-1, frame["labels"][..., None]).squeeze(-1)).sum()
    config = dict(
        kd_batch_num_tokens=float(weights.sum()) + 1.5,
        dp_size=2,
        **_family(divergence, beta, "kd_"),
    )
    expected = (0.75 * nll + 0.25 * kd_sum) * 2 / config["kd_batch_num_tokens"]
    (expected_grad,) = torch.autograd.grad(expected, table)

    engine, result = _run(
        frame,
        config,
        loss_fn="grouped_distillation",
        max_tokens_per_mb=max_tokens_per_mb,
        context_extra={
            "kd_mask": weights,
            "teacher_token_ids": frame["teacher_token_ids"].long(),
        },
        engine=_Bigram(frame["table"], grouped=grouped_head),
    )

    assert result["avg_loss"] == pytest.approx(expected.item(), rel=0, abs=_FLOAT32_REFERENCE_ATOL)
    torch.testing.assert_close(
        engine.table.grad.double(),
        expected_grad,
        rtol=0,
        atol=_FLOAT32_GRADIENT_ATOL,
    )
    keys = ("sft_nll_sum", "kd_sum", "teacher_tail_mass_sum", "kd_weight_sum")
    truth = (nll.item(), kd_sum.item(), teacher_tail, float(weights.sum()))
    assert [result["metrics"][key] for key in keys] == pytest.approx(
        truth,
        rel=0,
        abs=_FLOAT32_REFERENCE_ATOL,
    )
    assert set(result["batch"]) == {"logprobs"}


def test_native_packing_validates_each_final_window_once_before_model(monkeypatch):
    import arctic_platform.rl.processors.grouped_distillation as grouped_module

    frame = _frame()
    events = []
    original_validation = grouped_module.GroupedDistillationLoss.validation_callback

    def record_validation(self, context, config):
        assert context["input_ids"].shape == (1, 6)
        assert context["cu_seqlens"].tolist() == [0, 6]
        assert context["packed_loss_scale_factor"] == 6
        events.append("validation")
        return original_validation(self, context, config)

    class OrderedBigram(_Bigram):
        def __call__(self, *args, **kwargs):
            events.append("model")
            return super().__call__(*args, **kwargs)

    monkeypatch.setattr(
        grouped_module.GroupedDistillationLoss,
        "validation_callback",
        record_validation,
    )
    engine, _ = _run(
        frame,
        {
            "kd_batch_num_tokens": float(frame["kd_mask"].sum()),
            "dp_size": 1,
        },
        loss_fn="grouped_distillation",
        max_tokens_per_mb=6,
        engine=OrderedBigram(frame["table"], grouped=True),
    )

    assert engine.forward_calls == 2
    assert events == ["validation", "validation", "model", "model"]


@pytest.mark.parametrize(
    ("divergence", "beta", "max_tokens_per_mb"),
    [
        ("kl", 1.0, None),
        ("kl", 0.0, 12),
        ("kl", 0.3, 6),
        ("jsd", 0.5, 6),
    ],
)
def test_grpo_kd_term_adds_float64_value_metrics_and_gradient(divergence, beta, max_tokens_per_mb):
    frame = _frame()
    table = frame["table"].double().requires_grad_()
    kd_sum, teacher_tail, student_tail = _reference(
        table[frame["input_ids"]], frame, frame["kd_mask"], divergence, beta
    )
    kd = _kd_config(frame, divergence, beta)
    expected = _KD_COEF * kd_sum / kd["kd_batch_num_tokens"]
    (expected_grad,) = torch.autograd.grad(expected, table)
    config = _grpo_config(frame)

    (base_engine, base), (engine, result) = (
        _run(frame, terms, max_tokens_per_mb=max_tokens_per_mb) for terms in (config, config | kd)
    )

    assert result["avg_loss"] - base["avg_loss"] == pytest.approx(
        expected.item(),
        rel=0,
        abs=_FLOAT32_REFERENCE_ATOL,
    )
    torch.testing.assert_close(
        (engine.table.grad - base_engine.table.grad).double(),
        expected_grad,
        rtol=0,
        atol=_FLOAT32_GRADIENT_ATOL,
    )
    keys = (
        "kd_coef",
        "loss_term_kd",
        "kd_weight_sum",
        "kd_sum",
        "teacher_tail_mass_sum",
        "student_tail_mass_sum",
    )
    truth = (
        _KD_COEF,
        expected.item(),
        float(frame["kd_mask"].sum()),
        kd_sum.item(),
        teacher_tail,
        student_tail,
    )
    assert [result["metrics"][key] for key in keys] == pytest.approx(
        truth,
        rel=0,
        abs=_FLOAT32_REFERENCE_ATOL,
    )


def test_grpo_kd_off_matches_legacy_function_exactly():
    frame = _frame()
    config = _grpo_config(frame, kd_coef=0.0)
    context = {key: frame[key] for key in _CONTEXT if key not in _TEACHER}
    first = torch.randn(_B, _S, requires_grad=True)
    second = first.detach().clone().requires_grad_(True)

    class_loss, class_metrics = resolve_loss("grpo").loss({"logprobs": first}, {}, context, config, "cpu")
    # The registered policy function owns no KD keys; the grouped class strips them before delegating.
    policy_config = {key: value for key, value in config.items() if key != "kd_coef"}
    legacy_loss, legacy_metrics = LOSS_FNS["grpo"]({"logprobs": second}, {}, context, policy_config, "cpu")
    class_loss.backward()
    legacy_loss.backward()

    assert torch.equal(class_loss, legacy_loss)
    assert class_metrics == legacy_metrics
    assert torch.equal(first.grad, second.grad)


@pytest.mark.parametrize(
    "kd_config",
    [
        {"kd_coef": 0.0, "kd_beta": "bad"},
        {"kd_beta": "bad"},
        {"kd_coef": 0.0, "kd_divergence": "bogus"},
        {"kd_divergence": "bogus"},
    ],
)
def test_grpo_kd_off_bypasses_other_kd_only_validation_and_delegates(monkeypatch, kd_config):
    config = {**_POLICY, **kd_config}
    loss_object = resolve_loss("grpo")
    request = {
        "input_ids": torch.ones((1, 2), dtype=torch.long),
        "loss_mask": torch.tensor([[True, False]]),
        "processing": {"loss_fn": "grpo", "config": config},
    }

    loss_object.batching_callback(request)
    assert "labels" not in request
    loss_object.validation_callback({}, config)
    model_kwargs = {}
    output_keys = []
    loss_object.model_forward_callback(model_kwargs, {}, config, output_keys)

    expected_loss = torch.tensor(3.0)
    expected_metrics = {"legacy": 1.0}

    def legacy_loss(model_outputs, batch, meta, received_config, device):
        assert received_config == _POLICY
        return expected_loss, expected_metrics

    monkeypatch.setitem(LOSS_FNS, "grpo", legacy_loss)
    loss, metrics = loss_object.loss({}, {}, {}, config, "cpu")

    assert model_kwargs == {}
    assert output_keys == []
    assert loss is expected_loss
    assert metrics is expected_metrics


@pytest.mark.parametrize("kd_config", [{"kd_coef": 0.0, "kd_divergance": "jsd"}, {"kd_typo": 1}])
def test_grpo_rejects_misspelled_kd_keys_even_with_kd_off(kd_config):
    frame = _frame()
    context = {key: frame[key] for key in ("input_ids", "loss_mask")}
    typo = next(key for key in kd_config if key != "kd_coef")
    with pytest.raises(ValueError, match=rf"Unknown config keys for loss_fn 'grpo': \['{typo}'\]"):
        resolve_loss("grpo").validation_callback(context, {**_POLICY, **kd_config})


def test_grpo_callbacks_overwrite_global_count_map_head_names_and_sum_metrics():
    frame = _frame()
    request = {
        "input_ids": frame["input_ids"],
        "attention_mask": frame["attention_mask"],
        "processing": {"loss_fn": "grpo", "config": {"kd_coef": 0.5, "dp_size": 1}},
        "context": {"kd_mask": frame["kd_mask"], "loss_mask": frame["loss_mask"]},
    }
    loss_object = resolve_loss("grpo")
    loss_object.batching_callback(request)
    assert request["processing"]["config"]["kd_batch_num_tokens"] == pytest.approx(float(frame["kd_mask"].sum()))
    assert request["labels"][..., -1].tolist() == [-100, -100]
    loss_object.model_call_count_callback([1], {"ratio_m2_threshold": 0.1})
    with pytest.raises(ValueError, match="requires exactly one synchronized model call"):
        loss_object.model_call_count_callback([2], {"ratio_m2_threshold": 0.1})

    kwargs = {"dss_compute_logprobs": True}
    output_keys = ["logprobs"]
    context = {key: frame[key] for key in _CONTEXT} | {"input_ids": frame["input_ids"]}
    config = request["processing"]["config"]
    loss_object.validation_callback(context, config)
    loss_object.model_forward_callback(kwargs, context, config, output_keys)
    expected_ids = torch.where(
        frame["kd_mask"][..., None] > 0,
        frame["teacher_token_ids"],
        -1,
    )
    assert torch.equal(kwargs["group_token_ids"], expected_ids)
    assert output_keys == ["logprobs", "group_log_probs"]

    metrics = {
        "kd_sum": 1.0,
        "loss_term_kd": 2.0,
        "grpo_stats_token_count": 1.0,
        "grpo_importance_weight_sum": 2.0,
    }
    loss_object.metrics_callback(
        [
            {
                "kd_sum": 1.0,
                "loss_term_kd": 2.0,
                "grpo_stats_token_count": 1.0,
                "grpo_importance_weight_sum": 2.0,
            },
            {
                "kd_sum": 3.0,
                "loss_term_kd": 4.0,
                "grpo_stats_token_count": 3.0,
                "grpo_importance_weight_sum": 6.0,
            },
        ],
        metrics,
    )
    assert metrics == {
        "kd_sum": 4.0,
        "loss_term_kd": 6.0,
        "grpo_stats_token_count": 4.0,
        "grpo_importance_weight_sum": 8.0,
    }
    outputs = {
        "logits": torch.ones(1),
        "group_log_probs": torch.ones(1),
        "logprobs": torch.ones(1),
    }
    loss_object.output_callback(outputs)
    assert set(outputs) == {"logprobs"}


@pytest.mark.parametrize(
    "request_payload",
    [
        {
            "batch": {
                "input_ids": torch.ones((1, 2), dtype=torch.long),
                "loss_mask": torch.tensor([[True, False]]),
                "nll_mask": torch.tensor([[False, True]]),
            },
            "meta": {},
            "processing": {"loss_fn": "grpo", "config": {"kd_coef": 0.0}},
        },
        {
            "kwargs": {"input_ids": torch.ones((1, 2), dtype=torch.long)},
            "context": {
                "loss_mask": torch.tensor([[True, False]]),
                "nll_mask": torch.tensor([[False, True]]),
            },
            "processing": {"loss_fn": "grpo", "config": {"kd_coef": 0.0}},
        },
    ],
)
def test_grpo_grouped_batching_delegates_structured_request_preflight(request_payload):
    with pytest.raises(ValueError, match="nll_mask requires loss_fn='grpo_mixed_v1'"):
        resolve_loss("grpo").batching_callback(request_payload)


def test_grpo_grouped_batching_rejects_structured_request_without_policy_mask():
    request = {
        "batch": {"input_ids": torch.ones((1, 2), dtype=torch.long)},
        "meta": {},
        "processing": {"loss_fn": "grpo", "config": {"kd_coef": 0.0}},
    }
    with pytest.raises(ValueError, match=r"requires context\['loss_mask'\]"):
        resolve_loss("grpo").batching_callback(request)


def _policy_request_layouts(inputs: dict, processing: dict) -> dict:
    return {
        "flat": {**inputs, "processing": processing},
        "flat_with_empty_kwargs": {**inputs, "kwargs": {}, "processing": processing},
        "kwargs": {"kwargs": inputs, "processing": processing},
    }


def test_request_grpo_contexts_do_not_depend_on_an_empty_kwargs_beside_flat_inputs():
    inputs = {"input_ids": torch.ones((1, 2), dtype=torch.long), "loss_mask": torch.tensor([[True, False]])}
    for request in _policy_request_layouts(inputs, {"loss_fn": "grpo", "config": {}}).values():
        assert _request_grpo_contexts(request) == [inputs]


@pytest.mark.parametrize("layout", ["flat", "flat_with_empty_kwargs", "kwargs"])
@pytest.mark.parametrize("loss_fn", ["grpo", "ap_grpo"])
def test_grpo_batching_preflight_runs_for_every_request_layout(loss_fn, layout):
    inputs = {"input_ids": torch.ones((1, 2), dtype=torch.long), "loss_mask": torch.tensor([[1.0, 0.5]])}
    request = _policy_request_layouts(inputs, {"loss_fn": loss_fn, "config": {}})[layout]
    with pytest.raises(ValueError, match="loss_mask must be binary"):
        resolve_loss(loss_fn).batching_callback(request)


def test_grpo_batching_refuses_request_without_policy_input_ids():
    request = {
        "context": {"loss_mask": torch.tensor([[True, False]])},
        "processing": {"loss_fn": "grpo", "config": {"kd_coef": 0.0}},
    }
    with pytest.raises(ValueError, match="require tensor input_ids"):
        resolve_loss("grpo").batching_callback(request)


def test_standalone_callbacks_use_public_kd_names():
    frame = _frame()
    request = {
        "input_ids": frame["input_ids"],
        "attention_mask": frame["attention_mask"],
        "processing": {
            "loss_fn": "grouped_distillation",
            "config": {
                "kd_coef": 0.5,
                "kd_divergence": "jsd",
                "kd_beta": 0.4,
                "dp_size": 1,
            },
        },
        "context": {"kd_mask": frame["kd_mask"]},
    }
    loss_object = resolve_loss("grouped_distillation")
    loss_object.batching_callback(request)
    config = request["processing"]["config"]

    assert config["kd_batch_num_tokens"] == pytest.approx(float(frame["kd_mask"].sum()))
    assert request["labels"][..., -1].tolist() == [-100, -100]
    context = {key: frame[key] for key in _CONTEXT} | {"input_ids": frame["input_ids"]}
    loss_object.validation_callback(context, config)

    with pytest.raises(ValueError, match="lambda_kd"):
        loss_object.validation_callback(context, {**config, "lambda_kd": 0.5})
    with pytest.raises(ValueError, match="kd_mask"):
        loss_object.validation_callback(
            {key: value for key, value in context.items() if key != "kd_mask"},
            config,
        )


def test_enabled_grpo_rejects_positive_kd_weight_at_ignored_target():
    frame = _frame()
    context = {key: frame[key] for key in _CONTEXT} | {"input_ids": frame["input_ids"]}
    context["labels"] = context["labels"].clone()
    context["labels"][0, 0] = -100
    context["kd_mask"] = context["kd_mask"].clone()
    context["kd_mask"][0, 0] = 1

    with pytest.raises(ValueError, match="kd_mask must be zero"):
        resolve_loss("grpo").validation_callback(
            context,
            _grpo_config(frame, **_kd_config(frame)),
        )


def test_grouped_validation_does_not_require_labels_after_request_batching():
    frame = _frame()
    context = {key: frame[key] for key in _CONTEXT if key != "labels"} | {"input_ids": frame["input_ids"]}

    resolve_loss("grouped_distillation").validation_callback(
        context,
        {
            "kd_batch_num_tokens": float(frame["kd_mask"].sum()),
            "dp_size": 1,
        },
    )
    assert "labels" not in context


@pytest.mark.parametrize(
    ("loss_fn", "config"),
    [
        ("grouped_distillation", {}),
        ("grpo", {"kd_coef": 0.5}),
    ],
)
def test_grouped_batching_synthesizes_only_real_next_token_targets(loss_fn, config):
    request = {
        "input_ids": torch.tensor([[10, 11, 12, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0]]),
        "processing": {"loss_fn": loss_fn, "config": config},
        "context": {
            "kd_mask": torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
            "loss_mask": torch.tensor([[True, True, False, False]]),
        },
    }

    resolve_loss(loss_fn).batching_callback(request)

    assert request["labels"].tolist() == [[11, 12, -100, -100]]


@pytest.mark.parametrize(
    "boundary_fields",
    [
        {
            "attention_mask": torch.ones(1, 5, dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 2, 0, 1]]),
        },
        {"cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32)},
    ],
)
def test_grouped_batching_synthesizes_targets_for_each_packed_sequence(boundary_fields):
    request = {
        "input_ids": torch.tensor([[10, 11, 12, 20, 21]]),
        **boundary_fields,
        "processing": {
            "loss_fn": "grouped_distillation",
            "config": {},
        },
        "context": {
            "kd_mask": torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0]]),
        },
    }

    resolve_loss("grouped_distillation").batching_callback(request)

    assert request["labels"].tolist() == [[11, 12, -100, 21, -100]]


def test_grouped_batching_does_not_revive_position_only_padding_after_reset():
    request = {
        "input_ids": torch.tensor([[10, 11, 12, 0, 0]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1]]),
        "processing": {
            "loss_fn": "grouped_distillation",
            "config": {},
        },
        "context": {
            "kd_mask": torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]]),
        },
    }

    resolve_loss("grouped_distillation").batching_callback(request)

    assert request["labels"].tolist() == [[11, 12, -100, -100, -100]]
    assert request["processing"]["config"]["kd_batch_num_tokens"] == 2.0


@pytest.mark.parametrize(
    ("loss_fn", "config"),
    [
        ("grouped_distillation", {}),
        ("grpo", {"kd_coef": 0.5}),
    ],
)
def test_grouped_batching_rejects_positive_weight_without_next_token(loss_fn, config):
    request = {
        "input_ids": torch.tensor([[10, 11, 12]]),
        "labels": torch.tensor([[11, 12, 10]]),
        "processing": {"loss_fn": loss_fn, "config": config},
        "context": {
            "kd_mask": torch.ones(1, 3),
            "loss_mask": torch.tensor([[True, True, False]]),
        },
    }

    with pytest.raises(ValueError, match="kd_mask must be zero where no next-token target exists"):
        resolve_loss(loss_fn).batching_callback(request)


def test_grpo_batching_and_objective_share_canonical_underflowed_weights():
    frame = _frame()
    kd_mask = torch.zeros_like(frame["kd_mask"], dtype=torch.float64)
    kd_mask[0, 0] = 1e-50
    config = _grpo_config(frame, kd_coef=0.5)
    request = {
        "input_ids": frame["input_ids"],
        "processing": {"loss_fn": "grpo", "config": config},
        "context": {"kd_mask": kd_mask, "loss_mask": frame["loss_mask"]},
    }
    loss_object = resolve_loss("grpo")
    loss_object.batching_callback(request)

    assert config["kd_batch_num_tokens"] == 0.0
    context = {key: kd_mask if key == "kd_mask" else frame[key] for key in _CONTEXT} | {
        "input_ids": frame["input_ids"]
    }
    loss_object.validation_callback(context, config)

    class_logprobs = torch.randn(_B, _S, requires_grad=True)
    legacy_logprobs = class_logprobs.detach().clone().requires_grad_(True)
    logits = torch.randn(_B, _S, _V)
    class_loss, metrics = loss_object.loss(
        {"logprobs": class_logprobs, "logits": logits},
        {},
        context,
        config,
        "cpu",
    )
    legacy_loss, _ = LOSS_FNS["grpo"](
        {"logprobs": legacy_logprobs},
        {},
        context,
        {key: value for key, value in config.items() if not key.startswith("kd_")},
        "cpu",
    )
    class_loss.backward()
    legacy_loss.backward()

    assert torch.equal(class_loss, legacy_loss)
    assert torch.equal(class_logprobs.grad, legacy_logprobs.grad)
    assert metrics["kd_weight_sum"] == 0.0
    assert metrics["kd_sum"] == 0.0
    assert metrics["loss_term_kd"] == 0.0


def test_grpo_batching_rejects_weights_that_overflow_float32():
    request = {
        "input_ids": torch.ones((1, 2), dtype=torch.long),
        "processing": {"loss_fn": "grpo", "config": {"kd_coef": 0.5}},
        "context": {
            "kd_mask": torch.tensor(
                [[torch.finfo(torch.float64).max, 0.0]],
                dtype=torch.float64,
            ),
            "loss_mask": torch.tensor([[True, False]]),
        },
    }

    with pytest.raises(ValueError, match="representable as finite float32"):
        resolve_loss("grpo").batching_callback(request)


@pytest.mark.parametrize(
    ("temperature", "match"),
    [
        (0.7, r"received \[0.7\]"),
        (torch.tensor([1.0, 0.5]), r"received \[1.0, 0.5\]"),
    ],
)
def test_temperature_refusal_reports_received_values(temperature, match):
    frame = _frame()
    context = {key: frame[key] for key in _CONTEXT} | {"input_ids": frame["input_ids"], "temperature": temperature}
    with pytest.raises(ValueError, match=match):
        resolve_loss("grpo").validation_callback(context, _grpo_config(frame) | _kd_config(frame))


def test_standalone_kd_off_still_rejects_non_unit_temperature():
    context = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "kd_mask": torch.ones(1, 2),
        "temperature": 0.5,
    }
    with pytest.raises(ValueError, match=r"received \[0.5\]"):
        resolve_loss("grouped_distillation").validation_callback(
            context,
            {"kd_coef": 0.0, "kd_batch_num_tokens": 2.0, "dp_size": 1},
        )


def test_grpo_rejects_unknown_kd_config_when_enabled():
    with pytest.raises(ValueError, match="kd_divergance"):
        resolve_loss("grpo").validation_callback(
            {},
            {**_POLICY, "kd_coef": 0.5, "kd_divergance": "jsd"},
        )


@pytest.mark.parametrize("loss_fn", ["grpo", "grouped_distillation"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kd_coef", True),
        ("kd_coef", False),
        ("kd_coef", "0.5"),
        ("kd_coef", None),
        ("kd_coef", 0.5 + 0j),
        ("kd_coef", math.inf),
        ("kd_beta", True),
        ("kd_beta", "0.5"),
        ("kd_beta", None),
        ("kd_beta", 0.5 + 0j),
        ("kd_beta", math.nan),
    ],
)
def test_kd_numeric_config_requires_finite_real_non_boolean_values(loss_fn, field, value):
    config = {
        **(_POLICY if loss_fn == "grpo" else {}),
        "kd_coef": 0.5,
        "kd_beta": 0.5,
        "kd_batch_num_tokens": 1.0,
        "dp_size": 1,
        field: value,
    }

    with pytest.raises(ValueError, match=field):
        resolve_loss(loss_fn).validation_callback({}, config)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"kd_divergence": "bogus"}, "kd_divergence"),
        ({"kd_beta": 1.1}, "kd_beta"),
        ({"kd_divergence": "jsd", "kd_beta": 1.0}, "kd_beta"),
    ],
)
def test_grpo_kd_enabled_rejects_invalid_divergence_and_beta_ranges(config, match):
    with pytest.raises(ValueError, match=match):
        resolve_loss("grpo").validation_callback(
            {},
            {
                **_POLICY,
                "kd_coef": 0.5,
                "kd_batch_num_tokens": 1.0,
                **config,
            },
        )


def test_teacher_tensor_leading_shapes_must_match_exactly():
    context = {
        "input_ids": torch.zeros(2, 3, dtype=torch.long),
        "kd_mask": torch.ones(2, 3),
        "teacher_token_ids": torch.zeros(2, 3, 1, dtype=torch.int32),
        "teacher_log_probs": torch.full((3, 2, 1), math.log(0.4)),
        "teacher_tail_log_prob": torch.full((3, 2), math.log(0.6)),
    }
    with pytest.raises(ValueError, match="teacher_log_probs shape"):
        resolve_loss("grouped_distillation").validation_callback(
            context,
            {"kd_batch_num_tokens": 6.0, "dp_size": 1},
        )


@pytest.mark.parametrize(
    ("loss_fn", "weight_name", "config"),
    [
        (
            "grouped_distillation",
            "kd_mask",
            {"kd_batch_num_tokens": 2.0, "dp_size": 1},
        ),
        (
            "grpo",
            "kd_mask",
            {
                **_POLICY,
                "kd_coef": 0.5,
                "kd_batch_num_tokens": 2.0,
            },
        ),
    ],
)
def test_teacher_candidate_dimension_must_be_at_least_one(loss_fn, weight_name, config):
    context = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        weight_name: torch.ones(1, 2),
        "teacher_token_ids": torch.empty(1, 2, 0, dtype=torch.int32),
        "teacher_log_probs": torch.empty(1, 2, 0),
        "teacher_tail_log_prob": torch.zeros(1, 2),
    }

    with pytest.raises(ValueError, match="candidate dimension M must be at least 1"):
        resolve_loss(loss_fn).validation_callback(context, config)


@pytest.mark.parametrize("name", ["teacher_log_probs", "teacher_tail_log_prob"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.int64])
def test_teacher_log_probabilities_require_real_floating_point_dtype(name, dtype):
    context = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "kd_mask": torch.ones(1, 2),
        "teacher_token_ids": torch.zeros(1, 2, 1, dtype=torch.int32),
        "teacher_log_probs": torch.full((1, 2, 1), math.log(0.4)),
        "teacher_tail_log_prob": torch.full((1, 2), math.log(0.6)),
    }
    invalid = context[name].to(dtype)
    if invalid.is_complex():
        invalid = invalid + 7j
    context[name] = invalid

    with pytest.raises(ValueError, match=rf"{name} must use a real floating-point dtype"):
        resolve_loss("grouped_distillation").validation_callback(
            context,
            {"kd_batch_num_tokens": 2.0, "dp_size": 1},
        )


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16, torch.uint32, torch.uint64])
@pytest.mark.parametrize("grouped_head", [False, True])
def test_unsigned_teacher_ids_are_signed_before_masking_and_loss(dtype, grouped_head):
    inactive_id = torch.iinfo(dtype).max
    context = {
        "input_ids": torch.tensor([[0, 1]], dtype=torch.long),
        "labels": torch.tensor([[1, 2]], dtype=torch.long),
        "kd_mask": torch.tensor([[1.0, 0.0]]),
        "teacher_token_ids": torch.tensor(
            [[[1, 2], [inactive_id, inactive_id]]],
            dtype=dtype,
        ),
        "teacher_log_probs": torch.tensor(
            [[[math.log(0.25), math.log(0.25)], [math.nan, math.nan]]],
        ),
        "teacher_tail_log_prob": torch.tensor([[math.log(0.5), math.nan]]),
    }
    config = {
        "kd_coef": 0.5,
        "kd_batch_num_tokens": 1.0,
        "dp_size": 1,
    }
    loss_object = resolve_loss("grouped_distillation")
    loss_object.validation_callback(context, config)

    model_kwargs = {"dss_compute_logprobs": True}
    output_keys = ["logprobs"]
    loss_object.model_forward_callback(model_kwargs, context, config, output_keys)
    group_token_ids = model_kwargs["group_token_ids"]
    assert group_token_ids.dtype == torch.int64
    assert group_token_ids.tolist() == [[[1, 2], [-1, -1]]]

    logits = torch.randn(1, 2, 5, requires_grad=True)
    log_probs = logits.log_softmax(-1)
    model_outputs = {
        "logprobs": log_probs.gather(-1, context["labels"][..., None]).squeeze(-1),
    }
    if grouped_head:
        in_group = (torch.arange(logits.shape[-1]) == group_token_ids[..., None]).any(-2)
        head = log_probs.gather(-1, group_token_ids.clamp(min=0)).masked_fill(group_token_ids < 0, -math.inf)
        tail = log_probs.masked_fill(in_group, -math.inf).logsumexp(-1, keepdim=True)
        model_outputs["group_log_probs"] = torch.cat([head, tail], -1)
    else:
        model_outputs["logits"] = logits

    loss, _ = loss_object.loss(model_outputs, {}, context, config, "cpu")
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_active_uint64_teacher_id_must_fit_signed_int64():
    context = {
        "input_ids": torch.zeros(1, 1, dtype=torch.long),
        "kd_mask": torch.ones(1, 1),
        "teacher_token_ids": torch.full(
            (1, 1, 1),
            torch.iinfo(torch.uint64).max,
            dtype=torch.uint64,
        ),
        "teacher_log_probs": torch.full((1, 1, 1), math.log(0.5)),
        "teacher_tail_log_prob": torch.full((1, 1), math.log(0.5)),
    }

    with pytest.raises(ValueError, match="must fit in signed int64"):
        resolve_loss("grouped_distillation").validation_callback(
            context,
            {"kd_batch_num_tokens": 1.0, "dp_size": 1},
        )


@pytest.mark.parametrize(
    ("divergence", "beta"),
    [("kl", 1.0), ("jsd", 0.5)],
)
def test_full_logits_reject_active_teacher_ids_outside_student_vocabulary(divergence, beta):
    logits = torch.randn(1, 1, 3, requires_grad=True)
    context = {
        "input_ids": torch.zeros(1, 1, dtype=torch.long),
        "labels": torch.ones(1, 1, dtype=torch.long),
        "kd_mask": torch.ones(1, 1),
        "teacher_token_ids": torch.tensor([[[3]]], dtype=torch.int32),
        "teacher_log_probs": torch.full((1, 1, 1), math.log(0.4)),
        "teacher_tail_log_prob": torch.full((1, 1), math.log(0.6)),
    }
    config = {
        "kd_batch_num_tokens": 1.0,
        "dp_size": 1,
        "kd_divergence": divergence,
        "kd_beta": beta,
    }
    loss_object = resolve_loss("grouped_distillation")
    loss_object.validation_callback(context, config)
    with pytest.raises(ValueError, match=r"outside the student vocabulary \[0, 3\)"):
        loss_object.loss(
            {
                "logits": logits,
                "logprobs": logits.log_softmax(-1)[..., 1],
            },
            {},
            context,
            config,
            "cpu",
        )


def test_unpacked_batch_size_one_standalone_loss_preserves_tensor_ranks():
    frame = _frame()
    context = {
        "input_ids": frame["input_ids"][:1],
        "labels": frame["labels"][:1],
        "kd_mask": frame["kd_mask"][:1],
        **{name: frame[name][:1] for name in _TEACHER},
    }
    logits = frame["table"][context["input_ids"]].requires_grad_()
    model_outputs = {
        "logits": logits,
        "logprobs": logits.log_softmax(-1).gather(-1, context["labels"][..., None]).squeeze(-1),
    }
    config = {
        "kd_batch_num_tokens": float(context["kd_mask"].sum()),
        "dp_size": 1,
    }
    loss_object = resolve_loss("grouped_distillation")
    loss_object.validation_callback(context, config)
    loss, metrics = loss_object.loss(model_outputs, {}, context, config, "cpu")
    loss.backward()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert metrics["kd_weight_sum"] == pytest.approx(
        float(context["kd_mask"].sum()),
        rel=0,
        abs=1e-7,
    )
    assert logits.grad is not None


def test_native_unpad_round_trips_token_outputs_with_trailing_dimensions():
    from arctic_platform.rl.processors.pipeline import padded_tensor_2d_to_unpadded_tensor_1d
    from arctic_platform.rl.processors.pipeline import unpadded_tensor_1d_response_to_padded_tensor_2d_full
    from arctic_platform.rl.processors.pipeline import unpadded_tensor_1d_to_padded_tensor_2d

    attention_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    padded = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)

    unpadded = padded_tensor_2d_to_unpadded_tensor_1d(padded, attention_mask)
    restored = unpadded_tensor_1d_to_padded_tensor_2d(
        unpadded,
        attention_mask,
        pad_value=0,
    )

    expected = torch.zeros_like(padded)
    expected[attention_mask] = padded[attention_mask]
    assert torch.equal(unpadded, padded[attention_mask].unsqueeze(0))
    assert torch.equal(restored, expected)

    response_mask = attention_mask[:, 1:]
    unpadded_response = padded[:, 1:][response_mask].unsqueeze(0)
    restored_response = unpadded_tensor_1d_response_to_padded_tensor_2d_full(
        unpadded_response,
        attention_mask,
        max_prompt_len=1,
    )
    expected_response = torch.zeros_like(padded)
    expected_response[:, 1:][response_mask] = padded[:, 1:][response_mask]
    assert torch.equal(restored_response, expected_response)


def test_native_unpad_pads_the_pad_token_id_only_into_integer_tensors():
    from arctic_platform.rl.processors.pipeline import unpadded_tensor_1d_to_padded_tensor_2d

    attention_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    pad_token_id = 151643

    ids = torch.tensor([5, 6, 7], dtype=torch.long)
    assert unpadded_tensor_1d_to_padded_tensor_2d(ids, attention_mask, pad_token_id).tolist() == [
        [5, 6, pad_token_id],
        [7, pad_token_id, pad_token_id],
    ]

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        log_probs = torch.tensor([-0.5, -1.5, -2.5], dtype=dtype)
        restored = unpadded_tensor_1d_to_padded_tensor_2d(log_probs, attention_mask, pad_token_id)
        assert restored.dtype == dtype
        assert restored.tolist() == [[-0.5, -1.5, 0.0], [-2.5, 0.0, 0.0]]

    flags = torch.tensor([True, True, True])
    assert unpadded_tensor_1d_to_padded_tensor_2d(flags, attention_mask, pad_token_id).tolist() == [
        [True, True, False],
        [True, False, False],
    ]


@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_kd_gradient_vanishes_when_a_near_certain_student_matches_its_teacher(beta, kind):
    """Both heads keep KL's zero gradient at a near-certain match; the head's float32 q * sum(grad) left 1.3e-5."""
    set_seed(0)
    vocab = 2 * 8192 + 37
    weight = torch.zeros(vocab, 2)
    weight[8192, 0] = 20.0
    weight[:, 1] = 0.1 * torch.randn(vocab)
    hidden = torch.ones(1, 1, 2, requires_grad=True)
    ids = torch.tensor([[[8192, 5, 6, 7]]])
    if kind == "dense":
        _, groups = chunked_lm_head_logprobs(
            hidden,
            weight,
            ids[..., 0],
            token_chunk_size=2,
            vocab_chunk_size=5000,
            fp32_lm_head=True,
            group_token_ids=ids,
        )
    else:
        head = FusedOutputLinear(2, vocab, 2, fp32_lm_head=True)
        groups = torch.func.functional_call(head, {"weight": weight}, (hidden, ids[..., 0]), {"group_token_ids": ids})[
            "group_log_probs"
        ]

    logits = (hidden @ weight.T).detach().double()[0, 0]
    outside = torch.ones(vocab, dtype=torch.bool)
    outside[ids[0, 0]] = False
    teacher = torch.cat([logits[ids[0, 0]], logits[outside].logsumexp(0, keepdim=True)]).log_softmax(0)
    context = dict(
        teacher_token_ids=ids, teacher_log_probs=teacher[None, None, :-1], teacher_tail_log_prob=teacher[-1:][None]
    )
    kd_sum, _ = grouped_divergence({"group_log_probs": groups}, context, torch.ones(1, 1), Divergence.KL, beta)
    kd_sum.backward()

    assert hidden.grad.abs().max() < 1e-8
