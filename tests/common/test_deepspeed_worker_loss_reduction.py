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

"""Objective-owned response reduction in the native DeepSpeed worker."""

from __future__ import annotations

import pytest
import torch

from arctic_platform.registry import RegistryMeta
from arctic_platform.rl.processors import BaseLoss
from arctic_platform.rl.processors import prepare_request_loss
from arctic_platform.rl.processors.packed_reduction import local_mean_packed_loss_reduction


class _StatefulWeightedLoss(BaseLoss):
    name = "_w08_stateful_weighted"
    instances = 0
    events: list[str] = []

    def __init__(self):
        type(self).instances += 1
        self.ready = False

    def packed_reduction_callback(self, microbatches, config, loss_fn_name):
        assert loss_fn_name == self.name
        assert config == {}
        self.ready = True
        self.events.append("reduction")
        return local_mean_packed_loss_reduction(
            [float(microbatch["reduction_weight"].item()) for microbatch in microbatches]
        )

    def validation_callback(self, context, config):
        assert self.ready
        self.events.append("validation")

    def model_forward_callback(self, model_kwargs, context, config, output_keys):
        assert self.ready
        self.events.append("model")
        output_keys.append("objective_score")

    def loss(self, model_outputs, batch, meta, config, device):
        assert self.ready
        self.events.append("loss")
        return -model_outputs["objective_score"].mean(), {}

    def output_callback(self, model_outputs):
        assert self.ready
        self.events.append("output")
        model_outputs.pop("objective_score")


class _DefaultStatefulWeightedLoss(_StatefulWeightedLoss):
    name = "_w09_default_stateful_weighted"

    def packed_reduction_callback(self, microbatches, config, loss_fn_name):
        assert loss_fn_name == "ap_grpo"
        assert config == {}
        self.ready = True
        self.events.append("reduction")
        return local_mean_packed_loss_reduction(
            [float(microbatch["reduction_weight"].item()) for microbatch in microbatches]
        )


class _ShadowSFTLoss(BaseLoss):
    name = "_w09_shadow_sft"
    calls = 0

    def model_forward_callback(self, model_kwargs, context, config, output_keys):
        output_keys.append("objective_score")

    def loss(self, model_outputs, batch, meta, config, device):
        type(self).calls += 1
        return -model_outputs["objective_score"].mean(), {"shadow_sft": 1.0}

    def output_callback(self, model_outputs):
        model_outputs.pop("objective_score")


class _Engine(torch.nn.Module):
    global_rank = 0

    def __init__(self):
        super().__init__()
        self.parameter = torch.tensor(-2.0, requires_grad=True)
        self.steps = 0

    def gradient_accumulation_steps(self):
        return 2

    def train(self, mode=True):
        return self

    def __call__(self, input_ids, **_kwargs):
        return {"logprobs": self.parameter.expand_as(input_ids)}

    def backward(self, loss, scale_wrt_gas=False):
        assert scale_wrt_gas is False
        loss.backward()

    def step(self):
        self.steps += 1


class _ScoreEngine(_Engine):
    def __call__(self, input_ids, **_kwargs):
        return {"objective_score": self.parameter.expand_as(input_ids)}


class _SingleGASScoreEngine(_ScoreEngine):
    def gradient_accumulation_steps(self):
        return 1


class _NeverForwardEngine(_Engine):
    def __call__(self, input_ids, **_kwargs):
        raise AssertionError("M2PO with GAS > 1 must fail before model forward")


def _worker(engine):
    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    worker_class = DeepSpeedWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_class)
    worker.rank = 0
    worker.world_size = 1
    worker.sp_size = 1
    worker.engine = engine
    worker._device = torch.device("cpu")
    worker.cpu_device = torch.device("cpu")
    return worker


def test_native_worker_applies_local_mean_scales_with_one_stateful_loss_object():
    _StatefulWeightedLoss.instances = 0
    _StatefulWeightedLoss.events = []
    request = {
        "batch": [
            {
                "input_ids": torch.ones(1, 1, dtype=torch.long),
                "attention_mask": torch.ones(1, 1, dtype=torch.long),
                "reduction_weight": torch.tensor(3.0),
            },
            {
                "input_ids": torch.ones(1, 1, dtype=torch.long),
                "attention_mask": torch.ones(1, 1, dtype=torch.long),
                "reduction_weight": torch.tensor(1.0),
            },
        ],
        "meta": {"pad_token_id": 0},
        "processing": {
            "loss_fn": _StatefulWeightedLoss.name,
            "config": {},
        },
    }
    worker = _worker(_ScoreEngine())

    response = worker.forward_backward(request)

    assert response["avg_loss"] == 2.0
    assert worker.engine.parameter.grad.item() == -1.0
    assert worker.engine.steps == 1
    assert _StatefulWeightedLoss.instances == 1
    assert _StatefulWeightedLoss.events == [
        "reduction",
        "validation",
        "model",
        "loss",
        "output",
        "validation",
        "model",
        "loss",
        "output",
    ]


def test_native_worker_requires_explicit_loss_fn_on_backward(monkeypatch):
    monkeypatch.setitem(
        RegistryMeta._registry["BaseLoss"],
        "ap_grpo",
        _DefaultStatefulWeightedLoss,
    )
    request = {
        "batch": [
            {
                "input_ids": torch.ones(1, 1, dtype=torch.long),
                "attention_mask": torch.ones(1, 1, dtype=torch.long),
                "reduction_weight": torch.tensor(3.0),
            },
            {
                "input_ids": torch.ones(1, 1, dtype=torch.long),
                "attention_mask": torch.ones(1, 1, dtype=torch.long),
                "reduction_weight": torch.tensor(1.0),
            },
        ],
        "meta": {"pad_token_id": 0},
        "processing": {"config": {}},
    }
    worker = _worker(_ScoreEngine())

    with pytest.raises(ValueError, match="processing requires 'loss_fn' when backward is not False"):
        worker.forward_backward(request)


def test_native_worker_rejects_split_m2po_before_forward():
    request = {
        "batch": [
            {
                "input_ids": torch.ones(1, 1, dtype=torch.long),
                "attention_mask": torch.ones(1, 1, dtype=torch.long),
            },
            {
                "input_ids": torch.ones(1, 1, dtype=torch.long),
                "attention_mask": torch.ones(1, 1, dtype=torch.long),
            },
        ],
        "meta": {"pad_token_id": 0},
        "processing": {
            "loss_fn": "ap_grpo",
            "config": {"ratio_m2_threshold": 0.1},
        },
    }
    worker = _worker(_NeverForwardEngine())

    with pytest.raises(ValueError, match="requires exactly one synchronized model call"):
        worker.forward_backward(request)


def test_native_worker_rejects_split_ratio_mask_rebalance_before_forward():
    microbatch = {
        "input_ids": torch.ones(1, 1, dtype=torch.long),
        "attention_mask": torch.ones(1, 1, dtype=torch.long),
    }

    def request(flag):
        return {
            "batch": [dict(microbatch), dict(microbatch)],
            "meta": {"pad_token_id": 0},
            "processing": {
                "loss_fn": "ap_grpo",
                "config": {"use_cispo_loss": True, "is_weight_clip_max": 5.0, "ratio_mask_rebalance": flag},
            },
        }

    # Two microbatches are two model calls on this worker: rejected before the engine is ever called.
    worker = _worker(_NeverForwardEngine())
    with pytest.raises(
        ValueError, match=r"ratio_mask_rebalance requires exactly one synchronized model call per worker, got \(2,\)"
    ):
        worker.forward_backward(request(True))

    # With the flag false the same split request is not stopped by that guard (it fails later, on the missing loss
    # context, which these bare microbatches do not carry).
    with pytest.raises(ValueError) as error:
        _worker(_NeverForwardEngine()).forward_backward(request(False))
    assert "requires exactly one synchronized model call" not in str(error.value)


def test_native_worker_honors_class_precedence_for_sft_name(monkeypatch):
    _ShadowSFTLoss.calls = 0
    monkeypatch.setitem(RegistryMeta._registry["BaseLoss"], "sft", _ShadowSFTLoss)
    request = {
        "batch": {
            "input_ids": torch.ones(1, 1, dtype=torch.long),
            "attention_mask": torch.ones(1, 1, dtype=torch.long),
        },
        "meta": {"pad_token_id": 0},
        "processing": {"loss_fn": "sft", "config": {}},
    }
    worker = _worker(_SingleGASScoreEngine())

    response = worker.forward_backward(request)

    assert response["avg_loss"] == 2.0
    assert response["metrics"] == {"shadow_sft": 1.0}
    assert worker.engine.parameter.grad.item() == -1.0
    assert _ShadowSFTLoss.calls == 1


def test_native_worker_sums_globally_normalized_gas_losses_without_rescaling_gradients():
    request = {
        "batch": [
            {
                "input_ids": torch.ones(1, 2, dtype=torch.long),
                "attention_mask": torch.ones(1, 2, dtype=torch.long),
                "labels": torch.tensor([[1, -100]], dtype=torch.long),
                "kd_mask": torch.tensor([[1.0, 0.0]]),
            },
            {
                "input_ids": torch.ones(1, 2, dtype=torch.long),
                "attention_mask": torch.ones(1, 2, dtype=torch.long),
                "labels": torch.tensor([[1, -100]], dtype=torch.long),
                "kd_mask": torch.tensor([[1.0, 0.0]]),
            },
        ],
        "meta": {"pad_token_id": 0},
        "processing": {
            "loss_fn": "grouped_distillation",
            "config": {"kd_coef": 0.0},
        },
    }
    prepare_request_loss(request)
    request["meta"]["dp_size"] = 1

    worker = _worker(_Engine())

    response = worker.forward_backward(request)

    assert request["processing"]["config"] == {
        "kd_coef": 0.0,
        "kd_batch_num_tokens": 2.0,
        "dp_size": None,
    }
    assert response["avg_loss"] == 2.0
    assert worker.engine.parameter.grad.item() == -1.0
    assert worker.engine.steps == 1


class _BoundaryEngine(_ScoreEngine):
    def __init__(self, fail_forward=False, fail_backward=False):
        super().__init__()
        self.boundaries = []
        self.calls = 0
        self.fail_forward = fail_forward
        self.fail_backward = fail_backward

    def set_gradient_accumulation_boundary(self, value):
        self.boundaries.append(value)

    def __call__(self, input_ids, **kwargs):
        if self.fail_forward:
            raise RuntimeError("forward failed")
        self.calls += 1
        return super().__call__(input_ids, **kwargs)

    def backward(self, loss, scale_wrt_gas=False):
        if self.fail_backward:
            raise RuntimeError("backward failed")
        super().backward(loss, scale_wrt_gas)


def _rows_request(rows, **meta):
    return {
        "batch": {
            "input_ids": torch.ones(rows, 2, dtype=torch.long),
            "attention_mask": torch.ones(rows, 2, dtype=torch.long),
        },
        "meta": {"pad_token_id": 0, **meta},
        "processing": {"loss_fn": _ShadowSFTLoss.name, "config": {}},
    }


def test_native_worker_runs_the_servers_planned_calls_and_leaves_the_step_to_the_caller():
    from arctic_platform.common.call_plan import CALL_PLAN_KEY
    from arctic_platform.common.packing import plan_calls

    request = _rows_request(3)
    (request[CALL_PLAN_KEY],) = plan_calls([[2, 2, 2]], 4)
    worker = _worker(_BoundaryEngine())

    response = worker.forward_backward(request)

    assert worker.engine.calls == 2
    assert worker.engine.boundaries == [False, True]
    assert worker.engine.steps == 0
    # A loss without packed reduction metadata accumulates each call's loss unscaled, as GAS microbatches did.
    assert response["avg_loss"] == 2.0
    assert worker.engine.parameter.grad.item() == pytest.approx(-2.0)


def test_a_gas_loop_after_a_planned_request_sets_its_own_boundaries():
    from arctic_platform.common.call_plan import CALL_PLAN_KEY
    from arctic_platform.common.packing import plan_calls

    planned = _rows_request(3)
    (planned[CALL_PLAN_KEY],) = plan_calls([[2, 2, 2]], 2)
    worker = _worker(_BoundaryEngine())
    worker.forward_backward(planned)
    assert worker.engine.boundaries == [False, False, True]

    microbatches = _rows_request(1)
    microbatches["batch"] = [dict(microbatches["batch"]), dict(microbatches["batch"])]
    worker.forward_backward(microbatches)
    assert worker.engine.boundaries[3:] == [False, True]


def test_native_worker_plans_gas_calls_itself_only_without_a_token_budget():
    worker = _worker(_BoundaryEngine())
    worker.forward_backward(_rows_request(3))
    assert worker.engine.calls == worker.engine.gradient_accumulation_steps() == 2

    with pytest.raises(ValueError, match="needs the server's call plan"):
        _worker(_BoundaryEngine()).forward_backward(_rows_request(3, max_token_len_per_gpu=4))


def test_a_pre_packed_request_is_refused_before_any_call_runs():
    from arctic_platform.common.call_plan import CallPlanSettings
    from arctic_platform.common.call_plan import plan_request_calls

    worker = _worker(_BoundaryEngine())
    with pytest.raises(ValueError, match="pre-packed"):
        worker.forward_backward(_rows_request(2, cu_seqlens=torch.tensor([0, 2, 4])))
    assert worker.engine.calls == 0
    request = _rows_request(2, cu_seqlens=torch.tensor([0, 2, 4]))
    with pytest.raises(ValueError, match="pre-packed"):
        plan_request_calls([request["batch"]], request["meta"], CallPlanSettings())


def test_native_worker_refuses_to_continue_after_a_backward_failed():
    worker = _worker(_BoundaryEngine(fail_backward=True))
    with pytest.raises(RuntimeError, match="backward failed"):
        worker.forward_backward(_rows_request(2))
    with pytest.raises(RuntimeError, match="partial gradients"):
        worker.step()
    worker.engine.fail_backward = False
    with pytest.raises(RuntimeError, match="partial gradients"):
        worker.forward_backward(_rows_request(2))
    assert worker.forward_no_grad(_rows_request(2))["batch"] is not None


def test_native_worker_failure_before_any_backward_leaves_the_engine_usable():
    worker = _worker(_BoundaryEngine(fail_forward=True))
    with pytest.raises(RuntimeError, match="forward failed"):
        worker.forward_backward(_rows_request(2))
    worker.engine.fail_forward = False
    worker.forward_backward(_rows_request(2))
    assert worker.engine.boundaries[-1] is True


def test_worker_reports_the_jobs_planning_settings():
    from arctic_platform.common.call_plan import CallPlanSettings
    from arctic_platform.common.deepspeed_worker import _job_max_tokens_per_mb
    from arctic_platform.common.deepspeed_worker import _prefix_sharing_flag

    assert _job_max_tokens_per_mb({}) is None
    assert _job_max_tokens_per_mb({"ds_worker_config": {"mb_spec": {"max_tokens_per_mb": 64}}}) == 64
    assert (
        _job_max_tokens_per_mb(
            {"training_config": {"mb_spec": {"max_tokens_per_mb": 32}}, "ds_worker_config": {"mb_spec": {}}}
        )
        == 32
    )
    assert _prefix_sharing_flag({}) is False
    with pytest.raises(ValueError, match="must be a bool"):
        _prefix_sharing_flag({"prefix_sharing": "yes"})
    worker = _worker(_Engine())
    assert worker.call_plan_settings() == CallPlanSettings(gradient_accumulation_steps=2)
    worker._call_plan = {"max_tokens_per_mb": 64, "prefix_sharing": True, "prefix_chunk": 64, "min_shared": 3}
    assert worker.call_plan_settings() == CallPlanSettings(2, 64, True, 64, 3)


def test_server_asks_rank_zero_for_the_settings_once_per_job():
    import asyncio

    import arctic_platform.common.ray_server as ray_server
    from arctic_platform.common.call_plan import CallPlanSettings

    asked = []

    class Report:
        async def remote(self):
            asked.append(1)
            return CallPlanSettings(gradient_accumulation_steps=4, prefix_sharing=True)

    server = object.__new__(ray_server.ArcticRLRayServer)
    server.jobs = {1: {"job_type": "training"}, 2: {"job_type": "training"}}
    workers = [type("Worker", (), {"call_plan_settings": Report()})()]
    for _ in range(2):
        settings = asyncio.run(server._call_plan_settings(1, workers))
    assert settings == CallPlanSettings(gradient_accumulation_steps=4, prefix_sharing=True)
    assert asked == [1]
    assert asyncio.run(server._call_plan_settings(2, [object()])) is None
