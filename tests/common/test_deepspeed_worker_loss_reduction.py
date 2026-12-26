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

from arctic_platform.common import deepspeed_worker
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
    worker.sp_group = None
    worker.engine = engine
    worker._device = torch.device("cpu")
    worker.cpu_device = torch.device("cpu")
    return worker


class _SPAccumulationEngine(_Engine):
    def __init__(self):
        super().__init__()
        self.events = []

    def set_gradient_accumulation_boundary(self, value):
        self.events.append(("boundary", value))

    def step(self):
        self.events.append(("step",))
        super().step()


def _sp_execution_worker(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather",
        lambda output, value, **kwargs: [peer.copy_(value) for peer in output],
    )
    worker = _worker(_SPAccumulationEngine())
    worker.world_size = 4
    worker.sp_size = 2
    worker.sp_group = object()
    info = {"rank": 0, "world_size": 4, "sp_size": 2, "sp_rank": 0, "sp_ranks": [0, 2]}
    worker.get_sequence_parallel_info = lambda: dict(info)
    request = {
        "batch": [
            {
                "input_ids": torch.tensor([[1, 2, 3, 4]]),
                "attention_mask": torch.ones(1, 4, dtype=torch.long),
                "loss_mask": torch.tensor([[1, 0, 0, 0]]),
                "advantages": torch.ones(1, 4),
            },
            {
                "input_ids": torch.tensor([[5, 6, 7, 8]]),
                "attention_mask": torch.ones(1, 4, dtype=torch.long),
                "loss_mask": torch.tensor([[1, 1, 1, 0]]),
                "advantages": torch.ones(1, 4),
            },
        ],
        "meta": {"dp_size": 2},
        "processing": {"loss_fn": "grpo", "post": ["compute_logprobs"], "config": {"loss_agg_mode": "token-mean"}},
    }
    return worker, info, request


@pytest.mark.parametrize("backward", [True, False])
def test_sp_execution_worker_preserves_objective_gas_scales_boundaries_and_steps(monkeypatch, backward):
    worker, info, request = _sp_execution_worker(monkeypatch)
    guards, calls = [], []
    monkeypatch.setattr(
        deepspeed_worker, "verify_sequence_parallel_reduction", lambda engine, **kwargs: guards.append(kwargs)
    )

    def selected(engine, batch, meta, processing, device, **kwargs):
        assert engine is worker.engine
        assert meta["dp_size"] == 2
        assert kwargs["sp_info"] == info
        assert kwargs["sp_group"] is worker.sp_group
        assert kwargs["backward"] is backward
        assert kwargs["loss_object"] is not None
        calls.append(kwargs)
        engine.events.append(("model",))
        return {
            "avg_loss": float(2 * len(calls)),
            "metrics": {"token_count": float(batch["loss_mask"].sum())},
            "batch": {"logprobs": batch["input_ids"].float()},
        }

    monkeypatch.setattr(deepspeed_worker, "run_sequence_parallel_grpo", selected)
    result = worker._forward_maybe_backward(request, backward=backward)
    assert [call["loss_scale"] for call in calls] == [0.25, 0.75]
    assert calls[0]["loss_object"] is calls[1]["loss_object"]
    assert result["avg_loss"] == 3.5
    assert result["metrics"]["token_count"] == 4.0
    assert result["batch"]["logprobs"].tolist() == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    assert result["_sequence_parallel_info"] == info
    if backward:
        assert guards == [{"sp_info": info, "sp_group": worker.sp_group}] * 2
        assert worker.engine.events == [
            ("boundary", False),
            ("model",),
            ("step",),
            ("boundary", True),
            ("model",),
        ]
        assert worker.engine.steps == 1
    else:
        assert not guards
        assert worker.engine.events == [("model",), ("model",)]
        assert worker.engine.steps == 0


def test_sp_execution_worker_rejects_unselected_reducer_before_model(monkeypatch):
    worker, _, request = _sp_execution_worker(monkeypatch)

    def reject(*args, **kwargs):
        raise ValueError("unselected reducer")

    def unexpected(*args, **kwargs):
        pytest.fail("SP adapter must not run after failed reduction admission")

    monkeypatch.setattr(deepspeed_worker, "verify_sequence_parallel_reduction", reject)
    monkeypatch.setattr(deepspeed_worker, "run_sequence_parallel_grpo", unexpected)
    with pytest.raises(ValueError, match="unselected reducer"):
        worker.forward_backward(request)
    assert not worker.engine.events


def test_sp_execution_worker_rejects_membership_changed_during_execution(monkeypatch):
    worker, info, request = _sp_execution_worker(monkeypatch)
    monkeypatch.setattr(deepspeed_worker, "verify_sequence_parallel_reduction", lambda *args, **kwargs: None)

    def selected(*args, **kwargs):
        info["world_size"] = 8
        return {"avg_loss": 0.0, "batch": {}, "metrics": {}}

    monkeypatch.setattr(deepspeed_worker, "run_sequence_parallel_grpo", selected)
    with pytest.raises(RuntimeError, match="membership changed"):
        worker.forward_backward(request)


def test_sp_execution_worker_rechecks_reducer_before_publishing_result(monkeypatch):
    worker, _, request = _sp_execution_worker(monkeypatch)
    calls = []

    def verify(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise ValueError("selected reducer changed")

    def selected(*args, **kwargs):
        return {"avg_loss": 0.0, "batch": {}, "metrics": {}}

    monkeypatch.setattr(deepspeed_worker, "verify_sequence_parallel_reduction", verify)
    monkeypatch.setattr(deepspeed_worker, "run_sequence_parallel_grpo", selected)
    with pytest.raises(ValueError, match="selected reducer changed"):
        worker.forward_backward(request)
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["invalid-second-target", "peer-invalid", "unknown-field"])
def test_sp_request_preflight_rejects_every_microbatch_before_model_or_boundary(monkeypatch, fault):
    worker, _, request = _sp_execution_worker(monkeypatch)
    if fault == "invalid-second-target":
        request["batch"][1]["loss_mask"][0, -1] = 1
    elif fault == "unknown-field":
        request["batch"][1]["prompt_group_ids"] = torch.ones(1, 4)
    else:
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, **kwargs: flag.fill_(1))
    monkeypatch.setattr(
        deepspeed_worker, "run_sequence_parallel_grpo", lambda *args, **kwargs: pytest.fail("model ran")
    )
    monkeypatch.setattr(
        deepspeed_worker, "verify_sequence_parallel_reduction", lambda *args, **kwargs: pytest.fail("reducer ran")
    )
    with pytest.raises(ValueError, match="microbatch 1|another logical-DP shard"):
        worker.forward_backward(request)
    assert worker.engine.events == []
    assert worker.engine.parameter.grad is None


@pytest.mark.parametrize("fault", ["unpack", "device-transfer", "split", "gas-count", "positional", "gas-query"])
def test_sp_worker_request_preparation_errors_reach_failure_collective(monkeypatch, fault):
    worker, _, request = _sp_execution_worker(monkeypatch)
    flags = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, **kwargs: flags.append(flag.item()))

    def fail(*args, **kwargs):
        raise RuntimeError("request preparation failed")

    if fault == "unpack":
        del request["meta"]
    elif fault == "device-transfer":
        monkeypatch.setattr(worker, "_move_batch_to_device", fail)
    elif fault == "split":
        request["batch"] = request["batch"][0]
    elif fault == "gas-count":
        request["batch"].pop()
    elif fault == "positional":
        unpack = deepspeed_worker.unpack_batch

        def positional(batch):
            _, data, meta, processing = unpack(batch)
            return {"unexpected": True}, data, meta, processing

        monkeypatch.setattr(deepspeed_worker, "unpack_batch", positional)
    else:
        monkeypatch.setattr(worker.engine, "gradient_accumulation_steps", fail)

    with pytest.raises((KeyError, RuntimeError, ValueError)):
        worker.forward_backward(request)

    assert flags == [1]
    assert worker.engine.events == []
    assert worker.engine.parameter.grad is None


def test_sp_worker_malformed_request_rejects_healthy_peer_at_entry(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    bad_worker, _, bad_request = _sp_execution_worker(monkeypatch)
    peer_worker, _, peer_request = _sp_execution_worker(monkeypatch)
    del bad_request["meta"]
    flags = []
    rendezvous = Barrier(2, timeout=2)

    def reduce(flag, **kwargs):
        flags.append(flag.item())
        rendezvous.wait()
        flag.fill_(max(flags))

    def run(worker, request):
        try:
            worker.forward_backward(request)
        except Exception as error:
            return error
        pytest.fail("malformed SP request unexpectedly reached execution")

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    with ThreadPoolExecutor(max_workers=2) as executor:
        bad = executor.submit(run, bad_worker, bad_request)
        peer = executor.submit(run, peer_worker, peer_request)
        errors = [bad.result(timeout=5), peer.result(timeout=5)]

    assert sorted(flags) == [0, 1]
    assert isinstance(errors[0], RuntimeError) and "SP request" in str(errors[0])
    assert isinstance(errors[1], ValueError) and "another logical-DP shard" in str(errors[1])
    assert bad_worker.engine.events == peer_worker.engine.events == []
    assert bad_worker.engine.parameter.grad is peer_worker.engine.parameter.grad is None


def test_sp_worker_second_preflight_compares_resolved_loss_scales(monkeypatch):
    worker, _, request = _sp_execution_worker(monkeypatch)
    signatures = []
    flags = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, **kwargs: flags.append(flag.item()))
    monkeypatch.setattr(deepspeed_worker, "verify_sequence_parallel_reduction", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        deepspeed_worker, "run_sequence_parallel_grpo", lambda *args, **kwargs: pytest.fail("model ran")
    )

    def gather(output, value, **kwargs):
        signatures.append(value.clone())
        for peer in output:
            peer.copy_(value)
        if len(signatures) == 2:
            output[-1][0] ^= 1

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with pytest.raises(ValueError, match="identical token rows and loss inputs"):
        worker.forward_backward(request)
    assert len(signatures) == 2 and not torch.equal(*signatures)
    assert flags == [0, 0, 0, 1]
    assert worker.engine.events == []
    assert worker.engine.parameter.grad is None


@pytest.mark.parametrize("fault", ["runtime", "membership", "expert-parallel", "dp"])
def test_sp_preflight_collectively_rejects_runtime_and_request_errors(monkeypatch, fault):
    from arctic_platform.model.implementations.gpu.sp import utils as sp

    worker, _, request = _sp_execution_worker(monkeypatch)
    reductions = []

    def reduce(flag, **kwargs):
        reductions.append(flag.item())

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)

    def fail(*args, **kwargs):
        raise RuntimeError("local preflight runtime error")

    if fault == "runtime":
        monkeypatch.setattr(sp, "prepare_token_partition", fail)
    elif fault == "membership":
        worker.get_sequence_parallel_info = fail
    elif fault == "expert-parallel":
        worker.ep_group = object()
    else:
        request["meta"]["dp_size"] = 1
    monkeypatch.setattr(
        deepspeed_worker, "verify_sequence_parallel_reduction", lambda *args, **kwargs: pytest.fail("reducer ran")
    )
    with pytest.raises((RuntimeError, ValueError), match="preflight runtime error|ep_size=1|dp_size"):
        worker.forward_backward(request)
    assert reductions == [1]
    assert worker.engine.events == []
    assert worker.engine.parameter.grad is None


@pytest.mark.parametrize("fault", ["local-loss", "peer-loss", "reducer"])
def test_sp_loss_setup_errors_reach_failure_collective_before_boundary(monkeypatch, fault):
    from arctic_platform.rl import processors

    worker, _, request = _sp_execution_worker(monkeypatch)
    flags = []

    def reduce(flag, **kwargs):
        flags.append(flag.item())
        if fault == "peer-loss" and len(flags) == 3:
            flag.fill_(1)

    def fail(*args, **kwargs):
        raise RuntimeError("injected rank-local loss setup failure")

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(
        deepspeed_worker,
        "verify_sequence_parallel_reduction",
        fail if fault == "reducer" else lambda *args, **kwargs: None,
    )
    if fault == "local-loss":
        monkeypatch.setattr(processors, "resolve_packed_loss_reduction", fail)
    with pytest.raises((RuntimeError, ValueError), match="loss setup failure|another logical-DP shard"):
        worker.forward_backward(request)
    assert flags == [0, 0, 0 if fault == "peer-loss" else 1]
    assert worker.engine.events == []
    assert worker.engine.parameter.grad is None


def test_sp_request_rejects_different_member_rows_before_loss_or_model(monkeypatch):
    worker, _, request = _sp_execution_worker(monkeypatch)
    flags = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, **kwargs: flags.append(flag.item()))

    def gather(output, value, **kwargs):
        for peer in output:
            peer.copy_(value)
        output[-1][0] ^= 1

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with pytest.raises(ValueError, match="identical token rows"):
        worker.forward_backward(request)
    assert flags == [0, 1]
    assert worker.engine.events == []
    assert worker.engine.parameter.grad is None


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


def test_a_worker_that_fails_to_plan_its_own_request_agrees_with_its_peers_before_raising(monkeypatch):
    from arctic_platform.common import deepspeed_worker as worker_module
    from arctic_platform.rl.processors import execute as execute_module

    class Peers:
        ReduceOp = torch.distributed.ReduceOp
        reduced = []

        def is_available(self):
            return True

        def is_initialized(self):
            return True

        def get_world_size(self):
            return 2

        def all_reduce(self, tensor, op=None):
            self.reduced.append(tensor.item())

    def fail(*args, **kwargs):
        raise ValueError("cannot plan this shard")

    peers = Peers()
    monkeypatch.setattr(execute_module, "dist", peers)
    monkeypatch.setattr(worker_module, "plan_request_calls", fail)
    worker = _worker(_BoundaryEngine())
    with pytest.raises(ValueError, match="cannot plan this shard"):
        worker.forward_backward(_rows_request(3))
    # One agreement, the one the peers' pre-forward block meets, and it carries the failure.
    assert peers.reduced == [1.0]
    assert worker.engine.calls == 0


def test_the_microbatch_loop_cuts_a_dict_batch_with_the_medias_row_ownership(monkeypatch):
    class Cut(Exception):
        pass

    def spy(batch, steps):
        raise Cut(steps)

    worker = _worker(_BoundaryEngine())
    monkeypatch.setattr(worker, "_split_for_gradient_accumulation", spy)
    request = _rows_request(2, zorro_train_enable=True)
    with pytest.raises(Cut):
        worker.forward_backward(request)


def test_a_microbatch_failing_before_its_backward_leaves_the_boundary_flag_set():
    worker = _worker(_BoundaryEngine(fail_forward=True))
    with pytest.raises(RuntimeError, match="forward failed"):
        worker.forward_backward(_microbatch_list_request(_ShadowSFTLoss.name))
    assert worker.engine.boundaries == [False, True]


def _sp_failing_worker(fail_after_backward):
    worker = _worker(_SPAccumulationEngine())
    worker.sp_size = 2

    def run(batch, backward):
        worker.engine.set_gradient_accumulation_boundary(False)
        if fail_after_backward:
            worker.engine.backward(worker.engine.parameter * 2)
        raise RuntimeError("sp failed")

    worker._forward_sequence_parallel = run
    return worker


def test_a_sequence_parallel_failure_before_any_backward_restores_the_boundary_flag():
    worker = _sp_failing_worker(fail_after_backward=False)
    with pytest.raises(RuntimeError, match="sp failed"):
        worker.forward_backward({})
    assert worker.engine.events == [("boundary", False), ("boundary", True)]
    assert worker._accumulation_broken is None


def test_a_sequence_parallel_failure_after_a_backward_breaks_the_engine():
    worker = _sp_failing_worker(fail_after_backward=True)
    with pytest.raises(RuntimeError, match="sp failed"):
        worker.forward_backward({})
    assert "partial gradients" in worker._accumulation_broken
    with pytest.raises(RuntimeError, match="partial gradients"):
        worker.step()


class _FailsOnForward(_BoundaryEngine):
    def __init__(self, fail_on):
        super().__init__()
        self.fail_on = fail_on

    def __call__(self, input_ids, **kwargs):
        if self.calls == self.fail_on:
            raise RuntimeError("forward failed")
        return super().__call__(input_ids, **kwargs)


def test_a_later_microbatch_failing_before_its_backward_breaks_the_engine():
    worker = _worker(_FailsOnForward(fail_on=1))
    with pytest.raises(RuntimeError, match="forward failed"):
        worker.forward_backward(_microbatch_list_request(_ShadowSFTLoss.name))
    # The first microbatch's gradients are in the engine, so the engine is marked broken instead of being reset.
    assert worker.engine.boundaries == [False, True]
    assert "partial gradients" in worker._accumulation_broken
    with pytest.raises(RuntimeError, match="partial gradients"):
        worker.step()
    with pytest.raises(RuntimeError, match="partial gradients"):
        worker.forward_backward(_microbatch_list_request(_ShadowSFTLoss.name))


class _OneStepBoundaryEngine(_BoundaryEngine):
    def gradient_accumulation_steps(self):
        return 1


@pytest.mark.parametrize(
    "engine, request_",
    [
        # The first microbatch's own backward, inside run_pipeline.
        (lambda: _BoundaryEngine(fail_backward=True), lambda: _microbatch_list_request(_ShadowSFTLoss.name)),
        # The backward of a declared (here single-microbatch, local-mean) reduction, outside run_pipeline.
        (lambda: _OneStepBoundaryEngine(fail_backward=True), lambda: _microbatch_list_request(_ShadowSFTLoss.name, 1)),
    ],
)
def test_a_backward_failing_in_the_microbatch_loop_breaks_the_engine(engine, request_):
    worker = _worker(engine())
    with pytest.raises(RuntimeError, match="backward failed"):
        worker.forward_backward(request_())
    assert "partial gradients" in worker._accumulation_broken
    with pytest.raises(RuntimeError, match="partial gradients"):
        worker.step()
    # The watcher leaves the engine's own backward in place.
    assert "backward" not in vars(worker.engine)


def test_a_layout_the_model_cannot_enter_is_agreed_on_before_any_forward(monkeypatch):
    from arctic_platform.rl.processors import execute as execute_module

    class Peers:
        ReduceOp = torch.distributed.ReduceOp
        reduced = []

        def is_available(self):
            return True

        def is_initialized(self):
            return True

        def get_world_size(self):
            return 2

        def all_reduce(self, tensor, op=None):
            self.reduced.append(tensor.item())

    class Refuses:
        def __init__(self, *args):
            raise ValueError("this model cannot continue the shard's shared roots")

    peers = Peers()
    monkeypatch.setattr(execute_module, "dist", peers)
    monkeypatch.setattr(execute_module, "using_layout", Refuses)
    worker = _worker(_BoundaryEngine())
    with pytest.raises(ValueError, match="cannot continue"):
        worker.forward_backward(_rows_request(2))
    assert peers.reduced == [1.0]
    assert worker.engine.calls == 0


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


def _planned_sp_worker(engine, monkeypatch):
    worker = _worker(engine)
    worker.world_size, worker.sp_size, worker.sp_group = 2, 2, object()
    worker._sp_planned = True
    info = {"rank": 0, "world_size": 2, "sp_size": 2, "sp_rank": 0, "sp_ranks": [0, 1]}
    worker.get_sequence_parallel_info = lambda: dict(info)
    worker.verified = []
    monkeypatch.setattr(
        deepspeed_worker, "verify_sequence_parallel_reduction", lambda engine, **kwargs: worker.verified.append(kwargs)
    )
    return worker, info


def test_a_sequence_parallel_worker_reports_settings_only_when_it_runs_planned_calls(monkeypatch):
    from arctic_platform.common.call_plan import CallPlanSettings

    worker, _ = _planned_sp_worker(_Engine(), monkeypatch)
    assert worker.call_plan_settings() == CallPlanSettings(gradient_accumulation_steps=2)
    worker._sp_planned = False
    assert worker.call_plan_settings() is None


def test_a_planned_sequence_parallel_worker_runs_its_windows_and_names_its_group(monkeypatch):
    from arctic_platform.common.call_plan import CALL_PLAN_KEY
    from arctic_platform.common.packing import plan_calls
    from arctic_platform.rl import processors

    request = _rows_request(3)
    (request[CALL_PLAN_KEY],) = plan_calls([[2, 2, 2]], 4)
    worker, info = _planned_sp_worker(_BoundaryEngine(), monkeypatch)
    groups = []
    monkeypatch.setattr(
        processors,
        "execute_calls",
        lambda *args, **kwargs: groups.append(kwargs["sequence_group"]) or {"avg_loss": 0.0},
    )
    monkeypatch.setattr(
        worker, "_forward_sequence_parallel", lambda *args: pytest.fail("planned jobs skip the model-specific route")
    )

    response = worker.forward_backward(request)

    assert groups == [worker.sp_group]
    assert response["_sequence_parallel_info"] == info
    assert worker.verified == [{"sp_info": info, "sp_group": worker.sp_group}]
    # A forward-only request needs no gradient reduction.
    worker.verified.clear()
    worker.forward_no_grad(request)
    assert worker.verified == []


def test_a_planned_sequence_parallel_worker_refuses_a_request_without_planned_calls(monkeypatch):
    worker, _ = _planned_sp_worker(_BoundaryEngine(), monkeypatch)
    microbatches = _rows_request(1)
    microbatches["batch"] = [dict(microbatches["batch"]), dict(microbatches["batch"])]
    with pytest.raises(ValueError, match="runs planned calls only"):
        worker.forward_backward(microbatches)


def test_an_unplanned_sequence_parallel_worker_keeps_the_model_specific_route(monkeypatch):
    worker, _ = _planned_sp_worker(_BoundaryEngine(), monkeypatch)
    worker._sp_planned = False
    routed = []
    worker._forward_sequence_parallel = lambda batch, backward: routed.append(backward) or {}
    worker.forward_backward(_rows_request(1))
    assert routed == [True]


class _SharesLoss(_ShadowSFTLoss):
    """Reports each call's share of the request's loss, as a loss that divides by the request's token count does."""

    name = "_w10_shares"
    capabilities = frozenset({"normalizes_by_request_tokens"})


def _microbatch_list_request(loss_fn, microbatches=2):
    request = _rows_request(1)
    row = request["batch"]
    request["batch"] = [dict(row) for _ in range(microbatches)]
    request["processing"] = {"loss_fn": loss_fn, "config": {}}
    return request


def test_the_microbatch_loop_reports_a_share_loss_as_the_sum_of_its_microbatches():
    from arctic_platform.rl.processors.base_loss import NORMALIZES_BY_REQUEST_TOKENS

    assert _SharesLoss.capabilities == frozenset({NORMALIZES_BY_REQUEST_TOKENS})
    mean = _worker(_ScoreEngine()).forward_backward(_microbatch_list_request(_ShadowSFTLoss.name))["avg_loss"]
    total = _worker(_ScoreEngine()).forward_backward(_microbatch_list_request(_SharesLoss.name))["avg_loss"]
    assert mean != 0 and total == pytest.approx(2 * mean)


def test_a_rank_whose_peer_is_broken_refuses_the_step_and_the_microbatch_loop(monkeypatch):
    from arctic_platform.rl.processors import execute as execute_module

    class Peers:
        ReduceOp = torch.distributed.ReduceOp

        def is_available(self):
            return True

        def is_initialized(self):
            return True

        def get_world_size(self):
            return 2

        def all_reduce(self, tensor, op=None):
            tensor.fill_(1)

    monkeypatch.setattr(execute_module, "dist", Peers())
    worker = _worker(_ScoreEngine())
    assert worker._accumulation_broken is None
    with pytest.raises(RuntimeError, match="another rank refused"):
        worker.step()
    assert worker.engine.steps == 0
    with pytest.raises(RuntimeError, match="another rank refused"):
        worker.forward_backward(_microbatch_list_request(_ShadowSFTLoss.name))
