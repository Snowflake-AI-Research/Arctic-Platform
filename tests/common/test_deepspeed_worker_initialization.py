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

"""The on-prem worker hands DeepSpeed a TrainingEngineSpec."""

import json
from types import SimpleNamespace

import pytest
import torch

from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
from arctic_platform.common.deepspeed_engine import build_deepspeed_config


def test_onprem_engine_adapter_translates_optimizer_and_preserves_scheduler_and_gas():
    ds_config = {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 3,
        "gradient_clipping": 0.5,
        "bf16": {"enabled": True},
        "communication_data_type": "fp32",
        "zero_optimization": {"stage": 1, "offload_optimizer": {"device": "cpu"}},
        "optimizer": {"type": "AdamW", "params": {"lr": 3e-4, "torch_adam": True}},
        "scheduler": {"type": "WarmupLR", "params": {"warmup_num_steps": 10}},
    }

    spec = TrainingEngineSpec.from_deepspeed_config(ds_config, dtype="bfloat16", world_size=4, seed=7)
    resolved = build_deepspeed_config(spec)

    assert spec.optimizer.name == "torch_adamw"
    assert spec.optimizer.lr == 3e-4
    assert spec.optimizer.fused is False
    assert resolved["train_batch_size"] == 24
    assert resolved["zero_optimization"] == ds_config["zero_optimization"]
    assert "optimizer" not in resolved
    assert resolved["scheduler"] == ds_config["scheduler"]
    assert resolved["seed"] == 7


def test_onprem_engine_adapter_keeps_the_worker_accumulation_dtype():
    ds_config = {
        "bf16": {"enabled": True},
        "communication_data_type": "fp32",
        "data_types": {"grad_accum_dtype": "fp32"},
        "optimizer": {"type": "AdamW", "params": {"lr": 1e-5}},
    }

    resolved = build_deepspeed_config(
        TrainingEngineSpec.from_deepspeed_config(ds_config, dtype="bfloat16", world_size=2)
    )

    assert resolved["data_types"] == {"grad_accum_dtype": "fp32"}


def test_expert_parallel_worker_builds_the_moe_spec_and_refuses_sequence_parallelism(monkeypatch, tmp_path):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod

    model_path = tmp_path / "glm5_next"
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps({"model_type": "glm5_next"}))
    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank, worker.world_size, worker.master_port = 0, 8, 12345
    model = torch.nn.Identity()
    observed = {}
    monkeypatch.setattr(mod.deepspeed, "init_distributed", lambda: None)
    monkeypatch.setattr(mod, "pr0", lambda *args: None)
    monkeypatch.setattr(worker, "ds_training_config", lambda *args: {"train_micro_batch_size_per_gpu": 1})

    def build(spec, parallel_groups=None):
        # Spec validation imports kernels that query the real device, so fake it only afterwards.
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda gpu: SimpleNamespace(uuid="test"))
        observed["spec"], observed["parallel_groups"] = spec, parallel_groups
        return SimpleNamespace(model=model)

    def initialize(model, ds_config, **kwargs):
        observed["ds_config"] = ds_config
        observed["engine"] = kwargs
        return SimpleNamespace(local_rank=0, global_steps=0), None, None

    monkeypatch.setattr(mod, "build_model", build)
    monkeypatch.setattr(mod, "initialize_training_engine", initialize)
    monkeypatch.setattr(mod, "get_accelerator", lambda: SimpleNamespace(device_name=lambda rank: "cuda:0"))

    ds_worker_config = {"model_provider": "prime_rl", "attn_implementation": "sparse_mla", "ep_size": 8}
    request = {"model_name": str(model_path), "job_type": "train", "ds_worker_config": ds_worker_config}
    with pytest.raises(ValueError, match="sequence parallelism with expert parallelism is not supported"):
        worker.initialize("localhost", {**request, "ds_worker_config": {**ds_worker_config, "sp_size": 8}})
    assert "spec" not in observed

    assert worker.initialize("localhost", request)

    assert observed["spec"].loader == "glm5_next"
    assert observed["spec"].parallelism.expert_parallel == 8
    assert observed["spec"].parallelism.sequence_parallel == 1
    assert observed["parallel_groups"] is None
    assert observed["engine"]["ep_size"] == 8
    assert observed["engine"]["mpu"] is None
    assert observed["ds_config"]["train_batch_size"] == 8


@pytest.mark.parametrize("liger", [{"model_provider": "liger"}, {"model_provider": "huggingface", "use_liger": True}])
def test_sp_refuses_liger_in_either_spelling(tmp_path, liger):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod
    from arctic_platform.model.dense_spec import ds_worker_dense_model_spec

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    config = {"attn_implementation": "flash_attention_2", **liger}
    spec = ds_worker_dense_model_spec(str(tmp_path), config, dtype="bfloat16", sequence_parallel=2)
    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.sp_size, worker.world_size = 2, 2
    with pytest.raises(ValueError, match="does not support model_provider='liger'|does not support use_liger"):
        worker._register_sequence_parallel(spec, config, config["model_provider"])


@pytest.mark.parametrize(
    "on, refusal",
    [("kwargs", "full logits, which vocabulary action_masks"), ("context", "under sequence parallelism")],
)
def test_sp_log_probs_refuse_action_masks_before_any_forward(on, refusal):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod

    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.sp_size, worker.sp_group, worker._device = 2, object(), "cpu"
    worker.engine = None  # any forward would fail on it
    input_ids = torch.tensor([[1, 2, 3]])
    request = {"kwargs": {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}, "context": {}}
    request[on]["action_masks"] = [{"seq_len": 3, "vocab_size": 8, "positions": [1]}]
    with pytest.raises(ValueError, match=refusal):
        worker.compute_log_probs(request)
