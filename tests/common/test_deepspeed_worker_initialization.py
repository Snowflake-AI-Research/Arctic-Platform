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


@pytest.mark.parametrize("media_job", [False, True])
def test_expert_parallel_worker_builds_the_moe_spec_and_splits_expert_groups(monkeypatch, tmp_path, media_job):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod
    from arctic_platform.model.parallel import groups

    ep, sp, mpu = object(), object(), object()
    monkeypatch.setattr(
        mod.dist, "all_gather_object", lambda output, host: output.__setitem__(slice(None), [host] * 8)
    )
    monkeypatch.setattr(groups, "expert_parallel_group", lambda size: ep)

    def setup(sp_size, ep_size, **kwargs):
        assert ep_size == 8
        assert kwargs["world_size"] == 8
        return groups.SPGroups(mpu if sp_size > 1 else None, sp if sp_size > 1 else None, sp_size, 0)

    monkeypatch.setattr(groups, "setup_parallel_groups", setup)

    model_path = tmp_path / "glm5_next"
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps({"model_type": "glm5_next"}))
    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank, worker.world_size, worker.master_port = 0, 8, 12345
    model = torch.nn.Identity()
    model.config = SimpleNamespace(model_type="cosmos3_omni")
    observed = {}
    monkeypatch.setattr(mod.deepspeed, "init_distributed", lambda: None)
    monkeypatch.setattr(mod, "pr0", lambda *args: None)
    monkeypatch.setattr(worker, "ds_training_config", lambda *args: {"train_micro_batch_size_per_gpu": 1})

    def build(spec, *, parallel_groups):
        # Spec validation imports kernels that query the real device, so fake it only afterwards.
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda gpu: SimpleNamespace(uuid="test"))
        observed["spec"] = spec
        assert parallel_groups == {"ep_group": ep, "sp_group": None}
        return SimpleNamespace(model=model)

    def initialize(model, ds_config, **kwargs):
        observed["ds_config"] = ds_config
        observed["engine"] = kwargs
        return SimpleNamespace(local_rank=0, global_steps=0), None, None

    monkeypatch.setattr(mod, "build_model", build)
    monkeypatch.setattr(mod, "initialize_training_engine", initialize)
    monkeypatch.setattr(mod, "get_accelerator", lambda: SimpleNamespace(device_name=lambda rank: "cuda:0"))

    assert worker.initialize(
        "localhost",
        {
            "model_name": str(model_path),
            "job_type": "train",
            "ds_worker_config": {
                "model_provider": "prime_rl",
                "attn_implementation": "sparse_mla",
                "ep_size": 8,
                "sp_size": 1,
                **({"media_job": True} if media_job else {}),
            },
        },
    )

    assert observed["spec"].loader == "glm5_next"
    assert observed["spec"].parallelism.expert_parallel == 8
    assert observed["spec"].parallelism.sequence_parallel == 1
    assert observed["engine"]["ep_size"] == 8
    assert observed["engine"]["mpu"] is None
    assert observed["engine"]["media_job"] is media_job
    assert worker._text_only_media_guard is not media_job
    assert observed["ds_config"]["train_batch_size"] == 8
    assert worker._expert_parallel


def _checkpoint_worker(monkeypatch, *, expert_parallel):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod
    from arctic_platform.common.utils import expert_parallel_checkpoint as epc
    from arctic_platform.common.utils import universal_checkpoint as uc

    calls = []

    def record(name, result=None):
        def call(engine, path, **kwargs):
            assert engine is worker.engine
            calls.append((name, path, *([kwargs] if kwargs else [])))
            return result

        return call

    engine = SimpleNamespace(global_steps=7, module=torch.nn.Linear(1, 1), zero_optimization_stage=lambda: 2)
    engine.save_checkpoint = lambda path, **kwargs: record("deepspeed save")(engine, path, **kwargs)
    monkeypatch.setattr(epc, "save_expert_parallel_checkpoint", record("expert-parallel save"))
    monkeypatch.setattr(epc, "load_deepspeed_checkpoint", record("load", ("/ckpt", {})))
    monkeypatch.setattr(uc, "load_checkpoint_with_dp_resize", record("resize load", ("/ckpt/universal", {})))
    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.engine, worker._expert_parallel = engine, expert_parallel
    return worker, calls


@pytest.mark.parametrize("expert_parallel", [False, True])
def test_worker_saves_expert_parallel_checkpoints_in_the_resizable_format(monkeypatch, expert_parallel):
    worker, calls = _checkpoint_worker(monkeypatch, expert_parallel=expert_parallel)
    assert worker.save_checkpoint("/ckpt") == {"path": "/ckpt", "hf_path": None, "global_step": 7}
    name = "expert-parallel save" if expert_parallel else "deepspeed save"
    assert calls == [(name, "/ckpt", {"exclude_frozen_parameters": False})]


def test_worker_loads_through_the_resize_path_only_when_asked(monkeypatch):
    worker, calls = _checkpoint_worker(monkeypatch, expert_parallel=True)
    assert worker.load_checkpoint("/ckpt") == 7
    assert worker.load_checkpoint("/ckpt", universal_checkpoint_resize=True) == 7
    assert worker.load_checkpoint("/ckpt", universal_checkpoint_resize=True, merge_workers=4) == 7
    assert calls == [
        ("load", "/ckpt", {"custom_load_fn": None}),
        ("resize load", "/ckpt", {"extract_workers": None, "merge_workers": None}),
        ("resize load", "/ckpt", {"extract_workers": None, "merge_workers": 4}),
    ]


class _Tower(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states


class _MediaModel(torch.nn.Module):
    """Holds a DummyVisionForwardMixin module, and another module with a ``media_job`` attribute of its own."""

    def __init__(self):
        from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin

        super().__init__()
        self.vlm = type("VLM", (DummyVisionForwardMixin, torch.nn.Module), {})()
        self.vlm.visual = _Tower()
        self.other = torch.nn.Linear(1, 1)
        self.other.media_job = "not a mixin"


@pytest.mark.parametrize("media_job", [False, True])
def test_initialize_training_engine_sets_the_jobs_media_flag(monkeypatch, media_job):
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_engine

    model = _MediaModel()
    model.vlm.media_job = not media_job
    monkeypatch.setattr(deepspeed_engine, "preserve_fp8_params_through_ds_cast", lambda model: (0, 0))
    monkeypatch.setattr(
        "deepspeed.initialize", lambda model, **kwargs: (SimpleNamespace(module=model), None, None, None)
    )

    deepspeed_engine.initialize_training_engine(
        model, {}, optimizer=None, ep_size=1, mpu=None, model_path="vlm", rank=0, media_job=media_job
    )

    assert model.vlm.media_job is media_job
    assert model.other.media_job == "not a mixin"


def test_set_media_job_finds_the_media_modules_once(monkeypatch):
    from arctic_platform.model.implementations.moe.vlm import set_media_job

    model = _MediaModel()
    walks = []
    modules = model.modules
    monkeypatch.setattr(model, "modules", lambda: walks.append(None) or modules())

    for media_job in (True, False, True):
        set_media_job(SimpleNamespace(module=model), media_job)
        assert model.vlm.media_job is media_job

    assert len(walks) == 1
    assert model.other.media_job == "not a mixin"


def test_forward_only_worker_skips_training_engine_initialization(monkeypatch):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod

    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank, worker.world_size, worker.master_port = 0, 1, 12345
    model = torch.nn.Identity()
    spec = SimpleNamespace(parallelism=SimpleNamespace(expert_parallel=1, sequence_parallel=1))
    calls = []
    monkeypatch.setattr(mod.deepspeed, "init_distributed", lambda: None)
    monkeypatch.setattr(mod, "pr0", lambda *args: None)
    monkeypatch.setattr(mod, "ds_worker_dense_model_spec", lambda *args, **kwargs: spec)
    monkeypatch.setattr(mod, "build_model", lambda selected: SimpleNamespace(model=model))
    monkeypatch.setattr(
        mod, "initialize_training_engine", lambda *args, **kwargs: pytest.fail("unexpected training engine")
    )

    def initialize(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(local_rank=0, global_steps=0), None, None, None

    monkeypatch.setattr(mod.deepspeed, "initialize", initialize)
    monkeypatch.setattr(mod, "get_accelerator", lambda: SimpleNamespace(device_name=lambda rank: "cpu"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda gpu: SimpleNamespace(uuid="test"))

    assert worker.initialize(
        "localhost",
        {"model_name": "unused", "job_type": "log_prob", "ds_worker_config": {"attn_implementation": "sdpa"}},
    )
    assert len(calls) == 1
    assert calls[0]["model"] is model
    assert set(calls[0]) == {"model", "config"}
    assert "optimizer" not in calls[0]["config"]


@pytest.mark.parametrize(
    "model_type, config, registers",
    [
        ("qwen3", {"attn_implementation": "flash_attention_2"}, True),
        ("qwen3", {"attn_implementation": "flash_attention_3"}, True),
        ("qwen3", {"attn_implementation": "sdpa"}, False),
        ("qwen3", {"attn_implementation": "flash_attention_2", "model_provider": "liger"}, False),
        ("qwen3", {"attn_implementation": "flash_attention_2", "use_liger": True}, False),
        ("qwen3", {"attn_implementation": "flash_attention_2", "zorro_train_enable": True}, False),
        ("qwen3_5", {"attn_implementation": "flash_attention_2"}, False),
    ],
)
def test_sp_registers_ulysses_only_for_the_jobs_that_run_planned_calls(
    monkeypatch, tmp_path, model_type, config, registers
):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod
    from arctic_platform.model.dense_spec import ds_worker_dense_model_spec
    from arctic_platform.model.parallel import groups

    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type, "num_attention_heads": 8}))
    spec = ds_worker_dense_model_spec(str(tmp_path), config, dtype="bfloat16", sequence_parallel=2)
    registered = []
    monkeypatch.setattr(groups, "register_hf_ulysses", lambda holder, **kwargs: registered.append(kwargs))
    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.sp_size, worker._expert_parallel = 2, False

    assert worker._register_planned_sequence_parallel(spec, config) is registers
    assert [call["core_attn_implementation"] for call in registered] == (
        [config["attn_implementation"]] if registers else []
    )


def test_sp_refuses_prefix_sharing_with_planned_calls(monkeypatch, tmp_path):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod
    from arctic_platform.model.dense_spec import ds_worker_dense_model_spec

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    config = {"attn_implementation": "flash_attention_2", "prefix_sharing": True}
    spec = ds_worker_dense_model_spec(str(tmp_path), config, dtype="bfloat16", sequence_parallel=2)
    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.sp_size, worker._expert_parallel = 2, False
    with pytest.raises(ValueError, match="prefix_sharing does not support sequence parallelism"):
        worker._register_planned_sequence_parallel(spec, config)


@pytest.mark.parametrize(
    "ds_worker_config, job_extra, refusal",
    [
        ({"prefix_sharing": True, "zorro_train_enable": True}, {}, "prefix_sharing replaces zorro_train_enable"),
        ({"prefix_sharing": True, "_refuse": "require_prefix_continuation"}, {}, "cannot continue"),
        ({"prefix_sharing": True, "_refuse": "require_bottom_right_causal_flash"}, {}, "cannot align"),
        ({}, {"training_config": {"mb_spec": {"max_tokens_per_mb": 4.5}}}, "max_tokens_per_mb"),
        ({"prefix_sharing": "yes"}, {}, "prefix_sharing must be a bool"),
    ],
)
def test_the_worker_refuses_a_bad_planning_setup_at_load(monkeypatch, ds_worker_config, job_extra, refusal):
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    from arctic_platform.common import deepspeed_worker as mod

    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank, worker.world_size, worker.master_port = 0, 1, 12345
    ds_worker_config = dict(ds_worker_config)
    refusing = ds_worker_config.pop("_refuse", None)

    def check(name):
        def refuse(model):
            raise ValueError(f"the model {refusal}")

        return refuse if name == refusing else lambda model: None

    spec = SimpleNamespace(parallelism=SimpleNamespace(expert_parallel=1, sequence_parallel=1))
    monkeypatch.setattr(mod.deepspeed, "init_distributed", lambda: None)
    monkeypatch.setattr(mod, "pr0", lambda *args: None)
    monkeypatch.setattr(mod, "ds_worker_dense_model_spec", lambda *args, **kwargs: spec)
    monkeypatch.setattr(mod, "build_model", lambda selected: SimpleNamespace(model=torch.nn.Identity()))
    monkeypatch.setattr(mod, "require_prefix_continuation", check("require_prefix_continuation"))
    monkeypatch.setattr(mod, "require_bottom_right_causal_flash", check("require_bottom_right_causal_flash"))
    monkeypatch.setattr(mod, "prefix_sharing_alignment", lambda model: (64, 128))
    monkeypatch.setattr(worker, "ds_training_config", lambda *args: {"train_micro_batch_size_per_gpu": 1})
    monkeypatch.setattr(mod, "initialize_training_engine", lambda *a, **k: pytest.fail("the load must fail first"))
    monkeypatch.setattr(mod, "get_accelerator", lambda: SimpleNamespace(device_name=lambda rank: "cpu"))

    with pytest.raises(ValueError, match=refusal):
        worker.initialize(
            "localhost",
            {"model_name": "unused", "job_type": "train", "ds_worker_config": ds_worker_config, **job_extra},
        )
