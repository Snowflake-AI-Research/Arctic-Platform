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

"""prime-rl versions with per-sample rollout batches (``prime_rl.transport``): the MOPD example's
config mapping, the rollouts the worker reads, its weight handshake, and a dry-run launch.

Nothing reaches Cortex.
"""

from __future__ import annotations

import asyncio
import json
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic_config.cli import ConfigFileError

from arctic_platform.integrations.prime_rl import rl
from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl._prime_rl import SampleBatchReceiver
from arctic_platform.integrations.prime_rl.config import CortexWorkerConfig
from arctic_platform.integrations.prime_rl.jobs import job_body
from arctic_platform.integrations.prime_rl.jobs import teacher_job_body
from arctic_platform.integrations.prime_rl.jobs import training_sub_job
from arctic_platform.integrations.prime_rl.loss import grpo_processing

from .test_payload import opd_sample
from .test_payload import rl_sample

pytestmark = pytest.mark.skipif(not SAMPLE_LINE, reason="needs a prime-rl version with prime_rl.transport")

pytest.importorskip("i3_math")
pytest.importorskip("i3_logic")

MOPD = "qwen3.6-35b-a3b/math-logic-mopd-router-replay.toml"


def _envs(data: dict) -> list[dict]:
    return data["orchestrator"]["train"]["env"]


def test_the_mopd_example_maps_the_recipe_settings(load_config):
    config = load_config(MOPD)
    assert config.loss_components == ["ref_kl"]
    processing = grpo_processing(config.trainer.loss, components=["ref_kl"], ref_kl=config.cortex.training.ref_kl)
    assert processing["config"] == {
        "use_cispo_loss": True,
        "loss_agg_mode": "token-mean",
        "is_weight_clip_max": 1e4,
        "teacher_tau": 1.0,
        "teacher_clip": 5.0,
        "teacher_clip_negative": 5.0,
        "prob_diff_mask_max_neg": 0.2,
        "log_ratio_sq_coef": 1e-3,
    }
    training = training_sub_job(config)["training_config"]
    assert training["optimizer"] == {
        "name": "AdamW",
        "lr": 2e-6,
        "weight_decay": 0.0,
        "betas": [0.9, 0.98],
        "eps": 1e-15,
    }
    # With expert parallelism the LM-head settings go to the MoE provider's block.
    assert (training["prime_rl"]["fp32_lm_head"], training["prime_rl"]["fused_lm_head_token_chunk_size"]) == (
        True,
        32768,
    )
    assert "fp32_lm_head" not in training
    assert config.fp32_lm_head and config.cortex.mamba_cache_dtype == "float32"
    assert config.trainer.rollout_transport.type == config.orchestrator.rollout_transport.type == "filesystem"
    assert config.orchestrator.model.client.base_url == [config.cortex.base_url]

    teachers = {teacher.name: teacher for teacher in config.cortex.teachers}
    routing = {env.name: (env.algo.teacher.name, env.algo.teacher.base_url) for env in config.orchestrator.train.env}
    assert routing == {
        "math": ("teacher-math", [teachers["teacher-math"].base_url]),
        "logic": ("teacher-logic", [teachers["teacher-logic"].base_url]),
    }
    for teacher in teachers.values():
        [sub_job] = teacher_job_body(config, teacher)["sub_job_configs"]
        assert sub_job["inference_config"]["max_seq_len"] == config.orchestrator.seq_len + 1
        assert sub_job["inference_config"]["vllm_config"]["max_model_len"] == config.orchestrator.seq_len + 1


def test_without_expert_parallelism_the_lm_head_settings_are_top_level(load_config, example_dict):
    data = example_dict(MOPD)
    data["trainer"]["model"]["ep"] = 1
    training = training_sub_job(load_config(data))["training_config"]
    assert (training["fp32_lm_head"], training["fused_lm_head_token_chunk_size"]) == (True, 32768)
    assert training["prime_rl"]["fp32_lm_head"] is True


def test_the_default_adamw_eps_passes_through(load_config, example_dict):
    data = example_dict(MOPD)
    del data["trainer"]["optim"]["eps"]
    config = load_config(data)
    assert training_sub_job(config)["training_config"]["optimizer"]["eps"] == config.trainer.optim.eps


def test_the_trainer_adv_clip_is_the_teacher_clip(load_config, example_dict):
    data = example_dict(MOPD)
    data["trainer"]["ref_kl"]["adv_clip"] = 3.0
    config = load_config(data)
    assert config.cortex.training.ref_kl.adv_clip == 3.0
    config = grpo_processing(config.trainer.loss, components=["ref_kl"], ref_kl=config.cortex.training.ref_kl)[
        "config"
    ]
    assert config["teacher_clip"] == config["teacher_clip_negative"] == 3.0


def test_a_teacher_may_list_its_proxy_more_than_once(load_config, example_dict):
    data = example_dict(MOPD)
    _envs(data)[0]["algo"]["teacher"]["base_url"] = ["http://localhost:8001/v1", "http://localhost:8001/v1/"]
    assert load_config(data).cortex.teachers[0].name == "teacher-math"


def test_a_chat_template_reaches_the_worker(load_config, example_dict, tmp_path):
    template = tmp_path / "template.jinja"
    template.write_text("{{ messages }}")
    data = example_dict(MOPD)
    data["tokenizer"] = {"chat_template": str(template)}
    config = load_config(data)
    path = rl.write_worker_config(config, "JOB", tmp_path)
    worker = CortexWorkerConfig.model_validate(json.loads(path.read_text()))
    assert worker.chat_template == str(template)
    assert worker.renderer.enable_thinking is True and worker.renderer.thinking_retention == "all"
    assert worker.run_dir == Path(config.output_dir) / "run_default"
    assert worker.router_replay_horizon == config.router_replay_horizon


def test_recompute_kv_on_update_is_accepted(load_config, example_dict, tmp_path):
    """A Cortex weight sync clears the sampler's prefix cache, so in-flight generations re-prefill
    under the new weights; the worker checks that the sampler reports it."""

    def worker(config) -> CortexWorkerConfig:
        return CortexWorkerConfig.model_validate(
            json.loads(rl.write_worker_config(config, "JOB", tmp_path).read_text())
        )

    assert worker(load_config(MOPD)).recompute_kv_on_update is True
    data = example_dict(MOPD)
    data["orchestrator"]["recompute_kv_on_update"] = False
    assert worker(load_config(data)).recompute_kv_on_update is False


def test_without_the_engine_options_the_router_freeze_and_fall_mask_stay_off(load_config):
    config = load_config(MOPD)
    assert config.cortex.engine_options == [] and not config.freeze_router
    assert "moe" not in training_sub_job(config)["training_config"]["model_options"]
    processing = grpo_processing(
        config.trainer.loss,
        components=["ref_kl"],
        ref_kl=config.cortex.training.ref_kl,
        engine_options=config.cortex.engine_options,
    )["config"]
    assert processing["prob_diff_mask_max_neg"] == 0.2 and "prob_fall_mask_max" not in processing


def test_the_engine_options_freeze_the_router_and_mask_probability_falls(load_config, example_dict):
    data = example_dict(MOPD)
    data["trainer"]["model"]["freeze_moe_router"] = True
    data["cortex"]["engine_options"] = ["moe.freeze_router", "prob_fall_mask_max"]
    config = load_config(data)
    assert config.freeze_router
    assert training_sub_job(config)["training_config"]["model_options"] == {
        "moe": {"freeze_router": True},
        "lm_head": {"fp32": True},
    }
    processing = grpo_processing(
        config.trainer.loss,
        components=["ref_kl"],
        ref_kl=config.cortex.training.ref_kl,
        engine_options=config.cortex.engine_options,
    )["config"]
    assert processing["prob_fall_mask_max"] == 0.2 and "prob_diff_mask_max_neg" not in processing
    assert processing["log_ratio_sq_coef"] == 1e-3
    # The option alone freezes nothing: the model setting decides.
    data["trainer"]["model"]["freeze_moe_router"] = False
    config = load_config(data)
    assert not config.freeze_router and "moe" not in training_sub_job(config)["training_config"]["model_options"]


def _rl_env(data: dict) -> None:
    del _envs(data)[1]["algo"]
    data["cortex"]["teachers"] = data["cortex"]["teachers"][:1]


INVALID: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "custom loss on rl tokens": (_rl_env, "custom loss is an imported function Cortex cannot run"),
    "default loss": (
        lambda d: (_rl_env(d), d["trainer"].update(loss={"type": "default"})),
        "The default loss has no Cortex equivalent; use the ipo loss",
    ),
    "ipo with the trust region in a mixed run": (
        lambda d: (_rl_env(d), d["trainer"].update(loss={"type": "ipo"})),
        r"mixed rl \+ ref_kl run: drop trust_region",
    ),
    "adv_clip set twice": (
        lambda d: d["cortex"]["training"]["ref_kl"].update(adv_clip=2.0),
        r"differs from trainer.ref_kl.adv_clip \(5.0\)",
    ),
    "teacher urls of two proxies": (
        lambda d: _envs(d)[0]["algo"]["teacher"].update(
            base_url=["http://localhost:8001/v1", "http://localhost:8002/v1"]
        ),
        "every URL must be the base_url of the same proxy",
    ),
    "teacher name mismatch": (
        lambda d: _envs(d)[0]["algo"]["teacher"].update(name="teacher-logic"),
        "must be the name of the proxy",
    ),
    "short teacher context": (
        lambda d: d["cortex"]["teachers"][0].update(max_seq_len=d["orchestrator"]["seq_len"]),
        "must exceed the orchestrator's seq_len",
    ),
    "frozen moe router": (
        lambda d: d["trainer"]["model"].update(freeze_moe_router=True),
        'freeze_moe_router needs a Cortex build .* add "moe.freeze_router" to cortex.engine_options',
    ),
    "frozen attention with the router freeze": (
        lambda d: (
            d["trainer"]["model"].update(freeze_moe_router=True, freeze_attention=True),
            d["cortex"].update(engine_options=["moe.freeze_router"]),
        ),
        "cannot reproduce trainer.model.freeze_attention: set",
    ),
    "unknown engine option": (
        lambda d: d["cortex"].update(engine_options=["moe.freeze_attention"]),
        "(?s)engine-options.*'moe.freeze_router' or 'prob_fall_mask_max'",
    ),
    "frozen attention": (
        lambda d: d["trainer"]["model"].update(freeze_attention=True),
        "cannot reproduce trainer.model.freeze_attention: set",
    ),
    "kv admission": (
        lambda d: d["orchestrator"].update(kv_admission={"high": 0.65, "low": 0.55}),
        "kv_admission polls the inference server's KV-cache metrics",
    ),
    "zmq rollouts": (lambda d: d.update(rollout_transport={"type": "zmq"}), "through the filesystem transport"),
    "nccl weights": (lambda d: d.update(weight_broadcast={"type": "nccl"}), "filesystem broadcast handshake"),
    "several endpoints": (
        lambda d: d["orchestrator"].update(model={"client": {"dp_rank_count": 2}}),
        "unset dp_rank_count and router_url",
    ),
    "worker url": (
        lambda d: d["orchestrator"].update(model={"client": {"base_url": ["http://localhost:9000/v1"]}}),
        "must be the Cortex worker",
    ),
    "resume": (
        lambda d: d["cortex"].update(resume={"checkpoint": "latest"}),
        "not supported on this prime-rl version",
    ),
}


@pytest.mark.parametrize("edit, match", INVALID.values(), ids=INVALID.keys())
def test_invalid_configs(load_config, example_dict, edit, match):
    data = example_dict(MOPD)
    edit(data)
    with pytest.raises(ConfigFileError, match=match):
        load_config(data)


def test_an_rl_env_trains_with_ipo(load_config, example_dict):
    data = example_dict(MOPD)
    _rl_env(data)
    data["trainer"]["loss"] = {"type": "ipo", "kl_tau": 0.0}
    data["cortex"]["training"]["ref_kl"]["trust_region"] = False
    config = load_config(data)
    assert config.loss_components == ["rl", "ref_kl"]
    processing = grpo_processing(
        config.trainer.loss, components=config.loss_components, ref_kl=config.cortex.training.ref_kl
    )
    assert processing["config"]["prob_diff_mask_max_pos"] == config.trainer.loss.ipo_threshold
    assert processing["config"]["teacher_clip"] == 5.0


def test_the_worker_reads_the_orchestrators_rollouts(tmp_path):
    from prime_rl.transport.filesystem import FileSystemTrainingBatchSender
    from prime_rl.transport.types import TrainingBatch

    samples = [opd_sample(4, 3, seed=1), rl_sample(3, 2, advantage=0.5, seed=2)]
    sender = FileSystemTrainingBatchSender(tmp_path)
    receiver = SampleBatchReceiver(tmp_path, step=1)
    assert not receiver.can_receive()
    # The sender empties the batch it encodes.
    asyncio.run(sender.send(TrainingBatch(examples=list(samples), step=1)))
    assert receiver.can_receive()
    received = receiver.receive()
    assert [sample.token_ids for sample in received] == [sample.token_ids for sample in samples]
    assert received[0].ref_logprobs == samples[0].ref_logprobs
    assert receiver.step == 2 and not receiver.can_receive()

    asyncio.run(sender.send(TrainingBatch(examples=list(samples), step=3)))
    (tmp_path / "rollouts" / "step_3").rename(tmp_path / "rollouts" / "step_2")
    with pytest.raises(RuntimeError, match="carry step 3"):
        receiver.receive()


def test_the_worker_commits_each_policy_for_the_orchestrator(worker_module, load_config, monkeypatch, tmp_path):
    w = worker_module
    config = load_config(MOPD)
    worker = w.CortexWorker(
        CortexWorkerConfig(
            cortex=config.cortex,
            job_id="JOB",
            trainer=config.trainer,
            max_model_len=config.orchestrator.seq_len,
            renderer=config.orchestrator.renderer,
            loss_components=config.loss_components,
            run_dir=tmp_path / "run",
        )
    )
    synced: list[int] = []

    async def sync_weights() -> dict:
        synced.append(worker.last_synced_step + 1)
        return {"time/sync_weights": 0.0}

    monkeypatch.setattr(worker, "sync_weights", sync_weights)
    broadcasts = tmp_path / "run" / "broadcasts"

    async def offers() -> None:
        await worker.offer(0, sync=False)
        assert not (broadcasts / "step_0" / "STABLE").exists(), "the sampler already serves the startup policy"
        for step in (1, 2, 3):
            await worker.offer(step, sync=True)
            # The orchestrator posts /update_weights once the step is committed; the policy is already synced.
            assert (broadcasts / f"step_{step}" / "STABLE").exists()
            assert worker.last_synced_step == step

    asyncio.run(offers())
    assert synced == [1, 2, 3]
    assert sorted(path.name for path in broadcasts.iterdir()) == ["step_2", "step_3"]


@pytest.fixture
def fake_cortex(monkeypatch):
    class Jobs:
        created: list[dict] = []

        def __init__(self, *args) -> None:
            raise AssertionError("a dry run creates no Cortex client")

    monkeypatch.setattr(rl, "CortexJobs", Jobs)
    monkeypatch.setattr(rl, "snapshot_download", lambda **kwargs: None)
    monkeypatch.setattr(rl.signal, "signal", lambda *args: None)


def test_a_dry_run_writes_an_orchestrator_config_the_orchestrator_reads(load_config, fake_cortex):
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.utils.config import cli

    config = load_config(MOPD, "--dry-run")
    rl.cortex_rl(config)
    config_dir = Path(config.output_dir) / "configs"
    bodies = sorted(path.name for path in (config_dir / "teachers").glob("*_job_body.json"))
    assert bodies == ["teacher-logic_job_body.json", "teacher-math_job_body.json"]
    body = json.loads((config_dir / rl.CORTEX_JOB_BODY).read_text())
    assert body == json.loads(json.dumps(job_body(config, load_optimizer_states=True)))
    orchestrator_toml = config_dir / "orchestrator.toml"
    assert tomllib.loads(orchestrator_toml.read_text())["rollout_transport"]["type"] == "filesystem"
    orchestrator = cli(OrchestratorConfig, args=["@", str(orchestrator_toml)])
    assert orchestrator.model.client.base_url == [config.cortex.base_url]
    assert orchestrator.output_dir == Path(config.output_dir) / "run_default"
    assert [env.algo.teacher.base_url for env in orchestrator.train.env] == [
        ["http://localhost:8001/v1"],
        ["http://localhost:8002/v1"],
    ]
