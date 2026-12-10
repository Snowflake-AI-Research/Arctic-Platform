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

"""Launcher config validation for opd runs, on the shipped examples."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic_config.cli import ConfigFileError

from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.jobs import teacher_job_body
from arctic_platform.integrations.prime_rl.jobs import training_sub_job

# Loading an example builds its envs' configs, which imports their tasksets.
pytestmark = pytest.mark.skipif(
    SAMPLE_LINE, reason="its examples use the pinned prime-rl's config schema; test_sample_line.py covers this one"
)

pytest.importorskip("i3_math")
pytest.importorskip("i3_logic")

OPD = "qwen3.5-4b/math-i3-opd.toml"
MOPD = "qwen3.5-4b/math-logic-i3-mopd.toml"


def test_single_teacher_example(load_config):
    config = load_config(OPD)
    assert config.loss_components == ["ref_kl"]
    [teacher] = config.cortex.teachers
    [source] = config.orchestrator.train.source
    assert source.algo.type == "opd"
    assert source.algo.teacher.base_url == teacher.base_url == "http://localhost:8001/v1"
    assert config.orchestrator.train.group_size == 1
    assert source.env.taskset.filter is None or not source.env.taskset.filter.model_fields_set
    [sub_job] = teacher_job_body(config, teacher)["sub_job_configs"]
    assert sub_job["job_type"] == "sampling"
    assert sub_job["model_name"] == "Qwen/Qwen3.8-27B"
    assert sub_job["inference_config"]["max_seq_len"] == config.orchestrator.seq_len + 1
    assert sub_job["inference_config"]["vllm_config"]["max_model_len"] == config.orchestrator.seq_len + 1
    assert "source_checkpoint_info" not in sub_job


def test_per_env_teachers_example(load_config):
    config = load_config(MOPD)
    assert config.loss_components == ["ref_kl"]
    teachers = {teacher.name: teacher for teacher in config.cortex.teachers}
    for source in config.orchestrator.train.source:
        assert source.algo.type == "opd"
        assert teachers[source.algo.teacher.name].base_url == source.algo.teacher.base_url
    [sub_job] = teacher_job_body(config, teachers["logic-teacher"])["sub_job_configs"]
    assert sub_job["source_checkpoint_info"] == {"external_stage_path": "@MY_DB.MY_SCHEMA.MY_STAGE/qwen3.8-27b-logic"}


CHECKPOINT = {"checkpoint_id": "cp_0123abcd-4567-89ef-0123-456789abcdef", "source_job_id": "TEACHER-TRAINING-JOB"}


def test_teacher_from_a_cortex_checkpoint(load_config, example_dict):
    data = example_dict(MOPD)
    logic = _teachers(data)[1]
    del logic["external_stage_path"]
    logic.update(CHECKPOINT)
    config = load_config(data)
    teacher = config.cortex.teachers[1]
    [sub_job] = teacher_job_body(config, teacher)["sub_job_configs"]
    assert sub_job["model_name"] == "Qwen/Qwen3.8-27B"
    assert sub_job["source_checkpoint_info"] == CHECKPOINT
    [sub_job] = teacher_job_body(config, config.cortex.teachers[0])["sub_job_configs"]
    assert "source_checkpoint_info" not in sub_job


def test_the_rl_example_is_unchanged(load_config):
    config = load_config("qwen3.5-4b/math-i3.toml")
    assert config.loss_components == ["rl"]
    assert config.cortex.teachers == []
    assert config.cortex.checkpoint.interval is None


def test_mixed_rl_and_opd(load_config, example_dict):
    data = example_dict(MOPD)
    logic = data["orchestrator"]["train"]["source"][1]
    del logic["algo"]
    data["cortex"]["teachers"] = data["cortex"]["teachers"][:1]
    config = load_config(data)
    assert config.loss_components == ["rl", "ref_kl"]


def test_resume_surface(load_config, example_dict):
    assert load_config(OPD).cortex.checkpoint.checkpoint_type == "resumable"
    data = example_dict(OPD)
    data["cortex"]["resume"] = {}
    resume = load_config(data).cortex.resume
    assert (resume.checkpoint, resume.job, resume.allow_weights_only) == ("latest", "new", False)
    assert load_config(OPD, "--cortex.resume.checkpoint", "120").cortex.resume.checkpoint == 120
    checkpoint_id = "cp_0123abcd-4567-89ef-0123-456789abcdef"
    assert load_config(OPD, "--cortex.resume.checkpoint", checkpoint_id).cortex.resume.checkpoint == checkpoint_id
    resume = load_config(OPD, "--cortex.job-id", "JOB", "--cortex.resume.job", "attach").cortex.resume
    assert resume.job == "attach"


def _teachers(data):
    return data["cortex"]["teachers"]


def _sources(data):
    return data["orchestrator"]["train"]["source"]


def _attach_from_checkpoint(teacher):
    del teacher["model"]
    teacher.update(CHECKPOINT, job_id="JOB")


INVALID: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "unknown teacher url": (
        lambda d: _sources(d)[0]["algo"].update(teacher={"name": "math-teacher", "base_url": "http://localhost:9/v1"}),
        "is not a Cortex teacher proxy",
    ),
    "teacher name mismatch": (
        lambda d: _sources(d)[0]["algo"]["teacher"].update(name="other"),
        "must be the name of the proxy",
    ),
    "unused teacher": (
        lambda d: _teachers(d).append({"name": "idle", "model": "Qwen/Qwen3.8-27B", "port": 8003}),
        "score no train env",
    ),
    "duplicate teacher name": (
        lambda d: _teachers(d)[1].update(name="math-teacher"),
        "names must be unique",
    ),
    "teacher on the worker port": (
        lambda d: _teachers(d)[1].update(port=8000),
        "must be unique and differ from the Cortex worker",
    ),
    "job_id and model": (
        lambda d: _teachers(d)[0].update(job_id="JOB"),
        "exactly one of job_id",
    ),
    "neither job_id nor model": (
        lambda d: _teachers(d)[0].pop("model"),
        "exactly one of job_id",
    ),
    "relative stage path": (
        lambda d: _teachers(d)[1].update(external_stage_path="MY_STAGE/weights"),
        "fully qualified stage path",
    ),
    "checkpoint and stage path": (
        lambda d: _teachers(d)[1].update(CHECKPOINT),
        "at most one of checkpoint_id and external_stage_path",
    ),
    "checkpoint without its job": (
        lambda d: _teachers(d)[0].update(checkpoint_id=CHECKPOINT["checkpoint_id"]),
        "checkpoint_id and source_job_id together",
    ),
    "checkpoint name": (
        lambda d: _teachers(d)[0].update(checkpoint_id="global_step_40", source_job_id="JOB"),
        "must be a cp_<uuid>",
    ),
    "checkpoint of an attached teacher": (
        lambda d: _attach_from_checkpoint(_teachers(d)[0]),
        "checkpoint_id needs model",
    ),
    "short teacher context": (
        lambda d: _teachers(d)[0].update(max_seq_len=d["seq_len"]),
        "must exceed the orchestrator's seq_len",
    ),
    "ckpt": (
        lambda d: d.update(ckpt={"interval": 10}),
        r"remove \[ckpt\] and \[resume\]",
    ),
    "native resume": (
        lambda d: d.update(resume={"step": 10}),
        r"remove \[ckpt\] and \[resume\]",
    ),
    "resume into a new job with job_id": (
        lambda d: d["cortex"].update(job_id="JOB", resume={"job": "new"}),
        "unset cortex.job_id, or attach",
    ),
    "resume checkpoint name": (
        lambda d: d["cortex"].update(resume={"checkpoint": "global_step_10"}),
        "a step, or a cp_<uuid> checkpoint id",
    ),
    "resume step 0": (
        lambda d: d["cortex"].update(resume={"checkpoint": 0}),
        "must be >= 1",
    ),
    "opsd": (
        lambda d: _sources(d)[1].update(algo={"type": "opsd"}),
        "runs opsd",
    ),
    "sft": (
        lambda d: _sources(d)[1].update(
            algo={"type": "sft", "sampling": {"source": {"name": "x", "base_url": "http://localhost:9000/v1"}}}
        ),
        "no ce term",
    ),
    "checkpoint interval": (
        lambda d: d["cortex"]["checkpoint"].update(interval=0),
        "greater than or equal to 1",
    ),
}


@pytest.mark.parametrize("edit, match", INVALID.values(), ids=INVALID.keys())
def test_invalid_opd_configs(load_config, example_dict, edit, match):
    data = example_dict(MOPD)
    edit(data)
    with pytest.raises(ConfigFileError, match=match):
        load_config(data)


def _moe(data, provider="arctic"):
    data["model"] = {"name": "Qwen/Qwen3.6-35B-A3B"}
    data["trainer"]["model"].update(ep=8, attn="flash_attention_3", freeze_moe_router=False)
    data["cortex"]["training"].update(model_provider=provider, num_gpus=8, sp_size=4, zero_stage=2)


@pytest.mark.parametrize("provider", ["arctic", "prime_rl"])
def test_moe_training_sub_job(load_config, example_dict, provider):
    """The MoE shape of the Cortex catalog: arctic provider, ep 8, sp 4, ZeRO-2; prime_rl is its old name."""
    data = example_dict(OPD)
    _moe(data, provider)
    config = load_config(data)
    assert config.cortex.training.model_provider == "arctic"
    training = training_sub_job(config)["training_config"]
    assert training["model_provider"] == "arctic"
    assert (training["ep_size"], training["sp_size"], training["n_gpus"], training["train_batch_size"]) == (8, 4, 8, 2)
    assert training["ds_config"]["zero_optimization"]["stage"] == 2
    assert training["attn_impl"] == training["attn_implementation"] == "flash_attention_3"
    assert "reduce_dtype" not in training["prime_rl"]
    assert training["prime_rl"]["seq_len"] == config.trainer.model.seq_len


def test_moe_mopd_example(load_config):
    """The Qwen3.6-35B-A3B example: the catalog's H200 training shape and one checkpoint teacher per env."""
    pytest.importorskip("triviaqa")
    config = load_config("qwen3.6-35b-a3b/math-logic-trivia-mopd.toml")
    training = training_sub_job(config)["training_config"]
    assert (training["model_provider"], training["n_gpus"], training["sp_size"], training["ep_size"]) == (
        "arctic",
        8,
        4,
        8,
    )
    assert training["ds_config"]["zero_optimization"]["stage"] == 2
    assert training["attn_implementation"] == "flash_attention_3"
    assert training["ac_config"] == {"mode": "full", "freq": 1}
    teachers = {teacher.name: teacher for teacher in config.cortex.teachers}
    for source in config.orchestrator.train.source:
        teacher = teachers[source.algo.teacher.name]
        [sub_job] = teacher_job_body(config, teacher)["sub_job_configs"]
        assert sub_job["source_checkpoint_info"]["checkpoint_id"] == teacher.checkpoint_id
    assert config.orchestrator.max_off_policy_steps == 4


MOE_INVALID: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "ep does not divide the gpus": (lambda d: d["trainer"]["model"].update(ep=3), "must divide cortex.training"),
    "bf16 reduce": (lambda d: d["trainer"]["model"].update(reduce_dtype="bfloat16"), "reduces gradients in fp32"),
    "zero 3": (lambda d: d["cortex"]["training"].update(zero_stage=3), "should be 1 or 2"),
    # prime-rl's RL default freezes the routers, which the Cortex build must opt into.
    "default frozen router": (
        lambda d: d["trainer"]["model"].pop("freeze_moe_router"),
        'freeze_moe_router needs a Cortex build .* "moe.freeze_router"',
    ),
}


def test_the_router_freeze_option_freezes_the_router(load_config, example_dict):
    data = example_dict(OPD)
    _moe(data)
    data["trainer"]["model"]["freeze_moe_router"] = True
    data["cortex"]["engine_options"] = ["moe.freeze_router"]
    training = training_sub_job(load_config(data))["training_config"]
    assert training["model_options"] == {"moe": {"freeze_router": True}}


@pytest.mark.parametrize("edit, match", MOE_INVALID.values(), ids=MOE_INVALID.keys())
def test_invalid_moe_configs(load_config, example_dict, edit, match):
    data = example_dict(OPD)
    _moe(data)
    edit(data)
    with pytest.raises(ConfigFileError, match=match):
        load_config(data)


def test_trust_region_conflicts_with_ipo_in_a_mixed_run(load_config, example_dict):
    data = example_dict(MOPD)
    del _sources(data)[1]["algo"]
    data["cortex"]["teachers"] = data["cortex"]["teachers"][:1]
    data["trainer"]["loss"] = {"type": "ipo"}
    data["cortex"]["training"]["ref_kl"]["trust_region"] = True
    with pytest.raises(ConfigFileError, match="use the cispo loss or drop trust_region"):
        load_config(data)
