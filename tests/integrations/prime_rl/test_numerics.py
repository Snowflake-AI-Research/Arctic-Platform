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

"""The LM head and the recurrent-state cache of every sub-job the launcher creates: the policy's
training and sampling sub-jobs and each teacher's job, and the hardware and build every created job
asks for. Nothing reaches Cortex."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic_config.cli import ConfigFileError

from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.jobs import job_body
from arctic_platform.integrations.prime_rl.jobs import teacher_job_body

pytest.importorskip("i3_math")
pytest.importorskip("i3_logic")

needs_fp32_lm_head = pytest.mark.skipif(
    not SAMPLE_LINE, reason="the pinned prime-rl has no trainer.model.fp32_lm_head"
)


@pytest.fixture
def numerics_dict(example_dict):
    """An opd run with teachers: the MoE example with an fp32 LM head on the sample line, else a dense one."""
    if SAMPLE_LINE:
        data = example_dict("qwen3.6-35b-a3b/math-logic-mopd-router-replay.toml")
    else:
        data = example_dict("qwen3.5-4b/math-logic-i3-mopd.toml")
    data["cortex"].pop("checkpoint", None)
    return data


def _sub_jobs(config) -> dict[str, dict[str, Any]]:
    """Every created sub-job by role: ``training``, ``sampling`` and ``teacher <name>``."""
    sub_jobs = {sub["job_type"]: sub for sub in job_body(config)["sub_job_configs"]}
    for teacher in config.cortex.teachers:
        [sub_jobs[f"teacher {teacher.name}"]] = teacher_job_body(config, teacher)["sub_job_configs"]
    return sub_jobs


def _samplers(config) -> dict[str, dict[str, Any]]:
    return {role: sub["inference_config"] for role, sub in _sub_jobs(config).items() if role != "training"}


def _no_fp32_lm_head(data: dict) -> None:
    if SAMPLE_LINE:
        data["trainer"]["model"]["fp32_lm_head"] = False


@needs_fp32_lm_head
def test_the_fp32_lm_head_reaches_every_sub_job(load_config, numerics_dict):
    config = load_config(numerics_dict)
    assert config.fp32_lm_head and len(config.cortex.teachers) == 2
    training = _sub_jobs(config)["training"]["training_config"]
    assert training["model_options"] == {"lm_head": {"fp32": True}}
    assert training["prime_rl"]["fp32_lm_head"] is True and "fp32_lm_head" not in training
    for inference in _samplers(config).values():
        assert inference["model_options"] == {"lm_head": {"fp32": True}}
        assert inference["vllm_config"]["fp32_lm_head"] is True


@needs_fp32_lm_head
def test_the_default_provider_gets_the_fp32_lm_head_at_the_top_level(load_config, numerics_dict):
    numerics_dict["trainer"]["model"]["ep"] = 1
    numerics_dict["trainer"]["enable_router_replay"] = False
    numerics_dict["cortex"]["training"].update(model_provider="default", sp_size=1)
    training = _sub_jobs(load_config(numerics_dict))["training"]["training_config"]
    assert "prime_rl" not in training and "model_provider" not in training
    assert training["fp32_lm_head"] is True and training["model_options"] == {"lm_head": {"fp32": True}}


def test_without_the_fp32_lm_head_no_sub_job_asks_for_it(load_config, numerics_dict):
    _no_fp32_lm_head(numerics_dict)
    config = load_config(numerics_dict)
    assert not config.fp32_lm_head
    sub_jobs = _sub_jobs(config)
    assert "lm_head" not in sub_jobs["training"]["training_config"].get("model_options", {})
    assert not sub_jobs["training"]["training_config"].get("fp32_lm_head")
    for inference in _samplers(config).values():
        assert "model_options" not in inference and "fp32_lm_head" not in inference["vllm_config"]


def test_the_state_cache_dtype_reaches_every_sampler(load_config, numerics_dict):
    numerics_dict["cortex"]["mamba_cache_dtype"] = "float32"
    numerics_dict["cortex"]["teachers"][0].setdefault("vllm_config", {})["extra_engine_kwargs"] = {
        "enforce_eager": True
    }
    config = load_config(numerics_dict)
    samplers = _samplers(config)
    assert len(samplers) == 1 + len(config.cortex.teachers)
    for role, inference in samplers.items():
        assert inference["vllm_config"]["extra_engine_kwargs"]["mamba_cache_dtype"] == "float32", role
    first = samplers[f"teacher {config.cortex.teachers[0].name}"]
    assert first["vllm_config"]["extra_engine_kwargs"]["enforce_eager"] is True
    assert config.cortex.teachers[0].vllm_config["extra_engine_kwargs"] == {"enforce_eager": True}
    assert "mamba_cache_dtype" not in str(_sub_jobs(config)["training"])


def test_the_state_cache_follows_the_model_dtype_by_default(load_config, numerics_dict):
    numerics_dict["cortex"].pop("mamba_cache_dtype", None)
    config = load_config(numerics_dict)
    assert config.cortex.mamba_cache_dtype == "auto"
    for inference in _samplers(config).values():
        assert "extra_engine_kwargs" not in inference["vllm_config"]


def _teacher_vllm_config(data: dict) -> dict:
    return data["cortex"]["teachers"][-1].setdefault("vllm_config", {})


def _sampling_vllm_config(data: dict) -> dict:
    return data["cortex"].setdefault("sampling", {}).setdefault("vllm_config", {})


INVALID: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "sampler fp32 head without the trainer's": (
        lambda d: (_no_fp32_lm_head(d), _sampling_vllm_config(d).update(fp32_lm_head=True)),
        r"cortex.sampling vllm_config.fp32_lm_head \(True\) differs from trainer.model.fp32_lm_head \(False\)",
    ),
    "teacher fp32 head without the trainer's": (
        lambda d: (_no_fp32_lm_head(d), _teacher_vllm_config(d).update(fp32_lm_head=True)),
        r"cortex.teachers '.*' vllm_config.fp32_lm_head \(True\) differs",
    ),
    "training block fp32 head without the trainer's": (
        lambda d: (_no_fp32_lm_head(d), d["cortex"]["training"].update(extra={"fp32_lm_head": True})),
        r"cortex.training.extra.fp32_lm_head \(True\) differs",
    ),
    "state cache dtype as a sampling key": (
        lambda d: _sampling_vllm_config(d).update(mamba_cache_dtype="float32"),
        "vllm_config.mamba_cache_dtype is not a Cortex sampling key",
    ),
    "teacher state cache dtype against the run's": (
        lambda d: (
            d["cortex"].update(mamba_cache_dtype="float32"),
            _teacher_vllm_config(d).update(extra_engine_kwargs={"mamba_cache_dtype": "bfloat16"}),
        ),
        r"extra_engine_kwargs.mamba_cache_dtype \('bfloat16'\) differs from cortex.mamba_cache_dtype \('float32'\)",
    ),
    "unknown state cache dtype": (
        lambda d: d["cortex"].update(mamba_cache_dtype="fp8"),
        "mamba.cache.dtype",
    ),
}


@pytest.mark.parametrize("edit, match", INVALID.values(), ids=INVALID.keys())
def test_contradicting_numerics_are_rejected(load_config, numerics_dict, edit, match):
    edit(numerics_dict)
    with pytest.raises(ConfigFileError, match=match):
        load_config(numerics_dict)


@needs_fp32_lm_head
@pytest.mark.parametrize("where", ["sampling", "teacher", "prime_rl"])
def test_turning_the_fp32_lm_head_off_for_one_sub_job_is_rejected(load_config, numerics_dict, where):
    if where == "sampling":
        _sampling_vllm_config(numerics_dict)["fp32_lm_head"] = False
    elif where == "teacher":
        _teacher_vllm_config(numerics_dict)["fp32_lm_head"] = False
    else:
        numerics_dict["cortex"]["training"]["prime_rl"] = {"fp32_lm_head": False}
    with pytest.raises(ConfigFileError, match=r"\(False\) differs from trainer.model.fp32_lm_head \(True\)"):
        load_config(numerics_dict)


@needs_fp32_lm_head
def test_a_matching_sub_job_setting_is_accepted(load_config, numerics_dict):
    _sampling_vllm_config(numerics_dict)["fp32_lm_head"] = True
    numerics_dict["cortex"]["mamba_cache_dtype"] = "float32"
    _teacher_vllm_config(numerics_dict)["extra_engine_kwargs"] = {"mamba_cache_dtype": "float32"}
    config = load_config(numerics_dict)
    assert all(inference["model_options"] == {"lm_head": {"fp32": True}} for inference in _samplers(config).values())


def _job_bodies(config) -> list[dict[str, Any]]:
    return [job_body(config), *(teacher_job_body(config, teacher) for teacher in config.cortex.teachers)]


def test_the_hardware_and_image_reach_every_created_job(load_config, numerics_dict):
    numerics_dict["cortex"].update(hardware="B300", image_tag="build-1")
    config = load_config(numerics_dict)
    bodies = _job_bodies(config)
    assert len(bodies) == 1 + len(config.cortex.teachers)
    for body in bodies:
        assert body["hardware"] == "B300"
        assert body["debug"] == {"job": {"image_tag": "build-1"}}


def test_without_a_hardware_cortex_picks_it(load_config, numerics_dict):
    numerics_dict["cortex"].pop("hardware", None)
    assert all("hardware" not in body for body in _job_bodies(load_config(numerics_dict)))
