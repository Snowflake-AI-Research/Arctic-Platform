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

import importlib.util
from pathlib import Path

from arctic_platform.common.vllm_aligned_sampler import COMPILATION_CONFIG
from arctic_platform.common.vllm_aligned_sampler import SAMPLER_ENV

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_vllm_aligned.py"


def _script():
    spec = importlib.util.spec_from_file_location("check_vllm_aligned", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_check_samples_with_the_settings_a_sampling_sub_job_gets():
    env, engine = _script()._sampler_settings(2)

    assert env == SAMPLER_ENV
    assert engine["compilation_config"] == COMPILATION_CONFIG
    assert engine["tensor_parallel_size"] == 2
    assert engine["enable_prefix_caching"] is False
    assert engine["gdn_prefill_backend"] == "triton"
    # Every remaining key is a vLLM engine argument.
    assert "extra_env" not in engine and "extra_engine_kwargs" not in engine
