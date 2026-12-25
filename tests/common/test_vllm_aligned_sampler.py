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

import pytest

from arctic_platform.common.vllm_aligned_sampler import COMPILATION_CONFIG
from arctic_platform.common.vllm_aligned_sampler import FORCED_TOKENS_PROCESSOR
from arctic_platform.common.vllm_aligned_sampler import SAMPLER_ENV
from arctic_platform.common.vllm_aligned_sampler import apply_vllm_aligned_sampler


def test_an_empty_config_gets_the_aligned_engine():
    config = apply_vllm_aligned_sampler({"tensor_parallel_size": 1})

    assert config["tensor_parallel_size"] == 1
    assert config["extra_env"] == SAMPLER_ENV
    assert config["enforce_eager"] is False
    assert config["enable_prefix_caching"] is False
    assert config["gdn_prefill_backend"] == "triton"
    assert config["extra_engine_kwargs"]["compilation_config"] == COMPILATION_CONFIG


def test_compatible_caller_settings_are_kept_and_the_input_is_not_mutated():
    given = {
        "enforce_eager": True,
        "extra_env": {"VLLM_BATCH_INVARIANT": "1", "OTHER": "x"},
        "extra_engine_kwargs": {"max_num_seqs": 64, "compilation_config": {"cudagraph_mode": "NONE"}},
    }
    config = apply_vllm_aligned_sampler(given)

    assert config["enforce_eager"] is True
    assert config["extra_env"]["OTHER"] == "x"
    assert config["extra_engine_kwargs"]["max_num_seqs"] == 64
    assert config["extra_engine_kwargs"]["compilation_config"] == {"cudagraph_mode": "NONE", "mode": "NONE"}
    assert given["extra_env"] == {"VLLM_BATCH_INVARIANT": "1", "OTHER": "x"}
    assert (
        "compilation_config" in given["extra_engine_kwargs"]
        and "mode" not in given["extra_engine_kwargs"]["compilation_config"]
    )


def test_the_rescoring_processor_joins_the_callers_logits_processors_once():
    config = apply_vllm_aligned_sampler({"extra_engine_kwargs": {"logits_processors": ["pkg.mod:Mine"]}})
    again = apply_vllm_aligned_sampler(config)

    assert config["extra_engine_kwargs"]["logits_processors"] == ["pkg.mod:Mine", FORCED_TOKENS_PROCESSOR]
    assert again["extra_engine_kwargs"]["logits_processors"] == ["pkg.mod:Mine", FORCED_TOKENS_PROCESSOR]


def test_a_prefill_chunk_alignment_that_is_a_multiple_of_ours_is_kept():
    config = apply_vllm_aligned_sampler({"extra_env": {"ARCTIC_PREFILL_CHUNK_ALIGN": "2048"}})

    assert config["extra_env"]["ARCTIC_PREFILL_CHUNK_ALIGN"] == "2048"


@pytest.mark.parametrize(
    "given, field",
    [
        ({"extra_env": {"VLLM_BATCH_INVARIANT": "0"}}, "extra_env.VLLM_BATCH_INVARIANT"),
        ({"extra_env": {"ARCTIC_INFERENCE_ENABLED": "1"}}, "extra_env.ARCTIC_INFERENCE_ENABLED"),
        ({"enable_prefix_caching": True}, "enable_prefix_caching"),
        ({"extra_env": {"ARCTIC_MAMBA_BATCH_INVARIANT": "0"}}, "extra_env.ARCTIC_MAMBA_BATCH_INVARIANT"),
        ({"extra_env": {"ARCTIC_PREFILL_CHUNK_ALIGN": "0"}}, "extra_env.ARCTIC_PREFILL_CHUNK_ALIGN"),
        ({"extra_env": {"ARCTIC_PREFILL_CHUNK_ALIGN": "100"}}, "extra_env.ARCTIC_PREFILL_CHUNK_ALIGN"),
        ({"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}}, "speculative_config"),
        ({"gdn_prefill_backend": "flashinfer"}, "gdn_prefill_backend"),
        ({"extra_engine_kwargs": {"compilation_config": {"mode": "VLLM_COMPILE"}}}, "compilation_config.mode"),
        (
            {"extra_engine_kwargs": {"compilation_config": {"cudagraph_mode": "PIECEWISE"}}},
            "compilation_config.cudagraph_mode",
        ),
        ({"extra_engine_kwargs": {"logprobs_mode": "processed_logprobs"}}, "logprobs_mode"),
    ],
)
def test_a_setting_that_breaks_the_match_is_refused(given, field):
    with pytest.raises(ValueError, match=field):
        apply_vllm_aligned_sampler(given)
