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

"""Dense training options become one Hugging Face ModelSpec."""

from __future__ import annotations

import pytest

from arctic_platform.common.model_settings import ModelSettings
from arctic_platform.model.dense_spec import dense_model_spec
from arctic_platform.model.dense_spec import ds_worker_zorro_train
from arctic_platform.model.dense_spec import settings_dense_model_spec


def _training_options():
    return {
        "activation_checkpointing": 2,
        "ac_config": {"offload_config": {"enabled": True, "keep_last_n": 3, "use_streams": False}},
        "compile": {"fullgraph": False},
        "fp32_lm_head": True,
        "fused_lm_head_token_chunk_size": 128,
        "fused_lm_head_vocab_chunk_size": 4096,
        "tiled_mlp_token_chunk_size": 64,
        "peft_config": {"peft_type": "Lora", "r": 8, "target_modules": ["q_proj"]},
    }


def _settings_spec(settings, **kwargs):
    return settings_dense_model_spec(
        ModelSettings.model_validate(settings),
        model_path="Qwen/Qwen3-8B",
        dtype="bfloat16",
        sequence_parallel=1,
        **kwargs,
    )


def test_model_settings_translate_like_dense_training_options():
    shared = _training_options()
    settings = {**shared, "attn_implementation": "flash_attention_3", "use_liger": True, "fp32_parity": True}
    settings["fp32_residual"] = True

    dense = dense_model_spec(
        model_path="Qwen/Qwen3-8B",
        dtype="bfloat16",
        attn_implementation="flash_attention_3",
        sequence_parallel=1,
        liger=True,
        training_options=shared,
        loader_options={"fp32_parity": True, "fp32_residual": True},
    )

    assert _settings_spec(settings) == dense


def test_model_settings_default_gradient_checkpointing_on():
    spec = _settings_spec({"attn_implementation": "sdpa"})

    assert spec.patches.gradient_checkpointing is True
    assert spec.patches.liger is False
    assert spec.patches.lm_head is None
    assert spec.patches.zorro_train is None
    assert spec.loader_options == {"fp32_parity": True, "fp32_residual": False}
    assert spec.debug == {}
    assert spec.text_config_overrides == {}


def test_model_options_reach_the_dense_spec_through_their_fields():
    spec = _settings_spec(
        {
            "attn_implementation": "sdpa",
            "model_options": {"liger": True, "lm_head": {"fp32": True}, "numerics": {"fp32_parity": False}},
            "text_config_overrides": {"rope_theta": 1.0},
        }
    )

    assert spec.patches.liger is True
    assert spec.patches.lm_head.fp32 is True
    assert spec.patches.lm_head.vocab_chunk_size == 8192
    assert spec.loader_options == {"fp32_parity": False, "fp32_residual": False}
    assert spec.text_config_overrides == {"rope_theta": 1.0}


def test_freeze_router_option_reaches_dense_spec():
    spec = _settings_spec({"model_options": {"moe": {"freeze_router": True}}})
    assert spec.patches.freeze_moe_router is True


def test_attn_impl_overrides_attn_implementation():
    assert _settings_spec({"attn_implementation": "sdpa", "attn_impl": "eager"}).attn_implementation == "eager"


def test_zorro_train_and_debug_reach_the_spec():
    zorro_train = ds_worker_zorro_train(
        {"zorro_train_enable": True, "rollout_n": 4, "use_unpad": True, "unrelated": "ignored"}, "flash_attention_2"
    )
    spec = _settings_spec(
        {"attn_implementation": "flash_attention_2"}, zorro_train=zorro_train, debug={"gpu_mem_preallocate_gib": 2}
    )

    assert spec.patches.zorro_train.rollout_n == 4
    assert spec.patches.zorro_train.use_unpad is True
    assert spec.debug == {"gpu_mem_preallocate_gib": 2}


def test_zorro_train_is_off_unless_enabled():
    assert ds_worker_zorro_train({"rollout_n": 4}, "sdpa") is None


def test_zorro_train_rejects_sdpa():
    with pytest.raises(ValueError, match="ZoRRo Train does not support attn_implementation='sdpa'"):
        ds_worker_zorro_train({"zorro_train_enable": True}, "sdpa")


def test_zorro_train_accepts_eager():
    spec = _settings_spec(
        {"attn_implementation": "eager"}, zorro_train=ds_worker_zorro_train({"zorro_train_enable": True}, "eager")
    )

    assert spec.attn_implementation == "eager"
    assert spec.patches.zorro_train is not None
