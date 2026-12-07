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
"""SkyRL config values the Cortex shim has to honor, without a live job."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest

from arctic_platform.integrations._cortex_dispatch import _to_unified_config
from arctic_platform.integrations._cortex_dispatch import _warn_when_sharing_without_a_call_budget
from arctic_platform.integrations._cortex_dispatch import legacy_max_seq_len
from arctic_platform.integrations._cortex_dispatch import placement_timeout
from arctic_platform.rl.config import ArcticRLClientConfig


def test_missing_length_keeps_the_default():
    assert legacy_max_seq_len(SimpleNamespace(vllm_config={}, training_config={})) is None


def test_vllm_length_wins_over_the_training_fallback():
    legacy = SimpleNamespace(vllm_config=dict(max_model_len=40960), training_config=dict(max_length=8192))
    assert legacy_max_seq_len(legacy) == 40960


def test_a_shorter_length_is_forwarded():
    # SkyRL writes max_model_len = prompt + response for every recipe. GSM8K is 1536.
    legacy = SimpleNamespace(vllm_config=dict(max_model_len=1536), training_config=dict(max_length=1536))
    assert legacy_max_seq_len(legacy) == 1536


def test_unified_config_carries_a_longer_sequence_length(monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://example.invalid")
    legacy = ArcticRLClientConfig(model_name="Qwen/Qwen3.5-4B", training_gpus=1, vllm_config=dict(max_model_len=40960))
    assert _to_unified_config(legacy).max_seq_len == 40960


def test_unified_config_without_a_length_stays_at_8192(monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://example.invalid")
    legacy = ArcticRLClientConfig(model_name="Qwen/Qwen3-0.6B", training_gpus=1)
    assert _to_unified_config(legacy).max_seq_len == 8192


def test_unified_config_carries_a_shorter_vllm_length(monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://example.invalid")
    legacy = ArcticRLClientConfig(model_name="Qwen/Qwen3-0.6B", training_gpus=1, vllm_config=dict(max_model_len=1536))
    assert _to_unified_config(legacy).max_seq_len == 1536


def test_skyrl_can_read_comm_protocol():
    # SkyRL passes comm_protocol="ray" and its entrypoint reads it back.
    legacy = ArcticRLClientConfig(model_name="Qwen/Qwen3-0.6B", training_gpus=1, comm_protocol="ray")
    assert legacy.comm_protocol == "ray"
    assert "comm_protocol" not in legacy.model_dump()


def test_placement_timeout_grows_only_past_the_client_default():
    assert placement_timeout(600.0, None) == 600.0
    assert placement_timeout(600.0, 300.0) == 600.0
    assert placement_timeout(600.0, 14400.0) == 14400.0


def _training_sub_job(legacy):
    (job,) = _to_unified_config(legacy).to_cortex()
    return job["training_config"]


def test_the_skyrl_call_token_budget_reaches_the_cortex_training_job(monkeypatch):
    # trainer.arctic_rl.max_tokens_per_mb is a legacy training_config key; without it Cortex plans against its default.
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://example.invalid")
    legacy = ArcticRLClientConfig(
        model_name="Qwen/Qwen3-0.6B", training_gpus=1, training_config={"mb_spec": {"max_tokens_per_mb": 40960}}
    )
    assert _training_sub_job(legacy)["mb_spec"] == {"max_tokens_per_mb": 40960}


def test_a_worker_config_budget_wins_over_the_legacy_training_config_one(monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://example.invalid")
    legacy = ArcticRLClientConfig(
        model_name="Qwen/Qwen3-0.6B",
        training_gpus=1,
        training_config={"mb_spec": {"max_tokens_per_mb": 1}},
        ds_worker_config={"mb_spec": {"max_tokens_per_mb": 2}},
    )
    assert _training_sub_job(legacy)["mb_spec"] == {"max_tokens_per_mb": 2}


def test_no_budget_sends_no_mb_spec(monkeypatch):
    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://example.invalid")
    legacy = ArcticRLClientConfig(model_name="Qwen/Qwen3-0.6B", training_gpus=1)
    assert "mb_spec" not in _training_sub_job(legacy)


@pytest.mark.parametrize(
    "worker, warns",
    [
        ({"prefix_sharing": True}, True),
        ({"prefix_sharing": True, "mb_spec": {"max_tokens_per_mb": 40960}}, False),
        ({}, False),
    ],
)
def test_a_sharing_job_without_a_call_budget_is_warned(worker, warns):
    unified = SimpleNamespace(training=SimpleNamespace(ds_worker_config=worker or None))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_when_sharing_without_a_call_budget(unified)
    assert any("max_tokens_per_mb" in str(w.message) for w in caught) is warns


def test_the_shim_warns_when_it_is_built_for_a_sharing_job_without_a_call_budget(monkeypatch):
    import arctic_platform.client as client_module
    from arctic_platform.integrations._cortex_dispatch import _CortexClientShim

    monkeypatch.setenv("ARCTIC_CORTEX_BASE_URL", "http://example.invalid")
    monkeypatch.setattr(client_module, "AsyncArcticRLClient", lambda config, wait=True: SimpleNamespace())
    legacy = ArcticRLClientConfig(
        model_name="Qwen/Qwen3-0.6B", training_gpus=1, ds_worker_config={"prefix_sharing": True}
    )
    with pytest.warns(UserWarning, match="max_tokens_per_mb"):
        _CortexClientShim(legacy)
    legacy = legacy.model_copy(update={"training_config": {"mb_spec": {"max_tokens_per_mb": 8192}}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _CortexClientShim(legacy)
