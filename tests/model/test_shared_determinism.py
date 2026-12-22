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
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest

from arctic_platform.model import debug
from arctic_platform.model.implementations.debug import determinism


def test_worker_env_preserves_strict_default_and_best_effort_policy():
    assert debug.determinism_worker_env({}, None) == {"CUBLAS_WORKSPACE_CONFIG": ":16:8"}
    strict = debug.determinism_worker_env({"debug": {"full_determinism": True}}, 42)
    best_effort = debug.determinism_worker_env(
        {"debug": {"full_determinism": True, "full_determinism_must_comply": False}}, 42
    )
    assert strict["FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY"] == "1"
    assert best_effort == {**strict, "FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY": "0"}
    with pytest.raises(TypeError, match="must be a bool"):
        debug.full_determinism_must_comply({"debug": {"full_determinism_must_comply": "false"}})


def test_model_loader_filters_worker_debug_options():
    options = {
        "debug": {
            "num_layers": 2,
            "full_determinism": True,
            "full_determinism_must_comply": False,
            "gradient_norms_per_param": True,
            "gradient_sample_max_numel": 64,
            "router_stats_call_stride": 2,
            "router_stats_sample_stride": 4,
            "fp32_precision": True,
            "router_tokens_per_expert": True,
        }
    }
    assert debug.without_training_debug_options(options) == {"debug": {"num_layers": 2, "full_determinism": True}}


def test_precision_override_applies_after_matmul_setting():
    import torch

    matmul = torch.backends.cuda.matmul
    previous = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_fp16_reduced_precision_reduction,
        matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )
    try:
        debug.configure_matmul_precision({"matmul_precision": "medium"})
        debug.configure_fp32_precision({"debug": {"fp32_precision": True}})
        assert torch.get_float32_matmul_precision() == "highest"
        assert not matmul.allow_bf16_reduced_precision_reduction
        assert not matmul.allow_fp16_reduced_precision_reduction
        assert not matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.set_float32_matmul_precision(previous[4])
        matmul.allow_bf16_reduced_precision_reduction = previous[0]
        matmul.allow_fp16_reduced_precision_reduction = previous[1]
        matmul.allow_tf32 = previous[2]
        torch.backends.cudnn.allow_tf32 = previous[3]


def test_precision_settings_reject_invalid_values():
    with pytest.raises(TypeError, match="must be a bool"):
        debug.fp32_precision_enabled({"debug": {"fp32_precision": "yes"}})
    with pytest.raises(ValueError, match="matmul_precision"):
        debug.configure_matmul_precision({"matmul_precision": "float32"})


def test_refused_attention_backward_fails_or_warns(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    monkeypatch.setattr(determinism, "flash_attention_deterministic_backward_refusal", lambda *_: "unsupported")
    with pytest.raises(RuntimeError, match="refuses one at head_dim=256"):
        debug.resolve_flash_attention_determinism(object(), 256, "flash_attention_3")
    with pytest.warns(RuntimeWarning, match="best-effort determinism"):
        assert not debug.resolve_flash_attention_determinism(object(), 256, "flash_attention_3", must_comply=False)


def test_best_effort_withdraws_refused_hf_kernel_request(monkeypatch):
    from transformers import AutoConfig

    flash = ModuleType("flash_attn_interface")
    flash.flash_attn_varlen_func = lambda: None
    monkeypatch.setitem(sys.modules, "flash_attn_interface", flash)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(head_dim=256))
    monkeypatch.setattr(determinism, "flash_attention_deterministic_backward_refusal", lambda *_: "unsupported")
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    debug.maybe_partial_determinism_support("unused", "flash_attention_3", {"debug": {"full_determinism": True}})
    assert debug.flash_attention_determinism_requested()
    with pytest.warns(RuntimeWarning, match="best-effort determinism"):
        debug.maybe_partial_determinism_support(
            "unused", "flash_attention_3", {"debug": {"full_determinism_must_comply": False}}
        )
    assert not debug.flash_attention_determinism_requested()


def test_qwen_attention_reads_compliance_from_environment(monkeypatch):
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeGatedAttentionConfig,
    )
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeGatedFlashAttention,
    )

    config = Qwen3_5MoeGatedAttentionConfig(
        hidden_size=16, head_dim=8, num_attention_heads=2, num_key_value_heads=2, rms_norm_eps=1e-6
    )
    monkeypatch.setitem(Qwen3_5MoeGatedFlashAttention._funcs, 3, lambda: None)
    monkeypatch.setattr(determinism, "flash_attention_deterministic_backward_refusal", lambda *_: "unsupported")
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY", raising=False)
    with pytest.raises(RuntimeError, match="refuses one at head_dim=8"):
        Qwen3_5MoeGatedFlashAttention(config)
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY", "0")
    with pytest.warns(RuntimeWarning, match="best-effort determinism"):
        attention = Qwen3_5MoeGatedFlashAttention(config)
    assert not attention._deterministic
