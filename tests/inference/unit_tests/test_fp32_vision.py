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
"""ARCTIC_FP32_VISION: the sampler's Qwen3-VL vision tower in fp32, its embeddings in the loaded dtype."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer  # noqa: E402

from arctic_platform.inference.vllm import fp32_vision  # noqa: E402


def _tower(backend: str = "TRITON_ATTN") -> Qwen3_VisionTransformer:
    """A Qwen3_VisionTransformer with one bf16 weight and none of the real one's layers."""
    tower = Qwen3_VisionTransformer.__new__(Qwen3_VisionTransformer)
    torch.nn.Module.__init__(tower)
    tower.weight = torch.nn.Parameter(torch.eye(4, dtype=torch.bfloat16) * 3)
    tower.attn_backend = SimpleNamespace(name=backend)
    return tower


@pytest.fixture
def patched(monkeypatch):
    # Undone after the test: the patch replaces Qwen3_VisionTransformer's methods for the whole process.
    for name in ("forward", "load_weights", "_orig_forward", "_orig_load_weights"):
        monkeypatch.setattr(Qwen3_VisionTransformer, name, Qwen3_VisionTransformer.__dict__.get(name), raising=False)
    patches = dict(Qwen3_VisionTransformer.__dict__.get("_arctic_patches", {}))
    monkeypatch.setattr(Qwen3_VisionTransformer, "_arctic_patches", patches, raising=False)
    monkeypatch.setattr(fp32_vision, "_PATCHED", False)
    monkeypatch.setenv("ARCTIC_FP32_VISION", "1")
    fp32_vision.ensure_fp32_vision_patch()
    seen = []

    def forward(self, x, grid_thw, **kwargs):
        seen.append((self.weight.dtype, kwargs))
        return x.to(self.weight.dtype) @ self.weight

    def load_weights(self, weights):
        return {name for name, _ in weights}

    monkeypatch.setattr(Qwen3_VisionTransformer, "_orig_forward", forward)
    monkeypatch.setattr(Qwen3_VisionTransformer, "_orig_load_weights", load_weights)
    return seen


def test_off_the_patch_is_not_installed(monkeypatch):
    monkeypatch.delenv("ARCTIC_FP32_VISION", raising=False)
    monkeypatch.setattr(fp32_vision, "_PATCHED", False)
    calls = []
    monkeypatch.setattr(fp32_vision.Qwen3VisionFp32Patch, "apply_patch", classmethod(lambda cls: calls.append(1)))
    fp32_vision.ensure_fp32_vision_patch()
    assert calls == [] and fp32_vision._PATCHED is False
    monkeypatch.setenv("ARCTIC_FP32_VISION", "1")
    fp32_vision.ensure_fp32_vision_patch()
    assert calls == [1] and fp32_vision._PATCHED is True


def test_on_the_tower_runs_in_fp32_after_load_and_returns_the_loaded_dtype(patched, monkeypatch):
    monkeypatch.setenv("ARCTIC_FP32_VISION", "1")
    tower = _tower()
    assert tower.load_weights([("weight", torch.zeros(4, 4))]) == {"weight"}
    assert tower.weight.dtype == torch.float32
    out = tower(torch.ones(2, 4, dtype=torch.uint8), [[1, 2, 2]], encoder_metadata={"k": 1})
    assert out.dtype == torch.bfloat16
    assert patched == [(torch.float32, {"encoder_metadata": {"k": 1}})]


def test_on_a_tower_loaded_another_way_is_cast_at_its_first_forward(patched, monkeypatch):
    monkeypatch.setenv("ARCTIC_FP32_VISION", "1")
    tower = _tower()
    assert tower(torch.ones(2, 4), [[1, 2, 2]]).dtype == torch.bfloat16
    assert tower.weight.dtype == torch.float32


def test_on_a_reload_that_rebuilds_bf16_parameters_is_cast_again(patched, monkeypatch):
    """The decision is on the parameters, not on a marker set by the first cast: a layerwise weight reload that
    rebuilds a bf16 parameter after the cast leaves the tower fp32 again at its next load or forward."""
    monkeypatch.setenv("ARCTIC_FP32_VISION", "1")
    tower = _tower()
    tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.weight.dtype == torch.float32
    tower.weight = torch.nn.Parameter(torch.eye(4, dtype=torch.bfloat16))  # the reload's rebuilt parameter
    assert tower(torch.ones(2, 4), [[1, 2, 2]]).dtype == torch.bfloat16  # still the loaded dtype out
    assert tower.weight.dtype == torch.float32
    assert patched[-1][0] == torch.float32
    tower.weight = torch.nn.Parameter(torch.eye(4, dtype=torch.bfloat16))
    tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.weight.dtype == torch.float32


def test_on_flash_attention_is_refused_with_the_backend_to_set(patched, monkeypatch):
    monkeypatch.setenv("ARCTIC_FP32_VISION", "1")
    tower = _tower("FLASH_ATTN")
    with pytest.raises(RuntimeError, match="its FLASH_ATTN attention does not take; set mm_encoder_attn_backend"):
        tower(torch.ones(2, 4), [[1, 2, 2]])
    assert tower.weight.dtype == torch.bfloat16


def _rotary_built_in_bf16():
    """vLLM's rotary cache as the base class builds it for a model constructed in bf16 (base.py: computed in
    fp32, stored in the construction dtype), without a vLLM config for the CustomOp."""
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase

    class FakeRotary(torch.nn.Module):
        _compute_inv_freq = RotaryEmbeddingBase._compute_inv_freq
        _compute_cos_sin_cache = RotaryEmbeddingBase._compute_cos_sin_cache

        def __init__(self):
            super().__init__()
            self.rotary_dim, self.max_position_embeddings, self.base = 8, 64, 10000.0
            self.dtype = torch.bfloat16
            self.register_buffer("cos_sin_cache", self._compute_cos_sin_cache().to(self.dtype), persistent=False)

    return FakeRotary()


def test_on_the_rotary_cache_is_recomputed_in_fp32_on_a_private_copy(patched):
    shared = _rotary_built_in_bf16()
    assert shared.cos_sin_cache.dtype == torch.bfloat16
    tower = _tower()
    tower.rotary_pos_emb = shared
    tower(torch.ones(2, 4), [[1, 2, 2]])
    rotary = tower.rotary_pos_emb
    assert rotary is not shared and rotary.cos_sin_cache.dtype == torch.float32
    # True fp32 cos/sin (what the trainer computes), not the bf16 cache widened.
    assert torch.equal(rotary.cos_sin_cache, shared._compute_cos_sin_cache())
    assert not torch.equal(rotary.cos_sin_cache, shared.cos_sin_cache.float())
    # A module that shares the get_rope instance (e.g. the language model) keeps its bf16 cache.
    assert shared.cos_sin_cache.dtype == torch.bfloat16 and shared.dtype == torch.bfloat16


def test_on_the_data_parallel_encoder_is_refused(patched, monkeypatch):
    """Under mm_encoder_tp_mode='data' (tower tp_size 1 in a TP group of 2) a rank without media would gather
    placeholders typed like the fp32 weights with the bf16 embeddings of a rank with media."""
    from vllm.model_executor.models import vision

    tower = _tower()
    tower.tp_size = 1
    monkeypatch.setattr(fp32_vision, "_tensor_parallel_world_size", lambda: 2)
    with pytest.raises(RuntimeError, match="data-parallel vision encoder .mm_encoder_tp_mode='data'"):
        tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.weight.dtype == torch.bfloat16
    # What the refusal prevents: vLLM types the empty rank's placeholder by the tower's dtype attribute.
    assert "embed_dtype" in vision.run_dp_sharded_mrope_vision_model.__code__.co_varnames


def test_on_tensor_parallel_towers_are_not_refused(patched, monkeypatch):
    tower = _tower()
    tower.tp_size = 2
    monkeypatch.setattr(fp32_vision, "_tensor_parallel_world_size", lambda: 2)
    tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.weight.dtype == torch.float32


class _FakeFp8Method:
    """Stands in for a quantized linear's method (vLLM's Fp8LinearMethod and the like)."""


def test_on_a_vision_linear_with_a_quantization_method_is_refused_before_any_cast(patched):
    tower = _tower()
    linear = torch.nn.Linear(4, 4).to(torch.bfloat16)
    linear.quant_method = _FakeFp8Method()
    tower.proj = linear
    with pytest.raises(RuntimeError, match="quantized vision tower in fp32: proj uses _FakeFp8Method"):
        tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.weight.dtype == torch.bfloat16 and linear.weight.dtype == torch.bfloat16


def test_on_a_float8_vision_parameter_is_refused_before_any_cast(patched):
    tower = _tower()
    tower.scaled = torch.nn.Parameter(torch.zeros(4, 4).to(torch.float8_e4m3fn), requires_grad=False)
    with pytest.raises(RuntimeError, match="scaled is torch.float8_e4m3fn, not bf16, fp16 or fp32"):
        tower(torch.ones(2, 4), [[1, 2, 2]])
    assert tower.scaled.dtype == torch.float8_e4m3fn and tower.weight.dtype == torch.bfloat16


def test_on_an_unquantized_linear_method_is_not_refused(patched):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    tower = _tower()
    tower.proj = torch.nn.Linear(4, 4).to(torch.bfloat16)
    tower.proj.quant_method = UnquantizedLinearMethod()
    tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.proj.weight.dtype == torch.float32


def test_on_encoder_cuda_graphs_are_refused(patched, monkeypatch):
    """Their pixel capture buffer is in the runner's dtype (bf16), so the captured tower would not see fp32 pixels."""
    config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mm_encoder=True))
    monkeypatch.setattr(fp32_vision, "get_current_vllm_config_or_none", lambda: config)
    tower = _tower()
    with pytest.raises(RuntimeError, match="encoder CUDA graphs .cudagraph_mm_encoder=True"):
        tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.weight.dtype == torch.bfloat16
    config.compilation_config.cudagraph_mm_encoder = False
    tower.load_weights([("weight", torch.zeros(4, 4))])
    assert tower.weight.dtype == torch.float32


@pytest.mark.parametrize(
    "backend, precision, warned",
    [("TORCH_SDPA", "highest", None), ("TRITON_ATTN", "highest", "TRITON_ATTN"), ("TORCH_SDPA", "high", "=high")],
)
def test_on_a_tower_that_is_not_true_fp32_warns_once(patched, monkeypatch, backend, precision, warned):
    monkeypatch.setattr(fp32_vision, "_WARNED_NOT_TRUE_FP32", False)
    monkeypatch.setattr(fp32_vision.envs, "VLLM_FLOAT32_MATMUL_PRECISION", precision, raising=False)
    warnings = []
    monkeypatch.setattr(fp32_vision.logger, "warning", lambda message, *args: warnings.append(message % args))
    for _ in range(2):
        _tower(backend).load_weights([("weight", torch.zeros(4, 4))])
    if warned is None:
        assert warnings == []
    else:
        assert len(warnings) == 1 and warned in warnings[0] and "not true fp32" in warnings[0]
    expected_attention = "tf32" if backend == "TRITON_ATTN" else "fp32"
    assert fp32_vision.sampler_matmul_precision(backend) == {
        "float32_matmul_precision": precision,
        "attention": expected_attention,
    }
