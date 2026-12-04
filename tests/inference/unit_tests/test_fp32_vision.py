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


def test_off_the_tower_keeps_its_dtype(patched, monkeypatch):
    monkeypatch.delenv("ARCTIC_FP32_VISION", raising=False)
    tower = _tower()
    out = tower(torch.ones(2, 4), [[1, 2, 2]])
    assert tower.weight.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert patched == [(torch.bfloat16, {})]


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


def test_on_flash_attention_is_refused_with_the_backend_to_set(patched, monkeypatch):
    monkeypatch.setenv("ARCTIC_FP32_VISION", "1")
    tower = _tower("FLASH_ATTN")
    with pytest.raises(RuntimeError, match="its FLASH_ATTN attention does not take; set mm_encoder_attn_backend"):
        tower(torch.ones(2, 4), [[1, 2, 2]])
    assert tower.weight.dtype == torch.bfloat16
