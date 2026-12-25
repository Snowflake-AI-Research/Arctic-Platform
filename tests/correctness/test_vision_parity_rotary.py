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

"""Rung g (rotary as vLLM, ``vision_rotary``), on CPU with vLLM's own tower and with fakes.

What only a GPU run shows: the 27B rotary row under g on the H200 (vLLM's CUDA rotation is vllm_flash_attn's fused
Triton kernel, which the trainer then runs itself), and the cos/sin cache vLLM builds on CUDA.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.correctness.diagnostics import vision_rotary as vr
from arctic_platform.testing_utils import require_vllm_module


def _sampler_tests():
    path = Path(__file__).with_name("test_vision_parity_sampler.py")
    spec = importlib.util.spec_from_file_location("_vision_parity_sampler_tests_rotary", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = _sampler_tests()
IMAGES = [(64, 64), (96, 64)]


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def test_the_trainer_tower_carries_the_training_fp32_inv_freq_in_every_dtype():
    """The probe builds the trainer ``.to(bf16).to(dtype)``, which would round the non-persistent inv_freq buffer;
    it then recomputes it in fp32 as Arctic's training loaders leave it (``vision_rotary.init_trainer_rotary_fp32``),
    so it equals vLLM's fp32 inv_freq. Measured here on the tiny tower (head_dim 72, as the 27B's)."""
    config = vp.tiny_config()
    for dtype in (torch.bfloat16, torch.float32):
        visual = vp.build_trainer_tower(config, dtype, "cpu")
        record = vr.inv_freq_record(visual)
        assert record["bf16_rounded"] is False
        assert record["trainer_buffer_vs_vllm"]["bits_diff"] == 0
        assert record["trainer_buffer_vs_trainer_fp32_formula"] == record["trainer_buffer_vs_vllm"]
        assert record["theta_trainer"] == record["theta_sampler"] == 10000.0


@pytest.mark.parametrize("grid", [16, 64])
def test_a_27b_like_rotary_shows_the_difference_and_vllms_table_removes_it(grid):
    """head_dim 72 (1152 / 16 heads), theta 10000: the trainer's cos (bf16 inv_freq) vs vLLM's cos is ~1e-3 or
    more, growing with the grid; with vLLM's table (rung g) it is 0 in fp32, and in bf16 only the table cast."""
    head_dim, merge = 72, 2
    spatial = head_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial))
    positions = vr.vllm_rot_pos_ids([[1, grid, grid]], merge)
    trainer_cos = (positions[..., None].float() * inv.bfloat16().float()).cos().flatten(1)
    for dtype in (torch.float32, torch.bfloat16):
        sampler_cos, _ = vr.vllm_cos_sin(vr.vllm_cos_sin_cache(head_dim, dtype, "cpu"), positions)
        assert _rel(trainer_cos, sampler_cos) > 2e-3
        g_cos, _ = vr.vllm_cos_sin(vr.vllm_cos_sin_cache(head_dim, dtype, "cpu"), positions)
        assert torch.equal(g_cos, sampler_cos)
    exact = (positions[..., None].float() * inv).cos().flatten(1)
    assert torch.equal(exact, vr.vllm_cos_sin(vr.vllm_cos_sin_cache(head_dim, torch.float32, "cpu"), positions)[0])


@require_vllm_module("vllm.model_executor.layers.rotary_embedding")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_table_and_rotation_are_vllms_own_bitwise(dtype, monkeypatch):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    ours = vr.vllm_cos_sin_cache(72, dtype, "cpu")
    vv = S._sampler_on_cpu(monkeypatch)
    with set_current_vllm_config(vv._vllm_config()):
        theirs = RotaryEmbedding(72, 36, vr.VLLM_MAX_POSITION, vr.VLLM_BASE, True, dtype).cos_sin_cache
    assert theirs.dtype == dtype and torch.equal(ours, theirs)
    x = torch.randn(10, 2, 72, generator=torch.Generator().manual_seed(0)).to(dtype)
    cos, sin = vr.vllm_cos_sin(ours, vr.vllm_rot_pos_ids([[1, 2, 5 * 2]], 2)[:10])
    assert torch.equal(vr.vllm_rotate_native(x, cos, sin), ApplyRotaryEmb.forward_static(x, cos, sin, True, False))


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
@pytest.mark.parametrize("rungs", ["a", "a,e"])
def test_rung_g_makes_the_rotary_row_vllms_on_cpu(tmp_path, monkeypatch, rungs):
    S._sampler_on_cpu(monkeypatch)
    images = S._images(tmp_path / "images", IMAGES)
    code, before = S._stage1(tmp_path, images, "--rungs", rungs, name="before.json")
    assert code == 0, before
    code, after = S._stage1(tmp_path, images, "--rungs", rungs + ",g", name="after.json")
    assert code == 0, after
    rot_before = before["stages"]["rotary"]["trainer_vs_sampler"]
    rot_after = after["stages"]["rotary"]["trainer_vs_sampler"]
    print(rungs, "rotary", rot_before, rot_after)
    print(
        rungs,
        "merger",
        before["stages"]["merger"]["trainer_vs_sampler"],
        after["stages"]["merger"]["trainer_vs_sampler"],
    )
    # With the training fp32 inv_freq the fp32 cell's rotary row is already vLLM's; the bf16 cell keeps only vLLM's
    # cast of its cos/sin table to bf16 (base.py:59-64), which g matches.
    if "e" in rungs.split(","):
        assert rot_before["rel_l2"] == 0.0
    else:
        assert rot_before["rel_l2"] > 0
    assert rot_after["rel_l2"] == 0.0 and rot_after["bits_diff_frac"] == 0.0
    record = after["config"]["rotary"]
    assert record["positions_match"] is True and record["rotation_calls"] >= record["modules"] > 0
    assert record["table_dtype"] == after["config"]["dtype_trainer"]
    assert before["config"]["rotary"] is None and before["config"]["rotary_inv_freq"]["bf16_rounded"] is False
    assert set(after["stages"]) == set(before["stages"])  # every earlier row kept
    # The fp32 reference keeps Transformers' fp32 rotary: g changes the trainer only (in bf16, its table cast).
    if "e" not in rungs.split(","):
        assert after["stages"]["rotary"]["trainer_vs_fp32"]["rel_l2"] > 0


def test_rung_g_refuses_by_name_on_cuda_without_vllms_kernel(monkeypatch):
    def missing():
        raise vr._refusal(f"rung g: vLLM's CUDA rotary is the fused kernel {vr.CUDA_KERNEL}; it cannot be imported")

    monkeypatch.setattr(vr, "CUDA_ROTARY_FACTORY", missing)
    visual = vp.build_trainer_tower(vp.tiny_config(), torch.bfloat16, "cpu")
    with pytest.raises(vp.ProbeRefusal, match="rung g: vLLM's CUDA rotary is the fused kernel"):
        vr.apply_rung_g(visual, torch.tensor([[1, 4, 4]]), torch.bfloat16, "cuda")


def test_a_refused_g_has_no_numbers_in_the_json(tmp_path, monkeypatch):
    """A refused g cell carries the refusal and no stage rows: never another cell's numbers."""

    def refuse(*_a, **_k):
        raise vr._refusal("rung g: vLLM's CUDA rotary is the fused kernel (test)")

    monkeypatch.setattr(vr, "apply_rung_g", refuse)
    images = S._images(tmp_path / "images", IMAGES)
    out = tmp_path / "g.json"
    code = vp.main(["--stage", "1", "--model", "tiny", "--images", images, "--rungs", "a,g", "--json", str(out)])
    result = json.loads(out.read_text())
    assert code != 0 or "refused" in result
    assert "rung g" in result["refused"]
    assert not result.get("stages") and not result.get("config")


def test_rung_g_with_c_runs_vllms_rotation_inside_the_pinned_attention(monkeypatch):
    from arctic_platform.correctness.diagnostics import vision_ladder as vl

    calls = []

    def kernel_factory(_backend, _head_dim):
        def kernel(q, k, v, cu_seqlens, scale):
            calls.append(1)
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
            ).transpose(1, 2)

        return kernel

    monkeypatch.setattr(vl, "KERNEL_FACTORY", kernel_factory)
    visual = vp.build_trainer_tower(vp.tiny_config(), torch.bfloat16, "cpu")
    vl.pin_attention(visual, "TORCH_SDPA")
    record = vr.apply_rung_g(visual, torch.tensor([[1, 4, 4]]), torch.bfloat16, "cpu")
    pixels = torch.randn(16, visual.config.in_channels * 2 * visual.config.patch_size**2).bfloat16()
    with torch.no_grad():
        visual(pixels, grid_thw=torch.tensor([[1, 4, 4]]))
    assert calls and record["rotation_calls"] == record["modules"] and record["positions_match"] is True
    vr.check_ran(visual)


@require_vllm_module("vllm.model_executor.models.vision")
def test_stage2_applies_rung_g_to_the_trainer_tower(tmp_path):
    images = S._images(tmp_path / "images", [(64, 64)])
    out = tmp_path / "s2.json"
    code = vp.main(["--stage", "2", "--model", "tiny", "--images", images, "--rungs", "a,g", "--json", str(out)])
    result = json.loads(out.read_text())
    assert code == 0 and "refused" not in result, result.get("refused")
    assert result["config"]["rotary"]["rotation_calls"] > 0
    assert result["cells"]["enc_trainer__lm_trainer"]["available"]
