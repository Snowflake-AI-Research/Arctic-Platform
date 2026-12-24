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

"""Rung f's port of vLLM 0.35.0's ``_bilinear_pos_embed_kernel`` (``vision_pos_embed_triton``), on CPU with fakes.

A fake kernel runs the kernel body's math in torch per program id, so the launcher's grid, argument order, scales
and spatial-merge reorder are checked against vLLM's Python reference (``pos_embed_interpolate_native``).
What only a GPU run shows: that the Triton port compiles and is bitwise vLLM's own kernel
(``config.pos_embed.port_vs_vllm_bits_diff == 0``), and the CUDA ``attn_kernel_reference = "math"`` numbers.
"""

import json

import pytest
import torch

from arctic_platform.correctness.diagnostics import vision_ladder as vl
from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.correctness.diagnostics import vision_pos_embed_triton as port
from arctic_platform.testing_utils import require_vllm_module


class FakeKernel:
    """``kernel[grid](*args)`` like a Triton kernel; the body is the kernel's math (qwen3_vl.py:208-262) in torch."""

    def __init__(self, scale=1.0):
        self.launches = []
        self.scale = scale

    def __getitem__(self, grid):
        def run(embed, out, H, W, h_scale, w_scale, NUM_GRID, M_SIZE, HIDDEN_DIM, BLOCK_D):
            self.launches.append(
                {"grid": grid, "args": (H, W, h_scale, w_scale, NUM_GRID, M_SIZE, HIDDEN_DIM, BLOCK_D)}
            )
            pid = torch.arange(grid[0])
            spatial = pid % (H * W)
            blocks_w = W // M_SIZE
            block, local = spatial // (M_SIZE * M_SIZE), spatial % (M_SIZE * M_SIZE)
            row = (block // blocks_w) * M_SIZE + local // M_SIZE
            col = (block % blocks_w) * M_SIZE + local % M_SIZE
            h_frac = row.to(torch.float32) * torch.tensor(h_scale, dtype=torch.float32)
            w_frac = col.to(torch.float32) * torch.tensor(w_scale, dtype=torch.float32)
            hf, wf = torch.floor(h_frac).long(), torch.floor(w_frac).long()
            hc, wc = torch.clamp(hf + 1, max=NUM_GRID - 1), torch.clamp(wf + 1, max=NUM_GRID - 1)
            dh, dw = h_frac - hf.float(), w_frac - wf.float()
            w11 = dh * dw
            w10, w01 = dh - w11, dw - w11
            w00 = 1.0 - dh - w01
            flat = embed.reshape(-1, HIDDEN_DIM)
            taps = [
                flat[hf * NUM_GRID + wf],
                flat[hf * NUM_GRID + wc],
                flat[hc * NUM_GRID + wf],
                flat[hc * NUM_GRID + wc],
            ]
            ws = [x.to(out.dtype)[:, None] for x in (w00, w01, w10, w11)]
            val = ws[0] * taps[0] + ws[1] * taps[1] + ws[2] * taps[2] + ws[3] * taps[3]
            out.copy_((val * self.scale).to(out.dtype))

        return run


def test_next_power_of_2_is_tritons():
    assert [port.next_power_of_2(n) for n in (1, 2, 3, 32, 33, 1152, 2048)] == [1, 2, 4, 32, 64, 2048, 2048]


def test_launch_plan_is_vllms_grid_block_and_scales():
    table = torch.randn(48 * 48, 40, dtype=torch.bfloat16)
    out, grid, args = port.launch_plan(table, 2, 8, 12, 48, 2, torch.bfloat16)
    assert grid == (2 * 8 * 12,)
    assert out.shape == (192, 40) and out.dtype == torch.bfloat16 and out.device == table.device
    assert args[0] is table and args[1] is out
    assert args[2:] == (8, 12, 47.0 / 7.0, 47.0 / 11.0, 48, 2, 40, 64)
    assert port.scales(1, 1, 48) == (0.0, 0.0)
    with pytest.raises(AssertionError):
        port.launch_plan(table, 1, 7, 12, 48, 2, torch.bfloat16)


def test_launcher_reorder_is_exact_on_integer_positions():
    # h = w = side: every fraction is an integer, w00 = 1, so the output is the table in spatial-merge order.
    side, m = 8, 2
    table = torch.arange(side * side * 3, dtype=torch.float32).reshape(side * side, 3)
    out = port.triton_pos_embed_interpolate(table, 1, side, side, side, m, torch.float32, kernel=FakeKernel())
    grid = table.reshape(side // m, m, side // m, m, 3).permute(0, 2, 1, 3, 4).reshape(-1, 3)
    assert torch.equal(out, grid)
    assert torch.equal(out, vl.vllm_pos_embeds(table, [(1, side, side)], side, m, "native"))


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
@pytest.mark.parametrize("thw", [(1, 8, 12), (2, 16, 6), (1, 4, 4), (3, 2, 10)])
def test_launcher_index_math_matches_vllms_python_reference(thw):
    from vllm.model_executor.models.qwen3_vl import pos_embed_interpolate_native

    t, h, w = thw
    torch.manual_seed(0)
    table = torch.randn(16 * 16, 24, dtype=torch.float32)
    fake = FakeKernel()
    ours = port.triton_pos_embed_interpolate(table, t, h, w, 16, 2, torch.float32, kernel=fake)
    theirs = pos_embed_interpolate_native(table, t, h, w, 16, 2, torch.float32)
    assert ours.shape == theirs.shape == (t * h * w, 24)
    # Same taps, weights and order; only the rounding of the sum (fused kernel vs fp32 sum) may differ.
    torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-5)
    assert fake.launches[0]["grid"] == (t * h * w,)


def _tower(dtype=torch.bfloat16):
    config = vp.tiny_config()
    return config, vp.build_trainer_tower(config, dtype, "cpu", table_dtype_interpolation=True)


def test_rung_f_on_cuda_runs_the_port_and_records_it(monkeypatch):
    fake = FakeKernel()
    monkeypatch.setattr(port, "available", lambda device: True)
    monkeypatch.setattr(port, "_bilinear_pos_embed_kernel", fake)
    config, trainer = _tower()
    grids = torch.tensor([[1, 6, 14], [1, 10, 4]])
    record = vp.apply_rung_f(trainer, grids, "cuda")
    assert record["form"] == "triton_port"
    assert record["kernel_source"] == f"{port.KERNEL_SOURCE}, vLLM 0.35.0"
    pixels = torch.randn(int(grids.prod(1).sum()), 3 * 2 * 16 * 16).to(torch.bfloat16)
    launches = len(fake.launches)
    vp.capture_trainer(trainer, pixels, grids, {"patch_embed": "patch_embed"})
    assert record["calls"] == 1 and len(fake.launches) == launches + 2  # the port ran, once per grid
    side, m = int(trainer.num_grid_per_side), int(config.vision_config.spatial_merge_size)
    expected = torch.cat(
        [
            port.triton_pos_embed_interpolate(
                trainer.pos_embed.weight.detach(), *g, side, m, torch.bfloat16, kernel=fake
            )
            for g in grids.tolist()
        ]
    )
    assert torch.equal(record["last"], expected)


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_port_vs_vllm_is_a_check_never_the_trainers_numbers(monkeypatch):
    import vllm.model_executor.models.qwen3_vl as qwen3_vl

    fake = FakeKernel()
    monkeypatch.setattr(port, "available", lambda device: True)
    monkeypatch.setattr(port, "_bilinear_pos_embed_kernel", fake)
    grids = torch.tensor([[1, 6, 14]])
    # vLLM without Triton (CPU): the check is absent with its reason, no bitwise claim.
    monkeypatch.setattr(qwen3_vl, "HAS_TRITON", False, raising=False)  # also where a CUDA vLLM has Triton
    _, trainer = _tower()
    record = vp.apply_rung_f(trainer, grids, "cuda")
    assert record["port_vs_vllm_bits_diff"] is None and record["bitwise_claim"] is None
    assert "no Triton" in record["port_vs_vllm_reason"]
    # vLLM's kernel equal to the port: 0 differing elements, bitwise claimed.
    same = FakeKernel()
    monkeypatch.setattr(qwen3_vl, "HAS_TRITON", True, raising=False)
    monkeypatch.setattr(
        qwen3_vl,
        "triton_pos_embed_interpolate",
        lambda *a: port.triton_pos_embed_interpolate(*a, kernel=same),
        raising=False,
    )
    _, trainer = _tower()
    record = vp.apply_rung_f(trainer, grids, "cuda")
    assert record["port_vs_vllm_bits_diff"] == 0 and record["bitwise_claim"] is True
    # vLLM's kernel different: counted, and the trainer still runs the port, not vLLM's numbers.
    other = FakeKernel(scale=1.5)
    monkeypatch.setattr(
        qwen3_vl, "triton_pos_embed_interpolate", lambda *a: port.triton_pos_embed_interpolate(*a, kernel=other)
    )
    _, trainer = _tower()
    record = vp.apply_rung_f(trainer, grids, "cuda")
    assert record["port_vs_vllm_bits_diff"] > 0 and record["bitwise_claim"] is False
    pixels = torch.randn(int(grids.prod(1).sum()), 3 * 2 * 16 * 16).to(torch.bfloat16)
    vp.capture_trainer(trainer, pixels, grids, {"patch_embed": "patch_embed"})
    side, m = int(trainer.num_grid_per_side), int(trainer.config.spatial_merge_size)
    ours = port.triton_pos_embed_interpolate(
        trainer.pos_embed.weight.detach(), 1, 6, 14, side, m, torch.bfloat16, kernel=fake
    )
    assert torch.equal(record["last"], ours)


def test_rung_f_refuses_by_name_when_the_port_cannot_run(monkeypatch):
    class Broken:
        def __getitem__(self, grid):
            def run(*args):
                raise RuntimeError("no PTX for this arch")

            return run

    monkeypatch.setattr(port, "available", lambda device: True)
    monkeypatch.setattr(port, "_bilinear_pos_embed_kernel", Broken())
    _, trainer = _tower()
    with pytest.raises(vp.ProbeRefusal, match=r"rung f: .*port of vLLM's position kernel.*no PTX"):
        vp.apply_rung_f(trainer, torch.tensor([[1, 6, 14]]), "cuda")


def test_rung_f_without_triton_keeps_the_torch_form_and_claims_nothing():
    _, trainer = _tower()
    record = vp.apply_rung_f(trainer, torch.tensor([[1, 6, 14]]), "cpu")
    assert record["form"] == "native" and record["kernel_source"] is None
    assert record["bitwise_claim"] is None and record["port_vs_vllm_bits_diff"] is None
    assert not port.available("cpu")


def test_reference_attention_kernel_is_forced_on_cuda_only():
    _, tower = _tower(torch.float32)
    ctx, name = vp.reference_attention_kernel(tower, "cuda")
    assert name == "math"
    q = torch.randn(1, 2, 5, 8)
    with ctx:  # the math backend runs on CPU too
        torch.nn.functional.scaled_dot_product_attention(q, q, q)
    assert vp.reference_attention_kernel(tower, "cpu")[1] == "sdpa:cpu-default (not forced)"
    tower.config._attn_implementation = "eager"
    assert vp.reference_attention_kernel(tower, "cuda")[1] == "eager"


def _stage1(tmp_path, *extra):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("test_vision_parity_stage0.py")
    spec = importlib.util.spec_from_file_location("_vision_parity_stage0_tests_port", path)
    stage0 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage0)
    images = stage0._images(tmp_path / "images", [(64, 64), (96, 64)])
    out = tmp_path / "out.json"
    code = vp.main(["--stage", "1", "--model", "tiny", "--images", images, "--json", str(out), *extra])
    return code, json.loads(out.read_text())


def test_stage1_cpu_rung_f_records_what_ran_and_fills_nothing(tmp_path):
    code, result = _stage1(tmp_path, "--rungs", "f")
    assert code == 0, result
    pos = result["config"]["pos_embed"]
    assert pos["form"] == "native" and pos["bitwise_claim"] is None and pos["port_vs_vllm_bits_diff"] is None
    assert result["config"]["attn_kernel_reference"] == "sdpa:cpu-default (not forced)"
    # No sampler on this CPU: no sampler numbers anywhere, none borrowed from another cell.
    assert result["pos_embed_table"]["trainer_vs_sampler"] is None
    assert all(row["trainer_vs_sampler"] is None for row in result["stages"].values())


def test_stage1_refused_rung_f_has_no_numbers(tmp_path, monkeypatch):
    def refuse(*args):
        raise vp.ProbeRefusal("rung f: the trainer cannot run the port (fake)")

    monkeypatch.setattr(vp, "apply_rung_f", refuse)
    code, result = _stage1(tmp_path, "--rungs", "f")
    assert code == 2 and result["refused"].startswith("rung f:")
    assert "stages" not in result and "pos_embed_table" not in result and "cells" not in result
