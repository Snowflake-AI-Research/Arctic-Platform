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

"""Rungs a, c and e of the fix ladder (``vision_ladder``), on CPU with vLLM's own tower and with fakes.

What only a GPU run shows: which reference form equals vLLM's Triton position kernel bitwise (``choose_cuda_form``
on CUDA), and the FLASH_ATTN / TRITON_ATTN ops run by the trainer tower.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch

from arctic_platform.correctness.diagnostics import vision_ladder as vl
from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.testing_utils import require_vllm_module


def _sampler_tests():
    path = Path(__file__).with_name("test_vision_parity_sampler.py")
    spec = importlib.util.spec_from_file_location("_vision_parity_sampler_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = _sampler_tests()


# ------------------------------------------------------------------------------------------- rung a


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_native_form_is_vllms_native_function_bitwise(dtype):
    from vllm.model_executor.models.qwen3_vl import pos_embed_interpolate_native

    torch.manual_seed(0)
    table = torch.randn(48 * 48, 32).to(dtype)
    for t, h, w in [(1, 8, 12), (2, 16, 6), (1, 34, 52)]:
        ours = vl.vllm_pos_embeds(table, [(t, h, w)], 48, 2, "native")
        theirs = pos_embed_interpolate_native(table, t, h, w, 48, 2, dtype)
        bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
        assert ours.dtype == theirs.dtype == dtype
        assert torch.equal(ours.view(bits), theirs.view(bits))


def test_rung_f_changes_the_trainers_position_embeddings_to_vllms():
    config = vp.tiny_config()
    grids = torch.tensor([[1, 6, 14], [1, 10, 4]])
    stock = vp.build_trainer_tower(config, torch.bfloat16, "cpu", table_dtype_interpolation=False)
    names = {"pos_embed": ("pre", "blocks.0"), "patch_embed": "patch_embed"}
    pixels = torch.randn(int(grids.prod(1).sum()), 3 * 2 * 16 * 16).to(torch.bfloat16)
    before = vp.capture_trainer(stock, pixels, grids, names)
    rung = vp.build_trainer_tower(config, torch.bfloat16, "cpu", table_dtype_interpolation=True)
    record = vp.apply_rung_f(rung, grids, "cpu")
    after = vp.capture_trainer(rung, pixels, grids, names)
    assert record["form"] == "native" and record["calls"] == 1
    side, m = int(rung.num_grid_per_side), int(config.vision_config.spatial_merge_size)
    expected = vl.vllm_pos_embeds(rung.pos_embed.weight.detach(), grids.tolist(), side, m, "native")
    # The tower adds vLLM's embeddings to its own patch embedding, exactly as vLLM's forward does.
    assert torch.equal(after["pos_embed"], (after["patch_embed"] + expected).reshape(after["pos_embed"].shape))
    assert not torch.equal(before["pos_embed"], after["pos_embed"])
    # The lookup is one-shot: a second forward computes its own again (no stale embeddings).
    vp.capture_trainer(rung, pixels, grids, names)
    assert record["calls"] == 2 and "forward" not in rung.pos_embed.__dict__


def test_choose_cuda_form_picks_the_form_equal_to_the_kernel(monkeypatch):
    monkeypatch.setattr(vl, "sampler_pos_embed_kernel", lambda: (vl._triton_unfused, "fake:unfused"))
    table = torch.randn(16 * 16, 8).to(torch.bfloat16)
    check = vl.choose_cuda_form(table, [(1, 8, 14)], 16, 2)
    assert check["form"] == "triton_unfused" and check["bitwise"] and check["kernel"] == "fake:unfused"


def test_rung_f_refuses_by_name_when_no_form_is_the_kernel(monkeypatch):
    def odd_kernel(table, t, h, w, side, m, dtype):
        return vl._triton_unfused(table, t, h, w, side, m, dtype) * 1.5

    monkeypatch.setattr(vl, "sampler_pos_embed_kernel", lambda: (odd_kernel, "fake:odd"))
    table = torch.randn(16 * 16, 8).to(torch.bfloat16)
    with pytest.raises(vp.ProbeRefusal, match="rung f: .*fake:odd.*fused kernel no reference form"):
        vl.choose_cuda_form(table, [(1, 6, 10)], 16, 2)


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_rung_f_pos_embed_is_bitwise_vllms_tower_on_cpu(tmp_path, monkeypatch):
    S._sampler_on_cpu(monkeypatch)
    images = S._images(tmp_path / "images", [(64, 64), (96, 64)])
    code, result = S._stage1(tmp_path, images, "--rungs", "f")
    assert code == 0, result
    # The resampled table alone is bitwise vLLM's; the pos_embed row (patch_embed + table) also carries the
    # patch-embedding difference of the two implementations, which rung f does not touch.
    assert result["pos_embed_table"]["trainer_vs_sampler"]["bits_diff_frac"] == 0.0
    assert result["config"]["pos_embed"]["form"] == "native"
    code, stock = S._stage1(tmp_path, images, "--rungs", "none", name="none.json")
    assert code == 0 and stock["pos_embed_table"] is None
    assert set(stock["stages"]) == set(result["stages"])  # every earlier row is kept


# ------------------------------------------------------------------------------------------- rung c / e


def _fake_kernels(calls):
    def factory(backend, head_dim):
        def run(q, k, v, cu, scale):
            calls.append((backend, q.dtype, cu.dtype, scale))
            out = []
            for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
                qi, ki, vi = (x[:, a:b].transpose(1, 2) for x in (q, k, v))
                out.append(torch.nn.functional.scaled_dot_product_attention(qi, ki, vi, scale=scale).transpose(1, 2))
            return torch.cat(out, dim=1) * 0.5  # marks the pinned path in the output

        return run

    return factory


def test_rung_c_runs_the_pinned_kernel_in_every_block_and_records_it(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vl, "KERNEL_FACTORY", _fake_kernels(calls))
    images = S._images(tmp_path / "images", [(64, 64)])
    code, plain = S._stage1(tmp_path, images, "--rungs", "a", name="a.json")
    code_c, pinned = S._stage1(tmp_path, images, "--rungs", "a,c", name="c.json")
    assert code == 0 and code_c == 0, pinned
    depth = vp.tiny_config().vision_config.depth
    trainer_calls = [c for c in calls if c[1] == torch.bfloat16]
    assert len(trainer_calls) == depth and all(c[0] == "TORCH_SDPA" and c[2] == torch.int32 for c in trainer_calls)
    head_dim = vp.tiny_config().vision_config.hidden_size // vp.tiny_config().vision_config.num_heads
    assert all(c[3] == head_dim**-0.5 for c in calls)
    assert pinned["config"]["attn_backend_trainer"] == "TORCH_SDPA"
    assert plain["config"]["attn_backend_trainer"] == "sdpa"
    assert pinned["config"]["attn_pin"]["calls"] >= depth
    # Before attention nothing changes; the fp32 reference is NOT pinned (no fp32 call of vLLM's op), so it is the same
    # yardstick with and without c.
    assert plain["stages"]["patch_embed"]["trainer_vs_fp32"] == pinned["stages"]["patch_embed"]["trainer_vs_fp32"]
    assert not any(c[1] == torch.float32 for c in calls)
    for config in (plain["config"], pinned["config"]):
        assert config["attn_backend_reference"] == "sdpa" and config["attn_precision_reference"] == "fp32"
    assert plain["config"]["attn_precision_trainer"] == pinned["config"]["attn_precision_trainer"] == "bf16"
    assert plain["config"]["trainer_tower"] == "bfloat16 tower, BF16 attention"


def test_rung_c_output_is_the_pinned_kernels(monkeypatch):
    calls = []
    monkeypatch.setattr(vl, "KERNEL_FACTORY", _fake_kernels(calls))
    config = vp.tiny_config()
    grids = torch.tensor([[1, 8, 8], [1, 4, 8]])
    pixels = torch.randn(int(grids.prod(1).sum()), 3 * 2 * 16 * 16).to(torch.bfloat16)
    names = {"block_0": "blocks.0"}
    plain = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    pinned = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    vl.pin_attention(pinned, "TORCH_SDPA")
    assert not torch.equal(
        vp.capture_trainer(plain, pixels, grids, names)["block_0"],
        vp.capture_trainer(pinned, pixels, grids, names)["block_0"],
    )
    # Two images: the kernel got two sequences in cu_seqlens.
    assert vl.ran_backend(pinned) == "TORCH_SDPA" and vl.ran_backend(plain) is None


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_rung_c_with_vllms_own_sdpa_op_matches_vllms_tower_backend(tmp_path, monkeypatch):
    S._sampler_on_cpu(monkeypatch)
    images = S._images(tmp_path / "images", [(64, 64), (96, 64)])
    code, result = S._stage1(tmp_path, images, "--rungs", "a,c")
    assert code == 0, result
    assert result["config"]["attn_backend_trainer"] == result["config"]["attn_backend_sampler"] == "TORCH_SDPA"
    code, plain = S._stage1(tmp_path, images, "--rungs", "a", name="a.json")
    with_c = result["stages"]["block_last"]["trainer_vs_sampler"]["rel_l2"]
    assert with_c <= plain["stages"]["block_last"]["trainer_vs_sampler"]["rel_l2"] * 1.05 + 1e-6


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_rung_c_refuses_when_vllms_tower_ran_another_backend(tmp_path, monkeypatch):
    vv = S._sampler_on_cpu(monkeypatch)
    real = vv.capture_sampler

    def other(*args, **kwargs):
        out, _backend, reasons = real(*args, **kwargs)
        return out, "FLASH_ATTN", reasons

    monkeypatch.setattr(vv, "capture_sampler", other)
    images = S._images(tmp_path / "images", [(64, 64)])
    code, result = S._stage1(tmp_path, images, "--rungs", "a,c")
    assert code == 2 and "rung c" in result["refused"] and "FLASH_ATTN" in result["refused"]
    assert "stages" not in result and "config" not in result  # no other cell's numbers


def test_rung_c_refuses_by_name_when_the_op_cannot_be_built(tmp_path, monkeypatch):
    def broken(backend, head_dim):
        raise ImportError("no vit op here")

    monkeypatch.setattr(vl, "KERNEL_FACTORY", broken)
    images = S._images(tmp_path / "images", [(64, 64)])
    code, result = S._stage1(tmp_path, images, "--rungs", "a,c")
    assert code == 2 and result["refused"].startswith("rung c:") and "no vit op here" in result["refused"]
    assert "stages" not in result


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_rung_e_puts_both_towers_in_fp32(tmp_path, monkeypatch):
    vv = S._sampler_on_cpu(monkeypatch)
    images = S._images(tmp_path / "images", [(64, 64), (96, 64)])
    code, result = S._stage1(tmp_path, images, "--rungs", "a,e")
    assert code == 0, result
    config = result["config"]
    assert config["dtype_trainer"] == config["dtype_sampler"] == "float32"
    # Rung e is the shipped path: the trainer keeps its own attention (no pin: that is rung c), no Triton setting.
    assert config["attn_backend_trainer"] == "sdpa" and config["attn_pin"] is None
    assert config["attn_backend_sampler"] == "TORCH_SDPA"
    # Stage 1 sets no env: it records the shipped cast it ran, and that its merger output is compared in fp32.
    assert config["sampler_env"] is None and config["sampler_fp32"] == vp.STAGE1_SAMPLER_FP32
    assert config["tf32"]["sampler"] == {"float32_matmul_precision": "highest", "attention": "fp32"}
    (tower,) = [t for _trainer, t in vv._BUILT.values()]
    assert {p.dtype for p in tower.parameters()} == {torch.float32}
    # Built in bf16 and cast by the shipped switch: its rotary cache is recomputed in fp32 (a private copy).
    assert tower.rotary_pos_emb.cos_sin_cache.dtype == torch.float32
    assert torch.equal(tower.rotary_pos_emb.cos_sin_cache, tower.rotary_pos_emb._compute_cos_sin_cache())
    assert tower._arctic_output_dtype == torch.bfloat16
    merger = result["stages"]["merger"]
    assert merger["trainer_vs_sampler"]["cos_min"] >= 0.9998
    code, bf16 = S._stage1(tmp_path, images, "--rungs", "a", name="bf16.json")
    assert merger["trainer_vs_sampler"]["rel_l2"] <= bf16["stages"]["merger"]["trainer_vs_sampler"]["rel_l2"]
    # The trainer side is still bitwise its fp32 reference.
    assert merger["trainer_vs_fp32"]["bits_diff_frac"] == 0.0


@require_vllm_module("vllm.model_executor.models.vision")
def test_stage2_applies_rung_c_to_the_trainer_tower(tmp_path):
    """Was a refusal (stage 2 ran only the shipped trainer); now stage 2 pins the trainer tower's attention with
    stage 1's apply_attention_pin and records it."""
    images = S._images(tmp_path / "images", [(64, 64)])
    out = tmp_path / "s2.json"
    code = vp.main(["--stage", "2", "--model", "tiny", "--images", images, "--rungs", "a,c", "--json", str(out)])
    result = json.loads(out.read_text())
    config = result["config"]
    assert code == 0 and "refused" not in result and config["rungs"] == ["a", "c"]
    assert config["attn_pin"]["calls"] > 0 and config["attn_backend_trainer_tower"] == config["attn_pin"]["backend"]
    assert config["dtype_trainer_tower"] == "bfloat16" and config["attn_precision_trainer_tower"] == "bf16"
    assert result["cells"]["enc_trainer__lm_trainer"]["available"]


@pytest.mark.parametrize("form", list(vl.POS_EMBED_FORMS))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_every_form_is_a_bilinear_resampling_of_the_table(form, dtype):
    """Each candidate form is the same bilinear resampling up to rounding (a form with a wrong index or weight is
    far off), in the table's dtype."""
    torch.manual_seed(1)
    table = torch.randn(16 * 16, 8).to(dtype)
    ours = vl.vllm_pos_embeds(table, [(1, 6, 10), (2, 4, 14)], 16, 2, form)
    exact = vl.vllm_pos_embeds(table.double(), [(1, 6, 10), (2, 4, 14)], 16, 2, "native")
    assert ours.dtype == dtype
    assert (ours.double() - exact).abs().max() < (0.05 if dtype == torch.bfloat16 else 1e-5)


# ------------------------------------------------------------------- attention precision, rung a vs rung f


@pytest.mark.parametrize(
    "backend, dtype, device, expected",
    [
        ("FLASH_ATTN", torch.bfloat16, "cuda", "bf16"),
        ("TRITON_ATTN", torch.bfloat16, "cuda", "bf16"),
        ("TRITON_ATTN", torch.float32, "cuda", "tf32"),  # tl.dot's default for fp32 on NVIDIA
        ("TORCH_SDPA", torch.float32, "cuda", "fp32"),
        ("TORCH_SDPA", torch.float32, "cpu", "fp32"),
        ("sdpa", torch.float32, "cuda", "fp32"),
        ("FLASH_ATTN", torch.float32, "cuda", None),  # no fp32 path: never claimed
        (None, torch.float32, "cuda", None),
    ],
)
def test_attention_precision_names_what_the_backend_runs(backend, dtype, device, expected):
    assert vl.attention_precision(backend, dtype, device) == expected


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_rung_e_neither_pins_attention_nor_sets_triton_ieee(tmp_path, monkeypatch):
    """Rung e is the shipped fp32 path: on CUDA (TRITON_ATTN) the trainer keeps its own attention (the pin is rung
    c), no TRITON_F32_DEFAULT is set, and the trainer is bitwise its fp32 reference."""
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)
    calls = []
    monkeypatch.setattr(vl, "KERNEL_FACTORY", _fake_kernels(calls))
    monkeypatch.setattr(vl, "sampler_vit_backend", lambda head_dim, dtype, device: "TRITON_ATTN")
    monkeypatch.setattr(vp, "vllm_status", lambda *a, **k: {"available": False, "reason": "test"})
    images = S._images(tmp_path / "images", [(64, 64)])
    code, result = S._stage1(tmp_path, images, "--rungs", "a,e")
    assert code == 0, result
    config = result["config"]
    assert config["dtype_trainer"] == "float32" and config["attn_backend_trainer"] != "TRITON_ATTN"
    assert config["attn_pin"] is None and calls == []
    assert config["sampler_env"] is None and "TRITON_F32_DEFAULT" not in os.environ
    assert result["stages"]["block_last"]["trainer_vs_fp32"]["bits_diff_frac"] == 0.0


def test_the_fp32_reference_is_independent_of_the_rung(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vl, "KERNEL_FACTORY", _fake_kernels(calls))
    monkeypatch.setattr(vp, "vllm_status", lambda *a, **k: {"available": False, "reason": "test"})
    images = S._images(tmp_path / "images", [(64, 64)])
    out = {}
    for rungs in ("a", "a,c"):
        code, out[rungs] = S._stage1(tmp_path, images, "--rungs", rungs, name=f"{rungs}.json")
        assert code == 0, out[rungs]
    for key in ("attn_backend_reference", "attn_precision_reference", "dtype_reference"):
        assert out["a"]["config"][key] == out["a,c"]["config"][key]
    # The sampler is unavailable here, so what is left is the reference-vs-trainer yardstick: a reference that
    # moved with c would show the same trainer_vs_fp32 change as the trainer's; patch_embed (before attention) is equal.
    assert out["a"]["stages"]["patch_embed"] == out["a,c"]["stages"]["patch_embed"]
    assert not any(c[1] == torch.float32 for c in calls)


def _has_829_hook(visual):
    return any(getattr(h, "__name__", "") == "cast_interpolation_weights" for h in visual._forward_pre_hooks.values())


def test_rung_a_is_829s_hook_and_rung_f_is_vllms_form(tmp_path):
    config = vp.tiny_config()
    grids = torch.tensor([[1, 6, 14], [1, 10, 4]])
    names = {"pos_embed": ("pre", "blocks.0"), "patch_embed": "patch_embed"}
    pixels = torch.randn(int(grids.prod(1).sum()), 3 * 2 * 16 * 16).to(torch.bfloat16)
    hooked = vp.build_trainer_tower(config, torch.bfloat16, "cpu", table_dtype_interpolation=True)
    assert _has_829_hook(hooked)
    only_a = vp.capture_trainer(hooked, pixels, grids, names)
    # Rung f replaces the hook with vLLM's form; the position embeddings change, patch_embed does not.
    record = vp.apply_rung_f(hooked, grids, "cpu")
    assert not _has_829_hook(hooked)
    with_f = vp.capture_trainer(hooked, pixels, grids, names)
    assert record["calls"] == 1 and torch.equal(only_a["patch_embed"], with_f["patch_embed"])
    # f really is vLLM's form: patch_embed + vLLM's table, whatever the loader's table-dtype hook gave.
    side, m = int(hooked.num_grid_per_side), int(config.vision_config.spatial_merge_size)
    expected = vl.vllm_pos_embeds(hooked.pos_embed.weight.detach(), grids.tolist(), side, m, "native")
    assert torch.equal(with_f["pos_embed"], (with_f["patch_embed"] + expected).reshape(with_f["pos_embed"].shape))
    stock = vp.build_trainer_tower(config, torch.bfloat16, "cpu", table_dtype_interpolation=False)
    assert not _has_829_hook(stock)
    assert only_a["pos_embed"].shape == with_f["pos_embed"].shape


def test_stage1_rung_a_alone_measures_the_trainer_as_shipped_with_829(tmp_path, monkeypatch):
    monkeypatch.setattr(vp, "vllm_status", lambda *a, **k: {"available": False, "reason": "test"})
    images = S._images(tmp_path / "images", [(64, 64)])
    code, only_a = S._stage1(tmp_path, images, "--rungs", "a", name="a.json")
    code_f, with_f = S._stage1(tmp_path, images, "--rungs", "a,f", name="af.json")
    assert code == 0 and code_f == 0
    assert only_a["config"]["pos_embed"] is None and only_a["pos_embed_table"] is None  # no vLLM form applied
    assert with_f["config"]["pos_embed"]["form"] == "native" and with_f["pos_embed_table"] is not None
    assert "table-dtype" in only_a["config"]["rung_effects"]["a"] and "vLLM" in with_f["config"]["rung_effects"]["f"]


def test_stage2_applies_rung_f_to_the_trainer_tower(tmp_path):
    """Was a refusal; now stage 2 runs stage 1's apply_rung_f on the trainer tower (native form on CPU)."""
    images = S._images(tmp_path / "images", [(64, 64)])
    out = tmp_path / "s2.json"
    code = vp.main(["--stage", "2", "--model", "tiny", "--images", images, "--rungs", "a,f", "--json", str(out)])
    result = json.loads(out.read_text())
    config = result["config"]
    assert code == 0 and "refused" not in result and config["rungs"] == ["a", "f"]
    assert config["pos_embed"]["form"] == "native" and config["pos_embed"]["calls"] >= 1
    assert config["pos_embed"]["bitwise_claim"] is None and config["attn_pin"] is None
