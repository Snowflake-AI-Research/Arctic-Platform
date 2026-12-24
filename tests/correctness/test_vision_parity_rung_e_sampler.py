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

"""Rung e on the sampler side (TRITON_F32_DEFAULT=ieee) and stage 2's trainer-tower rungs, on CPU with fakes.

What only a GPU run shows: that vLLM's TRITON_ATTN prefill kernel, compiled with TRITON_F32_DEFAULT=ieee, really
runs IEEE fp32 (the 27B merger's sampler_vs_fp32 cos_min reaching the trainer's), and stage 2's encoder share with
the rungs on.
"""

import contextlib
import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch

from arctic_platform.correctness.diagnostics import vision_ladder as vl
from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.correctness.diagnostics import vision_swap as vs
from arctic_platform.testing_utils import require_vllm_module


def _images(directory, sizes):
    path = Path(__file__).with_name("test_vision_parity_stage0.py")
    spec = importlib.util.spec_from_file_location("_vp_stage0_for_rung_e", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._images(directory, sizes)


def _run(tmp_path, stage, rungs, *extra, name="out.json"):
    out = tmp_path / name
    images = _images(tmp_path / f"images-{name}", [(64, 64)])
    code = vp.main(
        ["--stage", str(stage), "--model", "tiny", "--images", images, "--rungs", rungs, "--json", str(out), *extra]
    )
    return code, json.loads(out.read_text())


# ----------------------------------------------------------------------------- the Triton fp32 setting itself


def test_triton_attn_fp32_precision_follows_the_env(monkeypatch):
    monkeypatch.delenv(vl.TRITON_FP32_ENV, raising=False)
    assert vl.attention_precision("TRITON_ATTN", torch.float32, "cuda") == "tf32"  # Triton's NVIDIA default
    monkeypatch.setenv(vl.TRITON_FP32_ENV, "ieee")
    assert vl.attention_precision("TRITON_ATTN", torch.float32, "cuda") == "ieee"
    monkeypatch.setenv(vl.TRITON_FP32_ENV, "tf32x3")
    assert vl.attention_precision("TRITON_ATTN", torch.float32, "cuda") == "tf32x3"
    # bf16 towers and torch SDPA are not Triton's fp32 dot: the env changes nothing there.
    assert vl.attention_precision("TRITON_ATTN", torch.bfloat16, "cuda") == "bf16"
    assert vl.attention_precision("TORCH_SDPA", torch.float32, "cuda") == "fp32"


def test_triton_ieee_fp32_sets_and_restores(monkeypatch):
    monkeypatch.delenv(vl.TRITON_FP32_ENV, raising=False)
    with vl.triton_ieee_fp32() as env:
        assert env == {"TRITON_F32_DEFAULT": "ieee"} and os.environ["TRITON_F32_DEFAULT"] == "ieee"
    assert "TRITON_F32_DEFAULT" not in os.environ
    monkeypatch.setenv(vl.TRITON_FP32_ENV, "tf32")
    with vl.triton_ieee_fp32():
        assert os.environ["TRITON_F32_DEFAULT"] == "ieee"
    assert os.environ["TRITON_F32_DEFAULT"] == "tf32"


@pytest.mark.parametrize("rungs, expected", [("a,e", True), ("a", False)])
def test_stage1_rung_e_reaches_the_sampler_tower_and_is_recorded(tmp_path, monkeypatch, rungs, expected):
    """Rung e records the shipped switch and changes no Triton setting: vLLM's TRITON_ATTN tower runs its fp32
    tl.dot in Triton's default (TF32 on CUDA), as the shipped sampler does, and the record says so."""
    monkeypatch.delenv(vl.TRITON_FP32_ENV, raising=False)
    seen = {}

    def fake_sampler_side(args, config, trainer, same_pixels, grids, names, sampler, batch_invariant):
        seen["env"] = os.environ.get("TRITON_F32_DEFAULT")
        seen["precision"] = vl.attention_precision("TRITON_ATTN", same_pixels.dtype, "cuda")
        return None, None, {}, {}, None

    monkeypatch.setattr(vp, "capture_sampler_side", fake_sampler_side)
    code, result = _run(tmp_path, 1, rungs)
    assert code == 0
    assert seen["env"] is None
    assert seen["precision"] == ("tf32" if expected else "bf16")
    # Stage 1 claims no env var: it runs the shipped cast directly (config.sampler_fp32, None without a sampler).
    assert result["config"]["sampler_env"] is None
    assert "TRITON_F32_DEFAULT" not in os.environ  # restored after the stage


def test_stage1_rung_e_trainer_pinned_to_triton_attn_reports_ieee(tmp_path, monkeypatch):
    """The trainer pinned to vLLM's TRITON_ATTN op under e is recorded with the same (ieee) precision as the sampler."""
    monkeypatch.delenv(vl.TRITON_FP32_ENV, raising=False)
    monkeypatch.setattr(vp, "_attn_backend", lambda visual: "TRITON_ATTN")
    with vl.triton_ieee_fp32():
        assert vp._attn_precision(None, torch.float32, "cuda") == "ieee"
        assert vp._tower_label(torch.float32, "ieee") == "float32 tower, IEEE attention"
    assert vp._attn_precision(None, torch.float32, "cuda") == "tf32"


# ------------------------------------------------------------------------- stage 2 with the trainer's rungs


def test_stage2_default_is_the_shipped_trainer(tmp_path):
    code, result = _run(tmp_path, 2, "a")
    config = result["config"]
    assert code == 0 and config["rungs"] == ["a"]
    assert config["dtype_trainer"] == "bfloat16" and config["dtype_trainer_tower"] == "bfloat16"
    assert config["attn_pin"] is None and config["pos_embed"] is None and config["sampler_env"] is None
    assert config["attn_backend_trainer_tower"] == "sdpa"


def test_stage2_rung_e_runs_the_trainer_tower_in_fp32(tmp_path, monkeypatch):
    monkeypatch.delenv(vl.TRITON_FP32_ENV, raising=False)
    monkeypatch.delenv(vs.SAMPLER_FP32_VISION_ENV, raising=False)
    code_a, only_a = _run(tmp_path, 2, "a", name="a.json")
    code_e, with_e = _run(tmp_path, 2, "a,e", name="e.json")
    config = with_e["config"]
    assert code_a == 0 and code_e == 0
    assert config["dtype_trainer_tower"] == "float32" and config["dtype_trainer"] == "bfloat16"
    # Both towers fp32 on rung e: the sampler's through the shipped switch; no Triton setting.
    assert config["sampler_env"] == {"ARCTIC_FP32_VISION": "1"}
    assert config["dtype_sampler_tower"] is None  # no sampler on CPU (tiny): no dtype claimed for it
    assert config["attn_precision_trainer_tower"] == "fp32"  # CPU: torch SDPA (or vLLM's CPU op), true fp32
    assert "TRITON_F32_DEFAULT" not in os.environ and "ARCTIC_FP32_VISION" not in os.environ
    # The rung really changed the trainer's encoder: its own cell's logprobs move.
    cell = "enc_trainer__lm_trainer"
    assert with_e["cells"][cell]["available"] and only_a["cells"][cell]["available"]
    assert with_e["cells"][cell]["logprobs"] != only_a["cells"][cell]["logprobs"]


def test_sampler_fp32_vision_sets_and_restores(monkeypatch):
    monkeypatch.setenv(vs.SAMPLER_FP32_VISION_ENV, "0")
    with vs.sampler_fp32_vision() as env:
        assert env == {"ARCTIC_FP32_VISION": "1"} and os.environ["ARCTIC_FP32_VISION"] == "1"
    assert os.environ["ARCTIC_FP32_VISION"] == "0"
    assert vs.sampler_tower_dtype(["a", "e"]) == torch.float32 and vs.sampler_tower_dtype(["a"]) == torch.bfloat16


@require_vllm_module("vllm")
@pytest.mark.parametrize(
    "rungs, option, dtype, engine_backend",
    [
        (["a"], None, torch.bfloat16, None),
        (["a", "e"], None, torch.float32, "TORCH_SDPA"),
        (["a", "e"], "TRITON_ATTN", torch.float32, "TRITON_ATTN"),
    ],
)
def test_stage2_sampler_towers_follow_rung_e(tmp_path, monkeypatch, rungs, option, dtype, engine_backend):
    """Under e the engine is built with the shipped switch on and the configured fp32 ViT backend
    (``--sampler-vit-backend``, default TORCH_SDPA), and the rebuilt sampler tower is asked for in fp32 with the same
    backend, which build_sampler_tower builds in bf16 and casts with the shipped function (as stage 1's); without e
    both stay as shipped (bf16, the platform's default backend)."""
    import vllm
    from types import SimpleNamespace

    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    engines, towers = [], []

    class FakeLLM:
        def __init__(self, **kwargs):
            engines.append((kwargs, os.environ.get("ARCTIC_FP32_VISION")))

    def fake_tower(trainer_visual, config, tower_dtype, **kwargs):
        towers.append((tower_dtype, kwargs.get("vit_backend")))
        raise vp.ProbeRefusal("stop after the build")

    monkeypatch.setitem(vllm.__dict__, "LLM", FakeLLM)  # no engine import (its LLM import is lazy)
    monkeypatch.setattr(vsv, "cuda_memory", lambda: (8 << 30, 16 << 30))
    monkeypatch.setattr(vsv.vv, "build_sampler_tower", fake_tower)
    monkeypatch.delenv(vs.SAMPLER_FP32_VISION_ENV, raising=False)
    config = vs.tiny_lm_config(vp.tiny_config())
    lm = vs.build_trainer_lm(config, "cpu")
    args = SimpleNamespace(
        model=str(tmp_path / "ckpt"),
        images=_images(tmp_path / "images", [(64, 64)]),
        seed=0,
        rungs=rungs,
        **({"sampler_vit_backend": option} if option else {}),
    )
    with vs.sampler_fp32_vision() if "e" in rungs else contextlib.nullcontext():
        backend = vsv.VllmBackend(args, config, lm)
    kwargs, switch = engines[0]
    assert kwargs["dtype"] == "bfloat16"  # the LM stays bf16
    assert kwargs.get("mm_encoder_attn_backend") == engine_backend
    assert switch == ("1" if "e" in rungs else None)
    assert backend.engine_config["vision_tower_dtype"] == vp.dtype_name(dtype)
    monkeypatch.setattr(backend, "sampler_pixels", lambda grids: torch.zeros(16, 1536))
    with pytest.raises(vp.ProbeRefusal, match="stop after the build"):
        backend.encode(None, torch.tensor([[1, 4, 4]]))
    assert towers == [(dtype, engine_backend)]
    assert backend.engine_config.get("mm_encoder_attn_backend") == engine_backend


def test_apply_trainer_rungs_leaves_the_lm_in_bf16():
    from arctic_platform.correctness.diagnostics.vision_parity import tiny_config

    config = vs.tiny_lm_config(tiny_config())
    lm = vs.build_trainer_lm(config, "cpu")
    applied = vs.apply_trainer_rungs(lm, torch.tensor([[1, 4, 4]]), "cpu", ["a", "e"])
    assert applied["tower_dtype"] == torch.float32
    assert all(p.dtype == torch.float32 for p in lm.model.visual.parameters())
    assert all(p.dtype == torch.bfloat16 for p in lm.model.language_model.parameters())


def test_stage2_refuses_rung_d_by_name(tmp_path):
    code, result = _run(tmp_path, 2, "a,d")
    assert code == 2 and "rung d" in result["refused"] and "VLLM_BATCH_INVARIANT" in result["refused"]
    assert "cells" not in result


@require_vllm_module("vllm.model_executor.models.vision")
def test_stage2_refuses_a_pin_that_did_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(vl, "ran_backend", lambda visual: "SOMETHING_ELSE")
    code, result = _run(tmp_path, 2, "a,c")
    assert code == 2 and "pinned attention did not run" in result["refused"] and "cells" not in result


def test_stage2_refuses_rung_f_that_did_not_run(tmp_path, monkeypatch):
    real = vp.apply_rung_f

    def no_calls(trainer, grids, device):
        return {**real(trainer, grids, device), "calls": 0}  # a copy the forward's hook never counts into

    monkeypatch.setattr(vp, "apply_rung_f", no_calls)
    code, result = _run(tmp_path, 2, "a,f")
    assert code == 2 and "rung f" in result["refused"]


# ------------------------------------------------- rung e's sampler towers take the configured ViT backend


def _fake_cuda_vit_default(monkeypatch):
    """vLLM's CUDA platform choice of ViT backend, faked on the CPU: FLASH_ATTN unless ``mm_encoder_attn_backend``
    overrides it (platforms/cuda.py get_vit_attn_backend returns the override first). Returns the overrides seen."""
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    seen = []

    def get_vit_attn_backend(head_size, dtype, backend=None):
        seen.append(backend)
        return backend if backend is not None else AttentionBackendEnum.FLASH_ATTN

    monkeypatch.setattr(current_platform, "get_vit_attn_backend", get_vit_attn_backend)
    return seen


@require_vllm_module("vllm")
@pytest.mark.parametrize("option", [None, "TORCH_SDPA", "TRITON_ATTN"])
def test_rung_e_builds_under_a_flash_attn_default_with_the_configured_backend(monkeypatch, option):
    """The GPU failure, on the CPU: with the platform's default faked to FLASH_ATTN (CUDA's), an fp32 sampler tower is
    still built and cast, because it is built with the configured mm_encoder_attn_backend (default TORCH_SDPA), not
    the default the shipped switch refuses."""
    from tests.correctness.test_vision_parity_sampler import _sampler_on_cpu

    vv = _sampler_on_cpu(monkeypatch)
    seen = _fake_cuda_vit_default(monkeypatch)
    config = vp.tiny_config()
    trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    tower = vv.build_sampler_tower(trainer, config, torch.float32, model="tiny", vit_backend=option)
    expected = option or vp.DEFAULT_SAMPLER_VIT_BACKEND
    assert vv.backend_name(tower) == expected
    assert seen and {str(getattr(b, "name", b)) for b in seen} == {expected}  # the tower and every block's attention
    assert tower.dtype == torch.float32
    # The bf16 sampler keeps the platform's default (FLASH_ATTN here), as the shipped bf16 engine does.
    assert vv.backend_name(vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny")) == "FLASH_ATTN"


@require_vllm_module("vllm")
def test_without_the_configured_backend_the_flash_attn_default_refuses_by_name(monkeypatch):
    """What the GPU run saw: an fp32 tower built on the FLASH_ATTN default refuses the cell, naming the setting."""
    from tests.correctness.test_vision_parity_sampler import _sampler_on_cpu

    vv = _sampler_on_cpu(monkeypatch)
    _fake_cuda_vit_default(monkeypatch)
    monkeypatch.setattr(vp, "DEFAULT_SAMPLER_VIT_BACKEND", None)  # the old build: no backend configured
    config = vp.tiny_config()
    trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    with pytest.raises(vp.ProbeRefusal, match="FLASH_ATTN attention does not take; set mm_encoder_attn_backend"):
        vv.build_sampler_tower(trainer, config, torch.float32, model="tiny")


@require_vllm_module("vllm")
def test_stage1_rung_e_that_cannot_build_its_sampler_marks_the_cell_refused(tmp_path, monkeypatch):
    """A rung-e cell whose sampler tower cannot be built is refused with the reason, not written with null
    trainer_vs_sampler rows a scorer would read as measured."""
    from tests.correctness.test_vision_parity_sampler import _sampler_on_cpu

    _sampler_on_cpu(monkeypatch)
    _fake_cuda_vit_default(monkeypatch)
    monkeypatch.setattr(vp, "DEFAULT_SAMPLER_VIT_BACKEND", None)
    code, result = _run(tmp_path, 1, "a,e")
    assert code == 2
    assert "FLASH_ATTN" in result["refused"] and "mm_encoder_attn_backend" in result["refused"]
    assert not result.get("stages")


@require_vllm_module("vllm")
@pytest.mark.parametrize("option", [None, "TORCH_SDPA"])  # TRITON_ATTN's forward needs CUDA + Triton
def test_stage1_rung_e_records_the_configured_backend_under_a_flash_attn_default(tmp_path, monkeypatch, option):
    """Stage 1, rung e, CUDA's FLASH_ATTN default faked: vLLM's tower builds and runs, and the JSON records the
    configured backend (sampler_vit_backend), the backend the tower ran (attn_backend_sampler) and its precision."""
    from tests.correctness.test_vision_parity_sampler import _sampler_on_cpu

    _sampler_on_cpu(monkeypatch)
    _fake_cuda_vit_default(monkeypatch)
    extra = ["--sampler-vit-backend", option] if option else []
    code, result = _run(tmp_path, 1, "a,e", *extra)
    expected = option or "TORCH_SDPA"
    assert code == 0, result
    config = result["config"]
    assert config["sampler_vit_backend"] == expected
    assert config["attn_backend_sampler"] == expected
    assert config["attn_precision_sampler"] == config["attn_precision_trainer"] == "fp32"
    assert result["sampler"]["available"] is True, result["sampler"]


@require_vllm_module("vllm")
def test_stage1_off_rung_e_records_no_configured_backend(tmp_path, monkeypatch):
    from tests.correctness.test_vision_parity_sampler import _sampler_on_cpu

    _sampler_on_cpu(monkeypatch)
    _fake_cuda_vit_default(monkeypatch)
    code, result = _run(tmp_path, 1, "a")
    assert code == 0, result
    assert result["config"]["sampler_vit_backend"] is None
    assert result["config"]["attn_backend_sampler"] == "FLASH_ATTN"


def test_python_m_runs_the_importable_modules_main(monkeypatch):
    """``python -m ...vision_parity`` runs the imported module's main, so the ProbeRefusal its helpers raise is the
    one its handlers catch (a GPU run reported a rung-e refusal as "vLLM's tower failed" before)."""
    import runpy

    monkeypatch.setattr(vp, "main", lambda: 7)
    with pytest.raises(SystemExit) as stop:
        runpy.run_module(vp.__name__, run_name="__main__")
    assert stop.value.code == 7


@pytest.mark.parametrize("rungs", ["a", "a,e"])
def test_stage1_trainer_runs_with_the_jobs_tf32_unless_fp32_vision_and_records_it(tmp_path, monkeypatch, rungs):
    """No TF32 pin of the probe's own: the bf16 trainer runs with the job's settings (cuDNN TF32 on, PyTorch's
    default), the fp32 trainer (rung e) and the reference under the shipped fp32_vision_precision (TF32 off)."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    code, result = _run(tmp_path, 1, rungs)
    assert code == 0
    tf32 = result["config"]["tf32"]
    assert tf32["trainer"]["cudnn_allow_tf32"] is ("e" not in rungs)
    assert tf32["reference"]["cudnn_allow_tf32"] is False
    assert tf32["reference"]["float32_matmul_precision"] == "highest"
    assert torch.backends.cudnn.allow_tf32 is True  # restored after the stage
