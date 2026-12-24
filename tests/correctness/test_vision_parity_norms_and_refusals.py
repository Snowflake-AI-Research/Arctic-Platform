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

"""The probe on CPU: the normalisation form per side, load-key refusals, and vLLM failures reported as reasons."""

import importlib.util
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from arctic_platform.testing_utils import require_vllm_module
from arctic_platform.correctness.diagnostics import vision_parity as vp


def _sibling(name):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(f"_vp_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _images(directory, sizes):
    return _sibling("test_vision_parity_stage0.py")._images(directory, sizes)


# ------------------------------------------------------------------------------- fix 1: FMA vs two roundings


def _seeded_affine():
    generator = torch.Generator().manual_seed(0)
    raw = torch.randint(0, 256, (64, 3 * 2 * 16 * 16), generator=generator).to(torch.float32)
    processor = SimpleNamespace(
        image_mean=[0.48145466, 0.4578275, 0.40821073], image_std=[0.26862954, 0.26130258, 0.27577711]
    )
    processor.rescale_factor = 1 / 255
    return raw, processor


def test_fma_is_exactly_one_rounding():
    x = torch.randint(0, 256, (4096,), generator=torch.Generator().manual_seed(1)).to(torch.float32)
    w = torch.full((4096,), 1 / 255 / 0.26862954, dtype=torch.float32)
    b = torch.full((4096,), -0.48145466 / 0.26862954, dtype=torch.float32)
    out = vp.fma_fp32(x, w, b)
    for i in range(0, 4096, 97):
        exact = Fraction(float(x[i])) * Fraction(float(w[i])) + Fraction(float(b[i]))
        # The fp32 nearest the exact value: no fp32 neighbour of out is closer.
        value = Fraction(float(out[i]))
        for neighbour in (torch.nextafter(out[i], torch.tensor(-1e9)), torch.nextafter(out[i], torch.tensor(1e9))):
            assert abs(value - exact) <= abs(Fraction(float(neighbour)) - exact)


def test_fma_and_two_rounding_forms_differ_on_seeded_pixels():
    raw, processor = _seeded_affine()
    two = vp.affine_normalise(raw, processor, 3, torch.float32, "two_rounding")
    fma = vp.affine_normalise(raw, processor, 3, torch.float32, "fma")
    differ = int((two != fma).sum())
    assert differ > 0
    # Same formula, one rounding fewer: they differ by at most an ulp of the product (|x * w| < 4 here), which can be
    # many ulps of the result where x * w nearly cancels b.
    assert float((two - fma).abs().max()) <= 2.0**-21
    with pytest.raises(vp.ProbeRefusal, match="unknown normalisation form"):
        vp.affine_normalise(raw, processor, 3, torch.float32, "fused")


@require_vllm_module("vllm.model_executor.layers.fusion.mm_input_norm")
def test_two_rounding_form_is_forward_native():
    raw, processor = _seeded_affine()
    norm_class, _where = vp.sampler_input_norm_class()
    config = vp.tiny_config()
    native = vp.sampler_normalise(raw, processor, config, norm_class, torch.float32, "cpu")
    assert torch.equal(native, vp.affine_normalise(raw, processor, 3, torch.float32, "two_rounding"))
    assert vp.sampler_norm_form("cpu") == "two_rounding" and vp.sampler_norm_form("cuda") == "fma"


@pytest.mark.parametrize("rungs", ["a", "a,b"])
def test_stage0_names_each_sides_normalisation_form(tmp_path, rungs):
    out = tmp_path / "out.json"
    images = _images(tmp_path / "images", [(64, 64)])
    code = vp.main(["--stage", "0", "--model", "tiny", "--images", images, "--rungs", rungs, "--json", str(out)])
    result = json.loads(out.read_text())
    assert code == 0
    pixels = result["fields"]["pixel_values"]
    assert pixels["norm_form_trainer"] == ("two_rounding" if "b" in rungs else "processor")
    # The summary field names, at the top level and in pixel_values: strings.
    assert result["form_trainer"] == pixels["form_trainer"] == pixels["norm_form_trainer"]
    assert result["form_sampler"] == pixels["form_sampler"] == "two_rounding"
    if result["sampler"]["components"]["pixel_values"] is not None:
        assert pixels["norm_form_sampler"] == "two_rounding"
        assert "forward_native" in result["sampler"]["components"]["pixel_values"]
        assert set(result["sampler"]["norm_forms"]) == {"fma", "two_rounding", "processor"}


def test_rung_b_on_cuda_takes_the_fma_form(tmp_path, monkeypatch):
    seen = []
    real = vp.affine_normalise

    def spy(raw, processor, channels, dtype, form="two_rounding"):
        seen.append(form)
        return real(raw, processor, channels, dtype, form)

    monkeypatch.setattr(vp, "affine_normalise", spy)
    images = vp.load_images(_images(tmp_path / "images", [(32, 32)]))
    _pixels, _grids, how = vp.trainer_media("tiny", vp.tiny_config(), images, ["a", "b"], "cuda")
    assert seen == ["fma"] and "fma" in how


# ------------------------------------------------------------------------- fix 2: trainer keys vs loaded


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_unknown_trainer_key_refuses_by_name(tmp_path, monkeypatch):
    sampler = _sibling("test_vision_parity_sampler.py")
    sampler._sampler_on_cpu(monkeypatch)
    config = vp.tiny_config()
    trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    trainer.register_buffer("blocks.0.attn.extra_scale".replace(".", "_"), torch.ones(1))
    from arctic_platform.correctness.diagnostics import vision_parity_vllm as vv

    with pytest.raises(vp.ProbeRefusal, match="blocks_0_attn_extra_scale"):
        vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny")


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_trainer_key_vllm_skips_refuses_by_name(monkeypatch):
    from arctic_platform.correctness.diagnostics import vision_parity_vllm as vv

    tower = torch.nn.Linear(2, 2)
    # load_weights skipped a trainer bias silently: every tower parameter loaded, the trainer's extra key did not.
    with pytest.raises(vp.ProbeRefusal, match=r"trainer keys not loaded \['merger.norm.bias'\]"):
        vv.check_trainer_keys(tower, ["weight", "bias", "merger.norm.bias"], {"weight", "bias"})
    with pytest.raises(vp.ProbeRefusal, match=r"loaded names from no trainer key \['bias'\]"):
        vv.check_trainer_keys(tower, ["weight"], {"weight", "bias"})
    vv.check_trainer_keys(tower, ["weight", "bias"], {"weight", "bias"})


# --------------------------------------------------------------------------- fix 3: vLLM failures as reasons


def test_any_vllm_processor_failure_is_a_reason(tmp_path, monkeypatch):
    pytest.importorskip("vllm")  # without vLLM stage 0 says the package is missing, not the processor's error

    def broken(*_args, **_kwargs):
        raise ValueError("unrecognised processor config")

    monkeypatch.setattr(vp, "checkpoint_sampler_raw_patches", broken)
    monkeypatch.setattr(vp, "model_config", lambda _model: vp.tiny_config())
    monkeypatch.setattr(
        vp, "trainer_media", lambda *a, **k: (torch.zeros(16, 1536), torch.tensor([[1, 4, 4]]), "stand-in")
    )
    out = tmp_path / "out.json"
    images = _images(tmp_path / "images", [(64, 64)])
    code = vp.main(["--stage", "0", "--model", "org/ckpt", "--images", images, "--json", str(out)])
    result = json.loads(out.read_text())
    assert code == 0
    if result["sampler"]["vllm_package"]["available"] or any(
        result["sampler"].get(f"{n}_reason") is None for n in ("norm", "prompt", "mrope")
    ):
        assert "ValueError: unrecognised processor config" in result["sampler"]["processor_reason"]
        assert result["fields"]["pixel_values"]["equal_bf16"] is None


def test_rung_b_vllm_processor_failure_refuses_with_the_reason(monkeypatch):
    def broken(*_args, **_kwargs):
        raise KeyError("image_processor")

    monkeypatch.setattr(vp, "checkpoint_sampler_raw_patches", broken)
    config = SimpleNamespace(model_type="qwen3_5", vision_config=SimpleNamespace(in_channels=3))
    with pytest.raises(vp.ProbeRefusal, match="KeyError"):
        vp.checkpoint_trainer_media_rung_b("org/ckpt", config, [])


_FRESH_RUNG_B = """
import json, sys
sys.path.insert(0, sys.argv[1])
assert "vllm.engine.arg_utils" not in sys.modules
from arctic_platform.correctness.diagnostics import vision_parity as vp
code = vp.main(["--stage", "0", "--model", sys.argv[2], "--images", sys.argv[3], "--rungs", "a,b", "--json", sys.argv[4]])
import vllm.config
print(json.dumps({"code": code, "class": isinstance(vllm.config.ModelConfig, type)}))
"""


@require_vllm_module("vllm.model_executor.models.qwen3_5")
def test_rung_b_checkpoint_build_in_a_fresh_interpreter(tmp_path):
    """The sampler-side processor build replaces no vLLM name: in a fresh interpreter (vLLM's engine args not yet
    imported) rung b on a checkpoint runs, gives bf16-equal pixels, and ModelConfig is still the class."""
    import subprocess
    import sys

    stage0 = _sibling("test_vision_parity_stage0.py")
    stage0._tiny_qwen3_5_checkpoint(tmp_path / "ckpt", processor_files=True)
    images = _images(tmp_path / "images", [(64, 64)])
    out = tmp_path / "out.json"
    root = str(Path(vp.__file__).resolve().parents[3])
    run = subprocess.run(
        [sys.executable, "-c", _FRESH_RUNG_B, root, str(tmp_path / "ckpt"), images, str(out)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    status = json.loads(run.stdout.strip().splitlines()[-1])
    assert status == {"code": 0, "class": True}
    pixels = json.loads(out.read_text())["fields"]["pixel_values"]
    assert pixels["equal_bf16"] is True and pixels["max_ulp_fp32"] == 0


@require_vllm_module("vllm.model_executor.models.qwen3_5")
@pytest.mark.parametrize("rungs", ["a", "a,b"])
def test_a_value_error_from_vllms_config_is_named(tmp_path, monkeypatch, rungs):
    import vllm.config

    class BrokenModelConfig(vllm.config.ModelConfig):
        def __init__(self, *args, **kwargs):
            raise ValueError("unsupported processor config")

    stage0 = _sibling("test_vision_parity_stage0.py")
    stage0._tiny_qwen3_5_checkpoint(tmp_path / "ckpt", processor_files=True)
    images = _images(tmp_path / "images", [(64, 64)])
    monkeypatch.setattr(vllm.config, "ModelConfig", BrokenModelConfig)
    out = tmp_path / "out.json"
    code = vp.main(
        ["--stage", "0", "--model", str(tmp_path / "ckpt"), "--images", images, "--rungs", rungs, "--json", str(out)]
    )
    result = json.loads(out.read_text())
    named = [result.get("refused") or "", (result.get("sampler") or {}).get("processor_reason") or ""]
    assert code in (0, 2) and any("ValueError: unsupported processor config" in text for text in named)


@pytest.mark.parametrize("stage", [1, 2])
def test_a_model_whose_shipped_trainer_the_probe_cannot_drive_is_refused_by_name(tmp_path, monkeypatch, stage):
    """qwen4_exp's shipped trainer is Arctic's own model; the probe loads the Transformers one, so it refuses."""
    monkeypatch.setattr(vp, "model_config", lambda model: SimpleNamespace(model_type="qwen4_exp"))
    out = tmp_path / "out.json"
    images = _images(tmp_path / "images", [(64, 64)])
    code = vp.main(["--stage", str(stage), "--model", "some/qwen4-exp", "--images", str(images), "--json", str(out)])
    result = json.loads(out.read_text())
    assert code == 2 and "qwen4_exp's shipped trainer is Arctic's own model" in result["refused"]
    vp.refuse_undriven_trainer(SimpleNamespace(model_type="qwen4_exp"), 0)  # stage 0 runs no trainer model


def test_a_setup_value_error_from_shipped_code_is_a_recorded_refusal(tmp_path, monkeypatch):
    from arctic_platform.model.implementations.moe import vlm

    def run(args):
        vlm.run_frozen_vision_in_fp32(torch.nn.Linear(2, 2))  # shipped: "has no vision tower"

    monkeypatch.setattr(vp, "run", run)
    out = tmp_path / "out.json"
    argv = [
        "--stage",
        "1",
        "--model",
        "tiny",
        "--images",
        str(_images(tmp_path / "images", [(64, 64)])),
        "--json",
        str(out),
    ]
    assert vp.main(argv) == 2
    assert "the shipped code refused the setup" in json.loads(out.read_text())["refused"]

    def broken(args):
        raise ValueError("a probe bug")

    monkeypatch.setattr(vp, "run", broken)
    with pytest.raises(ValueError, match="a probe bug"):  # not shipped code: a crash, not a refusal
        vp.main(argv)


def test_rung_e_on_a_tower_the_shipped_trainer_refuses_is_a_probe_refusal(monkeypatch):
    from arctic_platform.correctness.diagnostics import vision_swap
    from arctic_platform.model.implementations.moe import vlm

    def refuse(model):
        raise ValueError("fp32_vision runs only the vision towers ARCTIC_FP32_VISION covers")

    monkeypatch.setattr(vlm, "run_frozen_vision_in_fp32", refuse)
    lm = SimpleNamespace(model=SimpleNamespace(visual=torch.nn.Linear(2, 2).to(torch.bfloat16)))
    with pytest.raises(vp.ProbeRefusal, match="rung e: the shipped fp32_vision refuses"):
        vision_swap.apply_trainer_rungs(lm, torch.zeros(0, 3), "cpu", ("a", "e"))
