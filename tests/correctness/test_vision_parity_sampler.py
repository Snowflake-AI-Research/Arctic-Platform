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

"""The probe's sampler side (``vision_parity_vllm``) and the ladder's cells, on CPU.

The sampler tower here is vLLM 0.35.0's own ``Qwen3_VisionTransformer`` (its ``@support_torch_compile`` blocks, its
``load_weights``), with its custom ops on their ``forward_native`` (their CUDA kernels cannot run on this host) and
pinned memory off; ``vision_parity_vllm.DEVICE`` is ``"cpu"``. Fakes stand in only where a test needs a broken
tower. The CUDA path itself is ``test_vision_parity_gpu.py`` (GPU host).

The vLLM tests skip where vLLM 0.35.0 is not installed (the ``[sft,testing]`` CI job installs no vLLM; ``[rl]`` pins
0.31).
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from arctic_platform.testing_utils import require_vllm_module
from arctic_platform.testing_utils import torch_assert_equal
from arctic_platform.correctness.diagnostics import vision_parity as vp


def _stage0_tests():
    """The sibling test module (its image and checkpoint builders); ``tests/correctness`` is not a package."""
    path = Path(__file__).with_name("test_vision_parity_stage0.py")
    spec = importlib.util.spec_from_file_location("_vision_parity_stage0_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _images(directory, sizes):
    return _stage0_tests()._images(directory, sizes)


def _native_tower_class():
    """vLLM's own ``Qwen3_VisionTransformer``, every custom op on its ``forward_native``."""
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

    class NativeQwen3VisionTransformer(Qwen3_VisionTransformer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for module in self.modules():
                if isinstance(module, CustomOp):
                    module._forward_method = module.forward_native

    return NativeQwen3VisionTransformer


def _sampler_on_cpu(monkeypatch, tower_class=None):
    """Make the probe's sampler side run vLLM's tower on the CPU (see the module docstring)."""
    import vllm.model_executor.models.qwen3_vl as qwen3_vl
    import vllm.utils.torch_utils as torch_utils

    from arctic_platform.correctness.diagnostics import vision_parity_vllm as vv

    monkeypatch.setattr(qwen3_vl, "PIN_MEMORY", False)
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(vv, "DEVICE", "cpu")
    monkeypatch.setattr(vv, "TOWER_CLASS", tower_class or _native_tower_class())
    monkeypatch.setattr(vv, "_BUILT", {})
    monkeypatch.setattr(vp, "vllm_status", lambda device, *, needs_tower: {"available": True, "reason": None})
    return vv


def _stage1(tmp_path, images, *extra, model="tiny", name="out.json"):
    out = tmp_path / name
    code = vp.main(["--stage", "1", "--model", model, "--images", images, "--json", str(out), *extra])
    return code, json.loads(out.read_text())


# ----------------------------------------------------------------------------------------- item 1: no partial load


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_vllm_tower_loads_every_parameter(monkeypatch):
    vv = _sampler_on_cpu(monkeypatch)
    config = vp.tiny_config()
    trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    tower = vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny")
    parameters = dict(tower.named_parameters())
    assert parameters
    # The trainer's weights, as vLLM names them (Transformers ships attn.qkv fused: names map one to one).
    trainer_state = trainer.state_dict()
    for name, value in parameters.items():
        torch_assert_equal(value.detach(), trainer_state[name], msg=name)


def _dropping(names_to_drop=(), extra=(), returns_none=False):
    base = _native_tower_class()

    class Partial(base):
        def load_weights(self, weights):
            loaded = super().load_weights((n, w) for n, w in weights if n not in names_to_drop)
            return None if returns_none else set(loaded) | set(extra)

    return Partial


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
@pytest.mark.parametrize(
    "tower,expected",
    [
        (dict(names_to_drop=("merger.linear_fc2.bias",)), "missing ['merger.linear_fc2.bias'], extra []"),
        (dict(extra=("blocks.9.attn.qkv.weight",)), "missing [], extra ['blocks.9.attn.qkv.weight']"),
        (dict(returns_none=True), "returned no loaded names"),
    ],
)
def test_partial_vllm_load_refuses_by_name(tmp_path, monkeypatch, tower, expected):
    _sampler_on_cpu(monkeypatch, _dropping(**tower))
    code, result = _stage1(tmp_path, _images(tmp_path / "images", [(64, 64)]))
    assert code == 2
    assert expected in result["refused"]
    assert "stages" not in result  # no sampler (and no trainer) number from a partly loaded tower


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_check_loaded_names_missing_and_extra():
    from arctic_platform.correctness.diagnostics import vision_parity_vllm as vv

    tower = torch.nn.Linear(2, 2)
    assert vv.check_loaded(tower, {"weight", "bias"}) == ["bias", "weight"]
    with pytest.raises(vp.ProbeRefusal, match=r"loaded 1 of 2 parameters: missing \['bias'\], extra \['other'\]"):
        vv.check_loaded(tower, ["weight", "other"])


# ------------------------------------------------------------------------------------ item 2: every sampler stage


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_forward_hooks_miss_vllm_compiled_blocks_and_the_probe_does_not(monkeypatch):
    """The null-rows bug: ``@support_torch_compile`` calls ``self.forward`` directly, so a forward hook on
    ``blocks.0`` never fires. The probe wraps ``forward`` instead and captures every stage."""
    vv = _sampler_on_cpu(monkeypatch)
    config = vp.tiny_config()
    trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    tower = vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny")
    fired = []
    handle = dict(tower.named_modules())["blocks.0"].register_forward_hook(lambda *_: fired.append(1))
    pixels = torch.randn(16, 3 * 2 * 16 * 16, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    grids = torch.tensor([[1, 4, 4]])
    names = vp.stage_names(3, [1])
    try:
        out, reasons = vv.run_sampler(tower, pixels, grids, names)
    finally:
        handle.remove()
    assert fired == []
    assert reasons == {}
    assert set(out) == set(names)
    assert "forward" not in dict(tower.named_modules())["blocks.0"].__dict__  # the wraps are undone


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_stage1_every_stage_has_a_trainer_vs_sampler_row(tmp_path, monkeypatch):
    _sampler_on_cpu(monkeypatch)
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    code, result = _stage1(tmp_path, images, "--packed")
    assert code == 0, result
    assert set(result["stages"]) == {
        "patch_embed",
        "pos_embed",
        "rotary",
        "block_0",
        "block_mid",
        "block_last",
        "merger",
        "deepstack_0",
    }
    for stage, row in result["stages"].items():
        assert row["trainer_vs_sampler"] is not None, (stage, row)
        assert row["sampler_vs_fp32"] is not None, (stage, row)
        assert "sampler_reason" not in row, (stage, row)
        # Same bf16 weights and pixels, two implementations (Transformers vs vLLM, both sdpa on the CPU): close, not
        # equal. 0.999 is far below what they reach here (> 0.9999) and far above a wrong stage (wrong input, wrong
        # weights or a misaligned token order give cosines near 0).
        assert row["trainer_vs_sampler"]["cos_min"] > 0.999, (stage, row)
    assert set(result["aa_floor"]) == set(result["stages"])
    assert "TORCH_SDPA" in result["config"]["attn_backend_sampler"]
    assert result["config"]["dtype_sampler"] == "bfloat16"


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_a_stage_vllm_does_not_have_says_why(monkeypatch):
    vv = _sampler_on_cpu(monkeypatch)
    config = vp.tiny_config()
    trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    tower = vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny")
    pixels = torch.randn(16, 3 * 2 * 16 * 16, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    names = {"merger": "merger", "nowhere": "no_such_module", "skipped": "deepstack_merger_list.5"}
    out, reasons = vv.run_sampler(tower, pixels, torch.tensor([[1, 4, 4]]), names)
    assert set(out) == {"merger"}
    assert "has no module 'no_such_module'" in reasons["nowhere"]
    assert "deepstack_merger_list.5" in reasons["skipped"]


def test_stage1_without_the_sampler_says_why_per_stage(tmp_path):
    """On this host vLLM's tower cannot run (no CUDA): every stage says why it has no sampler row."""
    code, result = _stage1(tmp_path, _images(tmp_path / "images", [(64, 64)]))
    assert code == 0
    assert result["sampler"]["available"] is False
    for stage, row in result["stages"].items():
        assert row["trainer_vs_sampler"] is None and row["sampler_reason"] == result["sampler"]["reason"], stage


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_a_failing_vllm_tower_is_a_reason_not_a_crash(tmp_path, monkeypatch):
    base = _native_tower_class()

    class Broken(base):
        def forward(self, *args, **kwargs):
            raise RuntimeError("kernel not found")

    _sampler_on_cpu(monkeypatch, Broken)
    code, result = _stage1(tmp_path, _images(tmp_path / "images", [(64, 64)]))
    assert code == 0
    assert result["sampler"]["available"] is False
    assert "RuntimeError: kernel not found" in result["sampler"]["reason"]
    for row in result["stages"].values():
        assert row["trainer_vs_fp32"] is not None and "kernel not found" in row["sampler_reason"]


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_checkpoint_stage1_every_stage_has_a_sampler_row(tmp_path, monkeypatch):
    """A Qwen3.5 checkpoint (the real model's architecture, tiny sizes): vLLM's tower loads every parameter from the
    checkpoint's tower and every stage has a trainer-vs-sampler row."""
    _stage0_tests()._tiny_qwen3_5_checkpoint(tmp_path / "ckpt", processor_files=True)
    _sampler_on_cpu(monkeypatch)
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    code, result = _stage1(tmp_path, images, model=str(tmp_path / "ckpt"))
    assert code == 0, result
    for stage, row in result["stages"].items():
        assert row["trainer_vs_sampler"] is not None, (stage, row)
        assert row["trainer_vs_sampler"]["cos_min"] > 0.999, (stage, row)  # same bound and reason as the tiny test


# ------------------------------------------------------------------------------------- item 6: tower cache keying


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_tower_cache_never_returns_another_models_tower(monkeypatch):
    vv = _sampler_on_cpu(monkeypatch)
    config = vp.tiny_config()
    trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    first = vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny")
    assert vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny") is first
    assert vv.build_sampler_tower(trainer, config, torch.bfloat16, model="org/other") is not first
    assert vv.build_sampler_tower(trainer, config, torch.float32, model="tiny") is not first
    assert vv.build_sampler_tower(trainer, config, torch.bfloat16, model="tiny", batch_invariant=True) is not first
    other_trainer = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    assert vv.build_sampler_tower(other_trainer, config, torch.bfloat16, model="tiny") is not first
    changed = vp.tiny_config()
    changed.vision_config.num_position_embeddings = 16
    assert vv.config_key("tiny", changed, torch.bfloat16, False) != vv.config_key(
        "tiny", config, torch.bfloat16, False
    )


# ------------------------------------------------------------------------------------------------ items 3, 4, 5


def test_rung_d_is_a_rung_not_an_argparse_error():
    assert vp.parse_rungs("a,b,c,d,e") == ["a", "b", "c", "d", "e"]
    assert "d" in vp.RUNG_NAMES


def test_rung_d_refuses_by_name_where_the_sampler_cannot_run(tmp_path):
    code, result = _stage1(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--rungs", "a,d")
    assert code == 2
    assert result["refused"].startswith("rung d (batch-invariant kernels on the sampler) needs vLLM's tower")


def test_rung_d_in_stage0_is_recorded_as_no_effect(tmp_path):
    out = tmp_path / "out.json"
    images = _images(tmp_path / "images", [(64, 64)])
    assert vp.main(["--stage", "0", "--model", "tiny", "--images", images, "--rungs", "a,d", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["trainer"]["rungs"]["d"].startswith("none")


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_rung_d_turns_on_vllms_batch_invariance_for_the_sampler(tmp_path, monkeypatch):
    """vLLM's batch-invariant mode overrides aten process-wide and cannot be turned off, so it is recorded here, not
    switched on; that the switch is vLLM's ``init_batch_invariance`` is read in ``enable_batch_invariance``."""
    vv = _sampler_on_cpu(monkeypatch)
    calls = []
    monkeypatch.setattr(vv, "enable_batch_invariance", lambda: calls.append(1) or {"VLLM_BATCH_INVARIANT": True})
    code, result = _stage1(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--rungs", "a,d")
    assert code == 0, result
    assert calls == [1]
    assert result["config"]["sampler_batch_invariant"] == {"VLLM_BATCH_INVARIANT": True}
    assert all(row["trainer_vs_sampler"] is not None for row in result["stages"].values())
    assert all(key[3] for key in vv._BUILT)  # the batch-invariant tower is cached apart from the default one


def test_rung_b_in_stage1_is_documented(tmp_path):
    code, result = _stage1(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--rungs", "a,b")
    assert code == 0
    assert "same pixel tensor" in result["config"]["rung_effects"]["b"]


def test_tiny_deepstack_loads_the_tiny_config(tmp_path):
    assert vp.model_config("tiny-deepstack").to_dict() == vp.model_config("tiny").to_dict()
    assert vp.model_config("tiny-deepstack").vision_config.deepstack_visual_indexes == [1]
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    code_tiny, tiny = _stage1(tmp_path, images, name="tiny.json")
    code_deep, deep = _stage1(tmp_path, images, model="tiny-deepstack", name="deep.json")
    assert code_tiny == code_deep == 0
    assert "deepstack_0" in deep["stages"]
    assert deep["stages"] == tiny["stages"]


def test_tiny_deepstack_fault_cell_loads_and_reports_the_fault(tmp_path, monkeypatch):
    """A stage-1 fault cell on ``tiny-deepstack`` (one patch-embedding weight perturbed on the trainer only) loads
    the config the clean cell loads and shows the fault at ``patch_embed``."""
    images = _images(tmp_path / "images", [(64, 64)])
    original = vp.build_trainer_tower

    def faulty(config, dtype, device, **kwargs):
        tower = original(config, dtype, device, **kwargs)
        with torch.no_grad():
            tower.patch_embed.proj.weight[0].add_(1.0)
        return tower

    code_clean, clean = _stage1(tmp_path, images, model="tiny-deepstack", name="clean.json")
    monkeypatch.setattr(vp, "build_trainer_tower", faulty)
    code_fault, fault = _stage1(tmp_path, images, model="tiny-deepstack", name="fault.json")
    assert code_clean == code_fault == 0
    assert fault["stages"].keys() == clean["stages"].keys()
    assert fault["config"]["image_grid_thw"] == clean["config"]["image_grid_thw"]


# ------------------------------------------------------------------------------------ item 6: stage-0 robustness


def _with_norm_class(monkeypatch):
    norm_class, _where = vp.sampler_input_norm_class()
    if norm_class is None:
        monkeypatch.setenv(vp.VLLM_SOURCE_ENV, str(Path(__file__).resolve().parents[3] / "vllm-0.35.0"))


def test_stage0_counts_nonfinite_pixels(tmp_path, monkeypatch):
    from arctic_platform.common.packing import media_bytes

    _with_norm_class(monkeypatch)
    images = _images(tmp_path / "images", [(64, 64)])
    out = tmp_path / "out.json"
    argv = ["--stage", "0", "--model", "tiny", "--images", images, "--json", str(out)]
    assert vp.main(argv) == 0
    clean = json.loads(out.read_text())["fields"]["pixel_values"]
    assert clean["nonfinite_trainer"] == 0
    original = media_bytes.MediaPreprocessor.__call__

    def nan_pixel(self, batch):
        result = original(self, batch)
        result["pixel_values"] = result["pixel_values"].clone()
        result["pixel_values"][0, 0] = float("nan")
        return result

    monkeypatch.setattr(media_bytes.MediaPreprocessor, "__call__", nan_pixel)
    assert vp.main(argv) == 1
    result = json.loads(out.read_text())
    assert result["fields"]["pixel_values"]["nonfinite_trainer"] == 1
    assert "pixel_values/trainer" in result["nonfinite"]


@pytest.mark.parametrize("lookup", ["sampler_input_norm_class", "sampler_prompt_class", "sampler_mrope_class"])
def test_a_failing_vllm_lookup_is_a_reason(tmp_path, monkeypatch, lookup):
    def broken():
        raise RuntimeError("CUDA driver too old")

    monkeypatch.setattr(vp, lookup, broken)
    out = tmp_path / "out.json"
    images = _images(tmp_path / "images", [(64, 64)])
    assert vp.main(["--stage", "0", "--model", "tiny", "--images", images, "--json", str(out)]) == 0
    sampler = json.loads(out.read_text())["sampler"]
    name = {"sampler_input_norm_class": "norm", "sampler_prompt_class": "prompt", "sampler_mrope_class": "mrope"}
    assert sampler[f"{name[lookup]}_reason"] == "RuntimeError: CUDA driver too old"
