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

"""The vision parity probe's CLI and stage 0 on CPU, with the tiny model."""

import json

import pytest
import torch

from arctic_platform.testing_utils import require_vllm_module
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal
from arctic_platform.correctness.diagnostics import vision_parity as vp

STAGE0_FIELDS = {
    "pixel_values",
    "image_grid_thw",
    "placeholder_ids",
    "prompt_ids",
    "mrope_position_ids",
    "rope_deltas",
}


def _images(directory, sizes):
    from PIL import Image as image

    directory.mkdir()
    generator = torch.Generator().manual_seed(0)
    for index, (width, height) in enumerate(sizes):
        pixels = torch.randint(0, 256, (height, width, 3), generator=generator, dtype=torch.uint8).numpy()
        image.fromarray(pixels).save(directory / f"{index:02d}.png")
    return str(directory)


def test_rungs_are_parsed_and_checked():
    assert vp.parse_rungs("a,b,c,e") == ["a", "b", "c", "e"]
    assert vp.parse_rungs("") == []
    with pytest.raises(Exception, match="unknown rungs"):
        vp.parse_rungs("a,x")
    assert vp.parse_rungs("a,b,c,d,e") == ["a", "b", "c", "d", "e"]


def test_later_turns_carry_images():
    grids = torch.tensor([[1, 4, 4], [1, 4, 6], [1, 2, 2]])
    ids = vp.build_prompt(grids, 2, 3)
    assert ids.count(vp.TINY_IMAGE_TOKEN) == 4 + 6 + 1
    first_turn_end = ids.index(21)
    assert vp.TINY_IMAGE_TOKEN not in ids[:first_turn_end]
    with pytest.raises(vp.ProbeRefusal, match="prompt-turns"):
        vp.build_prompt(grids, 2, 0)


def test_trainer_positions_advance_past_each_image():
    grids = torch.tensor([[1, 4, 6]])
    ids = [1, 2] + [vp.TINY_VISION_START] + [vp.TINY_IMAGE_TOKEN] * 6 + [vp.TINY_VISION_END, 3]
    positions, delta = vp.trainer_positions(ids, grids, 2)
    assert positions.shape == (3, len(ids))
    image = positions[:, 3:9]
    assert image[0].tolist() == [3] * 6
    assert image[1].tolist() == [3, 3, 3, 4, 4, 4]
    assert image[2].tolist() == [3, 4, 5, 3, 4, 5]
    # Text after the image resumes at start + max(h, w) / merge = 3 + 3.
    assert positions[:, 9].tolist() == [6, 6, 6]
    assert delta == int(positions.max()) + 1 - len(ids)


@require_vllm_module("vllm.model_executor.models.qwen3_vl")
def test_sampler_positions_match_trainer_when_vllm_is_importable():
    config = vp.tiny_config()
    grids = torch.tensor([[1, 4, 4], [1, 6, 4]])
    ids = vp.build_prompt(grids, 2, 3)
    t_pos, t_delta = vp.trainer_positions(ids, grids, 2)
    s_pos, s_delta = vp.sampler_positions(ids, grids, config)
    torch_assert_equal(t_pos, s_pos)
    assert t_delta == s_delta


@pytest.mark.parametrize("turns", [1, 3])
def test_stage0_cpu_json(tmp_path, turns):
    images = _images(tmp_path / "images", [(64, 64), (96, 64), (80, 112)])
    out = tmp_path / "out.json"
    code = vp.main(
        ["--stage", "0", "--model", "tiny", "--images", images, "--prompt-turns", str(turns), "--json", str(out)]
    )
    result = json.loads(out.read_text())
    assert code == 0, result
    assert result["stage"] == 0 and result["model"] == "tiny"
    assert set(result["fields"]) == STAGE0_FIELDS
    assert "torch" in result["versions"]
    grids = torch.tensor(result["trainer"]["image_grid_thw"])
    assert grids.shape == (3, 3)
    assert (grids[:, 1:] % 2 == 0).all()
    count = int((grids[:, 0] * (grids[:, 1] // 2) * (grids[:, 2] // 2)).sum())
    assert result["fields"]["placeholder_ids"]["count_trainer"] == count
    sampler = result["sampler"]
    if sampler.get("components", {}).get("image_grid_thw"):
        # The sampler side processed the images on its own: same grids, never copied from the trainer.
        assert result["fields"]["image_grid_thw"]["equal"] is True
        assert sampler["image_grid_thw"] == result["trainer"]["image_grid_thw"]
    else:
        assert result["fields"]["image_grid_thw"]["equal"] is None
    if sampler.get("components", {}).get("prompt_ids"):
        assert result["fields"]["prompt_ids"]["equal"] is True
        placeholders = result["fields"]["placeholder_ids"]
        assert placeholders["count_sampler"] == count and placeholders["positions_equal"] is True
    else:
        assert result["fields"]["prompt_ids"]["equal"] is None
        assert result["fields"]["placeholder_ids"]["count_sampler"] is None
    if sampler.get("components", {}).get("pixel_values"):
        assert result["fields"]["pixel_values"]["dtype_sampler"] == "bfloat16"
        assert isinstance(result["fields"]["pixel_values"]["equal_bf16"], bool)
    else:
        assert result["fields"]["pixel_values"]["dtype_sampler"] is None
    if sampler.get("components", {}).get("mrope_position_ids"):
        assert result["fields"]["mrope_position_ids"] == {"equal": True, "first_diff": None}
        assert result["fields"]["rope_deltas"]["equal"] is True
    else:
        # Neither the vllm package nor a vLLM source tree: the M-RoPE comparison stays null.
        assert sampler["available"] is False and sampler["reason"]
        assert result["fields"]["mrope_position_ids"]["equal"] is None


def test_missing_images_refused_by_name(tmp_path):
    out = tmp_path / "out.json"
    (tmp_path / "empty").mkdir()
    code = vp.main(["--stage", "0", "--model", "tiny", "--images", str(tmp_path / "empty"), "--json", str(out)])
    assert code == 2
    assert "holds no image" in json.loads(out.read_text())["refused"]


def test_stage1_cpu_trainer_side(tmp_path):
    """Stage 1 on CPU: every stage has its trainer-vs-fp32 metrics; the sampler's rows are null, said why."""
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    out = tmp_path / "out.json"
    code = vp.main(
        ["--stage", "1", "--model", "tiny", "--images", images, "--packed", "--rungs", "a,b", "--json", str(out)]
    )
    result = json.loads(out.read_text())
    assert code == 0, result
    expected = {"patch_embed", "pos_embed", "rotary", "block_0", "block_mid", "block_last", "merger", "deepstack_0"}
    assert set(result["stages"]) == expected
    for row in result["stages"].values():
        metrics = row["trainer_vs_fp32"]
        assert set(metrics) == {"rel_l2", "cos_min", "cos_p1", "bits_diff_frac", "max_abs", "nonfinite"}
        assert metrics["cos_min"] > 0.9
    assert result["config"]["rungs"] == ["a", "b"]
    assert result["config"]["dtype_trainer"] == "bfloat16"
    assert result["sampler"]["available"] is False and result["sampler"]["reason"]
    assert all(row["trainer_vs_sampler"] is None for row in result["stages"].values())


def test_grid_not_divisible_by_merge_refused_by_name():
    from arctic_platform.common.packing import MediaBatchError

    ids = [1] + [vp.TINY_IMAGE_TOKEN] * 3 + [2]
    with pytest.raises(MediaBatchError, match="does not divide by spatial_merge_size"):
        vp.trainer_positions(ids, torch.tensor([[1, 3, 4]]), 2)


def _vllm_source():
    import importlib.util
    import os
    from pathlib import Path

    # These tests run vLLM 0.35.0's own code from its source files, so they need that tree: ARCTIC_VLLM_SOURCE, or an
    # installed vllm package (found without importing it). CI's [sft,testing] job installs no vLLM and [rl] pins 0.31
    # (tests/AGENTS.md), so CI runs them only where one of the two is present; the skip says which is missing.
    # There is no require_* decorator for a source tree, hence the skip here.
    source = os.environ.get(vp.VLLM_SOURCE_ENV)
    if not source:
        spec = importlib.util.find_spec("vllm")
        source = str(Path(spec.origin).parent.parent) if spec is not None and spec.origin else None
    if not source or not (Path(source) / "vllm" / "model_executor" / "models" / "qwen3_vl.py").is_file():
        pytest.skip(f"set {vp.VLLM_SOURCE_ENV} to a vLLM {vp.VLLM_VERSION} source tree (or install vllm)")
    return source


@pytest.mark.parametrize(
    "grids,turns",
    [
        ([[1, 4, 4]], 1),
        ([[1, 4, 4], [1, 6, 4], [1, 2, 8]], 1),
        ([[1, 4, 4], [1, 6, 4], [1, 2, 8]], 3),
        ([[1, 10, 6], [1, 4, 14]], 2),
    ],
)
def test_trainer_mrope_matches_vllm_source(grids, turns):
    """Arctic's ``mrope_position_ids`` against vLLM 0.35.0's own ``_get_mrope_input_positions``, run from source."""
    model_class = vp.vllm_source_mrope(_vllm_source())
    config = vp.tiny_config()
    grids = torch.tensor(grids)
    ids = vp.build_prompt(grids, 2, turns)
    t_pos, t_delta = vp.trainer_positions(ids, grids, 2)
    s_pos, s_delta = vp.sampler_positions(ids, grids, config, model_class)
    assert vp.first_diff(t_pos, s_pos) is None
    assert t_delta == s_delta


def test_vllm_source_input_norm_is_its_affine_formula():
    """vLLM's own ``FusedMMInputNorm.forward_native``, run from source: fp32 ``x * rescale / std - mean / std``."""
    norm_class = vp.vllm_source_input_norm(_vllm_source())
    norm = norm_class(image_mean=[0.5, 0.4, 0.3], image_std=[0.5, 0.25, 0.2], rescale_factor=1 / 255, channel=3)
    raw = torch.randint(0, 256, (6, 3 * 2 * 4 * 4), generator=torch.Generator().manual_seed(0)).float()
    out = norm.forward_native(raw, torch.float32)
    x = raw.reshape(6, 3, -1)
    weight = (1 / 255) / torch.tensor([0.5, 0.25, 0.2])
    bias = -torch.tensor([0.5, 0.4, 0.3]) / torch.tensor([0.5, 0.25, 0.2])
    torch_assert_equal(out, (x * weight.view(1, 3, 1) + bias.view(1, 3, 1)).reshape(6, -1))
    assert norm.forward_native(raw, torch.bfloat16).dtype == torch.bfloat16


def test_stage0_pixels_differ_only_at_grey_127(tmp_path, monkeypatch):
    """Every grey level 0-255: the trainer's CPU ``(x / 255 - 0.5) / 0.5`` and vLLM's ``x * (2 / 255) - 1`` round to
    the same bf16 except at 127, where vLLM's form cancels to about -1/255 and lands one bf16 step away."""
    from PIL import Image as image

    monkeypatch.setenv(vp.VLLM_SOURCE_ENV, _vllm_source())
    directory = tmp_path / "grey"
    directory.mkdir()
    grey = torch.arange(256, dtype=torch.uint8).repeat_interleave(16).reshape(64, 64)
    image.fromarray(grey[:, :, None].expand(64, 64, 3).contiguous().numpy()).save(directory / "grey.png")
    config = vp.tiny_config()
    images = vp.load_images(str(directory))
    trainer, _grids, _how = vp.trainer_media("tiny", config, images)
    norm_class, _where = vp.sampler_input_norm_class()
    sampler, _ = vp.sampler_pixels(config, images, norm_class, torch.bfloat16)
    raw = vp._image_processor(config)(images=images, return_tensors="pt", do_rescale=False, do_normalize=False)
    raw = raw["pixel_values"]
    assert sorted(set(raw.int().flatten().tolist())) == list(range(256))
    differ = trainer.to(torch.bfloat16) != sampler
    assert sorted(set(raw[differ].int().tolist())) == [127]

    out = tmp_path / "out.json"
    assert vp.main(["--stage", "0", "--model", "tiny", "--images", str(directory), "--json", str(out)]) == 0
    result = json.loads(out.read_text())
    pixels = result["fields"]["pixel_values"]
    assert pixels["equal_bf16"] is False and pixels["dtype_sampler"] == "bfloat16"
    assert pixels["max_ulp_fp32"] > 0
    assert result["sampler"]["pixel_values_bf16_mismatches"] == int(differ.sum())


def test_unloadable_model_refused_by_name(tmp_path):
    images = _images(tmp_path / "images", [(64, 64)])
    out = tmp_path / "out.json"
    missing = str(tmp_path / "no-such-checkpoint")
    assert vp.main(["--stage", "0", "--model", missing, "--images", images, "--json", str(out)]) == 2
    assert "could not load the config" in json.loads(out.read_text())["refused"]


@pytest.mark.parametrize("turns", [1, 3])
def test_vllm_prompt_update_expands_like_the_trainer(turns):
    """vLLM 0.35.0's own ``_get_prompt_updates`` (from source) gives each image ``grid.prod() / merge**2`` tokens."""
    processor_class = vp.vllm_source_prompt_updates(_vllm_source())
    config = vp.tiny_config()
    grids = torch.tensor([[1, 4, 4], [1, 6, 4], [1, 2, 8]])
    ids = vp.sampler_prompt(processor_class, config, grids, turns)
    assert ids == vp.build_prompt(grids, 2, turns)
    assert ids.count(vp.TINY_IMAGE_TOKEN) == 4 + 6 + 4


def test_rungs_default_and_none():
    args = vp.parser().parse_args(["--stage", "0", "--model", "tiny", "--images", ".", "--json", "x"])
    assert args.rungs == ["a"]
    assert vp.parse_rungs("none") == []


def test_tensor_metrics_is_the_contract_metrics():
    x = torch.randn(8, 4, generator=torch.Generator().manual_seed(1))
    assert vp.tensor_metrics(x, x) == {
        "rel_l2": 0.0,
        "cos_min": 1.0,
        "cos_p1": 1.0,
        "bits_diff_frac": 0.0,
        "max_abs": 0.0,
        "nonfinite": 0,
    }


def test_rung_e_trainer_tower_is_bitwise_its_fp32_reference(tmp_path):
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    out = tmp_path / "out.json"
    assert vp.main(["--stage", "1", "--model", "tiny", "--images", images, "--rungs", "a,e", "--json", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["config"]["dtype_trainer"] == "float32"
    for row in result["stages"].values():
        assert row["trainer_vs_fp32"]["bits_diff_frac"] == 0.0


def test_rung_a_switch_changes_the_trainer_position_embedding(tmp_path):
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    rows = {}
    for rungs in ("none", "a"):
        out = tmp_path / f"{rungs}.json"
        assert (
            vp.main(["--stage", "1", "--model", "tiny", "--images", images, "--rungs", rungs, "--json", str(out)]) == 0
        )
        rows[rungs] = json.loads(out.read_text())
    assert rows["none"]["config"]["rungs"] == [] and rows["a"]["config"]["rungs"] == ["a"]
    assert rows["none"]["config"]["dtype_trainer"] == "bfloat16"
    assert (
        rows["none"]["stages"]["pos_embed"]["trainer_vs_fp32"] != rows["a"]["stages"]["pos_embed"]["trainer_vs_fp32"]
    )


def test_rung_b_makes_trainer_pixels_bitwise_vllm(tmp_path, monkeypatch):
    norm_class, _where = vp.sampler_input_norm_class()
    if norm_class is None:
        monkeypatch.setenv(vp.VLLM_SOURCE_ENV, _vllm_source())
    images = _images(tmp_path / "images", [(64, 64), (96, 64), (80, 112)])
    out = tmp_path / "out.json"
    assert vp.main(["--stage", "0", "--model", "tiny", "--images", images, "--rungs", "a,b", "--json", str(out)]) == 0
    pixels = json.loads(out.read_text())["fields"]["pixel_values"]
    assert pixels["equal_bf16"] is True and pixels["max_ulp_fp32"] == 0


def test_stage0_reports_trainer_side_pixel_change_and_dropped_image(tmp_path, monkeypatch):
    """The trainer side runs Arctic's MediaPreprocessor: a change or a dropped image there shows in stage 0."""
    from arctic_platform.common.packing import media_bytes

    norm_class, _where = vp.sampler_input_norm_class()
    if norm_class is None:
        monkeypatch.setenv(vp.VLLM_SOURCE_ENV, _vllm_source())
    images = _images(tmp_path / "images", [(64, 64), (96, 64), (80, 112)])
    out = tmp_path / "out.json"
    argv = ["--stage", "0", "--model", "tiny", "--images", images, "--rungs", "a,b", "--json", str(out)]
    original = media_bytes.MediaPreprocessor.__call__

    def changed(self, batch):
        result = original(self, batch)
        result["pixel_values"] = result["pixel_values"].clone()
        result["pixel_values"][0, 0] += 0.25
        return result

    def dropped(self, batch):
        return original(self, {**batch, "image_bytes": list(batch["image_bytes"])[:-1]})

    assert vp.main(argv) == 0
    assert json.loads(out.read_text())["fields"]["pixel_values"]["equal_bf16"] is True
    monkeypatch.setattr(media_bytes.MediaPreprocessor, "__call__", changed)
    assert vp.main(argv) == 0
    assert json.loads(out.read_text())["fields"]["pixel_values"]["equal_bf16"] is False
    monkeypatch.setattr(media_bytes.MediaPreprocessor, "__call__", dropped)
    assert vp.main(argv) == 0
    fields = json.loads(out.read_text())["fields"]
    assert fields["image_grid_thw"]["equal"] is False
    assert fields["placeholder_ids"]["count_trainer"] < fields["placeholder_ids"]["count_sampler"]


def test_rung_e_tower_carries_the_bf16_rounded_weights():
    """Rung e changes the arithmetic dtype only: the fp32 tower's weights are the bf16 tower's, upcast."""
    config = vp.tiny_config()
    bf16 = vp.build_trainer_tower(config, torch.bfloat16, "cpu").state_dict()
    fp32 = vp.build_trainer_tower(config, torch.float32, "cpu").state_dict()
    assert bf16.keys() == fp32.keys()
    for name, value in fp32.items():
        assert value.dtype == torch.float32, name
        torch_assert_equal(value, bf16[name].to(torch.float32), msg=name)


def test_stage0_json_says_what_ran(tmp_path):
    images = _images(tmp_path / "images", [(64, 64)])
    out = tmp_path / "out.json"
    assert vp.main(["--stage", "0", "--model", "tiny", "--images", images, "--json", str(out)]) == 0
    sampler = json.loads(out.read_text())["sampler"]
    assert sampler["available"] == bool(sampler["ran"])
    assert set(sampler["vllm_package"]) == {"available", "reason"}
    assert sampler["ran"] == [name for name, where in sampler["components"].items() if where is not None]
    if not sampler["available"]:
        assert sampler["reason"]


@require_vllm_module("vllm.config")
def test_checkpoint_preprocessing_goes_through_arctic_and_vllm_processors(tmp_path, monkeypatch):
    """A checkpoint's trainer side is Arctic's MediaPreprocessor with the registered spec (vLLM's processor, CPU
    normalise); the sampler side is the same processor built as the engine builds it (``mm_device_do_normalize``)."""
    from types import SimpleNamespace

    from arctic_platform.common.packing import media_bytes
    from arctic_platform.common.packing import media_spec

    built = []  # mm_device_do_normalize of every processor vLLM's registry builds

    class FakeModelConfig:
        def __init__(self, **kwargs):
            self.multimodal_config = SimpleNamespace(mm_device_do_normalize=kwargs["mm_device_do_normalize"])

        def _resolve_mm_device_do_normalize(self, flag):
            return flag

    image_processor = SimpleNamespace(image_mean=[0.48145466, 0.4578275, 0.40821073], image_std=[0.26862954] * 3)
    image_processor.rescale_factor = 1 / 255
    hf_processor = SimpleNamespace(image_processor=image_processor)

    class FakePreprocessor:
        def __init__(self, model_path, spec, processing=None, *, dtype):
            self.model_path, self.spec, self.dtype, self._processor = model_path, spec, dtype, None

        def __call__(self, batch):
            assert len(batch[media_bytes.MEDIA_BYTES_KEYS["image"]]) == 2
            return {"pixel_values": torch.ones(8, 6), "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]])}

        def _built_processor(self):
            import vllm.config as vllm_config
            from vllm.multimodal import MULTIMODAL_REGISTRY

            # Arctic's own build: mm_device_do_normalize off (CPU normalise).
            self._model_config = vllm_config.ModelConfig(model=self.model_path, mm_device_do_normalize=False)
            self._processor = MULTIMODAL_REGISTRY.create_processor(self._model_config)
            return self._processor

        def process_item(self, modality, data, index):
            self._built_processor()
            return {"pixel_values": torch.full((4, 6), 255.0), "image_grid_thw": torch.tensor([1, 2, 2])}

    import vllm.config
    import vllm.multimodal

    def create_processor(model_config):
        built.append(model_config.multimodal_config.mm_device_do_normalize)
        return SimpleNamespace(info=SimpleNamespace(get_hf_processor=lambda: hf_processor))

    monkeypatch.setattr(vllm.config, "ModelConfig", FakeModelConfig)
    monkeypatch.setattr(vllm.multimodal.MULTIMODAL_REGISTRY, "create_processor", create_processor)
    monkeypatch.setattr(media_bytes, "MediaPreprocessor", FakePreprocessor)
    config = SimpleNamespace(model_type="qwen3_5", vision_config=SimpleNamespace(in_channels=3))
    images = vp.load_images(_images(tmp_path / "images", [(32, 32), (32, 32)]))
    pixels, grids, how = vp.checkpoint_trainer_media("org/ckpt", config, images, ["a"])
    torch_assert_equal(pixels, torch.ones(8, 6))
    assert grids.tolist() == [[1, 2, 2], [1, 2, 2]] and "MediaPreprocessor(org/ckpt)" in how
    raw, s_grids, processor = vp.checkpoint_sampler_raw_patches("org/ckpt", config, images)
    assert raw.shape == (8, 6) and s_grids.tolist() == [[1, 2, 2], [1, 2, 2]]
    assert processor == hf_processor.image_processor
    # The sampler's processor is (re)built from a config with the engine's mm_device_do_normalize on.
    assert built and built[-1] is True and vllm.config.ModelConfig is FakeModelConfig
    # Rung b on a checkpoint: the engine's raw patches (mm_device_do_normalize on), vLLM's affine form, the
    # checkpoint's own mean / std / rescale factor.
    built.clear()
    pixels_b, grids_b, how_b = vp.checkpoint_trainer_media("org/ckpt", config, images, ["a", "b"])
    torch_assert_equal(pixels_b, vp.affine_normalise(raw, image_processor, 3, torch.float32))
    assert grids_b.tolist() == [[1, 2, 2], [1, 2, 2]] and "rung b" in how_b
    assert built and built[-1] is True
    with pytest.raises(vp.ProbeRefusal, match="no media spec"):
        vp.checkpoint_trainer_media("org/ckpt", SimpleNamespace(model_type="qwen3_vl"), images, ["a"])
    assert media_spec.media_spec_for("qwen3_5") is not None


def _tiny_qwen3_5_checkpoint(path, *, processor_files: bool = False, max_shard_size: str = "20KB"):
    """A tiny random Qwen3.5 VLM saved as a checkpoint (several safetensors shards); with *processor_files* also an
    image processor, a word-level tokenizer holding the vision tokens and a chat template, so vLLM's own processor
    can be built from it offline."""
    from transformers import Qwen3_5Config
    from transformers import Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
        },
        vision_config={
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
        },
    )
    set_seed(0)
    saved = Qwen3_5ForConditionalGeneration(config)
    saved.save_pretrained(path, max_shard_size=max_shard_size)
    if processor_files:
        import transformers
        from tokenizers import Tokenizer
        from tokenizers import models
        from tokenizers import pre_tokenizers

        specials = {
            "<|image_pad|>": config.image_token_id,
            "<|video_pad|>": config.video_token_id,
            "<|vision_start|>": config.vision_start_token_id,
            "<|vision_end|>": config.vision_end_token_id,
        }
        vocab = {f"w{i}": i for i in range(1, config.text_config.vocab_size)}
        vocab.update({"[UNK]": 0, **specials})
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        geometry = {"patch_size": 2, "temporal_patch_size": 2, "merge_size": 2}
        transformers.Qwen3VLProcessor(
            image_processor=transformers.Qwen2VLImageProcessor(**geometry, image_mean=[0.5] * 3, image_std=[0.5] * 3),
            tokenizer=transformers.PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, unk_token="[UNK]", additional_special_tokens=list(specials)
            ),
            video_processor=transformers.Qwen3VLVideoProcessor(**geometry),
            chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
        ).save_pretrained(path)
    return saved


def test_checkpoint_tower_loads_only_the_vision_weights(tmp_path):
    """Stage 1 for a checkpoint: the tower alone, from the shards holding ``model.visual.*``, bf16, with the hooks."""
    # Small shards, so the index lists several files and the vision tower's are a subset.
    saved = _tiny_qwen3_5_checkpoint(tmp_path)
    config = saved.config
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())["weight_map"]
    assert len(set(index.values())) > 1

    weights = vp.checkpoint_visual_weights(str(tmp_path))
    expected = saved.model.visual.state_dict()
    assert weights.keys() == expected.keys()
    for fp32 in (False, True):
        dtype = torch.float32 if fp32 else torch.bfloat16
        tower = vp.checkpoint_trainer_tower(str(tmp_path), vp.model_config(str(tmp_path)), dtype, "cpu")
        assert type(tower).__name__ == "Qwen3_5VisionModel"
        assert (
            len(tower._forward_pre_hooks) == 3
        )  # the loader's: varlen kwargs, local attention, table-dtype resampling
        stock = vp.checkpoint_trainer_tower(
            str(tmp_path), vp.model_config(str(tmp_path)), dtype, "cpu", table_dtype_interpolation=False
        )
        assert len(stock._forward_pre_hooks) == 2  # --rungs none drops only the loader's resampling hook
        for name, value in tower.state_dict().items():
            torch_assert_equal(value, expected[name].to(torch.bfloat16).to(dtype), msg=name)
        vision = config.vision_config
        names = vp.stage_names(vision.depth, getattr(vision, "deepstack_visual_indexes", None) or [])
        grids = torch.tensor([[1, 4, 4]])
        pixels = torch.randn(16, 3 * 2 * 2 * 2, generator=torch.Generator().manual_seed(0)).to(dtype)
        captured = vp.capture_trainer(tower, pixels, grids, names)
        assert set(captured) == set(names)


@require_vllm_module("vllm.model_executor.models.qwen3_5")
def test_checkpoint_stage0_and_stage1_run_offline(tmp_path):
    """``--model <checkpoint>`` end to end on CPU: Arctic's MediaPreprocessor and vLLM's processor on a local Qwen3.5
    checkpoint; stage 1 loads its tower. The bf16 pixel gap is the grey-127 rounding gap (rung b's subject)."""
    _tiny_qwen3_5_checkpoint(tmp_path / "ckpt", processor_files=True)
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    model = str(tmp_path / "ckpt")
    out = tmp_path / "s0.json"
    assert (
        vp.main(["--stage", "0", "--model", model, "--images", images, "--prompt-turns", "2", "--json", str(out)]) == 0
    )
    result = json.loads(out.read_text())
    assert "MediaPreprocessor" in result["trainer"]["preprocessing"]
    fields = result["fields"]
    for name in ("image_grid_thw", "prompt_ids", "mrope_position_ids", "rope_deltas"):
        assert fields[name]["equal"] is True, (name, fields)
    assert fields["placeholder_ids"]["equal"] and fields["placeholder_ids"]["positions_equal"]
    assert fields["pixel_values"]["dtype_sampler"] == "bfloat16"
    for rungs, dtype in (("a", "bfloat16"), ("a,e", "float32")):
        out = tmp_path / f"s1-{rungs}.json"
        assert (
            vp.main(["--stage", "1", "--model", model, "--images", images, "--rungs", rungs, "--json", str(out)]) == 0
        )
        result = json.loads(out.read_text())
        assert result["config"]["dtype_trainer"] == dtype
        assert result["sampler"]["available"] is False
        if dtype == "float32":
            assert all(row["trainer_vs_fp32"]["bits_diff_frac"] == 0.0 for row in result["stages"].values())


@require_vllm_module("vllm.model_executor.models.qwen3_5")
def test_checkpoint_rung_b_makes_trainer_pixels_bitwise_vllm(tmp_path):
    """Rung b on a checkpoint (not only tiny): without it the trainer's CPU-normalised pixels differ from vLLM's
    FusedMMInputNorm in fp32 (a 32768-ULP gap on a real GPU); with it they are bitwise equal, fp32 and bf16."""
    _tiny_qwen3_5_checkpoint(tmp_path / "ckpt", processor_files=True)
    images = _images(tmp_path / "images", [(64, 64), (96, 64)])
    model = str(tmp_path / "ckpt")
    pixels = {}
    for rungs in ("a", "a,b"):
        out = tmp_path / f"s0-{rungs}.json"
        assert (
            vp.main(["--stage", "0", "--model", model, "--images", images, "--rungs", rungs, "--json", str(out)]) == 0
        )
        result = json.loads(out.read_text())
        pixels[rungs] = result["fields"]["pixel_values"]
        assert result["fields"]["image_grid_thw"]["equal"] is True
    assert pixels["a"]["max_ulp_fp32"] > 0
    assert pixels["a,b"]["equal_bf16"] is True and pixels["a,b"]["max_ulp_fp32"] == 0
    assert pixels["a,b"]["nonfinite_trainer"] == 0 and pixels["a,b"]["nonfinite_sampler"] == 0
