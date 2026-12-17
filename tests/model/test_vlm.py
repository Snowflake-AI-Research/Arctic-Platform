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

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arctic_platform.common.deepspeed_engine import initialize_training_engine
from arctic_platform.model.implementations.moe import vlm
from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin
from arctic_platform.model.implementations.moe.vlm import get_language_model
from arctic_platform.model.implementations.moe.vlm import get_vision_encoder
from arctic_platform.model.implementations.moe.vlm import keep_unaligned_heads_off_flash_attention_4
from arctic_platform.model.implementations.moe.vlm import refuse_media_training_with_trainable_vision_encoder
from arctic_platform.testing_utils import require_torch_gpu


class _PeftWrapper(nn.Module):
    """The model nesting exposed by PeftModel without importing PEFT."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.model = base_model
        self.config = base_model.config
        self.peft_config = {"default": object()}

    def get_base_model(self):
        return self.base_model


def test_dense_peft_wrapper_resolves_transformer_backbone():
    backbone = nn.Module()
    backbone.layers = nn.ModuleList()
    base_model = nn.Module()
    base_model.config = SimpleNamespace(model_type="qwen3_5_text")
    base_model.model = backbone

    assert get_language_model(_PeftWrapper(base_model)) is backbone


def test_vlm_peft_wrapper_resolves_language_and_vision_modules():
    language_model = nn.Module()
    language_model.layers = nn.ModuleList()
    vision_encoder = nn.Module()
    base_model = nn.Module()
    base_model.config = SimpleNamespace(model_type="qwen3_5")
    base_model.model = nn.Module()
    base_model.model.language_model = language_model
    base_model.model.visual = vision_encoder
    wrapped = _PeftWrapper(base_model)

    assert get_language_model(wrapped) is language_model
    assert get_vision_encoder(wrapped) is vision_encoder


def test_plain_text_model_keeps_the_text_fallback():
    backbone = nn.Module()
    backbone.layers = nn.ModuleList()
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_5_text")
    model.model = backbone

    assert get_language_model(model) is backbone
    assert get_vision_encoder(model) is None


def test_plain_vlm_resolves_language_and_vision_modules():
    language_model = nn.Module()
    language_model.layers = nn.ModuleList()
    vision_encoder = nn.Module()
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_5")
    model.model = nn.Module()
    model.model.language_model = language_model
    model.model.visual = vision_encoder

    assert get_language_model(model) is language_model
    assert get_vision_encoder(model) is vision_encoder


def test_empty_peft_config_does_not_unwrap():
    backbone = nn.Module()
    backbone.layers = nn.ModuleList()
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_5_text")
    model.model = backbone
    model.peft_config = {}
    decoy = nn.Module()
    decoy.model = nn.Module()
    model.get_base_model = lambda: decoy

    assert get_language_model(model) is backbone
    assert get_vision_encoder(model) is None


def test_override_resolves_on_the_pretrained_model():
    language_model = nn.Module()
    language_model.layers = nn.ModuleList()
    vision_encoder = nn.Module()
    base_model = nn.Module()
    base_model.config = SimpleNamespace(model_type="qwen3_5")
    base_model.model = nn.Module()
    base_model.model.language_model = language_model
    base_model.model.visual = vision_encoder
    wrapped = _PeftWrapper(base_model)

    assert get_language_model(wrapped, override="model.language_model") is language_model
    assert get_vision_encoder(wrapped, override="model.visual") is vision_encoder


def _media_vlm(model_type: str, *, dummy_vision_forward: bool = False) -> nn.Module:
    """A trainable vision tower and language model at the registry's paths."""
    model = nn.Module()
    model.config = SimpleNamespace(model_type=model_type)
    model.model = type("Inner", (DummyVisionForwardMixin, nn.Module), {})() if dummy_vision_forward else nn.Module()
    model.model.visual = nn.Linear(2, 2)
    model.model.language_model = nn.Linear(2, 2)
    return model


def test_cosmos3_omni_resolves_its_vision_tower_and_language_model():
    model = _media_vlm("cosmos3_omni")

    assert get_vision_encoder(model) is model.model.visual
    assert get_language_model(model) is model.model.language_model
    assert get_vision_encoder(_PeftWrapper(model)) is model.model.visual


def test_cosmos3_omni_from_transformers_resolves_its_vision_tower():
    transformers = pytest.importorskip("transformers")
    if "cosmos3_omni" not in transformers.models.auto.configuration_auto.CONFIG_MAPPING_NAMES:
        pytest.skip("this transformers has no cosmos3_omni")
    config = transformers.AutoConfig.for_model(
        "cosmos3_omni",
        text_config={
            "model_type": "qwen3_vl_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
        },
        vision_config={
            "model_type": "qwen3_vl",
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
    )
    model = transformers.AutoModelForImageTextToText.from_config(config, dtype=torch.float32)

    vision = get_vision_encoder(model)
    assert vision is not None and vision is model.model.visual
    assert get_language_model(model) is model.model.language_model


def test_a_full_parameter_cosmos3_omni_media_job_is_refused():
    model = _media_vlm("cosmos3_omni")

    with pytest.raises(ValueError, match="full-parameter media training of cosmos3_omni is not supported"):
        refuse_media_training_with_trainable_vision_encoder(model)
    with pytest.raises(ValueError, match="full-parameter media training of cosmos3_omni"):
        refuse_media_training_with_trainable_vision_encoder(_PeftWrapper(model))
    # Refused before DeepSpeed or an optimizer is built.
    with pytest.raises(ValueError, match="Train it with LoRA"):
        initialize_training_engine(
            model, {}, optimizer=None, ep_size=1, mpu=None, model_path="unused", rank=0, media_job=True
        )


def test_a_cosmos3_omni_media_job_with_a_frozen_vision_tower_passes():
    # A LoRA job: apply_peft leaves every vision-tower parameter frozen.
    model = _media_vlm("cosmos3_omni")
    model.model.visual.requires_grad_(False)

    refuse_media_training_with_trainable_vision_encoder(model)
    refuse_media_training_with_trainable_vision_encoder(_PeftWrapper(model))


@pytest.mark.parametrize(
    "model_type, dummy_vision_forward",
    [
        ("qwen4_exp", True),
        ("qwen4_exp", False),
        ("qwen3_5_moe", False),
        ("qwen3_5", True),
        ("qwen3_vl", False),
        ("cosmos3_omni", True),
    ],
)
def test_other_media_jobs_keep_a_trainable_vision_tower(model_type, dummy_vision_forward):
    model = _media_vlm(model_type, dummy_vision_forward=dummy_vision_forward)

    refuse_media_training_with_trainable_vision_encoder(model)
    assert all(parameter.requires_grad for parameter in model.parameters())


class _VisionTower(nn.Module):
    def __init__(self, attn_implementation, **dims):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation=attn_implementation, **dims)

    def set_attn_implementation(self, attn_implementation):
        self.config._attn_implementation = attn_implementation


@pytest.mark.parametrize(
    "attn_implementation, dims, expected",
    [
        # The Qwen3.5 and Qwen3.6 vision towers: head size 72.
        ("flash_attention_4", {"hidden_size": 1152, "num_heads": 16}, "sdpa"),
        ("flash_attention_4", {"hidden_size": 1280, "num_attention_heads": 16}, "sdpa"),
        ("flash_attention_4", {"hidden_size": 1152, "num_heads": 16, "head_dim": 64}, "flash_attention_4"),
        ("flash_attention_4", {"hidden_size": 1536, "num_heads": 16}, "flash_attention_4"),
        ("flash_attention_4", {}, "flash_attention_4"),
        ("flash_attention_3", {"hidden_size": 1152, "num_heads": 16}, "flash_attention_3"),
        ("sdpa", {"hidden_size": 1152, "num_heads": 16}, "sdpa"),
    ],
)
def test_only_unaligned_flash_attention_4_vision_heads_move_to_sdpa(monkeypatch, attn_implementation, dims, expected):
    monkeypatch.setattr(vlm.metadata, "version", lambda _name: "4.0.0b28")
    vision = _VisionTower(attn_implementation, **dims)

    keep_unaligned_heads_off_flash_attention_4(vision)

    assert vision.config._attn_implementation == expected


@pytest.mark.parametrize(
    "installed, expected",
    [("4.0.0b28", "sdpa"), ("4.0.0b29", "sdpa"), ("4.0.0b30", "flash_attention_4"), ("4.0.1", "flash_attention_4")],
)
def test_flash_attention_4_with_the_upstream_fix_keeps_unaligned_vision_heads(monkeypatch, installed, expected):
    monkeypatch.setattr(vlm.metadata, "version", lambda _name: installed)
    vision = _VisionTower("flash_attention_4", hidden_size=1152, num_heads=16)

    keep_unaligned_heads_off_flash_attention_4(vision)

    assert vision.config._attn_implementation == expected


@require_torch_gpu
def test_a_qwen3_5_moe_vision_tower_with_head_size_72_trains_in_a_flash_attention_4_job():
    pytest.importorskip("flash_attn.cute")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("FlashAttention-4's SM100 backward")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5MoeVisionModel"):
        pytest.skip("this transformers has no Qwen3_5MoeVisionModel")
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig

    config = Qwen3_5MoeVisionConfig(depth=1, hidden_size=144, num_heads=2, intermediate_size=64, out_hidden_size=32)
    vision = transformers.Qwen3_5MoeVisionModel._from_config(
        config, attn_implementation="flash_attention_4", dtype=torch.bfloat16
    ).cuda()

    keep_unaligned_heads_off_flash_attention_4(vision)

    expected = "sdpa" if vlm._flash_attention_4_mishandles_unaligned_heads() else "flash_attention_4"
    assert vision.config._attn_implementation == expected
    # Two images of one and four spatial-merge windows, the dummy vision input's size and a larger one.
    merge = config.spatial_merge_size
    grid_thw = torch.tensor([[1, merge, merge], [1, 2 * merge, 2 * merge]], device="cuda")
    patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
    pixel_values = torch.randn(int(grid_thw.prod(-1).sum()), patch_dim, device="cuda", dtype=torch.bfloat16)
    output = vision(pixel_values, grid_thw=grid_thw, return_dict=True)
    output.pooler_output.float().square().sum().backward()

    grads = [parameter.grad for parameter in vision.parameters()]
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
