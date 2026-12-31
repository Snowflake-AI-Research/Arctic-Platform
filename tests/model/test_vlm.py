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
from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin
from arctic_platform.model.implementations.moe.vlm import freeze_vision_encoder_without_dummy_forward
from arctic_platform.model.implementations.moe.vlm import get_language_model
from arctic_platform.model.implementations.moe.vlm import get_vision_encoder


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


def _vlm(model_type: str, *, dummy_vision_forward: bool = False) -> nn.Module:
    """A trainable vision tower and language model at the registry's paths, with an lm_head."""
    model = nn.Module()
    model.config = SimpleNamespace(model_type=model_type)
    model.model = type("Inner", (DummyVisionForwardMixin, nn.Module), {})() if dummy_vision_forward else nn.Module()
    model.model.visual = nn.Linear(2, 2)
    model.model.language_model = nn.Linear(2, 2)
    model.lm_head = nn.Linear(2, 2)
    return model


def test_cosmos3_omni_resolves_its_vision_tower_and_language_model():
    model = _vlm("cosmos3_omni")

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


def _trainable(model: nn.Module) -> list[str]:
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def test_a_media_model_without_a_dummy_vision_forward_trains_its_language_model_only():
    # cosmos3_omni has a media spec and runs on transformers' forward, which has no dummy vision pass.
    model = _vlm("cosmos3_omni")

    assert freeze_vision_encoder_without_dummy_forward(model) == 2
    assert _trainable(model) == [
        "model.language_model.weight",
        "model.language_model.bias",
        "lm_head.weight",
        "lm_head.bias",
    ]
    # The frozen weights stay in the model, so checkpoints and weight syncs still carry them.
    assert {"model.visual.weight", "model.visual.bias"} <= set(model.state_dict())
    assert freeze_vision_encoder_without_dummy_forward(model) == 0


def test_a_peft_wrapped_media_model_resolves_its_vision_tower():
    base = _vlm("cosmos3_omni")

    assert freeze_vision_encoder_without_dummy_forward(_PeftWrapper(base)) == 2
    assert not any(parameter.requires_grad for parameter in base.model.visual.parameters())


class _Sentinel(Exception):
    pass


def test_a_full_parameter_cosmos3_omni_media_job_goes_on_with_its_vision_tower_frozen(monkeypatch):
    # The engine freezes the tower before anything else is built, then goes on to DeepSpeed (stopped here).
    import arctic_platform.common.deepspeed_engine as deepspeed_engine

    def stop(ds_config):
        raise _Sentinel

    monkeypatch.setattr(deepspeed_engine, "maybe_configure_broadcast_training", stop)
    model = _vlm("cosmos3_omni")

    with pytest.raises(_Sentinel):
        initialize_training_engine(
            model, {}, optimizer=None, ep_size=1, mpu=None, model_path="unused", rank=0, media_job=True
        )
    assert not any(parameter.requires_grad for parameter in model.model.visual.parameters())
    assert all(parameter.requires_grad for parameter in model.model.language_model.parameters())


@pytest.mark.parametrize(
    "model_type, dummy_vision_forward",
    [
        # qwen4_exp and qwen3_5_moe keep a trainable tower in a full job, from their expert-parallel loaders (with the
        # dummy vision forward) or from the huggingface loader (transformers' own classes, without it).
        ("qwen4_exp", True),
        ("qwen4_exp", False),
        ("qwen3_5_moe", True),
        ("qwen3_5_moe", False),
        # qwen3_5 runs its vision tower on every microbatch of a media job too (the huggingface loader mixes it in).
        ("qwen3_5", True),
        # A vision model with no media spec trains text-only, as before media specs.
        ("qwen3_vl", False),
        # A text-only model has no vision tower to freeze.
        ("qwen3_5_text", False),
    ],
)
def test_other_models_keep_every_parameter_trainable(model_type, dummy_vision_forward):
    model = _vlm(model_type, dummy_vision_forward=dummy_vision_forward)
    if model_type == "qwen3_5_text":
        del model.model.visual

    trainable = _trainable(model)
    assert freeze_vision_encoder_without_dummy_forward(model) == 0
    assert _trainable(model) == trainable


def test_freezing_ignores_an_engine_stand_in():
    assert freeze_vision_encoder_without_dummy_forward(SimpleNamespace(config=SimpleNamespace())) == 0


def test_qwen3_5_moe_built_by_the_huggingface_loader_keeps_its_vision_tower_trainable(tmp_path):
    # A full job at expert parallelism 1 builds transformers' own Qwen3_5MoeForConditionalGeneration, with no dummy
    # vision forward; only cosmos3_omni freezes its tower, so this one trains as it did before that freeze.
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5MoeConfig"):
        pytest.skip("this transformers has no qwen3_5_moe")
    import torch
    from transformers import AutoModelForImageTextToText

    from arctic_platform.model import build_model
    from arctic_platform.model import dense_model_spec
    from arctic_platform.testing_utils import set_seed

    config = transformers.Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            layer_types=["linear_attention", "full_attention"],
            linear_conv_kernel_dim=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
        image_token_id=29,
        video_token_id=30,
        vision_start_token_id=27,
        vision_end_token_id=28,
    )
    set_seed(0)
    AutoModelForImageTextToText.from_config(config, dtype=torch.float32).save_pretrained(tmp_path)
    # A full job: no peft_config.
    spec = dense_model_spec(
        model_path=str(tmp_path),
        dtype="float32",
        attn_implementation="sdpa",
        sequence_parallel=1,
        liger=False,
        training_options={},
    )
    assert spec.loader == "huggingface"
    model = build_model(spec).model

    assert model.config.model_type == "qwen3_5_moe"
    visual = get_vision_encoder(model)
    assert visual is not None and any(True for _ in visual.parameters())
    assert all(parameter.requires_grad for parameter in visual.parameters())
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert freeze_vision_encoder_without_dummy_forward(model) == 0
