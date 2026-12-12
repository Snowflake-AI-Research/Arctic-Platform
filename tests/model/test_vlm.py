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
from torch import nn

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


def test_a_media_model_built_without_its_expert_parallel_modeling_freezes_its_vision_tower():
    # With expert parallelism 1 the huggingface loader builds transformers' qwen3_5_moe class, which has no dummy
    # vision forward, so a full job freezes its tower as for cosmos3_omni.
    model = _vlm("qwen3_5_moe")

    assert freeze_vision_encoder_without_dummy_forward(model) == 2
    assert not any(parameter.requires_grad for parameter in model.model.visual.parameters())
    assert all(parameter.requires_grad for parameter in model.model.language_model.parameters())


def test_a_peft_wrapped_media_model_resolves_its_vision_tower():
    base = _vlm("cosmos3_omni")

    assert freeze_vision_encoder_without_dummy_forward(_PeftWrapper(base)) == 2
    assert not any(parameter.requires_grad for parameter in base.model.visual.parameters())


@pytest.mark.parametrize(
    "model_type, dummy_vision_forward",
    [
        # qwen4_exp runs its vision tower on every microbatch of a media job, so it keeps it trainable.
        ("qwen4_exp", True),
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
