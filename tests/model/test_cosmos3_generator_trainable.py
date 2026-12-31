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
"""The ``cosmos3_generator`` loader's ``trainable_keys``: full fine-tuning of the generation tower only. CPU only.

With the Cosmos3-Nano vision SFT recipe's keys (``moe_gen``, ``time_embedder``, ``vae2llm``, ``llm2vae``) exactly the
generation tower trains and the reasoner is frozen; one flow-matching backward on a video batch gives every trainable
tensor a gradient and no frozen one. Built on the tiny random checkpoint in the published Cosmos3 Omni layout.
"""

from __future__ import annotations

import pytest
import torch

from arctic_platform.generation import flow_matching_step
from arctic_platform.generation import generation_parameters
from arctic_platform.generation import training_to_parameter_name
from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model import get_vision_encoder
from tests.model import cosmos3_checkpoint as ckpt

LOADER = "cosmos3_generator"
GENERATION_KEYS = ["moe_gen", "time_embedder", "vae2llm", "llm2vae"]
C = ckpt.LATENT_CHANNEL


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return ckpt.write_cosmos3_checkpoint(tmp_path_factory.mktemp("cosmos3") / "nano")


def _spec(path, **kwargs) -> ModelSpec:
    return ModelSpec(
        model_path_or_name=str(path),
        dtype=kwargs.pop("dtype", "float32"),
        attn_implementation="sdpa",
        loader=LOADER,
        **kwargs,
    )


def _build(path, **kwargs):
    return build_model(_spec(path, **kwargs), parallel_groups={"sp_group": None}).model


def _item(seed: int, *, frames: int, cond: int, text: int = 5) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(3, 80, (text,), generator=g),
        "latents": torch.randn(C, frames, 4, 4, generator=g),
        "num_cond_frames": cond,
        "resolution": "256",
    }


def _video_batch() -> list[dict]:
    # Text-to-video, image-to-video, video-to-video and text-to-image items.
    return [
        _item(1, frames=3, cond=0),
        _item(2, frames=3, cond=1),
        _item(3, frames=4, cond=2),
        _item(4, frames=1, cond=0),
    ]


def _backward(model) -> None:
    items = _video_batch()
    g = torch.Generator().manual_seed(7)
    noise = [torch.randn(item["latents"].shape, generator=g) for item in items]
    sigmas = torch.tensor([0.8, 0.5, 0.9, 0.3])
    flow_matching_step(model, items, sigmas=sigmas, noise=noise)["loss"].backward()


def test_the_recipe_keys_train_exactly_the_generation_tower(checkpoint):
    model = _build(checkpoint, loader_options={"trainable_keys": GENERATION_KEYS})
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    tower = {training_to_parameter_name(name) for name in generation_parameters(model)}

    assert trainable == tower
    assert any(
        name.startswith("lm_head") or ".visual." in name or "embed_tokens" in name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    )


def test_one_video_backward_gives_every_trainable_tensor_a_grad_and_no_frozen_one(checkpoint):
    model = _build(checkpoint, loader_options={"trainable_keys": GENERATION_KEYS})
    _backward(model)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name
        else:
            assert parameter.grad is None, name


def test_without_the_option_every_parameter_but_the_vision_tower_trains(checkpoint):
    # build_model freezes the vision tower of a cosmos3_omni model (freeze_vision_encoder_without_dummy_forward): a
    # generation batch carries no media for the reasoner, so the tower gets no gradient in this job either.
    spec = _spec(checkpoint)
    assert spec.loader_options == {}
    model = build_model(spec, parallel_groups={"sp_group": None}).model
    vision = {id(parameter) for parameter in get_vision_encoder(model).parameters()}
    assert vision
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad == (id(parameter) not in vision), name


def test_the_option_is_kept_in_the_spec(checkpoint):
    assert _spec(checkpoint, loader_options={"trainable_keys": GENERATION_KEYS}).loader_options == {
        "trainable_keys": GENERATION_KEYS
    }


@pytest.mark.parametrize("keys", [[], [""], "moe_gen"])
def test_malformed_keys_are_refused(checkpoint, keys):
    with pytest.raises(ValueError):
        _spec(checkpoint, loader_options={"trainable_keys": keys})


def test_a_key_that_matches_no_parameter_is_refused(checkpoint):
    with pytest.raises(ValueError, match="match no parameter"):
        _build(checkpoint, loader_options={"trainable_keys": ["moe_gen", "no_such_module"]})


@pytest.mark.parametrize("keys", [["moe_gen", "visual"], ["patch_embed"]])
def test_a_key_that_matches_a_vision_tower_parameter_is_refused(checkpoint, keys):
    # The vision tower stays frozen (build_model freezes a cosmos3_omni model's tower), so such a key cannot train it.
    with pytest.raises(ValueError, match=r"match vision-tower parameters .* vision tower is frozen") as refused:
        _build(checkpoint, loader_options={"trainable_keys": keys})
    assert str([key for key in keys if key != "moe_gen"]) in str(refused.value)


def test_keys_that_match_no_vision_tower_parameter_train_with_the_tower_frozen(checkpoint):
    model = _build(checkpoint, loader_options={"trainable_keys": [*GENERATION_KEYS, "lm_head"]})
    vision = {id(parameter) for parameter in get_vision_encoder(model).parameters()}
    assert vision
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    tower = {training_to_parameter_name(name) for name in generation_parameters(model)}
    assert trainable == tower | {name for name, _ in model.named_parameters() if name.startswith("lm_head")}
    assert not any(parameter.requires_grad for parameter in get_vision_encoder(model).parameters())


def test_the_option_with_peft_is_refused(checkpoint):
    lora = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["q_proj_moe_gen"]}
    with pytest.raises(ValueError, match="not both"):
        _spec(checkpoint, loader_options={"trainable_keys": GENERATION_KEYS}, patches={"peft": lora})
