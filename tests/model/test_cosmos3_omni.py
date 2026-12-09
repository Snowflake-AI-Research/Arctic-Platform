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
"""The Cosmos3 reasoner (``cosmos3_omni``) through Arctic's default loader and LoRA setup.

transformers maps ``cosmos3_omni`` only to ``Cosmos3OmniForConditionalGeneration`` (image-text-to-text), so the
``huggingface`` loader builds it with ``AutoModelForImageTextToText``; ``VLM_REGISTRY`` names its vision tower and
language model, and ``apply_peft`` keeps every adapter off the vision tower. CPU only, on a tiny random-weight
checkpoint with the layout of nvidia/Cosmos3-Nano's config (Qwen3-VL text and vision configs, merge 2).
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")
if "cosmos3_omni" not in transformers.models.auto.configuration_auto.CONFIG_MAPPING_NAMES:
    pytest.skip("this transformers has no cosmos3_omni", allow_module_level=True)

from transformers import AutoConfig  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

from arctic_platform.model import apply_peft  # noqa: E402
from arctic_platform.model import build_model  # noqa: E402
from arctic_platform.model import dense_model_spec  # noqa: E402
from arctic_platform.model import get_language_model  # noqa: E402
from arctic_platform.model import get_vision_encoder  # noqa: E402
from arctic_platform.testing_utils import set_seed  # noqa: E402
from arctic_platform.testing_utils import torch_assert_equal  # noqa: E402

IMAGE_TOKEN_ID = 60
VIDEO_TOKEN_ID = 61
VISION_START_TOKEN_ID = 62
VISION_END_TOKEN_ID = 63
# Patches before the spatial merge of 2: one 4x4 image (4 placeholder tokens) and a two-frame 4x4 video (4 per frame).
IMAGE_GRID_THW = torch.tensor([[1, 4, 4]])
VIDEO_GRID_THW = torch.tensor([[2, 4, 4]])
# in_channels * temporal_patch_size * patch_size**2 of the vision config below.
PATCH_DIM = 3 * 2 * 16 * 16

# Module names of the language model that a vision tower's own linears share (Qwen3-VL's vision blocks have
# attn.proj, mlp.linear_fc1/2, and the merger linear_fc1/2).
SHARED_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "proj", "linear_fc1"]


def _tiny_config():
    return AutoConfig.for_model(
        "cosmos3_omni",
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_TOKEN_ID,
        vision_end_token_id=VISION_END_TOKEN_ID,
        tie_word_embeddings=False,
        text_config={
            "model_type": "qwen3_vl_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
            "rope_theta": 5000000,
        },
        vision_config={
            "model_type": "qwen3_vl",
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
    )


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    set_seed(0)
    model = AutoModelForImageTextToText.from_config(_tiny_config(), dtype=torch.float32)
    path = tmp_path_factory.mktemp("cosmos3_omni")
    model.save_pretrained(path)
    return str(path)


def _build(path, *, dtype="float32", peft_config=None):
    spec = dense_model_spec(
        model_path=path,
        dtype=dtype,
        attn_implementation="sdpa",
        sequence_parallel=1,
        liger=False,
        training_options={"peft_config": peft_config} if peft_config else {},
    )
    return build_model(spec).model


def _rows():
    """An image row and a video row (each frame its own vision span, as Qwen3-VL's processor writes it)."""
    generator = torch.Generator().manual_seed(1)
    image = [1, 2, VISION_START_TOKEN_ID] + [IMAGE_TOKEN_ID] * 4 + [VISION_END_TOKEN_ID, 3, 4, 5]
    frame = [VISION_START_TOKEN_ID] + [VIDEO_TOKEN_ID] * 4 + [VISION_END_TOKEN_ID]
    video = [6, 7] + frame + [8] + frame + [9, 10]

    def token_types(ids):
        # transformers' M-RoPE reads each placeholder's modality from mm_token_type_ids: image 1, video 2.
        return torch.tensor([[{IMAGE_TOKEN_ID: 1, VIDEO_TOKEN_ID: 2}.get(token, 0) for token in ids]])

    return [
        {
            "input_ids": torch.tensor([image]),
            "mm_token_type_ids": token_types(image),
            "pixel_values": torch.randn(16, PATCH_DIM, generator=generator),
            "image_grid_thw": IMAGE_GRID_THW,
        },
        {
            "input_ids": torch.tensor([video]),
            "mm_token_type_ids": token_types(video),
            "pixel_values_videos": torch.randn(32, PATCH_DIM, generator=generator),
            "video_grid_thw": VIDEO_GRID_THW,
        },
    ]


def _logprobs(model, row):
    logits = model(**row).logits.float()
    targets = row["input_ids"][:, 1:]
    return torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_default_loader_builds_the_image_text_to_text_model(checkpoint, dtype):
    model = _build(checkpoint, dtype=dtype)
    reference = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=getattr(torch, dtype))

    assert type(model).__name__ == "Cosmos3OmniForConditionalGeneration"
    assert {param.dtype for param in model.parameters()} == {getattr(torch, dtype)}
    expected = reference.state_dict()
    actual = model.state_dict()
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        torch_assert_equal(actual[name], tensor)
    assert get_vision_encoder(model) is model.model.visual
    assert get_language_model(model) is model.model.language_model


def test_media_rows_match_transformers_forward(checkpoint):
    model = _build(checkpoint).eval()
    reference = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=torch.float32).eval()
    with torch.no_grad():
        for row in _rows():
            torch_assert_equal(_logprobs(model, row), _logprobs(reference, row))


@pytest.mark.parametrize("target_modules", ["all-linear", SHARED_NAMES])
def test_lora_keeps_the_vision_tower_frozen(checkpoint, target_modules):
    config = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": target_modules}
    plain = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=torch.float32)
    # The same names do name vision-tower linears: without the policy PEFT would adapt them.
    assert any(name.startswith("model.visual.") and name.endswith(".proj") for name, _ in plain.named_modules())

    for model in (_build(checkpoint, peft_config=config), apply_peft(plain, config)):
        adapted = {name for name, module in model.named_modules() if hasattr(module, "lora_A")}
        trainable = [name for name, param in model.named_parameters() if param.requires_grad]
        assert adapted and trainable
        assert all(".model.language_model.layers." in name for name in adapted)
        assert all(".model.language_model.layers." in name and ".lora_" in name for name in trainable)
        visual = get_vision_encoder(model)
        assert not any(param.requires_grad for param in visual.parameters())
        assert not any(hasattr(module, "lora_A") for module in visual.modules())


def test_lora_job_trains_media_rows(checkpoint):
    config = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": "all-linear"}
    model = _build(checkpoint, peft_config=config).train()
    base = {name: param.detach().clone() for name, param in model.named_parameters() if not param.requires_grad}
    optimizer = torch.optim.SGD([param for param in model.parameters() if param.requires_grad], lr=0.5)
    losses = []
    for _ in range(4):
        loss = sum(-_logprobs(model, row).mean() for row in _rows())
        optimizer.zero_grad()
        loss.backward()
        for name, param in model.named_parameters():
            assert (param.grad is not None) == param.requires_grad, name
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    for name, param in model.named_parameters():
        if name in base:
            torch_assert_equal(param, base[name])
