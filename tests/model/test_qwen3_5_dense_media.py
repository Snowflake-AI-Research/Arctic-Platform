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

"""Dense Qwen3.5 (``qwen3_5``) on images and video through the huggingface loader's ``modality="vision_language"``."""

import pytest
import torch
from transformers import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from arctic_platform.common.packing import QWEN_VL_MEDIA_SPEC
from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing.mrope import mrope_position_ids
from arctic_platform.model.config import ModelSpec
from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin
from arctic_platform.model.implementations.moe.vlm import get_vision_encoder
from arctic_platform.model.implementations.moe.vlm import prepare_vision_language_model
from arctic_platform.model.implementations.moe.vlm import set_media_job
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loaders.huggingface import HuggingfaceOptions
from arctic_platform.model.loaders.huggingface import load_huggingface
from arctic_platform.model.patches.peft import apply_peft

IMAGE, VIDEO, VISION_START, VISION_END = 248056, 248057, 248053, 248054


def _config() -> Qwen3_5Config:
    """Qwen3.8-27B's layout (hybrid linear and full attention, interleaved M-RoPE, merge 2), shrunk."""
    return Qwen3_5Config(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "vocab_size": 248320,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 64,
            "spatial_merge_size": 2,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "in_channels": 3,
        },
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
    )


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("qwen3_5_vl")
    Qwen3_5ForConditionalGeneration(_config()).save_pretrained(path)
    return str(path)


def _load(checkpoint, **loader_options):
    spec = ModelSpec(
        model_path_or_name=checkpoint,
        dtype="float32",
        attn_implementation="sdpa",
        loader="huggingface",
        loader_options={"fp32_parity": False, **loader_options},
    )
    return load_huggingface(LoaderContext(spec=spec)).model


def _row(config, n_before, grid, n_after, *, video=False):
    """A row of text, one image or video, and text. A video is one block per frame, each after its timestamp tokens."""
    merge = QWEN_VL_MEDIA_SPEC.spatial_merge_size(config)
    vision = config.vision_config
    patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    token, token_type = (VIDEO, 2) if video else (IMAGE, 1)
    frame_tokens = grid[1] * grid[2] // merge**2
    ids, types = list(range(100, 100 + n_before)), [0] * n_before
    for _ in range(grid[0]):
        stamp = [300, 301] if video else []
        ids += stamp + [VISION_START] + [token] * frame_tokens + [VISION_END]
        types += [0] * (len(stamp) + 1) + [token_type] * frame_tokens + [0]
    ids += list(range(200, 200 + n_after))
    types += [0] * n_after
    return torch.tensor(ids), torch.tensor(types), torch.randn(grid[0] * grid[1] * grid[2], patch_dim), grid


def test_the_text_load_stays_the_text_decoder(checkpoint):
    model = _load(checkpoint)

    assert type(model) is Qwen3_5ForCausalLM
    assert get_vision_encoder(model) is None


def test_the_vision_language_load_keeps_a_trainable_vision_tower(checkpoint):
    model = _load(checkpoint, modality="vision_language")

    assert isinstance(model, Qwen3_5ForConditionalGeneration)
    assert isinstance(model.model, DummyVisionForwardMixin)
    assert all(parameter.requires_grad for parameter in get_vision_encoder(model).parameters())


def test_freeze_vision_keeps_the_vision_tower_out_of_training(checkpoint):
    model = _load(checkpoint, modality="vision_language", freeze_vision=True)

    assert not any(parameter.requires_grad for parameter in get_vision_encoder(model).parameters())
    assert all(parameter.requires_grad for parameter in model.model.language_model.parameters())


def test_freeze_vision_needs_the_vision_language_load():
    with pytest.raises(ValueError, match="freeze_vision requires modality='vision_language'"):
        HuggingfaceOptions(freeze_vision=True)


def test_a_model_without_a_vision_tower_is_refused():
    with pytest.raises(ValueError, match="has no vision tower"):
        prepare_vision_language_model(Qwen3_5ForCausalLM(_config().text_config))


def test_qwen3_5_has_the_qwen_vl_media_spec():
    config = _config()
    spec = media_spec_for("qwen3_5")

    assert spec is QWEN_VL_MEDIA_SPEC
    assert spec.placeholder_ids(config) == {"image": IMAGE, "video": VIDEO}
    assert spec.spatial_merge_size(config) == 2


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_packed_media_rows_with_arctic_positions_match_each_row_alone(checkpoint, order):
    # Without varlen kernels (CPU SDPA and the reference GatedDeltaNet) a packed call does not isolate its rows, so
    # only the first row of the packed call is compared; the parametrization puts each row first.
    torch.manual_seed(1)
    model = _load(checkpoint, modality="vision_language").eval()
    config = model.config
    rows = [_row(config, 3, (1, 4, 4), 2), _row(config, 5, (2, 4, 6), 4, video=True)]
    rows = [rows[index] for index in order]
    ids, types, values, grid = rows[0]
    media = "pixel_values_videos" if grid[0] > 1 else "pixel_values"
    grid_key = "video_grid_thw" if grid[0] > 1 else "image_grid_thw"
    with torch.no_grad():
        alone = model(
            input_ids=ids[None], mm_token_type_ids=types[None], **{media: values, grid_key: torch.tensor([grid])}
        ).logits[0]

        packed_ids = torch.cat([row[0] for row in rows])[None]
        packed_types = torch.cat([row[1] for row in rows])[None]
        lengths = [len(row[0]) for row in rows]
        cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)])
        image_rows = [row for row in rows if row[3][0] == 1]
        video_rows = [row for row in rows if row[3][0] > 1]
        kwargs = {
            "pixel_values": torch.cat([row[2] for row in image_rows]),
            "image_grid_thw": torch.tensor([row[3] for row in image_rows]),
            "pixel_values_videos": torch.cat([row[2] for row in video_rows]),
            "video_grid_thw": torch.tensor([row[3] for row in video_rows]),
        }
        positions = mrope_position_ids(
            packed_types,
            cu_seqlens,
            spatial_merge_size=2,
            image_grid_thw=kwargs["image_grid_thw"],
            video_grid_thw=kwargs["video_grid_thw"],
        )
        packed = model(input_ids=packed_ids, mm_token_type_ids=packed_types, position_ids=positions, **kwargs).logits[
            0, : lengths[0]
        ]

    assert positions.shape == (4, 1, sum(lengths))
    torch.testing.assert_close(packed, alone, rtol=1e-5, atol=1e-5)


def test_the_vision_tower_keeps_its_attention_local_when_ulysses_replaces_the_kernel(checkpoint):
    # DeepSpeed's Ulysses registration overrides the core implementation's ALL_ATTENTION_FUNCTIONS entry, and its
    # wrapper asks every call for text position_ids, which the vision tower does not pass.
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import AttentionInterface

    stock = AttentionInterface._global_mapping["sdpa"]
    calls = []

    def ulysses_stand_in(module, *args, **kwargs):
        assert "position_ids" in kwargs, "Ulysses SP requires position_ids in every forward() call"
        calls.append(type(module).__name__)
        return stock(module, *args, **kwargs)

    model = _load(checkpoint, modality="vision_language").eval()
    ALL_ATTENTION_FUNCTIONS["sdpa"] = ulysses_stand_in
    try:
        ids, types, values, grid = _row(model.config, 3, (1, 4, 4), 2)
        with torch.no_grad():
            model(
                input_ids=ids[None],
                mm_token_type_ids=types[None],
                pixel_values=values,
                image_grid_thw=torch.tensor([grid]),
            )
    finally:
        del ALL_ATTENTION_FUNCTIONS["sdpa"]

    assert calls and all("Vision" not in name for name in calls)


def test_a_text_only_microbatch_of_a_media_job_gives_the_vision_tower_zero_gradients(checkpoint):
    model = _load(checkpoint, modality="vision_language").train()
    set_media_job(model, True)

    model(input_ids=torch.tensor([[100, 101, 102, 103]])).logits.sum().backward()

    for parameter in get_vision_encoder(model).parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))


def test_a_text_job_keeps_the_vision_tower_out_of_backward(checkpoint):
    model = _load(checkpoint, modality="vision_language").train()

    model(input_ids=torch.tensor([[100, 101, 102, 103]])).logits.sum().backward()

    assert all(parameter.grad is None for parameter in get_vision_encoder(model).parameters())


def test_lora_keeps_its_adapters_off_the_vision_tower(checkpoint):
    model = apply_peft(
        _load(checkpoint, modality="vision_language"),
        {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": "all-linear"},
    )

    names = [name for name, _ in model.named_parameters() if "lora_" in name]
    assert names
    assert not any(".visual." in name for name in names)
    assert any(".language_model." in name for name in names)
