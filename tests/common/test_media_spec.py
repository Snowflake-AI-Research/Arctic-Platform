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

"""The per-model media spec: the Qwen-VL entry reproduces the packing constants, and the registry takes new entries."""

import dataclasses

import pytest
import torch

from arctic_platform.common.packing import IMAGE_MEDIA
from arctic_platform.common.packing import QWEN_VL_MEDIA_SPEC
from arctic_platform.common.packing import VIDEO_MEDIA
from arctic_platform.common.packing import MediaKind
from arctic_platform.common.packing import MediaSpec
from arctic_platform.common.packing import media_spec as media_spec_module
from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing import merged_item_tokens
from arctic_platform.common.packing import mrope_position_ids
from arctic_platform.common.packing import register_media_spec
from arctic_platform.common.packing import registered_media_keys
from arctic_platform.common.packing import registered_media_kinds


@pytest.fixture
def registry(monkeypatch):
    """A copy of the registry, so a test's entries do not outlive it."""
    specs = dict(media_spec_module._MEDIA_SPECS)
    monkeypatch.setattr(media_spec_module, "_MEDIA_SPECS", specs)
    return specs


# The media fields of nvidia/Cosmos3-Nano's config.json (revision 45666784803b3a7ad577e0def405f9afcc3bddb2).
COSMOS3_NANO_CONFIG = {
    "model_type": "cosmos3_omni",
    "image_token_id": 151655,
    "video_token_id": 151656,
    "vision_start_token_id": 151652,
    "vision_end_token_id": 151653,
    "vision_config": {"depth": 27, "hidden_size": 1152, "patch_size": 16, "spatial_merge_size": 2},
}


def _cosmos3_nano_config():
    """transformers' Cosmos3OmniConfig built from ``COSMOS3_NANO_CONFIG``."""
    transformers = pytest.importorskip("transformers")
    fields = {key: value for key, value in COSMOS3_NANO_CONFIG.items() if key != "model_type"}
    try:
        return transformers.AutoConfig.for_model("cosmos3_omni", **fields)
    except ValueError:
        pytest.skip("this transformers has no cosmos3_omni config")


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen3_5", "qwen3_5_moe"])
def test_supported_qwen_vl_models_get_the_qwen_vl_spec(model_type):
    assert media_spec_for(model_type) is QWEN_VL_MEDIA_SPEC


def test_cosmos3_omni_gets_the_qwen_vl_spec():
    # Registered on transformers' own forward for the Cosmos3 reasoner: Qwen3VLTextModel reads [4, B, T] positions.
    spec = media_spec_for("cosmos3_omni")
    assert spec is QWEN_VL_MEDIA_SPEC
    assert spec.modalities == ("image", "video")
    assert spec.kind("image") is IMAGE_MEDIA
    assert spec.kind("video") is VIDEO_MEDIA


def test_only_the_qwen_vl_model_types_have_a_spec():
    assert set(media_spec_module._MEDIA_SPECS) == {"qwen4_exp", "qwen3_5", "qwen3_5_moe", "cosmos3_omni"}


@pytest.mark.parametrize("model_type", sorted(media_spec_module._MEDIA_SPECS))
def test_every_model_type_with_a_spec_names_its_vision_tower(model_type):
    # A media spec makes the loader build the image-text-to-text class; without a VLM_REGISTRY entry apply_peft
    # cannot find the vision tower to keep it frozen, and the loader cannot hook it.
    from arctic_platform.model.implementations.moe.vlm import VLM_REGISTRY

    assert VLM_REGISTRY[model_type].vision_encoder_attr == "model.visual"
    assert VLM_REGISTRY[model_type].language_model_attr == "model.language_model"


def test_cosmos3_omni_ids_and_merge_from_its_config_json():
    spec = media_spec_for("cosmos3_omni")
    assert spec.placeholder_ids(COSMOS3_NANO_CONFIG) == {"image": 151655, "video": 151656}
    assert spec.spatial_merge_size(COSMOS3_NANO_CONFIG) == 2


def test_cosmos3_omni_ids_are_read_from_the_config_not_constants():
    spec = media_spec_for("cosmos3_omni")
    config = dict(COSMOS3_NANO_CONFIG, image_token_id=29, video_token_id=30, vision_config={"spatial_merge_size": 3})
    assert spec.placeholder_ids(config) == {"image": 29, "video": 30}
    assert spec.spatial_merge_size(config) == 3


def test_cosmos3_omni_ids_and_merge_from_its_transformers_config():
    config = _cosmos3_nano_config()
    assert config.model_type == "cosmos3_omni"
    spec = media_spec_for(config.model_type)
    assert spec.placeholder_ids(config) == {"image": 151655, "video": 151656}
    assert spec.spatial_merge_size(config) == 2
    # The same config as config.json gives the same ids and merge.
    assert spec.placeholder_ids(config.to_dict()) == {"image": 151655, "video": 151656}
    assert spec.spatial_merge_size(config.to_dict()) == 2


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3_vl_moe"])
def test_qwen_vl_model_types_without_an_mrope_media_forward_have_no_spec(model_type):
    # Left for their own change, each with a check of the forward it runs on.
    assert media_spec_for(model_type) is None


def test_unknown_and_text_only_model_types_have_no_spec():
    assert media_spec_for("not_a_model") is None
    assert media_spec_for("llama") is None
    assert media_spec_for("") is None


def test_qwen_vl_placeholder_ids_from_a_real_config():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3VLConfig(
        text_config={"vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2},
        vision_config={"depth": 1, "hidden_size": 16, "out_hidden_size": 16, "num_heads": 2},
        image_token_id=29,
        video_token_id=30,
        vision_start_token_id=27,
        vision_end_token_id=28,
    )
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids(config) == {"image": 29, "video": 30}
    # The same config as config.json gives the same ids.
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids(config.to_dict()) == {"image": 29, "video": 30}


@pytest.mark.parametrize("model_type", media_spec_module.QWEN_VL_MODEL_TYPES)
def test_qwen_vl_placeholder_ids_from_each_family_default_config(model_type):
    transformers = pytest.importorskip("transformers")
    try:
        config = transformers.AutoConfig.for_model(model_type)
    except ValueError:
        pytest.skip(f"this transformers has no {model_type} config")
    ids = media_spec_for(model_type).placeholder_ids(config)
    assert ids == {"image": config.image_token_id, "video": config.video_token_id}


def test_qwen_vl_placeholder_ids_leave_out_a_kind_with_no_id():
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids({"image_token_id": 29}) == {"image": 29}
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids({"video_token_id": 30, "text_config": {}}) == {"video": 30}
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids({"vocab_size": 64}) == {}


def test_qwen_vl_placeholder_ids_are_the_shared_config_reading():
    # The inference worker reads a model type with no spec the same way.
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids is media_spec_module.config_placeholder_ids


def test_qwen_vl_placeholder_ids_fall_back_to_text_config():
    config = {"image_token_id": 29, "text_config": {"image_token_id": 99, "video_token_id": 30}}
    # Top-level first: the image id is the config's own, the video id comes from text_config.
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids(config) == {"image": 29, "video": 30}
    transformers = pytest.importorskip("transformers")
    nested = transformers.PretrainedConfig(text_config=transformers.PretrainedConfig(image_token_id=29))
    assert QWEN_VL_MEDIA_SPEC.placeholder_ids(nested) == {"image": 29}


def test_qwen_vl_spatial_merge_size_from_the_vision_config():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3VLConfig(vision_config={"depth": 1, "hidden_size": 16, "spatial_merge_size": 3})
    assert QWEN_VL_MEDIA_SPEC.spatial_merge_size(config) == 3
    assert QWEN_VL_MEDIA_SPEC.spatial_merge_size(config.to_dict()) == 3
    for missing in ({}, {"vision_config": {}}):
        with pytest.raises(ValueError, match="vision_config.spatial_merge_size"):
            QWEN_VL_MEDIA_SPEC.spatial_merge_size(missing)


def test_qwen_vl_leaf_names_are_the_ones_media_uses():
    assert QWEN_VL_MEDIA_SPEC.modalities == ("image", "video")
    assert QWEN_VL_MEDIA_SPEC.kind("image") is IMAGE_MEDIA
    assert QWEN_VL_MEDIA_SPEC.kind("video") is VIDEO_MEDIA
    assert QWEN_VL_MEDIA_SPEC.kind("image").keys == ("pixel_values", "image_grid_thw", "image_row_ids")
    assert QWEN_VL_MEDIA_SPEC.kind("video").keys == ("pixel_values_videos", "video_grid_thw", "video_row_ids")
    with pytest.raises(KeyError, match="audio"):
        QWEN_VL_MEDIA_SPEC.kind("audio")


def test_qwen_vl_keys_are_its_kinds_leaves():
    assert QWEN_VL_MEDIA_SPEC.keys == frozenset(IMAGE_MEDIA.keys + VIDEO_MEDIA.keys)


def test_qwen_vl_counts_merged_patches_per_item():
    assert QWEN_VL_MEDIA_SPEC.item_tokens is merged_item_tokens
    grids = torch.tensor([[1, 4, 4], [2, 2, 4], [3, 6, 2]], dtype=torch.int32)
    assert merged_item_tokens(grids, 2).tolist() == [4, 4, 9]
    assert merged_item_tokens(grids, 2).dtype == torch.long


def test_qwen_vl_position_ids_are_mrope_over_its_grids():
    # Row 0: text, a [1, 4, 4] image (4 tokens), text. Row 1: text, a [2, 2, 4] video (2 frames of 2), text.
    types = torch.tensor([[0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0]])
    cu_seqlens = torch.tensor([0, 6, 12])
    media = {"image_grid_thw": torch.tensor([[1, 4, 4]]), "video_grid_thw": torch.tensor([[2, 2, 4]])}

    positions = QWEN_VL_MEDIA_SPEC.position_ids(media, types, cu_seqlens, 2)

    expected = mrope_position_ids(
        types,
        cu_seqlens,
        spatial_merge_size=2,
        image_grid_thw=media["image_grid_thw"],
        video_grid_thw=media["video_grid_thw"],
    )
    torch.testing.assert_close(positions, expected)
    assert positions.shape == (4, 1, 12)


def test_a_spec_states_its_positions_by_a_builder_not_a_layout_name():
    assert "positions" not in {field.name for field in dataclasses.fields(MediaSpec)}
    assert not hasattr(media_spec_module, "POSITION_LAYOUTS")
    ids, merge = QWEN_VL_MEDIA_SPEC.placeholder_ids, QWEN_VL_MEDIA_SPEC.spatial_merge_size
    with pytest.raises(TypeError, match="positions"):
        MediaSpec((IMAGE_MEDIA,), ids, merge, positions="1d", position_ids=QWEN_VL_MEDIA_SPEC.position_ids)


def test_register_a_second_spec(registry):
    image = MediaKind("image", "images", "image_sizes", "image_rows", 1)
    spec = MediaSpec(
        kinds=(image,),
        placeholder_ids=lambda config: {"image": int(config["image_token_index"])},
        spatial_merge_size=lambda config: int(config["merge"]),
        position_ids=lambda media, types, cu_seqlens, merge: types,
        item_tokens=lambda grid, merge: grid.prod(dim=1),
    )
    register_media_spec("example_vlm", spec)
    assert media_spec_for("example_vlm") is spec
    assert media_spec_for("qwen4_exp") is QWEN_VL_MEDIA_SPEC
    assert spec.modalities == ("image",)
    assert spec.keys == frozenset({"images", "image_sizes", "image_rows"})
    assert spec.placeholder_ids({"image_token_index": 7}) == {"image": 7}
    assert spec.spatial_merge_size({"merge": 2}) == 2


def test_registered_media_keys_and_kinds_follow_the_registry(registry):
    assert registered_media_keys() == QWEN_VL_MEDIA_SPEC.keys
    assert registered_media_kinds() == (IMAGE_MEDIA, VIDEO_MEDIA)

    picture = MediaKind("picture", "pictures", "picture_sizes", "picture_rows", 1)
    register_media_spec("example_vlm", dataclasses.replace(QWEN_VL_MEDIA_SPEC, kinds=(IMAGE_MEDIA, picture)))
    register_media_spec("example_vlm_2", QWEN_VL_MEDIA_SPEC)

    assert registered_media_keys() == QWEN_VL_MEDIA_SPEC.keys | {"pictures", "picture_sizes", "picture_rows"}
    assert registered_media_kinds() == (IMAGE_MEDIA, VIDEO_MEDIA, picture)


def test_a_duplicate_model_type_is_refused(registry):
    with pytest.raises(ValueError, match="already has a media spec"):
        register_media_spec("qwen4_exp", QWEN_VL_MEDIA_SPEC)
    assert media_spec_for("qwen4_exp") is QWEN_VL_MEDIA_SPEC


def test_registering_needs_a_model_type_and_a_spec(registry):
    with pytest.raises(ValueError, match="non-empty model_type"):
        register_media_spec("", QWEN_VL_MEDIA_SPEC)
    with pytest.raises(TypeError, match="MediaSpec"):
        register_media_spec("example_vlm", {"kinds": (IMAGE_MEDIA,)})
    assert media_spec_for("example_vlm") is None


def test_a_spec_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        QWEN_VL_MEDIA_SPEC.kinds = (IMAGE_MEDIA,)


def test_a_malformed_spec_is_refused():
    ids, merge = QWEN_VL_MEDIA_SPEC.placeholder_ids, QWEN_VL_MEDIA_SPEC.spatial_merge_size
    position_ids = QWEN_VL_MEDIA_SPEC.position_ids
    with pytest.raises(ValueError, match="distinct"):
        MediaSpec((IMAGE_MEDIA, IMAGE_MEDIA), ids, merge, position_ids)
    with pytest.raises(ValueError, match="distinct"):
        MediaSpec((), ids, merge, position_ids)
