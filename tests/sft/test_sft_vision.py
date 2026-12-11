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
"""Vision-language SFT wire format: row-aligned ``pixel_values`` / ``image_grid_thw``."""

from __future__ import annotations

import pytest
import torch

from arctic_platform.common.utils.batch import split_dict
from arctic_platform.common.utils.vision import pack_vision_inputs
from arctic_platform.common.utils.vision import unpad_vision_inputs
from arctic_platform.model.loaders.huggingface import HuggingfaceOptions
from arctic_platform.sft.processor import _build_sft_model_kwargs


def _two_rows():
    # row 0: two images of 4 and 2 patches; row 1: one image of 6 patches. D=3, padded to P=6 / N=2.
    pv = torch.zeros(2, 6, 3)
    pv[0, :6] = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    pv[1, :6] = 100 + torch.arange(18, dtype=torch.float32).reshape(6, 3)
    thw = torch.tensor([[[1, 2, 2], [1, 1, 2]], [[1, 2, 3], [0, 0, 0]]])
    return pv, thw


def test_unpad_vision_inputs_flattens_in_sample_order():
    pv, thw = _two_rows()
    flat_pv, flat_thw = unpad_vision_inputs(pv, thw)
    assert flat_thw.tolist() == [[1, 2, 2], [1, 1, 2], [1, 2, 3]]
    assert flat_pv.shape == (4 + 2 + 6, 3)
    assert torch.equal(flat_pv[:6], pv[0])
    assert torch.equal(flat_pv[6:], pv[1])


def _samples():
    # sample 0: two images (4 + 2 patches); sample 1: no images; sample 2: one image (6 patches)
    pv = [torch.arange(18.0).reshape(6, 3), None, 100 + torch.arange(18.0).reshape(6, 3)]
    thw = [torch.tensor([[1, 2, 2], [1, 1, 2]]), None, torch.tensor([[1, 2, 3]])]
    return pv, thw


def test_pack_then_unpad_round_trips_and_pads_imageless_samples():
    pv, thw = _samples()
    packed_pv, packed_thw = pack_vision_inputs(pv, thw)
    assert packed_pv.shape == (3, 6, 3) and packed_pv.dtype == torch.bfloat16
    assert packed_thw.shape == (3, 2, 3)
    assert not packed_thw[1].any() and not packed_pv[1].any()
    flat_pv, flat_thw = unpad_vision_inputs(packed_pv, packed_thw)
    assert flat_thw.tolist() == [[1, 2, 2], [1, 1, 2], [1, 2, 3]]
    assert torch.equal(flat_pv, torch.cat([pv[0], pv[2]]).to(torch.bfloat16))


def test_pack_vision_inputs_dtype_and_split():
    pv, thw = _samples()
    packed_pv, packed_thw = pack_vision_inputs(pv, thw, dtype=torch.float32)
    assert packed_pv.dtype == torch.float32
    shards = split_dict({"pixel_values": packed_pv, "image_grid_thw": packed_thw}, 3)
    assert [unpad_vision_inputs(s["pixel_values"], s["image_grid_thw"])[0].shape[0] for s in shards] == [6, 0, 6]


def test_pack_vision_inputs_rejects_inconsistent_input():
    with pytest.raises(ValueError, match="at least one"):
        pack_vision_inputs([None], [None])
    with pytest.raises(ValueError, match="no image_grid_thw"):
        pack_vision_inputs([torch.zeros(4, 3)], [None])
    with pytest.raises(ValueError, match="does not match"):
        pack_vision_inputs([torch.zeros(5, 3)], [torch.tensor([[1, 2, 2]])])


def test_unpad_vision_inputs_survives_the_dp_split():
    # The server tensor-splits every wire tensor on dim 0, so each shard must unpad on its own.
    pv, thw = _two_rows()
    shards = split_dict({"pixel_values": pv, "image_grid_thw": thw}, 2)
    assert [unpad_vision_inputs(s["pixel_values"], s["image_grid_thw"])[0].shape[0] for s in shards] == [6, 6]


def test_unpad_vision_inputs_rejects_flat_layout():
    with pytest.raises(ValueError, match="row-aligned"):
        unpad_vision_inputs(torch.zeros(6, 3), torch.tensor([[1, 2, 3]]))


def test_unpad_vision_inputs_rejects_too_few_patches():
    with pytest.raises(ValueError, match="needs 8 patches"):
        unpad_vision_inputs(torch.zeros(1, 4, 3), torch.tensor([[[1, 2, 4]]]))


def test_model_kwargs_forward_vision_and_mm_token_types():
    pv, thw = _two_rows()
    ids = torch.zeros(2, 5, dtype=torch.long)
    batch = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": ids,
        "pixel_values": pv,
        "image_grid_thw": thw,
        "mm_token_type_ids": ids,
    }
    kwargs = _build_sft_model_kwargs(batch, {}, ids, need_logits=True)
    assert kwargs["pixel_values"].shape == (12, 3)
    assert kwargs["image_grid_thw"].shape == (3, 3)
    assert "mm_token_type_ids" in kwargs
    assert "labels" not in kwargs


def test_model_kwargs_text_only_batches_are_unchanged():
    ids = torch.zeros(1, 4, dtype=torch.long)
    kwargs = _build_sft_model_kwargs({"input_ids": ids, "attention_mask": ids, "labels": ids}, {}, ids, False)
    assert set(kwargs) == {"input_ids", "use_cache", "attention_mask", "labels"}


def test_pixel_values_without_grid_is_an_error():
    ids = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="image_grid_thw"):
        _build_sft_model_kwargs(
            {"input_ids": ids, "labels": ids, "pixel_values": torch.zeros(1, 2, 3)}, {}, ids, False
        )


def test_loader_options_modality():
    assert HuggingfaceOptions().modality == "text"
    opts = HuggingfaceOptions(modality="vision_language", freeze_vision=True)
    assert opts.freeze_vision
    with pytest.raises(ValueError):
        HuggingfaceOptions(modality="audio")
