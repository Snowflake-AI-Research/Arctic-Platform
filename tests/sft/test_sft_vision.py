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
"""Vision-language SFT: images as Arctic's media leaves through the on-prem split and ``run_sft_pipeline``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.utils.batch import _split_batch
from arctic_platform.model.loaders.huggingface import HuggingfaceOptions
from arctic_platform.sft.processor import _build_sft_model_kwargs
from arctic_platform.sft.processor import _check_media

MERGE = 2


def _microbatch():
    # row 0: two images (4 + 8 patches); row 1: no image; row 2: one image (4 patches). D=3.
    ids = torch.arange(3 * 5).reshape(3, 5)
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": ids,
        "pixel_values": torch.arange(16 * 3, dtype=torch.float32).reshape(16, 3),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 4], [1, 2, 2]]),
        "image_row_ids": torch.tensor([0, 0, 2]),
    }


def _engine(vision: bool = True):
    config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=MERGE) if vision else None)
    return SimpleNamespace(module=SimpleNamespace(config=config))


def test_split_batch_cuts_each_microbatch_images_with_their_rows():
    mb = _microbatch()
    shards, _ = _split_batch({"batch": [mb], "meta": {"spatial_merge_size": MERGE}, "processing": {}}, 2)
    first, second = (shard["batch"][0] for shard in shards)
    assert first["input_ids"].tolist() == mb["input_ids"][:2].tolist()
    assert first["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 4]]
    assert first["image_row_ids"].tolist() == [0, 0]
    assert torch.equal(first["pixel_values"], mb["pixel_values"][:12])
    assert second["input_ids"].tolist() == mb["input_ids"][2:].tolist()
    assert second["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert second["image_row_ids"].tolist() == [0]
    assert torch.equal(second["pixel_values"], mb["pixel_values"][12:])


def test_split_batch_without_merge_size_or_as_one_dict_still_refuses_media():
    with pytest.raises(MediaBatchError, match="spatial_merge_size"):
        _split_batch({"batch": [_microbatch()], "meta": {}, "processing": {}}, 2)
    with pytest.raises(MediaBatchError):
        _split_batch({"batch": _microbatch(), "meta": {"spatial_merge_size": MERGE}, "processing": {}}, 2)


def test_split_batch_one_worker_passes_media_through():
    mb = _microbatch()
    shards, _ = _split_batch({"batch": [mb], "meta": {}, "processing": {}}, 1)
    assert torch.equal(shards[0]["batch"][0]["pixel_values"], mb["pixel_values"])


def test_check_media_accepts_images_in_row_order():
    _check_media(_engine(), _microbatch())
    _check_media(_engine(vision=False), {"input_ids": torch.zeros(1, 4, dtype=torch.long)})


@pytest.mark.parametrize(
    "change, match",
    [
        ({"image_row_ids": torch.tensor([2, 0, 0])}, "non-decreasing"),
        ({"pixel_values": torch.zeros(15, 3)}, "patches"),
        ({"image_row_ids": None}, "together"),
        ({"pixel_values_videos": torch.zeros(4, 3)}, "images only"),
    ],
)
def test_check_media_refuses_bad_or_unsupported_media(change, match):
    with pytest.raises(MediaBatchError, match=match):
        _check_media(_engine(), {**_microbatch(), **change})


def test_check_media_refuses_images_for_a_text_model():
    with pytest.raises(MediaBatchError, match="vision_language"):
        _check_media(_engine(vision=False), _microbatch())


def test_model_kwargs_forward_flat_images_and_mm_token_types():
    batch = {**_microbatch(), "mm_token_type_ids": torch.zeros(3, 5, dtype=torch.long)}
    kwargs = _build_sft_model_kwargs(batch, {}, batch["labels"], need_logits=True)
    assert torch.equal(kwargs["pixel_values"], batch["pixel_values"])
    assert torch.equal(kwargs["image_grid_thw"], batch["image_grid_thw"])
    assert "image_row_ids" not in kwargs
    assert "mm_token_type_ids" in kwargs
    assert "labels" not in kwargs


def test_model_kwargs_text_only_batches_are_unchanged():
    ids = torch.zeros(1, 4, dtype=torch.long)
    kwargs = _build_sft_model_kwargs({"input_ids": ids, "attention_mask": ids, "labels": ids}, {}, ids, False)
    assert set(kwargs) == {"input_ids", "use_cache", "attention_mask", "labels"}


def test_loader_options_modality():
    assert HuggingfaceOptions().modality == "text"
    opts = HuggingfaceOptions(modality="vision_language", freeze_vision=True)
    assert opts.freeze_vision
    with pytest.raises(ValueError):
        HuggingfaceOptions(modality="audio")
