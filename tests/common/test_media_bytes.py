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

"""Media bytes in a training batch become the kind's tensor leaves, through the model's processor."""

import dataclasses
import sys
import types

import pytest
import torch

from arctic_platform.common.packing import IMAGE_MEDIA
from arctic_platform.common.packing import MEDIA_BYTES_KEYS
from arctic_platform.common.packing import QWEN_VL_MEDIA_SPEC
from arctic_platform.common.packing import VIDEO_MEDIA
from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.packing import MediaPreprocessor
from arctic_platform.common.packing import MediaProcessing
from arctic_platform.common.packing import media_bytes_present

PNG = b"\x89PNG\r\n\x1a\nimage-%d"
MP4 = b"\x00\x00\x00\x18ftypmp42video-%d"


class _FakeProcessor(MediaPreprocessor):
    """vLLM's processor stand-in: an item of N bytes is a [1, 2, 2] grid of patches whose values are N."""

    def __init__(self, spec=QWEN_VL_MEDIA_SPEC, **kwargs):
        super().__init__("model-dir", spec, **kwargs)
        self.calls = []

    def process_item(self, modality, data, index):
        self.calls.append((modality, data, index))
        kind = IMAGE_MEDIA if modality == "image" else VIDEO_MEDIA
        return {
            kind.values_key: torch.full((4, 3), float(len(data))),
            kind.grid_key: torch.tensor([[1, 2, 2]]),
            "unrelated": torch.zeros(1),
        }


def _bytes(template, index):
    return torch.frombuffer(bytearray(template % index), dtype=torch.uint8)


def test_bytes_become_values_and_grids_in_item_order():
    preprocess = _FakeProcessor()
    batch = {
        "input_ids": torch.ones(2, 5, dtype=torch.long),
        "video_bytes": [_bytes(MP4, 0), _bytes(MP4, 10)],
        "video_row_ids": torch.tensor([0, 1]),
    }

    out = preprocess(batch)

    assert "video_bytes" not in out
    assert out["video_row_ids"].tolist() == [0, 1]
    assert out["video_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 2]]
    assert out["pixel_values_videos"].dtype == torch.bfloat16
    assert out["pixel_values_videos"][:, 0].tolist() == [float(len(MP4 % 0))] * 4 + [float(len(MP4 % 10))] * 4
    assert [(modality, data, index) for modality, data, index in preprocess.calls] == [
        ("video", MP4 % 0, 0),
        ("video", MP4 % 10, 1),
    ]
    assert out["input_ids"] is batch["input_ids"]


def test_raw_bytes_and_both_kinds():
    out = _FakeProcessor()({"image_bytes": [PNG % 1], "image_row_ids": torch.tensor([0]), "video_bytes": [MP4 % 2]})
    assert set(out) == {"pixel_values", "image_grid_thw", "image_row_ids", "pixel_values_videos", "video_grid_thw"}


def test_a_batch_without_media_bytes_is_returned_as_sent():
    batch = {"input_ids": torch.ones(1, 3), "pixel_values": torch.ones(4, 3)}
    assert _FakeProcessor()(batch) == batch
    assert media_bytes_present(batch) == []
    assert media_bytes_present({"video_bytes": [MP4 % 0], "image_bytes": [PNG % 0]}) == ["image_bytes", "video_bytes"]


def test_a_kind_comes_as_bytes_or_as_tensors_not_both():
    with pytest.raises(MediaBatchError, match="video_bytes or as pixel_values_videos and video_grid_thw, not both"):
        _FakeProcessor()({"video_bytes": [MP4 % 0], "pixel_values_videos": torch.ones(4, 3)})


def test_bytes_of_a_kind_the_model_does_not_take_are_refused():
    spec = dataclasses.replace(QWEN_VL_MEDIA_SPEC, kinds=(IMAGE_MEDIA,))
    with pytest.raises(MediaBatchError, match=r"takes \['image'\] media, not video_bytes"):
        _FakeProcessor(spec)({"video_bytes": [MP4 % 0]})


@pytest.mark.parametrize(
    ("items", "message"),
    [
        (torch.zeros(8, dtype=torch.uint8), "must be a list"),
        (b"\x00" * 8, "must be a list"),
        ([], "is empty"),
        ([torch.zeros(2, 4, dtype=torch.uint8)], r"video_bytes\[0\] must be a 1-D uint8 tensor"),
        ([torch.zeros(4, dtype=torch.float32)], r"video_bytes\[0\] must be a 1-D uint8 tensor"),
        (["not bytes"], r"video_bytes\[0\] must be bytes or a 1-D uint8 tensor"),
    ],
)
def test_malformed_bytes_leaves_are_refused(items, message):
    with pytest.raises(MediaBatchError, match=message):
        _FakeProcessor()({"video_bytes": items})


def test_a_spec_layout_turns_the_processor_output_into_the_batch_layout():
    def layout(kind, data):
        return data[kind.values_key] * 2, torch.tensor([[2, 1, 2]])

    spec = dataclasses.replace(QWEN_VL_MEDIA_SPEC, processor_layout=layout)
    out = _FakeProcessor(spec, dtype=torch.float32)({"image_bytes": [b"abcd"]})
    assert out["pixel_values"][0, 0].item() == 8.0
    assert out["image_grid_thw"].tolist() == [[2, 1, 2]]


def test_the_default_layout_names_what_the_processor_returned():
    class _OtherLayout(_FakeProcessor):
        def process_item(self, modality, data, index):
            return {"pixel_values_flat": torch.ones(1)}

    with pytest.raises(
        MediaBatchError, match=r"returned \['pixel_values_flat'\] for a image.*needs a processor_layout"
    ):
        _OtherLayout()({"image_bytes": [PNG % 0]})


def test_media_processing_reads_the_sampler_engine_arguments():
    processing = MediaProcessing.from_engine_kwargs(
        {
            "media_io_kwargs": {"video": {"video_backend": "pynvvideocodec"}},
            "video_pruning_rate": 0.0,
            "hf_overrides": {"vision_config": {"video_target_num_patches": 1024}},
            "tensor_parallel_size": 4,
            "trust_remote_code": True,
        }
    )
    assert processing == MediaProcessing(
        media_io_kwargs={"video": {"video_backend": "pynvvideocodec"}},
        video_pruning_rate=0.0,
        hf_overrides={"vision_config": {"video_target_num_patches": 1024}},
        trust_remote_code=True,
    )
    assert MediaProcessing.from_engine_kwargs({}) == MediaProcessing()


@pytest.mark.parametrize("rate", [0.1, 0.5, 1.0])
def test_training_refuses_video_pruning(rate):
    with pytest.raises(MediaBatchError, match="video pruning is not supported for training"):
        MediaProcessing(video_pruning_rate=rate)
    with pytest.raises(MediaBatchError, match="video_pruning_rate to 0"):
        MediaProcessing.from_engine_kwargs({"video_pruning_rate": rate})


def test_the_bytes_keys_name_every_kind():
    assert MEDIA_BYTES_KEYS == {"image": "image_bytes", "video": "video_bytes"}


def test_the_processor_is_built_once_with_the_sampler_settings_and_normalizes_on_the_cpu(monkeypatch):
    built, patched = [], []

    class _ModelConfig:
        def __init__(self, **kwargs):
            built.append(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.config", types.SimpleNamespace(ModelConfig=_ModelConfig))
    monkeypatch.setitem(
        sys.modules,
        "vllm.multimodal",
        types.SimpleNamespace(MULTIMODAL_REGISTRY=types.SimpleNamespace(create_processor=lambda config: object())),
    )
    monkeypatch.setitem(
        sys.modules,
        "arctic_platform.inference.vllm.required_patches",
        types.SimpleNamespace(apply_required_vllm_patches=lambda: patched.append(True)),
    )
    processing = MediaProcessing(
        media_io_kwargs={"video": {"video_backend": "pynvvideocodec"}}, video_pruning_rate=0.0, trust_remote_code=True
    )
    preprocess = MediaPreprocessor("model-dir", QWEN_VL_MEDIA_SPEC, processing)

    assert preprocess._built_processor() is preprocess._built_processor()
    assert patched == [True]
    assert built == [
        {
            "model": "model-dir",
            "tokenizer": "model-dir",
            "trust_remote_code": True,
            # vLLM's default for Qwen-VL leaves the pixels raw for its GPU to normalize; the trainer needs them
            # normalized.
            "mm_device_do_normalize": False,
            "limit_mm_per_prompt": {"image": 1, "video": 1},
            "media_io_kwargs": {"video": {"video_backend": "pynvvideocodec"}},
            "video_pruning_rate": 0.0,
        }
    ]


def test_items_decode_with_the_video_loader_the_sampler_picks_for_the_model(monkeypatch):
    decoded_with = []

    class MediaDecodeError(ValueError):
        pass

    def decode_media(prompt, media_io_kwargs):
        decoded_with.append(media_io_kwargs)
        raise MediaDecodeError("could not decode video 0 (stop here)")

    model_config = object()
    media_prompts = types.SimpleNamespace(
        MediaDecodeError=MediaDecodeError,
        decode_media=decode_media,
        engine_media_io_kwargs=lambda config: {
            "video": {"video_backend": "qwen3_vl" if config is model_config else "opencv"}
        },
    )
    monkeypatch.setitem(sys.modules, "arctic_platform.inference.server", types.ModuleType("server"))
    monkeypatch.setitem(sys.modules, "arctic_platform.inference.server.media_prompts", media_prompts)
    preprocess = MediaPreprocessor("model-dir", QWEN_VL_MEDIA_SPEC)
    monkeypatch.setattr(preprocess, "_built_processor", lambda: setattr(preprocess, "_model_config", model_config))

    with pytest.raises(MediaBatchError, match="could not decode video 3"):
        preprocess.process_item("video", MP4 % 0, 3)

    assert decoded_with == [{"video": {"video_backend": "qwen3_vl"}}]
