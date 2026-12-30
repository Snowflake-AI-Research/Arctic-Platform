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

"""Inkling 2 takes video as timestamped frames: per frame ``<{t:.1f} seconds>`` then one image placeholder."""

import asyncio
import io
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

# The vLLM stand-in of the worker tests: media_prompts imports without vLLM, and its fixture keeps it in place.
from tests.inference.unit_tests.test_worker_multimodal import MP4
from tests.inference.unit_tests.test_worker_multimodal import PNG
from tests.inference.unit_tests.test_worker_multimodal import _stand_in_vllm  # noqa: F401
from tests.inference.unit_tests.test_worker_multimodal import _video_libraries
from tests.inference.unit_tests.test_worker_multimodal import media_prompts_module as media_prompts

from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_MARKER_ID
from arctic_platform.common.packing.media_spec import INKLING2_VIDEO_FRAMES_TOKEN_ID
from arctic_platform.common.packing.media_spec import frame_timestamp_text
from arctic_platform.common.packing.media_spec import media_spec_for

# A sampling prompt marks each image, a frame included, with <|content_image|> alone; the engine adds the pads.
IMAGE_MARKER = INKLING2_IMAGE_MARKER_ID
VIDEO_PAD = INKLING2_VIDEO_FRAMES_TOKEN_ID


class _Tokenizer:
    """Each character is one token (its code point + 1000); records what it encodes."""

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append((text, add_special_tokens))
        return [1000 + ord(c) for c in text]


def _ts(text):
    return [1000 + ord(c) for c in text]


def _clip(total, height=50, width=85):
    """``total`` RGB frames, frame i filled with i."""
    return np.stack([np.full((height, width, 3), i, dtype=np.uint8) for i in range(total)])


class _Loaders:
    """vLLM's loaders: images keep their bytes; a video is the frames ``VideoMediaIO`` picks, with metadata."""

    def __init__(self, clips, fps=10.0):
        self.clips, self.fps = clips, fps
        self.images, self.videos, self.num_frames = [], [], []

    def install(self, monkeypatch):
        loaders = self

        class MediaWithBytes:
            def __init__(self, media, original_bytes):
                self.media, self.original_bytes = media, original_bytes

        class MediaDecodedBudget:
            pass

        class ImageMediaIO:
            def __init__(self, image_mode="RGB", *, decoded_budget=None, **kwargs):
                pass

            @classmethod
            def merge_kwargs(cls, default, runtime):
                return {**(default or {}), **(runtime or {})}

            def load_bytes(self, data):
                loaders.images.append(data)
                return MediaWithBytes(f"image{len(loaders.images)}", data)

        class VideoMediaIO:
            def __init__(self, image_io, num_frames=32, **kwargs):
                self.num_frames = num_frames
                loaders.num_frames.append(num_frames)

            @classmethod
            def merge_kwargs(cls, default, runtime):
                return {**(default or {}), **(runtime or {})}

            def load_bytes(self, data):
                loaders.videos.append(data)
                clip = loaders.clips[data]
                if isinstance(clip, BaseException):
                    raise clip
                total = len(clip)
                # vLLM's OpenCV loader: every frame of a shorter clip, else num_frames spread evenly.
                if self.num_frames == -1 or total < self.num_frames:
                    indices = list(range(total))
                else:
                    indices = np.linspace(0, total - 1, self.num_frames, dtype=int).tolist()
                metadata = {"total_num_frames": total, "fps": loaders.fps, "frames_indices": indices}
                return MediaWithBytes((clip[indices], metadata), data)

        for name, attr, cls in (
            ("image", "ImageMediaIO", ImageMediaIO),
            ("video", "VideoMediaIO", VideoMediaIO),
            ("base", "MediaDecodedBudget", MediaDecodedBudget),
        ):
            module = types.ModuleType(f"vllm.multimodal.media.{name}")
            setattr(module, attr, cls)
            monkeypatch.setitem(sys.modules, module.__name__, module)
        return self


class _Renderer:
    def __init__(self, image_limit=999):
        self.image_limit = image_limit
        self.checked = []

    def get_mm_processor(self):
        return SimpleNamespace(info=SimpleNamespace(validate_num_items=self._validate))

    def _validate(self, modality, num_items):
        self.checked.append((modality, num_items))
        if num_items > self.image_limit:
            import importlib

            raise importlib.import_module("vllm.exceptions").VLLMValidationError(
                f"At most {self.image_limit} {modality}(s) may be provided in one prompt."
            )


def _model_config(model_type="inkling2", media_io_kwargs=None, limits=None):
    mm_config = SimpleNamespace(
        media_io_kwargs=media_io_kwargs or {}, get_limit_per_prompt=lambda m: (limits or {}).get(m, 999)
    )
    hf_config = SimpleNamespace(model_type=model_type, eos_token_id=200006)
    return SimpleNamespace(model=model_type, max_model_len=4096, multimodal_config=mm_config, hf_config=hf_config)


def _frames(data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "PNG" and image.mode == "RGB"
        return np.asarray(image)


def _run(prompt, model_config=None, renderer=None, tokenizer=None):
    tokenizer = tokenizer or _Tokenizer()
    return asyncio.run(
        media_prompts.to_engine_prompt(
            prompt, model_config or _model_config(), renderer or _Renderer(), get_tokenizer=lambda: tokenizer
        )
    )


@pytest.fixture
def opencv(monkeypatch):
    _video_libraries(monkeypatch, "cv2")


VIDEO = MP4 + b"clip"


def test_the_inkling_spec_takes_video_as_frames_and_no_video_kind():
    spec = media_spec_for("inkling2")
    assert spec.modalities == ("image",)
    assert spec.video_frames_token_id == 200055
    assert media_spec_for("qwen4_exp").video_frames_token_id is None


@pytest.mark.parametrize("index, fps, text", [(0, 30.0, "<0.0 seconds>"), (45, 30.0, "<1.5 seconds>"),
                                               (7, 3.0, "<2.3 seconds>"), (299, 29.97, "<10.0 seconds>")])
def test_timestamp_text(index, fps, text):
    assert frame_timestamp_text(index, fps) == text


def test_a_video_becomes_its_frames_each_after_its_timestamp(monkeypatch, opencv):
    loaders = _Loaders({VIDEO: _clip(100)}).install(monkeypatch)
    tokenizer = _Tokenizer()
    prompt = {"prompt_token_ids": [1, VIDEO_PAD, 2], "multi_modal_data": {"video": [VIDEO]}}

    sent = _run(prompt, tokenizer=tokenizer)

    picked = np.linspace(0, 99, 32, dtype=int).tolist()
    expected = [1]
    for index in picked:
        expected += _ts(f"<{index / 10.0:.1f} seconds>") + [IMAGE_MARKER]
    expected += [2]
    assert sent["prompt_token_ids"] == expected
    assert set(sent["multi_modal_data"]) == {"image"}
    images = sent["multi_modal_data"]["image"]
    assert len(images) == 32 and loaders.num_frames == [32]
    assert [int(_frames(i.original_bytes)[0, 0, 0]) for i in images] == picked
    assert _frames(images[0].original_bytes).shape == (50, 85, 3)
    assert all(add is False for _text, add in tokenizer.calls)
    assert VIDEO_PAD not in sent["prompt_token_ids"]


def test_a_short_clip_gives_every_frame_and_num_frames_comes_from_the_engine(monkeypatch, opencv):
    loaders = _Loaders({VIDEO: _clip(5)}, fps=2.0).install(monkeypatch)
    config = _model_config(media_io_kwargs={"video": {"num_frames": 8}})

    sent = _run({"prompt_token_ids": [VIDEO_PAD], "multi_modal_data": {"video": VIDEO}}, model_config=config)

    assert loaders.num_frames == [8]
    expected = []
    for index in range(5):
        expected += _ts(f"<{index / 2.0:.1f} seconds>") + [IMAGE_MARKER]
    assert sent["prompt_token_ids"] == expected


def test_images_and_videos_keep_their_order(monkeypatch, opencv):
    other = MP4 + b"other"
    _Loaders({VIDEO: _clip(2), other: _clip(1)}, fps=1.0).install(monkeypatch)
    a, b = PNG + b"a", PNG + b"b"
    prompt = {
        "prompt_token_ids": [IMAGE_MARKER, VIDEO_PAD, 5, IMAGE_MARKER, VIDEO_PAD],
        "multi_modal_data": {"image": [a, b], "video": [VIDEO, other]},
    }

    sent = _run(prompt)

    t0, t1 = _ts("<0.0 seconds>"), _ts("<1.0 seconds>")
    assert sent["prompt_token_ids"] == (
        [IMAGE_MARKER] + t0 + [IMAGE_MARKER] + t1 + [IMAGE_MARKER] + [5, IMAGE_MARKER] + t0 + [IMAGE_MARKER]
    )
    got = [i.original_bytes for i in sent["multi_modal_data"]["image"]]
    assert got[0] == a and got[3] == b
    assert [int(_frames(g)[0, 0, 0]) for g in (got[1], got[2], got[4])] == [0, 1, 0]


def test_image_uuids_follow_images_and_video_frames_are_hashed(monkeypatch, opencv):
    _Loaders({VIDEO: _clip(2)}).install(monkeypatch)
    prompt = {
        "prompt_token_ids": [VIDEO_PAD, IMAGE_MARKER],
        "multi_modal_data": {"image": [PNG], "video": [VIDEO]},
        "multi_modal_uuids": {"image": "image-id", "video": ["video-id"]},
    }

    sent = _run(prompt)

    assert sent["multi_modal_uuids"] == {"image": [None, None, "image-id"]}
    assert prompt["multi_modal_uuids"] == {"image": "image-id", "video": ["video-id"]}


def test_video_only_uuid_is_not_forwarded_to_image_frames(monkeypatch, opencv):
    _Loaders({VIDEO: _clip(2)}).install(monkeypatch)
    sent = _run({
        "prompt_token_ids": [VIDEO_PAD],
        "multi_modal_data": {"video": [VIDEO]},
        "multi_modal_uuids": {"video": "video-id"},
    })
    assert sent["multi_modal_uuids"] == {}


@pytest.mark.parametrize("uuids", [{"image": ["one", "two"]}, {"video": ["one", "two"]}])
def test_mismatched_media_uuids_are_refused(monkeypatch, opencv, uuids):
    _Loaders({VIDEO: _clip(2)}).install(monkeypatch)
    prompt = {
        "prompt_token_ids": [IMAGE_MARKER, VIDEO_PAD],
        "multi_modal_data": {"image": [PNG], "video": [VIDEO]},
        "multi_modal_uuids": uuids,
    }
    with pytest.raises(ValueError, match="multi_modal_uuids.*entries"):
        _run(prompt)


@pytest.mark.parametrize("failure", [ValueError("bad clip"), OSError("bad clip")])
def test_a_video_that_does_not_decode_is_the_callers_and_reaches_nothing(monkeypatch, opencv, failure):
    loaders = _Loaders({VIDEO: failure}).install(monkeypatch)
    with pytest.raises(media_prompts.MediaDecodeError, match="could not decode video 0"):
        _run({"prompt_token_ids": [VIDEO_PAD], "multi_modal_data": {"video": [VIDEO]}})
    assert loaders.images == []


def test_bytes_that_are_not_a_video_are_refused(monkeypatch, opencv):
    _Loaders({}).install(monkeypatch)
    with pytest.raises(media_prompts.MediaDecodeError, match="unsupported format"):
        _run({"prompt_token_ids": [VIDEO_PAD], "multi_modal_data": {"video": [b"not a video"]}})


def test_frames_count_against_the_image_limit(monkeypatch, opencv):
    _Loaders({VIDEO: _clip(40)}).install(monkeypatch)
    renderer = _Renderer(image_limit=10)
    with pytest.raises(media_prompts.MediaDecodeError, match="At most 10 image"):
        _run({"prompt_token_ids": [VIDEO_PAD], "multi_modal_data": {"video": [VIDEO]}}, renderer=renderer)
    assert renderer.checked == [("image", 32)]


def test_placeholder_counts_must_match_the_videos(monkeypatch, opencv):
    _Loaders({VIDEO: _clip(3)}).install(monkeypatch)
    with pytest.raises(ValueError, match="video placeholders"):
        _run({"prompt_token_ids": [1, 2], "multi_modal_data": {"video": [VIDEO]}})


def test_no_video_decoder_is_refused(monkeypatch):
    _video_libraries(monkeypatch)
    _Loaders({VIDEO: _clip(3)}).install(monkeypatch)
    with pytest.raises(media_prompts.MediaDecodeError, match="video decoding is not available"):
        _run({"prompt_token_ids": [VIDEO_PAD], "multi_modal_data": {"video": [VIDEO]}})


def test_inkling_advertises_video_only_when_it_decodes(monkeypatch, opencv):
    assert media_prompts.media_modalities(_model_config()) == {"image": IMAGE_MARKER, "video": VIDEO_PAD}
    # No image slots: nothing to serve frames as.
    assert media_prompts.media_modalities(_model_config(limits={"image": 0})) == {}
    monkeypatch.setattr(media_prompts, "_video_probe_failure", lambda media_io_kwargs: "RuntimeError: no codec")
    assert media_prompts.media_modalities(_model_config()) == {"image": IMAGE_MARKER}


def test_inkling_without_a_video_library_keeps_images_only(monkeypatch):
    _video_libraries(monkeypatch)
    assert media_prompts.media_modalities(_model_config()) == {"image": IMAGE_MARKER}


def test_qwen_video_is_one_video_item(monkeypatch, opencv):
    loaders = _Loaders({VIDEO: _clip(3)}).install(monkeypatch)
    config = _model_config(model_type="qwen4_exp")
    config.hf_config.image_token_id, config.hf_config.video_token_id = 901, 902
    assert media_prompts.media_modalities(config) == {"image": 901, "video": 902}

    sent = _run({"prompt_token_ids": [1, 902], "multi_modal_data": {"video": [VIDEO]}}, model_config=config)

    assert sent["prompt_token_ids"] == [1, 902]
    [video] = sent["multi_modal_data"]["video"]
    assert video.original_bytes == VIDEO and loaders.images == []


@pytest.mark.parametrize(
    "token_ids, media",
    [
        # Bare pads, the layout before the marker: vLLM 0.35.0 would find no <|content_image|> to expand.
        ([1, 200054, 200054, 2], {"image": [PNG + b"a"]}),
        # The chat template's marker and one pad: the engine would add the pads after the one already there.
        ([1, IMAGE_MARKER, 200054, 2], {"image": [PNG + b"a"]}),
        ([1, IMAGE_MARKER, 200054, VIDEO_PAD], {"image": [PNG + b"a"], "video": [VIDEO]}),
    ],
    ids=["bare_pads", "marker_and_pad", "with_video"],
)
def test_a_prompt_with_image_pads_is_refused_before_the_engine(monkeypatch, opencv, token_ids, media):
    loaders = _Loaders({VIDEO: _clip(2)}).install(monkeypatch)
    with pytest.raises(ValueError, match="marks each image with 200005 alone"):
        _run({"prompt_token_ids": token_ids, "multi_modal_data": media})
    assert loaders.images == []


def test_qwen_prompts_are_not_checked_for_inkling_pads(monkeypatch):
    # 200054 is an ordinary id to a model whose spec samples with its own placeholder ids.
    hf_config = SimpleNamespace(model_type="qwen4_exp", image_token_id=901, video_token_id=902)
    media_prompts._refuse_engine_pads({"prompt_token_ids": [200054, 901]}, hf_config)
