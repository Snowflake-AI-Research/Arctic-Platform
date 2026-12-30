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

"""The sampler advertises Inkling 2's image placeholder, from its media spec, and video only as frames."""

from types import SimpleNamespace

import pytest

# The vLLM stand-in of the worker tests: media_prompts imports without vLLM, and its fixture keeps it in place.
from tests.inference.unit_tests.test_worker_multimodal import _stand_in_vllm  # noqa: F401
from tests.inference.unit_tests.test_worker_multimodal import media_prompts_module as media_prompts


def _model_config(hf_config):
    mm_config = SimpleNamespace(media_io_kwargs={}, get_limit_per_prompt=lambda modality: 999)
    return SimpleNamespace(model="inkling2", max_model_len=4096, multimodal_config=mm_config, hf_config=hf_config)


@pytest.fixture
def every_codec(monkeypatch):
    """Video would decode here: only the spec can leave it out."""
    monkeypatch.setattr(media_prompts, "engine_media_io_kwargs", lambda model_config: {})
    every = frozenset({"image", "video"})
    monkeypatch.setattr(media_prompts, "decodable_modalities", lambda media_io_kwargs=None: every)
    monkeypatch.setattr(media_prompts, "_video_probe_failure", lambda media_io_kwargs: None)


@pytest.mark.parametrize(
    "hf_config, image_id",
    [
        # The config's image_token_id names the pad; a sampling prompt sends the <|content_image|> marker either way.
        (SimpleNamespace(model_type="inkling2", image_token_id=11, video_token_id=12), 200005),
        (SimpleNamespace(model_type="inkling2", text_config=SimpleNamespace(image_token_id=13)), 200005),
        # The released config.json has no image_token_id.
        (SimpleNamespace(model_type="inkling2", eos_token_id=200006), 200005),
    ],
    ids=["top_level", "text_config", "processor_default"],
)
def test_inkling2_advertises_its_image_placeholder_and_video_as_frames(every_codec, hf_config, image_id):
    # Video is no video kind of the model: it is served as frames, marked by the spec's frames placeholder.
    assert media_prompts.media_modalities(_model_config(hf_config)) == {"image": image_id, "video": 200055}


def test_inkling2_advertises_no_video_when_video_does_not_decode(every_codec, monkeypatch):
    monkeypatch.setattr(media_prompts, "_video_probe_failure", lambda media_io_kwargs: "RuntimeError: no codec")
    hf_config = SimpleNamespace(model_type="inkling2", eos_token_id=200006)
    assert media_prompts.media_modalities(_model_config(hf_config)) == {"image": 200005}


def test_qwen_still_advertises_video(every_codec):
    hf_config = SimpleNamespace(model_type="qwen4_exp", image_token_id=901, video_token_id=902)
    assert media_prompts.media_modalities(_model_config(hf_config)) == {"image": 901, "video": 902}
