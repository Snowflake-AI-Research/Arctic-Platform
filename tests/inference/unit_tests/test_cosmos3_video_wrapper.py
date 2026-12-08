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
"""Cosmos3 video prompts expand the chat template's whole video wrapper (huggingface/transformers#51229,
vllm-project/vllm#70521); images and other models on the same processors are unchanged."""

import dataclasses
import importlib
from types import SimpleNamespace

import pytest

from arctic_platform.inference.vllm import cosmos3_video_wrapper as fix

# nvidia/Cosmos3-Nano's config.json ids.
START, IMAGE, VIDEO, END = 151652, 151655, 151656, 151653
WRAPPER = "<|vision_start|><|video_pad|><|vision_end|>"


def test_text_wrappers_collapse_to_the_bare_video_token():
    text = f"a{WRAPPER}b<|vision_start|><|image_pad|><|vision_end|>c{WRAPPER}<|video_pad|>"
    assert fix.collapse_video_wrappers(text) == (
        "a<|video_pad|>b<|vision_start|><|image_pad|><|vision_end|>c<|video_pad|><|video_pad|>"
    )


@pytest.mark.parametrize(
    "token_ids, expected",
    [
        ([1, START, VIDEO, END, 2], [1, START, VIDEO, END, 2]),
        ([1, VIDEO, 2], [1, START, VIDEO, END, 2]),
        ([VIDEO, START, VIDEO, END], [START, VIDEO, END, START, VIDEO, END]),
        ([START, IMAGE, END], [START, IMAGE, END]),
    ],
    ids=["wrapped", "bare", "bare-then-wrapped", "image"],
)
def test_bare_video_tokens_get_the_wrapper(token_ids, expected):
    assert fix.wrap_bare_video_tokens(token_ids, START, VIDEO, END) == expected


class _Processor:
    """Stands in for transformers' Qwen3VLProcessor: records the text it was asked to expand."""

    vision_start_token = "<|vision_start|>"
    video_token = "<|video_pad|>"
    vision_end_token = "<|vision_end|>"

    def __call__(self, images=None, text=None, videos=None, **kwargs):
        return text


def test_the_processor_replaces_the_whole_wrapper_and_keeps_images():
    processor = _Processor()
    processor.__class__ = fix._wrapper_replacing_processor_cls(_Processor)
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    assert processor(text=f"x{WRAPPER}{image}") == f"x<|video_pad|>{image}"
    assert processor(None, [WRAPPER, "<|video_pad|>"]) == ["<|video_pad|>", "<|video_pad|>"]
    assert isinstance(processor, _Processor)
    assert _Processor()(text=WRAPPER) == WRAPPER


@dataclasses.dataclass
class _Replacement:
    modality: str
    target: object
    replacement: object


class _Cosmos3Info:
    def get_hf_config(self):
        return SimpleNamespace(vision_start_token_id=START, video_token_id=VIDEO, vision_end_token_id=END)


class _Qwen4Info:
    """Another model on the same processors (qwen4_exp has its own processing info)."""

    get_hf_config = _Cosmos3Info.get_hf_config


def _multimodal_processor_cls():
    class Processor:
        def __init__(self, info):
            self.info = info

        def _get_prompt_updates(self):
            return [_Replacement("image", "<|image_pad|>", "i"), _Replacement("video", "<|video_pad|>", "v")]

        def _apply_prompt_updates(self, token_ids, updates):
            return token_ids

    fix._patch_get_prompt_updates(Processor, _Cosmos3Info)
    fix._patch_apply_prompt_updates(Processor, _Cosmos3Info)
    return Processor


def test_cosmos3_video_target_is_the_whole_wrapper():
    processor = _multimodal_processor_cls()(_Cosmos3Info())
    image, video = processor._get_prompt_updates()
    assert image == _Replacement("image", "<|image_pad|>", "i")
    assert video == _Replacement("video", [START, VIDEO, END], "v")
    assert processor._apply_prompt_updates([1, VIDEO, 2], None) == [1, START, VIDEO, END, 2]


def test_other_models_keep_their_targets_and_prompts():
    processor = _multimodal_processor_cls()(_Qwen4Info())
    assert [u.target for u in processor._get_prompt_updates()] == ["<|image_pad|>", "<|video_pad|>"]
    assert processor._apply_prompt_updates([1, VIDEO, 2], None) == [1, VIDEO, 2]


_MISSING = object()


@pytest.fixture
def restore_cosmos3_video_patches(monkeypatch):
    """Put back, after the test, every vLLM attribute ``ensure_cosmos3_video_wrapper_fix`` may patch."""
    pytest.importorskip("vllm")
    try:  # As ensure_cosmos3_video_wrapper_fix guards them: a vLLM without these has nothing to patch.
        cosmos3_info = fix._cosmos3_processing_info()
        from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor
    except ImportError as error:
        pytest.skip(f"this vLLM does not serve Cosmos3: {error}")
    module = importlib.import_module(cosmos3_info.__module__)
    processors = {Qwen3VLMultiModalProcessor}
    for value in vars(module).values():
        if isinstance(value, type) and issubclass(value, Qwen3VLMultiModalProcessor):
            processors.add(value)
    targets = [(cosmos3_info, "get_hf_processor")]
    targets += [(cls, name) for cls in processors for name in ("_get_prompt_updates", "_apply_prompt_updates")]
    saved = {(cls, name): vars(cls).get(name, _MISSING) for cls, name in targets}
    # Patch afresh in this test; monkeypatch puts the flag back after the attributes above.
    monkeypatch.setattr(fix, "_PATCHED", False)
    yield
    for (cls, name), value in saved.items():
        if value is _MISSING:
            if name in vars(cls):
                delattr(cls, name)
        else:
            setattr(cls, name, value)


def test_the_plugin_patches_cosmos3_only(monkeypatch, restore_cosmos3_video_patches):
    from vllm.model_executor.models.qwen3_vl import Qwen3VLProcessingInfo

    from arctic_platform.inference.vllm.plugin import arctic_inference_plugin

    monkeypatch.delenv("ARCTIC_INFERENCE_ENABLED", raising=False)
    qwen3_vl_get_hf_processor = Qwen3VLProcessingInfo.get_hf_processor
    arctic_inference_plugin()
    fix.ensure_cosmos3_video_wrapper_fix()
    cosmos3_info = fix._cosmos3_processing_info()
    assert "get_hf_processor" in vars(cosmos3_info)
    assert Qwen3VLProcessingInfo.get_hf_processor is qwen3_vl_get_hf_processor
