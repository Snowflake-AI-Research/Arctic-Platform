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
"""Qwen-VL and Cosmos3 video prompts expand the whole video wrapper; other modalities stay unchanged."""

import dataclasses
import importlib
import sys
from types import SimpleNamespace

import pytest

from arctic_platform.inference.vllm import qwen_vl_video_wrapper as fix
from tests.inference.real_vllm import use_real_vllm

# nvidia/Cosmos3-Nano's config.json ids.
START, IMAGE, VIDEO, END = 151652, 151655, 151656, 151653
WRAPPER = "<|vision_start|><|video_pad|><|vision_end|>"
MODEL_TYPES = ("cosmos3_omni", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen4_exp")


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
    assert processor(text=f"x{WRAPPER}{image}", videos=[object()]) == f"x<|video_pad|>{image}"
    assert processor(None, [WRAPPER, "<|video_pad|>"], [object()]) == ["<|video_pad|>", "<|video_pad|>"]
    assert processor(images=[object()], text=WRAPPER) == WRAPPER
    assert processor(text=WRAPPER, videos=[]) == WRAPPER
    assert isinstance(processor, _Processor)
    assert _Processor()(text=WRAPPER) == WRAPPER


@dataclasses.dataclass
class _Replacement:
    modality: str
    target: object
    replacement: object


class _Cosmos3Info:
    def __init__(self, model_type="cosmos3_omni"):
        self.model_type = model_type

    def get_hf_config(self):
        return SimpleNamespace(model_type=self.model_type, vision_start_token_id=START, video_token_id=VIDEO,
                               vision_end_token_id=END)


def _multimodal_processor_cls():
    class Processor:
        def __init__(self, info):
            self.info = info

        def _get_prompt_updates(self):
            return [_Replacement("image", "<|image_pad|>", "i"), _Replacement("video", "<|video_pad|>", "v")]

        def _apply_prompt_updates(self, token_ids, mm_prompt_updates):
            return token_ids

    fix._patch_get_prompt_updates(Processor)
    fix._patch_apply_prompt_updates(Processor)
    return Processor


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_affected_models_target_the_whole_wrapper(model_type):
    processor = _multimodal_processor_cls()(_Cosmos3Info(model_type))
    image, video = processor._get_prompt_updates()
    assert image == _Replacement("image", "<|image_pad|>", "i")
    assert video == _Replacement("video", [START, VIDEO, END], "v")
    assert processor._apply_prompt_updates([1, VIDEO, 2], {"video": [[object()]]}) == [1, START, VIDEO, END, 2]


@pytest.mark.parametrize("updates", [{}, {"image": [[object()]]}, {"video": []}, {"video": [[]]}])
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_without_video_updates_leaves_video_tokens_unchanged(updates, model_type):
    processor = _multimodal_processor_cls()(_Cosmos3Info(model_type))
    prompt = [1, VIDEO, 2, START, IMAGE, END]
    assert processor._apply_prompt_updates(prompt, mm_prompt_updates=updates) == prompt


@pytest.mark.parametrize("model_type", ["lfm3_vl", "cosmos3_edge", "unrelated"])
def test_other_models_keep_their_targets_and_prompts(model_type):
    processor = _multimodal_processor_cls()(_Cosmos3Info(model_type))
    assert [u.target for u in processor._get_prompt_updates()] == ["<|image_pad|>", "<|video_pad|>"]
    assert processor._apply_prompt_updates([1, VIDEO, 2], {"video": [[object()]]}) == [1, VIDEO, 2]


_MISSING = object()
# The class attributes the patch may set on the multimodal processors and processing info.
_PATCHED_NAMES = ("_get_prompt_updates", "_apply_prompt_updates", "get_hf_processor")


@pytest.fixture
def real_vllm(monkeypatch):
    """The real vLLM's Qwen3-VL and Cosmos3 classes, with what the patch sets on them and ``fix._PATCHED`` put back
    after the test.

    Other tests leave stand-in vllm modules in sys.modules, some with an empty __path__; the real vLLM is put in
    their place for the test (``use_real_vllm``, which imports it once per process), or the test skips without one.
    """
    use_real_vllm(monkeypatch, "vllm.model_executor.models.qwen3_vl")
    from vllm.model_executor.models import qwen3_vl

    # vLLM 0.35.0 targets the whole wrapper itself when transformers is 5.25 or later; with the pinned transformers
    # (5.20.2), whose processor these tests stand in for, it targets the bare video token, as 0.34.0 did.
    if hasattr(qwen3_vl.Qwen3VLMultiModalProcessor, "_expands_only_video_token"):
        monkeypatch.setattr(qwen3_vl.Qwen3VLMultiModalProcessor, "_expands_only_video_token", True)
    cosmos3_info = fix._cosmos3_processing_info()
    module = importlib.import_module(cosmos3_info.__module__)
    classes = {qwen3_vl.Qwen3VLMultiModalProcessor, qwen3_vl.Qwen3VLProcessingInfo, cosmos3_info}
    classes.update(
        value
        for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, qwen3_vl.Qwen3VLMultiModalProcessor)
    )
    saved = {(cls, name): vars(cls).get(name, _MISSING) for cls in classes for name in _PATCHED_NAMES}
    already_patched = fix._PATCHED
    # Patch from a clear flag, so the test applies the patch itself even when an earlier test in this process did.
    fix._PATCHED = False
    try:
        yield SimpleNamespace(qwen3_vl=qwen3_vl, cosmos3_info=cosmos3_info, already_patched=already_patched)
    finally:
        for (cls, name), value in saved.items():
            if value is not _MISSING:
                setattr(cls, name, value)
            elif name in vars(cls):
                delattr(cls, name)
        fix._PATCHED = already_patched


def _real_info(info_cls, hf_processor, model_type="cosmos3_omni"):
    """A real *info_cls* (vLLM's Cosmos3 or Qwen3-VL processing info) over a context with Cosmos3-Nano's ids."""
    config = SimpleNamespace(model_type=model_type, vision_start_token_id=START, video_token_id=VIDEO,
                             vision_end_token_id=END)
    ctx = SimpleNamespace(
        get_hf_config=lambda *args, **kwargs: config,
        get_hf_processor=lambda *args, **kwargs: hf_processor,
        get_merged_mm_kwargs=lambda kwargs, **_: dict(kwargs),
        get_tokenizer=lambda: None,
    )
    return info_cls(ctx)


def _hf_processor():
    """A transformers processor that expands only the bare video token: it overrides ``replace_video_token``, as
    transformers 5.20.2's Qwen3-VL processor does, so vLLM's own video target is the bare ``<|video_pad|>``."""
    from transformers import ProcessorMixin

    class Processor(ProcessorMixin):
        def replace_video_token(self, *args, **kwargs):
            raise AssertionError("not called")

    processor = object.__new__(Processor)
    processor.image_token_id = IMAGE
    processor.image_processor = SimpleNamespace(merge_size=2)
    return processor


def _real_updates(processor_cls, info):
    """vLLM's own ``_get_prompt_updates`` on *info*, by modality (only the targets are read)."""
    processor = object.__new__(processor_cls)
    processor.info = info
    return {update.modality: update for update in processor._get_prompt_updates(None, {}, None)}


def test_real_vllm_cosmos3_video_target_is_the_whole_wrapper(real_vllm):
    qwen3_vl, cosmos3_info = real_vllm.qwen3_vl, real_vllm.cosmos3_info
    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
    qwen3_vl_get_hf_processor = vars(qwen3_vl.Qwen3VLProcessingInfo)["get_hf_processor"]
    if not real_vllm.already_patched:
        # Unpatched, vLLM targets the bare video token for Cosmos3 too: what the patch fixes.
        assert _real_updates(processor_cls, _real_info(cosmos3_info, _hf_processor()))["video"].target == [VIDEO]

    # Record the token ids vLLM's _apply_prompt_updates is given (the patch wraps the method it finds).
    seen = []

    def apply_prompt_updates(self, token_ids, mm_prompt_updates):
        seen.append(list(token_ids))
        return token_ids, {}

    processor_cls._apply_prompt_updates = apply_prompt_updates
    fix.ensure_qwen_vl_video_wrapper_fix()
    assert fix._PATCHED

    cosmos3 = _real_info(cosmos3_info, _hf_processor())
    updates = _real_updates(processor_cls, cosmos3)
    assert updates["video"].target == [START, VIDEO, END]
    assert updates["image"].target == [IMAGE]
    assert getattr(type(cosmos3.get_hf_processor()), "_arctic_replaces_video_wrapper", False)
    processor = object.__new__(processor_cls)
    processor.info = cosmos3
    processor._apply_prompt_updates([1, VIDEO, 2, START, VIDEO, END], {"video": [[object()]]})
    assert seen[-1] == [1, START, VIDEO, END, 2, START, VIDEO, END]
    processor._apply_prompt_updates([1, VIDEO, 2, START, IMAGE, END], {"image": [[object()]]})
    assert seen[-1] == [1, VIDEO, 2, START, IMAGE, END]

    qwen3 = _real_info(qwen3_vl.Qwen3VLProcessingInfo, _hf_processor(), "qwen3_vl")
    assert _real_updates(processor_cls, qwen3)["video"].target == [START, VIDEO, END]
    assert vars(qwen3_vl.Qwen3VLProcessingInfo)["get_hf_processor"] is not qwen3_vl_get_hf_processor
    assert getattr(type(qwen3.get_hf_processor()), "_arctic_replaces_video_wrapper", False)


def test_real_vllm_applies_only_the_requested_modality(real_vllm):
    from vllm.multimodal.processing.processor import PromptUpdateDetails, ResolvedPromptUpdate, UpdateMode

    fix.ensure_qwen_vl_video_wrapper_fix()
    processor = object.__new__(real_vllm.qwen3_vl.Qwen3VLMultiModalProcessor)
    processor.info = _real_info(real_vllm.cosmos3_info, _hf_processor())

    image = ResolvedPromptUpdate(
        "image", 0, UpdateMode.REPLACE, [IMAGE], PromptUpdateDetails.from_seq([IMAGE, IMAGE])
    )
    tokens, _ = processor._apply_prompt_updates([1, VIDEO, 2, START, IMAGE, END], {"image": [[image]]})
    assert tokens == [1, VIDEO, 2, START, IMAGE, IMAGE, END]

    video = ResolvedPromptUpdate(
        "video", 0, UpdateMode.REPLACE, [START, VIDEO, END],
        PromptUpdateDetails.from_seq([3, START, VIDEO, VIDEO, END]),
    )
    for prompt in ([1, VIDEO, 2], [1, START, VIDEO, END, 2]):
        tokens, _ = processor._apply_prompt_updates(prompt, {"video": [[video]]})
        assert tokens == [1, 3, START, VIDEO, VIDEO, END, 2]


@pytest.mark.parametrize(
    "module_name, info_name, model_type",
    [
        ("qwen3_vl", "Qwen3VLProcessingInfo", "qwen3_vl"),
        ("qwen3_vl_moe", "Qwen3VLMoeProcessingInfo", "qwen3_vl_moe"),
        ("qwen3_5", "Qwen3_5ProcessingInfo", "qwen3_5"),
        ("qwen3_5", "Qwen3_5MoeProcessingInfo", "qwen3_5_moe"),
        ("cosmos3", "Cosmos3ProcessingInfo", "cosmos3_omni"),
        ("qwen3_vl", "Qwen3VLProcessingInfo", "qwen4_exp"),
    ],
)
def test_real_vllm_info_types_select_the_qwen_fix(real_vllm, module_name, info_name, model_type):
    module = importlib.import_module(f"vllm.model_executor.models.{module_name}")
    info = _real_info(getattr(module, info_name), _hf_processor(), model_type)
    fix.ensure_qwen_vl_video_wrapper_fix()
    assert getattr(type(info.get_hf_processor()), "_arctic_replaces_video_wrapper", False)
    assert _real_updates(real_vllm.qwen3_vl.Qwen3VLMultiModalProcessor, info)["video"].target == [START, VIDEO, END]


@pytest.mark.parametrize("model_type", ["cosmos3_edge", "lfm3_vl"])
def test_other_vllm_families_do_not_use_the_qwen_fix(real_vllm, model_type):
    info = _real_info(real_vllm.qwen3_vl.Qwen3VLProcessingInfo, _hf_processor(), model_type)
    fix.ensure_qwen_vl_video_wrapper_fix()
    assert not getattr(type(info.get_hf_processor()), "_arctic_replaces_video_wrapper", False)
    assert _real_updates(real_vllm.qwen3_vl.Qwen3VLMultiModalProcessor, info)["video"].target == [VIDEO]


def test_real_qwen38_processing_info_when_available(real_vllm):
    module = pytest.importorskip("vllm.models.qwen4_exp.nvidia.model")
    info = _real_info(module.Qwen4ExpProcessingInfo, _hf_processor(), "qwen4_exp")
    fix.ensure_qwen_vl_video_wrapper_fix()
    assert getattr(type(info.get_hf_processor()), "_arctic_replaces_video_wrapper", False)
    assert _real_updates(real_vllm.qwen3_vl.Qwen3VLMultiModalProcessor, info)["video"].target == [START, VIDEO, END]


@pytest.mark.parametrize(
    "module_name, info_name, processor_name, model_type",
    [
        ("cosmos3_edge", "Cosmos3EdgeProcessingInfo", "Cosmos3EdgeMultiModalProcessor", "cosmos3_edge"),
        ("lfm3_vl", "Lfm3VlProcessingInfo", "Qwen3VLMultiModalProcessor", "lfm3_vl"),
    ],
)
def test_real_other_vllm_families_keep_their_video_targets(
    real_vllm, module_name, info_name, processor_name, model_type
):
    module = importlib.import_module(f"vllm.model_executor.models.{module_name}")
    info = _real_info(getattr(module, info_name), _hf_processor(), model_type)
    processor_cls = getattr(module, processor_name)
    before = _real_updates(processor_cls, info)["video"].target
    fix.ensure_qwen_vl_video_wrapper_fix()
    assert _real_updates(processor_cls, info)["video"].target == before
    assert not getattr(type(info.get_hf_processor()), "_arctic_replaces_video_wrapper", False)


def _import_raising(errors):
    """A stand-in for importlib.import_module: raises errors[name] for a module named there, else a bare module."""

    def import_module(name):
        if name in errors:
            raise errors[name]
        return SimpleNamespace()

    return import_module


def test_only_a_missing_cosmos3_module_means_not_served(monkeypatch):
    missing = ModuleNotFoundError(f"No module named '{fix._COSMOS3_MODULE}'", name=fix._COSMOS3_MODULE)
    monkeypatch.setattr(fix.importlib, "import_module", _import_raising({fix._COSMOS3_MODULE: missing}))

    with pytest.raises(fix.Cosmos3NotServed):
        fix._cosmos3_processing_info()


@pytest.mark.parametrize(
    "error",
    [
        # A module the Cosmos3 module imports is missing: vLLM's Cosmos3 is broken, not absent.
        ModuleNotFoundError("No module named 'einops'", name="einops"),
        ImportError("cannot import name 'Qwen3VLProcessingInfo'"),
    ],
)
def test_any_other_import_error_is_raised(monkeypatch, error):
    monkeypatch.setattr(fix.importlib, "import_module", _import_raising({fix._COSMOS3_MODULE: error}))

    with pytest.raises(ImportError) as raised:
        fix._cosmos3_processing_info()
    assert raised.value is error
    assert not isinstance(raised.value, fix.Cosmos3NotServed)


def test_a_missing_fallback_module_is_skipped_and_a_broken_one_raised(monkeypatch):
    info = type("Cosmos3ProcessingInfo", (), {})
    fallback = fix._COSMOS3_MODULES[1]

    def import_module(name):
        if name == fallback:
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        return SimpleNamespace(Cosmos3ProcessingInfo=info) if name == fix._COSMOS3_MODULES[2] else SimpleNamespace()

    monkeypatch.setattr(fix.importlib, "import_module", import_module)
    assert fix._cosmos3_processing_info() is info

    broken = ModuleNotFoundError("No module named 'einops'", name="einops")
    monkeypatch.setattr(fix.importlib, "import_module", _import_raising({fallback: broken}))
    with pytest.raises(ModuleNotFoundError) as raised:
        fix._cosmos3_processing_info()
    assert raised.value is broken


def test_the_cosmos3_module_without_its_processing_info_is_an_error(monkeypatch):
    monkeypatch.setattr(fix.importlib, "import_module", _import_raising({}))

    with pytest.raises(RuntimeError, match="no Cosmos3ProcessingInfo") as raised:
        fix._cosmos3_processing_info()
    # The error names the model, the vLLM version and the patch it comes from.
    message = str(raised.value)
    assert "Cosmos3 video-prompt wrapper patch" in message
    assert f"vLLM {fix._vllm_version()} has" in message


def _stand_in_qwen3_vl(monkeypatch):
    class ProcessingInfo:
        def get_hf_processor(self):
            return _Processor()

        def get_hf_config(self):
            return SimpleNamespace(model_type="qwen3_vl")

    class Processor:
        def _get_prompt_updates(self):
            return []

        def _apply_prompt_updates(self, token_ids, mm_prompt_updates):
            return token_ids

    module = SimpleNamespace(
        Qwen3VLMultiModalProcessor=Processor,
        Qwen3VLProcessingInfo=ProcessingInfo,
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_vl", module)
    monkeypatch.setattr(fix, "_PATCHED", False)


def test_ensure_patches_qwen_without_cosmos3_and_raises_other_import_errors(monkeypatch):
    _stand_in_qwen3_vl(monkeypatch)
    monkeypatch.setattr(fix, "_cosmos3_processing_info", lambda: (_ for _ in ()).throw(fix.Cosmos3NotServed("absent")))
    fix.ensure_qwen_vl_video_wrapper_fix()
    assert fix._PATCHED
    assert getattr(type(sys.modules["vllm.model_executor.models.qwen3_vl"].Qwen3VLProcessingInfo().get_hf_processor()),
                   "_arctic_replaces_video_wrapper", False)

    monkeypatch.setattr(fix, "_PATCHED", False)
    broken = ModuleNotFoundError("No module named 'einops'", name="einops")
    monkeypatch.setattr(fix, "_cosmos3_processing_info", lambda: (_ for _ in ()).throw(broken))
    with pytest.raises(ModuleNotFoundError) as raised:
        fix.ensure_qwen_vl_video_wrapper_fix()
    assert raised.value is broken
    assert not fix._PATCHED


def test_real_vllm_wrapper_target_is_kept_when_vllm_already_targets_it(real_vllm, monkeypatch):
    # transformers 5.25+: vLLM 0.35.0 targets the wrapper first and the bare token after it; the patch leaves that be.
    processor_cls = real_vllm.qwen3_vl.Qwen3VLMultiModalProcessor
    if not hasattr(processor_cls, "_expands_only_video_token"):
        pytest.skip("this vLLM has no wrapper target of its own")
    monkeypatch.setattr(processor_cls, "_expands_only_video_token", False)
    fix.ensure_qwen_vl_video_wrapper_fix()
    processor = object.__new__(processor_cls)
    processor.info = _real_info(real_vllm.cosmos3_info, _hf_processor())
    targets = [u.target for u in processor._get_prompt_updates(None, {}, None) if u.modality == "video"]
    assert targets == [[START, VIDEO, END], [VIDEO]]
