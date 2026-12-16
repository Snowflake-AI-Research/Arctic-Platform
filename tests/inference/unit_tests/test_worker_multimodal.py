"""Media prompts: the worker hands vLLM a ``TokensPrompt`` and returns the expanded ids."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import random
import struct
import sys
import types
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


class _StubVllm(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Any ``vllm.*`` import gets a module whose missing attributes are plain classes."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "vllm" or fullname.startswith("vllm."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__path__ = []
        module.__getattr__ = lambda name: (
            _stub_attr(spec.name, name) if not name.startswith("__") else _raise(name)
        )
        return module

    def exec_module(self, module):
        pass


def _raise(name):
    raise AttributeError(name)


def _stub_attr(module_name, name):
    value = type(name, (), {"__init__": lambda self, *a, **k: None})
    setattr(sys.modules[module_name], name, value)
    return value


def _is_vllm(name):
    return name == "vllm" or name.startswith("vllm.")


# The ``video_processor_type`` a test checkpoint's preprocessor config names, what vLLM's
# ``get_video_processor_cls_name(model_config)`` reads for ``model_config.model``
# (vllm/transformers_utils/processor.py v0.33.0, lines 166-205).
_VIDEO_PROCESSOR_TYPES = {
    "qwen3-vl": "Qwen3VLVideoProcessor",
    "qwen2.5-vl": "Qwen2VLVideoProcessor",
    "muse-spark": "MuseGlimmerVideoProcessor",
}
# The loaders vLLM 0.33.0 registers for those processors (vllm/multimodal/video.py lines 362-365, 602-605).
_VIDEO_LOADERS = {
    "Qwen3VLVideoProcessor": "qwen3_vl",
    "Qwen2VLVideoProcessor": "qwen2_vl",
    "MuseSparkVideoProcessor": "muse_spark",
}


@contextlib.contextmanager
def _vllm_stand_in():
    """Swap every ``vllm`` / ``vllm.*`` module for the stand-in, then put back exactly what was there.

    The streaming tests leave their own partial ``vllm`` in ``sys.modules``; it is hidden while
    the stand-in is in place and restored after, whichever file runs first.
    """
    saved = {name: module for name, module in sys.modules.items() if _is_vllm(name)}
    for name in saved:
        del sys.modules[name]
    finder = _StubVllm()
    sys.meta_path.insert(0, finder)
    try:
        vllm = importlib.import_module("vllm")
        # The real ones: TokensPrompt is a TypedDict, so a dict; SamplingParams keeps its kwargs.
        vllm.SamplingParams = lambda **kwargs: SimpleNamespace(all_stop_token_ids=set(), **kwargs)
        importlib.import_module("vllm.inputs").TokensPrompt = dict
        importlib.import_module("vllm.exceptions").VLLMValidationError = type("VLLMValidationError", (Exception,), {})
        processor = importlib.import_module("vllm.transformers_utils.processor")
        processor.get_video_processor_cls_name = lambda model_config: _VIDEO_PROCESSOR_TYPES.get(model_config.model)
        importlib.import_module("vllm.multimodal.video").get_video_loader_backend_for_processor = _VIDEO_LOADERS.get
        yield vllm
    finally:
        sys.meta_path.remove(finder)
        for name in [name for name in sys.modules if _is_vllm(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


@pytest.fixture(autouse=True)
def _stand_in_vllm():
    with _vllm_stand_in():
        yield


with _vllm_stand_in():
    import arctic_platform.inference

    # The package __init__ applies vLLM patches; import its modules without it.
    if "arctic_platform.inference.server" not in sys.modules:
        server_package = types.ModuleType("arctic_platform.inference.server")
        server_package.__path__ = [str(Path(arctic_platform.inference.__file__).parent / "server")]
        sys.modules["arctic_platform.inference.server"] = server_package
        arctic_platform.inference.server = server_package

    from arctic_platform.inference.server import media_prompts as media_prompts_module
    from arctic_platform.inference.server import streaming
    from arctic_platform.inference.server.media_prompts import MediaDecodeError
    from arctic_platform.inference.server.replica_pool import ReplicaPool
    from arctic_platform.inference.server.scheduler import Scheduler, _compute_prefix_hash
    from arctic_platform.inference.server.worker import InferenceWorker, WorkerLifecycleState

WorkerClass = InferenceWorker

START, END = 10, 11
IMAGE_PAD = 151655
IMAGE = object()
EXPANDED = [1, 2, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 3]


def _model_config(media_io_kwargs=None, model="qwen-vl", limits=None):
    """A ModelConfig with a MultiModalConfig; the default *model* names no video processor. *limits* are the
    engine's per-prompt item limits by modality, vLLM's 999 for one it does not name."""
    mm_config = SimpleNamespace(
        media_io_kwargs=media_io_kwargs or {},
        get_limit_per_prompt=lambda modality: (limits or {}).get(modality, 999),
    )
    return SimpleNamespace(model=model, max_model_len=4096, multimodal_config=mm_config)


def _new_worker(parser=None):
    worker = WorkerClass.__new__(WorkerClass)
    worker._active_lora_int_id = None
    worker._active_lora_name = None
    worker._active_lora_is_3d = False
    worker._grammar_stop_token_ids = ()
    worker._stream_cleanup_failed = False
    worker._engine_streams = {}
    worker.state = WorkerLifecycleState.READY
    worker._router_replay_tx = None
    worker._replica_label = None
    worker._reasoning_parser = parser
    worker._return_reasoning_content = False
    worker._chat_only_reasoner = False
    worker.llm = SimpleNamespace(
        get_tokenizer=lambda: object(), model_config=_model_config(), renderer=_FakeRenderer()
    )
    return worker


def _think_parser():
    return SimpleNamespace(start_token_id=START, end_token_id=END, is_reasoning_end=lambda ids: END in ids)


class _FakeRenderer:
    """vLLM's renderer as far as its processor's ``info.validate_num_items``: at most ``limits[modality]`` items."""

    def __init__(self):
        self.limits = {}
        self.checked = []

    def get_mm_processor(self):
        return SimpleNamespace(info=SimpleNamespace(validate_num_items=self._validate_num_items))

    def _validate_num_items(self, modality, num_items):
        self.checked.append((modality, num_items))
        limit = self.limits.get(modality, num_items)
        if num_items > limit:
            # vllm/multimodal/processing/context.py (v0.33.0) lines 620-626.
            error = importlib.import_module("vllm.exceptions").VLLMValidationError
            raise error(f"At most {limit} {modality}(s) may be provided in one prompt.")


class _FakeEngine:
    """Records what vLLM gets and expands the one image placeholder to four tokens."""

    def __init__(self):
        self.calls = []
        self.renderer = _FakeRenderer()

    def get_tokenizer(self):
        return object()

    model_config = _model_config()

    async def generate(self, prompt, params, **kwargs):
        self.calls.append((prompt, params, kwargs))
        ids = prompt["prompt_token_ids"] if isinstance(prompt, dict) else [0]
        if isinstance(prompt, dict) and "multi_modal_data" in prompt:
            ids = [t for i in ids for t in ([IMAGE_PAD] * 4 if i == IMAGE_PAD else [i])]
        choice = SimpleNamespace(index=0, text="ok", token_ids=[7], finish_reason="stop", logprobs=None)
        yield SimpleNamespace(outputs=[choice], prompt_token_ids=ids, num_cached_tokens=0, prompt_logprobs=None)


def _generate(worker, prompt, params=None, model_config=None):
    worker.llm = _FakeEngine()
    if model_config is not None:
        worker.llm.model_config = model_config
    result = asyncio.run(worker.generate(prompt, dict(params or {"max_tokens": 1})))
    return result, worker.llm.calls


def _media_prompt(**extra):
    return {"prompt_token_ids": [1, 2, IMAGE_PAD, 3], "multi_modal_data": {"image": IMAGE}, **extra}


def test_stand_in_hides_and_restores_another_tests_vllm():
    # What tests/inference/streaming leaves behind: a bare ``vllm`` package with no SamplingParams.
    outer = {name: module for name, module in sys.modules.items() if _is_vllm(name)}
    planted = {name: types.ModuleType(name) for name in ("vllm", "vllm.exceptions")}
    meta_path = list(sys.meta_path)
    for name in outer:
        del sys.modules[name]
    sys.modules.update(planted)
    try:
        with _vllm_stand_in() as vllm:
            assert sys.modules["vllm"] is vllm and vllm is not planted["vllm"]
            assert sys.modules["vllm.exceptions"] is not planted["vllm.exceptions"]
            assert importlib.import_module("vllm.inputs").TokensPrompt is dict
        assert {name: module for name, module in sys.modules.items() if _is_vllm(name)} == planted
        assert sys.meta_path == meta_path
    finally:
        for name in planted:
            sys.modules.pop(name, None)
        sys.modules.update(outer)


def test_media_prompt_reaches_vllm_as_tokens_prompt():
    kwargs = {"max_pixels": 1024}
    prompt = _media_prompt(mm_processor_kwargs=kwargs, multi_modal_uuids={"image": ["img-0"]})
    result, calls = _generate(_new_worker(), prompt)
    (sent, _params, _kwargs), = calls
    assert sent == prompt
    assert sent["multi_modal_data"]["image"] is IMAGE
    assert sent["mm_processor_kwargs"] is kwargs
    assert result["prompt_token_ids"] == EXPANDED
    assert result["prompt_len"] == len(EXPANDED)
    assert result["token_ids"] == [7]
    # The expanded ids are all a media result adds to a token-id prompt's.
    text_result, _calls = _generate(_new_worker(), [1, 2, IMAGE_PAD, 3])
    assert result.keys() == text_result.keys() | {"prompt_token_ids"}


def test_media_prompt_drops_none_keys():
    _result, calls = _generate(_new_worker(), _media_prompt(mm_processor_kwargs=None, multi_modal_uuids=None))
    assert set(calls[0][0]) == {"prompt_token_ids", "multi_modal_data"}


class _NoPromptIdsEngine(_FakeEngine):
    """An engine whose output carries no prompt ids (``RequestOutput.prompt_token_ids`` is Optional)."""

    def __init__(self, prompt_token_ids):
        super().__init__()
        self._prompt_token_ids = prompt_token_ids

    async def generate(self, prompt, params, **kwargs):
        async for output in super().generate(prompt, params, **kwargs):
            output.prompt_token_ids = self._prompt_token_ids
            yield output


@pytest.mark.parametrize("prompt_token_ids", [None, []])
def test_media_result_without_expanded_ids_raises(prompt_token_ids):
    worker = _new_worker()
    worker.llm = _NoPromptIdsEngine(prompt_token_ids)
    with pytest.raises(RuntimeError, match="no prompt_token_ids for media request"):
        asyncio.run(worker.generate(_media_prompt(), {"max_tokens": 1}))
    assert len(worker.llm.calls) == 1


def test_media_prompt_needs_multimodal_model():
    async def fail_generate_once(*_args, **_kwargs):
        raise AssertionError("must not reach vLLM")

    worker = _new_worker()
    worker._generate_once = fail_generate_once
    worker.llm.model_config.multimodal_config = None
    with pytest.raises(ValueError, match="multi_modal_data"):
        asyncio.run(worker.generate(_media_prompt(), {"max_tokens": 1}))


@pytest.mark.parametrize(
    "prompt",
    [
        {"prompt_token_ids": [1, 2], "multi_modal_data": {}},
        {"prompt_token_ids": [], "multi_modal_data": {"image": IMAGE}},
        {"prompt_token_ids": [1, "2"], "multi_modal_data": {"image": IMAGE}},
        {"prompt": "text", "multi_modal_data": {"image": IMAGE}},
        {"prompt_token_ids": [1], "multi_modal_data": {"image": IMAGE}, "mm_processor_kwargs": [1]},
        {"prompt_token_ids": [1], "multi_modal_data": {"image": IMAGE}, "extra": 1},
    ],
)
def test_bad_media_prompts_never_reach_vllm(prompt):
    async def fail_generate_once(*_args, **_kwargs):
        raise AssertionError("must not reach vLLM")

    worker = _new_worker()
    worker._generate_once = fail_generate_once
    with pytest.raises(ValueError):
        asyncio.run(worker.generate(prompt, {"max_tokens": 1}))


def test_long_media_prompt_reaches_vllm_and_one_over_the_media_bound_does_not():
    from arctic_platform.inference.server.media_prompts import (
        MAX_MEDIA_PROMPT_TOKENS,
        MAX_PROMPT_TOKENS,
        valid_token_ids,
        validate_media_prompt,
    )

    # A long agent context (370k ids) with one image is a valid media prompt; one id past the cap is refused.
    long_ids = [1] * 370_000 + [IMAGE_PAD, 2]
    _result, calls = _generate(_new_worker(), _media_prompt(prompt_token_ids=long_ids))
    assert len(calls[0][0]["prompt_token_ids"]) == len(long_ids)

    async def fail_generate_once(*_args, **_kwargs):
        raise AssertionError("must not reach vLLM")

    worker = _new_worker()
    worker._generate_once = fail_generate_once
    over = {"prompt_token_ids": [1] * MAX_MEDIA_PROMPT_TOKENS + [IMAGE_PAD], "multi_modal_data": {"image": IMAGE}}
    with pytest.raises(ValueError, match="prompt_token_ids"):
        asyncio.run(worker.generate(over, {"max_tokens": 1}))
    # Exactly the bound is accepted.
    validate_media_prompt({"prompt_token_ids": [1] * MAX_MEDIA_PROMPT_TOKENS, "multi_modal_data": {"image": IMAGE}})
    # Token-id prompts elsewhere (the streaming path) keep the 131,072 bound.
    assert valid_token_ids([1] * MAX_PROMPT_TOKENS)
    assert not valid_token_ids([1] * (MAX_PROMPT_TOKENS + 1))


@pytest.mark.parametrize("enable_thinking", [None, False, True])
@pytest.mark.parametrize(
    "token_ids",
    [[1, IMAGE_PAD, 2], [1, START, IMAGE_PAD, 2], [START, 1, END, IMAGE_PAD], [IMAGE_PAD]],
)
def test_media_prefill_think_matches_token_list(token_ids, enable_thinking):
    worker = _new_worker(_think_parser())
    expected_ids, expected_fallback, expected_ended = worker._prefill_think_for_generation(
        list(token_ids), enable_thinking=enable_thinking
    )
    prompt = {"prompt_token_ids": list(token_ids), "multi_modal_data": {"image": IMAGE}}
    got, fallback, ended = worker._prefill_think_for_generation(prompt, enable_thinking=enable_thinking)
    assert got == {**prompt, "prompt_token_ids": expected_ids}
    assert got["multi_modal_data"]["image"] is IMAGE
    assert (fallback, ended) == (expected_fallback, expected_ended)
    assert prompt["prompt_token_ids"] == token_ids


def test_media_prompt_with_thinking_gets_think_token_not_text():
    prompt = _media_prompt()
    _result, calls = _generate(_new_worker(_think_parser()), prompt, {"max_tokens": 1, "enable_thinking": True})
    sent = calls[0][0]
    assert sent["prompt_token_ids"] == [1, 2, IMAGE_PAD, 3, START]
    assert calls[0][2]["reasoning_ended"] is False


@pytest.mark.parametrize("prompt", ["hello", [1, 2, 3]])
def test_text_only_results_are_unchanged(prompt):
    result, calls = _generate(_new_worker(), prompt)
    assert "prompt_token_ids" not in result
    assert calls[0][0] == ({"prompt_token_ids": prompt} if isinstance(prompt, list) else prompt)


class _RecordingScheduler:
    def __init__(self):
        self.submitted = []

    def submit(self, prompt, params, routing_key=None, strict=False):
        self.submitted.append((prompt, params, routing_key))
        return object()


def _pool():
    pool = ReplicaPool.__new__(ReplicaPool)
    pool._scheduler = _RecordingScheduler()
    pool._sleeping = False
    return pool


def test_pool_takes_one_media_prompt_as_one_request():
    pool = _pool()
    prompt = _media_prompt()
    assert len(pool.submit_generate_futures(prompt, {"max_tokens": 1})) == 1
    (sent, params, key), = pool._scheduler.submitted
    assert sent is prompt and params == {"max_tokens": 1}
    # Unkeyed, like a text prompt: the scheduler keys it by its token ids only
    # under prefix routing, and an explicit key would also make it sticky.
    assert key is None


def test_pool_takes_media_prompts_as_batch_members():
    pool = _pool()
    prompts = [_media_prompt(), [1, 2, 3], _media_prompt(prompt_token_ids=[4, IMAGE_PAD])]
    assert len(pool.submit_generate_futures(prompts, routing_key=[None, None, "turns-1"])) == 3
    sent = pool._scheduler.submitted
    assert [s[0] for s in sent] == prompts
    assert sent[1][2] is None and sent[2][2] == "turns-1"


def test_media_prefix_hash_follows_token_ids():
    a = _compute_prefix_hash(_media_prompt())
    assert a == _compute_prefix_hash(_media_prompt(multi_modal_data={"image": object()}))
    assert a != _compute_prefix_hash(_media_prompt(prompt_token_ids=[9, IMAGE_PAD]))
    assert a == _compute_prefix_hash(_media_prompt()["prompt_token_ids"])


def test_media_prompts_spread_under_prefix_routing():
    scheduler = Scheduler([MagicMock() for _ in range(4)], 64, prefix_routing=True)
    keys = {scheduler._request(_media_prompt(prompt_token_ids=[i, IMAGE_PAD]), {}, None, None, False).key
            for i in range(16)}
    assert len(keys) == 16
    request = scheduler._request(_media_prompt(), {}, None, None, False)
    assert not request.sticky


def test_stream_refuses_media_prompt():
    with pytest.raises(ValueError, match="media prompts go through generate"):
        streaming.validate_request(_media_prompt(), {"max_tokens": 4})
    with pytest.raises(ValueError):
        streaming.validate_request({"prompt_token_ids": [1]}, {"max_tokens": 4})
    assert streaming.validate_request([1, 2], {"max_tokens": 4})[0] == [1, 2]


_NOT_MEDIA_DICTS = [{"prompt_token_ids": [1, 2]}, {"prompt": "text"}, {}]


@pytest.mark.parametrize("prompt", _NOT_MEDIA_DICTS)
def test_dict_without_multimodal_data_is_not_a_media_prompt(prompt):
    from arctic_platform.inference.server import media_prompts

    assert not media_prompts.is_media_prompt(prompt)
    assert media_prompts.is_media_prompt({**prompt, "multi_modal_data": {}})


@pytest.mark.parametrize("prompt", _NOT_MEDIA_DICTS)
def test_worker_refuses_dict_without_multimodal_data_as_before(prompt):
    async def fail_generate_once(*_args, **_kwargs):
        raise AssertionError("must not reach vLLM")

    worker = _new_worker()
    worker._generate_once = fail_generate_once
    with pytest.raises(TypeError, match="^Expected a text prompt, a token-id list, .* got dict$") as error:
        asyncio.run(worker.generate(prompt, {"max_tokens": 1}))
    assert "multi_modal_data" not in str(error.value)


@pytest.mark.parametrize("prompt", _NOT_MEDIA_DICTS)
def test_stream_refuses_dict_without_multimodal_data_as_before(prompt):
    with pytest.raises(ValueError, match="^Expected one prepared text prompt, token-ID list or ChatPrompt$") as error:
        streaming.validate_request(prompt, {"max_tokens": 4})
    assert "multi_modal_data" not in str(error.value)
    from dataclasses import asdict

    worker = _new_worker()
    with pytest.raises(ValueError, match="^Expected one prepared text prompt, token-ID list or ChatPrompt$"):
        worker.start_stream("not-media", prompt, {"max_tokens": 1}, 20, asdict(streaming.StreamLimits()))
    assert worker._engine_streams == {}


@pytest.mark.parametrize("prompt", _NOT_MEDIA_DICTS)
def test_think_prefill_does_not_read_token_ids_of_dict_without_multimodal_data(prompt):
    worker = _new_worker(_think_parser())
    assert worker._prefill_think_for_generation(prompt, enable_thinking=None) == (prompt, [], None)


@pytest.mark.parametrize("prompt", _NOT_MEDIA_DICTS)
def test_pool_hands_dict_without_multimodal_data_to_the_worker_whole(prompt):
    pool = _pool()
    assert len(pool.submit_generate_futures(prompt, {"max_tokens": 1})) == 1
    assert len(pool.submit_generate_futures([prompt, [1, 2]], routing_key=[None, "k"])) == 2
    (one, _, one_key), (member, _, member_key), (_, _, list_key) = pool._scheduler.submitted
    assert one is prompt and member is prompt
    assert one_key is None and member_key is None and list_key == "k"
    with pytest.raises(TypeError, match="^Expected a text prompt, a token-id list, .* got dict$"):
        asyncio.run(_new_worker().generate(one, {"max_tokens": 1}))


def test_media_prompt_takes_token_tensor_ids():
    import torch

    prompt = _media_prompt(prompt_token_ids=torch.tensor([1, 2, IMAGE_PAD, 3], dtype=torch.int32))
    result, calls = _generate(_new_worker(), prompt)
    sent = calls[0][0]["prompt_token_ids"]
    assert sent == [1, 2, IMAGE_PAD, 3] and all(type(t) is int for t in sent)
    assert result["prompt_token_ids"] == EXPANDED
    assert _compute_prefix_hash(prompt) == _compute_prefix_hash(_media_prompt())
    with pytest.raises((TypeError, ValueError)):
        _generate(_new_worker(), _media_prompt(prompt_token_ids=torch.tensor([1.0, 2.0])))


class _StreamEngine(_FakeEngine):
    async def abort(self, request_id):
        pass

    def get_num_unfinished_requests(self):
        return 0


def test_stream_refuses_media_prompt_before_the_engine():
    from dataclasses import asdict

    worker = _new_worker()
    worker.llm = _StreamEngine()
    with pytest.raises(ValueError, match="media prompts go through generate"):
        worker.start_stream("media", _media_prompt(), {"max_tokens": 1}, 20, asdict(streaming.StreamLimits()))
    assert worker.llm.calls == []
    assert worker._engine_streams == {}


# --- raw encoded bytes: decoded in the worker with vLLM's loaders ---


def _png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


# Real minimal headers: PNG's signature and a 1x1 IHDR chunk, a JPEG SOI and JFIF APP0
# segment, and an MP4 ``ftyp`` box. A tag after the header tells test items apart.
PNG = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
JPEG = b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"


def _ftyp(major, *compatible):
    body = major + struct.pack(">I", 0x200) + b"".join(compatible)
    return struct.pack(">I", 8 + len(body)) + b"ftyp" + body


MP4 = _ftyp(b"isom", b"isom", b"iso2", b"avc1", b"mp41")


def _image(tag):
    return PNG + tag


def _video(tag):
    return MP4 + tag


_MEDIA = {"image": _image, "video": _video}


class _Decoded:
    """Stands in for ``MediaWithBytes``: the decoded media with the original bytes."""

    def __init__(self, kind, media, original_bytes):
        self.kind, self.media, self.original_bytes = kind, media, original_bytes


class _Cv2Error(Exception):
    """``cv2.error``: OpenCV's exception class has this lowercase name."""


_Cv2Error.__name__ = _Cv2Error.__qualname__ = "error"


class InvalidDataError(ValueError):
    """``av.error.InvalidDataError``, a ``ValueError`` (PyAV's ``FFmpegError`` base aside)."""


def _decoder_failures():
    """What vLLM's loaders let through, by modality: real Pillow classes, OpenCV's and PyAV's by name."""
    from PIL import Image, UnidentifiedImageError

    return {
        "image": [
            UnidentifiedImageError,
            Image.DecompressionBombError,
            OSError,  # Pillow's "image file is truncated"
            SyntaxError,  # Pillow's "broken PNG file"
            ValueError,
        ],
        "video": [_Cv2Error, InvalidDataError, OSError, ValueError],
    }


_DECODE_FAILURES = [(modality, cls) for modality, classes in _decoder_failures().items() for cls in classes]


def _failing_bytes(modality, cls):
    """Bytes the stand-in loaders fail on with *cls*; the decoder's message echoes them."""
    return _MEDIA[modality](b"secret-input-%d" % _DECODE_FAILURES.index((modality, cls)))


class _Built(list):
    """The loaders built, in order; ``loaded`` is each ``load_bytes`` call's (modality, bytes).

    ``budgets`` are the decoded-byte budgets made, in order; each refuses past ``decode_limit`` bytes.
    """

    def __init__(self):
        super().__init__()
        self.loaded = []
        self.budgets = []
        self.decode_limit = 715827880  # VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES's default


_VIDEO_LIBRARIES = ("cv2", "torchcodec", "PyNvVideoCodec")


def _video_libraries(monkeypatch, *present, backend=None):
    """Make ``find_spec`` find only the *present* video libraries; set or clear the env var backend."""
    real = importlib.util.find_spec
    looked_up = []

    def find_spec(name, package=None):
        if name in _VIDEO_LIBRARIES:
            looked_up.append(name)
            return importlib.machinery.ModuleSpec(name, None) if name in present else None
        return real(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    # The libraries found here also decode: media_modalities' decode probe passes.
    from arctic_platform.inference.server import media_prompts

    monkeypatch.setattr(media_prompts, "_video_probe_failure", lambda _media_io_kwargs: None)
    if backend is None:
        monkeypatch.delenv("VLLM_VIDEO_LOADER_BACKEND", raising=False)
    else:
        monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", backend)
    return looked_up


@pytest.fixture
def fake_loaders(monkeypatch):
    # The default video backend's library is there, whether or not OpenCV is installed.
    _video_libraries(monkeypatch, "cv2")
    built = _Built()
    failures = {_failing_bytes(modality, cls): cls for modality, cls in _DECODE_FAILURES}
    loaded = built.loaded

    def load(kind, data, budget):
        loaded.append((kind, data))
        if data in failures:
            raise failures[data](f"cannot decode {data!r}")
        # vLLM's loaders charge the decoded size; here the decoded size is the encoded one.
        if budget is not None:
            budget.charge(len(data))
        return _Decoded(kind, f"pil:{data!r}" if kind == "image" else "frames", data)

    class MediaDecodedBudget:
        def __init__(self):
            self.used = 0
            built.budgets.append(self)

        def charge(self, decoded_bytes):
            self.used += decoded_bytes
            if self.used > built.decode_limit:
                raise ValueError("Request decoded media exceeds VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES")

    class ImageMediaIO:
        def __init__(self, image_mode="RGB", *, decoded_budget=None, **kwargs):
            self.kwargs = {"image_mode": image_mode, **kwargs}
            self.decoded_budget = decoded_budget
            built.append(("image", self.kwargs))

        @classmethod
        def merge_kwargs(cls, default, runtime):
            return {**(default or {}), **(runtime or {})}

        def load_bytes(self, data):
            return load("image", data, self.decoded_budget)

    class VideoMediaIO:
        def __init__(self, image_io, num_frames=32, **kwargs):
            self.image_io = image_io
            built.append(("video", {"num_frames": num_frames, **kwargs}))

        @classmethod
        def merge_kwargs(cls, default, runtime):
            return {**(default or {}), **(runtime or {})}

        def load_bytes(self, data):
            return load("video", data, getattr(self.image_io, "decoded_budget", None))

    for name, attr, cls in (
        ("image", "ImageMediaIO", ImageMediaIO),
        ("video", "VideoMediaIO", VideoMediaIO),
        ("base", "MediaDecodedBudget", MediaDecodedBudget),
    ):
        module = types.ModuleType(f"vllm.multimodal.media.{name}")
        setattr(module, attr, cls)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return built


def test_streaming_takes_is_media_prompt_from_media_prompts():
    from arctic_platform.inference.server import media_prompts

    assert streaming.is_media_prompt is media_prompts.is_media_prompt


def test_image_bytes_are_decoded_and_keep_their_bytes(fake_loaders):
    prompt = _media_prompt(multi_modal_data={"image": [_image(b"one"), JPEG], "video": [_video(b"vid")]})
    _result, calls = _generate(_new_worker(), prompt)
    (sent, _params, _kwargs), = calls
    images = sent["multi_modal_data"]["image"]
    assert [(i.kind, i.original_bytes) for i in images] == [("image", _image(b"one")), ("image", JPEG)]
    assert sent["multi_modal_data"]["video"][0].original_bytes == _video(b"vid")
    assert prompt["multi_modal_data"]["image"] == [_image(b"one"), JPEG]


def test_single_encoded_video_reaches_vllm_as_one_item(fake_loaders):
    prompt = _media_prompt(multi_modal_data={"video": MP4})
    _result, calls = _generate(_new_worker(), prompt)
    (sent, _params, _kwargs), = calls
    [video] = sent["multi_modal_data"]["video"]
    assert video.original_bytes == MP4
    assert prompt["multi_modal_data"]["video"] == MP4


def test_decode_uses_engine_media_io_kwargs(fake_loaders):
    config = _model_config(media_io_kwargs={"image": {"image_mode": "L"}, "video": {"num_frames": 8}})
    _generate(_new_worker(), _media_prompt(multi_modal_data={"image": [PNG], "video": [MP4]}), model_config=config)
    assert ("image", {"image_mode": "L"}) in fake_loaders
    assert ("video", {"num_frames": 8}) in fake_loaders


@pytest.mark.parametrize(
    "model, loader", [("qwen3-vl", "qwen3_vl"), ("qwen2.5-vl", "qwen2_vl")], ids=["qwen3-vl", "qwen2.5-vl"]
)
@pytest.mark.parametrize("engine_video", [{}, {"num_frames": 8, "backend": "pynvvideocodec"}])
def test_video_is_decoded_with_the_loader_vllm_registers_for_the_models_video_processor(
    fake_loaders, monkeypatch, model, loader, engine_video
):
    # vllm/multimodal/media/connector.py (v0.33.0) lines 581-585: with no video_backend set, the
    # loader registered for the checkpoint's video processor, not VLLM_VIDEO_LOADER_BACKEND's opencv.
    _video_libraries(monkeypatch, "cv2", "PyNvVideoCodec", backend="opencv")
    config = _model_config(media_io_kwargs={"video": engine_video}, model=model)
    _generate(_new_worker(), _media_prompt(multi_modal_data={"video": [MP4]}), model_config=config)
    assert fake_loaders[1:] == [("video", {"num_frames": 32, **engine_video, "video_backend": loader})]
    assert config.multimodal_config.media_io_kwargs == {"video": engine_video}


@pytest.mark.parametrize("set_loader", ["opencv", "pynvvideocodec", "qwen2_vl"])
def test_a_set_video_backend_wins_over_the_models_loader(fake_loaders, monkeypatch, set_loader):
    _video_libraries(monkeypatch, "cv2", "PyNvVideoCodec")
    config = _model_config(media_io_kwargs={"video": {"video_backend": set_loader}}, model="qwen3-vl")
    _generate(_new_worker(), _media_prompt(multi_modal_data={"video": [MP4]}), model_config=config)
    assert fake_loaders[1:] == [("video", {"num_frames": 32, "video_backend": set_loader})]


def test_already_decoded_items_pass_through(fake_loaders):
    _result, calls = _generate(_new_worker(), _media_prompt())
    assert calls[0][0]["multi_modal_data"]["image"] is IMAGE
    assert fake_loaders == []


def _assert_decode_error(error, modality, index, cls):
    assert type(error) is MediaDecodeError and isinstance(error, ValueError)
    assert str(error) == f"could not decode {modality} {index} ({cls.__name__})"
    assert error.args == (str(error),)
    assert "secret" not in repr(error)
    # Not chained: neither the cause nor the context holds the decoder's exception or its message.
    assert error.__cause__ is None and error.__context__ is None and error.__suppress_context__


def test_decoder_failure_classes_have_their_real_names():
    names = {modality: [cls.__name__ for cls in classes] for modality, classes in _decoder_failures().items()}
    assert names == {
        "image": ["UnidentifiedImageError", "DecompressionBombError", "OSError", "SyntaxError", "ValueError"],
        "video": ["error", "InvalidDataError", "OSError", "ValueError"],
    }


@pytest.fixture
def known_library_errors(monkeypatch):
    """OpenCV is not installed here: make the stand-in cv2.error the class media_prompts knows."""
    from arctic_platform.inference.server import media_prompts

    from PIL import Image

    monkeypatch.setattr(media_prompts, "_library_decode_errors", lambda: (Image.DecompressionBombError, _Cv2Error))


@pytest.mark.parametrize("modality, cls", _DECODE_FAILURES, ids=lambda v: getattr(v, "__name__", v))
def test_generate_raises_media_decode_error_for_each_decoder_failure(fake_loaders, known_library_errors, modality, cls):
    worker = _new_worker()
    worker.llm = _FakeEngine()
    good = _MEDIA[modality]
    items = [good(b"good-0"), _failing_bytes(modality, cls), good(b"good-2")]
    prompt = _media_prompt(multi_modal_data={modality: items})
    with pytest.raises(MediaDecodeError) as caught:
        asyncio.run(worker.generate(prompt, {"max_tokens": 1}))
    _assert_decode_error(caught.value, modality, 1, cls)
    # The item after the bad one is never decoded, and vLLM gets nothing.
    assert fake_loaders.loaded == [(modality, good(b"good-0")), (modality, _failing_bytes(modality, cls))]
    assert worker.llm.calls == []


def test_a_bad_item_not_in_a_list_is_index_zero(fake_loaders, known_library_errors):
    prompt = _media_prompt(multi_modal_data={"image": [_image(b"good-0")], "video": _failing_bytes("video", _Cv2Error)})
    with pytest.raises(MediaDecodeError) as caught:
        _generate(_new_worker(), prompt)
    _assert_decode_error(caught.value, "video", 0, _Cv2Error)


@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview])
def test_bad_item_index_counts_within_its_modality(fake_loaders, wrap):
    from PIL import Image

    bad = _failing_bytes("image", Image.DecompressionBombError)
    prompt = _media_prompt(
        multi_modal_data={"video": [wrap(_video(b"clip"))], "image": [IMAGE, wrap(_image(b"good-1")), wrap(bad)]}
    )
    with pytest.raises(MediaDecodeError) as caught:
        _generate(_new_worker(), prompt)
    _assert_decode_error(caught.value, "image", 2, Image.DecompressionBombError)
    assert fake_loaders.loaded == [("video", _video(b"clip")), ("image", _image(b"good-1")), ("image", bad)]


def test_media_decode_error_is_exported():
    from arctic_platform.inference.server import media_prompts

    assert "MediaDecodeError" in media_prompts.__all__
    assert issubclass(media_prompts.MediaDecodeError, ValueError)


def test_video_without_a_decoder_is_refused(monkeypatch):
    # OpenCV is there but vLLM's video loader cannot be built.
    _video_libraries(monkeypatch, "cv2")

    def broken(name):
        module = types.ModuleType(f"vllm.multimodal.media.{name}")

        def missing(*args, **kwargs):
            raise ModuleNotFoundError("No module named 'cv2'")

        setattr(module, f"{name.capitalize()}MediaIO", type(
            f"{name}Io", (), {"merge_kwargs": classmethod(lambda cls, d, r: {}), "__init__": missing}
        ))
        monkeypatch.setitem(sys.modules, module.__name__, module)

    broken("image")
    broken("video")
    worker = _new_worker()
    worker.llm = _FakeEngine()
    with pytest.raises(ValueError, match="Cannot decode video") as caught:
        asyncio.run(worker.generate(_media_prompt(multi_modal_data={"video": [MP4]}), {"max_tokens": 1}))
    # A missing loader is not a bad item: it keeps its type and message.
    assert type(caught.value) is ValueError
    assert str(caught.value) == "Cannot decode video: this worker has no vLLM video decoder (No module named 'cv2')"
    assert worker.llm.calls == []


@pytest.mark.parametrize(
    "present, decodable", [(("cv2",), True), ((), False), (("torchcodec", "PyNvVideoCodec"), False)]
)
def test_default_video_backend_is_opencv(monkeypatch, present, decodable):
    from arctic_platform.inference.server import media_prompts

    looked_up = _video_libraries(monkeypatch, *present)
    expected = {"image", "video"} if decodable else {"image"}
    assert media_prompts.decodable_modalities({}) == expected
    assert media_prompts.decodable_modalities() == expected
    assert media_prompts.decodable_modalities({"video": {"num_frames": 8}}) == expected
    assert set(looked_up) == {"cv2"}


_CODECS = [("opencv", "cv2"), ("torchcodec", "torchcodec"), ("pynvvideocodec", "PyNvVideoCodec")]


@pytest.mark.parametrize("loader", [None, "opencv", "qwen3_vl", "qwen2_vl", "opencv_dynamic", "no_such_loader"])
@pytest.mark.parametrize("codec, library", _CODECS)
def test_named_codec_needs_its_library(monkeypatch, loader, codec, library):
    from arctic_platform.inference.server import media_prompts

    kwargs = {"video": {"backend": codec} | ({} if loader is None else {"video_backend": loader})}
    others = [name for name in _VIDEO_LIBRARIES if name != library]
    _video_libraries(monkeypatch, library)
    assert media_prompts.decodable_modalities(kwargs) == {"image", "video"}
    # The other codecs' libraries do not stand in for this one's.
    _video_libraries(monkeypatch, *others)
    assert media_prompts.decodable_modalities(kwargs) == {"image"}


@pytest.mark.parametrize("loader", ["opencv", "qwen3_vl", "glm46v", "molmo2", "no_such_loader"])
def test_a_loader_without_a_codec_decodes_with_opencv(monkeypatch, loader):
    from arctic_platform.inference.server import media_prompts

    looked_up = _video_libraries(monkeypatch, "cv2")
    assert media_prompts.decodable_modalities({"video": {"video_backend": loader}}) == {"image", "video"}
    _video_libraries(monkeypatch, "torchcodec", "PyNvVideoCodec")
    assert media_prompts.decodable_modalities({"video": {"video_backend": loader}}) == {"image"}
    assert set(looked_up) == {"cv2"}


def test_qwen3_vl_loader_with_the_pynvvideocodec_codec_needs_pynvvideocodec(monkeypatch):
    from arctic_platform.inference.server import media_prompts

    kwargs = {"video": {"video_backend": "qwen3_vl", "backend": "pynvvideocodec"}}
    _video_libraries(monkeypatch, "PyNvVideoCodec")
    assert media_prompts.decodable_modalities(kwargs) == {"image", "video"}
    _video_libraries(monkeypatch, "cv2", "torchcodec")
    assert media_prompts.decodable_modalities(kwargs) == {"image"}


@pytest.mark.parametrize("codec", [None, "opencv", "torchcodec", "deepstream", "no_such_codec"])
def test_pynvvideocodec_loader_always_needs_pynvvideocodec(monkeypatch, codec):
    from arctic_platform.inference.server import media_prompts

    kwargs = {"video": {"video_backend": "pynvvideocodec"} | ({} if codec is None else {"backend": codec})}
    looked_up = _video_libraries(monkeypatch, "PyNvVideoCodec")
    assert media_prompts.decodable_modalities(kwargs) == {"image", "video"}
    _video_libraries(monkeypatch, "cv2", "torchcodec")
    assert media_prompts.decodable_modalities(kwargs) == {"image"}
    assert set(looked_up) == {"PyNvVideoCodec"}


@pytest.mark.parametrize("backend", [["opencv"], 1])
def test_a_codec_that_is_not_a_name_is_not_decodable(monkeypatch, backend):
    from arctic_platform.inference.server import media_prompts

    looked_up = _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    assert media_prompts.decodable_modalities({"video": {"backend": backend}}) == {"image"}
    assert looked_up == []


@pytest.mark.parametrize("codec", ["deepstream", "ffmpeg", "OpenCV", ""])
@pytest.mark.parametrize("loader", [None, "opencv", "qwen3_vl"])
def test_deepstream_and_unknown_codecs_are_not_decodable(monkeypatch, codec, loader):
    from arctic_platform.inference.server import media_prompts

    kwargs = {"video": {"backend": codec} | ({} if loader is None else {"video_backend": loader})}
    looked_up = _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    assert media_prompts.decodable_modalities(kwargs) == {"image"}
    assert looked_up == []


@pytest.mark.parametrize("loader", ["opencv", "qwen3_vl", "opencv_dynamic", "no_such_loader"])
@pytest.mark.parametrize("codec, library", [(None, "cv2"), *_CODECS])
def test_env_var_names_the_loader(monkeypatch, loader, codec, library):
    from arctic_platform.inference.server import media_prompts

    kwargs = {"video": {"num_frames": 8} | ({} if codec is None else {"backend": codec})}
    _video_libraries(monkeypatch, library, backend=loader)
    assert media_prompts.decodable_modalities(kwargs) == {"image", "video"}
    _video_libraries(monkeypatch, *(name for name in _VIDEO_LIBRARIES if name != library), backend=loader)
    assert media_prompts.decodable_modalities(kwargs) == {"image"}


@pytest.mark.parametrize("codec", [None, "opencv", "torchcodec"])
def test_env_var_pynvvideocodec_loader_needs_pynvvideocodec(monkeypatch, codec):
    from arctic_platform.inference.server import media_prompts

    kwargs = {} if codec is None else {"video": {"backend": codec}}
    _video_libraries(monkeypatch, "PyNvVideoCodec", backend="pynvvideocodec")
    assert media_prompts.decodable_modalities(kwargs) == {"image", "video"}
    _video_libraries(monkeypatch, "cv2", "torchcodec", backend="pynvvideocodec")
    assert media_prompts.decodable_modalities(kwargs) == {"image"}


def test_the_entry_loader_wins_over_the_env_var(monkeypatch):
    from arctic_platform.inference.server import media_prompts

    _video_libraries(monkeypatch, "cv2", backend="pynvvideocodec")
    assert media_prompts.decodable_modalities({"video": {"video_backend": "qwen3_vl"}}) == {"image", "video"}
    _video_libraries(monkeypatch, "PyNvVideoCodec", backend="qwen3_vl")
    assert media_prompts.decodable_modalities({"video": {"video_backend": "pynvvideocodec"}}) == {"image", "video"}


def test_decodable_modalities_does_not_import_the_library(monkeypatch):
    from arctic_platform.inference.server import media_prompts

    _video_libraries(monkeypatch, "cv2")
    monkeypatch.delitem(sys.modules, "cv2", raising=False)
    assert media_prompts.decodable_modalities({}) == {"image", "video"}
    assert "cv2" not in sys.modules


def test_decodable_modalities_is_exported():
    from arctic_platform.inference.server import media_prompts

    assert "decodable_modalities" in media_prompts.__all__
    assert "decodable_modalities" in media_prompts.__doc__


@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview])
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize(
    "media_io_kwargs, present",
    [
        ({}, ("torchcodec", "PyNvVideoCodec")),  # no cv2 for the default opencv codec
        ({"video": {"video_backend": "qwen3_vl"}}, ("torchcodec", "PyNvVideoCodec")),
        ({"video": {"video_backend": "pynvvideocodec", "backend": "opencv"}}, ("cv2", "torchcodec")),
        ({"video": {"backend": "deepstream"}}, _VIDEO_LIBRARIES),
    ],
)
def test_video_is_refused_before_any_loader_when_not_decodable(
    fake_loaders, monkeypatch, wrap, single, media_io_kwargs, present
):
    _video_libraries(monkeypatch, *present)
    worker = _new_worker()
    worker.llm = _FakeEngine()
    worker.llm.model_config = _model_config(media_io_kwargs=media_io_kwargs)
    video = wrap(_video(b"secret-input"))
    prompt = _media_prompt(multi_modal_data={"image": [_image(b"good-0")], "video": video if single else [video]})
    with pytest.raises(MediaDecodeError) as caught:
        asyncio.run(worker.generate(prompt, {"max_tokens": 1}))
    error = caught.value
    assert type(error) is MediaDecodeError and error.args == ("video decoding is not available",)
    assert error.__cause__ is None and error.__context__ is None
    # No loader was built, not even the image one, and vLLM gets nothing.
    assert fake_loaders == [] and fake_loaders.loaded == []
    assert worker.llm.calls == []


def test_video_refusal_uses_the_engine_media_io_kwargs(fake_loaders, monkeypatch):
    from arctic_platform.inference.server import media_prompts

    _video_libraries(monkeypatch, "cv2")
    kwargs = {"video": {"video_backend": "pynvvideocodec"}}
    with pytest.raises(MediaDecodeError, match="^video decoding is not available$"):
        media_prompts.decode_media(_media_prompt(multi_modal_data={"video": [MP4]}), kwargs)
    assert fake_loaders == []


def test_images_and_decoded_video_are_unaffected_when_video_is_not_decodable(fake_loaders, monkeypatch):
    _video_libraries(monkeypatch)
    frames = object()
    prompt = _media_prompt(multi_modal_data={"image": [_image(b"one"), JPEG], "video": [frames]})
    _result, calls = _generate(_new_worker(), prompt)
    sent = calls[0][0]["multi_modal_data"]
    assert [i.original_bytes for i in sent["image"]] == [_image(b"one"), JPEG]
    assert sent["video"] == [frames]
    assert [kind for kind, _kwargs in fake_loaders] == ["image"]


def test_unknown_modality_bytes_are_refused(fake_loaders):
    with pytest.raises(ValueError, match="^Cannot decode raw audio bytes; send audio items already decoded$") as caught:
        _generate(_new_worker(), _media_prompt(multi_modal_data={"audio": [b"a"]}))
    assert type(caught.value) is ValueError


@pytest.mark.parametrize(
    "modality, data",
    [
        ("image", PNG),
        ("image", JPEG),
        ("image", b"\xff\xd8\xff\xdb" + bytes(8)),  # a JPEG with no JFIF segment
        ("video", MP4),
        ("video", _ftyp(b"mp42", b"mp42", b"isom")),
        ("video", _ftyp(b"avc1", b"avc1")),
        ("video", _ftyp(b"iso5", b"iso5", b"dash")),
    ],
    ids=["png", "jpeg", "jpeg-dqt", "mp4-isom", "mp4-mp42", "mp4-avc1", "mp4-iso5"],
)
def test_allowed_formats_reach_the_loader(fake_loaders, modality, data):
    _result, calls = _generate(_new_worker(), _media_prompt(multi_modal_data={modality: [data]}))
    assert fake_loaders.loaded == [(modality, data)]
    assert calls[0][0]["multi_modal_data"][modality][0].original_bytes == data


_TAG = b"secret-input"
_REFUSED = [
    ("image", b"GIF89a\x01\x00\x01\x00\x00\x00\x00" + _TAG),
    ("image", b"GIF87a\x01\x00\x01\x00\x00\x00\x00" + _TAG),
    ("image", b"II*\x00\x08\x00\x00\x00" + _TAG),  # little-endian TIFF
    ("image", b"MM\x00*\x00\x00\x00\x08" + _TAG),  # big-endian TIFF
    ("image", b"BM" + struct.pack("<IHHI", 58, 0, 0, 54) + _TAG),
    ("image", b"RIFF" + struct.pack("<I", 26) + b"WEBPVP8 " + _TAG),
    ("image", random.Random(0).randbytes(64) + _TAG),
    ("image", b""),
    ("image", PNG[:7]),  # a truncated PNG signature
    ("image", MP4 + _TAG),
    ("video", PNG + _TAG),
    ("video", JPEG + _TAG),
    ("video", b"RIFF" + struct.pack("<I", 26) + b"AVI LIST" + _TAG),
    ("video", _ftyp(b"qt  ", b"qt  ") + _TAG),  # QuickTime, not MP4
    ("video", bytes(4) + MP4 + _TAG),  # ftyp not the first box
    ("video", b"\x1aE\xdf\xa3" + _TAG),  # Matroska / WebM
    ("video", random.Random(1).randbytes(64) + _TAG),
    ("video", b""),
]


@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview])
@pytest.mark.parametrize(
    "modality, data",
    _REFUSED,
    ids=[
        "gif89a", "gif87a", "tiff-le", "tiff-be", "bmp", "webp", "random-image", "empty-image", "short-png",
        "mp4-as-image", "png-as-video", "jpeg-as-video", "avi", "quicktime", "late-ftyp", "matroska",
        "random-video", "empty-video",
    ],
)
def test_unsupported_formats_are_refused_before_any_loader(fake_loaders, modality, data, wrap):
    worker = _new_worker()
    worker.llm = _FakeEngine()
    # The refused item comes second: nothing, not even the good item before it, is decoded.
    prompt = _media_prompt(multi_modal_data={modality: [_MEDIA[modality](b"good-0"), wrap(data)]})
    with pytest.raises(MediaDecodeError) as caught:
        asyncio.run(worker.generate(prompt, {"max_tokens": 1}))
    error = caught.value
    assert str(error) == f"could not decode {modality} 1 (unsupported format)"
    assert error.args == (str(error),)
    assert "secret" not in repr(error)
    assert error.__cause__ is None and error.__context__ is None
    assert fake_loaders == [] and fake_loaders.loaded == []
    assert worker.llm.calls == []


def test_unsupported_format_index_counts_within_its_modality(fake_loaders):
    prompt = _media_prompt(multi_modal_data={"image": [IMAGE, PNG], "video": [MP4, MP4, b"GIF89a"]})
    with pytest.raises(MediaDecodeError, match=r"^could not decode video 2 \(unsupported format\)$"):
        _generate(_new_worker(), prompt)
    assert fake_loaders.loaded == []


def test_unsupported_single_item_is_index_zero(fake_loaders):
    with pytest.raises(MediaDecodeError, match=r"^could not decode image 0 \(unsupported format\)$"):
        _generate(_new_worker(), _media_prompt(multi_modal_data={"image": b"BM"}))
    assert fake_loaders == []


def test_media_formats_allowlist():
    from arctic_platform.inference.server import media_prompts

    assert "MEDIA_FORMATS" in media_prompts.__all__
    assert media_prompts.MEDIA_FORMATS.keys() == {"image", "video"}
    assert media_prompts.MEDIA_FORMATS["image"] == ((0, PNG[:8]), (0, b"\xff\xd8\xff"))
    assert {magic[:4] for offset, magic in media_prompts.MEDIA_FORMATS["video"] if offset == 4} == {b"ftyp"}


@pytest.mark.parametrize(
    "prompt, message",
    [
        ({"prompt_token_ids": [], "multi_modal_data": {"image": [b"secret-input-0"]}}, "prompt_token_ids"),
        ({"prompt_token_ids": [1], "multi_modal_data": {"image": [b"secret-input-0"]}, "extra": 1}, "Unknown"),
    ],
)
def test_bad_prompt_shape_with_bad_bytes_keeps_its_error(fake_loaders, prompt, message):
    with pytest.raises(ValueError, match=message) as caught:
        _generate(_new_worker(), prompt)
    assert type(caught.value) is ValueError
    assert fake_loaders.loaded == []


# The engine's resolved kwargs name torchcodec; a caller's default ones would name opencv (cv2).
_ENGINE_VIDEO_KWARGS = {"video": {"backend": "torchcodec"}}
# The engine's loaded config: ids unlike any Qwen-VL checkpoint's a caller could read.
_ENGINE_HF_CONFIG = SimpleNamespace(model_type="qwen4_exp", image_token_id=901, video_token_id=902)
_ENGINE_IDS = {"image": 901, "video": 902}


def _media_worker(media_io_kwargs=_ENGINE_VIDEO_KWARGS, hf_config=_ENGINE_HF_CONFIG, model="qwen-vl"):
    worker = _new_worker()
    worker.llm.model_config = _model_config(media_io_kwargs=media_io_kwargs, model=model)
    worker.llm.model_config.hf_config = hf_config
    return worker


def test_worker_media_modalities_use_engine_kwargs_and_its_own_libraries(monkeypatch):
    worker = _media_worker()
    looked_up = _video_libraries(monkeypatch, "torchcodec")
    assert worker.media_modalities() == _ENGINE_IDS
    assert looked_up == ["torchcodec"]
    # Only the caller's (default) codec library present: the engine's codec is missing.
    _video_libraries(monkeypatch, "cv2")
    assert worker.media_modalities() == {"image": 901}


def test_worker_media_modalities_follow_its_env(monkeypatch):
    worker = _media_worker({})
    _video_libraries(monkeypatch, "PyNvVideoCodec", backend="pynvvideocodec")
    assert worker.media_modalities() == _ENGINE_IDS
    _video_libraries(monkeypatch, "PyNvVideoCodec")
    assert worker.media_modalities() == {"image": 901}


def test_worker_media_modalities_answer_for_the_models_loader_over_the_env(monkeypatch):
    # The model's qwen3_vl loader, not the env var's pynvvideocodec one, decodes: with the opencv codec.
    worker = _media_worker({}, model="qwen3-vl")
    _video_libraries(monkeypatch, "cv2", backend="pynvvideocodec")
    assert worker.media_modalities() == _ENGINE_IDS
    _video_libraries(monkeypatch, "PyNvVideoCodec", backend="pynvvideocodec")
    assert worker.media_modalities() == {"image": 901}


@pytest.mark.parametrize("codec, library", _CODECS)
def test_worker_media_modalities_follow_the_codec_under_the_models_loader(monkeypatch, codec, library):
    worker = _media_worker({"video": {"backend": codec}}, model="qwen3-vl")
    _video_libraries(monkeypatch, library)
    assert worker.media_modalities() == _ENGINE_IDS
    _video_libraries(monkeypatch, *(name for name in _VIDEO_LIBRARIES if name != library))
    assert worker.media_modalities() == {"image": 901}


def test_worker_media_modalities_empty_before_init(monkeypatch):
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    worker = _media_worker()
    worker.llm = None
    worker.state = WorkerLifecycleState.UNINITIALIZED
    assert worker.media_modalities() == {}


def test_worker_media_modalities_empty_for_text_only_model(monkeypatch):
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    worker = _media_worker()
    worker.llm.model_config = SimpleNamespace(
        model="text", max_model_len=4096, multimodal_config=None, hf_config=SimpleNamespace(model_type="llama")
    )
    assert worker.media_modalities() == {}


def test_worker_media_modalities_are_empty_without_a_media_spec(monkeypatch):
    """A model type without a media spec advertises nothing, whatever ids its config carries: a config's
    image_token_id is not always the token its processor expands (Gemma 3 expands its begin-of-image token)."""
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    worker = _media_worker(hf_config=SimpleNamespace(model_type="gemma3", image_token_id=262144, boi_token_id=255999))
    assert worker.media_modalities() == {}
    nested = SimpleNamespace(image_token_id=78, video_token_id=79)
    worker = _media_worker(hf_config=SimpleNamespace(model_type="other_vl", image_token_id=77, text_config=nested))
    assert worker.media_modalities() == {}


def test_worker_media_modalities_for_cosmos3_omni_reads_the_config_ids(monkeypatch):
    """``cosmos3_omni``'s ids are the config's, not constants; needs no transformers."""
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    other_ids = SimpleNamespace(model_type="cosmos3_omni", image_token_id=901, video_token_id=902)
    assert _media_worker(hf_config=other_ids).media_modalities() == _ENGINE_IDS


def test_worker_media_modalities_for_cosmos3_omni(monkeypatch):
    """Cosmos3's reasoner checkpoint (``cosmos3_omni``) takes the Qwen-VL spec: image and video, with the ids of its
    config (nvidia/Cosmos3-Nano's config.json)."""
    transformers = pytest.importorskip("transformers")
    fields = {
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "vision_config": {"spatial_merge_size": 2},
    }
    try:
        hf_config = transformers.AutoConfig.for_model("cosmos3_omni", **fields)
    except ValueError:
        pytest.skip("this transformers has no cosmos3_omni config")
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    assert _media_worker(hf_config=hf_config).media_modalities() == {"image": 151655, "video": 151656}


def test_muse_spark_media_modalities_use_its_processor_placeholders(monkeypatch):
    _video_libraries(monkeypatch, "torchcodec")
    config = SimpleNamespace(model_type="muse_spark", image_token_id=200092, video_token_id=200091)
    worker = _media_worker(hf_config=config)
    assert worker.media_modalities() == {"image": 200092, "video": 200091}
    worker.llm.model_config.multimodal_config = _model_config(
        media_io_kwargs=_ENGINE_VIDEO_KWARGS, limits={"video": 0}
    ).multimodal_config
    assert worker.media_modalities() == {"image": 200092}


def test_muse_spark_video_uses_its_model_specific_loader():
    config = _model_config(model="muse-spark")
    config.hf_config = SimpleNamespace(model_type="muse_spark")
    assert media_prompts_module.engine_media_io_kwargs(config) == {"video": {"video_backend": "muse_spark"}}
    config.multimodal_config.media_io_kwargs = {"video": {"video_backend": "opencv"}}
    assert media_prompts_module.engine_media_io_kwargs(config) == {"video": {"video_backend": "opencv"}}


@pytest.mark.parametrize(
    "limits, expected",
    [
        ({"image": 0}, {"video": 902}),
        ({"video": 0}, {"image": 901}),
        ({"image": 0, "video": 0}, {}),
        ({"image": 1, "video": 1}, _ENGINE_IDS),
    ],
    ids=["no-images", "no-videos", "neither", "one-each"],
)
def test_worker_media_modalities_leave_out_what_the_engine_allows_none_of(monkeypatch, limits, expected):
    """A modality the engine takes zero of per prompt (limit_mm_per_prompt, or language_model_only, where vLLM's
    get_limit_per_prompt answers 0 for every modality) is not advertised: the engine would reject it."""
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    worker = _media_worker()
    worker.llm.model_config = _model_config(media_io_kwargs=_ENGINE_VIDEO_KWARGS, limits=limits)
    worker.llm.model_config.hf_config = _ENGINE_HF_CONFIG
    assert worker.media_modalities() == expected


def test_worker_media_modalities_leave_out_video_its_loader_cannot_decode(monkeypatch):
    """The codec's library is installed but decoding fails (torchcodec without a loadable FFmpeg): video is not
    advertised, while decodable_modalities, which only finds the library, still answers for each request."""
    from arctic_platform.inference.server import media_prompts

    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    monkeypatch.setattr(media_prompts, "_video_probe_failure", lambda _kwargs: "RuntimeError: no FFmpeg")
    assert _media_worker().media_modalities() == {"image": 901}
    assert media_prompts.decodable_modalities(_ENGINE_VIDEO_KWARGS) == {"image", "video"}


def test_the_video_probe_decodes_once_per_configuration(monkeypatch):
    """The probe loads the clip with the engine's video loader once per (video entry, env loader) and reports
    why it failed; a second ask is answered from the cache."""
    from arctic_platform.inference.server import media_prompts

    calls = []

    class Loader:
        def __init__(self, fail):
            self.fail = fail

        def load_bytes(self, data):
            calls.append(data)
            if self.fail:
                raise RuntimeError("could not load libtorchcodec")
            return [], {}

    monkeypatch.setattr(media_prompts, "_VIDEO_PROBES", {})
    monkeypatch.delenv("VLLM_VIDEO_LOADER_BACKEND", raising=False)
    monkeypatch.setattr(
        media_prompts,
        "_make_loader",
        lambda modality, kwargs, loaders: Loader(kwargs["video"]["backend"] == "torchcodec"),
    )
    ok, broken = {"video": {"backend": "opencv"}}, {"video": {"backend": "torchcodec"}}
    assert media_prompts._video_probe_failure(ok) is None
    assert media_prompts._video_probe_failure(broken) == "RuntimeError: could not load libtorchcodec"
    assert media_prompts._video_probe_failure(ok) is None
    assert media_prompts._video_probe_failure(broken) == "RuntimeError: could not load libtorchcodec"
    assert len(calls) == 2
    assert media_prompts.sniff_media_format(calls[0]) == "mp4"


def test_the_video_probe_clip_is_a_short_decodable_h264_mp4():
    av = pytest.importorskip("av")
    import base64
    import io

    from arctic_platform.inference.server import media_prompts

    clip = base64.b64decode("".join(media_prompts._PROBE_VIDEO_B64))
    with av.open(io.BytesIO(clip)) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(video=0))
    assert stream.codec_context.name == "h264"
    assert (frames[0].width, frames[0].height) == (64, 64) and len(frames) == 8


class _RemoteMethod:
    """``handle.method.remote()`` for an in-process worker: an awaitable, like an ObjectRef."""

    def __init__(self, fn):
        self._fn = fn
        self.calls = 0

    def remote(self):
        self.calls += 1

        async def call():
            return self._fn()

        return call()


def _media_pool(workers, available, model_id="vl"):
    """A pool over in-process workers, with the scheduler ``ReplicaPool`` routes through."""
    handles = [SimpleNamespace(media_modalities=_RemoteMethod(w.media_modalities)) for w in workers]
    pool = ReplicaPool()
    pool._model_id = model_id
    pool._workers = handles
    pool._scheduler = Scheduler(handles, 64)
    for index, ready in enumerate(available):
        if not ready:
            pool._scheduler.mark_worker_unavailable(index)
    return pool


def test_pool_media_modalities_pass_one_ready_workers_answer_through(monkeypatch):
    _video_libraries(monkeypatch, "torchcodec")
    pool = _media_pool([_media_worker(), _media_worker()], [False, True])
    assert asyncio.run(pool.media_modalities("vl")) == _ENGINE_IDS
    assert asyncio.run(pool.media_modalities()) == _ENGINE_IDS
    assert [w.media_modalities.calls for w in pool._workers] == [0, 2]


def test_pool_media_modalities_wait_for_a_worker_to_become_ready(monkeypatch):
    # Both workers restarting: the answer waits for one, it is not {} (no media).
    _video_libraries(monkeypatch, "torchcodec")
    pool = _media_pool([_media_worker(), _media_worker()], [False, False])

    async def scenario():
        query = asyncio.ensure_future(pool.media_modalities("vl"))
        await asyncio.sleep(0.2)
        assert not query.done()
        pool._scheduler.mark_worker_available(1)
        return await query

    assert asyncio.run(asyncio.wait_for(scenario(), 30)) == _ENGINE_IDS
    assert [w.media_modalities.calls for w in pool._workers] == [0, 1]


def test_pool_media_modalities_raise_without_ready_worker_in_time(monkeypatch):
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    pool = _media_pool([_media_worker()], [False])
    with pytest.raises(RuntimeError, match="No schedulable worker within 0.1s"):
        asyncio.run(pool.media_modalities("vl", timeout=0.1))
    assert pool._workers[0].media_modalities.calls == 0
    pool._scheduler = None
    with pytest.raises(RuntimeError, match="ReplicaPool not initialized"):
        asyncio.run(pool.media_modalities("vl"))


def test_pool_media_modalities_check_model_id(monkeypatch):
    pool = _media_pool([_media_worker()], [True])
    with pytest.raises(ValueError, match="model_id mismatch"):
        asyncio.run(pool.media_modalities("other"))


def test_worker_media_modalities_raise_when_spec_lacks_an_id(monkeypatch):
    # A spec'd config its spec cannot place tokens with: that is not "no media".
    from arctic_platform.common.packing import media_spec as media_spec_module

    def strict_ids(config):
        if getattr(config, "video_token_id", None) is None:
            raise ValueError("strict_vl needs video_token_id")
        return {"image": config.image_token_id, "video": config.video_token_id}

    spec = dataclasses.replace(media_spec_module.QWEN_VL_MEDIA_SPEC, placeholder_ids=strict_ids)
    monkeypatch.setattr(media_spec_module, "_MEDIA_SPECS", {**media_spec_module._MEDIA_SPECS, "strict_vl": spec})
    _video_libraries(monkeypatch, *_VIDEO_LIBRARIES)
    worker = _media_worker(hf_config=SimpleNamespace(model_type="strict_vl", image_token_id=901, secret="s3cr3t"))
    with pytest.raises(ValueError, match="needs video_token_id") as raised:
        worker.media_modalities()
    assert "s3cr3t" not in str(raised.value)


def test_driver_media_modalities_pass_the_pools_answer_through(monkeypatch):
    from arctic_platform.inference.server.multi_model import Driver

    _video_libraries(monkeypatch, "torchcodec")
    driver = Driver.__new__(Driver)
    idle = _media_pool([_media_worker()], [False], "idle")
    driver._pools = {"vl": _media_pool([_media_worker()], [True]), "idle": idle}
    assert asyncio.run(driver.media_modalities("vl")) == _ENGINE_IDS
    # A pool with no ready worker raises through the Driver; a stopped scheduler raises at once.
    asyncio.run(idle._scheduler.shutdown())
    with pytest.raises(RuntimeError, match="Scheduler stopped"):
        asyncio.run(driver.media_modalities("idle"))
    with pytest.raises(KeyError, match="Unknown model_id 'other'"):
        asyncio.run(driver.media_modalities("other"))
    with pytest.raises(ValueError, match="model_id is required"):
        asyncio.run(driver.media_modalities())


@pytest.mark.parametrize("brand", [b"isom", b"avc1", b"hvc1", b"av01"])
def test_decode_media_refuses_exactly_what_sniff_media_format_does(fake_loaders, brand):
    from arctic_platform.inference.server import media_prompts

    data = b"\0\0\0\x18ftyp" + brand + b"\0" * 8
    prompt = _media_prompt(multi_modal_data={"video": [data]})
    if media_prompts.sniff_media_format(data) == "mp4":
        media_prompts.decode_media(prompt)
        assert fake_loaders.loaded == [("video", data)]
    else:
        with pytest.raises(MediaDecodeError, match=r"^could not decode video 0 \(unsupported format\)$"):
            media_prompts.decode_media(prompt)
        assert fake_loaders.loaded == []


@pytest.mark.parametrize("cls", [TypeError, AttributeError, MemoryError, RuntimeError])
def test_a_decoder_failure_bad_bytes_do_not_explain_is_not_the_callers(fake_loaders, monkeypatch, cls):
    from arctic_platform.inference.server import media_prompts

    class _Loader:
        def load_bytes(self, data):
            raise cls(f"boom {data!r}")

    monkeypatch.setattr(media_prompts, "_make_loader", lambda *args, **kwargs: _Loader())
    with pytest.raises(media_prompts.MediaDecoderError) as caught:
        media_prompts.decode_media(_media_prompt(multi_modal_data={"image": [PNG]}))
    assert not isinstance(caught.value, ValueError)
    assert str(caught.value) == f"image 0: the decoder failed ({cls.__name__})"
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def test_a_decoder_failure_logs_where_it_failed_but_not_its_message(fake_loaders, monkeypatch, caplog):
    from arctic_platform.inference.server import media_prompts

    class _Loader:
        def load_bytes(self, data):
            raise TypeError(data.hex())  # a decoder message that echoes the input

    monkeypatch.setattr(media_prompts, "_make_loader", lambda *args, **kwargs: _Loader())
    with caplog.at_level("ERROR", logger=media_prompts.__name__):
        with pytest.raises(media_prompts.MediaDecoderError):
            media_prompts.decode_media(_media_prompt(multi_modal_data={"image": [PNG]}))
    [record] = [r for r in caplog.records if r.name == media_prompts.__name__]
    # The frames, with their source lines, but not the exception's message: the input never reaches the log.
    assert "load_bytes" in record.getMessage() and "TypeError" in record.getMessage()
    assert PNG.hex() not in record.getMessage()


def test_media_is_decoded_off_the_event_loop(fake_loaders, monkeypatch):
    import threading

    threads = {}
    decode = media_prompts_module.decode_media

    def recording_decode(*args, **kwargs):
        threads["decode"] = threading.get_ident()
        return decode(*args, **kwargs)

    monkeypatch.setattr(media_prompts_module, "decode_media", recording_decode)
    loop_thread = []

    async def run():
        loop_thread.append(threading.get_ident())
        worker = _new_worker()
        worker.llm = _FakeEngine()
        return await worker.generate(_media_prompt(multi_modal_data={"image": [PNG]}), {"max_tokens": 1})

    result = asyncio.run(run())
    assert result["token_ids"] == [7]
    assert threads["decode"] != loop_thread[0]


def test_each_generate_decodes_against_one_fresh_budget_shared_by_its_loaders(fake_loaders):
    prompt = _media_prompt(multi_modal_data={"video": [_video(b"clip")], "image": [_image(b"one")]})
    _generate(_new_worker(), prompt)
    _generate(_new_worker(), prompt)
    used = len(_video(b"clip")) + len(_image(b"one"))
    assert [budget.used for budget in fake_loaders.budgets] == [used, used]


@pytest.mark.parametrize(
    "media, refused",
    [
        ({"image": [_image(b"one"), _image(b"two")]}, "image 1"),
        ({"image": [_image(b"one")], "video": _video(b"clip")}, "video 0"),
        ({"video": [_video(b"clip")], "image": [IMAGE, _image(b"one")]}, "image 1"),
    ],
    ids=["images", "image-then-video", "video-then-image"],
)
def test_media_past_the_decode_budget_is_refused(fake_loaders, media, refused):
    fake_loaders.decode_limit = len(_video(b"clip")) + 1
    worker = _new_worker()
    worker.llm = _FakeEngine()
    with pytest.raises(MediaDecodeError) as caught:
        asyncio.run(worker.generate(_media_prompt(multi_modal_data=media), {"max_tokens": 1}))
    assert str(caught.value) == f"could not decode {refused} (ValueError)"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert worker.llm.calls == []


@pytest.mark.parametrize(
    "media, limits, message",
    [
        ({"image": [PNG, JPEG]}, {"image": 1}, "At most 1 image(s) may be provided in one prompt."),
        ({"image": [IMAGE, PNG]}, {"image": 1}, "At most 1 image(s) may be provided in one prompt."),
        ({"image": PNG}, {"image": 0}, "At most 0 image(s) may be provided in one prompt."),
        ({"image": [PNG], "video": [MP4, MP4]}, {"video": 1}, "At most 1 video(s) may be provided in one prompt."),
    ],
    ids=["images", "decoded-items-count", "single-item", "videos"],
)
def test_too_many_items_are_refused_before_any_loader(fake_loaders, media, limits, message):
    worker = _new_worker()
    worker.llm = _FakeEngine()
    worker.llm.renderer.limits = limits
    with pytest.raises(MediaDecodeError) as caught:
        asyncio.run(worker.generate(_media_prompt(multi_modal_data=media), {"max_tokens": 1}))
    assert type(caught.value) is MediaDecodeError and str(caught.value) == message
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert fake_loaders == [] and fake_loaders.loaded == []
    assert worker.llm.calls == []


def test_item_counts_are_checked_for_image_and_video_with_raw_bytes(fake_loaders):
    worker = _new_worker()
    worker.llm = _FakeEngine()
    media = {"image": [IMAGE, IMAGE], "video": MP4, "audio": [b"wav", b"wav"]}
    worker.llm.renderer.limits = {"image": 1, "audio": 1}
    with pytest.raises(ValueError, match="Cannot decode raw audio bytes"):
        asyncio.run(worker.generate(_media_prompt(multi_modal_data=media), {"max_tokens": 1}))
    # Already-decoded images are vLLM's to count, and other modalities are not decoded here.
    assert worker.llm.renderer.checked == [("video", 1)]
