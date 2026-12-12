"""Text-to-image through vLLM-Omni: ``ModelConfig.engine`` picks ``OmniInferenceWorker``, which builds one engine
and returns the engine's image as PNG bytes with the settings the engine was given.

vLLM-Omni's engine is replaced by a small fake of its public API (``vllm_omni.AsyncOmni``: the constructor,
``default_sampling_params_list``, ``generate``, ``check_health``, ``shutdown``).
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import importlib
import importlib.abc
import importlib.machinery
import struct
import sys
import types
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


@contextlib.contextmanager
def _vllm_stand_in():
    """Swap every ``vllm`` / ``vllm.*`` module for the stand-in, then put back exactly what was there."""
    saved = {name: module for name, module in sys.modules.items() if _is_vllm(name)}
    for name in saved:
        del sys.modules[name]
    finder = _StubVllm()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in [name for name in sys.modules if _is_vllm(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


with _vllm_stand_in():
    import arctic_platform.inference

    # The package __init__ applies vLLM patches; import its modules without it.
    if "arctic_platform.inference.server" not in sys.modules:
        server_package = types.ModuleType("arctic_platform.inference.server")
        server_package.__path__ = [str(Path(arctic_platform.inference.__file__).parent / "server")]
        sys.modules["arctic_platform.inference.server"] = server_package
        arctic_platform.inference.server = server_package

    from arctic_platform.inference.server.config import ModelConfig
    from arctic_platform.inference.server.multi_model import Driver
    from arctic_platform.inference.server.omni_worker import OmniInferenceWorker, encode_png
    from arctic_platform.inference.server.worker import InferenceWorker

OmniWorkerClass = OmniInferenceWorker.__ray_metadata__.modified_class


@dataclasses.dataclass
class FakeDiffusionParams:
    """The fields of ``OmniDiffusionSamplingParams`` the worker sets."""

    width: int | None = 640
    height: int | None = 480
    num_inference_steps: int | None = 28
    guidance_scale: float | None = 3.5
    seed: int | None = None
    num_outputs_per_prompt: int = 2


class FakeAsyncOmni:
    """``vllm_omni.AsyncOmni``'s public surface: one image per call, drawn from the params it was given."""

    instances: list[FakeAsyncOmni] = []

    def __init__(self, model: str = "", **kwargs):
        self.model = model
        self.kwargs = kwargs
        self.default_sampling_params_list = [FakeDiffusionParams()]
        self.calls: list[tuple[dict, list]] = []
        self.dead = False
        self.shut_down = False
        FakeAsyncOmni.instances.append(self)

    async def generate(self, prompt, sampling_params=None, request_id="", *, sampling_params_list=None, **kwargs):
        if self.dead:
            raise RuntimeError("EngineDeadError")
        self.calls.append((prompt, copy.deepcopy(sampling_params_list)))
        params = sampling_params_list[0]
        rng = np.random.default_rng(params.seed)
        image = rng.integers(0, 256, size=(params.height, params.width, 3), dtype=np.uint8)
        yield SimpleNamespace(images=[image], finished=True)

    def check_health(self):
        if self.dead:
            raise RuntimeError("EngineDeadError")

    def shutdown(self):
        self.shut_down = True


@pytest.fixture
def fake_omni(monkeypatch):
    FakeAsyncOmni.instances = []
    package = types.ModuleType("vllm_omni")
    package.__path__ = []
    package.AsyncOmni = FakeAsyncOmni
    monkeypatch.setitem(sys.modules, "vllm_omni", package)
    return FakeAsyncOmni


def _run(coro):
    return asyncio.run(coro)


def _ready_worker(model="org/t2i-model"):
    worker = OmniWorkerClass()
    _run(worker.initialize({"model": model, "max_num_seqs": 1024, "tensor_parallel_size": 1}, None, "m0"))
    return worker


def _decode_png(data: bytes) -> np.ndarray:
    """The pixels of an 8-bit RGB, unfiltered PNG as written by ``encode_png``."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, header = 8, b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    width, height, depth, color_type = header[:4]
    assert (depth, color_type) == (8, 2)
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, 1 + width * 3)
    assert not rows[:, 0].any()
    return rows[:, 1:].reshape(height, width, 3)


# ---------------------------------------------------------------- engine switch


def test_model_config_engine_defaults_to_vllm_and_is_never_an_engine_arg():
    assert ModelConfig(model="m").engine == "vllm"
    config = ModelConfig(model="m", engine="vllm_omni")
    assert config.engine == "vllm_omni"
    assert "engine" not in config.to_engine_kwargs()
    with pytest.raises(ValueError):
        ModelConfig(model="m", engine="other")


def test_driver_picks_the_omni_worker_only_for_vllm_omni():
    driver = Driver()
    assert driver._worker_cls_for(ModelConfig(model="m", engine="vllm_omni")) is OmniInferenceWorker
    assert driver._worker_cls_for(ModelConfig(model="m")) is InferenceWorker


# ---------------------------------------------------------------- guardrails


def _initialize(config: ModelConfig):
    worker = OmniWorkerClass()
    _run(worker.initialize(config.to_engine_kwargs(), None, "m0"))
    return worker


@pytest.mark.parametrize("value", [True, False])
def test_guardrails_reaches_the_engine_as_model_config(fake_omni, value):
    _initialize(ModelConfig(model="org/t2i-model", engine="vllm_omni", guardrails=value))
    (engine,) = fake_omni.instances
    assert engine.kwargs["model_config"] == {"guardrails": value}
    assert "guardrails" not in engine.kwargs


def test_guardrails_merges_into_a_model_config_already_passed(fake_omni):
    passed = {"offload_guardrail_models": True}
    config = ModelConfig(
        model="org/t2i-model", engine="vllm_omni", guardrails=False,
        extra_engine_kwargs={"model_config": passed},
    )
    _initialize(config)
    (engine,) = fake_omni.instances
    assert engine.kwargs["model_config"] == {"offload_guardrail_models": True, "guardrails": False}
    assert passed == {"offload_guardrail_models": True}


def test_absent_guardrails_passes_no_model_config(fake_omni):
    config = ModelConfig(model="org/t2i-model", engine="vllm_omni")
    assert config.guardrails is None
    assert "guardrails" not in config.to_engine_kwargs()
    _initialize(config)
    (engine,) = fake_omni.instances
    assert "model_config" not in engine.kwargs
    assert "guardrails" not in engine.kwargs


def test_absent_guardrails_leaves_a_passed_model_config_as_is(fake_omni):
    config = ModelConfig(
        model="org/t2i-model", engine="vllm_omni",
        extra_engine_kwargs={"model_config": {"offload_guardrail_models": True}},
    )
    _initialize(config)
    assert fake_omni.instances[0].kwargs["model_config"] == {"offload_guardrail_models": True}


@pytest.mark.parametrize("engine", [None, "vllm"])
@pytest.mark.parametrize("value", [True, False])
def test_guardrails_is_refused_for_the_vllm_engine(engine, value):
    kwargs = {} if engine is None else {"engine": engine}
    with pytest.raises(ValueError, match="guardrails applies only to engine 'vllm_omni'"):
        ModelConfig(model="m", guardrails=value, **kwargs)


@pytest.mark.parametrize("value", ["false", 0, 1, "yes"])
def test_guardrails_must_be_a_boolean(value):
    with pytest.raises(ValueError):
        ModelConfig(model="m", engine="vllm_omni", guardrails=value)


@pytest.mark.parametrize("extra", [
    {"model_config": {"guardrails": True}},
    {"model_config": "guardrails=false"},
    {"guardrails": False},
])
def test_guardrails_refuses_a_conflicting_or_duplicate_engine_kwarg(extra):
    with pytest.raises(ValueError):
        ModelConfig(model="m", engine="vllm_omni", guardrails=False, extra_engine_kwargs=extra)


def test_guardrails_agreeing_with_a_passed_model_config_is_accepted(fake_omni):
    config = ModelConfig(
        model="m", engine="vllm_omni", guardrails=False,
        extra_engine_kwargs={"model_config": {"guardrails": False}},
    )
    _initialize(config)
    assert fake_omni.instances[0].kwargs["model_config"] == {"guardrails": False}


def test_guardrails_does_not_change_readiness_or_requests(fake_omni):
    worker = _initialize(ModelConfig(model="org/t2i-model", engine="vllm_omni", guardrails=False))
    assert worker.get_state() == "ready"
    assert _run(worker.is_healthy()) is True
    result = _run(worker.generate("a red fox", {"output_modality": "image", "size": "32x16", "seed": 7}))
    assert result["settings"]["size"] == "32x16"


# ---------------------------------------------------------------- worker


def test_initialize_builds_one_engine_for_the_model_path(fake_omni):
    worker = _ready_worker("org/t2i-model")
    assert len(fake_omni.instances) == 1
    engine = fake_omni.instances[0]
    assert engine.model == "org/t2i-model"
    assert "max_num_seqs" not in engine.kwargs
    assert worker.get_state() == "ready"
    assert worker.media_modalities() == {}


def test_generate_passes_request_settings_and_returns_engine_png(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    params = {"output_modality": "image", "size": "96x64", "num_inference_steps": 7,
              "guidance_scale": 2.5, "seed": 1234}
    result = _run(worker.generate("a red fox", params))

    assert len(engine.calls) == 1
    prompt, given = engine.calls[0]
    assert prompt["prompt"] == "a red fox"
    sent = given[0]
    assert (sent.width, sent.height, sent.num_inference_steps, sent.guidance_scale, sent.seed) == (
        96, 64, 7, 2.5, 1234)
    assert sent.num_outputs_per_prompt == 1
    assert engine.default_sampling_params_list == [FakeDiffusionParams()]

    assert result["text"] == "" and result["token_ids"] == [] and result["finish_reason"] == "stop"
    (media,) = result["media"]
    assert (media["type"], media["format"]) == ("image", "png")
    expected = np.random.default_rng(1234).integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    np.testing.assert_array_equal(_decode_png(media["data"]), expected)
    assert result["settings"] == {"size": "96x64", "num_inference_steps": 7, "guidance_scale": 2.5, "seed": 1234}


def test_left_out_settings_keep_engine_defaults_and_seed_is_picked(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    result = _run(worker.generate("a lighthouse", {"output_modality": "image"}))
    sent = engine.calls[0][1][0]
    assert (sent.width, sent.height, sent.num_inference_steps, sent.guidance_scale) == (640, 480, 28, 3.5)
    assert isinstance(sent.seed, int) and not isinstance(sent.seed, bool)
    assert result["settings"] == {"size": "640x480", "num_inference_steps": 28, "guidance_scale": 3.5,
                                  "seed": sent.seed}
    assert _decode_png(result["media"][0]["data"]).shape == (480, 640, 3)
    assert engine.default_sampling_params_list[0].seed is None


@pytest.mark.parametrize("size", ["1024", "0x64", "64x-1", "axb", "64x64x64", "64X64", " 64x64", "", 64, "1.5x2"])
def test_malformed_size_is_refused_before_the_engine(fake_omni, size):
    worker = _ready_worker()
    with pytest.raises(ValueError):
        _run(worker.generate("p", {"output_modality": "image", "size": size}))
    assert fake_omni.instances[0].calls == []


@pytest.mark.parametrize("params", [
    {"max_tokens": 16},
    {},
    {"output_modality": "video"},
    {"output_modality": "image", "temperature": 0.5},
])
def test_non_image_requests_are_refused_before_the_engine(fake_omni, params):
    worker = _ready_worker()
    with pytest.raises(ValueError):
        _run(worker.generate("p", params))
    assert fake_omni.instances[0].calls == []


@pytest.mark.parametrize("prompt", [[1, 2, 3], {"chunks": [{"type": "image"}]}, "", None])
def test_non_text_prompts_are_refused_before_the_engine(fake_omni, prompt):
    worker = _ready_worker()
    with pytest.raises(ValueError):
        _run(worker.generate(prompt, {"output_modality": "image"}))
    assert fake_omni.instances[0].calls == []


def test_health_follows_the_engine(fake_omni):
    worker = _ready_worker()
    assert _run(worker.is_healthy()) is True
    fake_omni.instances[0].dead = True
    with pytest.raises(RuntimeError):
        _run(worker.is_healthy())
    with pytest.raises(RuntimeError):
        _run(worker.generate("p", {"output_modality": "image"}))


def test_shutdown_shuts_the_engine_down(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    worker.shutdown()
    assert engine.shut_down
    assert _run(worker.is_healthy()) is False


def test_encode_png_is_lossless_for_rgb_arrays():
    pixels = np.arange(5 * 3 * 3, dtype=np.uint8).reshape(5, 3, 3)
    np.testing.assert_array_equal(_decode_png(encode_png(pixels)), pixels)
