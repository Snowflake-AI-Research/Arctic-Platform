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
    from arctic_platform.inference.server.replica_pool import ReplicaPool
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


class _Recorded:
    """Stands in for ReplicaPool's Ray side: records each worker class it is asked to make, starts nothing."""

    def __init__(self, monkeypatch):
        self.made = []
        self.engine_kwargs = None

        def make_worker(pool, replica_idx=None):
            self.made.append(pool._worker_cls)
            return object()

        async def initialize_workers(pool, engine_kwargs, extra_env):
            self.engine_kwargs = engine_kwargs

        async def monitor_health(pool):
            return None

        monkeypatch.setattr(ReplicaPool, "_make_worker", make_worker)
        monkeypatch.setattr(ReplicaPool, "_initialize_workers", initialize_workers)
        monkeypatch.setattr(ReplicaPool, "_make_scheduler", lambda pool, workers, capacity: SimpleNamespace())
        monkeypatch.setattr(ReplicaPool, "_monitor_health", monitor_health)


def _rl_server_state(monkeypatch, *, sampling_gpus=2, log_prob_gpus=0, colocate=False):
    """An ArcticRLRayServerState without its Ray cluster: its own sampling and log-prob pools."""
    from arctic_platform.common import ray_server
    from arctic_platform.common.utils.ray_pg import ColocatePlacement

    monkeypatch.setattr(ray_server, "_replica_pool_cls", lambda: ReplicaPool)
    state = ray_server.ArcticRLRayServerState.__new__(ray_server.ArcticRLRayServerState)
    state.training_gpus, state.sampling_gpus, state.log_prob_gpus = 0, sampling_gpus, log_prob_gpus
    state.log_prob_engine, state.colocate, state.placement = "vllm", colocate, ColocatePlacement()
    state.sampling_pool = ReplicaPool()
    state.log_prob_pool = ReplicaPool() if log_prob_gpus else None
    state.training_workers, state.log_prob_workers, state.jobs, state.next_job_id = [], [], {}, 1
    return state


def test_the_rl_servers_sampling_pool_takes_the_omni_worker_for_vllm_omni(monkeypatch):
    recorded = _Recorded(monkeypatch)
    state = _rl_server_state(monkeypatch, sampling_gpus=2)
    _run(state.initialize({"job_type": "sampling", "model_name": "org/t2i", "vllm_config": {"engine": "vllm_omni"}}))

    assert state.sampling_pool._worker_cls is OmniInferenceWorker
    assert recorded.made == [OmniInferenceWorker, OmniInferenceWorker]
    assert recorded.engine_kwargs["num_gpus"] == 1

    # A vLLM job on the same pool, after the first is gone, gets the vLLM worker back.
    state.sampling_pool._reset_lifecycle_state()
    assert state.sampling_pool._worker_cls is InferenceWorker
    _run(state.initialize({"job_type": "sampling", "model_name": "org/llm", "vllm_config": {}}))
    assert state.sampling_pool._worker_cls is InferenceWorker
    assert recorded.made[2:] == [InferenceWorker, InferenceWorker]


def test_the_rl_server_sizes_omni_replicas_by_the_gpus_each_engine_spans(monkeypatch):
    recorded = _Recorded(monkeypatch)
    state = _rl_server_state(monkeypatch, sampling_gpus=4)
    vllm_config = {"engine": "vllm_omni", "parallel_config": {"ulysses_degree": 2}}
    _run(state.initialize({"job_type": "sampling", "model_name": "org/t2v", "vllm_config": vllm_config}))

    assert recorded.made == [OmniInferenceWorker, OmniInferenceWorker]
    assert state.sampling_pool.world_size == 2
    assert state.sampling_pool._ray_num_gpus == 2.0
    assert recorded.engine_kwargs["num_gpus"] == 2


def test_colocate_is_refused_for_vllm_omni(monkeypatch):
    recorded = _Recorded(monkeypatch)
    state = _rl_server_state(monkeypatch, sampling_gpus=1, colocate=True)
    job = {"job_type": "sampling", "model_name": "org/t2i", "vllm_config": {"engine": "vllm_omni"}}
    with pytest.raises(ValueError, match="'vllm_omni' does not support colocate"):
        _run(state.initialize(job))
    assert recorded.made == []
    assert state.sampling_pool._config is None


def test_a_vllm_omni_log_prob_job_is_refused(monkeypatch):
    recorded = _Recorded(monkeypatch)
    state = _rl_server_state(monkeypatch, sampling_gpus=0, log_prob_gpus=1)
    job = {"job_type": "log_prob", "model_name": "org/t2i", "vllm_config": {"engine": "vllm_omni"}}
    with pytest.raises(ValueError, match="log-prob jobs run on engine 'vllm'"):
        _run(state.initialize(job))
    assert recorded.made == []


@pytest.mark.parametrize("kwargs", [
    {"placement_group": SimpleNamespace(bundle_specs=[{"GPU": 1}])},
    {"placement_groups": [object()], "bundle_indices": [0]},
    {"ray_num_gpus": 0.33},
])
def test_an_omni_pool_takes_no_shared_or_spanning_placement(monkeypatch, kwargs):
    recorded = _Recorded(monkeypatch)
    pool = ReplicaPool()
    with pytest.raises(ValueError, match="vllm_omni pool takes no placement group"):
        _run(pool.initialize(ModelConfig(model="m", engine="vllm_omni"), num_replicas=1, **kwargs))
    assert recorded.made == [] and pool._config is None


# A value other than the default for every ModelConfig field the vLLM-Omni worker drops. Kept in step with
# ModelConfig by test_every_dropped_field_has_a_refusal_case.
_DROPPED_FIELD_VALUES = {
    "tensor_parallel_size": 2,
    "pipeline_parallel_size": 2,
    "distributed_executor_backend": "ray",
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.5,
    "quantization": "fp8",
    "enable_chunked_prefill": False,
    "kv_cache_dtype": "fp8",
    "enable_expert_parallel": True,
    "trust_remote_code": False,
    "fp32_lm_head": True,
    "gdn_prefill_backend": "triton",
    "structured_outputs_config": {"backend": "xgrammar"},
    "speculative_config": {"method": "ngram"},
    "reasoning_parser": "qwen3",
    "tool_call_parser": "hermes",
    "chat_reasoning_parser": "qwen3",
    "return_reasoning_content": True,
    "forest_cascade_attn_configs": None,
    "text_config_overrides": {"rope_theta": 1.0},
    "semi_p": True,
    "ray_num_gpus": 0.5,
    "lora_sync_staging": "gpu",
    "clear_cache_on_weight_sync": False,
}
# ulysses_sequence_parallel_size is refused at anything but 1 for every engine (validate_sequence_parallelism).
_ALWAYS_DEFAULT = {"ulysses_sequence_parallel_size"}
_OMNI_KEPT = {"model", "engine", "generation_limits", "extra_engine_kwargs", "extra_env", "max_num_seqs"}


def test_every_dropped_field_has_a_refusal_case():
    assert set(ModelConfig.model_fields) - _OMNI_KEPT - _ALWAYS_DEFAULT == set(_DROPPED_FIELD_VALUES)


@pytest.mark.parametrize("field, value", sorted(_DROPPED_FIELD_VALUES.items()))
def test_a_text_engine_field_is_refused_for_vllm_omni(field, value):
    with pytest.raises(ValueError, match=f"{field} does not reach the vllm_omni engine"):
        ModelConfig(model="m", engine="vllm_omni", **{field: value})
    # The same value is a valid vLLM config, and the field's default is a valid vLLM-Omni one.
    ModelConfig(model="m", **{field: value})
    ModelConfig(model="m", engine="vllm_omni", **{field: ModelConfig.model_fields[field].get_default(
        call_default_factory=True)})


@pytest.mark.parametrize("key", ["tensor_parallel_size", "max_model_len", "quantization"])
def test_a_field_name_in_extra_engine_kwargs_is_refused_for_vllm_omni(key):
    with pytest.raises(ValueError, match=f"extra_engine_kwargs \\['{key}'\\] would not reach the vllm_omni engine"):
        ModelConfig(model="m", engine="vllm_omni", extra_engine_kwargs={key: 2})


@pytest.mark.parametrize("extra, gpus", [
    ({}, 1),
    ({"num_gpus": 4}, 4),
    ({"ulysses_degree": 2, "cfg_parallel_size": 2}, 4),
    ({"parallel_config": {"tensor_parallel_size": 2, "ring_degree": 2}}, 4),
    ({"parallel_config": {"sequence_parallel_size": 2, "ulysses_degree": 4}}, 2),
    ({"num_gpus": 8, "parallel_config": {"tensor_parallel_size": 2}}, 8),
    ({"num_gpus": 4, "parallel_config": {"use_hsdp": True}}, 4),
])
def test_an_omni_replica_spans_num_gpus_or_its_parallel_degrees(extra, gpus):
    config = ModelConfig(model="m", engine="vllm_omni", extra_engine_kwargs=extra)
    assert config.replica_gpus == gpus
    kwargs = config.to_engine_kwargs()
    assert kwargs["num_gpus"] == gpus
    # What the worker hands AsyncOmni: the stage keys pass through, the ModelConfig fields do not.
    assert {k: v for k, v in kwargs.items() if k not in ModelConfig.model_fields} == {**extra, "num_gpus": gpus}


@pytest.mark.parametrize("extra", [
    {"num_gpus": 0},
    {"num_gpus": True},
    {"ulysses_degree": 0},
    {"parallel_config": {"tensor_parallel_size": "2"}},
    {"parallel_config": [2]},
    {"use_hsdp": True},
])
def test_bad_omni_parallelism_is_refused(extra):
    with pytest.raises(ValueError):
        ModelConfig(model="m", engine="vllm_omni", extra_engine_kwargs=extra)


@pytest.mark.parametrize("extra", [
    {"num_gpus": 1, "parallel_config": {"ulysses_degree": 4}},
    {"num_gpus": 6, "ring_degree": 4},
    {"num_gpus": 2, "parallel_config": {"tensor_parallel_size": 2, "cfg_parallel_size": 2}},
])
def test_num_gpus_the_parallel_degrees_do_not_divide_is_refused(extra):
    with pytest.raises(ValueError, match="is not a multiple of"):
        ModelConfig(model="m", engine="vllm_omni", extra_engine_kwargs=extra)


class _PlannedPool:
    """A ReplicaPool stand-in that records the replicas the Driver plans and reserves ``replica_gpus`` each."""

    def __init__(self, worker_cls=None):
        self.uses_placement_group = False
        self.world_size = 1
        self.num_replicas = 0

    async def initialize(self, config, num_replicas=None, placement_group=None):
        self.world_size = config.replica_gpus
        self.num_replicas = num_replicas
        return num_replicas


@pytest.mark.parametrize("config, replicas", [
    (ModelConfig(model="org/t2v", engine="vllm_omni", extra_engine_kwargs={"num_gpus": 2}), 4),
    (ModelConfig(model="org/t2v", engine="vllm_omni", extra_engine_kwargs={"ulysses_degree": 4}), 2),
    (ModelConfig(model="org/llm", tensor_parallel_size=2, pipeline_parallel_size=2), 2),
    (ModelConfig(model="org/llm"), 8),
])
def test_the_driver_plans_replicas_by_the_gpus_each_replica_spans(monkeypatch, config, replicas):
    from arctic_platform.inference.server import multi_model

    monkeypatch.setattr(multi_model, "ensure_ray", lambda: 8)
    monkeypatch.setattr(multi_model, "ReplicaPool", _PlannedPool)
    driver = Driver()

    assert _run(driver.initialize(config, model_id="m")) == replicas
    assert driver._pools["m"].num_replicas * config.replica_gpus <= 8


def test_a_vllm_config_keeps_its_engine_kwargs():
    config = ModelConfig(model="m", tensor_parallel_size=2, pipeline_parallel_size=2)
    assert config.replica_gpus == 4
    assert "num_gpus" not in config.to_engine_kwargs()
    assert "generation_limits" not in config.to_engine_kwargs()
    with pytest.raises(ValueError, match="generation_limits applies only to engine 'vllm_omni'"):
        ModelConfig(model="m", generation_limits={})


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


# ---------------------------------------------------------------- generation limits


def _limited_worker(**limits):
    worker = OmniWorkerClass()
    kwargs = ModelConfig(model="org/t2i-model", engine="vllm_omni", generation_limits=limits).to_engine_kwargs()
    _run(worker.initialize(kwargs, None, "m0"))
    return worker


def test_the_default_limits_come_from_the_cosmos3_pipeline():
    limits = ModelConfig(model="m", engine="vllm_omni").to_engine_kwargs()["generation_limits"]
    assert limits["max_pixels_per_frame"] == 1024 * 1024
    assert limits["max_num_inference_steps"] == 100


@pytest.mark.parametrize("size, allowed", [("64x64", True), ("64x65", False), ("65x64", False)])
def test_an_image_over_the_pixel_cap_is_refused_before_the_engine(fake_omni, size, allowed):
    worker = _limited_worker(max_pixels_per_frame=64 * 64)
    params = {"output_modality": "image", "size": size}
    if allowed:
        assert _run(worker.generate("p", params))["settings"]["size"] == size
        return
    with pytest.raises(ValueError, match="over this job's cap of 4096"):
        _run(worker.generate("p", params))
    assert fake_omni.instances[0].calls == []


def test_the_default_pixel_cap_is_inclusive(fake_omni):
    worker = _limited_worker()
    assert _run(worker.generate("p", {"output_modality": "image", "size": "1024x1024"}))["settings"]["size"] == (
        "1024x1024"
    )
    with pytest.raises(ValueError, match="1048577 pixels per frame"):
        _run(worker.generate("p", {"output_modality": "image", "size": "17x61681"}))
    assert len(fake_omni.instances[0].calls) == 1


@pytest.mark.parametrize("steps, allowed", [(100, True), (101, False)])
def test_an_image_over_the_step_cap_is_refused_before_the_engine(fake_omni, steps, allowed):
    worker = _limited_worker()
    params = {"output_modality": "image", "size": "64x64", "num_inference_steps": steps}
    if allowed:
        assert _run(worker.generate("p", params))["settings"]["num_inference_steps"] == steps
        return
    with pytest.raises(ValueError, match="num_inference_steps 101 is over this job's cap of 100"):
        _run(worker.generate("p", params))
    assert fake_omni.instances[0].calls == []


def test_an_engine_default_over_the_cap_is_refused(fake_omni):
    worker = _limited_worker(max_num_inference_steps=10)
    # The fake engine's default is 28 steps.
    with pytest.raises(ValueError, match="num_inference_steps 28 is over"):
        _run(worker.generate("p", {"output_modality": "image"}))
    assert fake_omni.instances[0].calls == []


@pytest.mark.parametrize("guidance", [float("nan"), float("inf"), -float("inf"), True, "3"])
def test_a_non_finite_image_guidance_scale_is_refused(fake_omni, guidance):
    worker = _ready_worker()
    with pytest.raises(ValueError, match="guidance_scale must be a finite number"):
        _run(worker.generate("p", {"output_modality": "image", "guidance_scale": guidance}))
    assert fake_omni.instances[0].calls == []


@pytest.mark.parametrize("limits", [{"max_pixels_per_frame": 0}, {"max_num_inference_steps": -1}, {"other": 1}])
def test_bad_limits_are_refused(limits):
    with pytest.raises(ValueError):
        ModelConfig(model="m", engine="vllm_omni", generation_limits=limits)
