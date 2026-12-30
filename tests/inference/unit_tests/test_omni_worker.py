"""Text-to-image and video through vLLM-Omni: ``ModelConfig.engine`` picks ``OmniInferenceWorker``, which builds
one engine and returns the engine's image as PNG bytes, or its video as an H.264 MP4, with the settings the engine
was given.

vLLM-Omni's engine is replaced by a small fake of its public API (``vllm_omni.AsyncOmni``: the constructor,
``default_sampling_params_list``, ``generate``, ``get_tokenizer``, ``check_health``, ``shutdown``).
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import dataclasses
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import io
import json
import os
import struct
import os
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

    from arctic_platform.inference.server import api
    from arctic_platform.inference.server import omni_worker
    from arctic_platform.inference.server.config import ModelConfig
    from arctic_platform.inference.server.multi_model import Driver
    from arctic_platform.inference.server.omni_worker import (
        COSMOS3_CONDITIONED_AREA,
        COSMOS3_EDGE_BACKBONE_TYPE,
        COSMOS3_EDGE_T2I_DEFAULT_SIZE,
        COSMOS3_EDGE_T2V_DEFAULT_SIZE,
        COSMOS3_T2I_DEFAULT_NUM_INFERENCE_STEPS,
        COSMOS3_T2I_DEFAULT_SIZE,
        COSMOS3_T2V_DEFAULT_NUM_FRAMES,
        COSMOS3_T2V_DEFAULT_NUM_INFERENCE_STEPS,
        COSMOS3_T2V_DEFAULT_SIZE,
        MEDIA_PLACEHOLDER_IDS,
        OmniInferenceWorker,
        conditioned_size,
        encode_mp4,
        encode_png,
    )
    from arctic_platform.inference.server.replica_pool import ReplicaPool
    from arctic_platform.inference.server.worker import InferenceWorker

OmniWorkerClass = OmniInferenceWorker
_LOAD_TEXT_TOKENIZER = omni_worker._load_text_tokenizer


def _actor_source(actor_cls):
    """The worker class a ``ray.remote`` actor class wraps."""
    return actor_cls.__ray_metadata__.modified_class.__ray_actor_class__


@dataclasses.dataclass
class FakeDiffusionParams:
    """The fields of ``OmniDiffusionSamplingParams`` the worker sets, with its defaults: the size, step count and
    guidance scale are unset, and the pipeline picks them."""

    width: int | None = None
    height: int | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None
    num_outputs_per_prompt: int = 2
    num_frames: int = 1  # OmniDiffusionSamplingParams' own default (one image)
    fps: float | None = 16
    frame_rate: float | None = None
    extra_args: dict = dataclasses.field(default_factory=dict)


class FakeTokenizer:
    """Token id ``1000 + b`` per UTF-8 byte ``b``; special token 7 decodes to ``<s>`` unless skipped."""

    def encode(self, text: str) -> list[int]:
        return [7] + [1000 + b for b in text.encode()]

    def decode(self, ids, skip_special_tokens=False):
        head = "" if skip_special_tokens else "".join("<s>" for i in ids if i == 7)
        return head + bytes(i - 1000 for i in ids if i != 7).decode()


def fake_video(seed: int, frames: int, height: int, width: int) -> np.ndarray:
    """Smooth float frames in [0, 1], shaped (1, T, H, W, 3) like the engine's video output."""
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, size=3)
    t = np.arange(frames)[:, None, None, None]
    y = np.arange(height)[None, :, None, None] / max(height, 1)
    x = np.arange(width)[None, None, :, None] / max(width, 1)
    video = 0.5 + 0.4 * np.sin(2 * np.pi * (x + 0.5 * y) + phase + 0.3 * t)
    return video[None].astype(np.float32)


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
        self.extra_frames = 0
        self.tokenizer = FakeTokenizer()
        self.input_processor = None
        FakeAsyncOmni.instances.append(self)

    async def get_tokenizer(self):
        # As vLLM-Omni's for a diffusion-only model, which builds no input processor to take one from.
        assert self.input_processor is not None
        return self.input_processor.tokenizer

    async def generate(self, prompt, sampling_params=None, request_id="", *, sampling_params_list=None, **kwargs):
        if self.dead:
            raise RuntimeError("EngineDeadError")
        self.calls.append((prompt, copy.deepcopy(sampling_params_list)))
        params = sampling_params_list[0]
        if prompt.get("modalities") == ["video"]:
            frames = params.num_frames + self.extra_frames
            yield SimpleNamespace(images=[fake_video(params.seed, frames, params.height, params.width)], finished=True)
            return
        rng = np.random.default_rng(params.seed)
        image = rng.integers(0, 256, size=(params.height, params.width, 3), dtype=np.uint8)
        yield SimpleNamespace(images=[image], finished=True)

    def check_health(self):
        if self.dead:
            raise RuntimeError("EngineDeadError")

    def shutdown(self):
        self.shut_down = True

    # The control surface a weight sync uses (``AsyncOmni.pause_generation`` / ``resume_generation`` /
    # ``collective_rpc``); ``rpc_results`` is what the stage's workers return, nested per stage as AsyncOmni does.
    rpc_results = None

    async def pause_generation(self, *, mode="abort", clear_cache=True, **kwargs):
        self.calls.append(("pause", {"mode": mode, "clear_cache": clear_cache}))

    async def resume_generation(self, **kwargs):
        self.calls.append(("resume", {}))

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None, stage_ids=None):
        self.calls.append(("rpc", {"method": method, "args": args}))
        return self.rpc_results(method, args) if callable(self.rpc_results) else self.rpc_results

    # The runtime diffusion LoRA surface (``AsyncOmni.add_lora`` / ``remove_lora``): ids the engine holds.
    add_lora_result = True

    async def add_lora(self, lora_request):
        self.calls.append(("add_lora", lora_request))
        if self.add_lora_result:
            self.loras = {**getattr(self, "loras", {}), lora_request.lora_int_id: lora_request}
        return self.add_lora_result

    async def remove_lora(self, adapter_id):
        self.calls.append(("remove_lora", adapter_id))
        loras = getattr(self, "loras", {})
        return loras.pop(adapter_id, None) is not None


@pytest.fixture
def fake_omni(monkeypatch):
    FakeAsyncOmni.instances = []
    package = types.ModuleType("vllm_omni")
    package.__path__ = []
    package.AsyncOmni = FakeAsyncOmni
    monkeypatch.setitem(sys.modules, "vllm_omni", package)
    # The models here are names, not checkpoints: their text_tokenizer is the fake engine's.
    monkeypatch.setattr(omni_worker, "_load_text_tokenizer", lambda model: FakeTokenizer())
    return FakeAsyncOmni


def _run(coro):
    return asyncio.run(coro)


def _ready_worker(model="org/t2i-model"):
    worker = OmniWorkerClass()
    _run(worker.initialize({"model": model, "max_num_seqs": 1024, "tensor_parallel_size": 1}, None, "m0"))
    return worker


@pytest.mark.parametrize("extra_env, expected", [(None, "NO"), ({"USE_HUB_KERNELS": "YES"}, "YES")])
def test_the_engine_starts_without_hub_kernels_unless_the_job_asks(fake_omni, monkeypatch, extra_env, expected):
    monkeypatch.setenv("USE_HUB_KERNELS", "")  # so that monkeypatch restores what the worker sets
    monkeypatch.delenv("USE_HUB_KERNELS")
    seen = []
    build = fake_omni.__init__

    def record(self, *args, **kwargs):
        seen.append(os.environ.get("USE_HUB_KERNELS"))
        build(self, *args, **kwargs)

    monkeypatch.setattr(fake_omni, "__init__", record)
    _run(OmniWorkerClass().initialize({"model": "org/t2i-model"}, extra_env, "m0"))
    assert seen == [expected]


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
            self.made.append(_actor_source(pool._worker_cls))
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

    assert _actor_source(state.sampling_pool._worker_cls) is OmniInferenceWorker
    assert recorded.made == [OmniInferenceWorker, OmniInferenceWorker]
    assert recorded.engine_kwargs["num_gpus"] == 1

    # A vLLM job on the same pool, after the first is gone, gets the vLLM worker back.
    state.sampling_pool._reset_lifecycle_state()
    assert _actor_source(state.sampling_pool._worker_cls) is InferenceWorker
    _run(state.initialize({"job_type": "sampling", "model_name": "org/llm", "vllm_config": {}}))
    assert _actor_source(state.sampling_pool._worker_cls) is InferenceWorker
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
    "engine_step_profile": {"start_step": 1, "num_steps": 1},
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
_OMNI_KEPT = {"model", "engine", "generation_limits", "guardrails", "extra_engine_kwargs", "extra_env", "max_num_seqs"}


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
    assert worker.media_modalities() == MEDIA_PLACEHOLDER_IDS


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


def test_left_out_settings_get_cosmos3s_defaults_and_seed_is_picked(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    result = _run(worker.generate("a lighthouse", {"output_modality": "image"}))
    sent = engine.calls[0][1][0]
    assert (sent.width, sent.height, sent.num_inference_steps, sent.guidance_scale) == (1024, 1024, 50, None)
    assert isinstance(sent.seed, int) and not isinstance(sent.seed, bool)
    assert result["settings"] == {"size": "1024x1024", "num_inference_steps": 50, "guidance_scale": None,
                                  "seed": sent.seed}
    assert _decode_png(result["media"][0]["data"]).shape == (1024, 1024, 3)
    assert engine.default_sampling_params_list[0].seed is None
    assert engine.default_sampling_params_list[0].width is None


def test_an_engine_default_size_is_kept(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    engine.default_sampling_params_list = [FakeDiffusionParams(width=640, height=480, num_inference_steps=28)]
    result = _run(worker.generate("a lighthouse", {"output_modality": "image"}))
    assert (result["settings"]["size"], result["settings"]["num_inference_steps"]) == ("640x480", 28)


@pytest.mark.parametrize("size", ["1024", "0x64", "64x-1", "axb", "64x64x64", "64X64", " 64x64", "", 64, "1.5x2"])
def test_malformed_size_is_refused_before_the_engine(fake_omni, size):
    worker = _ready_worker()
    with pytest.raises(ValueError):
        _run(worker.generate("p", {"output_modality": "image", "size": size}))
    assert fake_omni.instances[0].calls == []


@pytest.mark.parametrize("params", [
    {"max_tokens": 16},
    {},
    {"output_modality": "audio"},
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
    assert limits["max_num_frames"] == 253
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


@pytest.mark.parametrize(
    "limits, match",
    [
        ({"max_num_inference_steps": 10}, "num_inference_steps 50 is over"),
        ({"max_pixels_per_frame": 512 * 512}, "size 1024x1024 is 1048576 pixels per frame, over"),
    ],
)
def test_cosmos3s_default_over_the_cap_is_refused(fake_omni, limits, match):
    worker = _limited_worker(**limits)
    with pytest.raises(ValueError, match=match):
        _run(worker.generate("p", {"output_modality": "image"}))
    assert fake_omni.instances[0].calls == []


@pytest.mark.parametrize("guidance", [float("nan"), float("inf"), -float("inf"), True, "3"])
def test_a_non_finite_image_guidance_scale_is_refused(fake_omni, guidance):
    worker = _ready_worker()
    with pytest.raises(ValueError, match="guidance_scale must be a finite number"):
        _run(worker.generate("p", {"output_modality": "image", "guidance_scale": guidance}))
    assert fake_omni.instances[0].calls == []


@pytest.mark.parametrize(
    "limits", [{"max_pixels_per_frame": 0}, {"max_num_frames": 0}, {"max_num_inference_steps": -1}, {"other": 1}]
)
def test_bad_limits_are_refused(limits):
    with pytest.raises(ValueError):
        ModelConfig(model="m", engine="vllm_omni", generation_limits=limits)


# ---------------------------------------------------------------- video

# PyAV and Pillow are only needed by the video tests: the image tests above run without them.
try:
    import av
    from PIL import Image as PIL_Image
except ImportError:  # pragma: no cover - exercised where PyAV or Pillow is missing
    av = PIL_Image = None
needs_av = pytest.mark.skipif(av is None or PIL_Image is None, reason="the video tests need PyAV and Pillow")

VIDEO_PARAMS = {"output_modality": "video", "size": "48x32", "num_frames": 9, "fps": 12,
                "num_inference_steps": 5, "guidance_scale": 4.5, "flow_shift": 7.0, "seed": 99}


def _open_mp4(data: bytes):
    """``(codec, width, height, fps, frames as (T, H, W, 3) uint8)`` of an MP4 with one video stream."""
    with av.open(io.BytesIO(data)) as container:
        assert container.format.name.split(",")[0] in ("mov", "mp4")
        assert len(container.streams) == 1 and len(container.streams.video) == 1
        stream = container.streams.video[0]
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(stream)])
        return stream.codec_context.name, stream.width, stream.height, stream.average_rate, frames


def _reference_mp4(frames_u8: np.ndarray, fps) -> bytes:
    """vLLM-Omni's ``mux_video_audio_bytes`` (no audio), restated: H.264, yuv420p, crf 18."""
    from fractions import Fraction

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="mp4")
    stream = container.add_stream("h264", rate=Fraction(fps).limit_denominator(10000))
    stream.width, stream.height, stream.pix_fmt = frames_u8.shape[2], frames_u8.shape[1], "yuv420p"
    stream.options = {"crf": "18"}
    for frame in frames_u8:
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return buf.getvalue()


def _engine_u8(video: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(video[0], 0, 1) * 255).astype(np.uint8)


def _assert_frames_match(decoded: np.ndarray, engine_video: np.ndarray, fps) -> None:
    want = _engine_u8(engine_video)
    assert decoded.shape == want.shape
    _, _, _, _, ref = _open_mp4(_reference_mp4(want, fps))
    for index in range(len(want)):
        ours = np.abs(decoded[index].astype(int) - want[index]).mean()
        theirs = np.abs(ref[index].astype(int) - want[index]).mean()
        assert ours <= 2 * theirs + 0.5, (index, ours, theirs)


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PIL_Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


def _media_prompt(text_ids, modality, data):
    return {"prompt_token_ids": [*text_ids, MEDIA_PLACEHOLDER_IDS[modality]], "multi_modal_data": {modality: [data]}}


def test_media_modalities_are_empty_before_the_engine_is_built():
    assert OmniWorkerClass().media_modalities() == {}


@needs_av
def test_text_to_video_passes_every_setting_and_returns_the_engine_frames_as_mp4(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    result = _run(worker.generate("a red fox runs", dict(VIDEO_PARAMS)))

    (prompt, given), = engine.calls
    assert prompt == {"prompt": "a red fox runs", "modalities": ["video"]}
    sent = given[0]
    assert (sent.width, sent.height, sent.num_frames, sent.fps, sent.frame_rate) == (48, 32, 9, 12, 12.0)
    assert (sent.num_inference_steps, sent.guidance_scale, sent.seed) == (5, 4.5, 99)
    assert sent.extra_args == {"flow_shift": 7.0}
    assert sent.num_outputs_per_prompt == 1
    assert engine.default_sampling_params_list == [FakeDiffusionParams()]

    (media,) = result["media"]
    assert (media["type"], media["format"]) == ("video", "mp4")
    codec, width, height, rate, frames = _open_mp4(media["data"])
    assert (codec, width, height, rate, len(frames)) == ("h264", 48, 32, 12, 9)
    _assert_frames_match(frames, fake_video(99, 9, 32, 48), 12)
    assert result["settings"] == {"size": "48x32", "num_frames": 9, "fps": 12, "num_inference_steps": 5,
                                  "guidance_scale": 4.5, "flow_shift": 7.0, "seed": 99}


@needs_av
def test_video_settings_left_out_are_the_engine_defaults_and_a_seed_is_picked(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    engine.default_sampling_params_list = [FakeDiffusionParams(width=64, height=48, extra_args={"flow_shift": 3.0})]
    result = _run(worker.generate("a lighthouse", {"output_modality": "video", "num_frames": 9}))
    sent = engine.calls[0][1][0]
    assert (sent.width, sent.height, sent.num_frames, sent.fps, sent.frame_rate) == (64, 48, 9, 16, None)
    assert isinstance(sent.seed, int) and sent.extra_args == {"flow_shift": 3.0}
    assert result["settings"] == {"size": "64x48", "num_frames": 9, "fps": 16, "num_inference_steps": 35,
                                  "guidance_scale": None, "flow_shift": 3.0, "seed": sent.seed}
    _, width, height, rate, frames = _open_mp4(result["media"][0]["data"])
    assert (width, height, rate, len(frames)) == (64, 48, 16, 9)
    assert engine.default_sampling_params_list[0] == FakeDiffusionParams(
        width=64, height=48, extra_args={"flow_shift": 3.0})


def test_the_cosmos3_text_to_video_default_is_the_pipelines():
    # vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py (v0.34.0): COSMOS3_T2V_DEFAULT_NUM_FRAMES = 189.
    assert COSMOS3_T2V_DEFAULT_NUM_FRAMES == 189


@needs_av
@pytest.mark.parametrize("extra_args", [{}, {"num_frames": 1}])
def test_a_video_request_without_num_frames_gets_cosmos3s_189_not_the_params_default_of_1(fake_omni, extra_args):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    defaults = FakeDiffusionParams(width=16, height=16, extra_args=dict(extra_args))
    assert defaults.num_frames == 1  # as OmniDiffusionSamplingParams.num_frames
    engine.default_sampling_params_list = [defaults]
    result = _run(worker.generate("a lighthouse", {"output_modality": "video", "seed": 3}))
    sent = engine.calls[0][1][0]
    assert sent.num_frames == COSMOS3_T2V_DEFAULT_NUM_FRAMES == 189
    assert sent.extra_args.get("num_frames", 189) == 189  # the engine reads extra_args first
    assert defaults.num_frames == 1 and defaults.extra_args == extra_args
    assert result["settings"]["num_frames"] == 189
    _, _, _, _, frames = _open_mp4(result["media"][0]["data"])
    assert len(frames) == 189


@needs_av
def test_request_settings_win_over_engine_default_extra_args(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    defaults = FakeDiffusionParams(extra_args={"flow_shift": 3.0, "num_frames": 5, "frame_rate": 30.0})
    engine.default_sampling_params_list = [defaults]
    result = _run(worker.generate("p", {**VIDEO_PARAMS, "num_frames": 13}))
    sent = engine.calls[0][1][0]
    assert sent.extra_args == {"flow_shift": 7.0, "num_frames": 13, "frame_rate": 12.0}
    assert defaults.extra_args == {"flow_shift": 3.0, "num_frames": 5, "frame_rate": 30.0}
    assert result["settings"]["num_frames"] == 13 and result["settings"]["flow_shift"] == 7.0


@needs_av
def test_frames_past_the_requested_count_are_dropped(fake_omni):
    worker = _ready_worker()
    fake_omni.instances[0].extra_frames = 3  # e.g. the engine rounding up to its VAE's frame grid
    result = _run(worker.generate("p", dict(VIDEO_PARAMS)))
    _, _, _, _, frames = _open_mp4(result["media"][0]["data"])
    assert len(frames) == 9 and result["settings"]["num_frames"] == 9
    _assert_frames_match(frames, fake_video(99, 12, 32, 48)[:, :9], 12)


@needs_av
def test_image_to_video_gives_the_engine_the_text_and_the_png_pixels(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    pixels = np.random.default_rng(3).integers(0, 256, size=(20, 30, 3), dtype=np.uint8)
    png = _png(pixels)
    text_ids = engine.tokenizer.encode("the fox turns its head")
    result = _run(worker.generate(_media_prompt(text_ids, "image", png), dict(VIDEO_PARAMS)))

    (prompt, _given), = engine.calls
    assert prompt["prompt"] == "the fox turns its head" and prompt["modalities"] == ["video"]
    image = prompt["multi_modal_data"]["image"]
    assert image.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(image), pixels)
    assert result["settings"]["condition_sha256"] == hashlib.sha256(png).hexdigest()
    _, width, height, rate, frames = _open_mp4(result["media"][0]["data"])
    assert (width, height, rate, len(frames)) == (48, 32, 12, 9)


@needs_av
@pytest.mark.parametrize("extra", [{}, {"condition_frame_indexes_vision": [0, 2], "condition_video_keep": "last"}])
def test_video_to_video_gives_the_engine_every_frame_and_the_condition_fields(fake_omni, extra):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    source = _engine_u8(fake_video(5, 11, 16, 24))
    mp4 = _reference_mp4(source, 8)
    _, _, _, _, source_frames = _open_mp4(mp4)
    text_ids = engine.tokenizer.encode("continue the shot")
    result = _run(worker.generate(_media_prompt(text_ids, "video", mp4), {**VIDEO_PARAMS, **extra}))

    (prompt, given), = engine.calls
    assert prompt["prompt"] == "continue the shot"
    frames = prompt["multi_modal_data"]["video"]
    assert len(frames) == 11
    for frame, want in zip(frames, source_frames):
        np.testing.assert_array_equal(np.asarray(frame.convert("RGB")), want)
    assert given[0].extra_args == {"flow_shift": 7.0, **extra}
    assert result["settings"]["condition_sha256"] == hashlib.sha256(mp4).hexdigest()


@needs_av
def test_a_tensor_of_media_bytes_and_of_token_ids_is_taken(fake_omni):
    torch = pytest.importorskip("torch")
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    png = _png(np.zeros((8, 8, 3), dtype=np.uint8))
    ids = [*engine.tokenizer.encode("x"), MEDIA_PLACEHOLDER_IDS["image"]]
    prompt = {"prompt_token_ids": torch.tensor(ids),
              "multi_modal_data": {"image": torch.frombuffer(bytearray(png), dtype=torch.uint8)}}
    result = _run(worker.generate(prompt, {"output_modality": "video", "size": "16x16", "num_frames": 2}))
    assert engine.calls[0][0]["prompt"] == "x"
    assert result["settings"]["condition_sha256"] == hashlib.sha256(png).hexdigest()


def _bad_video_cases():
    if av is None or PIL_Image is None:
        return [("p", {})]  # the test is skipped; the cases need PyAV and Pillow to build
    png = _png(np.zeros((8, 8, 3), dtype=np.uint8))
    mp4 = _reference_mp4(np.zeros((3, 16, 16, 3), dtype=np.uint8), 8)
    ids = FakeTokenizer().encode("text")
    image, video = MEDIA_PLACEHOLDER_IDS["image"], MEDIA_PLACEHOLDER_IDS["video"]
    v = {"output_modality": "video"}
    return [
        ("p", {**v, "temperature": 1.0}),
        ("p", {**v, "size": "33x16"}),
        ("p", {**v, "size": "16"}),
        ("p", {**v, "num_frames": 0}),
        ("p", {**v, "num_frames": 2.0}),
        ("p", {**v, "num_frames": True}),
        ("p", {**v, "fps": 0}),
        ("p", {**v, "fps": float("nan")}),
        ("p", {**v, "fps": "24"}),
        ("p", {**v, "num_inference_steps": 0}),
        ("p", {**v, "guidance_scale": "4"}),
        ("p", {**v, "flow_shift": float("inf")}),
        ("p", {**v, "seed": 1.5}),
        ("p", {**v, "condition_frame_indexes_vision": [0]}),
        ("p", {**v, "condition_video_keep": "first"}),
        (_media_prompt(ids, "image", png), {**v, "condition_video_keep": "last"}),
        (_media_prompt(ids, "video", mp4), {**v, "condition_frame_indexes_vision": []}),
        (_media_prompt(ids, "video", mp4), {**v, "condition_frame_indexes_vision": [-1]}),
        (_media_prompt(ids, "video", mp4), {**v, "condition_frame_indexes_vision": [0, 0]}),
        (_media_prompt(ids, "video", mp4), {**v, "condition_frame_indexes_vision": "0,1"}),
        (_media_prompt(ids, "video", mp4), {**v, "condition_video_keep": "middle"}),
        ({"prompt_token_ids": [*ids, image], "multi_modal_data": {"image": [png, png]}}, v),
        ({"prompt_token_ids": [*ids, image, video], "multi_modal_data": {"image": [png], "video": [mp4]}}, v),
        ({"prompt_token_ids": [*ids, image], "multi_modal_data": {"audio": [png]}}, v),
        ({"prompt_token_ids": ids, "multi_modal_data": {"image": [png]}}, v),
        ({"prompt_token_ids": [*ids, video], "multi_modal_data": {"image": [png]}}, v),
        ({"prompt_token_ids": [image], "multi_modal_data": {"image": [png]}}, v),
        ({"prompt_token_ids": [*ids, image], "multi_modal_data": {"image": [b"not an image"]}}, v),
        ({"prompt_token_ids": [*ids, video], "multi_modal_data": {"video": [b"not a video"]}}, v),
        ({"prompt_token_ids": [*ids, image], "multi_modal_data": {"image": [png]}, "extra": 1}, v),
        ([1, 2, 3], v),
        ("", v),
        (None, v),
    ]


@needs_av
@pytest.mark.parametrize("prompt,params", _bad_video_cases())
def test_malformed_video_requests_are_refused_before_the_engine(fake_omni, prompt, params):
    worker = _ready_worker()
    with pytest.raises(ValueError):
        _run(worker.generate(prompt, params))
    assert fake_omni.instances[0].calls == []


@needs_av
def test_an_image_request_still_refuses_a_media_prompt(fake_omni):
    worker = _ready_worker()
    png = _png(np.zeros((8, 8, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        _run(worker.generate(_media_prompt([1001], "image", png), {"output_modality": "image"}))
    assert fake_omni.instances[0].calls == []


@needs_av
def test_encode_mp4_writes_one_h264_stream_of_the_frames():
    frames = _engine_u8(fake_video(1, 4, 16, 32))
    codec, width, height, rate, decoded = _open_mp4(encode_mp4(frames, 24))
    assert (codec, width, height, rate, len(decoded)) == ("h264", 32, 16, 24, 4)
    _assert_frames_match(decoded, fake_video(1, 4, 16, 32), 24)


@needs_av
@pytest.mark.parametrize("shape", ["list", "bare", "frames", "tensor", "request_output"])
def test_the_engine_video_is_read_in_each_output_shape(fake_omni, shape):
    torch = pytest.importorskip("torch")
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    video = fake_video(4, 3, 16, 16)

    async def generate(prompt, request_id="", *, sampling_params_list=None):
        engine.calls.append((prompt, sampling_params_list))
        images = {"list": [video], "bare": video, "frames": list(video[0]),
                  "tensor": [torch.from_numpy(video)], "request_output": None}[shape]
        if shape == "request_output":
            yield SimpleNamespace(images=[], request_output=SimpleNamespace(images=[video]))
        else:
            yield SimpleNamespace(images=images)

    engine.generate = generate
    result = _run(worker.generate("p", {"output_modality": "video", "size": "16x16", "num_frames": 3, "fps": 8}))
    _, width, height, rate, frames = _open_mp4(result["media"][0]["data"])
    assert (width, height, rate, len(frames)) == (16, 16, 8, 3)
    _assert_frames_match(frames, video, 8)


# ---------------------------------------------------------------- video bounds and checks

omni_module = sys.modules["arctic_platform.inference.server.omni_worker"]


def _v2v_request(engine, frames=11, height=16, width=24):
    mp4 = _reference_mp4(_engine_u8(fake_video(5, frames, height, width)), 8)
    return _media_prompt(engine.tokenizer.encode("continue"), "video", mp4)


def _count_decoded(monkeypatch):
    decoded = []
    original = omni_module._rgb_frame

    def counting(frame):
        decoded.append(1)
        return original(frame)

    monkeypatch.setattr(omni_module, "_rgb_frame", counting)
    return decoded


@needs_av
def test_an_over_long_conditioning_video_is_refused_and_decoding_stops_at_the_frame_cap(fake_omni, monkeypatch):
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_VIDEO_FRAMES", 4)
    decoded = _count_decoded(monkeypatch)
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    with pytest.raises(ValueError, match="too long"):
        _run(worker.generate(_v2v_request(engine, frames=40), dict(VIDEO_PARAMS)))
    assert engine.calls == [] and len(decoded) == 4
    assert worker.num_waiting_reqs() == 0


@needs_av
def test_a_conditioning_video_over_the_byte_cap_is_refused_and_decoding_stops_there(fake_omni, monkeypatch):
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_VIDEO_BYTES", 3 * 16 * 24 * 3)
    decoded = _count_decoded(monkeypatch)
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    with pytest.raises(ValueError, match="too long"):
        _run(worker.generate(_v2v_request(engine, frames=30), dict(VIDEO_PARAMS)))
    assert engine.calls == [] and len(decoded) == 3


@needs_av
def test_a_conditioning_video_at_the_caps_is_taken_whole(fake_omni, monkeypatch):
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_VIDEO_FRAMES", 11)
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_VIDEO_BYTES", 11 * 16 * 24 * 3)
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    _run(worker.generate(_v2v_request(engine, frames=11), dict(VIDEO_PARAMS)))
    assert len(engine.calls[0][0]["multi_modal_data"]["video"]) == 11


def _i2v_request(engine, size=8):
    return _media_prompt(engine.tokenizer.encode("x"), "image", _png(np.zeros((size, size, 3), dtype=np.uint8)))


def _free_slots(worker):
    return worker._media_slots._value


@needs_av
@pytest.mark.parametrize("modality", ["image", "video"])
def test_a_replica_holds_at_most_its_slots_of_conditioning_media_and_counts_every_request(
    fake_omni, monkeypatch, modality
):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    holding, peak, waiting = [0], [0], []
    name = "_decode_image" if modality == "image" else "_decode_video"
    original_decode = getattr(omni_module, name)

    def decode(data):
        holding[0] += 1
        peak[0] = max(peak[0], holding[0])
        return original_decode(data)

    monkeypatch.setattr(omni_module, name, decode)
    original_generate = engine.generate

    async def generate(prompt, **kwargs):
        waiting.append(worker.num_waiting_reqs())
        await asyncio.sleep(0.05)
        async for output in original_generate(prompt, **kwargs):
            yield output
        holding[0] -= 1

    engine.generate = generate
    request = _i2v_request if modality == "image" else _v2v_request

    async def many():
        results = await asyncio.gather(*[worker.generate(request(engine), dict(VIDEO_PARAMS)) for _ in range(5)])
        return results, _free_slots(worker)

    results, free = _run(many())
    assert len(results) == 5 and all(r["media"][0]["type"] == "video" for r in results)
    assert peak[0] == omni_module._CONDITION_MEDIA_SLOTS
    assert max(waiting) == 5 and worker.num_waiting_reqs() == 0
    assert free == omni_module._CONDITION_MEDIA_SLOTS


def _gated_engine(engine):
    """The fake engine, waiting on a gate before it answers; counts the calls inside it at once."""
    gate, inside, peak = asyncio.Event(), [0], [0]
    original_generate = engine.generate

    async def generate(prompt, **kwargs):
        engine.calls.append((prompt, kwargs.get("sampling_params_list")))
        inside[0] += 1
        peak[0] = max(peak[0], inside[0])
        try:
            await gate.wait()
            async for output in original_generate(prompt, **kwargs):
                yield output
        finally:
            inside[0] -= 1

    engine.generate = generate
    return gate, peak


async def _until(condition, timeout=5.0):
    for _ in range(int(timeout / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


@needs_av
def test_requests_cancelled_while_waiting_for_a_slot_take_none_and_free_none(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    slots = omni_module._CONDITION_MEDIA_SLOTS

    async def scenario():
        gate, peak = _gated_engine(engine)
        holders = [asyncio.ensure_future(worker.generate(_v2v_request(engine), dict(VIDEO_PARAMS)))
                   for _ in range(slots)]
        await _until(lambda: len(engine.calls) == slots)
        waiters = [asyncio.ensure_future(worker.generate(_v2v_request(engine), dict(VIDEO_PARAMS))) for _ in range(3)]
        await _until(lambda: worker.num_waiting_reqs() == slots + 3)
        for waiter in waiters:
            waiter.cancel()
        assert all(isinstance(r, asyncio.CancelledError)
                   for r in await asyncio.gather(*waiters, return_exceptions=True))
        assert _free_slots(worker) == 0 and worker.num_waiting_reqs() == slots
        gate.set()
        await asyncio.gather(*holders)
        assert _free_slots(worker) == slots and worker.num_waiting_reqs() == 0
        # The limit still holds afterwards.
        engine.calls.clear()
        peak[0] = 0
        await asyncio.gather(*[worker.generate(_v2v_request(engine), dict(VIDEO_PARAMS)) for _ in range(5)])
        return peak[0], _free_slots(worker)

    peak, free = _run(scenario())
    assert 1 <= peak <= slots and free == slots and worker.num_waiting_reqs() == 0


@needs_av
@pytest.mark.parametrize("modality", ["image", "video"])
def test_a_request_cancelled_while_decoding_keeps_its_slot_until_the_decode_finishes(fake_omni, monkeypatch, modality):
    import threading

    worker = _ready_worker()
    engine = fake_omni.instances[0]
    started, finish = threading.Event(), threading.Event()
    name = "_decode_image" if modality == "image" else "_decode_video"
    original_decode = getattr(omni_module, name)

    def slow_decode(data):
        started.set()
        finish.wait(10)
        return original_decode(data)

    monkeypatch.setattr(omni_module, name, slow_decode)
    request = _i2v_request if modality == "image" else _v2v_request
    slots = omni_module._CONDITION_MEDIA_SLOTS

    async def scenario():
        task = asyncio.ensure_future(worker.generate(request(engine), dict(VIDEO_PARAMS)))
        await _until(started.is_set)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        held = (_free_slots(worker), worker.num_waiting_reqs())
        finish.set()
        await _until(lambda: _free_slots(worker) == slots)
        return held

    held = _run(scenario())
    assert held == (slots - 1, 0)
    assert engine.calls == [] and _free_slots(worker) == slots and worker.num_waiting_reqs() == 0


@needs_av
@pytest.mark.parametrize("modality", ["image", "video"])
def test_a_request_cancelled_during_the_engine_call_frees_its_slot(fake_omni, modality):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    request = _i2v_request if modality == "image" else _v2v_request

    async def scenario():
        _gated_engine(engine)  # never opened
        task = asyncio.ensure_future(worker.generate(request(engine), dict(VIDEO_PARAMS)))
        await _until(lambda: len(engine.calls) == 1)
        assert _free_slots(worker) == omni_module._CONDITION_MEDIA_SLOTS - 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return _free_slots(worker), worker.num_waiting_reqs()

    assert _run(scenario()) == (omni_module._CONDITION_MEDIA_SLOTS, 0)


@needs_av
@pytest.mark.parametrize("case", ["engine_error", "bad_video", "bad_image", "image_too_large", "video_too_long"])
def test_an_engine_or_decode_error_frees_the_slot(fake_omni, monkeypatch, case):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_IMAGE_PIXELS", 63)
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_VIDEO_FRAMES", 4)
    ids = engine.tokenizer.encode("x")
    prompt = {
        "engine_error": _v2v_request(engine, frames=3),
        "bad_video": _media_prompt(ids, "video", b"not a video"),
        "bad_image": _media_prompt(ids, "image", b"not an image"),
        "image_too_large": _i2v_request(engine, size=8),
        "video_too_long": _v2v_request(engine, frames=5),
    }[case]
    if case == "engine_error":
        async def generate(prompt, **kwargs):
            engine.calls.append(prompt)
            raise RuntimeError("EngineDeadError")
            yield  # pragma: no cover

        engine.generate = generate

    async def scenario():
        with pytest.raises(RuntimeError if case == "engine_error" else ValueError):
            await worker.generate(prompt, dict(VIDEO_PARAMS))
        return _free_slots(worker), worker.num_waiting_reqs()

    assert _run(scenario()) == (omni_module._CONDITION_MEDIA_SLOTS, 0)
    assert len(engine.calls) == (1 if case == "engine_error" else 0)


@needs_av
def test_a_conditioning_image_over_the_pixel_cap_is_refused_from_its_header(fake_omni, monkeypatch):
    from PIL import ImageFile

    loads = []
    original_load = ImageFile.ImageFile.load

    def counting_load(self, *args, **kwargs):
        loads.append(self.size)
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(ImageFile.ImageFile, "load", counting_load)
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_IMAGE_PIXELS", 8 * 8 - 1)
    with pytest.raises(ValueError, match="too large"):
        _run(worker.generate(_i2v_request(engine, size=8), dict(VIDEO_PARAMS)))
    assert loads == [] and engine.calls == []
    monkeypatch.setattr(omni_module, "_MAX_CONDITION_IMAGE_PIXELS", 8 * 8)
    _run(worker.generate(_i2v_request(engine, size=8), dict(VIDEO_PARAMS)))
    assert loads and set(loads) == {(8, 8)} and len(engine.calls) == 1


@needs_av
def test_decoding_and_encoding_run_off_the_event_loop_and_count_as_load(fake_omni, monkeypatch):
    import threading

    seen = {}
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    for name in ("_decode_image", "_finish_video"):
        original = getattr(omni_module, name)

        def wrapped(*args, _name=name, _original=original):
            seen[_name] = (threading.current_thread() is threading.main_thread(), worker.num_waiting_reqs())
            return _original(*args)

        monkeypatch.setattr(omni_module, name, wrapped)
    png = _png(np.zeros((8, 8, 3), dtype=np.uint8))
    _run(worker.generate(_media_prompt(engine.tokenizer.encode("x"), "image", png), dict(VIDEO_PARAMS)))
    assert seen == {"_decode_image": (False, 1), "_finish_video": (False, 1)}
    assert worker.num_waiting_reqs() == 0


@needs_av
@pytest.mark.parametrize("defaults", [FakeDiffusionParams(width=63, height=48), FakeDiffusionParams(width=0)])
def test_a_default_size_an_mp4_cannot_take_is_refused_before_the_engine(fake_omni, defaults):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    engine.default_sampling_params_list = [defaults]
    with pytest.raises(ValueError, match="width and height"):
        _run(worker.generate("p", {"output_modality": "video"}))
    assert engine.calls == []
    # The request's own size still wins over such a default.
    result = _run(worker.generate("p", {"output_modality": "video", "size": "16x16", "num_frames": 2}))
    assert result["settings"]["size"] == "16x16"


@needs_av
@pytest.mark.parametrize("returned", [(9, 32, 46), (9, 30, 48), (8, 32, 48)])
def test_engine_frames_of_another_size_or_too_few_are_refused(fake_omni, returned):
    worker = _ready_worker()
    engine = fake_omni.instances[0]

    async def generate(prompt, request_id="", *, sampling_params_list=None):
        engine.calls.append((prompt, sampling_params_list))
        yield SimpleNamespace(images=[fake_video(1, *returned)])

    engine.generate = generate
    with pytest.raises(RuntimeError, match="returned"):
        _run(worker.generate("p", dict(VIDEO_PARAMS)))
    assert worker.num_waiting_reqs() == 0


class _Sent(Exception):
    """Raised by a stand-in engine once it has seen the params, so the test stops before generating."""


def _sent_params(worker, engine, prompt, request):
    """The params the worker gives the engine for *request*."""

    async def generate(prompt, request_id="", *, sampling_params_list=None):
        engine.calls.append((prompt, sampling_params_list))
        raise _Sent
        yield

    engine.generate = generate
    with pytest.raises(_Sent):
        _run(worker.generate(prompt, request))
    return engine.calls[-1][1][0]


def _edge_model(tmp_path):
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"backbone_type": COSMOS3_EDGE_BACKBONE_TYPE}))
    return str(tmp_path)


def test_a_video_the_request_does_not_size_gets_cosmos3s_default_size_and_steps(fake_omni):
    worker = _ready_worker()
    sent = _sent_params(worker, fake_omni.instances[0], "p", {"output_modality": "video", "num_frames": 9})
    assert (sent.width, sent.height, sent.num_inference_steps) == (1280, 720, 35)


@pytest.mark.parametrize("modality, size", [("image", (640, 640)), ("video", (832, 480))])
def test_a_cosmos3_edge_model_gets_its_own_default_size(fake_omni, tmp_path, modality, size):
    worker = _ready_worker(model=_edge_model(tmp_path))
    request = {"output_modality": modality, **({"num_frames": 9} if modality == "video" else {})}
    sent = _sent_params(worker, fake_omni.instances[0], "p", request)
    assert (sent.width, sent.height) == size


def test_the_default_sizes_and_steps_are_cosmos3s():
    pipeline = pytest.importorskip("vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3")
    assert COSMOS3_T2I_DEFAULT_SIZE == (pipeline.COSMOS3_T2I_DEFAULT_WIDTH, pipeline.COSMOS3_T2I_DEFAULT_HEIGHT)
    assert COSMOS3_T2V_DEFAULT_SIZE == (pipeline.COSMOS3_T2V_DEFAULT_WIDTH, pipeline.COSMOS3_T2V_DEFAULT_HEIGHT)
    assert COSMOS3_EDGE_T2I_DEFAULT_SIZE == (
        pipeline.COSMOS3_EDGE_T2I_DEFAULT_WIDTH, pipeline.COSMOS3_EDGE_T2I_DEFAULT_HEIGHT)
    assert COSMOS3_EDGE_T2V_DEFAULT_SIZE == (
        pipeline.COSMOS3_EDGE_T2V_DEFAULT_WIDTH, pipeline.COSMOS3_EDGE_T2V_DEFAULT_HEIGHT)
    assert COSMOS3_T2I_DEFAULT_NUM_INFERENCE_STEPS == pipeline.COSMOS3_T2I_DEFAULT_NUM_INFERENCE_STEPS
    assert COSMOS3_T2V_DEFAULT_NUM_INFERENCE_STEPS == pipeline.COSMOS3_T2V_DEFAULT_NUM_INFERENCE_STEPS
    assert COSMOS3_EDGE_BACKBONE_TYPE == pipeline.COSMOS3_EDGE_BACKBONE_TYPE


@pytest.mark.parametrize(
    "media, size", [((1280, 720), (1280, 720)), ((720, 1280), (720, 1280)), ((1000, 1000), (960, 960)),
                    ((200, 100), (1344, 672))],
)
def test_a_conditioned_video_is_sized_from_its_media_as_cosmos3_sizes_it(media, size):
    assert conditioned_size(*media) == size
    assert size[0] % 16 == 0 and size[1] % 16 == 0 and size[0] * size[1] <= COSMOS3_CONDITIONED_AREA


def _wide_image_prompt(engine):
    png = _png(np.zeros((100, 200, 3), dtype=np.uint8))
    return _media_prompt(engine.tokenizer.encode("the fox turns its head"), "image", png)


def test_an_image_conditioned_video_without_a_size_gets_the_size_cosmos3_derives_from_the_image(fake_omni):
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    sent = _sent_params(worker, engine, _wide_image_prompt(engine), {"output_modality": "video", "num_frames": 9})
    assert (sent.width, sent.height, sent.num_inference_steps) == (1344, 672, 35)


def test_a_conditioned_size_over_the_cap_is_refused_before_the_engine_and_frees_its_slot(fake_omni):
    worker = _limited_worker(max_pixels_per_frame=900_000)
    engine = fake_omni.instances[0]
    prompt = _wide_image_prompt(engine)

    async def refused_three_times():
        for _ in range(3):
            with pytest.raises(ValueError, match="size 1344x672 is 903168 pixels per frame, over"):
                await worker.generate(prompt, {"output_modality": "video", "num_frames": 9})
        return worker._media_slots._value

    assert _run(refused_three_times()) == 2
    assert engine.calls == []


# ---------------------------------------------------------------- video generation limits


def _video_request(**settings):
    return {**VIDEO_PARAMS, **settings}


@needs_av
@pytest.mark.parametrize("size, allowed", [("48x32", True), ("50x32", False), ("48x34", False)])
def test_a_video_over_the_pixel_cap_is_refused_before_the_engine(fake_omni, size, allowed):
    worker = _limited_worker(max_pixels_per_frame=48 * 32)
    if allowed:
        assert _run(worker.generate("p", _video_request(size=size)))["settings"]["size"] == size
        return
    with pytest.raises(ValueError, match="generation_limits.max_pixels_per_frame"):
        _run(worker.generate("p", _video_request(size=size)))
    assert fake_omni.instances[0].calls == []


@needs_av
@pytest.mark.parametrize("frames, allowed", [(253, True), (254, False)])
def test_a_video_over_the_default_frame_cap_is_refused_before_the_engine(fake_omni, frames, allowed):
    worker = _limited_worker()
    request = _video_request(size="16x16", num_frames=frames, num_inference_steps=1)
    if allowed:
        assert _run(worker.generate("p", request))["settings"]["num_frames"] == frames
        return
    with pytest.raises(ValueError, match="num_frames 254 is over this job's cap of 253"):
        _run(worker.generate("p", request))
    assert fake_omni.instances[0].calls == []


@needs_av
@pytest.mark.parametrize("frames, allowed", [(9, True), (10, False)])
def test_a_video_over_a_configured_frame_cap_is_refused_before_the_engine(fake_omni, frames, allowed):
    worker = _limited_worker(max_num_frames=9)
    if allowed:
        assert _run(worker.generate("p", _video_request(num_frames=frames)))["settings"]["num_frames"] == frames
        return
    with pytest.raises(ValueError, match="generation_limits.max_num_frames"):
        _run(worker.generate("p", _video_request(num_frames=frames)))
    assert fake_omni.instances[0].calls == []


@needs_av
@pytest.mark.parametrize("steps, allowed", [(100, True), (101, False)])
def test_a_video_over_the_step_cap_is_refused_before_the_engine(fake_omni, steps, allowed):
    worker = _limited_worker()
    if allowed:
        result = _run(worker.generate("p", _video_request(num_inference_steps=steps)))
        assert result["settings"]["num_inference_steps"] == steps
        return
    with pytest.raises(ValueError, match="generation_limits.max_num_inference_steps"):
        _run(worker.generate("p", _video_request(num_inference_steps=steps)))
    assert fake_omni.instances[0].calls == []


@needs_av
@pytest.mark.parametrize("cap, allowed", [(189, True), (188, False)])
def test_the_default_frame_count_of_a_request_without_num_frames_is_capped_too(fake_omni, cap, allowed):
    worker = _limited_worker(max_num_frames=cap)
    fake_omni.instances[0].default_sampling_params_list = [FakeDiffusionParams(width=16, height=16)]
    request = {"output_modality": "video", "seed": 1, "num_inference_steps": 1}
    if allowed:
        assert _run(worker.generate("p", request))["settings"]["num_frames"] == 189
        return
    with pytest.raises(ValueError, match="num_frames 189 is over this job's cap of 188"):
        _run(worker.generate("p", request))
    assert fake_omni.instances[0].calls == []


# ---------------------------------------------------------------- policy sync (weight_format='lora')


_EXTENSION = "arctic_platform.generation.sampler_sync.Cosmos3PolicySyncExtension"
_LORA = {"peft_type": "Lora", "r": 32, "lora_alpha": 64, "target_modules": ["q_proj_moe_gen"]}


def _sync_worker(model="/models/cosmos3", **extra):
    worker = OmniWorkerClass()
    _run(worker.initialize({"model": str(model), "tensor_parallel_size": 1, **extra}, None, "m0"))
    return worker


def _model(tmp_path, name, **files):
    """A local model directory holding ``files`` (file name -> JSON content)."""
    import json

    path = tmp_path / name
    path.mkdir()
    for file_name, content in files.items():
        (path / file_name).write_text(json.dumps(content))
    return path


@pytest.fixture
def cosmos3_model(tmp_path):
    return _model(tmp_path, "cosmos3", **{"config.json": {"model_type": "cosmos3_omni"}})


def _sync(worker, engine_only=False):
    return _run(worker.sync_lora_weights_broadcast(
        "10.0.0.1", 29500, rank_offset=1, world_size=3, lora_int_id=7, lora_name="policy", lora_config=_LORA,
        bucket_size=1024, engine_only=engine_only, staging="cpu", evict_first=True,
    ))


def test_the_policy_sync_names_match_the_extension():
    from arctic_platform.generation import sampler_sync
    from arctic_platform.inference.server import omni_worker

    assert omni_worker._POLICY_SYNC_EXTENSION == sampler_sync.EXTENSION_QUALNAME == _EXTENSION
    assert omni_worker._POLICY_SYNC_METHOD == sampler_sync.SYNC_METHOD
    assert omni_worker._FULL_SYNC_METHOD == sampler_sync.FULL_SYNC_METHOD


class _LoRARequest:
    """``vllm.lora.request.LoRARequest`` (re-exported by ``vllm_omni.lora.request``): name, id, path."""

    def __init__(self, lora_name, lora_int_id, lora_path):
        self.lora_name, self.lora_int_id, self.lora_path = lora_name, lora_int_id, lora_path


@pytest.fixture
def fake_lora(fake_omni, monkeypatch):
    lora = types.ModuleType("vllm_omni.lora")
    lora.__path__ = []
    request = types.ModuleType("vllm_omni.lora.request")
    request.LoRARequest = _LoRARequest
    monkeypatch.setitem(sys.modules, "vllm_omni.lora", lora)
    monkeypatch.setitem(sys.modules, "vllm_omni.lora.request", request)
    return fake_omni


def _writing_rpc(engine, **result):
    """The diffusion worker's side: write the adapter into the directory the call names, return its result."""
    def rpc(method, args):
        adapter_dir = args[7]
        if adapter_dir is not None:
            os.makedirs(adapter_dir, exist_ok=True)
            with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as handle:
                handle.write("{}")
        return [[{"status": "ok", "rank": 1, "weight_format": "lora", "adapter_path": adapter_dir, **result}]]
    engine.rpc_results = rpc


def test_a_sync_receives_on_the_diffusion_worker_and_loads_a_runtime_lora(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    assert engine.kwargs["worker_extension_cls"] == _EXTENSION
    _writing_rpc(engine, recv_l2_sq=2.5, num_modules=7)

    result = _sync(worker)

    rpc, add = engine.calls
    assert rpc[0] == "rpc" and rpc[1]["method"] == "sync_cosmos3_lora_broadcast"
    adapter_dir = rpc[1]["args"][7]
    assert rpc[1]["args"] == ("10.0.0.1", 29500, 1, 3, _LORA, 1024, False, adapter_dir)
    assert add[0] == "add_lora"
    request = add[1]
    assert (request.lora_name, request.lora_int_id, request.lora_path) == ("policy-1", 1, adapter_dir)
    assert result["status"] == "ok" and result["recv_l2_sq"] == 2.5 and result["num_modules"] == 7
    assert (result["lora_int_id"], result["lora_name"], result["served_lora_int_id"]) == (7, "policy", 1)
    assert result["lora_added"] is True and result["previous_lora_removed"] is None


def test_generate_calls_carry_the_synced_policy_and_none_before_it(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _run(worker.generate("a cat", {"output_modality": "image"}))
    assert getattr(engine.calls[-1][1][0], "lora_request", None) is None
    _writing_rpc(engine)
    _sync(worker)
    _run(worker.generate("a cat", {"output_modality": "image"}))
    params = engine.calls[-1][1][0]
    assert params.lora_request.lora_int_id == 1 and params.lora_scale == 1.0
    assert getattr(engine.default_sampling_params_list[0], "lora_request", None) is None, "defaults unchanged"


def test_each_sync_loads_a_fresh_adapter_id_and_removes_the_previous_one(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _writing_rpc(engine)
    _sync(worker)
    first_dir = engine.loras[1].lora_path
    engine.calls.clear()
    result = _sync(worker)

    assert [call[0] for call in engine.calls] == ["rpc", "add_lora", "remove_lora"]
    assert engine.calls[2][1] == 1 and sorted(engine.loras) == [2]
    assert result["served_lora_int_id"] == 2 and result["previous_lora_removed"] is True
    assert not os.path.exists(first_dir), "the replaced adapter directory is deleted"
    assert os.path.exists(engine.loras[2].lora_path)
    worker.shutdown()
    assert not os.path.exists(engine.loras[2].lora_path), "shutdown deletes the served adapter directory"


def test_both_replicas_of_a_two_gpu_job_take_the_sync_into_their_own_engine(fake_lora):
    """n_gpus 2 with TP 1 is two replicas; ReplicaPool calls each one's worker with rank_offset 1 + i
    (replica_pool.py, ``build_tasks``): each joins the group at its own rank and serves its own adapter copy."""
    workers = [_sync_worker(worker_extension_cls=_EXTENSION) for _ in range(2)]
    for engine in fake_lora.instances:
        _writing_rpc(engine)
    results = [
        _run(worker.sync_lora_weights_broadcast(
            "10.0.0.1", 29500, rank_offset=1 + i, world_size=3, lora_int_id=7, lora_name="policy", lora_config=_LORA,
        ))
        for i, worker in enumerate(workers)
    ]
    rpc_args = [engine.calls[0][1]["args"] for engine in fake_lora.instances]
    assert [args[2] for args in rpc_args] == [1, 2] and all(args[3] == 3 for args in rpc_args)
    assert rpc_args[0][7] != rpc_args[1][7], "each replica writes its own adapter directory"
    assert all(result["status"] == "ok" and result["lora_added"] for result in results)
    for worker, engine in zip(workers, fake_lora.instances):
        _run(worker.generate("a cat", {"output_modality": "image"}))
        assert engine.calls[-1][1][0].lora_request.lora_path == engine.loras[1].lora_path


def test_an_adapter_the_engine_does_not_load_fails_the_sync_and_keeps_the_previous_policy(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _writing_rpc(engine)
    _sync(worker)
    engine.add_lora_result = False
    with pytest.raises(RuntimeError, match="add_lora returned False"):
        _sync(worker)
    assert sorted(engine.loras) == [1]
    adapter_dir = engine.calls[-1][1].lora_path
    assert not os.path.exists(adapter_dir), "the refused adapter directory is deleted"
    _run(worker.generate("a cat", {"output_modality": "image"}))
    assert engine.calls[-1][1][0].lora_request.lora_int_id == 1


def test_an_engine_only_sync_joins_the_group_and_installs_nothing(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    engine.rpc_results = [{"status": "engine_ready", "rank": 1, "world_size": 3}]
    result = _sync(worker, engine_only=True)
    assert result == {"status": "engine_ready", "rank": 1, "world_size": 3}
    assert engine.calls == [("rpc", {"method": "sync_cosmos3_lora_broadcast",
                                     "args": ("10.0.0.1", 29500, 1, 3, _LORA, 1024, True, None)})]


def test_an_engine_without_the_extension_refuses_a_sync(fake_lora):
    worker = _sync_worker()
    with pytest.raises(RuntimeError, match="takes no LoRA weight sync"):
        _sync(worker)
    assert fake_lora.instances[0].calls == []


@pytest.mark.parametrize("results", [
    [[{"todo": True}]],
    [[{"status": "error"}]],
    [[{"status": "engine_ready"}]],
    [[{"status": "ok"}, {"status": "ok"}]],
    [],
])
def test_a_sync_the_diffusion_worker_did_not_finish_is_refused_and_loads_nothing(fake_lora, results):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    engine.rpc_results = results
    with pytest.raises(RuntimeError, match="policy sync"):
        _sync(worker)
    assert [call[0] for call in engine.calls] == ["rpc"]
    assert not os.path.exists(engine.calls[0][1]["args"][7])


def test_pause_resume_and_prefix_reset_around_a_sync(fake_omni):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_omni.instances[0]
    assert _run(worker.pause_generation(mode="keep", clear_cache=False)) == {"status": "paused", "mode": "keep"}
    assert _run(worker.reset_prefix_cache(30.0, 0.1))["reset_ok"] is True
    assert _run(worker.resume_generation()) == {"status": "resumed"}
    assert engine.calls == [("pause", {"mode": "keep", "clear_cache": False}), ("resume", {})]


@pytest.mark.parametrize("job", [{"lora_peft_config": _LORA}, {"enable_lora": True}])
def test_a_lora_job_starts_the_engine_with_the_policy_sync_extension_and_syncs(fake_lora, cosmos3_model, job):
    worker = _sync_worker(cosmos3_model, **job)
    engine = fake_lora.instances[0]
    assert engine.kwargs["worker_extension_cls"] == _EXTENSION
    assert "lora_peft_config" not in engine.kwargs, "a job setting, not an engine arg"
    _writing_rpc(engine)
    assert _sync(worker)["status"] == "ok"
    assert sorted(engine.loras) == [1]


def test_a_cosmos3_model_directory_also_gets_the_extension(fake_lora, tmp_path):
    model = _model(tmp_path, "model-dir", **{"model_index.json": {"_class_name": "Cosmos3OmniPipeline"}})
    _sync_worker(model, lora_peft_config=_LORA)
    assert fake_lora.instances[0].kwargs["worker_extension_cls"] == _EXTENSION


_WAN = {"model_index.json": {"_class_name": "WanPipeline"}}
_WAN_TI2V = {"model_index.json": {"_class_name": "WanPipeline", "expand_timesteps": True}}
_QWEN_IMAGE = {"model_index.json": {"_class_name": "QwenImagePipeline"}}


@pytest.mark.parametrize("files", [_WAN, _QWEN_IMAGE])
def test_a_wan_or_qwen_image_model_also_gets_the_extension(fake_lora, tmp_path, files):
    _sync_worker(_model(tmp_path, "diffusers", **files), lora_peft_config=_LORA)
    assert fake_lora.instances[0].kwargs["worker_extension_cls"] == _EXTENSION


def _full_sync(worker, **kwargs):
    return _run(worker.sync_weights_broadcast("10.0.0.1", 29500, rank_offset=1, world_size=2, bucket_size=1024, **kwargs))


@pytest.mark.parametrize("files", [_WAN, _QWEN_IMAGE])
def test_a_wan_or_qwen_image_model_without_lora_takes_full_weights(fake_lora, tmp_path, files):
    worker = _sync_worker(_model(tmp_path, "diffusers", **files))
    engine = fake_lora.instances[0]
    assert engine.kwargs["worker_extension_cls"] == _EXTENSION
    engine.rpc_results = lambda method, args: [[{"status": "engine_ready" if args[5] else "ok", "recv_l2_sq": 2.5}]]
    assert _full_sync(worker, engine_only=True)["status"] == "engine_ready"
    assert _full_sync(worker)["recv_l2_sq"] == 2.5
    assert [call[1]["method"] for call in engine.calls] == ["sync_diffusers_weights_broadcast"] * 2
    assert engine.calls[1][1]["args"] == ("10.0.0.1", 29500, 1, 2, 1024, False)
    with pytest.raises(ValueError, match="weight_format='vllm'"):
        _full_sync(worker, weight_format="hf")
    with pytest.raises(RuntimeError, match="without a LoRA policy"):
        _sync(worker)


def test_full_weights_are_refused_by_a_lora_sampler_and_by_cosmos3(fake_lora, cosmos3_model, tmp_path):
    lora = _sync_worker(_model(tmp_path, "wan", **_WAN), lora_peft_config=_LORA)
    with pytest.raises(RuntimeError, match="serves a LoRA policy"):
        _full_sync(lora)
    for kwargs in ({}, {"lora_peft_config": _LORA}):
        with pytest.raises(RuntimeError, match="takes no full-weight sync"):
            _full_sync(_sync_worker(cosmos3_model, **kwargs))
    assert not [call for engine in fake_lora.instances for call in engine.calls if call[0] == "rpc"]


@pytest.mark.parametrize("files,size,frames", [(_WAN, (832, 480), 81), (_WAN_TI2V, (1280, 704), 121)])
def test_a_wan_video_request_gets_wans_defaults(fake_omni, tmp_path, files, size, frames):
    worker = _sync_worker(_model(tmp_path, "wan", **files))
    engine = fake_omni.instances[0]
    _run(worker.generate("a lighthouse", {"output_modality": "video"}))
    sent = engine.calls[-1][1][0]
    assert (sent.width, sent.height, sent.num_frames, sent.num_inference_steps) == (*size, frames, 50)
    with pytest.raises(ValueError, match="takes a text prompt"):
        _run(worker.generate({"prompt_token_ids": [1], "multi_modal_data": {}}, {"output_modality": "video"}))


def test_a_qwen_image_request_gets_its_defaults_and_no_video(fake_omni, tmp_path):
    worker = _sync_worker(_model(tmp_path, "qwen", **_QWEN_IMAGE))
    _run(worker.generate("a cat", {"output_modality": "image"}))
    sent = fake_omni.instances[0].calls[-1][1][0]
    assert (sent.width, sent.height, sent.num_inference_steps) == (1024, 1024, 50)
    with pytest.raises(ValueError, match="generates images"):
        _run(worker.generate("a cat", {"output_modality": "video"}))


@pytest.mark.parametrize("asked, scale, negative", [({}, 4.0, " "), ({"guidance_scale": 2.5}, 2.5, " "),
                                                    ({"guidance_scale": 1.0}, 1.0, None)])
def test_qwen_image_guidance_is_its_true_cfg_scale(fake_omni, tmp_path, asked, scale, negative):
    worker = _sync_worker(_model(tmp_path, "qwen", **_QWEN_IMAGE))
    engine, prompts = fake_omni.instances[0], []
    generate = engine.generate
    engine.generate = lambda prompt, **kwargs: prompts.append(prompt) or generate(prompt, **kwargs)
    result = _run(worker.generate("a cat", {"output_modality": "image", **asked}))
    assert engine.calls[-1][1][0].true_cfg_scale == scale and prompts[0].get("negative_prompt") == negative
    assert result["settings"]["guidance_scale"] == scale


@pytest.mark.parametrize("job", [{"lora_peft_config": _LORA}, {"enable_lora": True}])
@pytest.mark.parametrize("files", [
    {"model_index.json": {"_class_name": "FluxPipeline"}},
    {"config.json": {"model_type": "qwen3_vl"}},
    {},
])
def test_a_lora_job_on_another_local_model_without_the_extension_is_refused_at_initialize(
    fake_lora, tmp_path, files, job
):
    model = _model(tmp_path, "other", **files)
    worker = OmniWorkerClass()
    with pytest.raises(ValueError, match=f"worker_extension_cls='{_EXTENSION}'.*is not one") as raised:
        _run(worker.initialize({"model": str(model), "tensor_parallel_size": 1, **job}, None, "m0"))
    assert repr(str(model)) in str(raised.value)
    assert fake_lora.instances == [] and worker.engine is None


@pytest.mark.parametrize("job", [{"lora_peft_config": _LORA}, {"enable_lora": True}])
def test_a_lora_job_on_a_hub_name_without_the_extension_is_refused_at_initialize(fake_lora, job):
    worker = OmniWorkerClass()
    with pytest.raises(ValueError, match=(
        r"serves a LoRA policy \(inference peft_config or enable_lora\), so its weight syncs need "
        f"extra_engine_kwargs.worker_extension_cls='{_EXTENSION}'.*'org/cosmos3-model' is not one"
    )):
        _run(worker.initialize({"model": "org/cosmos3-model", "tensor_parallel_size": 1, **job}, None, "m0"))
    assert fake_lora.instances == [] and worker.engine is None


def test_a_lora_job_on_a_hub_name_that_sets_the_extension_starts_and_syncs(fake_lora):
    worker = _sync_worker("org/cosmos3-model", lora_peft_config=_LORA, worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    assert engine.kwargs["worker_extension_cls"] == _EXTENSION
    _writing_rpc(engine)
    assert _sync(worker)["status"] == "ok"


def test_a_lora_job_with_another_extension_is_refused_at_initialize(fake_lora, cosmos3_model):
    other = "some.other.Extension"
    worker = OmniWorkerClass()
    with pytest.raises(ValueError, match=f"worker_extension_cls='{other}'.*worker_extension_cls='{_EXTENSION}'"):
        _run(worker.initialize(
            {"model": str(cosmos3_model), "tensor_parallel_size": 1, "lora_peft_config": _LORA,
             "worker_extension_cls": other},
            None,
            "m0",
        ))
    assert fake_lora.instances == []


def test_another_extension_without_lora_starts_and_the_sync_refusal_names_the_kwarg(fake_lora, cosmos3_model):
    other = "some.other.Extension"
    worker = _sync_worker(cosmos3_model, worker_extension_cls=other)
    engine = fake_lora.instances[0]
    assert engine.kwargs["worker_extension_cls"] == other
    with pytest.raises(
        RuntimeError,
        match=f"worker_extension_cls='{other}'.*'{_EXTENSION}' \\(the default for a local Cosmos3 checkpoint",
    ):
        _sync(worker)
    assert engine.calls == []


def test_a_job_without_lora_starts_no_extension_and_the_refusal_says_so(fake_lora):
    worker = _sync_worker()
    assert "worker_extension_cls" not in fake_lora.instances[0].kwargs
    with pytest.raises(RuntimeError, match="without the engine kwarg worker_extension_cls"):
        _sync(worker)


@pytest.mark.parametrize("mode", ["abort", "wait"])
def test_pause_refuses_every_mode_but_keep(fake_omni, mode):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    with pytest.raises(ValueError, match="only with mode='keep'"):
        _run(worker.pause_generation(mode=mode))
    assert fake_omni.instances[0].calls == []


def test_a_failed_sync_never_hands_its_id_to_the_next_one(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _writing_rpc(engine)
    assert _sync(worker)["served_lora_int_id"] == 1
    engine.add_lora_result = False
    with pytest.raises(RuntimeError, match="add_lora returned False"):
        _sync(worker)
    refused = engine.calls[-1][1]
    assert refused.lora_int_id == 2
    engine.add_lora_result = True
    result = _sync(worker)
    assert result["served_lora_int_id"] == 3 and sorted(engine.loras) == [3]


@pytest.mark.parametrize("modality", ["image", pytest.param("video", marks=needs_av)])
def test_a_request_queued_across_a_sync_keeps_its_adapter_until_it_ends(fake_lora, modality):
    """Pause (keep), sync, resume with a request already in the engine: the request still carries the old adapter
    when it runs, so that adapter is removed, and its directory deleted, only once the request has finished."""
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _writing_rpc(engine)
    _sync(worker)
    first_dir = engine.loras[1].lora_path

    async def scenario():
        gate, _ = _gated_engine(engine)
        if modality == "image":
            request = asyncio.ensure_future(worker.generate("a cat", {"output_modality": "image"}))
        else:
            request = asyncio.ensure_future(worker.generate(_i2v_request(engine), dict(VIDEO_PARAMS)))
        await _until(lambda: any(isinstance(call[0], dict) and "prompt" in call[0] for call in engine.calls))
        carried = next(call for call in engine.calls if isinstance(call[0], dict) and "prompt" in call[0])[1][0]
        assert carried.lora_request.lora_int_id == 1
        assert (await worker.pause_generation(mode="keep"))["status"] == "paused"
        result = await worker.sync_lora_weights_broadcast(
            "10.0.0.1", 29500, rank_offset=1, world_size=3, lora_int_id=7, lora_name="policy", lora_config=_LORA,
        )
        await worker.resume_generation()
        assert result["served_lora_int_id"] == 2 and result["previous_lora_in_flight"] == 1
        assert result["previous_lora_removed"] is None
        assert sorted(engine.loras) == [1, 2] and os.path.exists(first_dir), "kept while the request holds it"
        gate.set()
        await request
        assert sorted(engine.loras) == [2] and not os.path.exists(first_dir), "removed once the request ended"
        assert ("remove_lora", 1) in engine.calls
        engine.calls.clear()
        await worker.generate("a cat", {"output_modality": "image"})
        return engine.calls[-1][1][0].lora_request.lora_int_id

    assert _run(scenario()) == 2
    assert worker._lora_inflight == {} and worker._lora_retired == {}


def test_a_request_that_fails_or_is_cancelled_still_releases_its_adapter(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _writing_rpc(engine)
    _sync(worker)
    first_dir = engine.loras[1].lora_path

    async def scenario():
        _gated_engine(engine)
        request = asyncio.ensure_future(worker.generate("a cat", {"output_modality": "image"}))
        await _until(lambda: worker._lora_inflight.get(1) == 1)
        await worker.sync_lora_weights_broadcast(
            "10.0.0.1", 29500, rank_offset=1, world_size=3, lora_int_id=7, lora_name="policy", lora_config=_LORA,
        )
        assert os.path.exists(first_dir)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    _run(scenario())
    assert sorted(engine.loras) == [2] and not os.path.exists(first_dir)
    assert worker._lora_inflight == {} and worker._lora_retired == {}


def test_shutdown_deletes_an_adapter_directory_a_request_still_held(fake_lora):
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _writing_rpc(engine)
    _sync(worker)
    first_dir = engine.loras[1].lora_path

    async def scenario():
        _gated_engine(engine)
        request = asyncio.ensure_future(worker.generate("a cat", {"output_modality": "image"}))
        await _until(lambda: worker._lora_inflight.get(1) == 1)
        await worker.sync_lora_weights_broadcast(
            "10.0.0.1", 29500, rank_offset=1, world_size=3, lora_int_id=7, lora_name="policy", lora_config=_LORA,
        )
        second_dir = engine.loras[2].lora_path
        worker.shutdown()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        return second_dir

    second_dir = _run(scenario())
    assert not os.path.exists(first_dir) and not os.path.exists(second_dir)


@pytest.mark.parametrize("outcome", ["finishes", "fails"])
def test_a_failing_adapter_removal_does_not_change_the_requests_outcome(fake_lora, outcome, caplog):
    """The last request holding a replaced adapter removes it on its way out; a remove_lora that raises is logged,
    the directory is still deleted, and the request returns (or raises its own error) as it would have."""
    worker = _sync_worker(worker_extension_cls=_EXTENSION)
    engine = fake_lora.instances[0]
    _writing_rpc(engine)
    _sync(worker)
    first_dir = engine.loras[1].lora_path

    async def remove_lora(adapter_id):
        raise RuntimeError("remove_lora broke")

    async def scenario():
        gate, _ = _gated_engine(engine)
        request = asyncio.ensure_future(worker.generate("a cat", {"output_modality": "image"}))
        await _until(lambda: worker._lora_inflight.get(1) == 1)
        await worker.sync_lora_weights_broadcast(
            "10.0.0.1", 29500, rank_offset=1, world_size=3, lora_int_id=7, lora_name="policy", lora_config=_LORA,
        )
        engine.remove_lora = remove_lora
        if outcome == "fails":
            engine.dead = True
        gate.set()
        return await asyncio.gather(request, return_exceptions=True)

    with caplog.at_level("WARNING"):
        (result,) = _run(scenario())
    if outcome == "finishes":
        assert isinstance(result, dict) and not isinstance(result, BaseException)
    else:
        assert isinstance(result, RuntimeError) and "EngineDeadError" in str(result)
    assert not os.path.exists(first_dir)
    assert "removing the replaced LoRA adapter 1 failed" in caplog.text
    assert worker._lora_inflight == {} and worker._lora_retired == {}


class _HttpBackend:
    """Stands in for the HTTP app's backend: returns the given results for any prompts."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.results

    async def shutdown(self):
        pass


def _post_generate(monkeypatch, results):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    backend = _HttpBackend(results)
    monkeypatch.setattr(api, "backend", backend)
    with TestClient(api.app) as client:
        response = client.post("/generate", json={"prompts": ["a red cube"], "sampling_params": {}})
    return response, backend


def test_the_http_endpoint_returns_image_and_video_bytes_as_base64(fake_omni, monkeypatch):
    image = _run(_ready_worker().generate("a lighthouse", {"output_modality": "image"}))
    video = {"text": "", "token_ids": [], "media": [{"type": "video", "format": "mp4", "data": b"\x00\x00\x00\x18ftypmp42"}]}

    response, backend = _post_generate(monkeypatch, [image, video])

    assert response.status_code == 200
    items = [result["media"][0] for result in response.json()["results"]]
    assert [item["encoding"] for item in items] == ["base64", "base64"]
    assert [base64.b64decode(item["data"]) for item in items] == [image["media"][0]["data"], b"\x00\x00\x00\x18ftypmp42"]
    assert image["media"][0]["data"][:8] == b"\x89PNG\r\n\x1a\n", "the backend's result keeps its bytes"
    assert backend.calls[0]["prompts"] == ["a red cube"]


def test_the_http_endpoint_returns_text_results_as_they_were(monkeypatch):
    text = {"text": "hello", "token_ids": [1, 2], "finish_reason": "stop"}

    response, _ = _post_generate(monkeypatch, [text, None])

    assert response.status_code == 200
    assert response.json()["results"] == [text, None]


def _save_text_tokenizer(model_dir):
    """A word-level tokenizer in ``model_dir/text_tokenizer``, as a Cosmos3 checkpoint holds one; the ids of its words."""
    from tokenizers import Tokenizer
    from tokenizers import models
    from tokenizers import pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "the": 1, "fox": 2, "turns": 3, "its": 4, "head": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>").save_pretrained(model_dir / "text_tokenizer")
    return [1, 2, 3, 4, 5]


def _conditioned_request():
    return {"output_modality": "video", "size": "32x16", "num_frames": 2}


def test_a_media_prompt_is_decoded_with_the_models_text_tokenizer(fake_omni, monkeypatch, tmp_path):
    pytest.importorskip("tokenizers")
    monkeypatch.setattr(omni_worker, "_load_text_tokenizer", _LOAD_TEXT_TOKENIZER)
    ids = _save_text_tokenizer(tmp_path)
    worker = _ready_worker(model=str(tmp_path))
    engine = fake_omni.instances[0]
    png = _png(np.zeros((16, 32, 3), dtype=np.uint8))
    _sent_params(worker, engine, _media_prompt(ids, "image", png), _conditioned_request())
    assert engine.calls[-1][0]["prompt"] == "the fox turns its head"


def test_a_model_without_a_text_tokenizer_decodes_with_the_engines(fake_omni, monkeypatch):
    monkeypatch.setattr(omni_worker, "_load_text_tokenizer", lambda model: None)
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    # An engine with a stage of its own that reads text has an input processor to take the tokenizer from.
    engine.input_processor = SimpleNamespace(tokenizer=engine.tokenizer)
    _sent_params(worker, engine, _wide_image_prompt(engine), _conditioned_request())
    assert engine.calls[-1][0]["prompt"] == "the fox turns its head"


def test_a_media_prompt_with_no_tokenizer_to_decode_it_is_refused_with_why(fake_omni, monkeypatch):
    monkeypatch.setattr(omni_worker, "_load_text_tokenizer", lambda model: None)
    worker = _ready_worker()
    engine = fake_omni.instances[0]
    with pytest.raises(RuntimeError, match="has no text_tokenizer folder, and the vLLM-Omni engine has no tokenizer"):
        _run(worker.generate(_wide_image_prompt(engine), _conditioned_request()))
    assert engine.calls == []
