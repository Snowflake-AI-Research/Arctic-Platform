"""Opt-in engine step profile: replica 0's rank-0 GPU worker runs vLLM's torch profiler for engine steps
``start_step .. start_step + num_steps - 1``, and the files leave once through ``drain_metrics``.

Enters at ``ModelConfig`` and ``ReplicaPool.initialize``, runs the real ``InferenceWorker.initialize`` with the engine
process faked (``AsyncLLM``: its ``collective_rpc`` calls the GPU workers' methods in this process), steps the real
``vllm.v1.worker.gpu_worker.Worker.annotate_profile`` (the profiler step of every ``execute_model``) with the real
worker extension on two ranks, and drains through the real ``Scheduler``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.config import ProfilerConfig
from vllm.profiler import wrapper as vllm_profiler_wrapper
from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.engine import async_llm as vllm_async_llm
from vllm.v1.worker.gpu_worker import Worker

from arctic_platform.inference.server import engine_step_profile
from arctic_platform.inference.server import engine_builder as builder_mod
from arctic_platform.inference.server import worker as worker_mod
from arctic_platform.inference.server.config import ENGINE_STEP_PROFILE_MAX_STEPS
from arctic_platform.inference.server.config import ModelConfig
from arctic_platform.inference.server.replica_pool import ReplicaPool
from arctic_platform.inference.server.scheduler import Scheduler
from arctic_platform.inference.server.weight_sync import WeightSyncExtension

TP = 2
REPLICAS = 3


class _Remote:
    def __init__(self, func):
        self._func = func

    def remote(self, *args, **kwargs):
        return self._func(*args, **kwargs)


class _PoolActor:
    """A replica actor that records what ReplicaPool starts it with."""

    def __init__(self):
        self.started = []

        async def initialize(engine_kwargs, extra_env=None, model_id=None):
            self.started.append((engine_kwargs, extra_env))

        def noop(*args, **kwargs):
            return None

        self.initialize = _Remote(initialize)
        self._noop = _Remote(noop)

    def __getattr__(self, name):
        return self.__dict__["_noop"]


class _PoolActors:
    def __init__(self):
        self.actors: list[_PoolActor] = []

    def options(self, **kwargs):
        return self

    def remote(self):
        self.actors.append(_PoolActor())
        return self.actors[-1]


def _started(profile: dict | None) -> list[tuple[dict, dict]]:
    """Engine kwargs and env each replica gets from a real ModelConfig through ReplicaPool.initialize."""
    config = ModelConfig(model="test-model", max_num_seqs=8,
                         **({} if profile is None else {"engine_step_profile": profile}))
    actors = _PoolActors()
    pool = ReplicaPool(worker_cls=actors)

    async def run():
        await pool.initialize(config, model_id="job-1", num_replicas=REPLICAS)
        pool._stop_monitoring = True
        pool._health_task.cancel()

    asyncio.run(run())
    return [actor.started[0] for actor in actors.actors]


class _Rank(Worker, WeightSyncExtension):
    """vLLM's GPU worker with the extension appended as vLLM's WorkerWrapperBase does, built without a GPU."""

    def __init__(self, rank: int, profiler_config: ProfilerConfig):
        self.rank = self.local_rank = rank
        self.parallel_config = SimpleNamespace(data_parallel_index=0)
        self.profiler = None
        self.profiler_config = profiler_config
        self.vllm_config = SimpleNamespace(profiler_config=profiler_config)


class _Engine:
    """AsyncLLM with the engine process replaced: collective_rpc runs each rank's method here, in rank order."""

    instances: list[_Engine] = []
    fail_start = False

    def __init__(self, vllm_config):
        self.vllm_config = vllm_config
        self.ranks = [_Rank(rank, vllm_config.profiler_config) for rank in range(TP)]
        self.rpcs: list[str] = []
        self.fail_take = False
        self.lose_take = False
        self.fail_ack = False

    @classmethod
    def from_vllm_config(cls, vllm_config, stat_loggers):
        cls.instances.append(cls(vllm_config))
        return cls.instances[-1]

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        self.rpcs.append(method)
        if method == "start_engine_step_profile" and self.fail_start:
            raise RuntimeError("start RPC failed")
        if method == "take_engine_step_profile" and self.fail_take:
            raise RuntimeError("engine core died")
        if method == "ack_engine_step_profile" and self.fail_ack:
            raise RuntimeError("ack RPC failed")
        results = [getattr(rank, method)(*args, **(kwargs or {})) for rank in self.ranks]
        if method == "take_engine_step_profile" and self.lose_take and results[0] is not None:
            self.lose_take = False
            raise RuntimeError("response lost")
        return results

    def step(self, prompt_tokens: int) -> None:
        """One engine step: every rank's execute_model enters vLLM's profiler step before its forward."""
        scheduled = SimpleNamespace(iteration_details=IterationDetails(
            num_prefill_requests=1, num_prefill_tokens=prompt_tokens))
        for rank in self.ranks:
            with rank.annotate_profile(scheduled):
                torch.ones(8).mul_(2)


@pytest.fixture
def engine(monkeypatch):
    _Engine.instances.clear()
    _Engine.fail_start = False
    monkeypatch.setattr(vllm_async_llm, "AsyncLLM", _Engine)
    # The worker profiler picks its platform's default activities; this host has no GPU.
    monkeypatch.setattr(vllm_profiler_wrapper, "current_platform",
                        SimpleNamespace(device_type="cuda", is_cpu=lambda: False))
    monkeypatch.setattr(engine_step_profile, "POLL_S", 0.0)
    import vllm.plugins
    monkeypatch.setattr(vllm.plugins, "load_general_plugins", lambda: None)
    for name in ("_ensure_arctic_vllm_patches", "_ensure_router_replay_vllm_patches",
                 "ensure_xgrammar_stop_mask_fix", "log_required_vllm_patches"):
        monkeypatch.setattr(builder_mod, name, lambda: None)
    monkeypatch.setattr(builder_mod, "_resolve_chat_mode", lambda *args: (None, False))
    monkeypatch.setattr(builder_mod, "_create_async_engine_args", lambda kwargs, **_: SimpleNamespace(
        create_engine_config=lambda: SimpleNamespace(
            profiler_config=ProfilerConfig(),
            structured_outputs_config=SimpleNamespace(enable_in_reasoning=False),
            model_config=SimpleNamespace(skip_tokenizer_init=True, architecture="LlamaForCausalLM"),
            parallel_config=SimpleNamespace(),
        )))
    return _Engine


def _run(loop, worker, engine, steps: list[int], replica_payloads: list):
    """Run engine steps (scheduled prompt tokens each) while the worker's take task polls, then drain once."""

    async def run():
        for tokens in steps:
            engine.step(tokens)
            await asyncio.sleep(0)
        for _ in range(5):
            await asyncio.sleep(0)
        handle = SimpleNamespace(drain_metrics=_Remote(lambda: _async(worker.drain_metrics())),
                                 set_replica_id=_Remote(lambda _: None))
        replica_payloads.append((await Scheduler([handle], capacity=8).drain_metrics())["replicas"][0])

    loop.run_until_complete(run())


async def _async(value):
    return value


def _new_worker(loop, engine_kwargs):
    worker = worker_mod.InferenceWorker()
    loop.run_until_complete(worker.initialize(dict(engine_kwargs), model_id="job-1"))
    return worker


def test_without_the_option_every_replica_starts_as_before_and_drains_as_before(engine):
    absent = _started(None)
    present = _started({"start_step": 5, "num_steps": 3})
    # Replicas other than 0 start identically either way; replica 0 differs by the one key only.
    assert present[1:] == absent[1:]
    assert present[0][1] == absent[0][1]
    assert present[0][0] == {**absent[0][0], "engine_step_profile": {"start_step": 5, "num_steps": 3}}
    assert all(kwargs == absent[0][0] and "engine_step_profile" not in kwargs for kwargs, _ in absent)
    assert absent[0][0] == ModelConfig(model="test-model", max_num_seqs=8).to_engine_kwargs()

    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, absent[0][0])
    (llm,) = engine.instances
    assert llm.vllm_config.profiler_config == ProfilerConfig()
    payloads = []
    _run(loop, worker, llm, [100] * 6, payloads)
    loop.close()
    assert llm.rpcs == [] and llm.ranks[0].profiler is None
    assert "engine_step_profile" not in payloads[0]


def test_replica_zero_records_steps_k_to_k_plus_n_minus_1_on_rank_zero_and_ships_them_once(engine, caplog):
    caplog.set_level(logging.INFO, logger="arctic_platform.inference.server")
    kwargs = _started({"start_step": 3, "num_steps": 4})[0][0]
    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, kwargs)
    (llm,) = engine.instances
    rank = llm.ranks[0]
    config = rank.profiler_config
    assert config.torch_profiler_activities == ["CPU", "CUDA"]
    assert config.torch_profiler_use_gzip is False

    payloads = []
    # Step i schedules 1000 + i prompt tokens, so each recorded step names itself in its annotation.
    _run(loop, worker, llm, [1000 + i for i in range(1, 6)], payloads)
    assert "engine_step_profile" not in payloads[0]
    _run(loop, worker, llm, [1006], payloads)  # The engine goes idle just after the final requested step.
    assert rank.profiler is None
    _run(loop, worker, llm, [1007], payloads)
    loop.close()

    files = payloads[1]["engine_step_profile"]
    assert "engine_step_profile" not in payloads[2]
    (trace_name,) = [name for name in files if name.endswith(".pt.trace.json")]
    (table_name,) = [name for name in files if name.endswith(".profiler_out.txt")]
    assert trace_name.startswith("engine_steps_") and set(files) == {trace_name, table_name}
    events = json.loads(files[trace_name])["traceEvents"]
    recorded = sorted(int(e["name"].split("(")[1].split(")")[0]) - 1000
                      for e in events if e.get("cat") == "user_annotation" and e["name"].startswith("execute_"))
    assert recorded == [3, 4, 5, 6]
    # Only rank 0 profiled, one session, and its directory is gone once the files left.
    assert llm.ranks[1].profiler is None
    assert llm.rpcs.count("start_engine_step_profile") == 1
    assert not Path(config.torch_profiler_dir).exists()
    assert len(json.dumps(events)) < 1_000_000


def test_a_profiler_that_fails_and_a_take_that_fails_leave_steps_and_drains_working(engine, monkeypatch, caplog):
    kwargs = _started({"start_step": 1, "num_steps": 2})[0][0]

    def disk_full(self, path):
        raise OSError("disk full")

    # The trace export fails inside vLLM's profiler stop, which catches it: no file is written.
    monkeypatch.setattr(torch.profiler.profile, "export_chrome_trace", disk_full)
    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, kwargs)
    (llm,) = engine.instances
    payloads = []
    _run(loop, worker, llm, [100] * 5, payloads)
    assert "engine_step_profile" not in payloads[0]
    assert "the session ended without files" in caplog.text
    takes = llm.rpcs.count("take_engine_step_profile")
    _run(loop, worker, llm, [100] * 3, payloads)
    assert llm.rpcs.count("take_engine_step_profile") == takes  # stopped asking once the session ended

    caplog.clear()
    second = _new_worker(loop, kwargs)
    llm = engine.instances[-1]
    llm.fail_take = True
    _run(loop, second, llm, [100] * 4, payloads)
    loop.close()
    assert "could not take the trace from rank 0" in caplog.text
    assert {"snapshots", "engine_totals"} <= set(payloads[-1])
    assert "engine_step_profile" not in payloads[-1]


@pytest.mark.parametrize("method", ["__init__", "_start"])
def test_profiler_setup_failures_leave_the_replica_serving_and_end_polling(engine, monkeypatch, method):
    def fail(*args, **kwargs):
        raise RuntimeError("profiler unavailable")

    monkeypatch.setattr(vllm_profiler_wrapper.TorchProfilerWrapper, method, fail)
    kwargs = _started({"start_step": 2, "num_steps": 1})[0][0]
    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, kwargs)
    (llm,) = engine.instances
    payloads = []
    _run(loop, worker, llm, [100] * 3, payloads)
    takes = llm.rpcs.count("take_engine_step_profile")
    _run(loop, worker, llm, [100], payloads)
    loop.close()
    assert worker.state == worker_mod.WorkerLifecycleState.READY
    assert llm.ranks[0].profiler is None and llm.rpcs.count("take_engine_step_profile") == takes
    assert all("engine_step_profile" not in payload for payload in payloads)


def test_data_parallel_peer_skips_both_rpcs():
    rank = _Rank(0, ProfilerConfig())
    rank.parallel_config.data_parallel_index = 1
    assert not rank.start_engine_step_profile(1, 2)
    assert rank.take_engine_step_profile() is None and rank.profiler is None


def test_start_rpc_failure_does_not_block_readiness(engine, caplog):
    engine.fail_start = True
    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, _started({"start_step": 1, "num_steps": 2})[0][0])
    assert worker.state == worker_mod.WorkerLifecycleState.READY
    assert worker._engine_step_profile_task is None
    assert "could not start trace" in caplog.text
    loop.close()


def test_configuration_failure_does_not_block_readiness(engine, monkeypatch, caplog):
    def fail(_directory):
        raise RuntimeError("profiler configuration failed")

    monkeypatch.setattr(engine_step_profile, "profiler_config", fail)
    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, _started({"start_step": 1, "num_steps": 2})[0][0])
    assert worker.state == worker_mod.WorkerLifecycleState.READY
    assert engine.instances[-1].rpcs == []
    assert "could not configure profiler" in caplog.text
    loop.close()


def test_unknown_extension_is_not_sent_profile_rpcs(engine, caplog):
    kwargs = _started({"start_step": 1, "num_steps": 2})[0][0]
    kwargs["worker_extension_cls"] = "example.CustomExtension"
    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, kwargs)
    assert worker.state == worker_mod.WorkerLifecycleState.READY
    assert engine.instances[-1].rpcs == []
    assert "unsupported engine or worker extension" in caplog.text
    loop.close()


@pytest.mark.parametrize("fail_ack", [False, True])
def test_lost_take_response_is_retried_before_files_are_removed(engine, fail_ack):
    loop = asyncio.new_event_loop()
    worker = _new_worker(loop, _started({"start_step": 1, "num_steps": 2})[0][0])
    llm = engine.instances[-1]
    llm.lose_take = True
    llm.fail_ack = fail_ack
    directory = Path(llm.ranks[0].profiler_config.torch_profiler_dir)
    payloads = []
    _run(loop, worker, llm, [1001, 1002, 1003], payloads)
    loop.close()
    assert payloads[0]["engine_step_profile"]
    assert llm.rpcs.count("take_engine_step_profile") >= 2
    assert llm.rpcs.count("ack_engine_step_profile") == 1
    assert directory.exists() is fail_ack
    if fail_ack:
        assert {p.name for p in directory.iterdir()} == set(payloads[0]["engine_step_profile"])
        engine_step_profile.ack(llm.ranks[0], list(payloads[0]["engine_step_profile"]))


@pytest.mark.parametrize("profile", [{"start_step": 0, "num_steps": 1}, {"start_step": 1, "num_steps": 0},
                                     {"start_step": 1, "num_steps": ENGINE_STEP_PROFILE_MAX_STEPS + 1},
                                     {"start_step": 1, "num_steps": 1, "every": 2}])
def test_out_of_range_or_unknown_settings_are_refused_at_load(profile):
    with pytest.raises(ValueError):
        ModelConfig(model="test-model", engine_step_profile=profile)


def test_a_restored_engine_is_refused_at_load():
    with pytest.raises(ValueError, match="semi_p"):
        ModelConfig(model="test-model", semi_p=True, engine_step_profile={"start_step": 1, "num_steps": 1})


def test_extra_engine_kwargs_cannot_arm_unbounded_sessions_on_every_replica():
    with pytest.raises(ValueError, match="outside extra_engine_kwargs"):
        ModelConfig(model="test-model", extra_engine_kwargs={"engine_step_profile": {"start_step": 1, "num_steps": 0}})
