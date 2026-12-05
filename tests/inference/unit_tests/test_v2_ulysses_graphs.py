from types import SimpleNamespace

import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from arctic_platform.inference.vllm.model_runner import (
    GPUModelRunnerPatch, install_shift_profiling_cleanup, scale_ulysses_graph_sizes, trim_shift_graphs,
)
from arctic_platform.inference.vllm.patches import WorkerPatch


def test_ulysses_scales_prefill_graphs_within_batch_limit():
    compilation = SimpleNamespace(prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8, 16],
                                  cudagraph_capture_sizes=[1, 2, 4, 8, 16])
    calls = []
    config = SimpleNamespace(compilation_config=compilation, uniform_decode_query_len=1,
                             get_decode_cudagraph_query_lens=lambda n: {n: 4},
                             _split_cudagraph_capture_sizes=lambda *args: calls.append(args))
    scale_ulysses_graph_sizes(config, 2, 32)
    assert compilation.prefill_cudagraph_capture_token_sizes == [2, 4, 8, 16, 32]
    assert compilation.max_prefill_cudagraph_capture_tokens == 32
    assert calls == [(False, {1: 4})]


def test_shift_retains_padded_graphs_needed_at_threshold():
    def desc(tokens, query=None):
        return BatchExecutionDescriptor(CUDAGraphMode.FULL, tokens, tokens, uniform_token_count=query)

    small, padded, large = desc(4), desc(16), desc(32)
    decode = desc(12, 3)
    manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: [large, padded, decode, small]},
        _candidates={(4, 0): [small], (8, 0): [padded], (9, 0): [large]},
        _decode_descs={(3, 0, 1): [decode, decode, decode, decode]},
    )
    trim_shift_graphs(manager, 8)
    assert manager._capture_descs[CUDAGraphMode.FULL] == [padded, decode, small]


def test_shift_kv_views_follow_extensible_cache_rebinding():
    base = SimpleNamespace(kv_cache=torch.zeros(1))
    shift = SimpleNamespace(kv_cache=base.kv_cache)
    runner = SimpleNamespace(shift_model=True, shift_forward_context={"layer": shift},
                             compilation_config=SimpleNamespace(static_forward_context={"layer": base}))
    runner._bind_shift_kv_cache = lambda: GPUModelRunnerPatch._bind_shift_kv_cache(runner)
    worker = SimpleNamespace(model_runner=runner,
                             _orig_extend_kv_cache=lambda n: setattr(base, "kv_cache", torch.zeros(n)))
    WorkerPatch.extend_kv_cache(worker, 5)
    assert shift.kv_cache is base.kv_cache
    assert shift.kv_cache.numel() == 5


def test_shift_profiling_teardown_clears_cache_and_manager(monkeypatch):
    from vllm.v1.worker.gpu import cudagraph_utils

    called = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(cudagraph_utils, "_teardown_profiling_state", lambda runner: called.append(runner))
    layer = SimpleNamespace(kv_cache=torch.ones(3))
    runner = SimpleNamespace(shift_model=torch.nn.Linear(1, 1), shift_forward_context={"layer": layer},
                             shift_cudagraph_manager=object())
    install_shift_profiling_cleanup()
    cudagraph_utils._teardown_profiling_state(runner)
    assert layer.kv_cache.numel() == 0
    assert runner.shift_cudagraph_manager is None
    assert called == [runner]


def test_worker_shutdown_releases_ulysses_groups_after_model_cleanup(monkeypatch):
    from arctic_platform.inference.vllm.ulysses import UlyssesWorkerProc

    calls = []
    monkeypatch.setattr(UlyssesWorkerProc, "_destroy_ulysses_parallel", lambda: calls.append("groups"))
    WorkerPatch.shutdown(SimpleNamespace(_orig_worker_shutdown=lambda: calls.append("worker")))
    assert calls == ["worker", "groups"]
