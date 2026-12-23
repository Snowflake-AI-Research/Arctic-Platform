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
"""Shared memory diagnostics and the on-prem worker lifecycle."""

import builtins
import gc
import io
import sys
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from arctic_platform.common.cgroup_memory import read_cgroup_memory
from arctic_platform.model.debug import MemoryDiagnosticsConfig
from arctic_platform.model.debug import MemoryDiagnosticsMixin
from arctic_platform.model.debug import memory_diagnostics_config
from arctic_platform.model.debug import without_training_debug_options
from arctic_platform.testing_utils import require_torch_gpu


def test_config_is_strict_and_removed_from_loader_options():
    config = {"debug": {"memory_diagnostics": {"log": True}, "num_layers": 2}}
    assert memory_diagnostics_config(config).log is True
    assert without_training_debug_options(config.copy()) == {"debug": {"num_layers": 2}}
    assert memory_diagnostics_config({"prime_rl": config}).log is True
    for value in ({"log": "false"}, {"snapshot_iters": 0}, {"unknown": True}, False):
        with pytest.raises(ValidationError):
            memory_diagnostics_config({"debug": {"memory_diagnostics": value}})


def test_disabled_diagnostics_do_not_read_torch(monkeypatch):
    worker = MemoryDiagnosticsMixin()
    monkeypatch.setitem(sys.modules, "torch", None)
    worker.maybe_log_cuda_mem("fwd_bwd", "BEFORE")
    worker.maybe_log_host_mem("step_after")
    worker.maybe_log_mem_staged("init")
    worker.maybe_log_host_tensor_census("init")
    worker.maybe_log_activation_offload()
    worker.maybe_mem_snapshot("BEFORE")


def test_staged_flush_and_sink(monkeypatch):
    gib = 1024**3
    mem_info = iter(((2 * gib, 10 * gib), (3 * gib, 10 * gib)))
    reserved = iter((5 * gib, 2 * gib))
    flushed = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda _device: None,
            mem_get_info=lambda _device: next(mem_info),
            memory_reserved=lambda _device: next(reserved),
            memory_allocated=lambda _device: 4 * gib,
            empty_cache=lambda: flushed.append(True),
            host_memory_stats=lambda: {"allocated_bytes.all.current": gib, "reserved_bytes.all.current": 2 * gib},
        ),
        device=lambda kind, index: (kind, index),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    worker = MemoryDiagnosticsMixin()
    worker.rank, worker.cuda_device = 2, 0
    worker._memory_diagnostics = MemoryDiagnosticsConfig(staged=True, flush=True)
    messages = []
    worker._memory_diagnostics_sink = messages.append
    worker.read_cgroup_mem = lambda _gib: (3.0, 4.0)
    worker.maybe_log_mem_staged("after-init")
    assert flushed == [True]
    assert any("[mem-staged-flushed] after-init: device_used=7.000GiB nontorch=5.000GiB" in x for x in messages)
    assert any("pinned_alloc=1.000GiB pinned_reserved=2.000GiB" in x for x in messages)


def test_host_census_deduplicates_views_and_skips_storage_less_tensors(monkeypatch):
    tensor = torch.ones(4)
    view = tensor[:2]
    parameter = torch.nn.Parameter(torch.ones(3))
    meta = torch.empty(2, device="meta")
    sparse = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,))
    monkeypatch.setattr(gc, "get_objects", lambda: [tensor, view, parameter, meta, sparse])
    worker = MemoryDiagnosticsMixin()
    worker.rank = 4
    worker._memory_diagnostics = MemoryDiagnosticsConfig(host_census=True)
    messages = []
    worker._memory_diagnostics_sink = messages.append
    worker.maybe_log_host_tensor_census("after-step")
    assert "storages=2" in messages[0]
    assert "n=1     tensor torch.float32 (4,)" in messages[0]
    assert "n=1     param  torch.float32 (3,)" in messages[0]


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"/sys/fs/cgroup/memory.current": "2048", "/sys/fs/cgroup/memory.max": "4096"}, (2.0, 4.0)),
        ({"/sys/fs/cgroup/memory.current": "2048", "/sys/fs/cgroup/memory.max": "max"}, (2.0, None)),
        (
            {
                "/sys/fs/cgroup/memory/memory.usage_in_bytes": "2048",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(1 << 62),
            },
            (2.0, None),
        ),
        ({}, (None, None)),
    ],
)
def test_cgroup_v1_v2_and_unlimited(monkeypatch, files, expected):
    original_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path).startswith("/sys/fs/cgroup/"):
            if str(path) not in files:
                raise FileNotFoundError(path)
            return io.StringIO(files[str(path)])
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert MemoryDiagnosticsMixin.read_cgroup_mem(1024) == expected


def test_cgroup_strict_mode_preserves_unexpected_errors(monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(builtins, "open", denied)
    assert read_cgroup_memory() == (None, None)
    with pytest.raises(PermissionError, match="denied"):
        read_cgroup_memory(strict=True)


def test_step_peak_is_reset_before_forward_backward(monkeypatch):
    devices = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, reset_peak_memory_stats=devices.append),
        device=lambda kind, index: (kind, index),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    worker = MemoryDiagnosticsMixin()
    worker.cuda_device = 0
    worker._step_peak_memory_enabled = True
    worker.maybe_mem_before_fwd_bwd()
    assert devices == [("cuda", 0)]


def test_snapshot_start_dump_stop_after_configured_iterations(monkeypatch):
    calls = []
    memory = SimpleNamespace(
        _record_memory_history=lambda **kw: calls.append(("record", kw)),
        _dump_snapshot=lambda path: calls.append(("dump", path)),
    )
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, memory=memory))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    worker = MemoryDiagnosticsMixin()
    worker.rank = 1
    worker._memory_diagnostics = MemoryDiagnosticsConfig(
        snapshot_path="/data-fast/run", snapshot_rank=1, snapshot_iters=2, snapshot_entries=8
    )
    worker.maybe_mem_snapshot("BEFORE")
    worker.maybe_mem_snapshot("AFTER")
    worker.maybe_mem_snapshot("BEFORE")
    worker.maybe_mem_snapshot("AFTER")
    assert calls == [
        ("record", {"max_entries": 8, "context": "all", "stacks": "python"}),
        ("dump", "/data-fast/run-rank1.pickle"),
        ("record", {"enabled": None}),
    ]


def test_onprem_worker_probes_success_and_failure():
    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank = 0
    events = []
    worker.maybe_mem_before_fwd_bwd = lambda: events.append("before")
    worker.maybe_mem_after_fwd_bwd = lambda: events.append("after")
    worker._forward_maybe_backward = lambda batch, backward: {"batch": batch, "backward": backward}
    assert worker.forward_backward({"x": 1}) == {"batch": {"x": 1}, "backward": True}
    assert events == ["before", "after"]
    events.clear()

    def fail(*args, **kwargs):
        raise RuntimeError("failed forward")

    worker._forward_maybe_backward = fail
    with pytest.raises(RuntimeError, match="failed forward"):
        worker.forward_backward({})
    assert events == ["before", "after"]


@require_torch_gpu
def test_cuda_memory_diagnostics_capture_allocations():
    worker = MemoryDiagnosticsMixin()
    worker.rank = 0
    worker.cuda_device = torch.cuda.current_device()
    worker._memory_diagnostics = MemoryDiagnosticsConfig(log=True)
    messages = []
    worker._memory_diagnostics_sink = messages.append
    worker.maybe_mem_before_fwd_bwd()
    tensor = torch.ones(1024 * 1024, device="cuda")
    worker.maybe_mem_after_fwd_bwd()
    assert tensor.numel() == 1024 * 1024
    assert any("[cuda-mem] fwd_bwd BEFORE" in x for x in messages)
    assert any("[cuda-mem] fwd_bwd AFTER" in x and "delta_allocated=+" in x for x in messages)
    assert any("[host-mem] fwd_bwd_after" in x for x in messages)


def test_shared_memory_settings_accept_debug_and_override_legacy():
    from arctic_platform.model.debug import nccl_debug_enabled
    from arctic_platform.model.debug import step_peak_memory_enabled
    from arctic_platform.model.debug import training_memory_telemetry_enabled

    config = {
        "step_peak_memory_log": True,
        "training_memory_telemetry": False,
        "debug": {"step_peak_memory_log": False, "training_memory_telemetry": True},
    }
    assert not step_peak_memory_enabled(config, False)
    assert training_memory_telemetry_enabled(config, False)
    with pytest.raises(TypeError):
        step_peak_memory_enabled({"debug": {"step_peak_memory_log": "false"}}, False)
    assert nccl_debug_enabled({"debug": {"nccl_debug": True}})
    assert not nccl_debug_enabled({"nccl_debug": True, "debug": {"nccl_debug": False}})


def test_onprem_nccl_debug_step_reports_without_updating(monkeypatch):
    from arctic_platform.common import nccl_diagnostics
    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)
    worker._nccl_debug_enabled = True
    worker.world_size = 2
    monkeypatch.setattr(nccl_diagnostics, "all_reduce_bandwidth_test", lambda world: f"world={world}")
    assert worker.step() == {"metrics": {"bandwidth": "world=2"}, "batch": {}}
    assert worker.forward_backward({}) == {"avg_loss": 0.0, "metrics": {}, "batch": {}}


def test_onprem_nccl_debug_initializes_without_loading_a_model(monkeypatch):
    from arctic_platform.common import deepspeed_worker as mod

    worker = object.__new__(mod.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank, worker.world_size, worker.master_port = 0, 1, 12345
    monkeypatch.setattr(mod.deepspeed, "init_distributed", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mod, "build_model", lambda *args, **kwargs: pytest.fail("model should not load"))
    assert worker.initialize("localhost", {"job_type": "training", "training_config": {"debug": {"nccl_debug": True}}})
    assert worker._nccl_debug_enabled


def test_zero_overflow_scan_can_be_enabled_and_disabled(monkeypatch):
    import types

    from arctic_platform.model.implementations.debug.training_diagnostics import configure_zero_overflow_scan

    class Optimizer:
        @staticmethod
        def _has_inf_or_nan(_tensor, _index=None):
            return "original"

    module = types.ModuleType("deepspeed.runtime.zero.stage_1_and_2")
    module.DeepSpeedZeroOptimizer = Optimizer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    configure_zero_overflow_scan(True)
    assert not Optimizer._has_inf_or_nan(torch.tensor([1.0, -2.0]))
    assert Optimizer._has_inf_or_nan(torch.tensor([float("inf")]))
    assert Optimizer._has_inf_or_nan(torch.tensor([float("nan")]))
    assert not Optimizer._has_inf_or_nan(torch.tensor([]))
    configure_zero_overflow_scan(False)
    assert Optimizer._has_inf_or_nan(torch.tensor([float("inf")])) == "original"


def test_activation_offload_inventory_observes_live_slots():
    from arctic_platform.model.implementations.debug.training_diagnostics import configure_activation_inventory
    from arctic_platform.model.implementations.gpu.activation_offload import install_activation_offload

    model = torch.nn.Linear(2, 2)
    manager = install_activation_offload(model, keep_last_n=1, use_streams=False, pin_memory_enabled=False)
    manager._eligible = lambda tensor: True
    messages = []
    configure_activation_inventory(model, True, 3, messages.append)
    first = torch.ones(4)
    manager.pack(first)
    manager.pack(torch.ones(4))
    assert len(messages) == 3
    assert "rank=3 staged=0 slot=0" in messages[0]
    assert "rank=3 staged=0 slot=1" in messages[1]
    assert "rank=3 staged=1 slot=0" in messages[2]
    assert f"ptr={first.data_ptr():#x}" in messages[2]


def test_activation_inventory_failure_does_not_break_offload():
    from arctic_platform.model.implementations.gpu.activation_offload import install_activation_offload

    model = torch.nn.Linear(2, 2)
    manager = install_activation_offload(model, keep_last_n=1, use_streams=False, pin_memory_enabled=False)
    manager._eligible = lambda tensor: True

    def fail(*args):
        raise OSError("log is unavailable")

    manager.slot_observer = fail
    assert manager.pack(torch.ones(4)) == (True, 0)
    assert manager.pack(torch.ones(4)) == (True, 1)
    assert manager._slots[0].offloaded


def test_deepep_receive_counters_follow_dispatch_and_reset(monkeypatch):
    import importlib.util
    import types
    from pathlib import Path

    from arctic_platform.model.implementations.debug import training_diagnostics as debug

    deep_ep = types.ModuleType("deep_ep")
    deep_ep.Buffer = object
    utils = types.ModuleType("deep_ep.utils")
    utils.EventHandle = utils.EventOverlap = object
    monkeypatch.setitem(sys.modules, "deep_ep", deep_ep)
    monkeypatch.setitem(sys.modules, "deep_ep.utils", utils)
    name = "arctic_platform.model.implementations.moe.distributed._diagnostics_test_deepep"
    path = Path(__file__).parents[2] / "arctic_platform/model/implementations/moe/distributed/deepep.py"
    spec = importlib.util.spec_from_file_location(name, path)
    deepep = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, deepep)
    spec.loader.exec_module(deepep)

    debug.configure_moe_imbalance(True)
    monkeypatch.setattr(deepep, "_sync_dispatch", lambda handle: None)
    monkeypatch.setattr(deepep, "permute_tokens", lambda h, i, s, n: (h, s, i, torch.tensor([h.shape[0]])))
    pending = deepep._PendingDispatchState(
        hidden_states=torch.ones(3, 2),
        dispatched_indices=torch.tensor([[0], [0], [0]]),
        dispatched_scores=torch.ones(3, 1),
        num_tokens_per_expert=torch.tensor([3]),
        handle_id=torch.tensor(1),
        score_before_experts=False,
    )
    try:
        deepep.finalize_dispatch_tokens(pending)
        deepep.finalize_dispatch_rows(pending)
        assert (debug._collector.maximum, debug._collector.total, debug._collector.dispatches) == (3, 6, 2)
        debug.reset_moe_imbalance()
        assert (debug._collector.maximum, debug._collector.total, debug._collector.dispatches) == (0, 0, 0)
    finally:
        debug.configure_moe_imbalance(False)


def test_log_path_writes_shared_diagnostics(tmp_path, capsys):
    worker = MemoryDiagnosticsMixin()
    path = tmp_path / "memory.log"
    worker._memory_diagnostics = MemoryDiagnosticsConfig(log_path=str(path))
    worker._emit_memory_diagnostic("memory line")
    assert path.read_text() == "memory line\n"
    assert capsys.readouterr().out == "memory line\n"


def test_log_path_failure_keeps_stdout(tmp_path, capsys):
    worker = MemoryDiagnosticsMixin()
    worker._memory_diagnostics = MemoryDiagnosticsConfig(log_path=str(tmp_path / "missing" / "memory.log"))
    worker._emit_memory_diagnostic("memory line")
    assert capsys.readouterr().out == "memory line\n"


def test_moe_imbalance_counts_each_compiled_call():
    from arctic_platform.model.implementations.debug import training_diagnostics as debug

    debug.configure_moe_imbalance(True)

    @torch.compile(backend="eager")
    def run(tensor):
        debug.record_moe_received_tokens(tensor.shape[0])
        return tensor + 1

    try:
        run(torch.zeros(3))
        run(torch.zeros(3))
        assert (debug._collector.total, debug._collector.dispatches) == (6, 2)
    finally:
        debug.configure_moe_imbalance(False)


def test_shared_fault_dump_bounds_fields_and_omits_tensor_values(monkeypatch):
    from arctic_platform.common import fault_diagnostics as faults

    monkeypatch.setattr(faults, "_thread_stacks", lambda: "stack")
    monkeypatch.setattr(faults, "_output_tail", lambda fd: "x" * (faults.FIELD_BYTES * 2))
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(memory_summary=lambda _device: "summary"))
    result = faults.build_fault_dump(
        ValueError("failed"), {"ids": torch.tensor([123456789])}, torch_module=fake_torch, device=0
    )
    assert "123456789" not in result["request"]
    assert "Tensor[1] torch.int64" in result["request"]
    assert len(result["stdout_tail"]) <= faults.FIELD_BYTES
    assert result["cuda_memory_summary"] == "summary"


def test_onprem_fault_dump_is_opt_in_and_preserves_the_error(monkeypatch, caplog):
    from arctic_platform.common import fault_diagnostics
    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank, worker.cuda_device, worker._fault_dumps_posted = 0, 0, 0
    worker.maybe_mem_before_fwd_bwd = worker.maybe_mem_after_fwd_bwd = lambda: None
    worker._forward_maybe_backward = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("forward failed"))
    captured = []
    monkeypatch.setattr(
        fault_diagnostics, "build_fault_dump", lambda exc, request, **kwargs: captured.append(request) or {}
    )
    worker._fault_dump_enabled = False
    with pytest.raises(ValueError, match="forward failed"):
        worker.forward_backward({"ids": [1, 2]})
    assert captured == []
    worker._fault_dump_enabled = True
    with pytest.raises(ValueError, match="forward failed"):
        worker.forward_backward({"ids": [1, 2]})
    assert captured == [{"ids": [1, 2]}]
    assert "fault dump" in caplog.text
