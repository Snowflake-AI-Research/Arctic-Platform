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
