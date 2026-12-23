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
"""Opt-in training memory diagnostics shared by DeepSpeed workers."""

from __future__ import annotations

import logging
import resource
from typing import Any
from typing import Mapping

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StrictBool
from pydantic import StrictInt

from arctic_platform.common.cgroup_memory import read_cgroup_memory
from arctic_platform.model.implementations.debug.config import training_debug_config


class MemoryDiagnosticsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    log: StrictBool = False
    staged: StrictBool = False
    breakdown: StrictBool = False
    activation_offload: StrictBool = False
    activation_offload_inventory: StrictBool = False
    flush: StrictBool = False
    host_census: StrictBool = False
    moe_imbalance: StrictBool = False
    zero_overflow_scan: StrictBool = False
    log_path: str | None = None
    snapshot_path: str | None = None
    snapshot_rank: StrictInt = Field(default=0, ge=0)
    snapshot_iters: StrictInt = Field(default=3, ge=1)
    snapshot_entries: StrictInt = Field(default=200000, ge=1)
    snapshot_stacks: str = "python"


def memory_diagnostics_config(training_config: Mapping[str, Any]) -> MemoryDiagnosticsConfig:
    """Read per-job memory diagnostics from training debug settings."""
    value = training_debug_config(training_config).get("memory_diagnostics")
    return MemoryDiagnosticsConfig.model_validate({} if value is None else value)


_DISABLED = MemoryDiagnosticsConfig()
logger = logging.getLogger(__name__)


class MemoryDiagnosticsMixin:
    """Memory logging/attribution mixed into the DeepSpeed worker.

    Requires ``rank``, ``cuda_device`` and, for breakdowns, ``_engine`` or ``engine``.
    """

    rank: int
    cuda_device: int

    @property
    def memory_diagnostics(self) -> MemoryDiagnosticsConfig:
        return getattr(self, "_memory_diagnostics", _DISABLED)

    def _emit_memory_diagnostic(self, message: str) -> None:
        sink = getattr(self, "_memory_diagnostics_sink", None)
        if sink is None:
            if self.memory_diagnostics.log_path:
                try:
                    with open(self.memory_diagnostics.log_path, "a") as handle:
                        handle.write(message + "\n")
                except OSError:
                    logger.warning("could not write memory diagnostics", exc_info=True)
            print(message, flush=True)
        else:
            sink(message)

    def _memory_engine(self):
        engine = getattr(self, "_engine", None)
        return engine if engine is not None else getattr(self, "engine", None)

    def maybe_log_cuda_mem(self, phase: str, when: str, reset_peak: bool = False) -> None:
        """Log this rank's CUDA memory (allocated / peak allocated). ``when="BEFORE", reset_peak=True``
        zeroes the peak so the matching ``"AFTER"`` reflects only this phase and reports delta_allocated.
        Enabled by ``memory_diagnostics.log``."""
        if not self.memory_diagnostics.log:
            return
        import torch

        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", self.cuda_device)
        torch.cuda.synchronize(device)
        gib = 1024**3
        alloc = torch.cuda.memory_allocated(device) / gib
        reserved = torch.cuda.memory_reserved(device) / gib
        peak = torch.cuda.max_memory_allocated(device) / gib
        msg = f"rank={self.rank} [cuda-mem] {phase} {when}: allocated={alloc:.3f}GiB peak_allocated={peak:.3f}GiB"
        if when == "BEFORE":
            self._mem_before_alloc = alloc
            if reset_peak:
                torch.cuda.reset_peak_memory_stats(device)
        else:
            before = getattr(self, "_mem_before_alloc", None)
            if before is not None:
                msg += f" delta_allocated={alloc - before:+.3f}GiB"

        self._emit_memory_diagnostic(msg)

        self.maybe_log_mem_breakdown(torch, device, when, alloc, reserved, peak, gib)

    @staticmethod
    def read_cgroup_mem(gib: float):
        """Node-level (whole-container) memory (current, limit) in GiB, or (None, None).

        Reads ``memory.current`` not ``memory.peak``: the cgroup fs is read-only here so peak can't be reset
        per-run. cgroup v2 falls back to v1.
        """
        current_bytes, limit = read_cgroup_memory()
        # A v1 "unlimited" limit is a huge sentinel; treat >1 PiB as unset.
        if limit is not None and limit > (1 << 50):
            limit = None
        current_gib = current_bytes / gib if current_bytes is not None else None
        limit_gib = limit / gib if limit is not None else None
        return current_gib, limit_gib

    def maybe_log_host_mem(self, when: str) -> None:
        """Log peak host RSS -- the number that trips the cgroup OOM killer (rc=137). A low GPU peak + high
        host peak marks a CPU-offload-bound config, not a real GPU ceiling.

        Logs per-rank ``VmHWM`` (/proc) and ``ru_maxrss`` (getrusage) -- kernel high-water marks that should
        agree -- plus node-level ``cgroup_current`` vs ``cgroup_limit``. Emitted on every rank.
        """
        if not self.memory_diagnostics.log:
            return
        gib = 1024**3
        kib = 1024  # /proc and getrusage report kB on Linux

        vmhwm_gib = None
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        vmhwm_gib = int(line.split()[1]) * kib / gib
                        break
        except OSError:
            pass

        rusage_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * kib / gib

        cg_cur_gib, cg_limit_gib = self.read_cgroup_mem(gib)

        def _fmt(x):
            return f"{x:.3f}GiB" if x is not None else "n/a"

        msg = (
            f"rank={self.rank} [host-mem] {when}: "
            f"peak_rss_vmhwm={_fmt(vmhwm_gib)} peak_rss_rusage={_fmt(rusage_gib)} "
            f"cgroup_current={_fmt(cg_cur_gib)} cgroup_limit={_fmt(cg_limit_gib)}"
        )
        self._emit_memory_diagnostic(msg)

    def maybe_log_model_ready(self) -> None:
        """Separate checkpoint loading from optimizer construction in staged host-memory measurements.

        A bf16 checkpoint and a CPU-offloaded optimizer partition can be the same size, so a milestone spanning
        both cannot attribute either cost.
        """
        self.maybe_log_mem_staged("25_model_ready")

    def maybe_log_mem_staged(self, label: str, force: str = "") -> None:
        """Attribute the fixed non-torch tax (``device_used - reserved``) to init milestones (CUDA ctx ->
        NCCL -> DeepSpeed init -> first fwd/bwd). The nontorch delta between consecutive stages is that
        stage's cost (DeepEP/NVSHMEM, NCCL, cuBLAS/FA).

        ``force`` realizes a lazy allocation before measuring so the milestone delta is real: "cuda_context"
        touches the primary context, "nccl" runs a one-element all-reduce.
        """
        if not self.memory_diagnostics.staged:
            return
        import torch

        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", self.cuda_device)
        if force == "cuda_context":
            torch.zeros(1, device=device)
            torch.cuda.synchronize(device)
        elif force == "nccl":
            probe = torch.ones(1, device=device)
            torch.distributed.all_reduce(probe)
            torch.cuda.synchronize(device)

        torch.cuda.synchronize(device)
        gib = 1024**3
        free, total = torch.cuda.mem_get_info(device)
        device_used = (total - free) / gib
        reserved = torch.cuda.memory_reserved(device) / gib
        alloc = torch.cuda.memory_allocated(device) / gib
        nontorch = device_used - reserved
        msg = (
            f"rank={self.rank} [mem-staged] {label}: "
            f"device_used={device_used:.3f}GiB "
            f"allocated={alloc:.3f}GiB nontorch={nontorch:.3f}GiB"
        )
        self._emit_memory_diagnostic(msg)

        # ``reserved`` above includes blocks the allocator cached but is not using, so subtracting it from
        # device_used charges that cache against non-torch memory and hides it. Releasing the cache first
        # separates the two: what remains outside the allocator afterwards is genuinely not torch's --
        # communicator buffers, kernel workspaces, the CUDA context -- and the difference between the two
        # ``reserved`` figures is the cache itself. Off by default because releasing blocks mid-run changes
        # what the allocator reuses afterwards, so a flushed run is a measurement, not a normal run.
        if self.memory_diagnostics.flush:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            free_flushed, total_flushed = torch.cuda.mem_get_info(device)
            device_used_flushed = (total_flushed - free_flushed) / gib
            reserved_flushed = torch.cuda.memory_reserved(device) / gib
            flushed_msg = (
                f"rank={self.rank} [mem-staged-flushed] {label}: "
                f"device_used={device_used_flushed:.3f}GiB "
                f"nontorch={device_used_flushed - reserved_flushed:.3f}GiB"
            )
            self._emit_memory_diagnostic(flushed_msg)

        # Host RSS per stage so the CPU-offload breakdown is measured: the VmRSS delta attributes host RAM to
        # each stage (30_ds_initialize = ZeRO fp32 optimizer states; 40_fwd_bwd = --ac-cpu-offload buffers).
        vmrss = vmhwm = None
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        vmrss = int(line.split()[1]) / (1024 * 1024)
                    elif line.startswith("VmHWM:"):
                        vmhwm = int(line.split()[1]) / (1024 * 1024)
        except OSError:
            pass
        cgroup_current_gib, _ = self.read_cgroup_mem(gib)

        # Page-locked host memory is resident and counts in VmRSS, but nothing else here reports it, so it
        # lands in the host breakdown's residual. Two sources, because they can disagree: torch's caching
        # host allocator, which serves .pin_memory() and non-blocking copies and holds freed blocks for
        # reuse, and the kernel's own count of locked pages, which also covers pinning done outside torch.
        pinned_alloc = pinned_reserved = None
        try:
            host_stats = torch.cuda.host_memory_stats()
            pinned_alloc = host_stats.get("allocated_bytes.all.current", 0) / gib
            pinned_reserved = host_stats.get("reserved_bytes.all.current", 0) / gib
        except (AttributeError, KeyError, RuntimeError):
            pass

        locked = anon = None
        try:
            with open("/proc/self/smaps_rollup") as f:
                for line in f:
                    if line.startswith("Locked:"):
                        locked = int(line.split()[1]) / (1024 * 1024)
                    elif line.startswith("Anonymous:"):
                        anon = int(line.split()[1]) / (1024 * 1024)
        except OSError:
            pass

        def _fmt_gib(value):
            return f"{value:.3f}GiB" if value is not None else "n/a"

        host_msg = (
            f"rank={self.rank} [host-staged] {label}: "
            f"vmrss={_fmt_gib(vmrss)} vmhwm={_fmt_gib(vmhwm)} "
            f"cgroup_current={_fmt_gib(cgroup_current_gib)} "
            f"pinned_alloc={_fmt_gib(pinned_alloc)} pinned_reserved={_fmt_gib(pinned_reserved)} "
            f"locked={_fmt_gib(locked)} anon={_fmt_gib(anon)}"
        )
        self._emit_memory_diagnostic(host_msg)
        self.maybe_log_host_tensor_census(label)

    def maybe_log_host_tensor_census(self, label: str) -> None:
        """Name the host tensors behind the residual term in the host breakdown.

        VmRSS says how much anonymous memory the process holds, not which buffer holds it, so anything the
        breakdown does not model separately arrives as a subtraction. Every live CPU tensor is reachable from
        the collector, so grouping storages by shape and dtype turns that subtraction into named terms, and a
        shortfall against VmRSS then means the memory is not a torch tensor at all.

        Storages are keyed by address because views share one and would otherwise be counted once per view.
        The sweep is over every tracked object and costs seconds.
        """
        if not self.memory_diagnostics.host_census:
            return
        import gc
        from collections import defaultdict

        import torch

        seen: set[int] = set()
        groups: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
        total = 0
        for obj in gc.get_objects():
            # The collector also hands back dead weak proxies, for which even the type check raises, and
            # tensors with no storage to measure: meta tensors, and sparse layouts whose storage is indirect.
            try:
                if not isinstance(obj, torch.Tensor) or obj.device.type != "cpu":
                    continue
                storage = obj.untyped_storage()
                address = storage.data_ptr()
                nbytes = storage.nbytes()
            except (RuntimeError, NotImplementedError, AttributeError, ReferenceError):
                continue
            if address == 0 or address in seen:
                continue
            seen.add(address)
            total += nbytes
            kind = "param" if isinstance(obj, torch.nn.Parameter) else "tensor"
            entry = groups[(tuple(obj.shape), str(obj.dtype), kind)]
            entry[0] += nbytes
            entry[1] += 1

        gib = 1024**3
        lines = [f"rank={self.rank} [host-census] {label}: total={total / gib:.3f}GiB storages={len(seen)}"]
        ranked = sorted(groups.items(), key=lambda item: item[1][0], reverse=True)[:12]
        for (shape, dtype, kind), (nbytes, count) in ranked:
            lines.append(
                f"rank={self.rank} [host-census] {label}:   {nbytes / gib:8.3f}GiB "
                f"n={count:<5d} {kind:<6s} {dtype} {shape}"
            )
        text = "\n".join(lines)
        self._emit_memory_diagnostic(text)

    def maybe_log_activation_offload(self) -> None:
        """Log activation-offload pinned-cache counters after a fwd/bwd request."""
        if not (self.memory_diagnostics.activation_offload or self.memory_diagnostics.log):
            return
        engine = self._memory_engine()
        if engine is None:
            return
        model = engine.module if hasattr(engine, "module") else engine
        try:
            from arctic_platform.model import activation_offload_stats

            stats = activation_offload_stats(model)
        except Exception as exc:  # noqa: BLE001 - diagnostics must not affect training
            stats = f"act-offload stats unavailable: {exc!r}"
        if stats is None:
            return
        msg = f"rank={self.rank} [{stats}]"
        self._emit_memory_diagnostic(msg)

    def maybe_log_mem_breakdown(
        self,
        torch_module,
        device,
        when,
        alloc,
        reserved,
        peak,
        gib,
    ) -> None:
        """Attribute peak GPU memory to components (all GiB):
        params        — weights on this rank (bf16; ep-sharded experts + replicated rest).
        grads_on_gpu  — gradient buffers/partitions on GPU.
        opt_on_gpu    — optimizer states on GPU (~0 with --offload-optimizer).
        static        — allocated at BEFORE (params + grads + opt + persistent buffers).
        activations   — peak_allocated - static (fwd/bwd transient).
        nontorch      — device_used - reserved (NVSHMEM/DeepEP RDMA, non-torch allocations).
        """
        if not self.memory_diagnostics.breakdown:
            return
        try:
            engine = self._memory_engine()
            module = engine.module
            param_bytes = 0
            expert_bytes = 0
            for name, param in module.named_parameters():
                bytes_each = param.numel() * param.element_size()
                param_bytes += bytes_each
                if "expert" in name:
                    expert_bytes += bytes_each
            params = param_bytes / gib
            experts = expert_bytes / gib

            grad_bytes = 0
            for param in module.parameters():
                if param.grad is not None:
                    grad_bytes += param.grad.numel() * param.grad.element_size()
            # ZeRO-2 keeps a flat grad partition in the optimizer; add it so grads aren't undercounted.
            optimizer = getattr(engine, "optimizer", None)
            for attr in ("averaged_gradients", "single_partition_of_fp32_groups"):
                grad_group = getattr(optimizer, attr, None) if optimizer is not None else None
                if grad_group:
                    for item in grad_group.values() if isinstance(grad_group, dict) else grad_group:
                        tensors = item if isinstance(item, (list, tuple)) else [item]
                        for tensor in tensors:
                            if torch_module.is_tensor(tensor) and tensor.is_cuda and attr == "averaged_gradients":
                                grad_bytes += tensor.numel() * tensor.element_size()
            grads = grad_bytes / gib

            opt_gpu = 0
            if optimizer is not None and hasattr(optimizer, "state"):
                for state in optimizer.state.values():
                    for tensor in state.values():
                        if torch_module.is_tensor(tensor) and tensor.is_cuda:
                            opt_gpu += tensor.numel() * tensor.element_size()
            opt_gpu /= gib

            free, total = torch_module.cuda.mem_get_info(device)
            device_used = (total - free) / gib
            nontorch = device_used - reserved

            parts = [
                f"params={params:.2f}(experts={experts:.2f})",
                f"grads_on_gpu={grads:.2f}",
                f"opt_on_gpu={opt_gpu:.2f}",
                f"nontorch(nvshmem/deepep)={nontorch:.2f}",
                f"device_used={device_used:.2f}",
            ]
            if when != "BEFORE":
                static = getattr(self, "_mem_before_alloc", 0.0)
                parts.append(f"static={static:.2f}")
                parts.append(f"activations(peak-static)={peak - static:.2f}")
            msg = f"rank={self.rank} [mem-breakdown] {when}: " + " ".join(parts)
            self._emit_memory_diagnostic(msg)
        except Exception as e:  # never let instrumentation crash a run
            print(f"rank={self.rank} [mem-breakdown] error: {e}", flush=True)

    def maybe_mem_snapshot(self, when: str) -> None:
        """torch CUDA memory-history profiler (visualize at pytorch.org/memory_viz). Records from the first
        fwd_bwd and dumps a per-rank pickle after N iterations, then stops.
        """
        path = self.memory_diagnostics.snapshot_path
        if not path:
            return
        if self.rank != self.memory_diagnostics.snapshot_rank:
            return
        import torch

        if not torch.cuda.is_available():
            return
        try:
            if when == "BEFORE":
                if not getattr(self, "_mem_snap_on", False):
                    max_entries = self.memory_diagnostics.snapshot_entries
                    # stacks="python" for call-site attribution (C++ frames are useless here).
                    stacks = self.memory_diagnostics.snapshot_stacks
                    torch.cuda.memory._record_memory_history(max_entries=max_entries, context="all", stacks=stacks)
                    self._mem_snap_on = True
                    self._mem_snap_iter = 0
            else:  # AFTER: count a completed iteration, dump when target reached.
                if getattr(self, "_mem_snap_on", False):
                    self._mem_snap_iter += 1
                    target = self.memory_diagnostics.snapshot_iters
                    if self._mem_snap_iter >= target:
                        snapshot_path = f"{path}-rank{self.rank}.pickle"
                        torch.cuda.memory._dump_snapshot(snapshot_path)
                        torch.cuda.memory._record_memory_history(enabled=None)
                        self._mem_snap_on = False
                        print(
                            f"rank={self.rank} [mem-snapshot] dumped {snapshot_path} ({self._mem_snap_iter} iters)",
                            flush=True,
                        )
        except Exception as e:
            print(f"rank={self.rank} [mem-snapshot] error: {e}", flush=True)

    def maybe_mem_before_fwd_bwd(self) -> None:
        """All per-fwd_bwd BEFORE probes as one call (each self-gates). Resets the peak for the opt-in
        telemetry, takes the memory-history BEFORE snapshot, logs CUDA memory (resetting the debug peak so
        AFTER is this cycle's high-water), and records the staged milestone. The BEFORE snapshot at fwd_bwd 2
        (activations freed, DeepEP/cuBLAS/FA workspaces realized) is the steady-state non-torch tax; its delta
        from 30_ds_initialize attributes DeepEP+NVSHMEM+cuBLAS/FA."""
        if getattr(self, "_memory_telemetry_enabled", False) or getattr(self, "_step_peak_memory_enabled", False):
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(torch.device("cuda", self.cuda_device))
        self.maybe_mem_snapshot("BEFORE")
        self.maybe_log_cuda_mem("fwd_bwd", "BEFORE", reset_peak=True)
        self._fwd_bwd_calls = getattr(self, "_fwd_bwd_calls", 0) + 1
        self.maybe_log_mem_staged(f"40_fwd_bwd{self._fwd_bwd_calls}_before")

    def maybe_mem_after_fwd_bwd(self) -> None:
        """All per-fwd_bwd AFTER probes as one call (each self-gates). Host RSS is sampled here too: a
        CPU-offload run can be SIGKILLed (rc=137) during the optimizer step before ``step_after`` runs, so
        this pre-step reading is the last host-mem sample for it."""
        self.maybe_log_cuda_mem("fwd_bwd", "AFTER")
        self.maybe_log_host_mem("fwd_bwd_after")
        self.maybe_log_activation_offload()
        self.maybe_mem_snapshot("AFTER")
