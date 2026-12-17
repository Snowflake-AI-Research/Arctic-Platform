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

"""CPU threads and binding for a training worker.

Ray starts an actor that claims no CPUs with ``OMP_NUM_THREADS=1`` and no CPU binding, so a CPU optimizer (DeepSpeed
CPU Adam) runs on one thread: 10-138 s per step on 4B-32B models against 1-6 s with the cores of the GPU's NUMA node.
The job options here give each worker its share of those cores:

- ``worker_cpus``: ``"auto"`` (default) splits the physical cores of each NUMA node among this job's workers whose GPUs
  are on it; an integer sets the thread count directly; ``"inherit"`` leaves the inherited environment alone.
- ``cpu_binding``: ``"numa"`` (default) pins each worker to its own cores on its GPU's NUMA node and prefers that node
  for its memory (preferred, not bound, so host offload can still use other nodes); ``"none"`` only sets threads.

Under ``"auto"``, an ``OMP_NUM_THREADS`` other than Ray's default of 1 is taken as the user's choice and kept, so a
launch under ``OMP_NUM_THREADS=N numactl ...`` behaves as before. Must run before the optimizer creates its thread pool.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import socket
from dataclasses import dataclass
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

WORKER_CPUS_MODES = ("auto", "inherit")
CPU_BINDINGS = ("numa", "none")

_SYSFS = Path("/sys")
_MPOL_PREFERRED = 1
_SYS_SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}


@dataclass(frozen=True)
class CpuPlan:
    """What one worker should use: ``threads`` OpenMP threads, pinned to ``cpus`` (None: unbound) on ``numa_node``."""

    threads: int | None
    cpus: tuple[int, ...] | None
    numa_node: int | None
    reason: str


def parse_cpulist(text: str) -> list[int]:
    """Parse a sysfs cpulist such as ``0-47,96-143``."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


def node_physical_cores(node: int, sysfs: Path = _SYSFS) -> list[tuple[int, ...]]:
    """The physical cores of a NUMA node, each as the tuple of its logical CPUs (hyperthread siblings), in core order."""
    cpus = parse_cpulist((sysfs / f"devices/system/node/node{node}/cpulist").read_text())
    cores: dict[tuple[int, int], list[int]] = {}
    for cpu in cpus:
        topo = sysfs / f"devices/system/cpu/cpu{cpu}/topology"
        package = int((topo / "physical_package_id").read_text())
        core = int((topo / "core_id").read_text())
        cores.setdefault((package, core), []).append(cpu)
    return [tuple(sorted(c)) for c in sorted(cores.values(), key=min)]


def gpu_numa_node(device: int = 0, sysfs: Path = _SYSFS) -> int | None:
    """NUMA node of a CUDA device from its PCI address, or None when the platform does not report one."""
    try:
        props = torch.cuda.get_device_properties(device)
        address = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        node = int((sysfs / f"bus/pci/devices/{address}/numa_node").read_text())
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None
    return node if node >= 0 else None


def plan_worker_cpus(
    worker_cpus: str | int,
    cpu_binding: str,
    *,
    inherited_omp: str | None,
    numa_node: int | None,
    node_cores: list[tuple[int, ...]],
    local_index: int,
    local_count: int,
) -> CpuPlan:
    """Decide one worker's threads and CPUs.

    ``local_index`` / ``local_count`` place this worker among the job's workers on the same host and NUMA node; they
    get disjoint, equal slices of ``node_cores``.
    """
    if cpu_binding not in CPU_BINDINGS:
        raise ValueError(f"cpu_binding must be one of {CPU_BINDINGS}, got {cpu_binding!r}")
    if isinstance(worker_cpus, bool) or not (
        worker_cpus in WORKER_CPUS_MODES or (isinstance(worker_cpus, int) and worker_cpus > 0)
    ):
        raise ValueError(f"worker_cpus must be one of {WORKER_CPUS_MODES} or a positive int, got {worker_cpus!r}")
    if worker_cpus == "inherit":
        return CpuPlan(None, None, None, "inherit")

    share: list[tuple[int, ...]] = []
    if numa_node is not None and node_cores and local_count > 0:
        per = max(1, len(node_cores) // local_count)
        start = min(local_index * per, len(node_cores) - per)
        share = node_cores[start : start + per]

    if isinstance(worker_cpus, int):
        threads, reason = worker_cpus, "worker_cpus"
    elif inherited_omp not in (None, "", "1"):
        threads, reason = int(inherited_omp), "inherited OMP_NUM_THREADS"
    elif share:
        threads, reason = len(share), f"{len(share)} of {len(node_cores)} cores on NUMA node {numa_node}"
    else:
        threads, reason = os.cpu_count() or 1, "no NUMA topology; all CPUs"

    cpus = None
    if cpu_binding == "numa" and share:
        cpus = tuple(sorted(cpu for core in share for cpu in core))
    return CpuPlan(threads, cpus, numa_node if cpus else None, reason)


def _prefer_numa_node(node: int) -> bool:
    """Prefer ``node`` for this thread's future allocations (set_mempolicy MPOL_PREFERRED); False if unsupported."""
    number = _SYS_SET_MEMPOLICY.get(platform.machine())
    if number is None:
        return False
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    mask = (ctypes.c_ulong * (node // bits + 1))()
    mask[node // bits] = 1 << (node % bits)
    libc = ctypes.CDLL(None, use_errno=True)
    return libc.syscall(number, _MPOL_PREFERRED, mask, ctypes.c_ulong(len(mask) * bits + 1)) == 0


def apply_worker_cpus(worker_cpus: str | int = "auto", cpu_binding: str = "numa", *, world_size: int = 1) -> CpuPlan:
    """Set this worker's OpenMP threads, CPU affinity and memory preference from the job options.

    With more than one rank, runs a collective to learn which ranks share this host and NUMA node, so call it on every
    rank after the process group is up.
    """
    numa_node = gpu_numa_node() if torch.cuda.is_available() else None
    key = (socket.gethostname(), numa_node)
    keys = [key]
    if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        keys = [None] * world_size
        torch.distributed.all_gather_object(keys, key)
    rank = torch.distributed.get_rank() if len(keys) > 1 else 0
    same = [r for r, k in enumerate(keys) if k == key]
    try:
        node_cores = node_physical_cores(numa_node) if numa_node is not None else []
    except OSError:
        node_cores = []
    plan = plan_worker_cpus(
        worker_cpus,
        cpu_binding,
        inherited_omp=os.environ.get("OMP_NUM_THREADS"),
        numa_node=numa_node,
        node_cores=node_cores,
        local_index=same.index(rank),
        local_count=len(same),
    )
    if plan.threads is None:
        logger.info("worker_cpus=inherit: OMP_NUM_THREADS=%s", os.environ.get("OMP_NUM_THREADS"))
        return plan
    os.environ["OMP_NUM_THREADS"] = str(plan.threads)
    torch.set_num_threads(plan.threads)
    preferred = False
    if plan.cpus is not None:
        os.sched_setaffinity(0, plan.cpus)
        preferred = _prefer_numa_node(plan.numa_node)
    logger.warning(
        "worker cpus: threads=%d (%s) affinity=%s numa_node=%s memory_preferred=%s",
        plan.threads,
        plan.reason,
        f"{len(plan.cpus)} cpus" if plan.cpus is not None else "unchanged",
        plan.numa_node,
        preferred,
    )
    return plan


__all__ = [
    "CPU_BINDINGS",
    "CpuPlan",
    "WORKER_CPUS_MODES",
    "apply_worker_cpus",
    "gpu_numa_node",
    "node_physical_cores",
    "parse_cpulist",
    "plan_worker_cpus",
]
