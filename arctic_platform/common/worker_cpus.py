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

- ``worker_cpus``: ``"auto"`` (default) claims the worker's GPU's share of the node's logical CPUs from Ray and runs one
  thread per physical core of its binding: at least the GPU's share of its NUMA node, more when the claim covers more
  (capped by the node); an integer claims and runs that many; ``"inherit"`` claims none and leaves the inherited
  environment alone.
- ``cpu_binding``: ``"numa"`` (default) pins each worker to cores on its GPU's NUMA node, the slice at its GPU's position
  among that node's GPUs (so workers on different GPUs do not overlap), and prefers that node for its memory
  (preferred, not bound, so host offload can still use other nodes); ``"none"`` only sets threads.

Each worker decides alone from sysfs and its Ray claim, with no collective. Under ``"auto"``, an inherited
``OMP_NUM_THREADS`` is taken as the user's choice and kept, unless it is the value Ray sets itself (1, or the actor's
CPU claim), so a launch under ``OMP_NUM_THREADS=N numactl ...`` behaves as before. Must run before the optimizer
creates its thread pool.

Before any actor is created, :func:`worker_cpu_options` checks the claim against the cluster: one no node layout can
ever satisfy is lowered to the largest that fits, with a warning. When other actors hold CPUs now, an ``"auto"`` claim
takes what is free (they may hold them for the whole job), and an explicit integer waits, with a warning. Ray CPU claims are scheduling accounting; they do not pin or limit the process.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


def _nvidia_gpu_addresses(sysfs: Path) -> list[str]:
    addresses = []
    for dev in sorted((sysfs / "bus/pci/devices").glob("*")):
        try:
            if (dev / "vendor").read_text().strip() == "0x10de" and (dev / "class").read_text().startswith("0x03"):
                addresses.append(dev.name)
        except OSError:
            continue
    return addresses


def gpu_placement(device: int = 0, sysfs: Path = _SYSFS) -> tuple[int, int, int] | None:
    """``(numa_node, index, count)`` of a CUDA device: its NUMA node and its position among the node's NVIDIA GPUs.

    None when the platform does not report a NUMA node for the device.
    """
    try:
        props = torch.cuda.get_device_properties(device)
        address = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        node = int((sysfs / f"bus/pci/devices/{address}/numa_node").read_text())
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None
    if node < 0:
        return None
    peers = []
    for peer in _nvidia_gpu_addresses(sysfs):
        try:
            if int((sysfs / f"bus/pci/devices/{peer}/numa_node").read_text()) == node:
                peers.append(peer)
        except (OSError, ValueError):
            continue
    if address not in peers:
        peers = sorted(peers + [address])
    return node, peers.index(address), len(peers)


def check_worker_cpus_options(worker_cpus: Any, cpu_binding: Any) -> None:
    """Raise ValueError unless the two job options have valid values."""
    if cpu_binding not in CPU_BINDINGS:
        raise ValueError(f"cpu_binding must be one of {CPU_BINDINGS}, got {cpu_binding!r}")
    if isinstance(worker_cpus, bool) or not (
        worker_cpus in WORKER_CPUS_MODES or (isinstance(worker_cpus, int) and worker_cpus > 0)
    ):
        raise ValueError(f"worker_cpus must be one of {WORKER_CPUS_MODES} or a positive int, got {worker_cpus!r}")


def plan_worker_cpus(
    worker_cpus: str | int,
    cpu_binding: str,
    *,
    inherited_omp: str | None,
    ray_cpus: float | None = None,
    numa_node: int | None,
    node_cores: list[tuple[int, ...]],
    gpu_index: int = 0,
    gpus_on_node: int = 1,
) -> CpuPlan:
    """Decide one worker's threads and CPUs.

    ``node_cores`` are the physical cores of the GPU's NUMA node; the worker's GPU is number ``gpu_index`` of the
    ``gpus_on_node`` GPUs on it. ``ray_cpus`` is the actor's Ray CPU claim, which Ray also writes into
    ``OMP_NUM_THREADS``; an inherited value equal to it (or to Ray's unclaimed default of 1) is not a user choice.

    The binding covers the largest of: the GPU's static share of its NUMA node, the cores a larger Ray claim covers (one
    visible GPU claims the whole node), and the requested thread count (``worker_cpus`` or a user-set
    ``OMP_NUM_THREADS``), capped by the node. A claim never shrinks it below the static share: a worker rebuilt while
    its predecessor still holds the CPUs claims little or nothing, and Ray then reports its default of 1 CPU.
    """
    check_worker_cpus_options(worker_cpus, cpu_binding)
    if worker_cpus == "inherit":
        return CpuPlan(None, None, None, "inherit")
    ray_defaults = {"", "1"} | ({str(int(ray_cpus))} if ray_cpus else set())
    if isinstance(worker_cpus, int):
        requested = worker_cpus
    elif inherited_omp is not None and inherited_omp not in ray_defaults:
        requested = int(inherited_omp)
    else:
        requested = 0

    share: list[tuple[int, ...]] = []
    if numa_node is not None and node_cores:
        per_core = len(node_cores[0])
        want = len(node_cores) // max(1, gpus_on_node)
        want = max(want, int(ray_cpus or 0) // per_core, requested)
        want = min(max(1, want), len(node_cores))
        start = min(gpu_index * want, len(node_cores) - want)
        share = node_cores[start : start + want]

    if isinstance(worker_cpus, int):
        threads, reason = worker_cpus, "worker_cpus"
    elif requested:
        threads, reason = requested, "inherited OMP_NUM_THREADS"
    elif share:
        threads, reason = len(share), f"{len(share)} of {len(node_cores)} cores on NUMA node {numa_node}"
    else:
        threads, reason = int(ray_cpus or 0) or os.cpu_count() or 1, "no NUMA topology"

    cpus = None
    if cpu_binding == "numa" and share:
        cpus = tuple(sorted(cpu for core in share for cpu in core))
    return CpuPlan(threads, cpus, numa_node if cpus else None, reason)


def ray_cpu_claim(worker_cpus: str | int, gpu_nodes: list[tuple[float, float]]) -> int:
    """CPUs one worker asks Ray for: ``"auto"`` the per-GPU share of the smallest GPU node's logical CPUs.

    ``gpu_nodes`` lists each GPU node's total ``(CPU, GPU)`` resources.
    """
    if worker_cpus == "inherit":
        return 0
    if isinstance(worker_cpus, int):
        return worker_cpus
    shares = [int(cpus // gpus) for cpus, gpus in gpu_nodes if gpus >= 1]
    return min(shares) if shares else 0


def worker_capacity(claim: int, gpu_nodes: list[tuple[float, float]]) -> int:
    """How many one-GPU workers claiming ``claim`` CPUs each the nodes can hold at once."""
    total = 0
    for cpus, gpus in gpu_nodes:
        slots = int(gpus)
        total += slots if claim <= 0 else min(slots, int(cpus // claim))
    return total


def schedulable_claim(claim: int, workers: int, gpu_nodes: list[tuple[float, float]]) -> int:
    """The largest per-worker CPU claim up to ``claim`` at which ``workers`` one-GPU workers fit on the nodes."""
    for c in range(claim, 0, -1):
        if worker_capacity(c, gpu_nodes) >= workers:
            return c
    return 0


def _ray_gpu_nodes() -> list[tuple[float, float]]:
    import ray

    nodes = []
    for node in ray.nodes():
        resources = node.get("Resources", {})
        if node.get("Alive") and resources.get("GPU", 0) >= 1:
            nodes.append((float(resources.get("CPU", 0)), float(resources["GPU"])))
    return nodes


def worker_cpu_options(job_config: dict, workers: int, *, bundle_cpus: float | None = None) -> dict:
    """``num_cpus`` for one-GPU worker actors, checked against the Ray cluster before any of them is created.

    A claim that no layout of ``workers`` actors on the cluster's GPU nodes can satisfy would leave them pending
    forever; it is lowered to the largest claim that fits, with a warning. Inside a placement-group bundle
    (``bundle_cpus``), the claim is capped by the CPUs the bundle reserves. Returns ``{}`` for ``"inherit"``.
    """
    import ray

    worker_cpus = job_config.get("worker_cpus", "auto")
    check_worker_cpus_options(worker_cpus, job_config.get("cpu_binding", "numa"))
    if not ray.is_initialized():
        return {}
    gpu_nodes = _ray_gpu_nodes()
    claim = ray_cpu_claim(worker_cpus, gpu_nodes)
    if claim <= 0:
        return {}
    if bundle_cpus is None and worker_capacity(0, gpu_nodes) < workers:
        logger.warning(
            "worker_cpus: %d worker(s) need one GPU each but the GPU nodes (CPU, GPU) %s have fewer; GPUs, not CPUs,"
            " limit scheduling",
            workers,
            gpu_nodes,
        )
        return {"num_cpus": claim}
    if bundle_cpus is not None:
        if claim > bundle_cpus:
            logger.warning(
                "worker_cpus: claiming the %g CPUs each placement-group bundle reserves, not %d", bundle_cpus, claim
            )
        return {"num_cpus": min(claim, bundle_cpus)}
    fit = schedulable_claim(claim, workers, gpu_nodes)
    if fit < claim:
        logger.warning(
            "worker_cpus: %d worker(s) claiming %d CPUs each can never be scheduled on these GPU nodes (CPU, GPU) %s;"
            " claiming %d instead. Threads and CPU binding are unaffected. Set worker_cpus to an int <= %d, or start"
            " Ray with more CPUs (ray start --num-cpus).",
            workers,
            claim,
            gpu_nodes,
            fit,
            max(fit, 1),
        )
        claim = fit
        if claim <= 0:
            return {}
    available = float(ray.available_resources().get("CPU", 0))
    if available < claim * workers:
        if worker_cpus == "auto":
            # Long-lived actors (the Ray server's own state actor among them) can hold CPUs for the whole job, so an
            # "auto" claim waiting on them could wait forever. Take what is free instead; threads are unaffected.
            lowered = int(available // workers)
            logger.warning(
                "worker_cpus: auto claim of %d CPUs per worker lowered to %d, the CPUs free now for %d worker(s)",
                claim,
                lowered,
                workers,
            )
            return {"num_cpus": lowered} if lowered > 0 else {}
        logger.warning(
            "worker_cpus: %d worker(s) need %d CPUs but only %g are free now; they wait until other actors release"
            " them",
            workers,
            claim * workers,
            available,
        )
    return {"num_cpus": claim}


def _ray_assigned_cpus() -> float | None:
    try:
        import ray

        if not ray.is_initialized():
            return None
        return ray.get_runtime_context().get_assigned_resources().get("CPU")
    except Exception:
        return None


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


def apply_worker_cpus(worker_cpus: str | int = "auto", cpu_binding: str = "numa") -> CpuPlan:
    """Set this worker's OpenMP threads, CPU affinity and memory preference from the job options."""
    placement = gpu_placement() if torch.cuda.is_available() else None
    numa_node, gpu_index, gpus_on_node = placement or (None, 0, 1)
    try:
        node_cores = node_physical_cores(numa_node) if numa_node is not None else []
    except OSError:
        node_cores = []
    ray_cpus = _ray_assigned_cpus()
    plan = plan_worker_cpus(
        worker_cpus,
        cpu_binding,
        inherited_omp=os.environ.get("OMP_NUM_THREADS"),
        ray_cpus=ray_cpus,
        numa_node=numa_node,
        node_cores=node_cores,
        gpu_index=gpu_index,
        gpus_on_node=gpus_on_node,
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
        "worker cpus: threads=%d (%s) affinity=%s numa_node=%s gpu=%d/%d memory_preferred=%s ray_cpus=%s",
        plan.threads,
        plan.reason,
        f"{len(plan.cpus)} cpus" if plan.cpus is not None else "unchanged",
        plan.numa_node,
        gpu_index,
        gpus_on_node,
        preferred,
        ray_cpus,
    )
    return plan


__all__ = [
    "CPU_BINDINGS",
    "CpuPlan",
    "WORKER_CPUS_MODES",
    "apply_worker_cpus",
    "check_worker_cpus_options",
    "gpu_placement",
    "node_physical_cores",
    "parse_cpulist",
    "plan_worker_cpus",
    "ray_cpu_claim",
    "schedulable_claim",
    "worker_capacity",
    "worker_cpu_options",
]
