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
"""NCCL debugging / micro-benchmarks.

Designed to be invoked from inside a `_DeepSpeedWorker` after
`deepspeed.init_distributed`, so `torch.distributed` is already up and the
current CUDA device is set.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Powers-of-two message sizes spanning 128 MiB .. 4 GiB.
_DEFAULT_SIZES_BYTES = (
    128 * 1024**2,
    256 * 1024**2,
    512 * 1024**2,
    1 * 1024**3,
    2 * 1024**3,
    4 * 1024**3,
)


def _format_size(size_bytes: int) -> str:
    if size_bytes >= 1024**3:
        return f"{size_bytes / 1024**3:.2f}GiB"
    return f"{size_bytes / 1024**2:.0f}MiB"


def all_reduce_bandwidth_test(
    world_size: int,
    sizes_bytes: tuple[int, ...] = _DEFAULT_SIZES_BYTES,
    num_iters: int = 10,
    warmup_iters: int = 3,
    dtype: torch.dtype = torch.float32,
) -> str:
    """Benchmark NCCL all-reduce throughput across a range of message sizes.

    Runs ``num_iters`` timed all-reduces (after ``warmup_iters`` warmup
    iterations) per message size on the current CUDA device, using CUDA
    events for GPU-side timing. Reports both algorithm bandwidth
    (``size / time``) and the NCCL bus bandwidth
    (``algbw * 2 * (n-1) / n``) — see
    https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md.

    Returns a human-readable, multi-line string with one row per message
    size; identical on every rank since all ranks participate in the same
    collectives.
    """
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("all_reduce_bandwidth_test requires an initialized torch.distributed process group")
    if not torch.cuda.is_available():
        raise RuntimeError("all_reduce_bandwidth_test requires CUDA")

    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    element_size = torch.empty((), dtype=dtype).element_size()

    header = (
        "NCCL all-reduce bandwidth test "
        f"(world_size={world_size}, dtype={dtype}, "
        f"iters={num_iters}, warmup={warmup_iters})"
    )
    col_header = f"{'size':>10}  {'numel':>14}  {'time_ms':>10}  {'algbw_GB/s':>12}  {'busbw_GB/s':>12}"
    lines = [header, col_header]

    allocation_ok = torch.ones((), dtype=torch.int32, device=device)
    for size_bytes in sizes_bytes:
        numel = size_bytes // element_size
        tensor = None
        try:
            tensor = torch.ones(numel, dtype=dtype, device=device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        allocation_ok.fill_(int(tensor is not None))
        dist.all_reduce(allocation_ok, op=dist.ReduceOp.MIN)
        if not allocation_ok.item():
            del tensor
            torch.cuda.empty_cache()
            lines.append(f"{_format_size(size_bytes):>10}  {numel:>14}  OOM allocating tensor on a rank")
            continue

        for _ in range(warmup_iters):
            dist.all_reduce(tensor)
        torch.cuda.synchronize(device)
        dist.barrier()

        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        for _ in range(num_iters):
            dist.all_reduce(tensor)
        end_evt.record()
        torch.cuda.synchronize(device)

        elapsed_ms = start_evt.elapsed_time(end_evt) / num_iters
        elapsed_s = elapsed_ms / 1000.0
        # algbw: payload bytes per second moved by one rank.
        algbw_gbps = size_bytes / elapsed_s / 1e9
        # busbw: NCCL bus bandwidth for ring all-reduce.
        busbw_gbps = algbw_gbps * 2 * (world_size - 1) / max(world_size, 1)

        lines.append(
            f"{_format_size(size_bytes):>10}  {numel:>14}  "
            f"{elapsed_ms:>10.3f}  {algbw_gbps:>12.2f}  {busbw_gbps:>12.2f}"
        )

        del tensor
        torch.cuda.empty_cache()

    report = "\n".join(lines)
    if rank == 0:
        logger.info("rank=0 NCCL all-reduce bandwidth report:\n%s", report)
    return report


def canned_all_reduce_report(world_size: int, algbw_gbps: float = 100.0) -> str:
    """``all_reduce_bandwidth_test``'s report with every size at ``algbw_gbps``, for mock engines."""
    dtype = torch.float32
    num_iters, warmup_iters = 10, 3
    element_size = torch.empty((), dtype=dtype).element_size()
    busbw_gbps = algbw_gbps * 2 * (world_size - 1) / max(world_size, 1)
    lines = [
        (
            "NCCL all-reduce bandwidth test "
            f"(world_size={world_size}, dtype={dtype}, "
            f"iters={num_iters}, warmup={warmup_iters})"
        ),
        f"{'size':>10}  {'numel':>14}  {'time_ms':>10}  {'algbw_GB/s':>12}  {'busbw_GB/s':>12}",
    ]
    for size_bytes in _DEFAULT_SIZES_BYTES:
        elapsed_ms = size_bytes / (algbw_gbps * 1e9) * 1000.0
        lines.append(
            f"{_format_size(size_bytes):>10}  {size_bytes // element_size:>14}  "
            f"{elapsed_ms:>10.3f}  {algbw_gbps:>12.2f}  {busbw_gbps:>12.2f}"
        )
    return "\n".join(lines)
