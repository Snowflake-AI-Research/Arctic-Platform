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
"""Stage the AutoEP input of ``ds_to_universal`` with DeepNVMe.

``universal_checkpoint.stage_autoep_input`` reads each expert shard through a memory map and clones one expert at a
time, so every byte arrives through a page fault and a shallow queue, and every expert file goes through the page
cache. For a 32-rank GLM-5.3-Flash checkpoint that took 33 min on a B200 node with 8 striped NVMe drives. This module
reads, for one (layer, EP rank), the whole storage record of each of the three expert weights with one O_DIRECT read,
and writes that rank's per-expert files with ``FastFileWriter.save`` (the bytes of ``torch.save``), from many worker
processes at once. The model states are saved the same way, their tensors read from the source file. Staging takes
35 s on that node and the staged files hold the same tensors under the same names.

It needs a DeepSpeed whose ``FastFileWriter.save`` takes a ``source`` and which has ``deepspeed.io.FastFileReader``. Without
one, or when the async_io op cannot load, or when a shard's tensors are not standalone contiguous storages, or when
anything fails, ``stage_in_subprocess`` returns ``None`` and the caller stages through the page cache.

The work runs in a subprocess for the reason ``convert_to_universal`` runs the converter in one: it forks workers,
which a process holding CUDA and NCCL state must not.

Each worker holds a few DeepNVMe handles of ``queue_depth`` slots, and the kernel's ``fs.aio-max-nr`` (65536 by default)
caps the slots of all processes together, so a large ``aio_queue_depth`` fails handle creation with 48 workers.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence

logger = logging.getLogger(__name__)

_MODULE = "arctic_platform.common.utils.universal_staging"
_RESULT_SUFFIX = ".staging-result.json"
_OUTPUT_TAIL_CHARS = 4000

WORKERS = 48
# A worker's handle parallelism, fill threads and write window; one worker holds a handle, a reader and a window.
WORKER_PAR, WORKER_THREADS, WORKER_WINDOW = 1, 2, 64 << 20
# The same for the process that saves the model states while the workers run.
MAIN_PAR, MAIN_THREADS, MAIN_WINDOW = 8, 8, 256 << 20
BLOCK_SIZE, QUEUE_DEPTH = 1 << 20, 128  # defaults of the handles' block_size and queue_depth
_BLOCK = 4096  # O_DIRECT alignment of a window

# Chosen by the caller (None: the defaults above); the forked workers inherit them.
_settings: dict[str, int | None] = {"block_size": None, "queue_depth": None, "intra_op_parallelism": None}


class NotEligible(RuntimeError):
    """The checkpoint cannot be staged this way; the caller takes the page-cache path."""


def available() -> bool:
    """True if this DeepSpeed has the zip writer with a ``source`` and ``FastFileReader``, and the async_io op can build."""
    try:
        from deepspeed.io import FastFileReader  # noqa: F401
        from deepspeed.io import FastFileWriter
        from deepspeed.ops.op_builder import AsyncIOBuilder
    except ImportError:
        return False
    if "source" not in inspect.signature(FastFileWriter.save).parameters:
        return False
    try:
        return bool(AsyncIOBuilder().is_compatible(False))
    except Exception:  # an op builder that cannot probe this system
        return False


class _Aio:
    """A process's DeepNVMe handle, two page-locked write windows and reader."""

    def __init__(self, par: int, window: int, threads: int):
        import torch
        from deepspeed.io import FastFileReader
        from deepspeed.ops.op_builder import AsyncIOBuilder

        par = _settings["intra_op_parallelism"] or par
        block_size = _settings["block_size"] or BLOCK_SIZE
        queue_depth = _settings["queue_depth"] or QUEUE_DEPTH
        unit = _BLOCK * par
        window = max(unit, window // unit * unit)
        self.handle = (
            AsyncIOBuilder()
            .load(verbose=False)
            .aio_handle(
                block_size=block_size,
                queue_depth=queue_depth,
                single_submit=False,
                overlap_events=True,
                intra_op_parallelism=par,
            )
        )
        self.buffer = self.handle.new_cpu_locked_tensor(2 * window, torch.empty(0, dtype=torch.uint8))
        self.reader = FastFileReader(par, block_size, queue_depth)
        self.threads = threads
        self.stat = {"files": 0, "bytes": 0}

    def read_ranges(self, path: str, ranges: list[tuple[int, int]]):
        return self.reader.read_ranges(path, ranges)

    def save(self, obj, path: str, src_path: str | None = None) -> None:
        """``FastFileWriter.save``; tensors that are views of the memory-mapped ``src_path`` are read from it."""
        from deepspeed.io import FastFileWriter
        from deepspeed.io import FastFileWriterConfig

        config = FastFileWriterConfig(dnvme_handle=self.handle, pinned_tensor=self.buffer)
        writer = FastFileWriter(path, config, num_threads=self.threads)
        try:
            writer.save(obj, source=self.reader.mapped_source(src_path) if src_path else None)
        finally:
            writer.close()
        self.stat["files"] += 1
        self.stat["bytes"] += os.path.getsize(path)


_aios: dict[tuple, _Aio] = {}


def _aio_for_process(par: int, window: int, threads: int) -> _Aio:
    key = (os.getpid(), par, window, threads)
    if key not in _aios:
        _aios[key] = _Aio(par, window, threads)
    return _aios[key]


def _stage_task(task: tuple) -> tuple[int, int, dict]:
    """Read the three expert weights of one (layer, EP rank) and write that rank's per-expert files.

    The tensors saved are views of the read buffer, each its own storage of exactly one expert, as the page-cache
    path's clones are."""
    import torch

    from arctic_platform.common.utils import universal_checkpoint as uc

    staging, path, prefix, layer_id, rank, num_local, specs = task
    torch.set_num_threads(1)
    aio = _aio_for_process(WORKER_PAR, WORKER_WINDOW, WORKER_THREADS)
    arrays = aio.read_ranges(path, [(offset, size) for _, offset, size, _, _ in specs])
    stacks = {}
    for (weight, _, size, dtype, shape), array in zip(specs, arrays):
        stacks[weight] = (array, size // shape[0], dtype, shape[1:])
    for local in range(num_local):
        expert = rank * num_local + local
        tensors = {}
        for weight in uc._EXPERT_WEIGHTS:
            array, per_expert, dtype, shape = stacks[weight]
            expert_bytes = array[local * per_expert : (local + 1) * per_expert]
            tensors[f"{prefix}.{weight}.{expert}"] = torch.from_numpy(expert_bytes).view(dtype).view(shape)
        aio.save(tensors, os.path.join(staging, f"layer_{layer_id}_expert_{expert}_mp_rank_00_model_states.pt"))
    return sum(size for _, _, size, _, _ in specs), os.getpid(), dict(aio.stat)


def stage(
    src_tag_dir: str,
    staging_dir: str,
    expert_shards: Sequence[str],
    *,
    aio_block_size: int | None = None,
    aio_queue_depth: int | None = None,
    aio_intra_op_parallelism: int | None = None,
    workers: int | None = None,
) -> tuple[list[dict], dict]:
    """``universal_checkpoint.stage_autoep_input`` with DeepNVMe; returns the layer metadata and the I/O totals.

    Raises ``NotEligible`` when a shard's tensors are not standalone contiguous storages."""
    import torch
    from deepspeed.checkpoint.constants import AUTOEP_EXPERT_KEY_PREFIX
    from deepspeed.checkpoint.constants import AUTOEP_LAYERS_KEY
    from deepspeed.checkpoint.constants import AUTOEP_NUM_LOCAL_EXPERTS

    from arctic_platform.common.utils import expert_parallel_checkpoint as epc
    from arctic_platform.common.utils import universal_checkpoint as uc

    workers = workers or min(WORKERS, uc._usable_cpus())
    _settings.update(
        block_size=aio_block_size, queue_depth=aio_queue_depth, intra_op_parallelism=aio_intra_op_parallelism
    )
    started = time.monotonic()
    state, shards, layers = uc._staging_inputs(src_tag_dir, expert_shards)
    layout = [{n: (t.dtype, tuple(t.shape), t.stride(), t.storage_offset()) for n, t in s.items()} for s in shards]
    del shards
    records = [epc._shard_slot_offsets(path) for path in expert_shards]
    for rank, shard_layout in enumerate(layout):
        for name, (dtype, shape, stride, storage_offset) in shard_layout.items():
            expected = torch.empty(shape, dtype=dtype, device="meta")
            if storage_offset != 0 or stride != expected.stride() or records[rank][name][1] != expected.nbytes:
                raise NotEligible(f"{name!r} in expert shard {rank} is not a standalone contiguous storage")

    uc._link_source_files(src_tag_dir, staging_dir)
    tasks = []
    for layer in layers:
        prefix, num_local = layer[AUTOEP_EXPERT_KEY_PREFIX], layer[AUTOEP_NUM_LOCAL_EXPERTS]
        for rank in range(len(expert_shards)):
            specs = []
            for weight in uc._EXPERT_WEIGHTS:
                dtype, shape = layout[rank][f"{prefix}.{weight}"][:2]
                if shape[0] != num_local:
                    raise RuntimeError(f"{expert_shards[rank]!r} holds {shape[0]} experts of {prefix}.{weight}")
                offset, size = records[rank][f"{prefix}.{weight}"]
                specs.append((weight, offset, size, dtype, shape))
            tasks.append((staging_dir, expert_shards[rank], prefix, layer["moe_layer_id"], rank, num_local, specs))

    planned = time.monotonic()
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        pending = pool.map_async(_stage_task, tasks, chunksize=1)
        state[AUTOEP_LAYERS_KEY] = layers
        main_aio = _aio_for_process(MAIN_PAR, MAIN_WINDOW, MAIN_THREADS)
        # The module tensors are read from the source file with O_DIRECT rather than through their mapping.
        main_aio.save(
            state,
            os.path.join(staging_dir, uc._MODEL_STATES),
            src_path=os.path.join(src_tag_dir, uc._MODEL_STATES),
        )
        del state
        results = pending.get()
    per_worker: dict[int, dict] = (
        {}
    )  # a worker's counters are cumulative, so its result with the most files is its total
    for _, pid, stat in results:
        if pid not in per_worker or stat["files"] > per_worker[pid]["files"]:
            per_worker[pid] = stat
    totals = {
        "workers": workers,
        "tasks": len(tasks),
        "read_bytes": sum(read for read, _, _ in results),
        "files": sum(stat["files"] for stat in per_worker.values()) + main_aio.stat["files"],
        "plan_s": round(planned - started, 1),
        "total_s": round(time.monotonic() - started, 1),
    }
    return layers, totals


def stage_in_subprocess(
    src_tag_dir: str,
    staging_dir: str,
    expert_shards: Sequence[str],
    *,
    aio_block_size: int | None = None,
    aio_queue_depth: int | None = None,
    aio_intra_op_parallelism: int | None = None,
) -> list[dict] | None:
    """``stage`` in a subprocess. Returns the layer metadata, or ``None`` with nothing left in ``staging_dir`` when
    this DeepSpeed cannot do it or the attempt fails, in which case the caller stages through the page cache."""
    if not available():
        return None
    result_path = staging_dir.rstrip("/") + _RESULT_SUFFIX
    cmd = [sys.executable, "-m", _MODULE, "--src", src_tag_dir, "--staging", staging_dir, "--result", result_path]
    for flag, value in (
        ("--aio-block-size", aio_block_size),
        ("--aio-queue-depth", aio_queue_depth),
        ("--aio-intra-op-parallelism", aio_intra_op_parallelism),
    ):
        if value is not None:
            cmd += [flag, str(value)]
    cmd += ["--shards", *expert_shards]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            with open(result_path, encoding="utf-8") as f:
                result = json.load(f)
            logger.info("staged %s with DeepNVMe: %s", src_tag_dir, result["totals"])
            return result["layers"]
        reason = f"exit {proc.returncode}:\n{proc.stdout[-_OUTPUT_TAIL_CHARS:]}\n{proc.stderr[-_OUTPUT_TAIL_CHARS:]}"
    except (OSError, ValueError, KeyError) as e:
        reason = repr(e)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(result_path)
    logger.warning("DeepNVMe staging of %s failed, staging through the page cache instead: %s", src_tag_dir, reason)
    shutil.rmtree(staging_dir, ignore_errors=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True)
    parser.add_argument("--staging", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--aio-block-size", type=int)
    parser.add_argument("--aio-queue-depth", type=int)
    parser.add_argument("--aio-intra-op-parallelism", type=int)
    parser.add_argument("--shards", nargs="+", required=True)
    args = parser.parse_args()
    layers, totals = stage(
        args.src,
        args.staging,
        args.shards,
        aio_block_size=args.aio_block_size,
        aio_queue_depth=args.aio_queue_depth,
        aio_intra_op_parallelism=args.aio_intra_op_parallelism,
    )
    with open(args.result, "w", encoding="utf-8") as f:
        json.dump({"layers": layers, "totals": totals}, f)


if __name__ == "__main__":
    main()
