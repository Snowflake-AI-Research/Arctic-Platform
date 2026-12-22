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

This is specific to expert-parallel checkpoints: it writes the layout DeepSpeed's AutoEP saves, one file per (layer,
expert), from the per-EP-rank expert shards. Nothing else a universal conversion reads or writes goes through it.

``universal_checkpoint.stage_autoep_input`` reads each expert shard through a memory map and clones one expert at a
time, so every byte arrives through a page fault and a shallow queue, and every expert file goes through the page
cache. This module reads, for one (layer, EP rank), the whole storage record of each of the three expert weights with
one O_DIRECT read, and writes that rank's per-expert files with ``FastFileWriter.save`` (the bytes of ``torch.save``),
from many worker processes at once. The model states are saved the same way, their tensors read from the source file.
The staged files hold the same tensors under the same names.

It needs a DeepSpeed whose ``FastFileWriter.save`` takes a ``source`` and which has ``deepspeed.io.FastFileReader``. Without
one, or when the async_io op cannot load, or when a shard's tensors are not standalone contiguous storages, or when the
staging subprocess fails, loses a worker, stalls or leaves no readable result, ``stage_in_subprocess`` returns ``None``
and the caller stages through the page cache. It raises if the partial staging directory cannot be removed.

The work runs in a subprocess for the reason ``convert_to_universal`` runs the converter in one: it forks workers,
which a process holding CUDA and NCCL state must not.

The kernel's ``fs.aio-max-nr`` (65536 by default) caps the async I/O slots of all processes together. A handle of
intra-op parallelism ``p`` takes ``(p + 1) * QUEUE_DEPTH`` of them and a reader holds two handles, so a worker takes 768
and the main process 3456: 40320 with ``WORKERS`` workers. Fewer workers start when fewer slots are free; when
they do not hold the main process and one worker, the page-cache path runs instead.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import inspect
import json
import logging
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import torch
from deepspeed.checkpoint.constants import AUTOEP_EXPERT_KEY_PREFIX
from deepspeed.checkpoint.constants import AUTOEP_LAYERS_KEY
from deepspeed.checkpoint.constants import AUTOEP_NUM_LOCAL_EXPERTS

from arctic_platform.common.utils import expert_parallel_checkpoint as epc
from arctic_platform.common.utils import universal_checkpoint as uc

logger = logging.getLogger(__name__)

_MODULE = "arctic_platform.common.utils.autoep_staging"
_RESULT_SUFFIX = ".staging-result.json"
_OUTPUT_TAIL_CHARS = 4000
# A stage with no storage I/O and no growth of its staging directory for _STALL_S, checked every _POLL_S, is stuck.
_STALL_S = 600
_POLL_S = 10
_REMOVE_S = 60  # how long to retry removing a failed stage's directory while its killed workers finish their writes
_PR_SET_PDEATHSIG = 1
_NOT_ELIGIBLE_EXIT = 3
_AIO_MAX_NR, _AIO_NR = "/proc/sys/fs/aio-max-nr", "/proc/sys/fs/aio-nr"

WORKERS = 48
MEMORY_SHARE = 0.5  # of the available host memory the staging buffers may lock
# A worker's handle parallelism, fill threads and write window; one worker holds a handle, a reader and two windows.
WORKER_PAR, WORKER_THREADS, WORKER_WINDOW = 1, 2, 64 << 20
# The same for the process that saves the model states while the workers run.
MAIN_PAR, MAIN_THREADS, MAIN_WINDOW = 8, 8, 256 << 20
BLOCK_SIZE, QUEUE_DEPTH = 1 << 20, 128
_BLOCK = 4096  # O_DIRECT alignment of a window


class NotEligible(RuntimeError):
    """The checkpoint cannot be staged this way on this host; the caller takes the page-cache path."""


def unavailable_reason() -> str | None:
    """Why this DeepSpeed cannot stage this way, or ``None`` when it has the zip writer with a ``source`` and
    ``FastFileReader``, and the async_io op can build."""
    try:
        from deepspeed.io import FastFileReader  # noqa: F401
        from deepspeed.io import FastFileWriter
        from deepspeed.ops.op_builder import AsyncIOBuilder
    except ImportError as e:
        return f"this DeepSpeed has no deepspeed.io.FastFileReader or FastFileWriter ({e})"
    if "source" not in inspect.signature(FastFileWriter.save).parameters:
        return "this DeepSpeed's FastFileWriter.save takes no source"
    try:
        from deepspeed.git_version_info import installed_ops
    except ImportError:
        installed_ops = {}
    if installed_ops.get("async_io"):
        return None  # a prebuilt op loads without the compiler and libaio headers is_compatible's test build needs
    try:
        compatible = AsyncIOBuilder().is_compatible(False)
    except Exception as e:  # an op builder that cannot probe this system
        return f"the async_io op cannot probe this system: {e!r}"
    return None if compatible else "the async_io op cannot build on this system"


def available() -> bool:
    return unavailable_reason() is None


class _Aio:
    """A process's DeepNVMe handle, two page-locked write windows and reader."""

    def __init__(self, par: int, window: int, threads: int):
        from deepspeed.io import FastFileReader
        from deepspeed.ops.op_builder import AsyncIOBuilder

        unit = _BLOCK * par
        window = max(unit, window // unit * unit)
        self.handle = (
            AsyncIOBuilder()
            .load(verbose=False)
            .aio_handle(
                block_size=BLOCK_SIZE,
                queue_depth=QUEUE_DEPTH,
                single_submit=False,
                overlap_events=True,
                intra_op_parallelism=par,
            )
        )
        self.buffer = self.handle.new_cpu_locked_tensor(2 * window, torch.empty(0, dtype=torch.uint8))
        self.reader = FastFileReader(par, BLOCK_SIZE, QUEUE_DEPTH)
        self.threads = threads
        self.files = 0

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
        self.files += 1


_aios: dict[tuple, _Aio] = {}


def _aio_for_process(par: int, window: int, threads: int) -> _Aio:
    key = (os.getpid(), par, window, threads)
    if key not in _aios:
        _aios[key] = _Aio(par, window, threads)
    return _aios[key]


def _stage_task(task: tuple) -> tuple[int, int, int]:
    """Read the three expert weights of one (layer, EP rank) and write that rank's per-expert files.

    The tensors saved are views of the read buffer, each its own storage of exactly one expert, as the page-cache
    path's clones are. Returns the bytes read, this worker's pid and the files it has written so far."""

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
    return sum(size for _, _, size, _, _ in specs), os.getpid(), aio.files


def _aio_slots(par: int) -> int:
    """``fs.aio-max-nr`` slots of a process's handle and reader of intra-op parallelism ``par``."""
    return 3 * (par + 1) * QUEUE_DEPTH


def _free_aio_slots() -> int | None:
    try:
        with open(_AIO_MAX_NR, encoding="utf-8") as limit, open(_AIO_NR, encoding="utf-8") as used:
            return int(limit.read()) - int(used.read())
    except (OSError, ValueError):
        return None


def _worker_count(tasks: list[tuple]) -> int:
    """Workers for ``tasks``: at most ``WORKERS``, one per usable CPU and per task, and as many as ``MEMORY_SHARE`` of the
    available host memory and the free async I/O slots hold beside the main process's. The rest of the memory is left
    to what the buffers do not count: each worker's own pages and the trainer's.

    A worker's reader keeps a buffer as large as the largest task it has read, beside its write windows. The main
    process holds two write windows and its reader's two source buffers of about a window each.

    Raises ``NotEligible`` when host memory or the free async I/O slots do not hold one worker."""

    workers = max(1, min(WORKERS, uc._usable_cpus(), len(tasks)))
    memory = uc._available_memory_bytes()
    if memory is not None and tasks:
        largest = max(sum(size for _, _, size, _, _ in specs) for *_, specs in tasks)
        fit = max(0, int(memory * MEMORY_SHARE) - 4 * MAIN_WINDOW) // (largest + 2 * WORKER_WINDOW)
        if fit < 1:
            raise NotEligible(f"{memory} bytes of available memory do not hold a staging worker for {largest} bytes")
        workers = min(workers, fit)
    slots = _free_aio_slots()
    if slots is not None:
        fit = (slots - _aio_slots(MAIN_PAR)) // _aio_slots(WORKER_PAR)
        if fit < 1:
            raise NotEligible(f"{slots} free fs.aio-max-nr slots do not hold the staging processes")
        workers = min(workers, fit)
    return workers


def _die_with_parent(parent: int) -> None:
    """Have the kernel kill this process when ``parent`` exits.

    The stage runs in its own session, which a launcher's kill of the job's process group does not reach, and a parent
    that is killed does not run the cleanup that would stop it."""
    try:
        failed = (
            ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, ctypes.c_ulong(signal.SIGKILL), 0, 0, 0) != 0
        )
    except (OSError, AttributeError):  # no prctl: not Linux
        failed = False
    # A process that cannot be tied to its parent would outlive a killed trainer: stop, and the stage falls back.
    if failed or os.getppid() != parent:  # or the parent exited before the death signal was set
        os._exit(1)


def stage(src_tag_dir: str, staging_dir: str, expert_shards: Sequence[str]) -> tuple[list[dict], dict]:
    """``universal_checkpoint.stage_autoep_input`` with DeepNVMe; returns the layer metadata and the I/O totals.

    Raises ``NotEligible``, before writing anything, when a shard's tensors are not standalone contiguous storages or
    the host cannot hold a staging worker."""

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

    tasks = []
    for layer in layers:
        prefix, num_local = layer[AUTOEP_EXPERT_KEY_PREFIX], layer[AUTOEP_NUM_LOCAL_EXPERTS]
        for rank in range(len(expert_shards)):
            specs = []
            for weight in uc._EXPERT_WEIGHTS:
                dtype, shape = layout[rank][f"{prefix}.{weight}"][:2]
                offset, size = records[rank][f"{prefix}.{weight}"]
                specs.append((weight, offset, size, dtype, shape))
            tasks.append((staging_dir, expert_shards[rank], prefix, layer["moe_layer_id"], rank, num_local, specs))

    workers = _worker_count(tasks)
    uc._link_source_files(src_tag_dir, staging_dir)
    planned = time.monotonic()
    # A worker that dies fails the futures with BrokenProcessPool; with multiprocessing.Pool its task would never return.
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=_die_with_parent,
        initargs=(os.getpid(),),
    ) as pool:
        futures = [pool.submit(_stage_task, task) for task in tasks]
        try:
            state[AUTOEP_LAYERS_KEY] = layers
            main_aio = _aio_for_process(MAIN_PAR, MAIN_WINDOW, MAIN_THREADS)
            # The module tensors are read from the source file with O_DIRECT rather than through their mapping.
            main_aio.save(
                state,
                os.path.join(staging_dir, uc._MODEL_STATES),
                src_path=os.path.join(src_tag_dir, uc._MODEL_STATES),
            )
            del state
            results = [future.result() for future in futures]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    # A worker's file count is cumulative, so its largest is its total.
    files: dict[int, int] = {}
    for _, pid, count in results:
        files[pid] = max(files.get(pid, 0), count)
    totals = {
        "workers": workers,
        "tasks": len(tasks),
        "read_bytes": sum(read for read, _, _ in results),
        "files": sum(files.values()) + main_aio.files,
        "plan_s": round(planned - started, 1),
        "total_s": round(time.monotonic() - started, 1),
    }
    return layers, totals


def _group_io_bytes(pgid: int) -> int:
    """Bytes the processes of group ``pgid`` have read from and written to storage (0 without ``/proc``)."""
    try:
        pids = [name for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return 0
    total = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                if int(f.read().rsplit(")", 1)[1].split()[2]) != pgid:
                    continue
            with open(f"/proc/{pid}/io", encoding="utf-8") as f:
                total += sum(int(line.split()[1]) for line in f if line.startswith(("read_bytes:", "write_bytes:")))
        except (OSError, ValueError, IndexError):
            continue
    return total


def _progress(proc: subprocess.Popen, staging_dir: str) -> tuple[int, int, int]:
    """The staging subprocess's storage I/O, and the entries in ``staging_dir`` and their allocated bytes.

    ``FastFileWriter`` sizes a file before writing it, so sizes do not move while it is written; its blocks do."""
    entries = allocated = 0
    with contextlib.suppress(FileNotFoundError), os.scandir(staging_dir) as scan:
        for entry in scan:
            entries += 1
            with contextlib.suppress(FileNotFoundError):
                allocated += entry.stat(follow_symlinks=False).st_blocks
    return _group_io_bytes(proc.pid), entries, allocated


def _wait_while_staging(proc: subprocess.Popen, staging_dir: str) -> bool:
    """Wait for ``proc`` to exit; ``True``, with ``proc`` still running, once it stops making progress."""
    progress, since = None, time.monotonic()
    while True:
        try:
            proc.wait(timeout=_POLL_S)
            return False
        except subprocess.TimeoutExpired:
            pass
        current = _progress(proc, staging_dir)
        if current != progress:
            progress, since = current, time.monotonic()
        elif time.monotonic() - since >= _STALL_S:
            return True


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Kill ``proc`` and the workers it forked, which would go on writing into the staging directory."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _remove_staging(staging_dir: str) -> None:
    """Remove ``staging_dir``, retrying while a killed worker finishes the write it was in."""
    deadline = time.monotonic() + _REMOVE_S
    while True:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if not os.path.lexists(staging_dir):
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"{staging_dir!r} is still there {_REMOVE_S}s after its DeepNVMe staging was killed")
        time.sleep(1)


def stage_in_subprocess(src_tag_dir: str, staging_dir: str, expert_shards: Sequence[str]) -> list[dict] | None:
    """``stage`` in a subprocess. Returns the layer metadata, or ``None`` with nothing left in ``staging_dir`` when
    this DeepSpeed cannot do it or the attempt fails, in which case the caller stages through the page cache. Raises
    ``RuntimeError`` if a failed attempt's ``staging_dir`` cannot be removed.

    The caller validates the checkpoint first (``universal_checkpoint._staging_inputs``), so a failure here is one of
    this path's, not of the checkpoint."""
    reason = unavailable_reason()
    if reason is not None:
        logger.info("staging %s through the page cache: %s", src_tag_dir, reason)
        return None
    result_path = staging_dir.rstrip("/") + _RESULT_SUFFIX
    cmd = [sys.executable, "-m", _MODULE, "--src", src_tag_dir, "--staging", staging_dir, "--result", result_path]
    cmd += ["--parent", str(os.getpid()), "--shards", *expert_shards]
    proc = None
    try:
        with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            stalled = _wait_while_staging(proc, staging_dir)
            log.seek(0)
            output = log.read()[-_OUTPUT_TAIL_CHARS:]
        if stalled:
            reason = f"no progress for {_STALL_S}s:\n{output}"
        elif proc.returncode == 0:
            with open(result_path, encoding="utf-8") as f:
                result = json.load(f)
            logger.info("staged %s with DeepNVMe: %s", src_tag_dir, result["totals"])
            return result["layers"]
        elif proc.returncode == _NOT_ELIGIBLE_EXIT:
            logger.info("staging %s through the page cache: %s", src_tag_dir, output.strip())
            return None
        else:
            reason = f"exit {proc.returncode}:\n{output}"
    except (OSError, ValueError, KeyError) as e:
        reason = repr(e)
    finally:
        if proc is not None and proc.returncode != 0:
            _kill_process_group(proc)
        with contextlib.suppress(FileNotFoundError):
            os.remove(result_path)
    logger.warning("DeepNVMe staging of %s failed, staging through the page cache instead: %s", src_tag_dir, reason)
    _remove_staging(staging_dir)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True)
    parser.add_argument("--staging", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--shards", nargs="+", required=True)
    args = parser.parse_args()
    _die_with_parent(args.parent)
    try:
        layers, totals = stage(args.src, args.staging, args.shards)
    except NotEligible as e:
        print(e)
        sys.exit(_NOT_ELIGIBLE_EXIT)
    with open(args.result, "w", encoding="utf-8") as f:
        json.dump({"layers": layers, "totals": totals}, f)


if __name__ == "__main__":
    main()
