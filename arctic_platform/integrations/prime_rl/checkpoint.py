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

"""Periodic checkpoints of a Cortex run, and the records a resume picks one from.

The training sub-job's checkpoints stay in the Cortex job's checkpoint store. The orchestrator
saves its own state (progress counters, the train source's sampling state) when it ships the
batch of a checkpoint step, in ``checkpoints/step_N/orchestrator/``. After the Cortex save of
step N, the worker copies that directory to ``cortex_checkpoints/step_N/orchestrator/`` and
appends one record to ``cortex_checkpoints.jsonl``: the Cortex checkpoint id, the job that holds
it, the training sub-job's shape, the sha256 of every copied file, and a log-prob probe of the
policy. The copy is the orchestrator state a resume loads: the orchestrator rewrites its latest
step checkpoint when it exits, from a train source that has moved on.

The record line is the commit point. It is written last (after the Cortex save and the copy) in
one fsynced append, so a step is resumable if and only if its record is complete: a crash before
it leaves a Cortex checkpoint no record references and possibly a staging copy, which the next
launch removes, and a torn last line is ignored.

On the micro-batch line the orchestrator writes one atomic ``progress.pt`` holding both parts of
its state, and a resume hands the copy to it as ``orchestrator.resume.dir``. On the sample line
it writes ``train_source.pt`` and ``progress.pt`` and, in versions that support resuming here,
marks the pair complete with a ``DONE`` file (``prime_rl.orchestrator.ckpt.DONE_MARKER``); the
worker copies the step only while that marker stands, and a resume restores the copy into
``checkpoints/step_N/orchestrator/`` for ``ckpt.resume_step``.
"""

import hashlib
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

import orjson
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import get_all_ckpt_steps
from prime_rl.utils.pathing import get_ckpt_dir
from prime_rl.utils.pathing import get_step_path

CHECKPOINTS_FILE = "cortex_checkpoints.jsonl"
# Records past a resume point, which the resumed run no longer descends from, and pruned records.
SUPERSEDED_CHECKPOINTS_FILE = "cortex_checkpoints.superseded.jsonl"
SNAPSHOTS_DIR = "cortex_checkpoints"
ORCHESTRATOR_DIR = "orchestrator"
PROGRESS_FILE = "progress.pt"
TRAIN_SOURCE_FILE = "train_source.pt"
ORCHESTRATOR_STATE = Path(ORCHESTRATOR_DIR) / PROGRESS_FILE
# Copies in progress; the next launch removes any a crash left behind.
STAGING_PREFIX = ".tmp_"
CHECKPOINT_ID = re.compile(r"cp_[0-9a-fA-F-]+")
# The durable id is the cp_<uuid> segment of the save result's stage_path.
CHECKPOINT_ID_PATTERN = re.compile(rf"/checkpoints/({CHECKPOINT_ID.pattern})/")
SHAPE_KEYS = ("model", "num_gpus", "sp_size", "ep", "model_provider")


class CheckpointRecordError(ValueError):
    """No usable checkpoint record to resume from."""


class OrchestratorStateChanged(RuntimeError):
    """The orchestrator rewrote a step's state while the worker copied it."""


def checkpoint_due(step: int, interval: int | None, max_steps: int | None) -> bool:
    """Every ``interval`` steps, and after the last step."""
    if interval is None:
        return False
    return step % interval == 0 or step == max_steps


def training_shape(cortex, trainer) -> dict[str, Any]:
    """What a resumable checkpoint is tied to: the model and the training sub-job's parallelism."""
    return {
        "model": trainer.model.name,
        "num_gpus": cortex.training.num_gpus,
        "sp_size": cortex.training.sp_size,
        "ep": trainer.model.ep,
        "model_provider": cortex.training.model_provider,
    }


def orchestrator_state_dir(output_dir: Path, step: int) -> Path:
    """Where the orchestrator saves its state after shipping the batch of ``step``."""
    return get_step_path(get_ckpt_dir(output_dir), step) / ORCHESTRATOR_DIR


def orchestrator_state_path(output_dir: Path, step: int) -> Path:
    return orchestrator_state_dir(output_dir, step) / PROGRESS_FILE


def orchestrator_state_ready(output_dir: Path, step: int, done_marker: str | None) -> bool:
    """Whether the orchestrator's state of ``step`` is complete: its ``done_marker``, else its ``progress.pt``."""
    return (orchestrator_state_dir(output_dir, step) / (done_marker or PROGRESS_FILE)).exists()


def snapshot_dir(output_dir: Path, step: int) -> Path:
    """The ``step_N`` dir holding the orchestrator state of a record (the micro-batch line's ``resume.dir``)."""
    return get_step_path(output_dir / SNAPSHOTS_DIR, step)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _state_files(state_dir: Path, done_marker: str | None) -> dict[str, tuple[int, int, int]]:
    """The files of a step's orchestrator state, with what changes when one is rewritten."""
    if done_marker is None:
        paths = [state_dir / PROGRESS_FILE]
    else:
        paths = [
            path
            for path in state_dir.iterdir()
            if path.is_file() and path.name != done_marker and not path.name.endswith(".tmp")
        ]
    files = {}
    for path in sorted(paths):
        stat = path.stat()
        files[path.name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return files


def snapshot_orchestrator_state(output_dir: Path, step: int, done_marker: str | None = None) -> dict[str, Any]:
    """Copy the orchestrator's state of ``step`` next to the Cortex record; returns the copy's dir and the
    sha256 of each file. With ``done_marker``, every file of the step, copied while the marker stands:
    a rewrite of the step meanwhile raises ``OrchestratorStateChanged``."""
    source = orchestrator_state_dir(output_dir, step)
    snapshots = output_dir / SNAPSHOTS_DIR
    snapshots.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=snapshots, prefix=f"{STAGING_PREFIX}step_{step}_"))
    try:
        try:
            before = _state_files(source, done_marker)
            copy_dir = staging / ORCHESTRATOR_DIR
            copy_dir.mkdir()
            digests = {}
            for name in before:
                shutil.copyfile(source / name, copy_dir / name)
                _fsync(copy_dir / name)
                digests[name] = sha256_file(copy_dir / name)
            unchanged = _state_files(source, done_marker) == before
        except FileNotFoundError:
            unchanged = False
        if not unchanged or (done_marker is not None and not (source / done_marker).exists()):
            raise OrchestratorStateChanged(
                f"The orchestrator rewrote its state of step {step} ({source}) while it was copied"
            )
        target = snapshot_dir(output_dir, step)
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
        _fsync(snapshots)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"dir": (target / ORCHESTRATOR_DIR).relative_to(output_dir).as_posix(), "files": digests}


def record_files(orchestrator: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """The copy's dir and per-file sha256 of a record's orchestrator state, also of records that hold
    one ``path`` and ``sha256``."""
    if "files" in orchestrator:
        return orchestrator["dir"], orchestrator["files"]
    path = PurePosixPath(orchestrator["path"])
    return path.parent.as_posix(), {path.name: orchestrator["sha256"]}


def checkpoint_record(
    step: int,
    checkpoint_type: str,
    result: dict[str, Any],
    *,
    job_id: str | None = None,
    shape: dict[str, Any] | None = None,
    orchestrator: dict[str, Any] | None = None,
    probe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The record of one save: the checkpoint id (from ``stage_path``, else ``checkpoint_id``), the job
    holding it, the training shape, the orchestrator state of the step, the policy's log-prob probe,
    and the server's result."""
    stage_path = result.get("stage_path")
    match = CHECKPOINT_ID_PATTERN.search(stage_path) if isinstance(stage_path, str) else None
    checkpoint_id = match.group(1) if match is not None else result.get("checkpoint_id")
    return {
        "step": step,
        "checkpoint_type": checkpoint_type,
        "checkpoint_id": checkpoint_id,
        "checkpoint_tag": result.get("checkpoint_tag"),
        "stage_path": stage_path,
        "job_id": job_id,
        "shape": shape,
        "orchestrator": orchestrator,
        "probe": probe,
        "saved_at": time.time(),
    }


def _drop_torn_tail(fd: int) -> None:
    """Truncate the file to its last complete line: a crash mid-append leaves an uncommitted fragment,
    which the next append would otherwise glue onto its own line."""
    size = os.fstat(fd).st_size
    if size == 0 or os.pread(fd, 1, size - 1) == b"\n":
        return
    os.ftruncate(fd, os.pread(fd, size, 0).rfind(b"\n") + 1)


def append_record(output_dir: Path, record: dict[str, Any]) -> None:
    """Commit a record: one append of its line, fsynced before returning."""
    path = output_dir / CHECKPOINTS_FILE
    created = not path.exists()
    line = memoryview(orjson.dumps(record) + b"\n")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        _drop_torn_tail(fd)
        while line:
            line = line[os.write(fd, line) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    if created:
        _fsync(output_dir)


def read_records(output_dir: Path) -> list[dict[str, Any]]:
    path = output_dir / CHECKPOINTS_FILE
    if not path.exists():
        return []
    *lines, tail = path.read_bytes().split(b"\n")
    records = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(orjson.loads(line))
        except orjson.JSONDecodeError as error:
            raise CheckpointRecordError(f"Line {number} of {path} is not a checkpoint record ({error})") from None
    if tail.strip():
        get_logger().warning(f"Ignoring the torn last line of {path}: a crash interrupted its commit")
    return records


def _rewrite_records(output_dir: Path, kept: list[dict[str, Any]], dropped: list[dict[str, Any]], **stamp) -> None:
    """Move ``dropped`` to the superseded file (stamped), then replace the records file by ``kept``."""
    with open(output_dir / SUPERSEDED_CHECKPOINTS_FILE, "ab") as file:
        for record in dropped:
            file.write(orjson.dumps({**record, **stamp}) + b"\n")
        file.flush()
        os.fsync(file.fileno())
    path = output_dir / CHECKPOINTS_FILE
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "wb") as file:
        file.write(b"".join(orjson.dumps(record) + b"\n" for record in kept))
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)
    _fsync(output_dir)


def select_record(records: list[dict[str, Any]], checkpoint: int | str) -> dict[str, Any]:
    """The record ``cortex.resume.checkpoint`` names: the latest, the one of a step, or the one of an id.
    A step saved twice resolves to its last record."""
    if not records:
        raise CheckpointRecordError("no Cortex checkpoint records")
    if checkpoint == "latest":
        return max(reversed(records), key=lambda record: record["step"])
    key = "step" if isinstance(checkpoint, int) else "checkpoint_id"
    matches = [record for record in records if record.get(key) == checkpoint]
    if not matches:
        available = sorted({str(record.get(key)) for record in records})
        raise CheckpointRecordError(f"no Cortex checkpoint record with {key} {checkpoint!r} (have {available})")
    return matches[-1]


def check_record(
    record: dict[str, Any],
    output_dir: Path,
    *,
    shape: dict[str, Any],
    max_steps: int | None,
    allow_weights_only: bool,
    new_job: bool,
    require_train_source: bool = False,
) -> bool:
    """Reject a record this run cannot resume from. Returns whether the resume restores the optimizer
    state; it does not when ``allow_weights_only`` lets a weights-only resume through.
    ``require_train_source`` rejects a record whose orchestrator state lacks ``train_source.pt``."""
    step = record["step"]
    name = f"Cortex checkpoint record of step {step}"
    missing = [key for key in ("checkpoint_id", "job_id", "shape", "orchestrator") if not record.get(key)]
    if missing:
        raise CheckpointRecordError(
            f"{name} has no {missing}: it predates resume support, or the orchestrator state of the step was "
            "not saved (see the worker log)"
        )
    if max_steps is not None and step >= max_steps:
        raise CheckpointRecordError(f"{name} is at or past max_steps ({max_steps}): raise max_steps to train on")

    saved = record["shape"]
    mismatched = {key: (saved.get(key), shape[key]) for key in SHAPE_KEYS if saved.get(key) != shape[key]}
    gpus_changed = mismatched.pop("num_gpus", None)
    if mismatched:
        raise CheckpointRecordError(
            f"{name} was saved by another model or training parallelism ({{key: (saved, configured)}}: {mismatched})"
        )

    lost = []
    if record["checkpoint_type"] != "resumable":
        lost.append(f"it is a {record['checkpoint_type']} checkpoint")
    if gpus_changed is not None:
        if not new_job:
            raise CheckpointRecordError(
                f"{name} was saved by a training sub-job of {gpus_changed[0]} GPUs, not {gpus_changed[1]}: its "
                "DP-sharded optimizer state cannot be loaded, and only a new job can skip loading it "
                "(cortex.resume.job = 'new' with allow_weights_only)"
            )
        lost.append(f"the training GPU count changed ({gpus_changed[0]} -> {gpus_changed[1]})")
    if lost and not allow_weights_only:
        raise CheckpointRecordError(
            f"{name} cannot restore the optimizer state: {'; '.join(lost)}. Set cortex.resume.allow_weights_only "
            "to resume from the weights with a fresh optimizer"
        )

    state_dir, files = record_files(record["orchestrator"])
    state_dir = output_dir / state_dir
    if state_dir.parent != snapshot_dir(output_dir, step) or not files:
        raise CheckpointRecordError(f"{name}: its orchestrator state {state_dir} is missing")
    if require_train_source and TRAIN_SOURCE_FILE not in files:
        raise CheckpointRecordError(
            f"{name}: its orchestrator state has no {TRAIN_SOURCE_FILE}, the train source's sampling order: it was "
            "saved by a launcher that did not copy it"
        )
    for file_name, digest in files.items():
        state = state_dir / file_name
        if not state.exists():
            raise CheckpointRecordError(f"{name}: its orchestrator state {state} is missing")
        if sha256_file(state) != digest:
            raise CheckpointRecordError(f"{name}: its orchestrator state {state} changed since the save")
    return not lost


def restore_orchestrator_state(output_dir: Path, record: dict[str, Any], done_marker: str | None = None) -> Path:
    """Put a record's copy of the orchestrator state back where the orchestrator resumes from
    (``checkpoints/step_N/orchestrator/``), replacing what the interrupted run left there."""
    step = record["step"]
    state_dir, files = record_files(record["orchestrator"])
    target = orchestrator_state_dir(output_dir, step)
    target.parent.mkdir(parents=True, exist_ok=True)
    for leftover in target.parent.glob(f"{STAGING_PREFIX}*"):
        shutil.rmtree(leftover, ignore_errors=True)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=f"{STAGING_PREFIX}{ORCHESTRATOR_DIR}_"))
    try:
        for file_name, digest in files.items():
            shutil.copyfile(output_dir / state_dir / file_name, staging / file_name)
            if sha256_file(staging / file_name) != digest:
                raise CheckpointRecordError(
                    f"Cortex checkpoint record of step {step}: its orchestrator state {file_name} changed since the"
                    " save"
                )
        if done_marker is not None:
            (staging / done_marker).touch()
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def supersede_records(output_dir: Path, step: int) -> list[dict[str, Any]]:
    """Move the records past ``step`` to the superseded file and drop their orchestrator states: the
    resumed run retrains those steps. The Cortex checkpoints stay in their job's store."""
    records = read_records(output_dir)
    kept = [record for record in records if record["step"] <= step]
    dropped = [record for record in records if record["step"] > step]
    if dropped:
        _rewrite_records(output_dir, kept, dropped, superseded_at=time.time())
    for old_step in get_all_ckpt_steps(output_dir / SNAPSHOTS_DIR):
        if old_step > step:
            shutil.rmtree(snapshot_dir(output_dir, old_step), ignore_errors=True)
    return dropped


def clean_orphaned_state(output_dir: Path, step: int) -> list[int]:
    """Remove the orchestrator checkpoints past ``step``: the orchestrator ran ahead of the last Cortex
    checkpoint, and the worker must not copy a stale one when the resumed run reaches that step."""
    ckpt_dir = get_ckpt_dir(output_dir)
    orphaned = [old_step for old_step in get_all_ckpt_steps(ckpt_dir) if old_step > step]
    for old_step in orphaned:
        shutil.rmtree(get_step_path(ckpt_dir, old_step), ignore_errors=True)
    return orphaned


def clean_orphaned_snapshots(output_dir: Path) -> list[str]:
    """Remove the copies no record references: staging copies and the copy of a step whose record a
    crash prevented. Returns their names."""
    snapshots = output_dir / SNAPSHOTS_DIR
    if not snapshots.exists():
        return []
    referenced = {record["step"] for record in read_records(output_dir) if record.get("orchestrator")}
    removed = []
    for path in sorted(snapshots.glob(f"{STAGING_PREFIX}*")):
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path.name)
    for step in get_all_ckpt_steps(snapshots):
        if step not in referenced:
            shutil.rmtree(snapshot_dir(output_dir, step), ignore_errors=True)
            removed.append(snapshot_dir(output_dir, step).name)
    return removed


def prune_candidates(records: list[dict[str, Any]], keep_last: int | None, keep_interval: int | None) -> list[dict]:
    """The records ``cortex.checkpoint.keep_last`` / ``keep_interval`` let go: all but the latest
    ``keep_last`` steps with orchestrator state (the resumable ones), except multiples of
    ``keep_interval``. The latest record is always kept. None of ``keep_last`` prunes nothing."""
    if keep_last is None or not records:
        return []
    resumable = sorted({record["step"] for record in records if record.get("orchestrator")})
    kept = set(resumable[-keep_last:]) | {max(record["step"] for record in records)}
    if keep_interval is not None:
        kept |= {record["step"] for record in records if record["step"] % keep_interval == 0}
    return [record for record in records if record["step"] not in kept]


def drop_pruned_record(output_dir: Path, record: dict[str, Any]) -> None:
    """Retire a record whose Cortex checkpoint was deleted, with its copy and the orchestrator's own
    checkpoint of the step."""
    records = read_records(output_dir)
    _rewrite_records(output_dir, [kept for kept in records if kept != record], [record], pruned_at=time.time())
    step = record["step"]
    shutil.rmtree(snapshot_dir(output_dir, step), ignore_errors=True)
    shutil.rmtree(get_step_path(get_ckpt_dir(output_dir), step), ignore_errors=True)


def probe_drift(saved: list[float | None], current: list[float | None]) -> tuple[float, float]:
    """Mean and max absolute difference of two log-prob probes of one sequence, over the positions both score."""
    if len(saved) != len(current):
        raise ValueError(f"The probes score {len(saved)} and {len(current)} positions")
    diffs = [abs(a - b) for a, b in zip(saved, current) if a is not None and b is not None]
    if not diffs:
        raise ValueError("The probes share no scored position")
    return sum(diffs) / len(diffs), max(diffs)
