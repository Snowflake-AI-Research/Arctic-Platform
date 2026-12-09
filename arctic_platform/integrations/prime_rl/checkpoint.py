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
batch of a checkpoint step, as ``checkpoints/step_N/orchestrator/progress.pt``. After the Cortex
save of step N, the worker copies that file to ``cortex_checkpoints/step_N/orchestrator/`` and
appends one record to ``cortex_checkpoints.jsonl``: the Cortex checkpoint id, the job that holds
it, the training sub-job's shape, and the copy's sha256. The copy is the orchestrator state a
resume loads (``orchestrator.resume.dir``): the orchestrator rewrites its latest step checkpoint
when it exits, from a train source that has moved on.
"""

import hashlib
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import orjson
from prime_rl.utils.pathing import get_all_ckpt_steps
from prime_rl.utils.pathing import get_ckpt_dir
from prime_rl.utils.pathing import get_step_path

CHECKPOINTS_FILE = "cortex_checkpoints.jsonl"
# Records past a resume point, which the resumed run no longer descends from.
SUPERSEDED_CHECKPOINTS_FILE = "cortex_checkpoints.superseded.jsonl"
SNAPSHOTS_DIR = "cortex_checkpoints"
ORCHESTRATOR_STATE = Path("orchestrator") / "progress.pt"
CHECKPOINT_ID = re.compile(r"cp_[0-9a-fA-F-]+")
# The durable id is the cp_<uuid> segment of the save result's stage_path.
CHECKPOINT_ID_PATTERN = re.compile(rf"/checkpoints/({CHECKPOINT_ID.pattern})/")
SHAPE_KEYS = ("model", "num_gpus", "sp_size", "ep", "model_provider")


class CheckpointRecordError(ValueError):
    """No usable checkpoint record to resume from."""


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


def orchestrator_state_path(output_dir: Path, step: int) -> Path:
    """Where the orchestrator saves its state after shipping the batch of ``step``."""
    return get_step_path(get_ckpt_dir(output_dir), step) / ORCHESTRATOR_STATE


def snapshot_dir(output_dir: Path, step: int) -> Path:
    """The ``step_N`` dir holding the orchestrator state of a record: the orchestrator's ``resume.dir``."""
    return get_step_path(output_dir / SNAPSHOTS_DIR, step)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_orchestrator_state(output_dir: Path, step: int) -> dict[str, str]:
    """Copy the orchestrator's state of ``step`` next to the Cortex record; returns its path and sha256."""
    target = snapshot_dir(output_dir, step) / ORCHESTRATOR_STATE
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix="progress.pt.", suffix=".tmp")
    os.close(fd)
    try:
        shutil.copyfile(orchestrator_state_path(output_dir, step), tmp_name)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return {"path": target.relative_to(output_dir).as_posix(), "sha256": sha256_file(target)}


def checkpoint_record(
    step: int,
    checkpoint_type: str,
    result: dict[str, Any],
    *,
    job_id: str | None = None,
    shape: dict[str, Any] | None = None,
    orchestrator: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The record of one save: the checkpoint id (from ``stage_path``, else ``checkpoint_id``), the job
    holding it, the training shape, the orchestrator state of the step, and the server's result."""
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
        "saved_at": time.time(),
    }


def append_record(output_dir: Path, record: dict[str, Any]) -> None:
    with open(output_dir / CHECKPOINTS_FILE, "ab") as file:
        file.write(orjson.dumps(record) + b"\n")


def read_records(output_dir: Path) -> list[dict[str, Any]]:
    path = output_dir / CHECKPOINTS_FILE
    if not path.exists():
        return []
    return [orjson.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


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
) -> bool:
    """Reject a record this run cannot resume from. Returns whether the resume restores the optimizer
    state; it does not when ``allow_weights_only`` lets a weights-only resume through."""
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

    orchestrator = record["orchestrator"]
    state = output_dir / orchestrator["path"]
    if state.parent.parent != snapshot_dir(output_dir, step) or not state.exists():
        raise CheckpointRecordError(f"{name}: its orchestrator state {state} is missing")
    if sha256_file(state) != orchestrator["sha256"]:
        raise CheckpointRecordError(f"{name}: its orchestrator state {state} changed since the save")
    return not lost


def supersede_records(output_dir: Path, step: int) -> list[dict[str, Any]]:
    """Move the records past ``step`` to the superseded file and drop their orchestrator states: the
    resumed run retrains those steps. The Cortex checkpoints stay in their job's store."""
    records = read_records(output_dir)
    kept = [record for record in records if record["step"] <= step]
    dropped = [record for record in records if record["step"] > step]
    if dropped:
        with open(output_dir / SUPERSEDED_CHECKPOINTS_FILE, "ab") as file:
            for record in dropped:
                file.write(orjson.dumps({**record, "superseded_at": time.time()}) + b"\n")
        path = output_dir / CHECKPOINTS_FILE
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_bytes(b"".join(orjson.dumps(record) + b"\n" for record in kept))
        os.replace(tmp, path)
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
