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

"""Scheduling and recording of the periodic Cortex checkpoints, and the records a resume picks."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import orjson
import pytest

from arctic_platform.integrations.prime_rl import checkpoint
from arctic_platform.integrations.prime_rl import rl
from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.checkpoint import CHECKPOINTS_FILE
from arctic_platform.integrations.prime_rl.checkpoint import ORCHESTRATOR_STATE
from arctic_platform.integrations.prime_rl.checkpoint import PROGRESS_FILE
from arctic_platform.integrations.prime_rl.checkpoint import SNAPSHOTS_DIR
from arctic_platform.integrations.prime_rl.checkpoint import SUPERSEDED_CHECKPOINTS_FILE
from arctic_platform.integrations.prime_rl.checkpoint import TRAIN_SOURCE_FILE
from arctic_platform.integrations.prime_rl.checkpoint import CheckpointRecordError
from arctic_platform.integrations.prime_rl.checkpoint import OrchestratorStateChanged
from arctic_platform.integrations.prime_rl.checkpoint import append_record
from arctic_platform.integrations.prime_rl.checkpoint import check_record
from arctic_platform.integrations.prime_rl.checkpoint import checkpoint_due
from arctic_platform.integrations.prime_rl.checkpoint import checkpoint_record
from arctic_platform.integrations.prime_rl.checkpoint import clean_orphaned_snapshots
from arctic_platform.integrations.prime_rl.checkpoint import clean_orphaned_state
from arctic_platform.integrations.prime_rl.checkpoint import orchestrator_state_dir
from arctic_platform.integrations.prime_rl.checkpoint import orchestrator_state_path
from arctic_platform.integrations.prime_rl.checkpoint import orchestrator_state_ready
from arctic_platform.integrations.prime_rl.checkpoint import probe_drift
from arctic_platform.integrations.prime_rl.checkpoint import prune_candidates
from arctic_platform.integrations.prime_rl.checkpoint import read_records
from arctic_platform.integrations.prime_rl.checkpoint import record_files
from arctic_platform.integrations.prime_rl.checkpoint import restore_orchestrator_state
from arctic_platform.integrations.prime_rl.checkpoint import select_record
from arctic_platform.integrations.prime_rl.checkpoint import sha256_file
from arctic_platform.integrations.prime_rl.checkpoint import snapshot_dir
from arctic_platform.integrations.prime_rl.checkpoint import snapshot_orchestrator_state
from arctic_platform.integrations.prime_rl.checkpoint import supersede_records

SHAPE = {"model": "Qwen/Qwen3.5-4B", "num_gpus": 8, "sp_size": 1, "ep": 1, "model_provider": "prime_rl"}


def test_no_interval_saves_nothing():
    assert not any(checkpoint_due(step, None, 10) for step in range(1, 11))


def test_every_interval_and_the_last_step():
    assert [step for step in range(1, 26) if checkpoint_due(step, 10, 25)] == [10, 20, 25]
    assert [step for step in range(1, 21) if checkpoint_due(step, 10, 20)] == [10, 20]


def test_no_max_steps_saves_on_the_interval_only():
    assert [step for step in range(1, 31) if checkpoint_due(step, 15, None)] == [15, 30]


def test_record_takes_the_id_from_the_stage_path():
    stage_path = "@DB.SCHEMA.STAGE/jobs/JOB/checkpoints/cp_0f9a8b7c-1234-4d5e-9f00-aabbccddeeff/weights/"
    record = checkpoint_record(
        20, "weights-only", {"stage_path": stage_path, "checkpoint_tag": "global_step_20", "checkpoint_id": "x"}
    )
    assert record["step"] == 20
    assert record["checkpoint_type"] == "weights-only"
    assert record["checkpoint_id"] == "cp_0f9a8b7c-1234-4d5e-9f00-aabbccddeeff"
    assert record["checkpoint_tag"] == "global_step_20"
    assert record["stage_path"] == stage_path


def test_record_falls_back_to_the_returned_id():
    record = checkpoint_record(5, "resumable", {"checkpoint_id": "ckpt-5"})
    assert record["checkpoint_id"] == "ckpt-5"
    assert record["stage_path"] is None


def save(run_dir: Path, step: int, checkpoint_type: str = "resumable", **overrides) -> dict:
    """What the worker does after the Cortex save of ``step``, with the orchestrator's state in place."""
    state = orchestrator_state_path(run_dir, step)
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_bytes(f"state {step}".encode())
    record = checkpoint_record(
        step,
        checkpoint_type,
        {"stage_path": f"@S/jobs/JOB_1/checkpoints/cp_{step:08x}-0000-0000-0000-000000000000/"},
        job_id="JOB_1",
        shape=SHAPE,
        orchestrator=snapshot_orchestrator_state(run_dir, step),
    )
    record.update(overrides)
    append_record(run_dir, record)
    return record


def check(record: dict, run_dir: Path, **kwargs) -> bool:
    options = {"shape": SHAPE, "max_steps": 100, "allow_weights_only": False, "new_job": True} | kwargs
    return check_record(record, run_dir, **options)


def test_select_latest_step_or_id(tmp_path):
    for step in (10, 30, 20):
        save(tmp_path, step)
    records = read_records(tmp_path)
    assert select_record(records, "latest")["step"] == 30
    assert select_record(records, 20)["step"] == 20
    assert select_record(records, records[0]["checkpoint_id"])["step"] == 10
    with pytest.raises(CheckpointRecordError, match="no Cortex checkpoint record with step 40"):
        select_record(records, 40)
    with pytest.raises(CheckpointRecordError, match="no Cortex checkpoint records"):
        select_record([], "latest")


def test_a_step_saved_twice_resolves_to_its_last_record(tmp_path):
    save(tmp_path, 10)
    again = save(tmp_path, 10)
    assert select_record(read_records(tmp_path), "latest") == again
    assert select_record(read_records(tmp_path), 10) == again


def test_a_resumable_record_restores_the_optimizer(tmp_path):
    assert check(save(tmp_path, 10), tmp_path, new_job=False)


def test_weights_only_needs_the_opt_in(tmp_path):
    record = save(tmp_path, 10, "weights-only")
    with pytest.raises(CheckpointRecordError, match="weights-only checkpoint.*allow_weights_only"):
        check(record, tmp_path)
    assert not check(record, tmp_path, allow_weights_only=True)


def test_another_training_gpu_count_needs_a_new_job_and_the_opt_in(tmp_path):
    record = save(tmp_path, 10)
    shape = {**SHAPE, "num_gpus": 16}
    with pytest.raises(CheckpointRecordError, match="only a new job"):
        check(record, tmp_path, shape=shape, new_job=False, allow_weights_only=True)
    with pytest.raises(CheckpointRecordError, match=r"GPU count changed \(8 -> 16\)"):
        check(record, tmp_path, shape=shape)
    assert not check(record, tmp_path, shape=shape, allow_weights_only=True)


@pytest.mark.parametrize("key, value", [("model", "Qwen/Qwen3.5-9B"), ("ep", 8), ("sp_size", 2)])
def test_another_model_or_parallelism_is_rejected(tmp_path, key, value):
    record = save(tmp_path, 10)
    with pytest.raises(CheckpointRecordError, match="another model or training parallelism"):
        check(record, tmp_path, shape={**SHAPE, key: value}, allow_weights_only=True)


@pytest.mark.parametrize("missing", ["checkpoint_id", "job_id", "shape", "orchestrator"])
def test_an_incomplete_record_is_rejected(tmp_path, missing):
    record = save(tmp_path, 10, **{missing: None})
    with pytest.raises(CheckpointRecordError, match=f"has no \\['{missing}'\\]"):
        check(record, tmp_path)


def test_a_record_whose_orchestrator_state_changed_or_went_missing_is_rejected(tmp_path):
    record = save(tmp_path, 10)
    state_dir, files = record_files(record["orchestrator"])
    [name] = files
    state = tmp_path / state_dir / name
    state.write_bytes(b"another trajectory")
    with pytest.raises(CheckpointRecordError, match="changed since the save"):
        check(record, tmp_path)
    state.unlink()
    with pytest.raises(CheckpointRecordError, match="is missing"):
        check(record, tmp_path)
    # A record may not point at the state of another step.
    other = save(tmp_path, 20)
    with pytest.raises(CheckpointRecordError, match="is missing"):
        check({**other, "step": 30}, tmp_path, max_steps=None)


def test_a_record_at_max_steps_is_rejected(tmp_path):
    with pytest.raises(CheckpointRecordError, match="at or past max_steps"):
        check(save(tmp_path, 10), tmp_path, max_steps=10)


def test_the_snapshot_outlives_the_orchestrator_rewriting_its_checkpoint(tmp_path):
    record = save(tmp_path, 10)
    # The orchestrator saves its latest step once more when it exits.
    orchestrator_state_path(tmp_path, 10).write_bytes(b"moved on")
    assert check(record, tmp_path)
    assert (snapshot_dir(tmp_path, 10) / ORCHESTRATOR_STATE).read_bytes() == b"state 10"


def test_resume_drops_the_state_past_the_resume_point(tmp_path):
    for step in (10, 20, 30):
        save(tmp_path, step)
    # The orchestrator ran ahead of the last Cortex checkpoint.
    orchestrator_state_path(tmp_path, 40).parent.mkdir(parents=True)
    orchestrator_state_path(tmp_path, 40).write_bytes(b"orphan")

    assert clean_orphaned_state(tmp_path, 20) == [30, 40]
    assert [record["step"] for record in supersede_records(tmp_path, 20)] == [30]
    assert [record["step"] for record in read_records(tmp_path)] == [10, 20]
    superseded = (tmp_path / SUPERSEDED_CHECKPOINTS_FILE).read_text().splitlines()
    assert len(superseded) == 1 and '"step":30' in superseded[0]
    assert not snapshot_dir(tmp_path, 30).exists()
    assert snapshot_dir(tmp_path, 20).exists() and orchestrator_state_path(tmp_path, 20).exists()
    assert supersede_records(tmp_path, 20) == []
    assert (tmp_path / CHECKPOINTS_FILE).exists()


class TrainSource:
    """The state the orchestrator checkpoints of its train source: an rng and per-env curricula."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.curricula: dict = {}

    def state_dict(self) -> dict:
        return {"rng": self.rng.getstate(), "envs": {}}

    def load_state_dict(self, state: dict) -> None:
        self.rng.setstate(state["rng"])


@pytest.mark.skipif(SAMPLE_LINE, reason="Cortex resume needs prime-rl's resume.dir, which this version lacks")
def test_the_orchestrator_resumes_from_the_snapshot(tmp_path):
    """prime-rl's orchestrator checkpoint manager loads a record's snapshot as ``resume.dir``."""
    from prime_rl.configs.shared import ResumeConfig
    from prime_rl.orchestrator.ckpt import setup_ckpt_manager
    from prime_rl.orchestrator.types import Progress

    manager = setup_ckpt_manager(tmp_path, None)
    source = TrainSource(seed=0)
    source.rng.random()
    shipped = Progress(step=11, total_tokens=1234, total_samples=56, total_problems=7)
    manager.save(shipped, source, step=10)
    expected = source.rng.random()
    snapshot_orchestrator_state(tmp_path, 10)
    # The orchestrator moves on and rewrites its step-10 checkpoint when it exits.
    source.rng.random()
    manager.save(Progress(step=10, total_tokens=9999), source, step=10)

    resume = ResumeConfig(dir=snapshot_dir(tmp_path, 10))
    progress, restored = Progress(), TrainSource(seed=1)
    manager.load(progress, restored, step=resume.dir_step, path=resume.dir / "orchestrator")
    assert resume.dir_step == 10
    assert (progress.total_tokens, progress.total_samples, progress.total_problems) == (1234, 56, 7)
    assert restored.rng.random() == expected


DONE = "DONE"


def orchestrator_saves(run_dir: Path, step: int, tag: str = "", *, done: bool = True) -> Path:
    """An orchestrator save that ends with a done marker: the marker goes first, then both files, then it
    stands again."""
    state_dir = orchestrator_state_dir(run_dir, step)
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / DONE).unlink(missing_ok=True)
    (state_dir / TRAIN_SOURCE_FILE).write_bytes(f"deck {step}{tag}".encode())
    (state_dir / PROGRESS_FILE).write_bytes(f"progress {step}{tag}".encode())
    if done:
        (state_dir / DONE).touch()
    return state_dir


def save_both(run_dir: Path, step: int) -> dict:
    """The worker's checkpoint of ``step`` against an orchestrator that saves both files and a marker."""
    orchestrator_saves(run_dir, step)
    record = checkpoint_record(
        step,
        "resumable",
        {"stage_path": f"@S/jobs/JOB_1/checkpoints/cp_{step:08x}-0000-0000-0000-000000000000/"},
        job_id="JOB_1",
        shape=SHAPE,
        orchestrator=snapshot_orchestrator_state(run_dir, step, DONE),
    )
    append_record(run_dir, record)
    return record


def test_the_snapshot_copies_every_file_of_the_step_with_its_sha(tmp_path):
    record = save_both(tmp_path, 10)
    state_dir, files = record_files(record["orchestrator"])
    assert state_dir == f"{SNAPSHOTS_DIR}/step_10/orchestrator"
    assert sorted(files) == [PROGRESS_FILE, TRAIN_SOURCE_FILE]
    for name, sha in files.items():
        assert sha == sha256_file(orchestrator_state_dir(tmp_path, 10) / name)
        assert (tmp_path / state_dir / name).read_bytes() == (orchestrator_state_dir(tmp_path, 10) / name).read_bytes()
    assert not list((tmp_path / SNAPSHOTS_DIR).glob(".tmp_*"))
    assert check(record, tmp_path, require_train_source=True)


def test_the_state_of_a_step_is_ready_once_its_marker_stands(tmp_path):
    orchestrator_saves(tmp_path, 10, done=False)
    assert not orchestrator_state_ready(tmp_path, 10, DONE)
    assert orchestrator_state_ready(tmp_path, 10, None), "without a marker progress.pt is the signal"
    (orchestrator_state_dir(tmp_path, 10) / DONE).touch()
    assert orchestrator_state_ready(tmp_path, 10, DONE)


@pytest.mark.parametrize("rewrite", ["files", "marker"])
def test_a_rewrite_during_the_copy_raises_and_leaves_no_copy(tmp_path, monkeypatch, rewrite):
    orchestrator_saves(tmp_path, 10)
    copy = shutil.copyfile

    def copyfile(source, target):
        copy(source, target)
        if rewrite == "files":
            orchestrator_saves(tmp_path, 10, " moved on")
        else:
            (orchestrator_state_dir(tmp_path, 10) / DONE).unlink(missing_ok=True)

    monkeypatch.setattr(checkpoint.shutil, "copyfile", copyfile)
    with pytest.raises(OrchestratorStateChanged, match="rewrote its state of step 10"):
        snapshot_orchestrator_state(tmp_path, 10, DONE)
    assert list((tmp_path / SNAPSHOTS_DIR).iterdir()) == []


def test_a_changed_or_missing_train_source_is_refused(tmp_path):
    record = save_both(tmp_path, 10)
    state_dir, _ = record_files(record["orchestrator"])
    (tmp_path / state_dir / TRAIN_SOURCE_FILE).write_bytes(b"another deck")
    with pytest.raises(CheckpointRecordError, match="train_source.pt changed since the save"):
        check(record, tmp_path)
    legacy = save(tmp_path, 20)
    assert check(legacy, tmp_path)
    with pytest.raises(CheckpointRecordError, match="has no train_source.pt"):
        check(legacy, tmp_path, require_train_source=True)


def test_restore_puts_both_files_back_with_the_marker(tmp_path):
    record = save_both(tmp_path, 10)
    # The orchestrator moved on, and died rewriting step 10 on its way out.
    state_dir = orchestrator_saves(tmp_path, 10, " moved on", done=False)
    (state_dir / f"{PROGRESS_FILE}.x.tmp").write_bytes(b"torn")
    assert restore_orchestrator_state(tmp_path, record, DONE) == state_dir
    assert sorted(path.name for path in state_dir.iterdir()) == [DONE, PROGRESS_FILE, TRAIN_SOURCE_FILE]
    assert (state_dir / TRAIN_SOURCE_FILE).read_bytes() == b"deck 10"
    assert (state_dir / PROGRESS_FILE).read_bytes() == b"progress 10"
    assert [path.name for path in state_dir.parent.iterdir()] == ["orchestrator"]


def test_restore_refuses_a_corrupted_copy_and_keeps_the_state_in_place(tmp_path):
    record = save_both(tmp_path, 10)
    state_dir, _ = record_files(record["orchestrator"])
    (tmp_path / state_dir / PROGRESS_FILE).write_bytes(b"bit rot")
    orchestrator_saves(tmp_path, 10, " left")
    with pytest.raises(CheckpointRecordError, match="progress.pt changed since the save"):
        restore_orchestrator_state(tmp_path, record, DONE)
    target = orchestrator_state_dir(tmp_path, 10)
    assert (target / PROGRESS_FILE).read_bytes() == b"progress 10 left"
    assert [path.name for path in target.parent.iterdir()] == ["orchestrator"]


def test_a_torn_last_line_is_ignored_and_dropped_by_the_next_append(tmp_path):
    first, second = save(tmp_path, 10), save(tmp_path, 20)
    line = orjson.dumps({**second, "step": 30})
    with open(tmp_path / CHECKPOINTS_FILE, "ab") as file:
        file.write(line[: len(line) // 2])
    assert read_records(tmp_path) == [first, second]
    third = save(tmp_path, 40)
    assert read_records(tmp_path) == [first, second, third]
    assert (tmp_path / CHECKPOINTS_FILE).read_bytes().count(b"\n") == 3


def test_a_corrupt_committed_line_is_an_error(tmp_path):
    save(tmp_path, 10)
    with open(tmp_path / CHECKPOINTS_FILE, "ab") as file:
        file.write(b"{not json\n")
    save(tmp_path, 20)
    with pytest.raises(CheckpointRecordError, match="Line 2 of .* is not a checkpoint record"):
        read_records(tmp_path)


KILL_POINTS = {
    # Where the worker dies in its checkpoint of step 20, and the step a resume then picks.
    "during the Cortex save": 10,
    "while copying the orchestrator state": 10,
    "after the copy, before the record": 10,
    "while appending the record": 10,
    "after the record": 20,
}


@pytest.mark.parametrize("kill_point", KILL_POINTS)
def test_a_kill_at_each_point_of_a_checkpoint_resumes_from_the_last_committed_record(tmp_path, kill_point):
    output_dir = tmp_path
    run_dir = output_dir / "run_default"
    save_both(run_dir, 10)
    orchestrator_saves(run_dir, 20)
    if kill_point == "while copying the orchestrator state":
        staging = run_dir / SNAPSHOTS_DIR / ".tmp_step_20_abc" / "orchestrator"
        staging.mkdir(parents=True)
        (staging / TRAIN_SOURCE_FILE).write_bytes(b"deck 2")
    elif kill_point != "during the Cortex save":
        orchestrator = snapshot_orchestrator_state(run_dir, 20, DONE)
        record = checkpoint_record(20, "resumable", {"checkpoint_id": "cp_20"}, job_id="JOB_1", shape=SHAPE)
        record["orchestrator"] = orchestrator
        line = orjson.dumps(record) + b"\n"
        if kill_point == "while appending the record":
            with open(run_dir / CHECKPOINTS_FILE, "ab") as file:
                file.write(line[: len(line) // 2])
        elif kill_point == "after the record":
            append_record(run_dir, record)
    # The orchestrator ran ahead of the worker before the run died.
    orchestrator_saves(run_dir, 30)

    # The launcher's resume: pick the record, drop what lies past it, restore the state, clean orphans.
    record = select_record(read_records(run_dir), "latest")
    step = KILL_POINTS[kill_point]
    assert record["step"] == step
    assert check(record, run_dir, require_train_source=True)
    rl.drop_state_past(run_dir, step, output_dir)
    restore_orchestrator_state(run_dir, record, DONE)
    clean_orphaned_snapshots(run_dir)

    kept = [f"step_{saved}" for saved in (10, 20) if saved <= step]
    assert sorted(path.name for path in (run_dir / SNAPSHOTS_DIR).iterdir()) == kept
    assert sorted(path.name for path in orchestrator_state_dir(run_dir, 0).parent.parent.iterdir()) == kept
    state_dir = orchestrator_state_dir(run_dir, step)
    assert (state_dir / TRAIN_SOURCE_FILE).read_bytes() == f"deck {step}".encode()
    assert (state_dir / DONE).exists()

    # The resumed run's next checkpoint commits cleanly after whatever the crash left.
    save_both(run_dir, step + 10)
    assert [saved["step"] for saved in read_records(run_dir)] == sorted({10, step, step + 10})


def test_prune_keeps_the_last_resumable_steps_the_interval_and_the_latest():
    records = [{"step": step, "orchestrator": {"dir": "d", "files": {}}} for step in range(10, 101, 10)]
    records.append({"step": 110, "orchestrator": None})
    pruned = [record["step"] for record in prune_candidates(records, keep_last=2, keep_interval=40)]
    assert pruned == [10, 20, 30, 50, 60, 70]
    assert prune_candidates(records, keep_last=None, keep_interval=None) == []
    assert [record["step"] for record in prune_candidates(records, keep_last=20, keep_interval=None)] == []


def test_probe_drift_compares_the_positions_both_probes_score():
    assert probe_drift([None, -1.0, -2.0], [None, -1.5, -2.0]) == (0.25, 0.5)
    with pytest.raises(ValueError, match="score 2 and 3 positions"):
        probe_drift([None, -1.0], [None, -1.0, -2.0])
