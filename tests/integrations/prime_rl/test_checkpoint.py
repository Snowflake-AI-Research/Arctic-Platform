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
from pathlib import Path

import pytest

from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.checkpoint import CHECKPOINTS_FILE
from arctic_platform.integrations.prime_rl.checkpoint import ORCHESTRATOR_STATE
from arctic_platform.integrations.prime_rl.checkpoint import SUPERSEDED_CHECKPOINTS_FILE
from arctic_platform.integrations.prime_rl.checkpoint import CheckpointRecordError
from arctic_platform.integrations.prime_rl.checkpoint import append_record
from arctic_platform.integrations.prime_rl.checkpoint import check_record
from arctic_platform.integrations.prime_rl.checkpoint import checkpoint_due
from arctic_platform.integrations.prime_rl.checkpoint import checkpoint_record
from arctic_platform.integrations.prime_rl.checkpoint import clean_orphaned_state
from arctic_platform.integrations.prime_rl.checkpoint import orchestrator_state_path
from arctic_platform.integrations.prime_rl.checkpoint import read_records
from arctic_platform.integrations.prime_rl.checkpoint import select_record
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
    state = tmp_path / record["orchestrator"]["path"]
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
