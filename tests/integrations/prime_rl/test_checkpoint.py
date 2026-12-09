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

"""Scheduling and recording of the periodic Cortex checkpoints."""

from __future__ import annotations

from arctic_platform.integrations.prime_rl.checkpoint import checkpoint_due
from arctic_platform.integrations.prime_rl.checkpoint import checkpoint_record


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
