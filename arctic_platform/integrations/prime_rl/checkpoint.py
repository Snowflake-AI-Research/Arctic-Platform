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

"""Periodic checkpoints of the Cortex training sub-job.

The checkpoints stay in the Cortex job's checkpoint store; the worker appends one record per
save to ``cortex_checkpoints.jsonl`` in the run's output dir. A ``weights-only`` checkpoint can
start a sampling job (``source_checkpoint_info: {checkpoint_id, source_job_id}``); a
``resumable`` one can start a training job. The run itself cannot resume from either: see the
README.
"""

import re
import time
from typing import Any

CHECKPOINTS_FILE = "cortex_checkpoints.jsonl"
# The durable id is the cp_<uuid> segment of the save result's stage_path.
CHECKPOINT_ID_PATTERN = re.compile(r"/checkpoints/(cp_[0-9a-fA-F-]+)/")


def checkpoint_due(step: int, interval: int | None, max_steps: int | None) -> bool:
    """Every ``interval`` steps, and after the last step."""
    if interval is None:
        return False
    return step % interval == 0 or step == max_steps


def checkpoint_record(step: int, checkpoint_type: str, result: dict[str, Any]) -> dict[str, Any]:
    """The record of one save: the checkpoint id (from ``stage_path``, else ``checkpoint_id``) and
    the server's result."""
    stage_path = result.get("stage_path")
    match = CHECKPOINT_ID_PATTERN.search(stage_path) if isinstance(stage_path, str) else None
    checkpoint_id = match.group(1) if match is not None else result.get("checkpoint_id")
    return {
        "step": step,
        "checkpoint_type": checkpoint_type,
        "checkpoint_id": checkpoint_id,
        "checkpoint_tag": result.get("checkpoint_tag"),
        "stage_path": stage_path,
        "saved_at": time.time(),
    }
