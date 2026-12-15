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

"""A real CPU DeepSpeed engine with EP size 2 saved at two ranks and resize-loaded at four.

The universal copy holds no per-rank expert file or ZeRO archive, so this covers AP's EP checkpoint load patches on a
universal load, which mocked engines do not reach.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("deepspeed")

_SCRIPT = Path(__file__).with_name("ep_universal_resize_engine.py")
_REPO = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(phase: str, world_size: int, root: Path) -> list[str]:
    port = _free_port()
    env = {
        **os.environ,
        "DS_ACCELERATOR": "cpu",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "WORLD_SIZE": str(world_size),
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_REPO), os.environ.get("PYTHONPATH")])),
    }
    ranks = [
        subprocess.Popen(
            [sys.executable, str(_SCRIPT), phase, str(root)],
            env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for rank in range(world_size)
    ]
    outputs = []
    try:
        for rank, process in enumerate(ranks):
            output, _ = process.communicate(timeout=240)
            assert process.returncode == 0, f"{phase} rank {rank} failed:\n{output[-4000:]}"
            outputs.append(output)
    finally:
        for process in ranks:
            if process.poll() is None:
                process.kill()
    return outputs


def test_expert_parallel_checkpoint_resizes_through_a_universal_copy(tmp_path):
    _run("save", 2, tmp_path)
    for rank, output in enumerate(_run("load", 4, tmp_path)):
        line = next(line for line in output.splitlines() if line.startswith("RESULT "))
        assert json.loads(line.removeprefix("RESULT ")) == {
            "fresh_engine_differed": True,
            "weights_restored": True,
            "global_steps_restored": True,
        }, f"rank {rank}"
