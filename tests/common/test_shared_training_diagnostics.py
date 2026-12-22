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

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arctic_platform.model.debug import StepSkipDiagnostics
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import require_torch


def _memory_rank(rank, rendezvous, output_dir):
    from arctic_platform.model.implementations.debug import memory

    memory.current_host_rss_bytes = lambda: 100 + rank
    torch.cuda.is_available = lambda: False
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        result = memory.peak_memory_across_ranks(torch, 0)
        Path(output_dir, str(rank)).write_text(str(result))
    finally:
        dist.destroy_process_group()


@require_torch
class TestSharedMemory(TestCasePlus):
    def test_every_rank_receives_global_maximum(self):
        tmp = self.get_auto_remove_tmp_dir_str()
        mp.spawn(_memory_rank, args=(f"file://{tmp}/rendezvous", tmp), nprocs=2, join=True)
        for rank in range(2):
            self.assertEqual(Path(tmp, str(rank)).read_text(), "{'gpu_peak': 0, 'cpu_peak': 101}")


@pytest.mark.parametrize("stage", [1, 2])
def test_skipped_step_diagnostic_failure_does_not_block_scale_update(stage):
    called = []
    optimizer = SimpleNamespace(
        cpu_offload=False,
        _update_scale=lambda overflow: called.append(overflow) or "updated",
        _has_inf_or_nan=lambda gradient: True,
        params_in_partition=[[object()]],
        averaged_gradients={},
        param_names={},
    )
    engine = SimpleNamespace(optimizer=optimizer, zero_optimization_stage=lambda: stage)
    diagnostics = StepSkipDiagnostics(engine, 0)
    assert optimizer._update_scale(True) == "updated"
    assert called == [True]
    assert diagnostics.take()["skip_reason"] == "deepspeed_step_not_applied"


def test_skipped_step_unsupported_optimizer_remains_unmodified():
    def update(overflow):
        return overflow

    optimizer = SimpleNamespace(cpu_offload=False, _update_scale=update)
    diagnostics = StepSkipDiagnostics(SimpleNamespace(optimizer=optimizer, zero_optimization_stage=lambda: 2), 0)
    assert optimizer._update_scale is update
    assert diagnostics.take()["skip_reason"] == "deepspeed_step_not_applied"
