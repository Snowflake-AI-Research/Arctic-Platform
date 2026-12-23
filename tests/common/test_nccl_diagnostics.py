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
"""NCCL diagnostics, including an allocation failure on only one rank."""

import os
import sys

from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import execute_subprocess_async
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import require_torch_multi_gpu
from arctic_platform.testing_utils import reserve_free_port


class TestNCCLDiagnostics(TestCasePlus):
    @require_torch_multi_gpu
    def test_one_rank_oom_does_not_strand_its_peers(self):
        env = self.get_env()
        port = reserve_free_port(get_unique_port_number() + 1, span=7)
        execute_subprocess_async(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc-per-node=2",
                "--master-port",
                str(port),
                __file__,
                "--exercise-oom",
            ],
            env=env,
            timeout=90,
        )


def _exercise_oom():
    import torch
    import torch.distributed as dist

    from arctic_platform.common.nccl_diagnostics import all_reduce_bandwidth_test

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    original_ones = torch.ones

    def ones(*args, **kwargs):
        if rank == 1 and args[0] == 512:
            raise torch.cuda.OutOfMemoryError("simulated allocation failure")
        return original_ones(*args, **kwargs)

    torch.ones = ones
    try:
        report = all_reduce_bandwidth_test(2, sizes_bytes=(1024, 2048), num_iters=2, warmup_iters=1)
        assert "OOM allocating tensor on a rank" in report
        assert "algbw_GB/s" in report
    finally:
        torch.ones = original_ones
        dist.destroy_process_group()


if __name__ == "__main__" and "--exercise-oom" in sys.argv:
    _exercise_oom()
