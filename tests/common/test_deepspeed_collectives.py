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

import logging
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import require_deepspeed
from arctic_platform.testing_utils import require_torch_multi_gpu
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_equal


def _rank(rank, port, backend):
    import deepspeed.runtime.zero.stage_1_and_2 as zero

    from arctic_platform.common.deepspeed_collectives import patch_deepspeed_zero_allgather_for_ep

    device = torch.device("cpu") if backend == "gloo" else torch.device("cuda", rank)
    if backend == "nccl":
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    env_key = "TEST_ARCTIC_ZERO_BUCKET_SIZE"
    os.environ.pop(env_key, None)
    real_all_gather = dist.all_gather
    try:
        patch_deepspeed_zero_allgather_for_ep(logging.getLogger(__name__), bucket_size_env=env_key)
        patched = zero.all_gather_dp_groups
        patch_deepspeed_zero_allgather_for_ep(logging.getLogger(__name__), bucket_size_env="IGNORED_BUCKET")
        assert zero.all_gather_dp_groups is patched

        for override, requested, expected_chunks in [("8", 2, [4, 4, 1]), (None, 6, [2, 2, 2, 2, 1]), (None, 0, [9])]:
            if override is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = override
            collected = []

            def all_gather(outputs, tensor, group=None):
                collected.append(tensor.numel())
                return real_all_gather(outputs, tensor, group=group)

            dist.all_gather = all_gather
            flat = torch.full((2, 9), -1.0, device=device)
            flat[rank].copy_(torch.arange(9, device=device) + 10 * rank)
            zero.all_gather_dp_groups([flat], [list(flat.unbind())], [dist.group.WORLD], 2, requested)
            expected = torch.stack([torch.arange(9, device=device), torch.arange(9, device=device) + 10]).float()
            torch_assert_equal(flat, expected)
            assert collected == expected_chunks

        rank_zero = dist.new_group([0])
        rank_one = dist.new_group([1])
        local_group = rank_zero if rank == 0 else rank_one
        collected.clear()
        local = torch.arange(3, device=device)
        zero.all_gather_dp_groups([local], [[local]], [local_group], 2, 4)
        torch_assert_equal(local, torch.arange(3, device=device))
        assert not collected
    finally:
        dist.all_gather = real_all_gather
        dist.destroy_process_group()


def _run(backend):
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    mp.spawn(_rank, args=(port, backend), nprocs=2, join=True)


def _ep_rank(rank, port):
    import deepspeed.runtime.zero.stage_1_and_2 as zero

    from arctic_platform.common.deepspeed_collectives import patch_deepspeed_zero_allgather_for_ep

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4, timeout=timedelta(seconds=90)
    )
    try:
        groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        group = groups[rank % 2]
        flat = torch.full((2, 5), -1, dtype=torch.int64)
        flat[dist.get_rank(group)].copy_(torch.arange(5) + 10 * rank)
        os.environ.pop("ARCTIC_ZERO_ALLGATHER_BUCKET_SIZE", None)
        patch_deepspeed_zero_allgather_for_ep(logging.getLogger(__name__))
        zero.all_gather_dp_groups([flat], [list(flat.unbind())], [group], 1, 4)
        torch_assert_equal(flat, torch.stack([torch.arange(5) + 10 * r for r in (rank % 2, rank % 2 + 2)]))
    finally:
        dist.destroy_process_group()


@require_deepspeed
def test_bucketed_allgather_two_rank_gloo():
    _run("gloo")


@require_deepspeed
def test_bucketed_allgather_uses_each_expert_data_parallel_group():
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    mp.spawn(_ep_rank, args=(port,), nprocs=4, join=True)


@require_deepspeed
@require_torch_multi_gpu
def test_bucketed_allgather_two_rank_nccl():
    _run("nccl")
