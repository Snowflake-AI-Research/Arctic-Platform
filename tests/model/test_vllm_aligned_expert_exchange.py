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

"""The aligned MoE's expert shards when the expert-parallel ranks want different tensor-parallel ranks (the
sequence-parallel MoE, two Gloo ranks): each rank gets its own ranks' shard of all the experts, as sharding the full
weights gives, where the all-gather would pair rank 0's shard with rank 1's."""

import types
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arctic_platform.testing_utils import TestCasePlus

TP, TOTAL, HIDDEN, INTERMEDIATE = 4, 8, 16, 32


def _worker(rank, init_file):
    from arctic_platform.model.implementations.vllm_aligned import glm5_next

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank, timeout=timedelta(seconds=45)
    )
    try:
        generator = torch.Generator().manual_seed(0)
        full = {
            w: torch.randn(TOTAL, *shape, generator=generator).to(dtype)
            for w, shape, dtype in (
                ("w1", (INTERMEDIATE, HIDDEN), torch.bfloat16),
                ("w3", (INTERMEDIATE, HIDDEN), torch.bfloat16),
                ("w2", (HIDDEN, INTERMEDIATE), torch.float32),
            )
        }
        dims = {"w1": 1, "w3": 1, "w2": 2}
        local = TOTAL // 2
        experts = types.SimpleNamespace(**{w: v[rank * local : (rank + 1) * local].clone() for w, v in full.items()})
        ranks = [2 * rank, 2 * rank + 1]
        peers = glm5_next._peer_ranks(ranks, experts, TOTAL, dist.group.WORLD)
        assert peers == [[0, 1], [2, 3]], peers
        for i, tp_rank in enumerate(ranks):
            wanted = [row[i] for row in peers]
            shards = glm5_next._exchanged_shards(
                [(getattr(experts, w), None, dim) for w, dim in dims.items()], TP, wanted, dist.group.WORLD
            )
            for (w, dim), (shard, scale) in zip(dims.items(), shards):
                assert scale is None
                assert torch.equal(shard, glm5_next.tp_shard(full[w], TP, tp_rank, dim)), (rank, tp_rank, w)
        assert glm5_next._peer_ranks([1], experts, TOTAL, dist.group.WORLD) is None
    finally:
        dist.destroy_process_group()


class TestExpertExchange(TestCasePlus):
    def test_each_rank_gets_its_own_tensor_parallel_shard_of_every_expert(self):
        mp.spawn(_worker, args=(self.get_auto_remove_tmp_dir_str() + "/group",), nprocs=2)
