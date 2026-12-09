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

import pytest
import torch

from arctic_platform.inference.vllm.flashattn_mla_sparse_dcp import deterministic_dcp_topk_merge
from arctic_platform.inference.vllm.glm5_batch_invariance import deterministic_topk


@pytest.mark.parametrize("interleave", [1, 2])
def test_the_dcp_merge_of_local_top_k_selects_the_whole_rows_top_k_in_its_order(interleave):
    world, k, rows, cols = 4, 16, 6, 96
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(rows, cols, generator=gen).round(decimals=1)  # rounded: many ties across ranks
    logits[0, :5] = float("-inf")
    ends = torch.tensor([96, 90, 40, 17, 9, 0], dtype=torch.int64)
    expected = deterministic_topk(logits, torch.zeros_like(ends), ends, k, torch.empty(rows, k, dtype=torch.int32))

    col = torch.arange(cols)
    owner = (col // interleave) % world
    shards = []
    for rank in range(world):
        mine = col[owner == rank]
        local_ends = (mine[None, :] < ends[:, None]).sum(-1)
        out = torch.empty((rows, k + 3), dtype=torch.int32)
        deterministic_topk(logits[:, mine], torch.zeros_like(local_ends), local_ends, k, out)
        shards.append((logits[:, mine], out))
    keys: list[torch.Tensor] = []
    for rank, (local_logits, out) in enumerate(shards):  # collect what each rank sends
        deterministic_dcp_topk_merge(local_logits, out.clone(), k, rank, world, interleave,
                                     gather=lambda key, dim: keys.append(key) or key)  # fmt: skip
    gathered = torch.cat(keys, dim=1)
    for rank, (local_logits, out) in enumerate(shards):
        tail = out[:, k:].clone()
        deterministic_dcp_topk_merge(local_logits, out, k, rank, world, interleave, gather=lambda key, dim: gathered)
        assert torch.equal(out[:, :k], expected)
        assert torch.equal(out[:, k:], tail)
