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

from __future__ import annotations

import importlib.util
import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_close


def _worker(rank: int, port: int) -> None:
    os.environ["EP_DISABLE_GIN"] = "1"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    ep = None
    try:
        if importlib.util.find_spec("deep_ep") is not None:
            import deep_ep  # noqa: F401
        from arctic_platform.model.implementations.moe.distributed import deepep_v2 as ep

        for before in (False, True):
            for lengths, all_on_zero in (((8, 9), False), ((0, 6), False), ((16, 17), False), ((8, 9), True)):
                tokens = lengths[rank]
                hidden = torch.full((tokens, 1024), 0.5, dtype=torch.bfloat16, device="cuda", requires_grad=True)
                indices = torch.tensor([0, 1 if all_on_zero else 2], device="cuda").expand(tokens, -1).contiguous()
                scores = torch.tensor([0.25, 0.75], device="cuda").expand(tokens, -1).clone()
                if tokens:
                    scores[0, 1] = 0
                scores.requires_grad_()
                pending = ep.dispatch_tokens_async(
                    hidden, indices, scores, 4, dist.group.WORLD, score_before_experts=before
                )
                rows, _, state = ep.finalize_dispatch_tokens(pending)
                if rows.shape[0] == 0:
                    rows = rows.detach()
                output = ep.combine_tokens(rows * (rank + 1), state)
                ep.sync_combine()
                expected = torch.full_like(hidden, 0.5 if all_on_zero else 0.875)
                if tokens:
                    expected[0] = 0.125
                torch_assert_close(output, expected, rtol=0, atol=0)
                output.float().sum().backward()
                expected_grad = torch.full_like(hidden, 1.0 if all_on_zero else 1.75)
                expected_scores = (
                    torch.tensor([512.0, 512.0 if all_on_zero else 1024.0], device="cuda").expand_as(scores).clone()
                )
                if tokens:
                    expected_grad[0] = 0.25
                    expected_scores[0, 1] = 0
                torch_assert_close(hidden.grad, expected_grad, rtol=0, atol=0)
                torch_assert_close(scores.grad, expected_scores, rtol=0, atol=0)
    finally:
        if ep is not None:
            ep.release_buffers()
        dist.destroy_process_group()


@pytest.mark.timeout(300)
class TestDeepEPV2(TestCasePlus):
    @require_torch_gpu
    def test_dispatch_combine_and_gradients(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two GPUs")
        if importlib.util.find_spec("deep_ep_v2") is None:
            self.skipTest("requires DeepEP v2")
        port = reserve_free_port(get_unique_port_number() + 1, span=7)
        torch.multiprocessing.spawn(_worker, args=(port,), nprocs=2, join=True)
