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

"""CPU controls for installed DeepSpeed ZeRO-3 reducers, not distributed GPU admission."""

from types import SimpleNamespace

import pytest
import torch

from arctic_platform.testing_utils import require_deepspeed
from arctic_platform.testing_utils import torch_assert_equal


@require_deepspeed
@pytest.mark.parametrize("sp_size", [1, 2, 4])
@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("communication_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["reduce_scatter", "contiguous_all_reduce"])
def test_zero3_sequence_parallel_gradients_match_unsharded_baseline(
    monkeypatch, sp_size, dp_size, communication_dtype, reduction
):
    from deepspeed.runtime.zero import stage3

    world_size = sp_size * dp_size
    group = object()
    parameters = [torch.nn.Parameter(torch.zeros(size)) for size in (8, 64)]
    baseline = torch.autograd.grad(sum(parameter.sum() for parameter in parameters), parameters)
    local_gradients = torch.autograd.grad(sum(parameter.sum() for parameter in parameters) / sp_size, parameters)
    for parameter, gradient in zip(parameters, local_gradients):
        parameter.grad = gradient
        parameter.partition_numel = lambda size=parameter.numel(): size // world_size

    # Exercise the installed reducers without constructing an engine or starting CUDA/NCCL.
    optimizer = object.__new__(stage3.DeepSpeedZeroOptimizer_Stage3)
    optimizer.dtype = torch.float32
    optimizer.gradient_accumulation_dtype = torch.float32
    optimizer.postscale_gradients = True
    optimizer.gradient_predivide_factor = 1.0
    optimizer.sequence_parallel_size = sp_size
    optimizer.dp_process_group = group
    optimizer.all2all_process_group = None
    optimizer.ipg_buckets = {
        communication_dtype: SimpleNamespace(params=parameters, process_group=group),
    }
    monkeypatch.setattr(stage3.dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(stage3.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(stage3, "get_accelerator", lambda: SimpleNamespace(device_count=lambda: world_size))
    collectives = []

    def reduce_scatter(gradients, process_group):
        assert process_group is group
        assert all(gradient.dtype == communication_dtype for gradient in gradients)
        collectives.append("reduce_scatter")
        # Every rank has the same local gradient, so their average equals each input.
        return [gradient.chunk(world_size)[0].clone() for gradient in gradients]

    def all_reduce(buffer, group=None):
        assert group is optimizer.dp_process_group
        assert buffer.dtype == communication_dtype
        collectives.append("contiguous_all_reduce")
        buffer.mul_(world_size)

    monkeypatch.setattr(stage3, "reduce_scatter_coalesced", reduce_scatter)
    monkeypatch.setattr(stage3.dist, "all_reduce", all_reduce)
    if reduction == "reduce_scatter":
        partitions = optimizer._DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads(parameters, communication_dtype)
    else:
        buffer = torch.cat([parameter.grad for parameter in parameters])
        partitions = optimizer._DeepSpeedZeroOptimizer_Stage3__avg_scatter_contiguous_grads(
            buffer, communication_dtype
        )

    assert collectives == [reduction]
    assert len(partitions) == len(parameters)
    for partition, expected in zip(partitions, baseline):
        assert partition.dtype == torch.float32
        torch_assert_equal(partition, expected.chunk(world_size)[0])
