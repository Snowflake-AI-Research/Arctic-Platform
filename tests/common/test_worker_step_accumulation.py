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

from copy import deepcopy

import pytest
import torch

from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
from arctic_platform.common.deepspeed_engine import build_deepspeed_config
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close


@pytest.mark.parametrize(
    "stage, dtype, fp32_masters",
    [
        (0, "float32", True),
        (1, "float32", True),
        (2, "float32", True),
        (3, "float32", True),
        (2, "bfloat16", True),
        (2, "bfloat16", False),
    ],
)
@require_torch_gpu
def test_explicit_step_matches_deepspeed_managed_accumulation(stage, dtype, fp32_masters):
    import deepspeed
    import torch.distributed as dist

    owns_group = not dist.is_initialized()
    if owns_group:
        port = reserve_free_port(get_unique_port_number() + 1, span=7)
        deepspeed.init_distributed(
            dist_backend="nccl", auto_mpi_discovery=False, init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1
        )
    try:
        set_seed(41)
        template = torch.nn.Linear(4, 2, device="cuda", dtype=getattr(torch, dtype))
        inputs = [torch.randn(2, 4, device="cuda", dtype=getattr(torch, dtype)) for _ in range(3)]
        targets = [torch.randn(2, 2, device="cuda") for _ in range(3)]
        results = []
        for managed in (True, False):
            model = deepcopy(template)
            config = build_deepspeed_config(
                TrainingEngineSpec(
                    world_size=1,
                    dtype=dtype,
                    fp32_masters=fp32_masters,
                    gradient_clipping=0.0,
                    ds_overrides={"zero_optimization": {"stage": stage}, "zero_allow_untested_optimizer": True},
                )
            )
            if managed:
                config.update(managed_gradient_accumulation=True, gradient_accumulation_steps=3, train_batch_size=3)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            engine, *_ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
            losses, norms, weights = [], [], []
            for _ in range(2):
                for i, (x, target) in enumerate(zip(inputs, targets)):
                    loss = (engine(x).float() - target).square().mean() / 3
                    losses.append(loss.detach().cpu())
                    engine.backward(loss, scale_wrt_gas=False)
                    if stage == 0 and i == len(inputs) - 1:
                        norms.append(
                            float(torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()])))
                        )
                    if managed:
                        engine.step()
                if not managed:
                    engine.step()
                if stage != 0:
                    norms.append(float(engine.get_global_grad_norm()))
                with deepspeed.zero.GatheredParameters(list(model.parameters()), enabled=stage == 3):
                    weights.append(torch.cat([p.detach().flatten().cpu() for p in model.parameters()]))
            assert engine.global_steps == 2
            results.append((torch.stack(losses), torch.tensor(norms), torch.stack(weights)))
            del engine, optimizer, model
        for actual, expected in zip(results[1], results[0]):
            torch_assert_close(actual, expected, rtol=0, atol=1e-6)
    finally:
        if owns_group:
            dist.destroy_process_group()
