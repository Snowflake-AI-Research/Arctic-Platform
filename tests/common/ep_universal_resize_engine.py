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

"""One rank of a CPU gloo job that saves an expert-parallel engine or resize-loads it, for ``test_ep_universal_resize``.

Run as ``python ep_universal_resize_engine.py <save|load> <root>`` with ``RANK``, ``WORLD_SIZE``, ``MASTER_ADDR`` and
``MASTER_PORT`` set. ``save`` trains one step and saves through ``save_expert_parallel_checkpoint`` with each rank's
parameters next to it; ``load`` resize-loads that checkpoint through ``load_checkpoint_with_dp_resize`` at this world
size and prints one ``RESULT`` JSON object of checks. DeepSpeed, the converter and AP's EP checkpoint patches are real.
It is a script, not a test module, because it initializes ``torch.distributed``, which the unit tests assume is off.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DS_ACCELERATOR", "cpu")
os.environ.setdefault("LOCAL_RANK", os.environ.get("RANK", "0"))

import deepspeed  # noqa: E402
import torch  # noqa: E402
from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer  # noqa: E402
from deepspeed.utils import groups  # noqa: E402

from arctic_platform.common.utils.expert_parallel_checkpoint import save_expert_parallel_checkpoint  # noqa: E402
from arctic_platform.common.utils.universal_checkpoint import load_checkpoint_with_dp_resize  # noqa: E402
from arctic_platform.model.implementations.moe import deepspeed_integration  # noqa: E402

EP_SIZE = 2
LOCAL_EXPERTS = 2
HIDDEN = 4
FFN = 8
TAG = "global_step1"


class _Experts(torch.nn.Module):
    """This rank's experts as AP fuses them: ``w1``/``w3`` are ``[local, ffn, hidden]``, ``w2`` ``[local, hidden, ffn]``."""

    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.randn(LOCAL_EXPERTS, FFN, HIDDEN))
        self.w2 = torch.nn.Parameter(torch.randn(LOCAL_EXPERTS, HIDDEN, FFN))
        self.w3 = torch.nn.Parameter(torch.randn(LOCAL_EXPERTS, FFN, HIDDEN))
        for parameter in self.parameters():
            parameter.allreduce = False
            parameter.group_name = f"ep_size_{EP_SIZE}"


class _MoE(torch.nn.Module):
    num_experts = EP_SIZE * LOCAL_EXPERTS

    def __init__(self):
        super().__init__()
        self.experts = _Experts()

    def forward(self, x):
        gate = torch.einsum("bh,lfh->blf", x, self.experts.w1)
        up = torch.einsum("bh,lfh->blf", x, self.experts.w3)
        return torch.einsum("blf,lhf->bh", torch.nn.functional.silu(gate) * up, self.experts.w2)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = torch.nn.Linear(HIDDEN, HIDDEN)
        self.moe = _MoE()

    def forward(self, x):
        return self.moe(self.dense(x)).float().sum()


def _engine(seed: int):
    # Each EP rank's experts differ, as they would after expert-parallel initialization.
    torch.manual_seed(seed * 100 + groups._get_expert_parallel_rank(f"ep_size_{EP_SIZE}"))
    model = _Model().to(torch.bfloat16)
    params = split_params_into_different_moe_groups_for_optimizer(
        [{"name": "default", "params": list(model.parameters())}]
    )
    optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "train_batch_size": int(os.environ["WORLD_SIZE"]),
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "zero_optimization": {"stage": 2},
        "zero_allow_untested_optimizer": True,
    }
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
    return engine


def _weights(engine) -> dict:
    return {name: p.detach().float().clone() for name, p in engine.module.named_parameters()}


def main(phase: str, root: str) -> dict | None:
    deepspeed.init_distributed(dist_backend="gloo")
    groups._create_expert_and_data_parallel(EP_SIZE)
    # The EP checkpoint patches recognize experts through AP's MoE layer type.
    deepspeed_integration.MoE = _MoE
    deepspeed_integration.patch_deepspeed_moe_detection()
    expert_rank = groups._get_expert_parallel_rank(f"ep_size_{EP_SIZE}")
    if phase == "save":
        engine = _engine(seed=0)
        engine.backward(engine(torch.ones(1, HIDDEN, dtype=torch.bfloat16)))
        engine.step()
        save_expert_parallel_checkpoint(engine, root, TAG)
        if torch.distributed.get_rank() < EP_SIZE:
            torch.save(_weights(engine), Path(root, f"weights_ep{expert_rank}.pt"))
        torch.distributed.barrier()
        return None
    saved = torch.load(Path(root, f"weights_ep{expert_rank}.pt"))
    engine = _engine(seed=1)
    differed = any(not torch.equal(value, saved[name]) for name, value in _weights(engine).items())
    load_checkpoint_with_dp_resize(engine, root, TAG)
    loaded = _weights(engine)
    return {
        "fresh_engine_differed": differed,
        "weights_restored": (
            loaded.keys() == saved.keys() and all(torch.equal(value, saved[name]) for name, value in loaded.items())
        ),
        "global_steps_restored": engine.global_steps == 1,
    }


if __name__ == "__main__":
    result = main(sys.argv[1], sys.argv[2])
    if result is not None:
        print("RESULT " + json.dumps(result), flush=True)
