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

"""A dense Qwen3 under real Ulysses attention runs the planned calls as one rank does (two GPUs, NCCL).

The worker's order is followed: ``setup_parallel_groups`` builds the sequence-parallel groups, then
``register_hf_ulysses`` adopts them, then the model loads with flash attention. Each rank runs its window of every
planned call through ``execute_calls``. The ranks' summed gradients (what ZeRO reduces over an SP group), the loss and
the per-token log-probs must match one rank running the whole call, up to bf16 rounding.
"""

import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from test_execute_calls import META
from test_execute_calls import PROCESSING
from test_execute_calls import PROMPTS
from test_execute_calls import RESPONSES
from test_execute_calls import VOCAB
from test_execute_calls import _plan
from test_execute_calls import _shard
from transformers.utils import is_flash_attn_2_available

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs"),
    pytest.mark.skipif(not is_flash_attn_2_available(), reason="needs flash-attn 2 for Hugging Face"),
]

LOGPROB_ATOL = 0.1
LOSS_RTOL = 0.05
GRAD_COSINE = 0.98
GRAD_NORM_RTOL = 0.05
BUDGETS = (24, 4096)


class _Engine:
    """The engine surface ``execute_calls`` drives, over a plain module."""

    global_rank = 0

    def __init__(self, module):
        self.module = module

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def backward(self, loss, scale_wrt_gas=False):
        loss.backward()

    def set_gradient_accumulation_boundary(self, boundary):
        pass


def _config():
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )


def _rank_main(rank, size, rendezvous, out_dir):
    import deepspeed.comm
    from transformers import Qwen3ForCausalLM

    from arctic_platform.rl.processors import execute_calls

    # DeepSpeed's init picks each rank's device from LOCAL_RANK, not from the current device.
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(rank)
    sequence_group = None
    if size > 1:
        from arctic_platform.model.parallel.groups import register_hf_ulysses
        from arctic_platform.model.parallel.groups import setup_parallel_groups

        deepspeed.comm.init_distributed(
            "nccl",
            auto_mpi_discovery=False,
            init_method=rendezvous,
            rank=rank,
            world_size=size,
            timeout=timedelta(seconds=300),
        )
        config = _config()
        _, sequence_group, _, _ = setup_parallel_groups(size, 1, world_size=size, gpus_per_node=size)
        register_hf_ulysses(
            SimpleNamespace(config=config),
            core_attn_implementation="flash_attention_2",
            sp_size=size,
            micro_batch_size=1,
        )
    try:
        torch.manual_seed(0)
        model = Qwen3ForCausalLM._from_config(
            _config(), attn_implementation="flash_attention_2", dtype=torch.bfloat16
        ).cuda()
        engine = _Engine(model)
        outputs = {}
        for budget in BUDGETS:
            model.zero_grad(set_to_none=True)
            batch, _, _ = _shard(PROMPTS, RESPONSES)
            plan = _plan(batch, budget=budget)
            # The worker moves the shard to its device before the calls run.
            batch = {key: value.cuda(rank) if torch.is_tensor(value) else value for key, value in batch.items()}
            result = execute_calls(
                engine,
                batch,
                dict(META),
                dict(PROCESSING),
                plan,
                backward=True,
                device=f"cuda:{rank}",
                return_tensors=True,
                sequence_group=sequence_group,
            )
            outputs[budget] = {
                "avg_loss": float(result["avg_loss"]),
                "logprobs": result["batch"]["logprobs"].float().cpu(),
                "grads": {name: p.grad.float().cpu() for name, p in model.named_parameters() if p.grad is not None},
            }
        torch.save(outputs, f"{out_dir}/rank{rank}.pt")
    finally:
        if size > 1:
            dist.destroy_process_group()


def _run(tmp_path_factory, size):
    out_dir = tmp_path_factory.mktemp(f"sp{size}")
    rendezvous = (out_dir / "rendezvous").as_uri()
    torch.multiprocessing.spawn(_rank_main, args=(size, rendezvous, str(out_dir)), nprocs=size, join=True)
    return [torch.load(out_dir / f"rank{rank}.pt") for rank in range(size)]


@pytest.fixture(scope="module")
def one_rank(tmp_path_factory):
    (outputs,) = _run(tmp_path_factory, 1)
    return outputs


@pytest.fixture(scope="module")
def two_ranks(tmp_path_factory):
    return _run(tmp_path_factory, 2)


@pytest.mark.parametrize("budget", BUDGETS)
def test_qwen3_planned_calls_under_ulysses_match_one_rank(one_rank, two_ranks, budget):
    want = one_rank[budget]
    for outputs in two_ranks:
        got = outputs[budget]
        # Every rank scores the whole call: the gathered per-token outputs and the loss are replicated.
        assert got["avg_loss"] == pytest.approx(want["avg_loss"], rel=LOSS_RTOL)
        assert torch.allclose(got["logprobs"], want["logprobs"], atol=LOGPROB_ATOL)
    summed = {name: sum(outputs[budget]["grads"][name] for outputs in two_ranks) for name in want["grads"]}
    for name, grad in want["grads"].items():
        cosine = torch.nn.functional.cosine_similarity(summed[name].flatten(), grad.flatten(), dim=0)
        assert cosine > GRAD_COSINE, (name, float(cosine))
    # Direction alone would pass a gradient counted once per rank; the norm does not.
    norm = torch.sqrt(sum((grad**2).sum() for grad in want["grads"].values()))
    summed_norm = torch.sqrt(sum((grad**2).sum() for grad in summed.values()))
    assert float(summed_norm / norm) == pytest.approx(1.0, rel=GRAD_NORM_RTOL)
