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
"""vLLM's softmax-routed Qwen MoE block at TP 1 on the stock transformers block (Qwen3-MoE, Qwen3.5-MoE).

The router logits are the bf16 gate linear (vLLM's ``GateLinear`` takes its plain linear tier for these models), the
experts and their weights vLLM's softmax top-k, the routed output its Triton fused experts. A Qwen3.5-MoE block adds
its shared expert as vLLM's ``Qwen3NextMLP`` with ``expert_gate`` does, ``sigmoid(gate(x)) * mlp(x)`` in bf16, and the
MoE runner's ``shared + routed``. The gradient is the stock block's at the experts vLLM chose: its routed experts with
those experts' gate weights, renormalized as the stock router does, take the place of the kernel's value in the
backward.

A PEFT ``target_parameters`` adapter on the routed experts is added inside the fused kernel as vLLM's LoRA experts add
it (``lora.expert_lora``). Its gradient comes the same way, from the stock experts under PEFT's wrappers.
"""

from __future__ import annotations

from typing import Any
from typing import Callable

import torch

from arctic_platform.model.implementations.vllm_aligned import lora
from arctic_platform.model.implementations.vllm_aligned import ops


def routed_experts(mlp: Any, x: torch.Tensor, top_k: int, norm_topk_prob: bool) -> torch.Tensor:
    experts, factors = lora.expert_adapters(mlp.experts)
    logits = ops.linear(x, mlp.gate.weight)
    with torch.no_grad():
        weights, ids = ops.moe_topk(x, logits, top_k, norm_topk_prob)
        served = None
        if factors:
            served = lora.expert_lora(factors, "gate_up_proj", experts.gate_up_proj.shape[0], x.dtype, gated=True)
        value = ops.moe_experts(x, weights, ids, experts.gate_up_proj, experts.down_proj, top_k, lora=served)
    if not torch.is_grad_enabled():
        return value
    ids = ids.long()
    scores = torch.softmax(logits, dim=-1, dtype=torch.float32).gather(1, ids)
    if norm_topk_prob:
        scores = scores / scores.sum(dim=-1, keepdim=True)
    reference = mlp.experts(x, ids, scores.to(logits.dtype))
    return value + (reference - reference.detach())


def sparse_moe_block(mlp: Any, x: torch.Tensor, top_k: int, norm_topk_prob: bool,
                     dense_mlp: Callable[[Any, torch.Tensor], torch.Tensor]) -> torch.Tensor:  # fmt: skip
    """The block's output for ``[tokens, hidden]``; ``dense_mlp`` is the caller's aligned SwiGLU MLP, which computes
    the shared expert when the block has one."""
    routed = routed_experts(mlp, x, top_k, norm_topk_prob)
    shared_expert = getattr(mlp, "shared_expert", None)
    if shared_expert is None:
        return routed
    shared = torch.sigmoid(ops.linear(x, mlp.shared_expert_gate.weight)) * dense_mlp(shared_expert, x)
    return shared + routed
