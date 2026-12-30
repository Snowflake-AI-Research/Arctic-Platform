# Copyright 2026 Snowflake Inc.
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

"""Hopper expert LoRA for vLLM 0.35's quantized Inkling2 experts."""

import torch
from packaging.version import InvalidVersion, Version


def _hopper_forward(moe, x, reduce, push, lora, pass_idx):
    from vllm import envs
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.models.inkling2.nvidia.ops.moe import combine, combine_push
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts, swiglu

    capture = moe.routing_captures[pass_idx].capture_fn
    if capture is not None:
        capture(moe.routed_expert_ids(x.contiguous()))
    x = x.contiguous()
    gate, experts = moe.gate, moe.experts
    padding = None
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        padding = get_forward_context().is_padding
    ids, gammas, src2dst = select_experts(
        x,
        gate.weight,
        gate.bias,
        gate.topk,
        gate.route_scale,
        experts.expert_bounds,
        padding,
    )
    humming = experts.humming
    assert humming is not None, "process_weights_after_loading"
    tokens, topk = ids.shape
    rows = tokens * topk
    valid_rows = -(-rows * experts.num_experts // (experts.num_experts * experts.ep_size))
    block_m = {name: humming._block_m(name, valid_rows) for name in ("w13", "w2")}
    alignments = {
        size: moe_align_block_size(ids, size, experts.num_experts, ignore_invalid_experts=True)[:3]
        for size in set(block_m.values())
    }
    sorted_ids, perm = ids.flatten().sort(stable=True)
    boundaries = torch.arange(experts.num_experts + 1, device=x.device, dtype=sorted_ids.dtype)
    offsets = torch.searchsorted(sorted_ids, boundaries).to(torch.int32)

    gate_up = humming._gemm("w13", x, rows, alignments[block_m["w13"]], topk, valid_rows)
    sorted_gate_up = gate_up[perm].contiguous()
    lora.add_w13(sorted_gate_up, x, perm, offsets, topk)
    gate_up.index_copy_(0, perm, sorted_gate_up)
    activated = swiglu(gate_up, gammas, src2dst, experts.gate_cap, experts.up_cap)
    down = humming._gemm("w2", activated, rows, alignments[block_m["w2"]], 1, valid_rows)
    sorted_down = down[perm].contiguous()
    lora.add_w2(sorted_down, activated[perm].contiguous(), perm, offsets, topk)
    down.index_copy_(0, perm, sorted_down)
    if push is not None:
        combine_push(down, src2dst, topk, push)
        return None
    if not reduce:
        return down, src2dst
    out = combine(down, src2dst, topk, x.dtype)
    return out if experts.ep_size == 1 else tensor_model_parallel_all_reduce(out)


def ensure_inkling2_expert_lora() -> None:
    from vllm import __version__
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        return
    try:
        version = Version(__version__)
    except InvalidVersion:
        return
    if version.public != "0.35.0":
        return
    from vllm.models.inkling2.nvidia.lora import Inkling2MoEWithLoRA
    from vllm.models.inkling2.nvidia.moe import Inkling2Experts, Inkling2MoE

    if getattr(Inkling2MoE.forward, "_arctic_inkling2_expert_lora", False):
        return
    if getattr(Inkling2Experts, "supports_lora", None) is not False:
        return
    original_forward = Inkling2MoE.forward
    original_create = Inkling2MoEWithLoRA.create_lora_weights

    def forward(self, x, reduce=True, push=None, lora=None, pass_idx=0):
        if lora is None or not isinstance(self.experts, Inkling2Experts) or self.experts.sm100 or self.experts.sm120:
            return original_forward(self, x, reduce, push, lora, pass_idx)
        return _hopper_forward(self, x, reduce, push, lora, pass_idx)

    def create_lora_weights(self, max_loras, lora_config, model_config=None):
        original_create(self, max_loras, lora_config, model_config)
        a, b = self.lora_a_stacked, self.lora_b_stacked
        # w13 packs separate gate and up adapters, each of rank r.
        self.lora_a_stacked = (
            a[0].new_zeros(*a[0].shape[:-2], 2 * a[0].shape[-2], a[0].shape[-1]),
            a[1],
        )
        self.lora_b_stacked = (
            b[0].new_zeros(*b[0].shape[:-1], 2 * b[0].shape[-1]),
            b[1],
        )

    forward._arctic_inkling2_expert_lora = True
    Inkling2Experts.supports_lora = property(lambda self: not (self.sm100 or self.sm120))
    Inkling2MoE.forward = forward
    Inkling2MoEWithLoRA.create_lora_weights = create_lora_weights
