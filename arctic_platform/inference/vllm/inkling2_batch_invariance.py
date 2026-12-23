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

"""Opt-in: let vLLM's Inkling-2 run under ``VLLM_BATCH_INVARIANT=1`` at tensor parallelism above 1 (Hopper).

vLLM refuses batch-invariant mode for Inkling-2's sliding-window attention backend, and several of the model's own
kernels pick their algorithm from the batch:

* its fused all-reduce (Lamport, over NVLink multicast) runs in one shot or two by token count, and gates the
  sequence-parallel paths. Without its workspace the layers take the plain all-reduce;
* Inkling-2's layers sum each element's rank partials in rank order in fp32, rounding once: the sum the trainer
  replays. vLLM's custom all-reduce adds that way at every size under batch invariance, and takes the layers' sums
  where it serves them (GPUs fully connected over NVLink). Elsewhere vLLM would fall back to NCCL, which adds in
  bf16 in its own order; there the layers sum with vLLM's ``_fixed_order_sum_kernel`` instead (which vLLM itself only
  uses on ROCm): small batches gather every rank's partial (``all_reduce_batch_invariant``), larger ones
  reduce-scatter (``reduce_scatter_batch_invariant``) and all-gather the sums. NCCL only moves data there, so those
  collectives run on a group without vLLM's batch-invariant NCCL pins (one channel, one thread), which would make
  them over 10x slower. The LM head's logits all-gather only moves data too, and takes that group as well (a decode
  step's gather: ~8 ms under the pins, ~0.5 ms without);
* decode attention runs short multi-token queries (up to 64 // heads-per-KV-head tokens: a short prompt's prefill)
  on its split-KV path when the batch's longest query is that short, and on FA4 otherwise; and it picks the split
  count from the number of requests. Here only one-token queries take the split path, with a split count that does
  not depend on the batch (one key block per split for local layers, ``num_sms // 8`` for full layers);
* the merge of those splits switches tiling at 512 tokens x heads (about 86 decoding requests per rank), which sums
  a token's splits in another order. Here it always takes the small-batch tiling;
* the key and value short convolutions' input-dependent taps fall back to cuBLAS ``F.linear`` for a projection of 1,
  2 or 4 rows (a rank's share of 8 KV heads x 4 taps at TP 8), whose kernel changes with the number of tokens. Here
  they always take the ordered fp32 K-group linear, the projection zero-padded to a multiple of 8 rows;
* the attention-residual mix runs a row kernel (one 4096-wide block plus a tail) when tokens x queries <= 256 and a
  D-blocked kernel otherwise, which sum over D in different orders. Here it always runs the blocked kernel;
* the attention prologue switches to 8-token tiles and a separate q/r launch for chunks of 2048 tokens or more. Here
  every chunk takes 4-token tiles with q/r fused into the K/V launch.

Speed only, same bits: the experts' batch-invariant Humming tuning keeps 8-row tiles up to 304 rows per rank, where
16-row tiles are 10-19% faster above 192 rows (H200). A tile's row count only changes which rows a block computes, not
how a row is summed, so the sampler takes 16-row tiles there.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any

ENV_VAR = "ARCTIC_INKLING2_BATCH_INVARIANT"
BACKENDS = frozenset({"INKLING_SCONV_SWA"})
PROLOGUE_BLOCK_T = 4
# The split merge's small-batch tiling: head_dim in 32-wide blocks, 4 warps.
COMBINE_BLOCK_D = 32
COMBINE_WARPS = 4
# All-reduces of at least this many elements (about 900 tokens of Inkling-2's 4608-wide stream) reduce-scatter and
# all-gather; smaller ones gather every rank's partial, which is faster for them at TP 8.
SCATTER_MIN_ELEMENTS = 4 * 1024 * 1024

# The tuning's first row range on 8-row tiles, the rows above EXPERT_M16_FROM of it that take 16-row tiles, and each
# projection's pipeline stages there.
EXPERT_M8_ROWS = 304
EXPERT_M16_FROM = 192
EXPERT_M16_STAGES = {"w13": 4, "w2": 5}

_APPLIED = False
_DATA_GROUP: Any = None
_DEFAULT_GATHER_LOGITS: Any = None


def inkling2_batch_invariance_requested() -> bool:
    return os.environ.get(ENV_VAR, "0") == "1"


def decode_attention_splits(is_local: bool, num_reqs: int, max_query_len: int, num_heads: int, num_kv_heads: int,
                            rel_extent: int) -> int:  # fmt: skip
    """vLLM's ``plan_decode_attention``: 0 (FA4) for multi-token queries, else a split count that does not depend on
    the batch."""
    import triton
    from vllm.models.inkling2.nvidia.ops import attention

    if max_query_len > 1:
        return 0
    if is_local:
        return triton.cdiv(rel_extent - 1, attention._FA4_BLOCK_N) + 1
    return max(1, attention.num_compute_units() // 8)


def dynamic_taps(module: Any, x: Any) -> Any:
    """``Inkling2ShortConv.dynamic_taps`` on the ordered fp32 K-group linear for every projection size."""
    import torch
    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups

    if not module.dynamic:
        return None
    weight = module.weight_proj
    rows = weight.shape[0]
    pad = (-rows) % 8
    if pad:
        weight = torch.cat((weight, weight.new_zeros(pad, weight.shape[1])))
    return linear_k_groups(x.contiguous(), weight, x.dtype)[:, :rows]


def attn_res(stack: Any, last: Any, addend: Any, queries: Any, norm_weight: Any, norm_eps: float,
             normalize_values: bool, eps: float = 1e-6) -> Any:  # fmt: skip
    """vLLM's Inkling-2 ``attn_res`` on its D-blocked kernel for every batch."""
    import torch
    import triton
    from vllm.models.inkling2.nvidia.ops import attn_res as ops_attn_res
    from vllm.platforms import current_platform

    num_tokens, d = last.shape
    num_q = queries.shape[0]
    apply_norm = norm_weight is not None
    if norm_weight is None:
        norm_weight = queries
    out = torch.empty((num_q, num_tokens, d), dtype=last.dtype if apply_norm else torch.float32, device=last.device)
    args = (stack, last, addend, queries, norm_weight, out, stack.stride(0), num_tokens, eps, norm_eps)
    meta = dict(
        D=d, N_STACK=stack.shape[0], HAS_ADDEND=addend is not None, NORMALIZE=normalize_values, APPLY_NORM=apply_norm,
        BLOCK_N=triton.next_power_of_2(stack.shape[0] + 1), enable_fp_fusion=False,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )  # fmt: skip
    ops_attn_res._attn_res_kernel[num_q, num_tokens](*args, **meta, BLOCK_D=1024, num_warps=4)
    return out


def expert_tuning(name: str, tuning: list) -> list:
    """A projection's batch-invariant Humming tuning (row ranges ``(lower, upper]`` -> tile config) with 16-row tiles
    for its first range's rows above ``EXPERT_M16_FROM``; unchanged unless that range is ``(0, EXPERT_M8_ROWS]`` on
    8-row tiles."""
    if not tuning or name not in EXPERT_M16_STAGES:
        return tuning
    lower, upper, config = tuning[0]
    if (lower, upper) != (0, EXPERT_M8_ROWS) or config["block_shape"][0] != 8 or config["warp_shape"][0] != 8:
        return tuning
    wide = copy.deepcopy(config)
    wide["block_shape"] = [16, *config["block_shape"][1:]]
    wide["warp_shape"] = [16, *config["warp_shape"][1:]]
    wide["num_stages"] = EXPERT_M16_STAGES[name]
    return [[0, EXPERT_M16_FROM, config], [EXPERT_M16_FROM, EXPERT_M8_ROWS, wide], *tuning[1:]]


def _tune_experts() -> None:
    from vllm.models.inkling2.nvidia.ops import moe_sm90

    init = moe_sm90.HummingExperts.__init__
    if getattr(init, "_arctic_tuned", False):
        return

    def tuned_init(self: Any, weights: Any, shapes: Any, nvfp4: bool, *args: Any, **kwargs: Any) -> None:
        init(self, weights, shapes, nvfp4, *args, **kwargs)
        if nvfp4:
            return
        for name in list(self.tunings):
            self.tunings[name] = expert_tuning(name, self.tunings[name])
            self.tuning_strs[name] = json.dumps(self.tunings[name])

    tuned_init._arctic_tuned = True  # type: ignore[attr-defined]
    moe_sm90.HummingExperts.__init__ = tuned_init


class PinnedCombine:
    """vLLM's ``_rel_decode_combine_kernel`` launched with the small-batch tiling at every batch size."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel

    def __getitem__(self, grid: tuple[int, int, int]) -> Any:
        def launch(*args: Any, **kwargs: Any) -> Any:
            kwargs.update(BLOCK_D=COMBINE_BLOCK_D, num_warps=COMBINE_WARPS)
            return self.kernel[(grid[0], grid[1], kwargs["D"] // COMBINE_BLOCK_D)](*args, **kwargs)

        return launch


def _data_group(tp: Any) -> Any:
    """The tensor-parallel ranks' NCCL group without vLLM's batch-invariant NCCL pins, or the pinned one when the
    tensor-parallel group is not the whole world (creating a group is collective over the world)."""
    global _DATA_GROUP
    if _DATA_GROUP is None:
        import torch
        import torch.distributed as dist
        from vllm.utils import nccl

        if dist.get_world_size() != tp.world_size:
            _DATA_GROUP = tp.device_group
        else:
            with nccl.unpinned_nccl_env():
                group = dist.new_group(tp.ranks, backend="nccl")
                # NCCL builds the communicator at its first collective, which must see the unpinned variables.
                dist.all_reduce(torch.zeros(1, device=torch.cuda.current_device()), group=group)
            _DATA_GROUP = group
    return _DATA_GROUP


def all_reduce(input_: Any) -> Any:
    """The tensor-parallel all-reduce of Inkling-2's layers: each element's rank partials summed in rank order in fp32
    (floating point)."""
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.determinism.batch_invariant import all_reduce_batch_invariant
    from vllm.model_executor.determinism.batch_invariant import reduce_scatter_batch_invariant

    tp = get_tp_group()
    if tp.world_size == 1 or not input_.is_floating_point():
        return tensor_model_parallel_all_reduce(input_)
    custom = getattr(tp.device_communicator, "ca_comm", None)
    if (
        custom is not None
        and not custom.disabled
        and getattr(custom, "batch_invariant", False)
        and custom.should_custom_ar(input_)
    ):
        out = custom.custom_all_reduce(input_)
        if out is not None:
            return out
    group = _data_group(tp)
    if input_.numel() < SCATTER_MIN_ELEMENTS:
        return all_reduce_batch_invariant(input_, group)
    rows = input_.shape[0]
    padded = -(-rows // tp.world_size) * tp.world_size
    x = input_.contiguous()
    if padded != rows:
        x = torch.cat((x, x.new_zeros(padded - rows, *x.shape[1:])))
    out = torch.empty_like(x)
    dist.all_gather_into_tensor(out, reduce_scatter_batch_invariant(x, group), group=group)
    return out[:rows]


def gather_logits(self: Any, logits: Any) -> Any:
    """``LogitsProcessor._gather_logits``: Inkling-2's vocab shards concatenated in rank order over the unpinned group,
    other heads as vLLM gathers them."""
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if not getattr(self, "gather_unpinned", False) or not self.use_all_gather or tp.world_size == 1:
        return _DEFAULT_GATHER_LOGITS(self, logits)
    group = _data_group(tp)
    if group is tp.device_group:
        return _DEFAULT_GATHER_LOGITS(self, logits)
    shards = logits.new_empty((tp.world_size, *logits.shape))
    dist.all_gather_into_tensor(shards, logits.contiguous(), group=group)
    return shards.movedim(0, -2).reshape(*logits.shape[:-1], -1)


def _marks_its_head(compute_logits: Any) -> Any:
    """``compute_logits`` marking the model's logits processor (under LoRA, the wrapped one) for ``gather_logits``."""

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        processor = self.logits_processor
        getattr(processor, "base_layer", processor).gather_unpinned = True
        return compute_logits(self, *args, **kwargs)

    return wrapped


def pin_inkling2_kernels() -> None:
    """The kernel choices the patched sampler makes, ungated: the trainer's matching forward calls the same kernels."""
    from vllm.models.inkling2.nvidia import attention as layer_attention
    from vllm.models.inkling2.nvidia import model as layer_model
    from vllm.models.inkling2.nvidia import sconv as layer_sconv
    from vllm.models.inkling2.nvidia.ops import attention
    from vllm.models.inkling2.nvidia.ops import attn_res as ops_attn_res
    from vllm.models.inkling2.nvidia.ops import sconv as ops_sconv

    attention.plan_decode_attention = layer_attention.plan_decode_attention = decode_attention_splits
    if not isinstance(attention._rel_decode_combine_kernel, PinnedCombine):
        attention._rel_decode_combine_kernel = PinnedCombine(attention._rel_decode_combine_kernel)
    layer_sconv.Inkling2ShortConv.dynamic_taps = dynamic_taps
    ops_attn_res.attn_res = layer_model.attn_res = attn_res
    ops_sconv._prologue_block_t = lambda num_tokens: PROLOGUE_BLOCK_T
    ops_sconv._prologue_qr_tokens = lambda num_tokens: 0


def ensure_inkling2_batch_invariance() -> None:
    global _APPLIED, _DEFAULT_GATHER_LOGITS
    if _APPLIED or not inkling2_batch_invariance_requested():
        return
    try:
        from vllm.model_executor.layers import logits_processor
        from vllm.models.inkling2.nvidia import model as layer_model
        from vllm.models.inkling2.nvidia import moe as layer_moe
        from vllm.models.inkling2.nvidia.ops import allreduce
        from vllm.v1.attention.backend import AttentionBackend

        pin_inkling2_kernels()
        _tune_experts()
    except ImportError:
        return
    allreduce.Inkling2AllReduceWorkspace.create = classmethod(lambda cls, *args, **kwargs: None)
    layer_model.tensor_model_parallel_all_reduce = layer_moe.tensor_model_parallel_all_reduce = all_reduce
    _DEFAULT_GATHER_LOGITS = logits_processor.LogitsProcessor._gather_logits
    logits_processor.LogitsProcessor._gather_logits = gather_logits
    model_cls = layer_model.Inkling2ForConditionalGeneration
    model_cls.compute_logits = _marks_its_head(model_cls.compute_logits)
    default = AttentionBackend.supports_batch_invariance.__func__

    def supports_batch_invariance(cls) -> bool:
        return cls.get_name() in BACKENDS or default(cls)

    AttentionBackend.supports_batch_invariance = classmethod(supports_batch_invariance)
    _APPLIED = True
