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
"""Training operators whose forward is the kernel a batch-invariant vLLM sampler runs, with a native backward.

Each forward calls the function vLLM 0.32 calls for the same operator on CUDA with ``VLLM_BATCH_INVARIANT=1`` and
``enforce_eager=True``, on tensors of the same shape, dtype and layout, so the output has the sampler's bytes:

* linear layers: ``linear_batch_invariant``, a Triton persistent matmul whose tile shape is looked up by ``(N, K)``
  and whose ``BLOCK_K`` is fixed per shape, so a row's reduction order does not depend on how many rows a call has;
* RMSNorm on one tensor: ``rms_norm_batch_invariant``, one Triton program per row;
* a residual add followed by RMSNorm: vLLM's ``fused_add_rms_norm`` CUDA kernel, whose block size is pinned to 1024
  when ``VLLM_BATCH_INVARIANT`` is set. It rounds ``input + residual`` to the input dtype and normalizes the rounded
  sum, so it is called here with a zero input and the already-rounded sum as the residual, which gives the same
  bytes and lets the residual add stay an ordinary tensor add;
* rotary embedding: ``rotary_embedding`` on a cos/sin cache built as vLLM builds it;
* SwiGLU: ``silu_and_mul``;
* attention: ``flash_attn_varlen_func`` from ``vllm.vllm_flash_attn`` over a paged KV cache with the sampler's page
  size, ``num_splits=1`` and no scheduler metadata. vLLM asserts in ``test_decode_logprobs_match_prefill_logprobs``
  that a prefill over the full sequence reproduces each decode step bitwise in this mode, which is what lets one
  full-sequence call here stand for the sampler's token-by-token decode;
* the sampled token's logprob: Model Runner V2's ``compute_token_logprobs`` kernel, vLLM 0.32's default runner.

The backward of every operator is the ordinary math in the training dtype or fp32. It is not bitwise to anything;
attention's backward recomputes the forward with the trainer's FlashAttention, so its gradient is that of a forward
that differs from the one above in the last bits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

from arctic_platform.inference.vllm.cublaslt_linear import MIN_CUBLASLT_OUTPUT
from arctic_platform.model.implementations.gpu.action_masks import action_masks_to_lm_head
from arctic_platform.model.implementations.gpu.action_masks import apply_lm_head_action_masks_
from arctic_platform.model.implementations.gpu.action_masks import filter_lm_head_action_masks
from arctic_platform.model.implementations.gpu.action_masks import slice_lm_head_action_masks
from arctic_platform.model.implementations.gpu.action_masks import validate_action_mask_targets

BATCH_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"


def require_batch_invariant_env() -> None:
    """Set ``VLLM_BATCH_INVARIANT=1`` for this process, or fail if it is set to something else.

    vLLM's CUDA ops read the variable once, at their first call, and keep the answer for the life of the process, so
    it has to be set before any of them runs; the normalization kernels pick a different block size without it.
    """
    value = os.environ.get(BATCH_INVARIANT_ENV)
    if value is None:
        os.environ[BATCH_INVARIANT_ENV] = "1"
        return
    try:
        enabled = int(value) != 0
    except ValueError:
        enabled = False
    if not enabled:
        raise RuntimeError(
            f"{BATCH_INVARIANT_ENV}={value!r} in the trainer environment; the vLLM-aligned forward needs it set to 1"
        )


def _batch_invariant():
    from vllm.model_executor.determinism import batch_invariant

    return batch_invariant


# "1": the bf16 linears and LM head on cuBLASLt, as a sampler with ARCTIC_VLLM_CUBLASLT_LINEAR=1 runs them
# (arctic_platform.inference.vllm.cublaslt_linear). Needs CUBLASLT_WORKSPACE_SIZE=1 from the process's start (no
# split-K, so the same bits at every row count).
CUBLASLT_ENV = "ARCTIC_VLLM_ALIGNED_CUBLASLT"


def _bi_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """The sampler's batch-invariant bf16 linear: vLLM's Triton persistent matmul, or cuBLASLt (:data:`CUBLASLT_ENV`)."""
    if os.environ.get(CUBLASLT_ENV) == "1" and weight.shape[0] >= MIN_CUBLASLT_OUTPUT:
        # A narrower output stays on the Triton matmul, as the sampler's cuBLASLt patch keeps it.
        if os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1":
            raise RuntimeError(f"{CUBLASLT_ENV}=1 needs CUBLASLT_WORKSPACE_SIZE=1 in the trainer's environment")
        torch.backends.cuda.preferred_blas_library(backend="cublaslt")
        return torch.nn.functional.linear(x, weight, bias)
    if bias is None:
        return _batch_invariant().linear_batch_invariant(x, weight)
    return _batch_invariant().linear_batch_invariant(x, weight, bias)


def _custom_ops():
    from vllm import _custom_ops

    return _custom_ops


def _silu_and_mul_kernel(out: torch.Tensor, x: torch.Tensor) -> None:
    _custom_ops()  # loads vllm._C, which registers torch.ops._C
    torch.ops._C.silu_and_mul(out, x)


def _rms_norm_backward(x: torch.Tensor, weight: torch.Tensor, eps: float, grad: torch.Tensor):
    hidden = x.float()
    inv_rms = torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    normed = hidden * inv_rms
    weighted_grad = grad.float() * weight.float()
    grad_x = inv_rms * (weighted_grad - normed * (weighted_grad * normed).mean(-1, keepdim=True))
    grad_weight = (grad.float() * normed).reshape(-1, x.shape[-1]).sum(0)
    return grad_x.to(x.dtype), grad_weight.to(weight.dtype)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        return _bi_linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        grad_x = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = (grad_2d @ weight).view(x.shape)
        if ctx.needs_input_grad[1]:
            grad_weight = grad_2d.t() @ x.reshape(-1, x.shape[-1])
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_2d.sum(0)
        return grad_x, grad_weight, grad_bias


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """``x @ weight.T + bias`` through vLLM's batch-invariant matmul.

    The tile shape is chosen by ``(N, K)``, so a caller must pass the weight with the sampler's row count: the
    concatenated q/k/v and gate/up weights rather than their pieces.
    """
    if x.dtype != weight.dtype:
        raise TypeError(f"vLLM-aligned linear needs matching dtypes, got input {x.dtype} and weight {weight.dtype}")
    return _Linear.apply(x, weight, bias)


def row_parallel_linear_kernel(x: torch.Tensor, weight: torch.Tensor, tp_size: int) -> torch.Tensor:
    """vLLM's ``RowParallelLinear`` at ``tp_size`` ranks, on one device, without autograd.

    Rank ``r`` multiplies its slice of the input columns by its slice of the weight's columns and rounds the result
    to the model dtype; vLLM's batch-invariant custom all-reduce then adds the ranks' partials in fp32 in rank order
    and rounds once. ``tp_size=1`` is :func:`linear_kernel`.
    """
    if tp_size == 1:
        return linear_kernel(x, weight)
    in_features = x.shape[-1]
    if in_features % tp_size:
        raise ValueError(f"{in_features} input features do not split across {tp_size} tensor-parallel ranks")
    shard = in_features // tp_size
    total = None
    for rank in range(tp_size):
        columns = slice(rank * shard, (rank + 1) * shard)
        partial = linear_kernel(x[..., columns].contiguous(), weight[:, columns].contiguous()).float()
        total = partial if total is None else total + partial
    assert total is not None
    return total.to(x.dtype)


class _RowParallelLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, tp_size):
        ctx.save_for_backward(x, weight)
        return row_parallel_linear_kernel(x, weight, tp_size)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        grad_x = (grad_2d @ weight).view(x.shape) if ctx.needs_input_grad[0] else None
        grad_weight = grad_2d.t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        return grad_x, grad_weight, None


def row_parallel_linear(x: torch.Tensor, weight: torch.Tensor, tp_size: int = 1) -> torch.Tensor:
    """:func:`row_parallel_linear_kernel` with the ordinary linear backward."""
    if tp_size == 1:
        return linear(x, weight)
    return _RowParallelLinear.apply(x, weight, tp_size)


def tensor_parallel_embedding(hidden: torch.Tensor, tp_size: int) -> torch.Tensor:
    """An embedding lookup as vLLM's ``VocabParallelEmbedding`` returns it at ``tp_size`` ranks.

    One rank holds each row and the others contribute zeros to an all-reduce, which only turns ``-0.0`` into
    ``+0.0``; the addition of ``+0.0`` does the same and keeps the gradient.
    """
    if tp_size == 1:
        return hidden
    return (hidden.float() + 0.0).to(hidden.dtype)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, fused):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        if not fused:
            return _batch_invariant().rms_norm_batch_invariant(x, weight, eps)
        hidden = x.reshape(-1, x.shape[-1])
        out = torch.zeros(hidden.shape, dtype=hidden.dtype, device=hidden.device)
        _custom_ops().fused_add_rms_norm(out, hidden.clone(memory_format=torch.contiguous_format), weight, eps)
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad_x, grad_weight = _rms_norm_backward(x, weight, ctx.eps, grad_out)
        return grad_x, grad_weight, None, None


def _flashinfer_norm():
    import flashinfer.norm

    return flashinfer.norm


def gemma_rms_norm_kernel(
    x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The Gemma RMSNorm (``x * (1 + w)``) of vLLM's NVIDIA Qwen3.5 model without autograd: FlashInfer's
    ``gemma_rmsnorm``, or with ``residual`` its ``gemma_fused_add_rmsnorm``, which returns the norm of ``x + residual``
    and that sum rounded to the input dtype (the residual vLLM carries on)."""
    norm = _flashinfer_norm()
    weight = weight.to(x.dtype)
    if residual is None:
        return norm.gemma_rmsnorm(x.contiguous(), weight, eps), None
    hidden, new_residual = x.contiguous().clone(), residual.to(x.dtype).contiguous().clone()
    norm.gemma_fused_add_rmsnorm(hidden, new_residual, weight, eps)
    return hidden, new_residual


def _rms_norm_backward_fp32(hidden: torch.Tensor, weight: torch.Tensor, eps: float, grad: torch.Tensor):
    """``(grad_hidden, grad_weight)`` in fp32 for ``hidden * rsqrt(mean(hidden**2) + eps) * weight``."""
    inv_rms = torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    normed = hidden * inv_rms
    weighted_grad = grad.float() * weight
    grad_hidden = inv_rms * (weighted_grad - normed * (weighted_grad * normed).mean(-1, keepdim=True))
    grad_weight = (grad.float() * normed).reshape(-1, hidden.shape[-1]).sum(0)
    return grad_hidden, grad_weight


class _GemmaRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return gemma_rms_norm_kernel(x, weight, eps)[0]

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad_x, grad_weight = _rms_norm_backward_fp32(x.float(), weight.float() + 1.0, ctx.eps, grad_out)
        return grad_x.to(x.dtype), grad_weight.to(weight.dtype), None


class _GemmaFusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        ctx.save_for_backward(x, residual, weight)
        ctx.eps = eps
        return gemma_rms_norm_kernel(x, weight, eps, residual)

    @staticmethod
    def backward(ctx, grad_out, grad_residual):
        x, residual, weight = ctx.saved_tensors
        hidden = x.float() + residual.float()
        grad_hidden, grad_weight = _rms_norm_backward_fp32(hidden, weight.float() + 1.0, ctx.eps, grad_out)
        if grad_residual is not None:
            grad_hidden = grad_hidden + grad_residual.float()
        return grad_hidden.to(x.dtype), grad_hidden.to(residual.dtype), grad_weight.to(weight.dtype), None


def gemma_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """:func:`gemma_rms_norm_kernel` with an fp32 backward; with ``residual`` both outputs carry gradients."""
    if residual is None:
        return _GemmaRMSNorm.apply(x, weight, eps), None
    return _GemmaFusedAddRMSNorm.apply(x, residual, weight, eps)


def silu_and_mul_kernel(x: torch.Tensor) -> torch.Tensor:
    """The forward of :func:`silu_and_mul` without autograd."""
    out = torch.empty(x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype, device=x.device)
    _silu_and_mul_kernel(out, x.contiguous())
    return out


def linear_kernel(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """The forward of :func:`linear` without autograd."""
    return _bi_linear(x, weight, bias)


def _fused_topk():
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

    return fused_topk


def moe_topk(
    x: torch.Tensor, logits: torch.Tensor, top_k: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's softmax top-k router on ``[tokens, experts]`` logits: fp32 weights and int32 expert ids, each token on
    its own (``topk_softmax``), the order its fused experts sum the slots in. No autograd."""
    weights, ids, _ = _fused_topk()(x, logits, top_k, renormalize)
    return weights, ids


def _triton_fused_experts(num_experts: int, top_k: int, hidden: int, intermediate: int, device: torch.device,
                          activation: str = "silu"):  # fmt: skip
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
    from vllm.v1.worker.workspace import init_workspace_manager
    from vllm.v1.worker.workspace import is_workspace_manager_initialized

    if not is_workspace_manager_initialized():  # the fused-MoE kernels take their scratch from vLLM's workspace
        init_workspace_manager(device)
    moe_activation = MoEActivation(activation)
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=moe_activation,
        in_dtype=torch.bfloat16,
        device=device,
        routing_method=RoutingMethodType.Renormalize,
    )
    quant_config = FusedMoEQuantConfig.make()
    prepare = maybe_make_prepare_finalize(
        moe=moe_config, quant_config=quant_config, allow_new_interface=True, use_monolithic=False
    )
    return FusedMoEKernel(prepare, TritonExperts(moe_config, quant_config)), moe_activation


def moe_experts(x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor,
                top_k: int, activation: str = "silu", lora: Any = None) -> torch.Tensor:  # fmt: skip
    """vLLM's unquantized routed experts at TP 1: its Triton fused-MoE kernel (``gate``/``up`` rows of ``w13``
    ``[E, 2I, H]``, ``w2 [E, H, I]``) with the routing weights applied on the output, then ``moe_sum`` over each
    token's ``top_k`` slots, in bf16. Batch-invariant mode fixes the kernel's tile config. No autograd.

    ``activation`` is vLLM's ``MoEActivation`` value; a non-gated one (``"relu2_no_mul"``, Nemotron-H) takes ``w13``
    as the up projection alone, ``[E, I, H]``. ``lora``, a routed-expert adapter as ``lora.expert_lora`` serves it,
    is added inside the kernel as vLLM's LoRA experts add it: each projection's update right after its matmul, the
    down projection's scaled by the routing weight."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    num_experts, rows, hidden = w13.shape
    intermediate = rows // 2 if MoEActivation(activation).is_gated else rows
    kernel, moe_activation = _triton_fused_experts(num_experts, top_k, hidden, intermediate, x.device, activation)
    if lora is not None:
        context = _moe_lora_context(lora, x.shape[0], top_k, x.device)
        kernel.fused_experts.set_lora_context(context)
        if hasattr(kernel.prepare_finalize, "set_lora_context"):
            kernel.prepare_finalize.set_lora_context(context)
    return kernel.apply(x.contiguous(), w13, w2, weights, ids, activation=moe_activation,
                        global_num_experts=num_experts, expert_map=None, apply_router_weight_on_input=False)  # fmt: skip


# The LoRA token-mapping wrapper per device, with the token count it holds.
_PUNICA: dict[torch.device, tuple[int, Any]] = {}


def _moe_lora_context(lora: Any, tokens: int, top_k: int, device: torch.device) -> Any:
    """vLLM's ``MoELoRAContext`` for one adapter in slot 0 with every token on it, as the engine builds it for
    ``max_loras=1``. The stacked factors take the adapter's own rank: a rank zero-padded to the engine's
    ``max_lora_rank`` gives the same bits."""
    import vllm.envs as envs
    from vllm.config.lora import LoRAConfig
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

    capacity, punica = _PUNICA.get(device, (0, None))
    if capacity < tokens:
        capacity = max(tokens, 65536)
        punica = PunicaWrapperGPU(capacity, 256, device, lora_config=LoRAConfig(max_lora_rank=64, max_loras=1))
        _PUNICA[device] = (capacity, punica)
    punica.token_mapping_meta.prepare_tensors(torch.zeros(tokens, dtype=torch.int32, device=device))
    w13_a, w13_b, w2_a, w2_b = lora
    return MoELoRAContext(
        w13_lora_a_stacked=tuple(a.unsqueeze(0) for a in w13_a),
        w13_lora_b_stacked=tuple(b.unsqueeze(0) for b in w13_b),
        w2_lora_a_stacked=(w2_a.unsqueeze(0),),
        w2_lora_b_stacked=(w2_b.unsqueeze(0),),
        adapter_enabled=torch.tensor([1, 0], dtype=torch.int32, device=device),
        max_loras=1,
        top_k=top_k,
        w13_num_slices=len(w13_a),
        fully_sharded=False,
        tp_rank=0,
        tp_size=1,
        local_num_experts=w2_a.shape[0],
        punica_wrapper=punica,
        use_tuned_config=bool(envs.VLLM_TUNED_CONFIG_FOLDER),
    )


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, *, fused: bool) -> torch.Tensor:
    """RMSNorm of ``x`` over its last dimension with the kernel the sampler runs at this position.

    ``fused=False`` is vLLM's norm of a single tensor: the first decoder layer's input norm and the q/k norms.
    ``fused=True`` is the norm vLLM evaluates inside ``fused_add_rms_norm``; ``x`` is then the rounded residual sum
    the sampler's kernel would form, which a caller gets with an ordinary add of the two branches.
    """
    return _RMSNorm.apply(x, weight, eps, fused)


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, query, key, cos_sin_cache, head_size, is_neox):
        query = query.contiguous().clone()
        key = key.contiguous().clone()
        _custom_ops().rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox)
        ctx.save_for_backward(positions, cos_sin_cache)
        ctx.head_size = head_size
        ctx.is_neox = is_neox
        return query, key

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        positions, cos_sin_cache = ctx.saved_tensors
        grad_query = grad_query.contiguous().clone()
        grad_key = grad_key.contiguous().clone()
        # The rotation is orthogonal, so its transpose is the rotation by the negated angle.
        _custom_ops().rotary_embedding(
            positions, grad_query, grad_key, ctx.head_size, cos_sin_cache, ctx.is_neox, 0, True
        )
        return None, grad_query, grad_key, None, None, None


def rotary(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
    *,
    is_neox: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``query`` and ``key`` (``[tokens, heads * head_size]``) by vLLM's rotary kernel."""
    return _Rotary.apply(positions, query, key, cos_sin_cache, head_size, is_neox)


def rotary_cos_sin_cache(
    *, rotary_dim: int, base: float | int, max_position: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """The ``[max_position, rotary_dim]`` cos/sin cache of vLLM's default ``RotaryEmbedding``.

    The same expressions as ``RotaryEmbeddingBase._compute_cos_sin_cache``, evaluated in fp32 on the GPU as vLLM
    does when it builds the model under a CUDA default device, then cast to the model dtype. ``base`` is the config's
    ``rope_theta`` as given, since vLLM passes it on unconverted.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float, device=device) / rotary_dim))
    positions = torch.arange(max_position, dtype=torch.float, device=device)
    freqs = torch.einsum("i,j -> ij", positions, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)


# Rows per piece of the MLP activations' fp32 backward: whole, it holds several fp32 copies of the
# [tokens, 2 x intermediate] activation at once, tens of GiB on a long-context micro-batch.
_BACKWARD_ROWS = 4096


class _SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        half = x.shape[-1] // 2
        out = torch.empty(x.shape[:-1] + (half,), dtype=x.dtype, device=x.device)
        _silu_and_mul_kernel(out, x)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        half = x.shape[-1] // 2
        rows, grads = x.reshape(-1, x.shape[-1]), grad_out.reshape(-1, half)
        out = torch.empty_like(rows)
        for start in range(0, rows.shape[0], _BACKWARD_ROWS):
            piece = slice(start, start + _BACKWARD_ROWS)
            gate, up = rows[piece, :half].float(), rows[piece, half:].float()
            sigmoid = torch.sigmoid(gate)
            grad = grads[piece].float()
            out[piece, :half] = grad * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
            out[piece, half:] = grad * gate * sigmoid
        return out.view_as(x)


class _ReluSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        out = torch.empty_like(x)
        _custom_ops()  # loads vllm._C, which registers torch.ops._C
        torch.ops._C.relu_squared(out, x.contiguous())
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        rows, grads = x.reshape(-1, x.shape[-1]), grad_out.reshape(-1, x.shape[-1])
        out = torch.empty_like(rows)
        for start in range(0, rows.shape[0], _BACKWARD_ROWS):
            piece = slice(start, start + _BACKWARD_ROWS)
            out[piece] = grads[piece].float() * 2.0 * torch.relu(rows[piece].float())
        return out.view_as(x)


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """``relu(x)**2`` with vLLM's ``ReLUSquaredActivation`` CUDA kernel (Nemotron-H's MLPs)."""
    return _ReluSquared.apply(x)


def mean_last_dim_kernel(x: torch.Tensor) -> torch.Tensor:
    """``x.mean(-1, keepdim=True)`` as a batch-invariant sampler evaluates it: vLLM's Triton mean, which replaces
    ``aten::mean.dim`` there. No autograd."""
    return _batch_invariant().mean_batch_invariant(x, [-1], True)


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """``silu(x[..., :d]) * x[..., d:]`` by vLLM's kernel; ``x`` is the concatenated gate/up projection."""
    return _SiluAndMul.apply(x.contiguous())


@dataclass(frozen=True)
class PackedLayout:
    """Where each packed sequence lies in a ``[tokens]`` window, and the paged KV layout the sampler would use.

    The sampler stores a sequence's keys and values in pages of ``block_size`` tokens and attends through a block
    table. The layout here gives every sequence its own run of pages, so a full-sequence attention call reads the
    cache the way the sampler's prefill and decode do.

    A sequence may also be the tail of a longer one, as a request that resumes from cached pages is: its tokens are
    the queries, ``key_lens`` counts its keys, and its block table starts with pages other sequences wrote.
    ``key_index`` then lists, sequence by sequence, the token that wrote each key, and ``key_cu_seqlens`` bounds
    those lists; both are ``None`` when every sequence's keys are its own tokens.
    """

    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    seq_lens: torch.Tensor
    max_seqlen: int
    block_size: int
    block_table: torch.Tensor
    slots: torch.Tensor
    num_blocks: int
    key_lens: torch.Tensor | None = None
    max_key_len: int | None = None
    key_index: torch.Tensor | None = None
    key_cu_seqlens: torch.Tensor | None = None

    @property
    def num_tokens(self) -> int:
        return int(self.positions.numel())

    @classmethod
    def build(cls, position_ids: torch.Tensor, *, block_size: int, cu_seqlens: torch.Tensor | None = None):
        """Lay out ``position_ids`` (``[batch, seq]``), one sequence per run that starts at position 0.

        A row boundary of a ``[batch, seq]`` input also starts a sequence. ``cu_seqlens`` overrides the boundaries
        when the caller has them.
        """
        positions = position_ids.reshape(-1).to(torch.long)
        device = positions.device
        num_tokens = int(positions.numel())
        if cu_seqlens is None:
            starts = positions == 0
            starts[0] = True
            if position_ids.dim() == 2 and position_ids.shape[0] > 1:
                starts[:: position_ids.shape[1]] = True
            boundaries = torch.nonzero(starts, as_tuple=False).flatten()
            cu_seqlens = torch.cat((boundaries, torch.tensor([num_tokens], device=device)))
        cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32)
        if int(cu_seqlens[0].item()) != 0 or int(cu_seqlens[-1].item()) != num_tokens:
            raise ValueError(f"cu_seqlens must run from 0 to the token count {num_tokens}, got {cu_seqlens.tolist()}")
        seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)
        if bool((seq_lens <= 0).any().item()):
            raise ValueError("every packed sequence must hold at least one token")
        blocks_per_seq = (seq_lens + block_size - 1) // block_size
        first_block = torch.cumsum(blocks_per_seq, 0) - blocks_per_seq
        num_blocks = int(blocks_per_seq.sum().item())
        max_blocks = int(blocks_per_seq.max().item())
        columns = torch.arange(max_blocks, device=device, dtype=torch.int32)
        block_table = torch.where(
            columns[None, :] < blocks_per_seq[:, None],
            first_block[:, None].to(torch.int32) + columns[None, :],
            torch.zeros((), device=device, dtype=torch.int32),
        ).contiguous()
        seq_of_token = torch.repeat_interleave(torch.arange(seq_lens.numel(), device=device), seq_lens.to(torch.long))
        offset_in_seq = torch.arange(num_tokens, device=device) - cu_seqlens[:-1].to(torch.long)[seq_of_token]
        slots = first_block.to(torch.long)[seq_of_token] * block_size + offset_in_seq
        return cls(
            positions=positions,
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            max_seqlen=int(seq_lens.max().item()),
            block_size=block_size,
            block_table=block_table,
            slots=slots,
            num_blocks=num_blocks,
        )


def _fa_utils():
    from vllm.v1.attention.backends import fa_utils

    return fa_utils


def _trainer_flash_attn_varlen_func():
    """The trainer's differentiable FlashAttention varlen call: FA3 on Hopper, else FA2, else FA4.

    The returned function takes ``(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale=,
    causal=)`` and returns the attention output alone, whichever package provides it.
    """
    try:
        from flash_attn_interface import flash_attn_varlen_func as fa3
    except ImportError:
        fa3 = None
    if fa3 is not None:

        def call_fa3(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
            out = fa3(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=softmax_scale, causal=causal)
            return out[0] if isinstance(out, tuple) else out

        return call_fa3
    try:
        from flash_attn import flash_attn_varlen_func as fa2

        return fa2
    except ImportError:
        pass
    try:
        from flash_attn.cute import flash_attn_varlen_func as fa4
    except ImportError as error:
        raise ImportError(
            "the vLLM-aligned attention backward needs flash_attn_interface (FA3), flash_attn (FA2) or "
            "flash_attn.cute (FA4)"
        ) from error

    def call_fa4(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
        out = fa4(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, softmax_scale=softmax_scale, causal=causal)
        return out[0] if isinstance(out, tuple) else out

    return call_fa4


def paged_attention_kernel(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, layout: PackedLayout, scale: float, fa_version: int
) -> torch.Tensor:
    """The forward of :func:`paged_attention` without autograd."""
    fa_utils = _fa_utils()
    num_kv_heads, head_size = key.shape[1], key.shape[2]
    cache_shape = (layout.num_blocks * layout.block_size, num_kv_heads, head_size)
    key_cache = key.new_zeros(cache_shape).index_copy_(0, layout.slots, key)
    value_cache = value.new_zeros(cache_shape).index_copy_(0, layout.slots, value)
    paged_shape = (layout.num_blocks, layout.block_size, num_kv_heads, head_size)
    num_seqs = int(layout.seq_lens.numel())
    unit_scale = torch.ones((), dtype=torch.float32, device=query.device).expand(num_seqs, num_kv_heads)
    return fa_utils.flash_attn_varlen_func(
        q=query,
        k=key_cache.view(paged_shape),
        v=value_cache.view(paged_shape),
        out=torch.empty_like(query),
        cu_seqlens_q=layout.cu_seqlens,
        max_seqlen_q=layout.max_seqlen,
        seqused_k=layout.seq_lens if layout.key_lens is None else layout.key_lens,
        max_seqlen_k=layout.max_seqlen if layout.max_key_len is None else layout.max_key_len,
        softmax_scale=scale,
        causal=True,
        alibi_slopes=None,
        window_size=None,
        block_table=layout.block_table,
        softcap=0,
        scheduler_metadata=None,
        fa_version=fa_version,
        q_descale=unit_scale if fa_utils.flash_attn_supports_quant_query_input() else None,
        k_descale=unit_scale,
        v_descale=unit_scale,
        num_splits=1,
        s_aux=None,
    )


class _PagedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, layout: PackedLayout, scale: float, fa_version: int):
        out = paged_attention_kernel(query, key, value, layout, scale, fa_version)
        ctx.save_for_backward(query, key, value)
        ctx.layout = layout
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        flash_attn_varlen_func = _trainer_flash_attn_varlen_func()
        query, key, value = ctx.saved_tensors
        layout: PackedLayout = ctx.layout
        with torch.enable_grad():
            inputs = tuple(t.detach().requires_grad_(True) for t in (query, key, value))
            keys, values = inputs[1], inputs[2]
            key_cu, max_key = layout.cu_seqlens, layout.max_seqlen
            if layout.key_index is not None:
                keys, values = keys[layout.key_index], values[layout.key_index]
                key_cu, max_key = layout.key_cu_seqlens, layout.max_key_len
            out = flash_attn_varlen_func(
                inputs[0],
                keys,
                values,
                layout.cu_seqlens,
                key_cu,
                layout.max_seqlen,
                max_key,
                softmax_scale=ctx.scale,
                causal=True,
            )
            grads = torch.autograd.grad(out, inputs, grad_out)
        return grads[0], grads[1], grads[2], None, None, None


def flash_attn_version(head_size: int) -> int:
    """The FlashAttention version vLLM's FLASH_ATTN backend picks on this GPU for ``head_size``."""
    version = _fa_utils().get_flash_attn_version(head_size=head_size)
    if version is None:
        raise RuntimeError("vLLM reports no FlashAttention version for this GPU")
    return int(version)


def paged_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layout: PackedLayout,
    *,
    scale: float,
    fa_version: int,
) -> torch.Tensor:
    """Causal attention of each packed sequence, ``[tokens, heads, head_size]`` in and out, as vLLM computes it."""
    return _PagedAttention.apply(query, key, value, layout, scale, fa_version)


def _padded_vocab(vocab_size: int, padding: int) -> int:
    return -(-vocab_size // padding) * padding


_LM_HEAD_VOCAB_CHUNK = 32768


def _token_logprobs_kernel(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    return compute_token_logprobs(logits, token_ids[:, None])[:, 0]


def _fp32_logits_linear():
    from arctic_platform.inference.vllm.batch_invariant_fp32_logits import linear_fp32_out

    return linear_fp32_out


def lm_head_logprobs_kernel(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    token_chunk_size: int,
    vocab_padding: int,
    fp32: bool = False,
    tensor_parallel: int = 1,
    action_masks=None,
) -> torch.Tensor:
    """The forward of :func:`lm_head_logprobs` without autograd; ``labels`` must be valid token ids and
    ``action_masks`` in the LM head's form (``action_masks_to_lm_head``)."""
    head = _fp32_logits_linear() if fp32 else _bi_linear
    vocab_size = weight.shape[0]
    padded = _padded_vocab(vocab_size, vocab_padding)
    if padded % tensor_parallel:
        raise ValueError(f"the padded vocabulary {padded} does not split across {tensor_parallel} ranks")
    lm_weight = weight
    if padded != vocab_size:
        lm_weight = torch.cat((weight, weight.new_zeros(padded - vocab_size, weight.shape[1])))
    shards = lm_weight.chunk(tensor_parallel)
    out = torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device)
    for start in range(0, hidden.shape[0], token_chunk_size):
        stop = min(start + token_chunk_size, hidden.shape[0])
        # vLLM's ParallelLMHead: each rank's logits over its slice of the padded vocabulary, gathered.
        logits = torch.cat([head(hidden[start:stop], shard) for shard in shards], dim=-1)[:, :vocab_size]
        if temperature != 1.0:
            logits = logits.float() / torch.tensor(temperature, dtype=torch.float32, device=logits.device)
        if action_masks is not None:
            # The sampler's grammar bitmask: the tokens a constrained position may not take get -inf before the
            # logprob, as the stock LM head does it (``apply_lm_head_action_masks_``).
            token_masks = slice_lm_head_action_masks(action_masks, token_start=start, token_end=stop)
            apply_lm_head_action_masks_(logits, token_masks, token_start=0, vocab_start=0, vocab_end=vocab_size)
            validate_action_mask_targets(labels[start:stop], token_masks, token_start=start,
                                         target_logits=logits.gather(1, labels[start:stop, None])[:, 0])  # fmt: skip
        out[start:stop] = _token_logprobs_kernel(logits, labels[start:stop])
    return out


class _LMHeadLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, temperature, token_chunk_size, vocab_padding, fp32, tensor_parallel,
                action_masks=None):  # fmt: skip
        out = lm_head_logprobs_kernel(hidden, weight, labels, temperature, token_chunk_size, vocab_padding, fp32,
                                      tensor_parallel, action_masks)  # fmt: skip
        ctx.save_for_backward(hidden, weight, labels)
        ctx.temperature = temperature
        ctx.token_chunk_size = token_chunk_size
        ctx.fp32 = fp32
        ctx.action_masks = action_masks
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, labels = ctx.saved_tensors
        tokens, vocab = hidden.shape[0], weight.shape[0]
        compute_dtype = torch.float32 if ctx.fp32 else weight.dtype
        inv_temperature = 1.0 / ctx.temperature
        token_chunks = [(t, min(t + ctx.token_chunk_size, tokens)) for t in range(0, tokens, ctx.token_chunk_size)]
        vocab_chunks = [(v, min(v + _LM_HEAD_VOCAB_CHUNK, vocab)) for v in range(0, vocab, _LM_HEAD_VOCAB_CHUNK)]
        grad = grad_out.float()

        token_masks = {t0: slice_lm_head_action_masks(ctx.action_masks, token_start=t0, token_end=t1)
                       for t0, t1 in token_chunks}  # fmt: skip

        def chunk_logits(t0, t1, w, v0):
            logits = (hidden[t0:t1].to(compute_dtype) @ w.t()).float().mul_(inv_temperature)
            apply_lm_head_action_masks_(logits, token_masks[t0], token_start=0, vocab_start=v0,
                                        vocab_end=v0 + w.shape[0])  # fmt: skip
            return logits

        # Pass 1: each token's logsumexp, one vocabulary slice at a time.
        lse = torch.empty(tokens, dtype=torch.float32, device=hidden.device)
        for t0, t1 in token_chunks:
            running_max = torch.full((t1 - t0,), float("-inf"), dtype=torch.float32, device=hidden.device)
            running_sum = torch.zeros(t1 - t0, dtype=torch.float32, device=hidden.device)
            for v0, v1 in vocab_chunks:
                logits = chunk_logits(t0, t1, weight[v0:v1].to(compute_dtype), v0)
                new_max = torch.maximum(running_max, logits.max(dim=-1).values)
                # A row the action mask has kept out of every slice so far is still -inf: shift it by 0, not by
                # -inf, whose difference with itself is NaN. Every other row shifts by its running max as before.
                shift = torch.where(torch.isinf(new_max), torch.zeros_like(new_max), new_max)
                running_sum = running_sum * torch.exp(running_max - shift) + torch.exp(logits - shift[:, None]).sum(
                    dim=-1
                )
                running_max = new_max
            lse[t0:t1] = running_max + torch.log(running_sum)

        # Pass 2: d(logprob)/d(logit) = onehot(label) - softmax, per vocabulary slice.
        grad_hidden = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
        grad_weight = torch.empty_like(weight)
        for v0, v1 in vocab_chunks:
            w = weight[v0:v1].to(compute_dtype)
            grad_w = torch.zeros(w.shape, dtype=torch.float32, device=weight.device)
            for t0, t1 in token_chunks:
                grad_logits = torch.exp(chunk_logits(t0, t1, w, v0) - lse[t0:t1, None]).mul_(-grad[t0:t1, None])
                local = labels[t0:t1] - v0
                rows = torch.nonzero((local >= 0) & (local < v1 - v0), as_tuple=True)[0]
                grad_logits[rows, local[rows]] += grad[t0:t1][rows]
                grad_logits = grad_logits.mul_(inv_temperature).to(compute_dtype)
                grad_hidden[t0:t1] += (grad_logits @ w).float()
                grad_w += (grad_logits.t() @ hidden[t0:t1].to(compute_dtype)).float()
            grad_weight[v0:v1] = grad_w.to(weight.dtype)
        return grad_hidden.to(hidden.dtype), grad_weight, None, None, None, None, None, None, None


def lm_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    token_chunk_size: int = 1024,
    vocab_padding: int = 64,
    fp32: bool = False,
    tensor_parallel: int = 1,
    action_masks: dict | None = None,
) -> torch.Tensor:
    """Log-probability of ``labels`` (``[tokens]``) under the logits of ``hidden`` (``[tokens, hidden]``).

    The logits are vLLM's: the LM-head matmul over the vocabulary padded to a multiple of ``vocab_padding`` (vLLM's
    ``ParallelLMHead`` padding, which sets the matmul's ``N``), in the model dtype, divided in fp32 by the
    temperature when it is not 1. The logprob of each label is then the value Model Runner V2's sampler reports,
    from its ``compute_token_logprobs`` kernel: ``logit - max - log(sum(exp(logit - max)))`` in fp32, which rounds
    differently from a full log-softmax followed by a gather. Rows are independent, so chunking them changes nothing.
    A label of -100 scores 0 and receives no gradient. ``fp32`` computes fp32 logits from the bf16 operands by
    vLLM's batch-invariant persistent matmul, as the sampler's fp32 LM head does in batch-invariant mode
    (:mod:`arctic_platform.inference.vllm.batch_invariant_fp32_logits`), and takes the gradient in fp32. At
    ``tensor_parallel`` > 1 the logits are the ranks' matmuls over their slices of the padded vocabulary, gathered.

    ``action_masks`` (the trainer's packed form, its positions those of ``labels``) are the sampler's grammar
    constraints, applied as the stock LM head applies them: a constrained position's disallowed tokens get -inf
    logits before the logprob and its gradient, a label the mask rejects is an error, and the constraints at -100
    labels are dropped.
    """
    ignored = labels == -100
    safe_labels = labels.masked_fill(ignored, 0).to(torch.long)
    masks = filter_lm_head_action_masks(action_masks_to_lm_head(action_masks, device=hidden.device), ~ignored)
    if masks is not None and not masks.has_constraints:
        masks = None
    logprobs = _LMHeadLogprobs.apply(
        hidden, weight, safe_labels, float(temperature), int(token_chunk_size), int(vocab_padding), bool(fp32),
        int(tensor_parallel), masks,
    )  # fmt: skip
    return logprobs.masked_fill(ignored, 0.0)
