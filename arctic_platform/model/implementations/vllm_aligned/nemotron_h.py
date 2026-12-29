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
"""A training forward for the stock transformers Nemotron-H (Nemotron-3-Nano, Nemotron-3.5-Lightning) that computes
the logprobs of vLLM's ``NemotronHForCausalLM`` at TP 1 under ``VLLM_BATCH_INVARIANT=1`` with
:mod:`arctic_platform.inference.vllm.mamba_batch_invariance` (``ARCTIC_MAMBA_BATCH_INVARIANT=1``), decode-only CUDA
graphs and no prefix caching.

The model is a stack of Mamba-2, MoE and attention blocks, each ``hidden + mixer(norm(hidden))`` with vLLM's fused
add + RMSNorm. What the sampler does, and what is reproduced here:

* Mamba-2: the input projection, then the causal conv, the SSD scan and the gated RMSNorm. vLLM prefills each prompt
  with ``causal_conv1d_fn`` and ``mamba_chunk_scan_combined_varlen`` (128-token chunks from the sequence start) and
  decodes the completion one token per step with ``causal_conv1d_update`` and ``selective_state_update`` from the
  prompt's final state. One ``causal_conv1d_fn`` over a whole row gives the conv's decode outputs bit for bit, and
  one varlen ``selective_state_update`` over a whole completion gives its per-step outputs (the state stays fp32 in
  registers, as the fp32 SSM cache holds it between steps), so a row costs one call of each kernel. ``A`` is
  ``-exp(A_log)`` in fp32; ``D`` and ``dt_bias`` are the model dtype, as vLLM stores them. With 8 norm groups the gated
  norm is vLLM's native one, whose mean is the batch-invariant Triton mean. vLLM's kernels have no backward: the
  layer's gradient comes from a differentiable fp32 recompute (a gathered causal conv and the chunked SSD scan of the
  Mamba-2 paper) per sequence;
* MoE: fp32 router logits from the batch-invariant fp32-output matmul, vLLM's fused sigmoid grouped top-k with the
  score-correction bias, the Triton fused experts with ``relu2`` and no gate, the routed output scaled by
  ``routed_scaling_factor`` in bf16, plus the shared ``relu2`` MLP. The gradient is the stock experts' at the experts
  vLLM chose, with the stock router's renormalized sigmoid scores;
* attention: one q/k/v matmul, no rotary embedding, the sampler's FlashAttention over a paged cache whose page is
  the hybrid page vLLM sets so that one attention page holds a Mamba state;
* a PEFT LoRA adapter on the attention, the Mamba input projection or a relu2 MLP (dense or shared expert) adds its
  update after the matmul with vLLM's LoRA kernels (``lora``); one on the routed experts (``target_parameters``) is
  added inside the fused experts, as vLLM's LoRA experts add it. The router takes none.

The prompt of a row ends after its first trained position (``labels != -100``, or the loss mask): what comes before
was prefilled, the rest decoded.
"""

from __future__ import annotations

import functools
import logging
import math
import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from arctic_platform.model.implementations.vllm_aligned import lora
from arctic_platform.model.implementations.vllm_aligned import ops

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_TYPES = frozenset({"nemotron_h"})
LOSS_MASK_KWARG = "vllm_aligned_loss_mask"
_KERNEL_BLOCK_ALIGNMENT = 16
_LAYERS_PER_CHECKPOINT = 2


def _layer_types(config) -> list[str]:
    types_ = getattr(config, "layers_block_type", None)
    if types_ is None:
        pattern = getattr(config, "hybrid_override_pattern", "")
        types_ = [{"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}[c] for c in pattern]
    return [{"linear_attention": "mamba", "full_attention": "attention"}.get(t, t) for t in types_]


def check_supported_config(config) -> None:
    """Fail unless ``config`` describes a model this forward reproduces."""
    if getattr(config, "model_type", None) not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"the vLLM-aligned Nemotron-H forward supports model types {sorted(SUPPORTED_MODEL_TYPES)}")
    kinds = set(_layer_types(config))
    if not kinds <= {"mamba", "moe", "attention", "mlp"}:
        raise ValueError(f"unsupported Nemotron-H block types {sorted(kinds)}")
    if getattr(config, "moe_latent_size", None) is not None:
        raise ValueError("the vLLM-aligned Nemotron-H forward does not cover latent MoE (moe_latent_size)")
    for name, value in (("mlp_hidden_act", "relu2"), ("mamba_hidden_act", "silu")):
        if getattr(config, name, value) != value:
            raise ValueError(f"the vLLM-aligned Nemotron-H forward needs {name}={value!r}")
    for name in ("use_bias", "mlp_bias", "attention_bias"):
        if getattr(config, name, False):
            raise ValueError(f"the vLLM-aligned Nemotron-H forward does not cover {name}=True")
    if getattr(config, "n_groups", 1) == 1:
        raise ValueError("the vLLM-aligned Nemotron-H forward covers the grouped gated norm (n_groups > 1)")
    if getattr(config, "sliding_window", None):
        raise ValueError("the vLLM-aligned Nemotron-H forward does not support sliding-window attention")


def hybrid_kv_block_size(config) -> int:
    """The attention page size vLLM 0.32 sets for this hybrid at TP 1 so that one page holds a Mamba-2 state: 16
    tokens times the 16-token attention pages a bf16 conv state plus an fp32 SSM state fill (vLLM forces the fp32
    SSM cache for Nemotron-H). The sampler logs it as "Setting attention block size to N tokens"."""
    attn_bytes_per_token = 2 * config.num_key_value_heads * config.head_dim * 2
    intermediate = config.mamba_num_heads * config.mamba_head_dim
    conv_dim = intermediate + 2 * config.n_groups * config.ssm_state_size
    conv_bytes = conv_dim * (config.conv_kernel - 1) * 2
    ssm_bytes = intermediate * config.ssm_state_size * 4
    pages = math.ceil((conv_bytes + ssm_bytes) / (_KERNEL_BLOCK_ALIGNMENT * attn_bytes_per_token))
    return _KERNEL_BLOCK_ALIGNMENT * pages


@dataclass(frozen=True)
class _Geometry:
    eps: float
    layer_types: tuple[str, ...]
    num_heads: int
    num_kv_heads: int
    head_dim: int
    mamba_heads: int
    mamba_head_dim: int
    n_groups: int
    state_size: int
    conv_width: int
    chunk_size: int
    top_k: int
    n_group: int
    topk_group: int
    norm_topk_prob: bool
    routed_scaling_factor: float
    kv_block_size: int

    @property
    def intermediate(self) -> int:
        return self.mamba_heads * self.mamba_head_dim

    @property
    def conv_dim(self) -> int:
        return self.intermediate + 2 * self.n_groups * self.state_size

    @classmethod
    def from_config(cls, config, kv_block_size: int) -> _Geometry:
        return cls(
            eps=float(config.layer_norm_epsilon),
            layer_types=tuple(_layer_types(config)),
            num_heads=int(config.num_attention_heads),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.head_dim),
            mamba_heads=int(config.mamba_num_heads),
            mamba_head_dim=int(config.mamba_head_dim),
            n_groups=int(config.n_groups),
            state_size=int(config.ssm_state_size),
            conv_width=int(config.conv_kernel),
            chunk_size=int(config.chunk_size),
            top_k=int(config.num_experts_per_tok),
            n_group=int(config.n_group),
            topk_group=int(config.topk_group),
            norm_topk_prob=bool(config.norm_topk_prob),
            routed_scaling_factor=float(config.routed_scaling_factor),
            kv_block_size=int(kv_block_size),
        )


@dataclass(frozen=True)
class MambaLayout:
    """Each packed sequence's prefilled prompt and decoded completion, as the Mamba-2 kernels take them.

    ``prefill_index`` / ``decode_index`` list the packed tokens of all prompts / completions in order;
    ``prefill_cu`` / ``decode_cu`` bound each sequence's share. ``chunk_cu``, ``chunk_seq`` and ``last_chunk`` are
    vLLM's SSD chunk metadata for the prompts (chunks of ``chunk_size`` from each prompt's start). ``prev_index``
    (``[tokens, width - 1]``) is the packed index of each token's earlier conv taps, -1 before its sequence start.
    """

    seq_cu: torch.Tensor
    prefill_index: torch.Tensor
    decode_index: torch.Tensor
    prefill_cu: torch.Tensor
    decode_cu: torch.Tensor
    chunk_cu: torch.Tensor
    chunk_seq: torch.Tensor
    last_chunk: torch.Tensor
    prev_index: torch.Tensor

    @property
    def num_seqs(self) -> int:
        return int(self.seq_cu.numel()) - 1

    @classmethod
    def build(cls, cu_seqlens: torch.Tensor, trained: torch.Tensor, *, chunk_size: int, conv_width: int):
        device = trained.device
        bounds = cu_seqlens.to(torch.long).tolist()
        num_tokens = bounds[-1]
        trained_positions = torch.nonzero(trained.reshape(-1).to(torch.bool), as_tuple=False).flatten().tolist()
        prefill, decode, prefill_lens, decode_lens = [], [], [], []
        chunk_lens, chunk_seq, last_chunk = [], [], []
        cursor = 0
        for seq, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            while cursor < len(trained_positions) and trained_positions[cursor] < start:
                cursor += 1
            first = trained_positions[cursor] if cursor < len(trained_positions) else end - 1
            prompt_end = min(first + 1, end)
            if prompt_end - start < 2:
                # vLLM runs a one-token prompt as a decode step from a zeroed state; not reproduced here.
                raise ValueError("the vLLM-aligned Nemotron-H forward needs prompts of at least two tokens")
            prefill.append(torch.arange(start, prompt_end))
            decode.append(torch.arange(prompt_end, end))
            prefill_lens.append(prompt_end - start)
            decode_lens.append(end - prompt_end)
            for lo in range(0, prompt_end - start, chunk_size):
                chunk_lens.append(min(chunk_size, prompt_end - start - lo))
                chunk_seq.append(seq)
            last_chunk.append(len(chunk_lens) - 1)

        def cumulative(lengths: list[int]) -> torch.Tensor:
            return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)

        positions = torch.arange(num_tokens)
        seq_start = torch.repeat_interleave(
            torch.tensor(bounds[:-1]), torch.tensor(bounds[1:]) - torch.tensor(bounds[:-1])
        )
        prev = torch.stack([positions - shift for shift in range(conv_width - 1, 0, -1)], dim=1)
        prev = torch.where(prev >= seq_start[:, None], prev, torch.full_like(prev, -1))
        return cls(
            seq_cu=cu_seqlens.to(device=device, dtype=torch.int32),
            prefill_index=torch.cat(prefill).to(device),
            decode_index=torch.cat(decode).to(device),
            prefill_cu=cumulative(prefill_lens),
            decode_cu=cumulative(decode_lens),
            chunk_cu=cumulative(chunk_lens),
            chunk_seq=torch.tensor(chunk_seq, dtype=torch.int32, device=device),
            last_chunk=torch.tensor(last_chunk, dtype=torch.int32, device=device),
            prev_index=prev.to(device),
        )


def _pin_mamba_kernels() -> None:
    from arctic_platform.inference.vllm.mamba_batch_invariance import pin_mamba_kernels

    pin_mamba_kernels()


def _mamba_ops():
    from vllm.model_executor.layers.mamba.ops import mamba_ssm
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.model_executor.layers.mamba.ops.ssd_combined import mamba_chunk_scan_combined_varlen

    return causal_conv1d_fn, mamba_chunk_scan_combined_varlen, mamba_ssm.selective_state_update


def _mamba_core_kernel(xbc, dt, conv_weight, conv_bias, A_log, D, dt_bias, g: _Geometry, lay: MambaLayout):
    """The SSD output ``[tokens, intermediate]`` (before the gated norm) as vLLM's prefill + decode compute it."""
    causal_conv1d_fn, chunk_scan, state_update = _mamba_ops()
    n, dtype, device = lay.num_seqs, xbc.dtype, xbc.device
    H, P, G, N = g.mamba_heads, g.mamba_head_dim, g.n_groups, g.state_size
    slots = torch.arange(1, n + 1, dtype=torch.int32, device=device)  # slot 0 is vLLM's null block
    conv_states = xbc.new_zeros(n + 1, g.conv_width - 1, g.conv_dim).transpose(1, 2)
    xbc = causal_conv1d_fn(xbc.t(), conv_weight.reshape(g.conv_dim, g.conv_width), conv_bias, conv_states=conv_states,
                           query_start_loc=lay.seq_cu, cache_indices=slots,
                           has_initial_state=torch.zeros(n, dtype=torch.bool, device=device), activation="silu").t()  # fmt: skip
    x, B, C = xbc.split((g.intermediate, G * N, G * N), dim=-1)
    A = -torch.exp(A_log.float())
    D, dt_bias = D.to(dtype), dt_bias.to(dtype)
    out = torch.empty(xbc.shape[0], H, P, dtype=dtype, device=device)

    p = lay.prefill_index
    out_p = torch.empty(p.numel(), H, P, dtype=dtype, device=device)
    states = chunk_scan(x[p].view(-1, H, P), dt[p], A, B[p].view(-1, G, N), C[p].view(-1, G, N), g.chunk_size,
                        lay.prefill_cu, lay.chunk_cu, lay.last_chunk, lay.chunk_seq, out_p, D=D, z=None,
                        dt_bias=dt_bias, initial_states=None, dt_softplus=True, dt_limit=(0.0, float("inf")),
                        state_dtype=torch.float32)  # fmt: skip
    out[p] = out_p

    d = lay.decode_index
    if d.numel():
        ssm_state = torch.zeros(n + 1, H, P, N, dtype=torch.float32, device=device)
        ssm_state[1:] = states
        out_d = torch.empty(d.numel(), H, P, dtype=dtype, device=device)
        state_update(ssm_state, x[d].view(-1, H, P), dt[d][:, :, None].expand(-1, -1, P),
                     A[:, None, None].expand(-1, P, N), B[d].view(-1, G, N), C[d].view(-1, G, N),
                     D[:, None].expand(-1, P), dt_bias[:, None].expand(-1, P), dt_softplus=True,
                     state_batch_indices=slots[:, None], dst_state_batch_indices=slots[:, None], out=out_d,
                     cu_seqlens=lay.decode_cu)  # fmt: skip
        out[d] = out_d
    return out.view(-1, g.intermediate)


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """``out[..., i, j] = sum(x[..., j + 1 : i + 1])`` for ``j <= i``, ``-inf`` above the diagonal."""
    T = x.shape[-1]
    x = x[..., None].expand(*x.shape, T)
    x = x.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1), 0)
    x = torch.cumsum(x, dim=-2)
    return x.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0), -torch.inf)


def _ssd_reference(x, dt, A, B, C, chunk: int) -> torch.Tensor:
    """The SSD scan of one sequence in fp32 (the Mamba-2 paper's chunked form); ``x [L, H, P]``, ``dt [L, H]``
    (after softplus), ``A [H]``, ``B``/``C [L, H, N]``. Returns ``[L, H, P]`` without the ``D`` skip."""
    L = x.shape[0]
    pad = -L % chunk
    if pad:
        x, dt, B, C = (F.pad(t, (0, 0) * (t.dim() - 1) + (0, pad)) for t in (x, dt, B, C))
    c = x.shape[0] // chunk
    X = (x * dt[..., None]).reshape(c, chunk, *x.shape[1:])
    dA = (dt * A).reshape(c, chunk, -1).permute(2, 0, 1)  # [H, c, l]
    B, C = B.reshape(c, chunk, *B.shape[1:]), C.reshape(c, chunk, *C.shape[1:])
    A_cumsum = torch.cumsum(dA, dim=-1)
    # Pairwise contractions: a four-operand einsum may materialize [c, l, s, H, N].
    scores = torch.einsum("clhn,cshn->chls", C, B) * torch.exp(_segsum(dA)).transpose(0, 1)
    y_diag = torch.einsum("chls,cshp->clhp", scores, X)
    decay_states = torch.exp(A_cumsum[:, :, -1:] - A_cumsum).permute(1, 2, 0)  # [c, l, H]
    states = torch.einsum("clhn,clhp->chpn", B * decay_states[..., None], X)
    states = torch.cat([torch.zeros_like(states[:1]), states], dim=0)
    decay_chunk = torch.exp(_segsum(F.pad(A_cumsum[:, :, -1], (1, 0))))  # [H, c + 1, c + 1]
    states = torch.einsum("hzc,chpn->zhpn", decay_chunk, states)[:-1]
    y_off = torch.einsum("clhn,chpn->clhp", C, states) * torch.exp(A_cumsum).permute(1, 2, 0)[..., None]
    return (y_diag + y_off).reshape(c * chunk, *x.shape[1:])[:L]


def _mamba_core_reference(xbc, dt, conv_weight, conv_bias, A_log, D, dt_bias, g: _Geometry, prev: torch.Tensor):
    """The same output in fp32 by differentiable torch ops, for one sequence (``prev`` its conv tap indices)."""
    H, P, G, N = g.mamba_heads, g.mamba_head_dim, g.n_groups, g.state_size
    padded = torch.cat([xbc.new_zeros(1, g.conv_dim), xbc]).float()
    taps = torch.cat([padded[prev + 1], padded[1:, None]], dim=1)  # [L, width, conv_dim], oldest tap first
    conv = (taps * conv_weight.reshape(g.conv_dim, g.conv_width).t().float()).sum(1)
    if conv_bias is not None:
        conv = conv + conv_bias.float()
    x, B, C = F.silu(conv).split((g.intermediate, G * N, G * N), dim=-1)
    x = x.reshape(-1, H, P)
    B = B.reshape(-1, G, N).repeat_interleave(H // G, dim=1)
    C = C.reshape(-1, G, N).repeat_interleave(H // G, dim=1)
    dt = F.softplus(dt.float() + dt_bias.float())
    y = _ssd_reference(x, dt, -torch.exp(A_log.float()), B, C, g.chunk_size) + x * D.float()[:, None]
    return y.reshape(-1, g.intermediate)


@functools.lru_cache(maxsize=None)
def _packed_mamba_kernels():
    """causal-conv1d's and mamba-ssm's differentiable kernels, or ``None`` where either is not installed."""
    try:
        from causal_conv1d import causal_conv1d_fn
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    except (ImportError, OSError) as error:
        logger.warning("Nemotron-H matching: the Mamba-2 backward runs one sequence at a time, which is slower; it needs"
                       " the causal-conv1d and mamba-ssm packages (%s)", error)  # fmt: skip
        return None
    return causal_conv1d_fn, mamba_chunk_scan_combined


def _mamba_core_packed(kernels, xbc, dt, conv_weight, conv_bias, A_log, D, dt_bias, g: _Geometry, seq_cu):
    """:func:`_mamba_core_reference` for a whole packed row, by the kernels stock transformers trains with. They run on
    fp32 inputs, and ``seq_idx`` keeps the sequences apart."""
    causal_conv1d_fn, chunk_scan = kernels
    H, P, G, N = g.mamba_heads, g.mamba_head_dim, g.n_groups, g.state_size
    lengths = seq_cu.diff().long()
    seq_idx = torch.repeat_interleave(torch.arange(lengths.numel(), dtype=torch.int32, device=lengths.device), lengths)
    seq_idx = seq_idx[None].contiguous()
    bias = conv_bias.float() if conv_bias is not None else None
    # Transposed without a copy: the conv kernel takes seq_idx only for channel-last inputs.
    conv = causal_conv1d_fn(xbc.float()[None].transpose(1, 2), conv_weight.reshape(g.conv_dim, g.conv_width).float(),
                            bias, activation="silu", seq_idx=seq_idx)  # fmt: skip
    x, B, C = conv.transpose(1, 2).split((g.intermediate, G * N, G * N), dim=-1)
    tokens = xbc.shape[0]
    y = chunk_scan(x.reshape(1, tokens, H, P).contiguous(), dt.float()[None].contiguous(), -torch.exp(A_log.float()),
                   B.reshape(1, tokens, G, N).contiguous(), C.reshape(1, tokens, G, N).contiguous(),
                   chunk_size=g.chunk_size, D=D.float(), z=None, dt_bias=dt_bias.float(), seq_idx=seq_idx,
                   dt_softplus=True)  # fmt: skip
    return y.reshape(tokens, g.intermediate)


class _MambaCore(torch.autograd.Function):
    """vLLM's prefill + decode kernels forward. The backward recomputes the layer in fp32 and differentiates that: the
    whole packed row at once with mamba-ssm's kernels, or one sequence at a time in torch ops without them."""

    @staticmethod
    def forward(ctx, xbc, dt, conv_weight, conv_bias, A_log, D, dt_bias, g, lay):
        ctx.save_for_backward(xbc, dt, conv_weight, conv_bias, A_log, D, dt_bias)
        ctx.g, ctx.lay = g, lay
        return _mamba_core_kernel(xbc, dt, conv_weight, conv_bias, A_log, D, dt_bias, g, lay)

    @staticmethod
    def backward(ctx, grad_out):
        tensors, g, lay = ctx.saved_tensors, ctx.g, ctx.lay
        kernels = _packed_mamba_kernels() if grad_out.is_cuda else None
        if kernels is None:
            return (*_mamba_core_backward_per_sequence(tensors, grad_out, g, lay), None, None)
        with torch.enable_grad():
            leaves = [t.detach().requires_grad_(True) if t is not None else None for t in tensors]
            y = _mamba_core_packed(kernels, *leaves, g, lay.seq_cu)
            grads = iter(torch.autograd.grad(y, [t for t in leaves if t is not None], grad_out.to(y.dtype)))
        return (*(next(grads).to(t.dtype) if t is not None else None for t in tensors), None, None)


def _mamba_core_backward_per_sequence(tensors, grad_out, g: _Geometry, lay: MambaLayout) -> tuple:
    xbc, dt, conv_weight, conv_bias, A_log, D, dt_bias = tensors
    params: list[Any] = [t.detach().requires_grad_(True) if t is not None else None
                         for t in (conv_weight, conv_bias, A_log, D, dt_bias)]  # fmt: skip
    grads: list[Any] = [torch.zeros_like(t, dtype=torch.float32) if t is not None else None for t in params]
    grad_xbc, grad_dt = torch.zeros_like(xbc), torch.zeros_like(dt)
    weight, bias, a_log, skip, dt_b = params
    bounds = lay.seq_cu.tolist()
    for start, end in zip(bounds[:-1], bounds[1:]):
        with torch.enable_grad():
            x_s = xbc[start:end].detach().requires_grad_(True)
            dt_s = dt[start:end].detach().requires_grad_(True)
            prev = lay.prev_index[start:end] - start
            prev = torch.where(prev >= 0, prev, torch.full_like(prev, -1))
            y = _mamba_core_reference(x_s, dt_s, weight, bias, a_log, skip, dt_b, g, prev)
            inputs = [x_s, dt_s] + [t for t in params if t is not None]
            outs = torch.autograd.grad(y, inputs, grad_out[start:end].float())
        grad_xbc[start:end] = outs[0].to(xbc.dtype)
        grad_dt[start:end] = outs[1].to(dt.dtype)
        it = iter(outs[2:])
        for i, t in enumerate(params):
            if t is not None:
                grads[i] += next(it).float()
    cast = [g_.to(t.dtype) if t is not None else None for g_, t in zip(grads, params)]
    return (grad_xbc, grad_dt, *cast)


def _gated_norm_kernel(y: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, groups: int, eps: float):
    """vLLM's ``Mixer2RMSNormGated.forward_native`` (taken for ``n_groups > 1``) under batch invariance."""
    x = y * F.silu(gate.to(torch.float32))
    grouped = x.reshape(*x.shape[:-1], groups, x.shape[-1] // groups)
    grouped = grouped * torch.rsqrt(ops.mean_last_dim_kernel(grouped.pow(2)) + eps)
    return weight * grouped.reshape(x.shape).to(y.dtype)


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, gate, weight, groups, eps):
        ctx.save_for_backward(y, gate, weight)
        ctx.groups, ctx.eps = groups, eps
        return _gated_norm_kernel(y, gate, weight, groups, eps)

    @staticmethod
    def backward(ctx, grad_out):
        y, gate, weight = ctx.saved_tensors
        with torch.enable_grad():
            inputs = [t.detach().requires_grad_(True) for t in (y, gate, weight)]
            x = inputs[0].float() * F.silu(inputs[1].float())
            grouped = x.reshape(*x.shape[:-1], ctx.groups, -1)
            grouped = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + ctx.eps)
            out = inputs[2].float() * grouped.reshape(x.shape)
            grads = torch.autograd.grad(out, inputs, grad_out.float())
        return grads[0].to(y.dtype), grads[1].to(gate.dtype), grads[2].to(weight.dtype), None, None


def _mamba(mixer: Any, x: torch.Tensor, ctx: _ForwardContext) -> torch.Tensor:
    g = ctx.geometry
    projected = ops.linear(x, mixer.in_proj.weight)
    # vLLM's in_proj is five output slices (z, x, B, C, dt), each with the adapter's A and its rows of B.
    groups_state = g.n_groups * g.state_size
    slices = (g.intermediate, g.intermediate, groups_state, groups_state, g.mamba_heads)
    projected = lora.add_lora(projected, x, ((mixer.in_proj, slices),))
    gate, xbc, dt = projected.split((g.intermediate, g.conv_dim, g.mamba_heads), dim=-1)
    y = _MambaCore.apply(xbc, dt, mixer.conv1d.weight, mixer.conv1d.bias, mixer.A_log, mixer.D, mixer.dt_bias, g,
                         ctx.mamba)  # fmt: skip
    return ops.linear(_GatedNorm.apply(y, gate, mixer.norm.weight, g.n_groups, g.eps), mixer.out_proj.weight)


def _relu2_mlp(mlp: Any, x: torch.Tensor) -> torch.Tensor:
    up = lora.add_lora(ops.linear(x, mlp.up_proj.weight), x, ((mlp.up_proj, (mlp.up_proj.weight.shape[0],)),))
    hidden = ops.relu_squared(up)
    out = ops.linear(hidden, mlp.down_proj.weight)
    return lora.add_lora(out, hidden, ((mlp.down_proj, (mlp.down_proj.weight.shape[0],)),))


def _grouped_topk(x: torch.Tensor, logits: torch.Tensor, bias: torch.Tensor, g: _Geometry):
    """vLLM's sigmoid grouped top-k as its ``GroupedTopKRouter`` calls it for Nemotron-H (the routed scale is applied
    to the experts' output instead); fp32 weights and int32 ids, in the slot order the experts sum them."""
    import vllm.envs as envs
    from vllm.model_executor.layers.fused_moe.router import grouped_topk_router

    kwargs = dict(topk=g.top_k, renormalize=g.norm_topk_prob, num_expert_group=g.n_group, topk_group=g.topk_group,
                  scoring_func="sigmoid", routed_scaling_factor=1.0, e_score_correction_bias=bias)  # fmt: skip
    if envs.VLLM_USE_FUSED_MOE_GROUPED_TOPK and g.n_group <= 32 and g.top_k <= 32:
        return grouped_topk_router.fused_grouped_topk(x, logits, **kwargs)
    return grouped_topk_router.grouped_topk(x, logits, **kwargs)


def _moe(mixer: Any, x: torch.Tensor, ctx: _ForwardContext) -> torch.Tensor:
    g = ctx.geometry
    gate, (experts, factors) = mixer.gate, lora.expert_adapters(mixer.experts)
    bias = gate.e_score_correction_bias.float()
    with torch.no_grad():
        logits = ops._fp32_logits_linear()(x, gate.weight.to(x.dtype))
        weights, ids = _grouped_topk(x, logits, bias, g)
        served = None
        if factors:
            served = lora.expert_lora(factors, "up_proj", experts.up_proj.shape[0], x.dtype, gated=False)
        routed = ops.moe_experts(x, weights, ids, experts.up_proj.to(x.dtype), experts.down_proj.to(x.dtype),
                                 g.top_k, activation="relu2_no_mul", lora=served)  # fmt: skip
        routed = routed * g.routed_scaling_factor
    if torch.is_grad_enabled():
        ids = ids.long()
        scores = torch.sigmoid(F.linear(x.float(), gate.weight.float())).gather(1, ids)
        if g.norm_topk_prob:
            scores = scores / scores.sum(dim=-1, keepdim=True)
        reference = mixer.experts(x, ids, (scores * g.routed_scaling_factor).to(x.dtype))
        routed = routed + (reference - reference.detach())
    return _relu2_mlp(mixer.shared_experts, x) + routed


def _attention(mixer: Any, x: torch.Tensor, ctx: _ForwardContext) -> torch.Tensor:
    g = ctx.geometry
    num_tokens = x.shape[0]
    q_size, kv_size = g.num_heads * g.head_dim, g.num_kv_heads * g.head_dim
    qkv = ops.linear(x, torch.cat((mixer.q_proj.weight, mixer.k_proj.weight, mixer.v_proj.weight), dim=0))
    qkv = lora.add_lora(qkv, x, ((mixer.q_proj, (q_size,)), (mixer.k_proj, (kv_size,)), (mixer.v_proj, (kv_size,))))
    q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
    out = ops.paged_attention(q.reshape(num_tokens, g.num_heads, g.head_dim),
                              k.reshape(num_tokens, g.num_kv_heads, g.head_dim),
                              v.reshape(num_tokens, g.num_kv_heads, g.head_dim), ctx.attention,
                              scale=g.head_dim**-0.5, fa_version=ctx.fa_version)  # fmt: skip
    attn = out.reshape(num_tokens, q_size)
    return lora.add_lora(
        ops.linear(attn, mixer.o_proj.weight), attn, ((mixer.o_proj, (mixer.o_proj.weight.shape[0],)),)
    )


_MIXERS = {"mamba": _mamba, "moe": _moe, "attention": _attention, "mlp": lambda m, x, ctx: _relu2_mlp(m, x)}


@dataclass
class _ForwardContext:
    geometry: _Geometry
    attention: ops.PackedLayout
    mamba: MambaLayout
    fa_version: int


def _blocks(layers: list, indices: range, hidden: torch.Tensor, ctx: _ForwardContext) -> torch.Tensor:
    for index in indices:
        block = layers[index]
        x = ops.rms_norm(hidden, block.norm.weight, ctx.geometry.eps, fused=index > 0)
        hidden = hidden + _MIXERS[ctx.geometry.layer_types[index]](block.mixer, x, ctx)
    return hidden


def aligned_logprobs(model: Any, input_ids: torch.Tensor, position_ids: torch.Tensor, labels: torch.Tensor,
                     trained: torch.Tensor, *, cu_seqlens: torch.Tensor | None, temperature: float) -> torch.Tensor:  # fmt: skip
    """The sampler's logprob of each ``labels`` token, ``[tokens]`` in fp32, differentiable; -100 scores 0. With
    gradients enabled and gradient checkpointing on, blocks are checkpointed in pairs; a recompute reruns the same
    kernels, so it reproduces the forward exactly."""
    backbone = model.model
    g: _Geometry = model._vllm_aligned_geometry
    if position_ids.dim() == 3:
        position_ids = position_ids[0]
    layout = ops.PackedLayout.build(position_ids, block_size=g.kv_block_size, cu_seqlens=cu_seqlens)
    ctx = _ForwardContext(
        geometry=g,
        attention=layout,
        mamba=MambaLayout.build(layout.cu_seqlens, trained, chunk_size=g.chunk_size, conv_width=g.conv_width),
        fa_version=ops.flash_attn_version(g.head_dim),
    )
    hidden = backbone.embeddings(input_ids.reshape(-1))
    layers = list(backbone.layers)
    checkpoint = torch.is_grad_enabled() and getattr(backbone, "gradient_checkpointing", True)
    for start in range(0, len(layers), _LAYERS_PER_CHECKPOINT):
        indices = range(start, min(start + _LAYERS_PER_CHECKPOINT, len(layers)))
        if checkpoint:
            hidden = torch.utils.checkpoint.checkpoint(_blocks, layers, indices, hidden, ctx, use_reentrant=False)
        else:
            hidden = _blocks(layers, indices, hidden, ctx)
    hidden = ops.rms_norm(hidden, backbone.norm_f.weight, g.eps, fused=True)
    return ops.lm_head_logprobs(hidden, model.lm_head.weight, labels.reshape(-1), temperature=temperature,
                                token_chunk_size=model._vllm_aligned_token_chunk_size,
                                fp32=model._vllm_aligned_lm_head_fp32)  # fmt: skip


def _causal_lm_forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None,
                       use_cache=None, logits_to_keep: int | torch.Tensor = 0, temperature=None, action_masks=None,
                       dss_compute_logprobs: bool = False, group_token_ids=None, **kwargs):  # fmt: skip
    from arctic_platform.model.implementations.vllm_aligned.qwen3 import _scalar_temperature

    loss_mask = kwargs.pop(LOSS_MASK_KWARG, None)
    if not dss_compute_logprobs:
        return self._vllm_aligned_stock_forward(input_ids=input_ids, attention_mask=attention_mask,
                                                position_ids=position_ids, inputs_embeds=inputs_embeds, labels=labels,
                                                use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs)  # fmt: skip
    if inputs_embeds is not None or action_masks is not None or group_token_ids is not None:
        raise ValueError(
            "the vLLM-aligned Nemotron-H logprobs take input_ids, without action_masks or group_token_ids"
        )
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        raise ValueError("the vLLM-aligned Nemotron-H logprobs score every position; logits_to_keep is not supported")
    if labels is None or input_ids is None:
        raise ValueError("dss_compute_logprobs requires input_ids and labels")
    if position_ids is None:
        position_ids = torch.arange(input_ids.shape[-1], device=input_ids.device).expand_as(input_ids)
    trained = loss_mask if loss_mask is not None else labels != -100
    logprobs = aligned_logprobs(self, input_ids, position_ids, labels.to(input_ids.device),
                                trained.to(input_ids.device), cu_seqlens=kwargs.get("cu_seq_lens_q"),
                                temperature=_scalar_temperature(temperature))  # fmt: skip
    return {"logprobs": logprobs.view(input_ids.shape)}


def apply_vllm_aligned_nemotron_h(model: Any, *, token_chunk_size: int, kv_block_size: int | None = None,
                                  lm_head_fp32: bool = False, tensor_parallel: int = 1) -> None:  # fmt: skip
    """Make a transformers ``NemotronHForCausalLM``'s ``dss_compute_logprobs`` forward compute vLLM's logprobs at
    TP 1; see the module docstring. ``kv_block_size`` defaults to :func:`hybrid_kv_block_size`."""
    from arctic_platform.model.implementations.vllm_aligned.qwen3 import _text_config

    config = _text_config(model)
    check_supported_config(config)
    if tensor_parallel != 1:
        raise ValueError("the vLLM-aligned Nemotron-H forward covers a sampler at tensor parallelism 1")
    if getattr(model, "model", None) is None or getattr(model, "lm_head", None) is None:
        raise ValueError("the vLLM-aligned forward needs a causal LM with .model and .lm_head")
    if token_chunk_size < 1:
        raise ValueError("token_chunk_size must be positive")
    ops.require_batch_invariant_env()
    _pin_mamba_kernels()
    block_size = hybrid_kv_block_size(config) if kv_block_size is None else int(kv_block_size)
    model._vllm_aligned_geometry = _Geometry.from_config(config, block_size)
    model._vllm_aligned_token_chunk_size = int(token_chunk_size)
    model._vllm_aligned_lm_head_fp32 = bool(lm_head_fp32)
    model._vllm_aligned_stock_forward = model.forward
    model._vllm_aligned_takes_loss_mask = True
    model.forward = types.MethodType(_causal_lm_forward, model)
    model._vllm_aligned = True
