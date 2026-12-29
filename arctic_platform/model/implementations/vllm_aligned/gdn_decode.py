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
"""The trainer's GatedDeltaNet decode replay: vLLM's ``fused_sigmoid_gating_delta_rule_update`` bit for bit, faster.

vLLM's kernel walks a sequence's tokens in order, one program per (sequence, value head, block of value rows). Each
token's step first takes the l2norm of its q and k, a reduction over all of the program's threads that goes through
shared memory and barriers, then updates the state, whose row reductions stay within a warp. Only the state update
depends on the previous token. Here a parallel kernel computes each token's two l2norm factors, with the same
reduction (a 128-element program of four warps, as in vLLM's kernel), and its gating; the sequential loop then runs
only the state update, with the next token's inputs loaded a step ahead.

Every value is computed by the same operations in the same order as in vLLM's kernel, so the outputs and final
states are vLLM's bits for any value-block size and warp count; those only change the speed. :func:`decode_replay`
also checks that against vLLM's kernel on its first call and keeps vLLM's kernel if the two ever differ.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# None until the first call compares this kernel with vLLM's; then whether they agreed.
_agrees_with_vllm: bool | None = None


@triton.jit
def _l2norm_factor_kernel(q, k, q_factor, k_factor, K: tl.constexpr, BK: tl.constexpr):
    # One (token, key head) per program, launched with four warps: vLLM's kernel reduces q and k over the same
    # 128-element, four-warp layout, so the reduction tree and the factor are the same.
    i = tl.program_id(0).to(tl.int64)
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    b_q = tl.load(q + i * K + o_k, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(k + i * K + o_k, mask=mask_k, other=0).to(tl.float32)
    tl.store(q_factor + i, tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
    tl.store(k_factor + i, tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))


@triton.jit
def _gating_kernel(
    A_log, a, b, dt_bias, softplus_beta, threshold, decay, beta, total, HV: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    head = offs % HV
    x = tl.load(a + offs, mask=mask, other=0).to(tl.float32) + tl.load(dt_bias + head, mask=mask, other=0).to(
        tl.float32
    )
    softplus_x = tl.where(
        softplus_beta * x <= threshold, (1 / softplus_beta) * tl.log(1 + tl.exp(softplus_beta * x)), x
    )
    b_g = -tl.exp(tl.load(A_log + head, mask=mask, other=0).to(tl.float32)) * softplus_x
    tl.store(decay + offs, tl.exp(b_g), mask=mask)
    tl.store(beta + offs, tl.sigmoid(tl.load(b + offs, mask=mask, other=0).to(tl.float32)), mask=mask)


@triton.jit
def _recurrent_kernel(
    q,
    k,
    v,
    q_factor,
    k_factor,
    decay,
    beta,
    o,
    state,
    stride_state,
    cu_seqlens,
    slots,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return
    slot = tl.load(slots + i_n).to(tl.int64)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_qf = q_factor + bos * H + i_h
    p_kf = k_factor + bos * H + i_h
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_decay = decay + bos * HV + i_hv
    p_beta = beta + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v
    p_h = state + slot * stride_state + i_hv * V * K + o_v[:, None] * K + o_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    b_h += tl.load(p_h, mask=mask_h, other=0).to(tl.float32)

    b_q = tl.load(p_q, mask=mask_k, other=0)
    b_k = tl.load(p_k, mask=mask_k, other=0)
    b_qf = tl.load(p_qf)
    b_kf = tl.load(p_kf)
    b_v = tl.load(p_v, mask=mask_v, other=0)
    b_decay = tl.load(p_decay)
    b_beta = tl.load(p_beta)
    for i_t in range(0, T):
        has_next = i_t + 1 < T
        n_q = tl.load(p_q + H * K, mask=mask_k & has_next, other=0)
        n_k = tl.load(p_k + H * K, mask=mask_k & has_next, other=0)
        n_qf = tl.load(p_qf + H, mask=has_next, other=0)
        n_kf = tl.load(p_kf + H, mask=has_next, other=0)
        n_v = tl.load(p_v + HV * V, mask=mask_v & has_next, other=0)
        n_decay = tl.load(p_decay + HV, mask=has_next, other=0)
        n_beta = tl.load(p_beta + HV, mask=has_next, other=0)

        f_q = b_q.to(tl.float32) * b_qf
        f_k = b_k.to(tl.float32) * b_kf
        f_q = f_q * scale
        f_v = b_v.to(tl.float32)
        b_h *= b_decay
        f_v -= tl.sum(b_h * f_k[None, :], 1)
        f_v *= b_beta
        b_h += f_v[:, None] * f_k[None, :]
        b_o = tl.sum(b_h * f_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        b_q, b_k, b_qf, b_kf, b_v, b_decay, b_beta = n_q, n_k, n_qf, n_kf, n_v, n_decay, n_beta
        p_q += H * K
        p_k += H * K
        p_qf += H
        p_kf += H
        p_v += HV * V
        p_o += HV * V
        p_decay += HV
        p_beta += HV

    tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=mask_h)


def supports(q: torch.Tensor, v: torch.Tensor, state: torch.Tensor) -> bool:
    """Whether :func:`decode_replay` takes these inputs: CUDA, a power-of-two key head size and a contiguous slot."""
    head_k_dim = q.shape[-1]
    return (
        q.is_cuda
        and state.dtype == torch.float32
        and state[0].is_contiguous()
        and head_k_dim == triton.next_power_of_2(head_k_dim)
        and v.shape[2] % q.shape[2] == 0
    )


def _replay(A_log, a, b, dt_bias, q, k, v, state, cu_seqlens, slots, scale):
    _, tokens, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    num_runs = cu_seqlens.numel() - 1
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    q_factor = torch.empty((tokens, H), dtype=torch.float32, device=q.device)
    k_factor = torch.empty_like(q_factor)
    _l2norm_factor_kernel[(tokens * H,)](q, k, q_factor, k_factor, K=K, BK=K, num_warps=4)
    decay = torch.empty((tokens, HV), dtype=torch.float32, device=q.device)
    beta = torch.empty_like(decay)
    block = 1024
    _gating_kernel[(triton.cdiv(tokens * HV, block),)](
        A_log, a.contiguous(), b.contiguous(), dt_bias, 1.0, 20.0, decay, beta, tokens * HV, HV=HV, BLOCK=block
    )
    # A few long runs are latency-bound: small value blocks spread them over more SMs. Many runs are
    # throughput-bound: one warp per program over 16 value rows does the least shuffling per token.
    block_v, num_warps = (8, 4) if num_runs * HV <= 64 else (16, 1)
    o = q.new_empty(1, tokens, HV, V)
    _recurrent_kernel[(triton.cdiv(V, block_v), num_runs * HV)](
        q, k, v, q_factor, k_factor, decay, beta, o, state, state.stride(0), cu_seqlens, slots, scale, H=H, HV=HV,
        K=K, V=V, BK=K, BV=block_v, num_warps=num_warps, num_stages=1,
    )  # fmt: skip
    return o


def decode_replay(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    vllm_kernel: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """vLLM's ``fused_sigmoid_gating_delta_rule_update`` with ``use_qk_l2norm_in_kernel=True`` over runs that each
    start from and end in one state slot: run ``i``, tokens ``cu_seqlens[i]:cu_seqlens[i + 1]``, starts from
    ``state[slots[i]]`` and leaves its final state there.

    ``q`` and ``k`` are ``[1, tokens, key heads, head_k_dim]``, ``v`` ``[1, tokens, value heads, head_v_dim]``; returns
    ``[1, tokens, value heads, head_v_dim]`` in ``q``'s dtype. ``vllm_kernel(state)`` runs vLLM's kernel on the same
    runs: the first call compares the two, and every call uses it if they differed.
    """
    global _agrees_with_vllm
    scale = q.shape[-1] ** -0.5
    if _agrees_with_vllm is None:
        expected_state = state.clone()
        expected = vllm_kernel(expected_state)
        out = _replay(A_log, a, b, dt_bias, q, k, v, state, cu_seqlens, slots, scale)
        _agrees_with_vllm = torch.equal(out, expected.view_as(out)) and torch.equal(state, expected_state)
        if not _agrees_with_vllm:
            logger.warning(
                "The GatedDeltaNet decode replay differs from vLLM's fused_sigmoid_gating_delta_rule_update on its "
                "first call; the vLLM-aligned trainer uses vLLM's kernel instead"
            )
            state.copy_(expected_state)
            return expected
        return out
    if not _agrees_with_vllm:
        return vllm_kernel(state)
    return _replay(A_log, a, b, dt_bias, q, k, v, state, cu_seqlens, slots, scale)
