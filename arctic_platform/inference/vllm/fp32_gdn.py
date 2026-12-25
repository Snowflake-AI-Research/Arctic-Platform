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

"""FP32 GatedDeltaNet: let vLLM run a Qwen3.5-family hybrid model with ``dtype="float32"`` end to end.

A diagnostic switch, off by default: it measures how much of a sampler/trainer logprob mismatch is the sampler's
bf16 rounding. Two ops on the CUDA path of the Qwen3.5 hybrid decoder refuse fp32 inputs:

* the GatedDeltaNet chunked prefill. vLLM's Triton/FLA ``chunk_gated_delta_rule`` asserts its inputs are not fp32,
  and vLLM has no pure-torch prefill backend. With the switch on, fp32 (or fp64) inputs run
  ``torch_chunk_gated_delta_rule`` below instead, with the same signature, the state layout vLLM caches
  (``[N, H, V, K]``) and the prefix-cache checkpoints the Triton kernel stores; other dtypes go to the FLA kernel
  unchanged.
* the Gemma RMSNorm of the CUDA Qwen3.5 model (``vllm.models.qwen3_5.nvidia``), whose FlashInfer kernels and Triton
  fallback take bf16/fp16 only. With the switch on, fp32 inputs run the same norm in torch, in place as FlashInfer's
  fused add-norm does.

The fp32 prefill runs in the Triton/FLA backend's slot: with the switch on, an fp32 model whose GDN prefill backend
resolves to anything else is refused by name (set ``gdn_prefill_backend="triton"``). Every other op on the path
takes fp32 as is. So that no matmul silently runs TF32, the same check refuses an fp32 model unless
``attention_backend="TRITON_ATTN"`` is set (FlashAttention and FlashInfer refuse fp32), ``TRITON_F32_DEFAULT=ieee``
(the Triton attention ``tl.dot`` otherwise runs TF32) and ``VLLM_FLOAT32_MATMUL_PRECISION`` is ``highest``.
The chunked scan runs one sequence at a time (no padding to the batch's longest), but its peak memory still scales
with the longest sequence in a prefill step, about a dozen fp32 ``[H, L, D]`` tensors, and vLLM's profile run does
not reserve it: cap ``max_num_batched_tokens`` (e.g. 8192) and leave GPU memory headroom.

Enable with the env var ``ARCTIC_FP32_GDN=1``, set before the model is constructed (for a sampling job,
``extra_env``). The kernel imports no vLLM module, so it can be checked on CPU.

The chunked algorithm follows ``torch_chunk_gated_delta_rule`` in Transformers' Qwen3.5 modeling (Apache-2.0,
Copyright 2025 The Qwen Team and The HuggingFace Inc. team), extended to vLLM's variable-length batches, grouped
value heads, ``[V, K]`` state layout and checkpoints, and kept in the input dtype when it is wider than fp32.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import torch

from arctic_platform.inference.patching import ArcticPatch

logger = logging.getLogger(__name__)

# vLLM's FLA chunk size: prefix-cache checkpoints sit on multiples of it.
CHUNK_SIZE = 64
_L2NORM_EPS = 1e-6
_WIDE_DTYPES = (torch.float32, torch.float64)


def fp32_gdn_enabled() -> bool:
    return os.getenv("ARCTIC_FP32_GDN", "0") == "1"


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    # FLA's l2norm_fwd: x / sqrt(sum(x^2) + eps), in fp32 or wider.
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + _L2NORM_EPS)


def _check_inputs(q, k, v, beta, initial_state, cu_seqlens, checkpoint_state, checkpoint_offsets) -> int:
    """FLA ``chunk_gated_delta_rule``'s argument checks, without its fp32 refusal; returns the sequence count."""
    if not q.dtype == k.dtype == v.dtype:
        raise ValueError(f"q, k and v must share a dtype, got {q.dtype}, {k.dtype} and {v.dtype}")
    if beta.dim() != 3:
        raise ValueError("beta must be of shape [B, T, H].")
    if k.shape[-2] == 0 or v.shape[-2] % k.shape[-2]:
        raise ValueError(f"the value heads ({v.shape[-2]}) must be a multiple of the key heads ({k.shape[-2]})")
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`.")
    num_seqs = q.shape[0] if cu_seqlens is None else len(cu_seqlens) - 1
    if cu_seqlens is not None and initial_state is not None and initial_state.shape[0] != num_seqs:
        raise ValueError(
            f"The number of initial states is expected to be equal to the number of input sequences, "
            f"i.e., {num_seqs} rather than {initial_state.shape[0]}."
        )
    if (checkpoint_state is None) != (checkpoint_offsets is None):
        raise ValueError("checkpoint_state and checkpoint_offsets go together")
    if checkpoint_state is not None:
        if checkpoint_state.shape != (num_seqs, *v.shape[-2:], k.shape[-1]):
            raise ValueError(
                f"checkpoint_state must be an [N, H, V, K] buffer for {num_seqs} sequences, got shape "
                f"{tuple(checkpoint_state.shape)}"
            )
        if checkpoint_offsets.shape != (num_seqs,):
            raise ValueError(f"checkpoint_offsets must have shape [{num_seqs}], got {tuple(checkpoint_offsets.shape)}")
    return num_seqs


@torch.no_grad()
def torch_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    core_attn_out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-torch ``chunk_gated_delta_rule`` with vLLM's FLA signature and semantics, in fp32 or wider.

    q, k: ``[B, T, Hg, K]``; v: ``[B, T, H, V]`` with ``H % Hg == 0`` (value head ``h`` reads key head
    ``h // (H // Hg)``); g (log-space decay) and beta: ``[B, T, H]``. With ``cu_seqlens`` (``[N + 1]``), ``B == 1``
    and the rows are N packed sequences. ``initial_state`` and the final state are ``[N, H, V, K]``; the final state
    is in the compute dtype (fp32 for fp32 inputs, as FLA's). ``checkpoint_state[n]`` receives sequence n's state after
    ``checkpoint_offsets[n]`` tokens when that offset is a positive multiple of 64 below the sequence length; other
    rows are left as they are. ``chunk_indices``/``chunk_offsets`` are the Triton kernels' launch metadata and are not
    needed here. With ``core_attn_out``, the output is written into its first elements and a view of it returned.
    """
    del chunk_indices, chunk_offsets  # Triton launch metadata; the torch kernel derives its chunks itself.
    num_seqs = _check_inputs(q, k, v, beta, initial_state, cu_seqlens, checkpoint_state, checkpoint_offsets)
    batch, total, _, k_dim = k.shape
    num_v_heads, v_dim = v.shape[-2:]
    dtype = torch.promote_types(q.dtype, torch.float32)
    device = q.device
    if scale is None:
        scale = k_dim**-0.5

    if cu_seqlens is None:
        spans = [(b, 0, total) for b in range(batch)]
    else:
        bounds = cu_seqlens.tolist()
        spans = [(0, bounds[n], bounds[n + 1]) for n in range(num_seqs)]
    offsets = checkpoint_offsets.tolist() if checkpoint_state is not None else [None] * num_seqs

    if core_attn_out is not None:
        numel = v.numel()
        if core_attn_out.numel() < numel:
            raise ValueError(f"core_attn_out too small: {core_attn_out.numel()} < {numel}")
        o = core_attn_out.view(-1)[:numel].view(v.shape)
    else:
        o = torch.empty(v.shape, dtype=q.dtype, device=device)
    final_state = (
        torch.empty(num_seqs, num_v_heads, v_dim, k_dim, dtype=dtype, device=device) if output_final_state else None
    )

    # One sequence at a time, so the batch is never padded to its longest sequence. Peak memory still scales with the
    # longest sequence here, and vLLM's profile run does not reserve it (see the module docstring).
    for n, (b, start, end) in enumerate(spans):
        h0 = None if initial_state is None else initial_state[n]
        checkpoint = None if checkpoint_state is None else checkpoint_state[n]
        out_n, state = _chunked_scan(
            q[b, start:end], k[b, start:end], v[b, start:end], g[b, start:end], beta[b, start:end],
            scale, h0, use_qk_l2norm_in_kernel, dtype, checkpoint, offsets[n],
        )
        o[b, start:end] = out_n
        if final_state is not None:
            final_state[n] = state.transpose(-1, -2)
    return o, final_state


def _chunked_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    use_qk_l2norm: bool,
    dtype: torch.dtype,
    checkpoint_state: torch.Tensor | None,
    checkpoint_offset: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The chunked gated delta rule over one sequence.

    q, k: ``[L, Hg, K]``; v: ``[L, H, V]``; g, beta: ``[L, H]``; initial_state: ``[H, V, K]`` or None. Returns the
    output ``[L, H, V]`` and the final state ``[H, K, V]``, both in *dtype*. ``checkpoint_state`` (``[H, V, K]``)
    receives the state after ``checkpoint_offset`` tokens when that offset is a positive multiple of 64 below L.
    """
    length = q.shape[0]
    num_k_heads, k_dim = k.shape[-2:]
    num_v_heads, v_dim = v.shape[-2:]
    device = q.device

    # The state is [H, K, V] inside the scan (HF's layout) and [H, V, K] at the interface (vLLM's).
    if initial_state is None:
        state = torch.zeros(num_v_heads, k_dim, v_dim, dtype=dtype, device=device)
    else:
        state = initial_state.to(dtype).transpose(-1, -2).clone()
    if length == 0:
        return torch.empty(0, num_v_heads, v_dim, dtype=dtype, device=device), state

    num_chunks = -(-length // CHUNK_SIZE)
    padded = num_chunks * CHUNK_SIZE

    # Pad to a whole number of chunks. A padded step has k = v = 0, beta = 0 and g = 0, so it leaves the state
    # unchanged; its outputs are dropped.
    def pad(x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros((padded, *x.shape[1:]), dtype=dtype)
        out[:length] = x
        return out

    query, key, value, decay, beta_ = (pad(x) for x in (q, k, v, g, beta))
    if use_qk_l2norm:
        query, key = _l2norm(query), _l2norm(key)
    if num_v_heads != num_k_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=1)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=1)
    # [H, L, D] and [H, L]
    query, key, value = (x.transpose(0, 1).contiguous() for x in (query, key, value))
    decay, beta_ = (x.transpose(0, 1).contiguous() for x in (decay, beta_))
    query = query * scale

    v_beta = value * beta_.unsqueeze(-1)
    k_beta = key * beta_.unsqueeze(-1)
    query, key, k_beta, v_beta = (
        x.reshape(num_v_heads, num_chunks, CHUNK_SIZE, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    )
    cum_decay = decay.reshape(num_v_heads, num_chunks, CHUNK_SIZE).cumsum(dim=-1)

    strictly_upper = torch.ones(CHUNK_SIZE, CHUNK_SIZE, dtype=torch.bool, device=device).triu(1)
    pairwise_decay = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(strictly_upper, float("-inf"))
    pairwise_decay = pairwise_decay.exp()
    # The WY/UT transform: solve (I + strictly_lower(beta K K^T * decay)) X = (V beta | K beta decay).
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # The state after o tokens is the one entering chunk o // 64, stored only strictly inside the sequence.
    checkpoint_chunk = -1
    if checkpoint_state is not None and 0 < checkpoint_offset < length and checkpoint_offset % CHUNK_SIZE == 0:
        checkpoint_chunk = checkpoint_offset // CHUNK_SIZE

    out = torch.empty(num_v_heads, num_chunks, CHUNK_SIZE, v_dim, dtype=dtype, device=device)
    for i in range(num_chunks):
        if i == checkpoint_chunk:
            checkpoint_state.copy_(state.transpose(-1, -2))
        v_new = new_values[:, i] - k_cumdecay[:, i] @ state
        out[:, i] = query[:, i] @ state + intra_chunk_attn[:, i] @ v_new
        state = state * chunk_decay[:, i] + key[:, i].transpose(-1, -2) @ v_new

    return out.reshape(num_v_heads, padded, v_dim)[:, :length].transpose(0, 1), state


def _routes_to_torch(q: torch.Tensor) -> bool:
    return q.dtype in _WIDE_DTYPES


def fp32_chunk_gated_delta_rule(original: Callable[..., Any]) -> Callable[..., Any]:
    """*original* (FLA's kernel) for bf16/fp16 inputs; the torch kernel for fp32/fp64 ones, which FLA refuses."""

    def chunk_gated_delta_rule(q, k, v, g, beta, *args, **kwargs):
        if _routes_to_torch(q):
            return torch_chunk_gated_delta_rule(q, k, v, g, beta, *args, **kwargs)
        return original(q, k, v, g, beta, *args, **kwargs)

    chunk_gated_delta_rule._arctic_fp32_gdn_original = original
    return chunk_gated_delta_rule


def _backend_name(backend: Any) -> str | None:
    # An AttentionBackendEnum member, or None for automatic selection.
    return None if backend is None else str(getattr(backend, "name", backend))


def check_fp32_precision_settings(vllm_config: Any) -> None:
    """Refuse, by name, the settings under which an fp32 model would silently run TF32 matmuls.

    * ``TRITON_F32_DEFAULT`` must be ``ieee``: the Triton attention kernel's ``tl.dot`` has no ``input_precision``
      and otherwise runs TF32.
    * the attention backend must be ``TRITON_ATTN``, set explicitly: the backends listed before it refuse fp32, and
      automatic selection happens per layer after this point, so it cannot be confirmed here.
    * ``VLLM_FLOAT32_MATMUL_PRECISION`` must be ``highest`` (its default): the worker passes it to
      ``torch.set_float32_matmul_precision``, and anything lower runs fp32 linears in TF32.
    """
    triton_f32 = os.environ.get("TRITON_F32_DEFAULT")
    if triton_f32 != "ieee":
        raise ValueError(
            f"ARCTIC_FP32_GDN with an fp32 model needs TRITON_F32_DEFAULT=ieee (got {triton_f32!r}); otherwise the "
            f"Triton attention kernel's dot products run in TF32"
        )
    attention_config = getattr(vllm_config, "attention_config", None)
    backends = {"attention_backend": _backend_name(getattr(attention_config, "backend", None))}
    for kind, backend in (getattr(attention_config, "backend_per_kind", None) or {}).items():
        backends[f"attention_config.backend_per_kind[{kind!r}]"] = _backend_name(backend)
    for setting, backend in backends.items():
        if backend != "TRITON_ATTN":
            raise ValueError(
                f"ARCTIC_FP32_GDN with an fp32 model needs {setting}='TRITON_ATTN' set explicitly (got "
                f"{backend!r}); it is the attention backend that runs fp32"
            )
    matmul_precision = os.environ.get("VLLM_FLOAT32_MATMUL_PRECISION", "highest")
    if matmul_precision.lower() != "highest":
        raise ValueError(
            f"ARCTIC_FP32_GDN with an fp32 model needs VLLM_FLOAT32_MATMUL_PRECISION=highest (got "
            f"{matmul_precision!r}); a lower precision runs fp32 matmuls in TF32"
        )


def fp32_gdn_prefill_backend(original: Callable[..., Any]) -> Callable[..., Any]:
    """*original* (vLLM's ``_resolve_gdn_prefill_backend``), refusing an fp32 model off the Triton/FLA slot or with
    a setting that would run its matmuls in TF32."""

    def resolve_gdn_prefill_backend(vllm_config):
        requested, active = original(vllm_config)
        dtype = getattr(getattr(vllm_config, "model_config", None), "dtype", None)
        if dtype in _WIDE_DTYPES:
            if active != "triton":
                raise ValueError(
                    f"ARCTIC_FP32_GDN runs the fp32 GDN prefill in the Triton/FLA backend's place, but the GDN "
                    f"prefill backend resolved to {active!r} (requested {requested!r}); set gdn_prefill_backend='triton'"
                )
            check_fp32_precision_settings(vllm_config)
        return requested, active

    resolve_gdn_prefill_backend._arctic_fp32_gdn_original = original
    return resolve_gdn_prefill_backend


def gemma_rms_norm_fp32(
    x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Gemma RMSNorm ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` in torch, with FlashInfer's in-place contract.

    Without *residual* it returns a new tensor. With one, ``residual += x`` and ``x`` is overwritten with the norm
    of the sum, as ``gemma_fused_add_rmsnorm`` does; it returns ``(x, residual)``.
    """
    w = 1.0 + weight.to(torch.float32)
    if residual is None:
        h = x.to(torch.float32)
        return (h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w).to(x.dtype)
    residual.add_(x)
    h = residual.to(torch.float32)
    x.copy_(h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w)
    return x, residual


def _gdn_module_patch(gdn_module):
    class QwenGDNFp32Patch(ArcticPatch[gdn_module]):
        fla_chunk_gated_delta_rule = fp32_chunk_gated_delta_rule(gdn_module.fla_chunk_gated_delta_rule)
        _resolve_gdn_prefill_backend = fp32_gdn_prefill_backend(gdn_module._resolve_gdn_prefill_backend)

    return QwenGDNFp32Patch


def _rms_norm_patch(norm_cls):
    class Qwen35RMSNormFp32Patch(ArcticPatch[norm_cls]):
        _orig_forward = norm_cls.forward

        def forward(self, x, residual=None):
            if x.dtype != torch.float32:
                return self._orig_forward(x, residual)
            return gemma_rms_norm_fp32(x, residual, self.weight, self.variance_epsilon)

    return Qwen35RMSNormFp32Patch


_PATCHED = False


def ensure_fp32_gdn_patch() -> None:
    """Install the patches when ``ARCTIC_FP32_GDN=1``; without it vLLM's functions stay as they are."""
    global _PATCHED
    if _PATCHED or not fp32_gdn_enabled():
        return
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.platforms import current_platform

    _gdn_module_patch(qwen_gdn_linear_attn).apply_patch()
    if current_platform.is_cuda():
        # The CUDA Qwen3.5 model's own norm; other platforms run vLLM's GemmaRMSNorm, which takes fp32.
        from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

        _rms_norm_patch(Qwen3_5RMSNorm).apply_patch()
    logger.warning(
        "ARCTIC_FP32_GDN: fp32 GDN prefill runs a pure-torch chunked kernel and the Qwen3.5 Gemma RMSNorm runs in "
        "torch for fp32 inputs (a diagnostic mode, slower than the bf16 kernels)"
    )
    _PATCHED = True
