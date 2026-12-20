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

"""The platform's attention core, which contract attention blocks inherit instead of writing their own."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from arctic_platform.model_plugin.interfaces import SequenceMixingModule
from arctic_platform.model_plugin.parallel import FULL_SHARD
from arctic_platform.model_plugin.parallel import HeadShard

_FLASH_VARLEN_FUNC: Callable[..., Any] | None = None
_FLASH_PROBED = False


def _get_flash_varlen_func() -> Callable[..., Any] | None:
    """Lazily locate FlashAttention-3 or FlashAttention-2 varlen kernel if installed."""
    global _FLASH_VARLEN_FUNC, _FLASH_PROBED
    if _FLASH_PROBED:
        return _FLASH_VARLEN_FUNC
    _FLASH_PROBED = True
    for module_name in ("flash_attn_interface", "flash_attn"):
        try:
            module = __import__(module_name, fromlist=["flash_attn_varlen_func"])
            fn = getattr(module, "flash_attn_varlen_func", None)
            if callable(fn):
                _FLASH_VARLEN_FUNC = fn
                break
        except Exception:
            continue
    return _FLASH_VARLEN_FUNC


def segment_of(cu_seqlens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """The packed-row index of each global token position."""
    return torch.bucketize(positions, cu_seqlens[1:].to(device=positions.device, dtype=positions.dtype), right=True)


def segment_ids(cu_seqlens: torch.Tensor, length: int) -> torch.Tensor:
    """The packed-row index of each of the first ``length`` tokens."""
    return segment_of(cu_seqlens, torch.arange(length, device=cu_seqlens.device))


def _flash_varlen_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    fn = _get_flash_varlen_func()
    assert fn is not None
    cu = cu_seqlens.to(device=q.device, dtype=torch.int32).contiguous()
    max_seqlen = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else 0
    kwargs: dict[str, Any] = {"causal": True, "softmax_scale": scale}
    if sliding_window is not None:
        kwargs["window_size"] = (sliding_window - 1, 0)
    out = fn(q[0].contiguous(), k[0].contiguous(), v[0].contiguous(), cu, cu, max_seqlen, max_seqlen, **kwargs)
    if isinstance(out, tuple):
        out = out[0]
    return out.unsqueeze(0)


def _use_flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if os.environ.get("AP_PLUGIN_EAGER_ATTENTION", "0") == "1":
        return False
    if not (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.dtype == k.dtype == v.dtype):
        return False
    if q.shape[0] != 1 or q.shape[1] == 0 or q.shape[-1] > 256:
        return False
    return _get_flash_varlen_func() is not None


def varlen_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Causal attention within each packed row. ``q`` is ``[1, T, H, D]``; ``k``/``v`` are ``[1, T, Hkv, D]``.

    With ``sliding_window`` a token attends to itself and the ``sliding_window - 1`` tokens before it.
    On CUDA with BF16/FP16 and FlashAttention-3/2 installed, dispatches to the O(T)-memory varlen kernel;
    otherwise runs the exact SDPA reference.
    """
    length, heads, kv_heads = q.shape[1], q.shape[2], k.shape[2]
    if heads % kv_heads != 0:
        raise ValueError(f"{heads} query heads are not a multiple of {kv_heads} key/value heads")
    if _use_flash_attention(q, k, v):
        return _flash_varlen_causal_attention(q, k, v, cu_seqlens, scale=scale, sliding_window=sliding_window)
    k = k.repeat_interleave(heads // kv_heads, dim=2)
    v = v.repeat_interleave(heads // kv_heads, dim=2)
    rows = segment_ids(cu_seqlens, length)
    causal = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    if sliding_window is not None:
        causal = causal.triu(-(sliding_window - 1))
    mask = causal & (rows[:, None] == rows[None, :])
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=scale
    )
    return out.transpose(1, 2)


class AttentionModule(nn.Module, SequenceMixingModule):
    """Base class for a model's attention block.

    A subclass sets ``ap_layer_type``, ``num_heads``, ``num_kv_heads``, ``head_dim`` and optionally
    ``sliding_window``, computes q/k/v (including any positional encoding) from its local tokens, and calls
    ``self.mix(q, k, v, cu_seqlens=cu_seqlens)``. It must not override :meth:`mix`: the platform owns that core,
    swaps in its fused FlashAttention varlen kernels on GPU, and makes it sequence-parallel (including KV-head
    replication when ``sp_size > num_kv_heads``).
    """

    ap_layer_type: str
    num_heads: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int | None = None

    def mix(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        shard: HeadShard = FULL_SHARD,
    ) -> torch.Tensor:
        return varlen_causal_attention(
            q, k, v, cu_seqlens, scale=self.head_dim**-0.5, sliding_window=self.sliding_window
        )
