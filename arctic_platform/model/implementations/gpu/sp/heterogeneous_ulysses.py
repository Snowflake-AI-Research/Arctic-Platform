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

"""Ulysses attention that follows per-layer head geometry.

DeepSpeed registers one ``UlyssesSPAttentionHF`` from the text config. Gemma 4
stores a different ``head_dim`` and ``num_key_value_heads`` on each layer
(sliding 256/16, full 512/4 on Gemma 4 31B), so that single shape rejects the
other layers. This subclass refreshes the exchange shapes from the tensors the
layer actually projects.
"""

from __future__ import annotations

import torch
from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPAttentionHF
from torch import Tensor

# FlashAttention 3 rejects head sizes above 256. Gemma 4 full-attention layers
# are 512, so those calls go through compiled flex attention after the Ulysses
# exchange. Sliding layers stay on FlashAttention.
_FLEX_HEAD_DIM_LIMIT = 256
# Forward and backward flex tiles for this head size are 64. A sequence that
# is not a multiple of that tile, including a short GRPO completion, cannot
# use the kernel. The decode kernel has no head-512 template either.
_FLEX_BLOCK_SIZE = 64
# On sm_10x (B200, B300), Triton miscompiles flex attention for a head size
# above 256 when the forward BLOCK_M or the backward BLOCK_N1 or BLOCK_M2 is 64
# or more, and the first training step faults with "misaligned address"
# (triton-lang/triton#10309). torch 2.14 defaults that forward to a 64 x 32
# tile; later torch prunes it to this 32 x 32, two-stage tile and keeps the
# 16-wide backward default (pytorch/pytorch#200725).
#
# Every tile value is pinned, not only the unsafe ones: torch applies
# kernel_options over each candidate it would autotune, so with all six values
# per direction set, TORCHINDUCTOR_MAX_AUTOTUNE (including the exhaustive flex
# search) has only these tiles to choose from.
_SM10X_FLEX_KERNEL_OPTIONS = {
    "fwd_BLOCK_M": 32,
    "fwd_BLOCK_N": 32,
    "fwd_num_stages": 2,
    "fwd_num_warps": 4,
    "bwd_BLOCK_M1": 16,
    "bwd_BLOCK_N1": 16,
    "bwd_BLOCK_M2": 16,
    "bwd_BLOCK_N2": 16,
    "bwd_num_stages": 1,
    "bwd_num_warps": 4,
}
_compiled_flex_attention = None
_flex_block_masks: dict[tuple, object] = {}


def _causal_mask(batch_idx, head_idx, q_idx, kv_idx):
    return q_idx >= kv_idx


def _causal_block_mask(batch: int, seq_len: int, device) -> object:
    """Causal block mask that does not materialize a ``[seq, seq]`` tensor.

    ``create_block_mask`` builds that dense mask first, which is 64 GiB at 256K.
    """
    from torch.nn.attention.flex_attention import BlockMask

    block_size = 128
    while block_size > _FLEX_BLOCK_SIZE and seq_len % block_size:
        block_size //= 2
    if seq_len % block_size:
        raise ValueError(f"sequence length {seq_len} is not divisible by flex block size {block_size}")
    n_blocks = seq_len // block_size
    query_blocks = torch.arange(n_blocks, device=device)
    # Pad the index rows out to n_blocks. The transpose helper treats the last
    # dimension as the KV-block count, so a width-1 row marks every index above 0
    # as out of range.
    kv_num_blocks = torch.ones(batch, 1, n_blocks, dtype=torch.int32, device=device)
    kv_indices = torch.zeros(batch, 1, n_blocks, n_blocks, dtype=torch.int32, device=device)
    kv_indices[:, :, :, 0] = query_blocks.to(dtype=torch.int32)
    full_kv_num_blocks = query_blocks.to(torch.int32).view(1, 1, n_blocks).expand(batch, 1, n_blocks)
    full_kv_indices = (
        torch.arange(n_blocks, device=device, dtype=torch.int32)
        .view(1, 1, 1, n_blocks)
        .expand(batch, 1, n_blocks, n_blocks)
        .contiguous()
    )
    return BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices.contiguous(),
        full_kv_num_blocks.contiguous(),
        full_kv_indices,
        BLOCK_SIZE=block_size,
        mask_mod=_causal_mask,
        seq_lengths=(seq_len, seq_len),
    )


def _flex_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    **kwargs,
) -> tuple[Tensor, None]:
    """Causal flex attention for a head size FlashAttention cannot run.

    ``query`` is ``[batch, heads, seq, dim]``, the layout Ulysses passes to the
    inner attention. The return is ``[batch, seq, heads, dim]``, matching
    FlashAttention.
    """
    global _compiled_flex_attention
    from torch.nn.attention.flex_attention import flex_attention

    dropout = float(kwargs.get("dropout") or 0.0)
    if dropout:
        raise ValueError(
            f"flex attention for head size {int(query.shape[-1])} does not apply attention dropout {dropout}"
        )
    if kwargs.get("sliding_window") is not None:
        raise ValueError(f"flex attention for head size {int(query.shape[-1])} only covers causal full attention")
    batch = int(query.shape[0])
    seq_len = int(query.shape[2])
    kv_len = int(key.shape[2])
    if seq_len != kv_len:
        raise ValueError(f"query seq {seq_len} and key seq {kv_len} differ")
    if seq_len % _FLEX_BLOCK_SIZE:
        return _math_sdpa_forward(query, key, value, **kwargs)
    cache_key = (batch, seq_len, query.device)
    block_mask = _flex_block_masks.get(cache_key)
    if block_mask is None:
        block_mask = _causal_block_mask(batch, seq_len, query.device)
        _flex_block_masks[cache_key] = block_mask
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention)
    output = _compiled_flex_attention(
        query,
        key,
        value,
        block_mask=block_mask,
        scale=kwargs.get("scaling"),
        enable_gqa=int(query.shape[1]) != int(key.shape[1]),
        kernel_options=_flex_kernel_options(query.device),
    )
    return output.transpose(1, 2).contiguous(), None


def _flex_kernel_options(device: torch.device) -> dict:
    # q_len under 128 would otherwise select the decode kernel.
    options: dict[str, str | int] = {"BACKEND": "TRITON"}
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10:
        options.update(_SM10X_FLEX_KERNEL_OPTIONS)
    return options


def _math_sdpa_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    **kwargs,
) -> tuple[Tensor, None]:
    """Causal math SDPA for a sequence the flex tile cannot cover."""
    from torch.nn.attention import SDPBackend
    from torch.nn.attention import sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        output = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=True,
            scale=kwargs.get("scaling"),
            enable_gqa=int(query.shape[1]) != int(key.shape[1]),
        )
    return output.transpose(1, 2).contiguous(), None


class HeterogeneousUlyssesSPAttentionHF(UlyssesSPAttentionHF):
    """Same all-to-all as DeepSpeed Ulysses, with head layout read from each call."""

    def _install_head_dim_dispatch(self) -> None:
        if getattr(self, "_head_dim_dispatch_installed", False):
            return
        flash_attention = self.attn

        def dispatch(module, query, key, value, attention_mask, *args, **kwargs):
            if int(query.shape[-1]) <= _FLEX_HEAD_DIM_LIMIT:
                return flash_attention(module, query, key, value, attention_mask, *args, **kwargs)
            return _flex_attention_forward(query, key, value, **kwargs)

        self.attn = dispatch
        self._head_dim_dispatch_installed = True

    def _apply_layer_geometry(self, query: Tensor, key: Tensor) -> None:
        if query.ndim != 4 or key.ndim != 4:
            raise ValueError(
                "Ulysses expects attention inputs shaped [batch, heads, seq, head_dim]; "
                f"got query {tuple(query.shape)} key {tuple(key.shape)}"
            )
        batch_size, query_heads, seq_len, head_dim = (int(dim) for dim in query.shape)
        kv_heads = int(key.shape[1])
        if (int(key.shape[0]), int(key.shape[2]), int(key.shape[3])) != (
            batch_size,
            seq_len,
            head_dim,
        ):
            raise ValueError(
                f"query {tuple(query.shape)} and key {tuple(key.shape)} must share batch, sequence, and head dim"
            )
        world_size = self.world_size
        if query_heads % world_size != 0:
            raise ValueError(f"Attention head count {query_heads} is not divisible by SP size {world_size}")
        if not (kv_heads % world_size == 0 or world_size % kv_heads == 0):
            raise ValueError(
                f"KV attention head count {kv_heads} is not divisible by SP size {world_size} or vice versa"
            )

        self.batch_size = batch_size
        self.attn_head_count = query_heads
        self.attn_head_size = head_dim
        self.global_kv_head_count = kv_heads
        self.local_q_head_count = query_heads // world_size
        # Match UlyssesSPAttentionHF: world//kv is the replication factor, and a
        # factor of 0 or 1 means the KV heads are scattered instead of repeated.
        self.kv_replication_factor = world_size // kv_heads
        if self.kv_replication_factor > 1:
            self.local_kv_head_count = 1
        else:
            self.local_kv_head_count = kv_heads // world_size
        self.local_seq_length = seq_len
        self.global_seq_length = seq_len * world_size
        self.required_query_shape = torch.Size([seq_len, batch_size, query_heads, head_dim])
        self.required_key_value_shape = torch.Size([seq_len, batch_size, kv_heads, head_dim])
        self.required_context_shape = torch.Size(
            [seq_len * world_size, batch_size, head_dim * query_heads // world_size]
        )

    def forward(
        self,
        module: torch.nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor,
        *args,
        **kwargs,
    ) -> Tensor:
        self._install_head_dim_dispatch()
        if module.training or not self.disable_in_eval:
            if tuple(value.shape) != tuple(key.shape):
                raise ValueError(f"key {tuple(key.shape)} and value {tuple(value.shape)} must have the same shape")
            self._apply_layer_geometry(query, key)
        return super().forward(module, query, key, value, attention_mask, *args, **kwargs)
