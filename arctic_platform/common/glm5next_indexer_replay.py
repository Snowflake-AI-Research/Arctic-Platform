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

"""Layout of the GLM-5.3 pool selections appended to routed-expert records.

A pool code is the pool index + 1 (0 marks an empty slot). Records are 16-bit, so a wide layout stores each code's
low 16 bits, then bit 16 of 16 codes per entry, for codes up to 2**17 - 1."""

import torch

SPARSE_LAYER_TYPES = ("deepseek_sparse_attention", "indexed_attention")
CODE_BITS = 16


def pool_rows(text_config, wide: bool = False) -> int | None:
    """Capture rows per sparse-attention layer; None when the pools (or, wide, their bit 16) do not fill whole rows."""
    pools = text_config.index_topk // text_config.index_kpool
    rows, remainder = divmod(pools, text_config.num_experts_per_tok)
    high_rows, high_remainder = divmod(pools, CODE_BITS * text_config.num_experts_per_tok)
    return None if remainder or (wide and high_remainder) else rows + wide * high_rows


def pool_entries(codes: torch.Tensor, width: int) -> torch.Tensor:
    """``width`` record entries of pool codes [tokens, pools]: the codes, or their low bits then the bit-16 plane."""
    if codes.shape[-1] == width:
        return codes
    shifts = torch.arange(CODE_BITS, device=codes.device, dtype=codes.dtype)
    high = ((codes >> CODE_BITS).unflatten(-1, (-1, CODE_BITS)) << shifts).sum(-1, dtype=codes.dtype)
    return torch.cat([codes & ((1 << CODE_BITS) - 1), high], dim=-1)


def pool_codes(entries: torch.Tensor, pools: int) -> torch.Tensor:
    """Pool codes from ``pool_entries`` [..., entries]; any entries past the pool count are the bit-16 plane."""
    low, high = entries[..., :pools], entries[..., pools:]
    if high.shape[-1] == 0:
        return low
    bits = (high.unsqueeze(-1) >> torch.arange(CODE_BITS, device=high.device, dtype=torch.int32)) & 1
    return low | bits.flatten(-2) << CODE_BITS


def sparse_layers(text_config) -> list[int]:
    return [i for i, kind in enumerate(text_config.layer_types) if kind in SPARSE_LAYER_TYPES]
