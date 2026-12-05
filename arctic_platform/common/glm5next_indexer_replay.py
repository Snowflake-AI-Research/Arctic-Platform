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

A pool code is the pool index + 1 (0 marks an empty slot). Records are 16-bit, so a layout stores each code's low 16
bits, then one plane per higher bit the window's codes need: plane p holds bit 16 + p of 16 codes per entry."""

import torch

SPARSE_LAYER_TYPES = ("deepseek_sparse_attention", "indexed_attention")
CODE_BITS = 16
# A code is an int32 token index // index_kpool + 1, so it has at most 31 bits.
MAX_CODE_PLANES = 31 - CODE_BITS


def code_planes(max_pool_code: int) -> int:
    """Bit planes that pool codes up to ``max_pool_code`` need past their low 16 bits."""
    return max(0, max_pool_code.bit_length() - CODE_BITS)


def pool_rows(text_config, planes: int = 0) -> int | None:
    """Capture rows per sparse-attention layer; None when the pools (or a bit plane) do not fill whole rows."""
    pools = text_config.index_topk // text_config.index_kpool
    rows, remainder = divmod(pools, text_config.num_experts_per_tok)
    plane_rows, plane_remainder = divmod(pools, CODE_BITS * text_config.num_experts_per_tok)
    return None if remainder or (planes and plane_remainder) else rows + planes * plane_rows


def pool_entries(codes: torch.Tensor, planes: int) -> torch.Tensor:
    """Record entries of pool codes [tokens, pools]: the codes, or their low 16 bits then ``planes`` bit planes."""
    if not planes:
        return codes
    shifts = torch.arange(CODE_BITS, device=codes.device, dtype=codes.dtype)
    bit = torch.arange(CODE_BITS, CODE_BITS + planes, device=codes.device, dtype=codes.dtype)
    bits = (codes.unsqueeze(-2) >> bit.unsqueeze(-1)) & 1
    high = (bits.unflatten(-1, (-1, CODE_BITS)) << shifts).sum(-1, dtype=codes.dtype)
    return torch.cat([codes & ((1 << CODE_BITS) - 1), high.flatten(-2)], dim=-1)


def pool_codes(entries: torch.Tensor, pools: int) -> torch.Tensor:
    """Pool codes from ``pool_entries`` [..., entries]; the entries past the pool count are its bit planes."""
    low, high = entries[..., :pools], entries[..., pools:]
    if high.shape[-1] == 0:
        return low
    bits = (high.unsqueeze(-1) >> torch.arange(CODE_BITS, device=high.device)) & 1
    bits = bits.flatten(-2).unflatten(-1, (-1, pools))
    bit = torch.arange(CODE_BITS, CODE_BITS + bits.shape[-2], device=high.device)
    return low | (bits << bit.unsqueeze(-1)).sum(-2)


def sparse_layers(text_config) -> list[int]:
    return [i for i, kind in enumerate(text_config.layer_types) if kind in SPARSE_LAYER_TYPES]
