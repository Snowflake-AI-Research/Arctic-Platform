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
#
# Portions of this file are a port of vLLM 0.35.0, ``vllm/model_executor/models/qwen3_vl.py``
# (``_bilinear_pos_embed_kernel`` and ``triton_pos_embed_interpolate``, lines 195-308 of that file):
#
#   SPDX-License-Identifier: Apache-2.0
#   SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#   Licensed under the Apache License, Version 2.0 (https://github.com/vllm-project/vllm/blob/v0.35.0/LICENSE).
#
# The kernel body, grid, block size, dtypes, accumulation order and casts are vLLM's unchanged, so the trainer runs
# the same fused kernel vLLM's sampler runs. This module does not import vLLM: training images carry Triton only.

"""Rung f on CUDA: vLLM 0.35.0's fused bilinear position-embedding kernel, run by the trainer.

Constants copied from vLLM 0.35.0 ``vllm/model_executor/models/qwen3_vl.py``:

- grid ``(t * h * w,)`` - one program per output row (``:296``);
- ``BLOCK_D = triton.next_power_of_2(hidden_dim)`` (``:294``);
- ``h_scale = float(side - 1) / float(h - 1) if h > 1 else 0.0`` (and ``w_scale``), Python fp64 passed as a Triton
  fp32 scalar (``:291-292``);
- output ``torch.empty(t*h*w, hidden, dtype=dtype, device=table.device)`` (``:284-289``);
- launch arguments in vLLM's order (embed, out, h, w, h_scale, w_scale, side, m, hidden, BLOCK_D) and Triton's default
  ``num_warps`` / ``num_stages`` (vLLM sets neither);
- the kernel body (``:196-262``) verbatim: spatial-merge reorder, fp32 fractions, floor / clamp, weights
  ``w11=dh*dw, w10=dh-w11, w01=dw-w11, w00=1-dh-w01`` in fp32 cast to the output dtype, ``w00*e00 + w01*e01 +
  w10*e10 + w11*e11`` in the output dtype.
"""

from __future__ import annotations

from typing import Any
from typing import Optional
from typing import Tuple

import torch

KERNEL_SOURCE = "vllm/model_executor/models/qwen3_vl.py:196 (_bilinear_pos_embed_kernel)"
KERNEL_VERSION = "vLLM 0.35.0"

try:  # pragma: no cover - CPU images have no Triton
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


def next_power_of_2(n: int) -> int:
    """``triton.next_power_of_2`` (Triton's own bit smear), usable without Triton."""
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    n += 1
    return n


def scales(h: int, w: int, side: int) -> Tuple[float, float]:
    """vLLM's ``h_scale``, ``w_scale`` (qwen3_vl.py:291-292)."""
    h_scale = float(side - 1) / float(h - 1) if h > 1 else 0.0
    w_scale = float(side - 1) / float(w - 1) if w > 1 else 0.0
    return h_scale, w_scale


def launch_plan(
    embed_weight: torch.Tensor, t: int, h: int, w: int, side: int, m: int, dtype: torch.dtype
) -> Tuple[torch.Tensor, Tuple[int], Tuple[Any, ...]]:
    """``(output, grid, kernel arguments)`` exactly as vLLM's ``triton_pos_embed_interpolate`` builds them."""
    assert h % m == 0 and w % m == 0, f"h={h} and w={w} must be divisible by m_size={m}"
    hidden_dim = embed_weight.shape[1]
    total_out = t * h * w
    output = torch.empty(total_out, hidden_dim, device=embed_weight.device, dtype=dtype)
    h_scale, w_scale = scales(h, w, side)
    block_d = next_power_of_2(hidden_dim)
    args = (embed_weight, output, h, w, h_scale, w_scale, side, m, hidden_dim, block_d)
    return output, (total_out,), args


if HAS_TRITON:  # pragma: no cover - needs Triton (CUDA); vLLM 0.35.0 qwen3_vl.py:196-262, unchanged

    @triton.jit
    def _bilinear_pos_embed_kernel(
        embed_ptr,
        output_ptr,
        H,
        W,
        h_scale,
        w_scale,
        NUM_GRID: tl.constexpr,
        M_SIZE: tl.constexpr,
        HIDDEN_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused bilinear pos-embed interpolation with spatial-merge reorder."""
        pid = tl.program_id(0)
        total_spatial = H * W
        spatial_idx = pid % total_spatial

        num_blocks_w = W // M_SIZE
        block_idx = spatial_idx // (M_SIZE * M_SIZE)
        local_idx = spatial_idx % (M_SIZE * M_SIZE)
        br = block_idx // num_blocks_w
        bc = block_idx % num_blocks_w
        lr = local_idx // M_SIZE
        lc = local_idx % M_SIZE
        row = br * M_SIZE + lr
        col = bc * M_SIZE + lc

        h_frac = row.to(tl.float32) * h_scale
        w_frac = col.to(tl.float32) * w_scale

        hf = tl.math.floor(h_frac).to(tl.int32)
        wf = tl.math.floor(w_frac).to(tl.int32)
        hc = tl.minimum(hf + 1, NUM_GRID - 1)
        wc = tl.minimum(wf + 1, NUM_GRID - 1)

        dh = h_frac - hf.to(tl.float32)
        dw = w_frac - wf.to(tl.float32)
        w11 = dh * dw
        w10 = dh - w11
        w01 = dw - w11
        w00 = 1.0 - dh - w01

        off00 = (hf * NUM_GRID + wf) * HIDDEN_DIM
        off01 = (hf * NUM_GRID + wc) * HIDDEN_DIM
        off10 = (hc * NUM_GRID + wf) * HIDDEN_DIM
        off11 = (hc * NUM_GRID + wc) * HIDDEN_DIM
        out_off = pid * HIDDEN_DIM

        # Cast weights to output dtype so the multiply-accumulate stays
        # in the same precision as the native PyTorch implementation.
        out_dtype = output_ptr.dtype.element_ty
        w00_c = w00.to(out_dtype)
        w01_c = w01.to(out_dtype)
        w10_c = w10.to(out_dtype)
        w11_c = w11.to(out_dtype)

        for d in tl.range(0, HIDDEN_DIM, BLOCK_D):
            cols = d + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN_DIM

            e00 = tl.load(embed_ptr + off00 + cols, mask=mask)
            e01 = tl.load(embed_ptr + off01 + cols, mask=mask)
            e10 = tl.load(embed_ptr + off10 + cols, mask=mask)
            e11 = tl.load(embed_ptr + off11 + cols, mask=mask)

            val = w00_c * e00 + w01_c * e01 + w10_c * e10 + w11_c * e11

            tl.store(output_ptr + out_off + cols, val, mask=mask)

else:
    _bilinear_pos_embed_kernel = None


def available(device: Any) -> bool:
    """The port can run: Triton importable and the table on a CUDA device."""
    return bool(HAS_TRITON and str(device).startswith("cuda") and torch.cuda.is_available())


def triton_pos_embed_interpolate(
    embed_weight: torch.Tensor,
    t: int,
    h: int,
    w: int,
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
    kernel: Optional[Any] = None,
) -> torch.Tensor:
    """vLLM's launcher (qwen3_vl.py:265-308) for one ``(t, h, w)`` grid: ``(t*h*w, hidden)`` in spatial-merge order.

    *kernel* replaces the Triton kernel (tests on CPU pass a fake with the same ``kernel[grid](*args)`` call).
    """
    kernel = kernel if kernel is not None else _bilinear_pos_embed_kernel
    if kernel is None:
        raise RuntimeError("Triton is not importable: the port of vLLM's _bilinear_pos_embed_kernel cannot run")
    output, grid, args = launch_plan(embed_weight, t, h, w, num_grid_per_side, m_size, dtype)
    kernel[grid](*args)
    return output
