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

"""Tensor comparison metrics for the vision parity probe.

``compare(candidate, reference)`` returns ``{"rel_l2", "cos_min", "cos_p1", "bits_diff_frac", "max_abs"}``:

- ``rel_l2``: ``||candidate - reference|| / ||reference||``, in float64 (0.0 when both are zero).
- ``cos_min`` / ``cos_p1``: the smallest and the 1st-percentile per-token cosine. A token is one index of
  dim 0, with every other dim flattened into its features (``[N, 1, H]`` and ``[N, H]`` agree). Two all-zero tokens have cosine 1, one all-zero token against a
  nonzero one has cosine 0. A token holding a NaN or an infinity on either side has a NaN cosine, so ``cos_min`` and
  ``cos_p1`` are then ``"nonfinite"``.
- ``bits_diff_frac``: the fraction of all bits that differ (popcount of the XOR over elements x bit width), after
  both are rounded to the narrower of the two dtypes (so a bf16 tensor against its fp32 reference counts the bits
  of the bf16 roundings that differ).
- ``max_abs``: the largest absolute elementwise difference, in float64.

- ``nonfinite``: how many elements are NaN or infinite in either tensor.

A metric whose value is not finite (NaN or infinite inputs, or a nonzero tensor against an all-zero reference) is
reported as the string ``"nonfinite"``, never as ``None``: ``None`` in the probe's JSON means "not measured". Any
nonzero ``nonfinite`` count or ``"nonfinite"`` value makes the comparison fail (``is_nonfinite``), and the probe
exits nonzero.
"""

from __future__ import annotations

import math
from typing import Any
from typing import Dict
from typing import Optional
from typing import Union

import torch

_INT_VIEW = {
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float64: torch.int64,
}


NONFINITE = "nonfinite"


def _finite(value: float) -> Union[float, str]:
    return value if math.isfinite(value) else NONFINITE


def is_nonfinite(metrics: Optional[Dict[str, Any]]) -> bool:
    """True when a ``compare`` result saw a non-finite element or produced a non-finite metric."""
    if not metrics:
        return False
    return bool(metrics.get("nonfinite")) or any(v == NONFINITE for v in metrics.values())


def _narrower(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    if a == b:
        return a
    return a if torch.finfo(a).bits < torch.finfo(b).bits else b


def bits_diff_frac(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """Fraction of all bits that differ, both rounded to the narrower float dtype (popcount of the XOR / total bits)."""
    if candidate.shape != reference.shape:
        raise ValueError(f"shapes differ: {tuple(candidate.shape)} vs {tuple(reference.shape)}")
    if candidate.numel() == 0:
        return 0.0
    dtype = _narrower(candidate.dtype, reference.dtype)
    if dtype not in _INT_VIEW:
        raise ValueError(f"bits_diff_frac takes floating tensors, got {candidate.dtype} and {reference.dtype}")
    view = _INT_VIEW[dtype]
    width = torch.finfo(dtype).bits
    a = candidate.detach().to(dtype).contiguous().view(view).to(torch.int64)
    b = reference.detach().to(dtype).contiguous().view(view).to(torch.int64)
    xor = (a ^ b) & ((1 << width) - 1)
    differing = sum(int(((xor >> bit) & 1).sum().item()) for bit in range(width))
    return differing / (candidate.numel() * width)


def per_token_cosine(candidate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """``[tokens]`` float64 cosine of each token: dim 0 is the token, every other dim its features."""
    tokens = candidate.shape[0] if candidate.dim() > 1 else 1
    a = candidate.detach().to(torch.float64).reshape(tokens, -1)
    b = reference.detach().to(torch.float64).reshape(tokens, -1)
    dot = (a * b).sum(-1)
    norm_a = a.norm(dim=-1)
    norm_b = b.norm(dim=-1)
    both_zero = (norm_a == 0) & (norm_b == 0)
    denom = norm_a * norm_b
    cos = torch.where(denom > 0, dot / denom.clamp_min(torch.finfo(torch.float64).tiny), torch.zeros_like(dot))
    # Identical tokens are exactly 1 (the float64 quotient can land one ulp below); rounding never leaves [-1, 1].
    identical = (a == b).all(-1)
    cos = torch.where(both_zero | identical, torch.ones_like(cos), cos.clamp(-1.0, 1.0))
    # A token holding a NaN or an infinity has no cosine: NaN (reported "nonfinite"), never 0.0 or 1.0.
    nonfinite = ~torch.isfinite(a).all(-1) | ~torch.isfinite(b).all(-1)
    return torch.where(nonfinite, torch.full_like(cos, math.nan), cos)


def compare(candidate: torch.Tensor, reference: torch.Tensor) -> Dict[str, Union[float, int, str]]:
    """The five metrics of *candidate* against *reference* (see the module docstring)."""
    if candidate.shape != reference.shape:
        raise ValueError(f"shapes differ: {tuple(candidate.shape)} vs {tuple(reference.shape)}")
    a = candidate.detach().to(torch.float64)
    b = reference.detach().to(torch.float64)
    diff = a - b
    ref_norm = float(b.norm().item())
    diff_norm = float(diff.norm().item())
    if ref_norm == 0.0:
        rel_l2 = 0.0 if diff_norm == 0.0 else math.inf
    else:
        rel_l2 = diff_norm / ref_norm
    if a.numel() == 0:
        return {"rel_l2": 0.0, "cos_min": 1.0, "cos_p1": 1.0, "bits_diff_frac": 0.0, "max_abs": 0.0, "nonfinite": 0}
    nonfinite = int((~torch.isfinite(a) | ~torch.isfinite(b)).sum().item())
    cos = per_token_cosine(candidate, reference)
    return {
        "rel_l2": _finite(rel_l2),
        "cos_min": _finite(float(cos.min().item())),
        "cos_p1": _finite(float(torch.quantile(cos, 0.01).item())),
        "bits_diff_frac": bits_diff_frac(candidate, reference),
        "max_abs": _finite(float(diff.abs().max().item())),
        "nonfinite": nonfinite,
    }


def max_ulp(candidate: torch.Tensor, reference: torch.Tensor) -> int:
    """Largest distance in fp32 units in the last place between the tensors, both cast to float32.

    Uses the ordered integer view of IEEE floats, so ``+0`` and ``-0`` are 0 apart and the distance crosses zero.
    """
    if candidate.shape != reference.shape:
        raise ValueError(f"shapes differ: {tuple(candidate.shape)} vs {tuple(reference.shape)}")
    if candidate.numel() == 0:
        return 0
    a = candidate.detach().to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
    b = reference.detach().to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
    # Map sign-magnitude to a monotonic integer line.
    a = torch.where(a < 0, -(a & 0x7FFFFFFF), a)
    b = torch.where(b < 0, -(b & 0x7FFFFFFF), b)
    return int((a - b).abs().max().item())
