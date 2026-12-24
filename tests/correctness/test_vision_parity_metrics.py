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

"""The vision parity probe's metrics on seeded tensors: zero error, known error, every bit flipped."""

import math

import pytest
import torch

from arctic_platform.correctness.diagnostics.vision_metrics import bits_diff_frac
from arctic_platform.correctness.diagnostics.vision_metrics import NONFINITE
from arctic_platform.correctness.diagnostics.vision_metrics import compare
from arctic_platform.correctness.diagnostics.vision_metrics import is_nonfinite
from arctic_platform.correctness.diagnostics.vision_metrics import max_ulp
from arctic_platform.correctness.diagnostics.vision_metrics import per_token_cosine

KEYS = {"rel_l2", "cos_min", "cos_p1", "bits_diff_frac", "max_abs", "nonfinite"}


def _seeded(shape=(64, 32), dtype=torch.float32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_error(dtype):
    x = _seeded(dtype=dtype)
    metrics = compare(x, x.clone())
    assert set(metrics) == KEYS
    assert metrics == {
        "rel_l2": 0.0,
        "cos_min": 1.0,
        "cos_p1": 1.0,
        "bits_diff_frac": 0.0,
        "max_abs": 0.0,
        "nonfinite": 0,
    }
    assert max_ulp(x, x.clone()) == 0


def test_known_scale_error():
    """``candidate = reference * (1 + eps)``: rel_l2 is eps, every cosine is 1."""
    reference = _seeded(dtype=torch.float64)
    eps = 1e-3
    metrics = compare(reference * (1 + eps), reference)
    assert metrics["rel_l2"] == pytest.approx(eps, rel=1e-9)
    assert metrics["cos_min"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["max_abs"] == pytest.approx(eps * float(reference.abs().max()), rel=1e-9)
    assert 0.0 < metrics["bits_diff_frac"] < 0.5


def test_known_token_error():
    """Two of 100 tokens negated: their cosine is -1, so is the 1st percentile; max error is twice their peak."""
    reference = _seeded(shape=(100, 16))
    candidate = reference.clone()
    candidate[[3, 7]] = -candidate[[3, 7]]
    metrics = compare(candidate, reference)
    assert metrics["cos_min"] == pytest.approx(-1.0, abs=1e-12)
    # torch.quantile interpolates at 0.01 * 99 = 0.99, between the two -1 tokens.
    assert metrics["cos_p1"] == pytest.approx(-1.0, abs=1e-12)
    assert metrics["max_abs"] == pytest.approx(2 * float(reference[[3, 7]].abs().max()), rel=1e-6)
    # Negation flips only the sign bit of the 32 elements of the two tokens.
    assert metrics["bits_diff_frac"] == pytest.approx(32 / (reference.numel() * 32))
    expected = 2 * float(reference[[3, 7]].double().norm()) / float(reference.double().norm())
    assert metrics["rel_l2"] == pytest.approx(expected, rel=1e-9)


def test_one_token_error_misses_the_percentile():
    """One of 200 tokens negated moves cos_min, not the 1st percentile."""
    reference = _seeded(shape=(200, 16))
    candidate = reference.clone()
    candidate[7] = -candidate[7]
    metrics = compare(candidate, reference)
    assert metrics["cos_min"] == pytest.approx(-1.0, abs=1e-12)
    assert metrics["cos_p1"] == 1.0


def test_orthogonal_tokens():
    reference = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    candidate = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    metrics = compare(candidate, reference)
    assert metrics["cos_min"] == pytest.approx(0.0, abs=1e-12)
    # 1.0 (0x3F800000) has 7 bits set; two elements change between 0.0 and 1.0: 14 of 4 * 32 bits.
    assert metrics["bits_diff_frac"] == pytest.approx(14 / 128)


@pytest.mark.parametrize("dtype,view", [(torch.float32, torch.int32), (torch.bfloat16, torch.int16)])
def test_every_bit_flipped(dtype, view):
    x = _seeded(dtype=dtype)
    flipped = (~x.view(view)).view(dtype)
    assert bits_diff_frac(flipped, x) == 1.0
    metrics = compare(flipped, x)
    assert metrics["bits_diff_frac"] == 1.0
    assert set(metrics) == KEYS
    expected_nonfinite = int((~torch.isfinite(flipped)).sum().item())
    assert metrics["nonfinite"] == expected_nonfinite
    for value in metrics.values():
        assert value is not None, metrics
        assert value == NONFINITE or math.isfinite(value), metrics
    assert is_nonfinite(metrics) == (expected_nonfinite > 0 or NONFINITE in metrics.values())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", ["candidate", "reference"])
def test_nonfinite_is_reported_and_fails(bad, side):
    """A NaN or inf element is counted and fails the comparison; it is never the ``None`` of "not measured"."""
    x = _seeded()
    y = x.clone()
    y[3, 5] = bad
    candidate, reference = (y, x) if side == "candidate" else (x, y)
    metrics = compare(candidate, reference)
    assert metrics["nonfinite"] == 1
    assert None not in metrics.values()
    assert metrics["max_abs"] == NONFINITE
    assert is_nonfinite(metrics)
    assert not is_nonfinite(compare(x, x.clone()))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", ["candidate", "reference"])
def test_nonfinite_token_cosine_is_nonfinite(bad, side):
    """A token holding a NaN/inf has no cosine: cos_min / cos_p1 say "nonfinite", never 0.0 (or 1.0 for inf == inf)."""
    x = _seeded()
    y = x.clone()
    y[3, 5] = bad
    candidate, reference = (y, x) if side == "candidate" else (x, y)
    cos = per_token_cosine(candidate, reference)
    assert math.isnan(cos[3].item())
    assert torch.isfinite(torch.cat([cos[:3], cos[4:]])).all()
    metrics = compare(candidate, reference)
    assert metrics["cos_min"] == NONFINITE and metrics["cos_p1"] == NONFINITE
    # The same token non-finite on both sides (inf == inf) is still no cosine.
    assert metrics["nonfinite"] == 1
    assert math.isnan(per_token_cosine(y, y.clone())[3].item())


def test_bits_compared_at_narrower_dtype():
    """A bf16 tensor against the fp32 it was rounded from has no differing bits."""
    reference = _seeded()
    candidate = reference.to(torch.bfloat16)
    assert bits_diff_frac(candidate, reference) == 0.0
    assert compare(candidate, reference)["bits_diff_frac"] == 0.0


def test_zero_tokens():
    zeros = torch.zeros(4, 8)
    assert compare(zeros, zeros)["cos_min"] == 1.0
    assert compare(torch.ones(4, 8), zeros)["cos_min"] == 0.0
    assert compare(torch.ones(4, 8), zeros)["rel_l2"] == NONFINITE


def test_max_ulp():
    one = torch.tensor([1.0])
    next_up = torch.nextafter(one, torch.tensor([2.0]))
    assert max_ulp(next_up, one) == 1
    assert max_ulp(torch.tensor([0.0]), torch.tensor([-0.0])) == 0
    smallest = torch.nextafter(torch.tensor([0.0]), torch.tensor([1.0]))
    assert max_ulp(smallest, -smallest) == 2


def test_shape_mismatch_refused():
    with pytest.raises(ValueError, match="shapes differ"):
        compare(torch.zeros(2, 3), torch.zeros(3, 2))


@pytest.mark.parametrize("dtype,width", [(torch.float32, 32), (torch.bfloat16, 16)])
def test_one_bit_flipped(dtype, width):
    """One bit of one element: one bit of numel * width."""
    x = _seeded(dtype=dtype)
    view = torch.int32 if width == 32 else torch.int16
    flipped = x.clone()
    flipped.view(view)[3, 5] ^= 1
    assert bits_diff_frac(flipped, x) == pytest.approx(1 / (x.numel() * width))


def test_three_d_tokens_are_dim_0():
    """``[tokens, a, b]``: one cosine per index of dim 0, over its ``a * b`` features."""
    reference = _seeded(shape=(10, 3, 4))
    candidate = reference.clone()
    candidate[2, 0] = -candidate[2, 0]  # a third of token 2's features flipped: its cosine is well above -1
    metrics = compare(candidate, reference)
    token = reference[2].double().reshape(-1)
    flipped = candidate[2].double().reshape(-1)
    expected = float((token * flipped).sum() / (token.norm() * flipped.norm()))
    assert metrics["cos_min"] == pytest.approx(expected, abs=1e-12)
    assert metrics["cos_min"] > -1.0
