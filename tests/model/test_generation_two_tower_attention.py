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
"""Two-tower attention over a packed sequence, against a dense-mask computation of the same rules."""

import math

import pytest
import torch

from arctic_platform.generation import two_tower_attention
from arctic_platform.generation.attention import build_two_tower_ranges

R, G, P = "r", "g", "p"


def _pack(*samples):
    """``samples``: a list of (sample_id, kinds) with kinds a string over r/g/p, in sequence order."""
    ids, gen = [], []
    for sample_id, kinds in samples:
        for kind in kinds:
            ids.append(-1 if kind == P else sample_id)
            gen.append(kind == G)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(gen, dtype=torch.bool)


PACKS = dict(
    text_only=_pack((0, "rrrrr")),
    text_then_image=_pack((0, "rrr" + "g" * 6)),
    video_first_frame_conditioned=_pack((0, "rrrr" + "g" * 4 + "g" * 8)),
    two_samples=_pack((0, "rrrggg"), (1, "rrgggg")),
    padding=_pack((0, "rrgg"), (1, "rrrg"), (-1, "pppp")),
    reasoner_after_gen=_pack((0, "rrgggrr"), (1, "rgggr")),
    gen_only_sample=_pack((0, "gggg"), (1, "rrgg")),
    mixed=_pack((0, "rg"), (-1, "p"), (1, "rrrr"), (2, "grgrg"), (3, "ggrr"), (-1, "pp")),
    all_padding=_pack((-1, "ppp")),
)


def reference_allowed(sample_ids: torch.Tensor, is_gen: torch.Tensor) -> torch.Tensor:
    """[N, N] bool: query i may read key j, written straight from the rules."""
    n = sample_ids.shape[0]
    allowed = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        for j in range(n):
            if sample_ids[i] < 0 or sample_ids[j] < 0 or sample_ids[i] != sample_ids[j]:
                continue
            if is_gen[i]:
                allowed[i, j] = True
            else:
                allowed[i, j] = (not is_gen[j]) and j <= i
    return allowed


def reference_attention(q, k, v, sample_ids, is_gen, k_normalized=None):
    """Dense masked softmax attention; generation queries read reasoner keys from k_normalized when given."""
    n, h, d = q.shape
    allowed = reference_allowed(sample_ids, is_gen)
    out = torch.zeros_like(q)
    for i in range(n):
        if not allowed[i].any():
            continue
        keys = k
        if is_gen[i] and k_normalized is not None:
            keys = torch.where(is_gen[:, None, None], k, k_normalized)
        scores = torch.einsum("hd,nhd->hn", q[i], keys) / math.sqrt(d)
        scores = scores.masked_fill(~allowed[i][None, :], float("-inf"))
        out[i] = torch.einsum("hn,nhd->hd", torch.softmax(scores, dim=-1), v)
    return out


def _random_qkv(n, h, d, dtype, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(n, h, d, generator=gen, dtype=dtype) for _ in range(4)]


def _attended_by_probe(sample_ids, is_gen):
    """Which keys each query reads, observed from the function: one-hot values and gradients through scores."""
    n = sample_ids.shape[0]
    # Values one-hot per key: output row i is the attention distribution of query i over keys.
    q = torch.zeros(n, 1, n, dtype=torch.float64)
    k = torch.zeros(n, 1, n, dtype=torch.float64)
    v = torch.eye(n, dtype=torch.float64)[:, None, :]
    out = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen)
    return out[:, 0, :] > 0


@pytest.mark.parametrize("name", sorted(PACKS))
def test_each_query_reads_exactly_the_allowed_keys(name):
    sample_ids, is_gen = PACKS[name]
    # With zero scores the softmax is uniform over the allowed keys, so a key gets weight iff it is read.
    assert torch.equal(_attended_by_probe(sample_ids, is_gen), reference_allowed(sample_ids, is_gen))


@pytest.mark.parametrize("name", sorted(PACKS))
@pytest.mark.parametrize("use_normalized", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matches_dense_reference(name, use_normalized, dtype):
    sample_ids, is_gen = PACKS[name]
    q, k, v, kn = _random_qkv(sample_ids.shape[0], 3, 8, dtype)
    kn = kn if use_normalized else None
    out = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn)
    ref = reference_attention(q, k, v, sample_ids, is_gen, kn)
    assert out.shape == q.shape and out.dtype == dtype
    tol = dict(atol=1e-6, rtol=1e-5) if dtype == torch.float32 else dict(atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out, ref, **tol)


def test_padding_rows_are_zero_and_independent():
    sample_ids, is_gen = PACKS["mixed"]
    q, k, v, kn = _random_qkv(sample_ids.shape[0], 2, 4, torch.float32)
    out = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn)
    pad = sample_ids < 0
    assert torch.count_nonzero(out[pad]) == 0
    # Changing anything at padding positions leaves every real row unchanged.
    q2, k2, v2, kn2 = (t.clone() for t in (q, k, v, kn))
    for t in (q2, k2, v2, kn2):
        t[pad] = 1e3
    out2 = two_tower_attention(q2, k2, v2, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn2)
    torch.testing.assert_close(out2, out, atol=0, rtol=0)


def test_normalized_keys_reach_only_generation_queries_through_reasoner_keys():
    sample_ids, is_gen = PACKS["two_samples"]
    q, k, v, kn = _random_qkv(sample_ids.shape[0], 2, 4, torch.float64)
    base = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn)
    # Generation rows of k_normalized are never read.
    kn_gen_changed = kn.clone()
    kn_gen_changed[is_gen] = 5.0
    out = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn_gen_changed)
    torch.testing.assert_close(out, base, atol=0, rtol=0)
    # Reasoner rows of k_normalized change generation outputs only.
    kn_r_changed = kn.clone()
    kn_r_changed[~is_gen] = 5.0
    out = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn_r_changed)
    torch.testing.assert_close(out[~is_gen], base[~is_gen], atol=0, rtol=0)
    assert not torch.allclose(out[is_gen], base[is_gen])


def test_k_normalized_equal_to_k_is_the_same_as_none():
    sample_ids, is_gen = PACKS["reasoner_after_gen"]
    q, k, v, _ = _random_qkv(sample_ids.shape[0], 2, 4, torch.float64)
    a = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen)
    b = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=k.clone())
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_sample_order_and_ids_do_not_matter():
    # The same two samples, with other ids and in the other order, give the same rows.
    ids_a, gen_a = _pack((0, "rrgg"), (1, "rggg"))
    ids_b, gen_b = _pack((7, "rggg"), (3, "rrgg"))
    q, k, v, kn = _random_qkv(8, 2, 4, torch.float64)
    perm = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3])
    out_a = two_tower_attention(q, k, v, sample_ids=ids_a, is_gen=gen_a, k_normalized=kn)
    out_b = two_tower_attention(q[perm], k[perm], v[perm], sample_ids=ids_b, is_gen=gen_b, k_normalized=kn[perm])
    torch.testing.assert_close(out_b, out_a[perm], atol=1e-12, rtol=1e-12)


def test_gradients_match_reference():
    sample_ids, is_gen = PACKS["padding"]
    tensors = _random_qkv(sample_ids.shape[0], 2, 4, torch.float64)
    leaves_a = [t.clone().requires_grad_() for t in tensors]
    leaves_b = [t.clone().requires_grad_() for t in tensors]
    weight = torch.randn(tensors[0].shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    q, k, v, kn = leaves_a
    (two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn) * weight).sum().backward()
    (reference_attention(*leaves_b[:3], sample_ids, is_gen, leaves_b[3]) * weight).sum().backward()
    for a, b in zip(leaves_a, leaves_b):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-12, rtol=1e-10)


def test_any_head_dim_scale_is_inverse_sqrt_d():
    sample_ids, is_gen = PACKS["text_then_image"]
    for d in (1, 5, 64, 80):
        q, k, v, kn = _random_qkv(sample_ids.shape[0], 1, d, torch.float64, seed=d)
        out = two_tower_attention(q, k, v, sample_ids=sample_ids, is_gen=is_gen, k_normalized=kn)
        torch.testing.assert_close(out, reference_attention(q, k, v, sample_ids, is_gen, kn), atol=1e-12, rtol=1e-12)


def test_ranges_one_segment_per_sample():
    sample_ids, is_gen = PACKS["mixed"]
    ranges = build_two_tower_ranges(sample_ids, is_gen)
    # Reasoner stream: samples 0 (1), 1 (4), 2 (2), 3 (2) reasoner tokens, in sequence order within each sample.
    assert ranges.reasoner.cu_seqlens_q.tolist() == [0, 1, 5, 7, 9]
    assert ranges.reasoner.cu_seqlens_q.dtype == torch.int32
    assert ranges.reasoner.query_index.tolist() == [0, 3, 4, 5, 6, 8, 10, 14, 15]
    assert ranges.reasoner.max_seqlen_q == 4
    # Generation queries: samples 0 (1), 2 (3), 3 (2); sample 1 has none and gets no segment.
    gen = ranges.generation
    assert gen.cu_seqlens_q.tolist() == [0, 1, 4, 6]
    assert gen.query_index.tolist() == [1, 7, 9, 11, 12, 13]
    # Keys: each of those samples' reasoner tokens, then its generation tokens.
    assert gen.cu_seqlens_k.tolist() == [0, 2, 7, 11]
    assert gen.key_index.tolist() == [0, 1, 8, 10, 7, 9, 11, 14, 15, 12, 13]
    assert ranges.generation_key_is_reasoner.tolist() == [
        True,
        False,
        True,
        True,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
    ]
    assert (gen.max_seqlen_q, gen.max_seqlen_k) == (3, 5)
    # No padding position is in any stream.
    pad = set(torch.nonzero(sample_ids < 0).flatten().tolist())
    for index in (ranges.reasoner.query_index, gen.query_index, gen.key_index):
        assert pad.isdisjoint(index.tolist())


def test_empty_towers():
    ids, gen = _pack((0, "rrr"))
    ranges = build_two_tower_ranges(ids, gen)
    assert ranges.generation is None and ranges.reasoner is not None
    ids, gen = _pack((0, "ggg"))
    ranges = build_two_tower_ranges(ids, gen)
    assert ranges.reasoner is None and ranges.generation is not None
    q = torch.randn(0, 2, 4)
    out = two_tower_attention(
        q, q, q, sample_ids=torch.zeros(0, dtype=torch.long), is_gen=torch.zeros(0, dtype=torch.bool)
    )
    assert out.shape == (0, 2, 4)


@pytest.mark.parametrize(
    "bad",
    [
        dict(sample_ids=torch.tensor([0, -2, 0])),
        dict(sample_ids=torch.tensor([0.0, 0.0, 0.0])),
        dict(sample_ids=torch.tensor([0, 0])),
        dict(is_gen=torch.tensor([0, 1, 0])),
        dict(k=torch.randn(3, 2, 5)),
        dict(v=torch.randn(3, 1, 4)),
        dict(k_normalized=torch.randn(2, 2, 4)),
        dict(k=torch.randn(3, 2, 4, dtype=torch.float64)),
    ],
)
def test_refuses_malformed_inputs(bad):
    args = dict(
        q=torch.randn(3, 2, 4),
        k=torch.randn(3, 2, 4),
        v=torch.randn(3, 2, 4),
        sample_ids=torch.tensor([0, 0, 0]),
        is_gen=torch.tensor([False, True, False]),
    )
    args.update(bad)
    q, k, v = args.pop("q"), args.pop("k"), args.pop("v")
    with pytest.raises(ValueError):
        two_tower_attention(q, k, v, **args)
