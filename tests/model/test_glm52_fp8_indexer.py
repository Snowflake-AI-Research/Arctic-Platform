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

"""CPU check of the GLM-5.2 FP8 indexer against the MQA-logits API of the DeepGEMM bundled with vLLM."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from arctic_platform.model.implementations.glm52.models.kernels import fp8_indexer as indexer
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal


def _quant_ue8m0(x, group_size, use_ue8m0=True):
    scale = torch.exp2(torch.ceil(torch.log2(x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0)))
    return (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale.squeeze(-1)


def _scores(q, k, k_scales, w):
    """``[M, N]`` FP32 ``sum_h w[m, h] * relu(q[m, h] . k[n]) * k_scales[n]``."""
    return (torch.einsum("mhd,nd->mhn", q.float(), k.float()).relu() * w.float()[:, :, None]).sum(1) * k_scales


def bundled_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k, schedule_meta=None):
    """The SM90 contract of ``vllm.third_party.deep_gemm.fp8_fp4_mqa_logits`` in vLLM 0.33.0.

    Row ``i`` holds keys ``[start[i], end[i])`` from column 0 of a padded buffer; nothing else is written.
    """
    (q_fp, q_sf), (k_fp, k_sf) = q, kv
    assert q_sf is None and max_seqlen_k > 0
    rows = q_fp.shape[0]
    block_q = 128 // q_fp.shape[1]
    buffer = torch.full((-(-rows // block_q) * block_q, -(-max_seqlen_k // 256) * 256), float("inf"))
    scores = _scores(q_fp, k_fp, k_sf, weights)
    for i in range(rows):
        start, end = int(cu_seq_len_k_start[i]), int(cu_seq_len_k_end[i])
        buffer[i, : end - start] = scores[i, start:end]
    return buffer[:rows, :max_seqlen_k]


@pytest.mark.parametrize(
    "major,heads,dim,enabled",
    [(9, 32, 128, True), (9, 16, 128, False), (9, 32, 16, False), (10, 32, 128, False)],
)
def test_deep_gemm_dispatch(monkeypatch, major, heads, dim, enabled):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (major, 0))
    bundle = SimpleNamespace(fp8_fp4_mqa_logits=bundled_mqa_logits)
    monkeypatch.setitem(sys.modules, "vllm.third_party.deep_gemm", bundle)
    kernel = indexer._deep_gemm_mqa_logits.__wrapped__(torch.device("cuda:0"), heads, dim)
    assert kernel is (bundled_mqa_logits if enabled else None)


def test_packed_rows_select_their_own_top_keys_through_bundled_deep_gemm(monkeypatch):
    monkeypatch.setattr(indexer, "per_token_group_quant_fp8", _quant_ue8m0)
    monkeypatch.setattr(indexer, "_deep_gemm_mqa_logits", lambda *_: bundled_mqa_logits)
    set_seed(0)
    lengths, heads, dim, topk = [70, 150, 41], 32, 128, 64
    starts = torch.tensor([0, *lengths]).cumsum(0)[:-1]
    ks = torch.cat([torch.full((n,), int(s)) for s, n in zip(starts, lengths)]).int()
    ke = torch.cat([torch.arange(int(s) + 1, int(s) + n + 1) for s, n in zip(starts, lengths)]).int()
    ke[1] = ks[1]
    ke[-5:] = ks[-5:]  # All rows in the final chunk are empty.
    total = sum(lengths)
    q = torch.randn(total, heads, dim, dtype=torch.bfloat16)
    k = torch.randn(total, dim, dtype=torch.bfloat16)
    w = torch.randn(total, heads, dtype=torch.bfloat16)

    got = indexer.fp8_indexer(q, k, w, ks, ke, topk)

    q_fp8, q_scales = _quant_ue8m0(q.reshape(-1, dim), dim)
    k_fp8, k_scales = _quant_ue8m0(k, dim)
    scores = _scores(q_fp8.view(total, heads, dim), k_fp8, k_scales, w * q_scales.view(total, heads))
    columns = torch.arange(total)
    scores[(columns < ks[:, None].long()) | (columns >= ke[:, None].long())] = float("-inf")
    for row in range(total):
        visible = int(ke[row] - ks[row])
        expected = torch.full((topk,), total, dtype=torch.int32)
        expected[: min(topk, visible)] = scores[row].topk(min(topk, visible)).indices
        torch_assert_equal(got[row].sort().values, expected.sort().values, msg=f"row {row}")
