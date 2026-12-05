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
"""CPU unit tests for the ``sao_pg`` SFT-pipeline loss and the rank-uniform LM-head tiling.

No GPU / Ray / DeepSpeed: a tiny linear LM head, a stub reference model, and a dense full-logits reference.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from arctic_platform.common.registry import LOSS_FNS
from arctic_platform.common.utils.tiled_logits import pad_rows_for_shards
from arctic_platform.common.utils.tiled_logits import uniform_tile_shards
from arctic_platform.rl.processors import sao_pg
from arctic_platform.sft.processor import HIDDEN_STATE_LOSS_FNS
from arctic_platform.sft.processor import SFT_LOSS_FNS
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close

V, H, K = 32, 8, 4


class _Policy(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.lm_head = head
        self.config = SimpleNamespace(vocab_size=V, _attn_implementation="sdpa")


class _Ref(torch.nn.Module):
    """``ref.model(**inputs).last_hidden_state`` + ``ref.lm_head``: a per-token embedding."""

    def __init__(self, emb, head):
        super().__init__()
        self.emb, self.lm_head = emb, head
        self.model = self

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=torch.tanh(self.emb[input_ids]))


def _batch(lengths, n_train, active):
    """Right-padded rows: row b trains its last ``n_train[b]`` positions; per-token SAO tensors padded to the max count."""
    g = torch.Generator().manual_seed(1)
    rows, width, seq = len(lengths), max(n_train), max(lengths)
    ids = torch.randint(0, V, (rows, seq), generator=g)
    labels = torch.full((rows, seq), -100)
    for b, (length, n) in enumerate(zip(lengths, n_train)):
        labels[b, length - n : length] = ids[b, length - n : length]
    sampler = torch.log_softmax(torch.randn(rows, width, V, generator=g) * 2, -1)
    topk_lp, topk_ids = sampler.topk(K, -1)
    targets = torch.zeros(rows, width, dtype=torch.long)
    for b, n in enumerate(n_train):
        targets[b, :n] = labels[b, 1:][labels[b, 1:] != -100]
    batch = {
        "input_ids": ids,
        "attention_mask": (torch.arange(seq) < torch.tensor(lengths).unsqueeze(1)).long(),
        "labels": labels,
        "sao_coef": torch.randn(rows, width, generator=g),
        "sao_w": 1.0 + torch.rand(rows, width, generator=g),
        "sao_sampled_lp": sampler.gather(-1, targets.unsqueeze(-1)).squeeze(-1),
        "sao_topk_ids": topk_ids,
        "sao_topk_lp": topk_lp,
        "sao_kl_coef": torch.rand(rows, generator=g),
        "sao_kl_metric_w": torch.ones(rows),
        "sao_row_active": torch.tensor(active, dtype=torch.float32),
    }
    for b, n in enumerate(n_train):
        for key in ("sao_coef", "sao_w", "sao_sampled_lp", "sao_topk_lp"):
            batch[key][b, n:] = 0.0
    return batch


def _dense_reference(head, ref, hidden, batch, band, kl_on_kept, dp):
    """The documented loss, row by row on full logits (no tiling, no flattening)."""
    total = hidden.new_zeros(())
    for b in range(hidden.shape[0]):
        valid = batch["labels"][b, 1:] != -100
        n = int(valid.sum())
        logp_all = torch.log_softmax(head(hidden[b, :-1][valid]).float(), -1)
        lp = logp_all.gather(-1, batch["labels"][b, 1:][valid].unsqueeze(-1)).squeeze(-1)
        ids, q = batch["sao_topk_ids"][b, :n], batch["sao_topk_lp"][b, :n].exp()
        head_lp = logp_all.gather(-1, ids)
        with torch.no_grad():
            p_head = head_lp.exp()
            rho = (1 - q.sum(-1)).clamp_min(0) / (1 - p_head.sum(-1)).clamp_min(1e-6)
            if band is None:
                resid = q - rho.unsqueeze(-1) * p_head
            else:
                lo, hi = 1 - band[0], 1 + band[1]
                x = p_head / q
                alpha = ((1 / rho > lo) & (1 / rho < hi)).float()
                resid = q * x * ((x > lo) & (x < hi)).float() - alpha.unsqueeze(-1) * p_head
        corr = (resid * head_lp).sum(-1)
        ratio = torch.exp(lp.detach() - batch["sao_sampled_lp"][b, :n])
        keep = torch.ones_like(ratio) if band is None else ((ratio > 1 - band[0]) & (ratio < 1 + band[1])).float()
        score = ratio * keep * lp - corr if band is not None else lp - corr
        total = total + (batch["sao_coef"][b, :n] * score).sum()
        ref_lp = torch.log_softmax(
            ref.lm_head(ref(batch["input_ids"][b : b + 1]).last_hidden_state[0, :-1][valid]).float(), -1
        )
        ref_lp = ref_lp.gather(-1, batch["labels"][b, 1:][valid].unsqueeze(-1)).squeeze(-1)
        r = ref_lp - lp
        k3, w = torch.exp(r) - r - 1, batch["sao_w"][b, :n]
        if kl_on_kept:
            kept = (w * keep).sum()
            kl = (k3 * w * keep).sum() * (w.sum() / kept if float(kept) > 0 else 0.0)
        else:
            kl = (k3 * w).sum()
        total = total + batch["sao_kl_coef"][b] * kl
    return total * dp


@pytest.mark.parametrize("band", [None, (0.8, 3.0)])
@pytest.mark.parametrize("kl_on_kept", [False, True])
def test_sao_pg_matches_dense_reference(band, kl_on_kept):
    set_seed(0)
    head = torch.nn.Linear(H, V, bias=False)
    ref = _Ref(torch.randn(V, H), torch.nn.Linear(H, V, bias=False))
    batch = _batch(lengths=[12, 9, 12], n_train=[5, 3, 4], active=[1.0, 1.0, 0.0])
    hidden = torch.randn(3, 12, H, requires_grad=True)
    sao_pg._REFERENCE.clear()
    sao_pg._REFERENCE["ref"] = ref
    config = {"ratio_band": band, "kl_on_kept": kl_on_kept, "ref_model_path": "ref", "peak_mem_gib": 1e-6}
    model_kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    loss, metrics = sao_pg.sao_pg_from_hidden(_Policy(head), hidden, batch, model_kwargs, config, dp_size=4)
    loss.backward()
    grad_h, grad_w = hidden.grad.clone(), head.weight.grad.clone()

    hidden.grad, head.weight.grad = None, None
    expected = _dense_reference(head, ref, hidden, batch, band, kl_on_kept, dp=4)
    expected.backward()
    torch_assert_close(loss.detach(), expected.detach(), rtol=1e-5, atol=1e-6)
    torch_assert_close(grad_h, hidden.grad, rtol=1e-5, atol=1e-6)
    torch_assert_close(grad_w, head.weight.grad, rtol=1e-5, atol=1e-6)
    assert metrics["sao/tokens_sum"] == 8.0  # the inactive third row is excluded from the metrics
    sao_pg._REFERENCE.clear()


def test_sao_pg_is_a_registered_hidden_state_loss():
    assert HIDDEN_STATE_LOSS_FNS["sao_pg"] is sao_pg.sao_pg_from_hidden
    assert "sao_pg" in SFT_LOSS_FNS and "sao_pg" in LOSS_FNS


def test_resolved_loss_is_still_the_sft_adapter_after_the_trip_to_a_worker():
    """The coordinator resolves the loss and Ray pickles it to the workers, whose SFT dispatch compares the adapter's
    function with the registry's by identity: the stub has to survive the pickle as the same object."""
    import cloudpickle

    from arctic_platform.rl.processors import resolve_loss

    shipped = cloudpickle.loads(cloudpickle.dumps(resolve_loss("sao_pg")))
    assert shipped.is_legacy_adapter_for(LOSS_FNS["sao_pg"])


@pytest.mark.parametrize("n_rows", [1, 2, 5, 7, 16, 33])
@pytest.mark.parametrize("shards", [1, 3, 4])
def test_pad_rows_for_shards_gives_exactly_the_agreed_tile_count(n_rows, shards):
    x = torch.randn(n_rows, 3)
    padded = pad_rows_for_shards(x, shards)
    assert len(torch.chunk(padded, chunks=shards, dim=0)) == shards
    torch_assert_close(padded[:n_rows], x)
    assert bool((padded[n_rows:] == 0).all())


def test_uniform_tile_shards_without_process_group_is_the_local_count():
    assert uniform_tile_shards(10, 4, "cpu") == 3
    assert uniform_tile_shards(0, 4, "cpu") == 1
