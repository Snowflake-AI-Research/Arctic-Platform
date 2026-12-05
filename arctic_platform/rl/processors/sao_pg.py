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

"""Off-policy policy-gradient loss with SAO ratio masking, score centering and a k3 KL anchor.

A hidden-state loss run by ``run_sft_pipeline``: the client sends ordinary SFT rows (``labels`` marks
the trained tokens) plus, per trained token in target order, the precomputed policy-gradient coefficient and the
sampler's record of that token. Per row ``b`` and trained token ``t``::

    r_t      = exp(log p_t - log q_t)                       (detached; q = the sampler)
    keep_t   = lo < r_t < hi                                (SAO double-sided mask)
    C_t      = sum_{v in top-k} sg(q_v w(p_v / q_v) - alpha p_v) log p_v
    score_t  = r_t keep_t log p_t - C_t                     (score centering; w, alpha are the band-weighted ones)
    loss     = dp * [ sum_t coef_t score_t + sum_b kl_coef_b KL_b ]
    KL_b     = sum_t w_t keep_t k3(ref_t, log p_t) * sum_t w_t / sum_t w_t keep_t      (kl_on_kept)
               sum_t w_t k3(ref_t, log p_t)                                            (otherwise)

``coef`` already holds the advantage, inclusion weights and normalisers, so the loss is the sum of the per-sample
objectives; ``dp`` undoes DeepSpeed's averaging over data-parallel ranks. The reference log-probs come from a frozen
bf16 copy of ``config["ref_model_path"]`` held by each worker (no ZeRO collectives, so ranks may differ in whether
they run it).

Per-token wire tensors are ``[B, N]`` (``[B, N, k]`` for the top-k), zero-padded past each row's trained-token count.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch

from arctic_platform.common.utils.tiled_logits import TiledLogProbEntropy
from arctic_platform.common.utils.tiled_logits import deepspeed_lm_head_compute_params
from arctic_platform.common.utils.tiled_logits import logits_chunk_rows
from arctic_platform.common.utils.tiled_logits import pad_rows_for_shards
from arctic_platform.common.utils.tiled_logits import uniform_tile_shards
from arctic_platform.sft.processor import register_hidden_state_loss

_REFERENCE: dict[str, Any] = {}


def reference_model(path: str, device, attn_implementation: str | None):
    """The frozen reference policy of this worker (loaded once per path)."""
    model = _REFERENCE.get(path)
    if model is None:
        from transformers import AutoModelForImageTextToText

        _REFERENCE.clear()
        # device_map streams the shards to the GPU; moving a memory-mapped model afterwards page-faults it in at network
        # file system speed on every rank at once.
        model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation=attn_implementation, device_map={"": device}
        )
        model.config.use_cache = False
        model.eval().requires_grad_(False)
        _REFERENCE[path] = model
    return model


def centered_logprobs_tile(model, hidden, packed, temperature, calculate_entropy, *, k: int, band):
    """One tile: ``log p(label)`` and the score-centering correction ``C`` of each row.

    ``packed`` is ``[n, 1 + 2k]`` float32: the label id, the sampler's top-k ids and their log-probs.
    """
    del temperature, calculate_entropy
    logp_all = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
    labels = packed[:, 0].long()
    ids = packed[:, 1 : 1 + k].long()
    q = torch.exp(packed[:, 1 + k :])
    lp = logp_all.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    head = logp_all.gather(-1, ids)
    with torch.no_grad():
        p_head = torch.exp(head)
        rho = (1.0 - q.sum(-1)).clamp_min(0.0) / (1.0 - p_head.sum(-1)).clamp_min(1e-6)
        if band is not None:
            lo, hi = band
            x = p_head / q.clamp_min(1e-30)
            w_head = x * ((x > lo) & (x < hi)).float()
            inv = 1.0 / rho.clamp_min(1e-30)
            alpha = ((inv > lo) & (inv < hi)).float()
            residual = q * w_head - alpha.unsqueeze(-1) * p_head
        else:
            residual = q - rho.unsqueeze(-1) * p_head
    return lp, (residual * head).sum(-1)


def k3(ref_logp: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    r = ref_logp - logp
    return torch.exp(r) - r - 1.0


def _reference_logprobs(ref, model_kwargs: dict, keep: torch.Tensor, labels: torch.Tensor, chunk: int) -> torch.Tensor:
    inputs = {k: v for k, v in model_kwargs.items() if k not in ("labels", "logits_to_keep", "output_hidden_states")}
    with torch.no_grad():
        hidden = ref.model(**inputs).last_hidden_state[:, :-1, :]
        flat = hidden.reshape(-1, hidden.shape[-1]).index_select(0, keep)
        out = []
        for start in range(0, flat.shape[0], chunk):
            logp = torch.log_softmax(ref.lm_head(flat[start : start + chunk]).float(), dim=-1)
            out.append(logp.gather(-1, labels[start : start + chunk].unsqueeze(-1)).squeeze(-1))
    return torch.cat(out) if out else flat.new_zeros((0,), dtype=torch.float32)


@register_hidden_state_loss("sao_pg")
def sao_pg_from_hidden(
    model, hidden: torch.Tensor, batch: dict, model_kwargs: dict, config: dict, dp_size: int
) -> tuple[torch.Tensor, dict]:
    """The loss of one microbatch shard and its additive metrics (``*_sum``)."""
    device = hidden.device
    labels = batch["labels"].to(device)
    valid = labels[:, 1:] != -100
    counts = valid.sum(dim=1)
    coef = batch["sao_coef"].to(device, torch.float32)
    width = coef.shape[1]
    if int(counts.max().item()) > width:
        raise ValueError(f"sao_pg: a row trains {int(counts.max())} tokens but sao_coef has {width}")
    select = torch.arange(width, device=device).unsqueeze(0) < counts.unsqueeze(1)

    def flat(key: str, dtype=torch.float32) -> torch.Tensor:
        return batch[key].to(device, dtype)[select]

    keep_pos = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(-1)
    n_real = int(keep_pos.numel())
    shift_labels = labels[:, 1:].reshape(-1)
    topk_ids = batch["sao_topk_ids"].to(device)
    k = int(topk_ids.shape[-1])
    packed = torch.cat(
        [
            shift_labels.index_select(0, keep_pos).float().unsqueeze(-1),
            topk_ids[select].float(),
            batch["sao_topk_lp"].to(device, torch.float32)[select],
        ],
        dim=-1,
    )
    coef_t, w_t, slp_t = flat("sao_coef"), flat("sao_w"), flat("sao_sampled_lp")
    rows = torch.arange(labels.shape[0], device=device).unsqueeze(1).expand_as(select)[select]
    if n_real == 0:
        # ZeRO-3 gathers the LM head collectively, so a rank without trained tokens still runs one (weight 0) row
        keep_pos = torch.zeros(1, dtype=torch.long, device=device)
        packed = torch.zeros(1, 1 + 2 * k, device=device)
        coef_t = w_t = slp_t = torch.zeros(1, device=device)
        rows = torch.zeros(1, dtype=torch.long, device=device)

    band = config.get("ratio_band")
    band = (1.0 - float(band[0]), 1.0 + float(band[1])) if band is not None else None
    flat_hidden = hidden[:, :-1, :].reshape(-1, hidden.shape[-1]).index_select(0, keep_pos)
    vocab = getattr(model.config, "vocab_size", None) or model.config.get_text_config().vocab_size
    chunk_rows = logits_chunk_rows(vocab, float(config.get("peak_mem_gib", 2.0)))
    n_rows = flat_hidden.shape[0]
    shards = uniform_tile_shards(n_rows, chunk_rows, device)
    compute_params, defer = deepspeed_lm_head_compute_params(model)
    lp, corr = TiledLogProbEntropy.apply(
        partial(centered_logprobs_tile, k=k, band=band),
        model,
        pad_rows_for_shards(flat_hidden, shards),
        pad_rows_for_shards(packed, shards),
        1.0,
        True,
        shards,
        compute_params,
        defer,
    )
    lp, corr = lp[:n_rows], corr[:n_rows]

    ratio = torch.exp(lp.detach() - slp_t)
    if band is not None:
        low, high = ratio <= band[0], ratio >= band[1]
        keep = (~(low | high)).float()
        score = ratio * keep * lp - corr
    else:
        low = high = torch.zeros_like(ratio, dtype=torch.bool)
        keep = torch.ones_like(ratio)
        score = lp - corr
    pg = (coef_t * score).sum()

    kl_coef = batch["sao_kl_coef"].to(device, torch.float32)
    kl_metric_w = batch["sao_kl_metric_w"].to(device, torch.float32)
    kl_loss = pg.new_zeros(())
    kl_pre = kl_post = 0.0
    if n_real and bool((kl_coef != 0).any()):
        ref = reference_model(config["ref_model_path"], device, getattr(model.config, "_attn_implementation", None))
        ref_lp = _reference_logprobs(ref, model_kwargs, keep_pos, shift_labels.index_select(0, keep_pos), chunk_rows)
        k3_t = k3(ref_lp, lp)
        nrows = labels.shape[0]
        mass_all = torch.zeros(nrows, device=device).index_add_(0, rows, w_t)
        kl_all = torch.zeros(nrows, device=device).index_add_(0, rows, (k3_t * w_t).detach())
        if config.get("kl_on_kept", False):
            mass_kept = torch.zeros(nrows, device=device).index_add_(0, rows, w_t * keep)
            scale = torch.where(mass_kept > 0, mass_all / mass_kept.clamp_min(1e-30), torch.zeros_like(mass_kept))
            kl_rows = torch.zeros(nrows, device=device).index_add_(0, rows, k3_t * w_t * keep) * scale
        else:
            kl_rows = torch.zeros(nrows, device=device).index_add_(0, rows, k3_t * w_t)
        kl_loss = (kl_coef * kl_rows).sum()
        kl_pre = float((kl_metric_w * kl_all).sum())
        kl_post = float((kl_metric_w * kl_rows.detach()).sum())

    loss = (pg + kl_loss) * dp_size
    active = batch["sao_row_active"].to(device, torch.float32)[rows] if n_real else torch.zeros_like(ratio)
    metrics = {
        "sao/loss_sum": float((pg + kl_loss).detach()),
        "sao/tokens_sum": float(active.sum()),
        "sao/kept_sum": float((active * keep).sum()),
        "sao/low_sum": float((active * low.float()).sum()),
        "sao/high_sum": float((active * high.float()).sum()),
        "sao/abs_logp_gap_sum": float((active * (lp.detach() - slp_t).abs()).sum()),
        "sao/abs_correction_sum": float((active * corr.detach().abs()).sum()),
        "sao/kl_pre_sum": kl_pre,
        "sao/kl_post_sum": kl_post,
    }
    return loss, metrics
