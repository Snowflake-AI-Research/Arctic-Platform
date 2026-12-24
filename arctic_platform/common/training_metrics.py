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

"""Training metric aggregation shared by coordinator implementations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fold_metric_pairs(worker_metrics: list[dict], metrics: dict) -> set[str]:
    """Replace numeric ``name.sum`` / ``name.tokens`` pairs with weighted means."""
    pairs = {
        key[:-4]
        for worker in worker_metrics
        if worker
        for key in worker
        if isinstance(key, str) and key.endswith(".sum")
    }
    folded = set()
    for name in pairs:
        sums = [float(m[f"{name}.sum"]) for m in worker_metrics if m and _number(m.get(f"{name}.sum"))]
        tokens = [float(m[f"{name}.tokens"]) for m in worker_metrics if m and _number(m.get(f"{name}.tokens"))]
        if not sums or not tokens:
            continue
        count = sum(tokens)
        metrics[name] = sum(sums) / count if count > 0 else 0.0
        metrics.pop(f"{name}.sum", None)
        metrics.pop(f"{name}.tokens", None)
        folded.add(name)
    return folded


def merge_worker_loss_metrics(worker_metrics: list[dict]) -> dict[str, Any]:
    """Keep rank zero's samples and sum additive metrics from all reporting ranks."""
    from arctic_platform.common.utils.batch import metric_is_summed

    metrics = dict(worker_metrics[0]) if worker_metrics else {}
    keys = {
        key for worker in worker_metrics for key, value in worker.items() if metric_is_summed(key) and _number(value)
    }
    metrics.update({key: sum(float(m[key]) for m in worker_metrics if key in m and _number(m[key])) for key in keys})
    return metrics


def pool_loss_object_metrics(worker_metrics: list[dict], metrics: dict[str, Any]) -> None:
    """Fill missing samples and fold weighted pairs before a loss's metrics callback."""
    for worker in worker_metrics[1:]:
        for key, value in worker.items():
            metrics.setdefault(key, value)
    fold_metric_pairs(worker_metrics, metrics)


_AGREEMENT_POPULATIONS = (("", "action_mask_logprob"), ("trainable_", "trainable_logprob"))
_AGREEMENT_MEAN_STATS = (
    ("abs_delta_sum", "abs_delta_mean_all"),
    ("signed_delta_sum", "signed_delta_mean_all"),
    ("positive_count", "frac_positive_all"),
    ("lowvar_sum", "lowvar_all/mean"),
    ("exact_count", "frac_exact_all"),
)
_AGREEMENT_EXTREMUM_STATS = (
    ("abs_delta_max", "abs_delta_max_all", max),
    ("lowvar_max", "lowvar_all/max", max),
    ("lowvar_min", "lowvar_all/min", min),
)


def logprob_agreement_metrics(stats: dict[str, Any]) -> dict[str, float]:
    """Summarize constrained-token and trainable-token log-probability agreement."""
    metrics: dict[str, float] = {}
    for stat_prefix, metric_prefix in _AGREEMENT_POPULATIONS:
        count = float(stats.get(f"{stat_prefix}count", 0.0) or 0.0)
        if count <= 0.0:
            continue
        metrics[f"{metric_prefix}_count_all"] = count
        for stat, metric in _AGREEMENT_MEAN_STATS:
            metrics[f"{metric_prefix}_{metric}"] = float(stats.get(f"{stat_prefix}{stat}", 0.0) or 0.0) / count
        for stat, metric, _pick in _AGREEMENT_EXTREMUM_STATS:
            value = stats.get(f"{stat_prefix}{stat}")
            if value is not None:
                metrics[f"{metric_prefix}_{metric}"] = float(value)
    return metrics


def merge_logprob_agreement_metrics(worker_metrics: list[dict]) -> dict[str, float]:
    """Pool per-rank agreement means by token count and preserve extrema."""
    stats: dict[str, Any] = {}
    for stat_prefix, metric_prefix in _AGREEMENT_POPULATIONS:
        stats[f"{stat_prefix}count"] = 0.0
        for stat, _metric in _AGREEMENT_MEAN_STATS:
            stats[f"{stat_prefix}{stat}"] = 0.0
        for stat, _metric, _pick in _AGREEMENT_EXTREMUM_STATS:
            stats[f"{stat_prefix}{stat}"] = None
        for metrics in worker_metrics:
            count = float(metrics.get(f"{metric_prefix}_count_all", 0.0) or 0.0)
            if count <= 0.0:
                continue
            stats[f"{stat_prefix}count"] += count
            for stat, metric in _AGREEMENT_MEAN_STATS:
                stats[f"{stat_prefix}{stat}"] += float(metrics.get(f"{metric_prefix}_{metric}", 0.0) or 0.0) * count
            for stat, metric, pick in _AGREEMENT_EXTREMUM_STATS:
                value = metrics.get(f"{metric_prefix}_{metric}")
                if value is None:
                    continue
                held = stats[f"{stat_prefix}{stat}"]
                stats[f"{stat_prefix}{stat}"] = float(value) if held is None else pick(held, float(value))
    return logprob_agreement_metrics(stats)


_LOWVAR_STAT_NAMES = (
    "count",
    "abs_delta_sum",
    "abs_delta_max",
    "signed_delta_sum",
    "positive_count",
    "lowvar_sum",
    "lowvar_max",
    "lowvar_min",
    "exact_count",
)


def _lowvar_logprob_stat_vector(delta, mask):
    """Device-side sums and extrema over ``delta`` where ``mask`` is true.

    The nine scalars stay on the accelerator so a caller can concatenate several
    populations and pull them to host in one transfer. ``exact_count`` counts the tokens whose trainer and
    sampler logprobs are the same float32 value: a mean of magnitudes cannot tell a last-bit difference on every
    token from none, and only this count can show that trainer and sampler compute the same numbers.
    """
    import torch

    zero = delta.new_zeros(())
    selected = mask
    count = selected.sum().to(delta.dtype)
    abs_delta = torch.where(selected, delta.abs(), zero)
    signed = torch.where(selected, delta, zero)
    delta_for_kl = delta.clamp(min=-20.0, max=20.0)
    lowvar = delta_for_kl.exp() - 1.0 - delta_for_kl
    return torch.stack(
        (
            count,
            abs_delta.sum(),
            abs_delta.max(),
            signed.sum(),
            (selected & (delta > 0)).sum().to(delta.dtype),
            torch.where(selected, lowvar, zero).sum(),
            torch.where(selected, lowvar, delta.new_full((), float("-inf"))).max(),
            torch.where(selected, lowvar, delta.new_full((), float("inf"))).min(),
            (selected & (delta == 0)).sum().to(delta.dtype),
        )
    )


def _lowvar_stats_from_vector(values, *, prefix: str = "") -> dict[str, float]:
    count = float(values[0])
    if count <= 0.0:
        return {}
    return {f"{prefix}{name}": float(value) for name, value in zip(_LOWVAR_STAT_NAMES, values)}


def lowvar_logprob_stats(delta) -> dict[str, float]:
    """Sums and extrema of trainer-minus-sampler log-probability deltas."""
    import torch

    mask = torch.ones(delta.shape, dtype=torch.bool, device=delta.device)
    return _lowvar_stats_from_vector(_lowvar_logprob_stat_vector(delta, mask).detach().cpu().tolist())


def source_constraint_mask(action_masks, *, n_tokens: int, device):
    """Boolean mask of packed source positions that carry an action-mask constraint.

    Only the interned ``positions`` array is read. Pair expansion is an LM-head concern and would rebuild
    ``(position, token id)`` rows that agreement never consults.
    """
    import torch

    if not isinstance(action_masks, Mapping) or n_tokens <= 0:
        return None
    positions = action_masks.get("positions")
    if positions is None:
        return None
    if torch.is_tensor(positions):
        if not positions.numel():
            return None
        source = positions.to(device=device, dtype=torch.long) - 1
    else:
        if len(positions) == 0:
            return None
        source = torch.tensor(positions, dtype=torch.long, device=device) - 1
    valid = (source >= 0) & (source < n_tokens)
    constrained = torch.zeros(n_tokens, dtype=torch.bool, device=device)
    # Drop invalid targets before indexing. Clamping them into range and scattering ``valid``
    # collides with a real constraint at the same row, and ``scatter_`` does not define which
    # write wins when indices repeat — on CUDA that is a data race.
    constrained[source[valid]] = True
    return constrained


def action_mask_logprob_agreement_sums(
    *,
    train_logprobs,
    vllm_logprobs,
    loss_mask,
    action_masks,
) -> dict[str, float]:
    if train_logprobs is None or vllm_logprobs is None or loss_mask is None:
        return {}

    import torch

    train_flat = train_logprobs.reshape(-1).to(torch.float32)
    vllm_flat = vllm_logprobs.to(train_logprobs.device).reshape(-1).to(torch.float32)
    loss_flat = loss_mask.to(train_logprobs.device).reshape(-1).bool()
    if not (train_flat.numel() == vllm_flat.numel() == loss_flat.numel()):
        raise ValueError(
            "action-mask logprob comparison requires train_logprobs, "
            "vllm_logprobs, and loss_mask to have the same flattened length"
        )

    delta = train_flat - vllm_flat
    trainable_mask = loss_flat & torch.isfinite(train_flat) & torch.isfinite(vllm_flat)
    trainable_vec = _lowvar_logprob_stat_vector(delta, trainable_mask)
    constrained = source_constraint_mask(action_masks, n_tokens=int(train_flat.numel()), device=train_flat.device)
    if constrained is None:
        host = trainable_vec.detach().cpu().tolist()
        return _lowvar_stats_from_vector(host, prefix="trainable_")

    mask_vec = _lowvar_logprob_stat_vector(delta, constrained & trainable_mask)
    host = torch.cat((mask_vec, trainable_vec)).detach().cpu().tolist()
    stats = _lowvar_stats_from_vector(host[: len(_LOWVAR_STAT_NAMES)])
    stats.update(_lowvar_stats_from_vector(host[len(_LOWVAR_STAT_NAMES) :], prefix="trainable_"))
    return stats
