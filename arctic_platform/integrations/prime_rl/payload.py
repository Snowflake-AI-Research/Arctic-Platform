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

"""Orchestrator batches -> one Cortex forward-backward payload.

On the micro-batch line the orchestrator packs several samples into each micro batch,
aligned per token at the token's own position; on the sample line it ships one training
sample per branch. Cortex packs on its side and wants one sample per row,
left-aligned (padding at the tail), with the loss tensors in its shifted alignment:
``tensor[:, i]`` scores ``input_ids[:, i + 1]``.

Tokens of the rl component carry their task advantage; tokens of the ref_kl component
(the ``opd`` algorithm) carry a zero advantage and the teacher's log-prob in
``teacher_log_probs_shifted``, which is NaN everywhere else so the server's teacher term
skips them (see ``loss.py``).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


@dataclass
class Sample:
    """One branch of the batch, as one Cortex row."""

    input_ids: np.ndarray
    rl_mask: np.ndarray
    ref_kl_mask: np.ndarray
    advantages: np.ndarray
    inference_logprobs: np.ndarray
    ref_logprobs: np.ndarray | None
    replay_id: str | None = None
    """The router-replay id of the capture the row's tokens are, when the run replays routing."""
    replay_meta: dict[str, Any] | None = None
    """The sampler's record of that capture (``rr_replay_meta``)."""
    env_name: str | None = None

    @property
    def loss_mask(self) -> np.ndarray:
        return self.rl_mask | self.ref_kl_mask


def _unsupported(micro_batch: Any) -> str | None:
    if getattr(micro_batch, "mm_refs", None) is not None or micro_batch.mm_token_type_ids is not None:
        return "multimodal samples"
    if getattr(micro_batch, "mm_kwargs", None) is not None:
        return "multimodal samples"
    if getattr(micro_batch, "sampling_mask", None) is not None:
        return "sampling-mask replay (top-p/top-k truncated sampling)"
    if micro_batch.ce_weights is not None and any(micro_batch.ce_weights):
        return "the ce loss component"
    jpc_weights = getattr(micro_batch, "jpc_weights", None)
    if jpc_weights is not None and any(jpc_weights):
        return "the jpc loss component"
    return None


def _training_sample(sample: Any) -> SimpleNamespace:
    """A sample-line ``TrainingSample`` as a one-sample micro batch, the way prime-rl's trainer packs it."""
    if sample.old_values is not None or sample.token_advantages is not None or sample.token_rewards is not None:
        raise ValueError("Cortex training does not support PPO samples (value-model advantages).")
    if any(weight != 1.0 for weight in sample.sequence_loss_weights):
        raise ValueError("Cortex training does not support per-sequence loss weights.")
    mask = list(sample.mask)
    if sample.advantages is not None:
        advantages = list(sample.advantages)
    elif sample.advantage is not None:
        advantages = [float(sample.advantage) if keep else 0.0 for keep in mask]
    else:
        rl_weights = sample.rl_weights
        if any(mask) if rl_weights is None else any(m and w != 0 for m, w in zip(mask, rl_weights)):
            raise ValueError(f"A sample of env {sample.env_name!r} has rl tokens but no advantages.")
        advantages = [0.0] * len(sample.token_ids)
    return SimpleNamespace(
        input_ids=sample.token_ids,
        loss_mask=mask,
        advantages=advantages,
        inference_logprobs=sample.logprobs,
        temperatures=sample.temperatures,
        sequence_lengths=[len(sample.token_ids)],
        ref_logprobs=sample.ref_logprobs,
        rl_weights=sample.rl_weights,
        ce_weights=sample.ce_weights,
        ref_kl_weights=sample.ref_kl_weights,
        jpc_weights=sample.jpc_weights,
        mm_kwargs=sample.mm_kwargs,
        mm_token_type_ids=sample.mm_token_type_ids,
        env_names=[sample.env_name] * len(sample.token_ids),
    )


def split_batch(batch: Sequence[Any]) -> list[Sample]:
    """The rows of one step's batch: micro batches (micro-batch line) or training samples (sample line)."""
    rows = []
    for item in batch:
        if isinstance(item, Sample):
            rows.append(item)
        elif hasattr(item, "sequence_lengths"):
            rows.extend(_split_samples(item))
        else:
            rows.extend(_split_samples(_training_sample(item)))
    return rows


def _split_samples(micro_batch: Any) -> list[Sample]:
    if (feature := _unsupported(micro_batch)) is not None:
        raise ValueError(f"Cortex training does not support {feature}.")
    loss_mask = np.asarray(micro_batch.loss_mask, dtype=bool)
    rl_mask = loss_mask.copy()
    if micro_batch.rl_weights is not None:
        rl_weights = np.asarray(micro_batch.rl_weights, dtype=np.float32)
        if not np.isin(rl_weights[loss_mask], (0.0, 1.0)).all():
            raise ValueError("Cortex's grpo loss takes a binary loss mask: rl weights must be 0 or 1.")
        rl_mask &= rl_weights != 0
    # As in prime-rl's trainer, ref_kl membership is the weight alone, independent of the loss mask.
    ref_kl_mask = np.zeros_like(loss_mask)
    ref_logprobs = None
    if micro_batch.ref_kl_weights is not None:
        ref_kl_weights = np.asarray(micro_batch.ref_kl_weights, dtype=np.float32)
        if not np.isin(ref_kl_weights, (0.0, 1.0)).all():
            raise ValueError("Cortex's teacher term weighs every token alike: ref_kl weights must be 0 or 1.")
        ref_kl_mask = ref_kl_weights != 0
    if ref_kl_mask.any():
        if micro_batch.ref_logprobs is None:
            raise ValueError("ref_kl tokens carry no ref_logprobs: the teacher did not score the batch.")
        ref_logprobs = np.asarray(micro_batch.ref_logprobs, dtype=np.float32)
        if not np.isfinite(ref_logprobs[ref_kl_mask]).all():
            raise ValueError("The teacher's log-probs of some ref_kl tokens are not finite.")
    temperatures = np.asarray(micro_batch.temperatures, dtype=np.float32)
    if not (temperatures[rl_mask | ref_kl_mask] == 1.0).all():
        raise ValueError("Cortex scores the training tokens at temperature 1: sample them at temperature 1.0.")

    input_ids = np.asarray(micro_batch.input_ids, dtype=np.int64)
    advantages = np.asarray(micro_batch.advantages, dtype=np.float32)
    inference_logprobs = np.asarray(micro_batch.inference_logprobs, dtype=np.float32)
    bounds = np.cumsum([0, *micro_batch.sequence_lengths])
    env_names = getattr(micro_batch, "env_names", None)
    return [
        Sample(
            input_ids[start:end],
            rl_mask[start:end],
            ref_kl_mask[start:end],
            advantages[start:end],
            inference_logprobs[start:end],
            None if ref_logprobs is None else ref_logprobs[start:end],
            env_name=env_names[start] if env_names else None,
        )
        for start, end in zip(bounds[:-1], bounds[1:])
    ]


def trainable(samples: list[Sample]) -> list[Sample]:
    """The samples that predict a loss token: one whose only trainable token is its first is dropped."""
    return [sample for sample in samples if sample.loss_mask[1:].any()]


def build_fwd_bwd_payload(
    batch: Sequence[Any],
    *,
    adv_tau: float,
    min_rows: int,
    include_temperature: bool = True,
    teacher_term: bool = False,
    router_replay: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    """The forward-backward payload of one training step, and batch statistics.

    ``batch`` holds micro batches, training samples or ``Sample`` rows (see ``split_batch``).
    A sample whose only trainable token is its first predicts nothing and is dropped.
    Cortex hands every data-parallel rank at least one row, so short batches are
    padded to ``min_rows`` with one-token rows that carry no loss.

    ``router_replay`` adds each row's replay id (``rr_sample_ids``) and the sampler's record of its
    capture (``rr_replay_meta``), which every row must carry, and has Cortex discard the routing once
    it is used (``rr_discard``). A padded row has no captured routing, so a replaying batch must fill
    ``min_rows`` itself.

    ``include_temperature`` adds the per-token temperature tensor the MoE provider's chunked
    LM head requires; the default (dense) provider's forward takes no such kwarg, so pass False.

    ``teacher_term`` adds ``teacher_log_probs_shifted`` for a run whose processing block enables
    the teacher term, and the ``batch/num_ref_kl_tokens`` (what the server's
    ``teacher_term_token_count`` must equal) and ``loss/teacher_tau`` (this step's weight) stats.
    The loss tokens are the union of both components, so to keep prime-rl's per-component
    normalization, a batch mixing them scales rl advantages by ``N / n_rl`` and the teacher
    term by ``N / n_ref_kl``, ``N`` being the union's token count.
    """
    samples = trainable(split_batch(batch))
    if not samples:
        raise ValueError("The training batch has no trainable tokens.")
    if router_replay:
        if any(sample.replay_id is None or sample.replay_meta is None for sample in samples):
            raise ValueError("Router replay needs the replay id and capture record of every row.")
        if len(samples) < min_rows:
            raise ValueError(
                f"A router-replay step needs at least {min_rows} trainable samples, one per data-parallel rank "
                f"of the training sub-job, got {len(samples)}: padded rows have no captured routing."
            )
    if not teacher_term and any(sample.ref_kl_mask[1:].any() for sample in samples):
        raise ValueError("The batch has ref_kl tokens, but the run enables no teacher term.")

    num_rl = sum(int(sample.rl_mask[1:].sum()) for sample in samples)
    num_ref_kl = sum(int(sample.ref_kl_mask[1:].sum()) for sample in samples)
    num_loss = sum(int(sample.loss_mask[1:].sum()) for sample in samples)
    mixed = num_rl > 0 and num_ref_kl > 0
    rl_scale = num_loss / num_rl if mixed else 1.0
    teacher_tau = num_loss / num_ref_kl if mixed else 1.0

    num_rows = max(len(samples), min_rows)
    width = max(len(sample.input_ids) for sample in samples)
    input_ids = np.zeros((num_rows, width), dtype=np.int64)
    attention_mask = np.zeros((num_rows, width), dtype=np.int64)
    loss_mask = np.zeros((num_rows, width), dtype=bool)
    advantages = np.zeros((num_rows, width), dtype=np.float32)
    old_log_probs = np.zeros((num_rows, width), dtype=np.float32)
    teacher_log_probs = np.full((num_rows, width), np.nan, dtype=np.float32)
    for row, sample in enumerate(samples):
        length = len(sample.input_ids)
        input_ids[row, :length] = sample.input_ids
        attention_mask[row, :length] = 1
        loss_mask[row, : length - 1] = sample.loss_mask[1:]
        ref_kl_only = sample.ref_kl_mask[1:] & ~sample.rl_mask[1:]
        advantages[row, : length - 1] = np.where(ref_kl_only, 0.0, adv_tau * rl_scale * sample.advantages[1:])
        old_log_probs[row, : length - 1] = sample.inference_logprobs[1:]
        if sample.ref_logprobs is not None:
            teacher_log_probs[row, : length - 1] = np.where(sample.ref_kl_mask[1:], sample.ref_logprobs[1:], np.nan)
    attention_mask[len(samples) :, 0] = 1

    input_ids_tensor = torch.from_numpy(input_ids)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids_tensor,
        "attention_mask": torch.from_numpy(attention_mask),
    }
    if include_temperature:
        # The MoE chunked LM head scales every position's logits by its temperature; all loss
        # tokens were sampled at temperature 1 (see _split_samples).
        kwargs["temperature"] = torch.ones((num_rows, width), dtype=torch.float32)
    context = {
        "input_ids": input_ids_tensor,
        "loss_mask": torch.from_numpy(loss_mask),
        "advantages": torch.from_numpy(advantages),
        "old_log_probs_shifted": torch.from_numpy(old_log_probs),
    }
    if teacher_term:
        context["teacher_log_probs_shifted"] = torch.from_numpy(teacher_log_probs)
    payload: dict[str, Any] = {"args": (), "kwargs": kwargs, "context": context}
    if router_replay:
        payload["rr_sample_ids"] = [sample.replay_id for sample in samples]
        payload["rr_replay_meta"] = [dict(sample.replay_meta) for sample in samples]
        payload["rr_discard"] = True
    stats = {
        "batch/num_samples": float(len(samples)),
        "batch/num_tokens": float(attention_mask[: len(samples)].sum()),
        "batch/num_loss_tokens": float(loss_mask.sum()),
        "batch/max_seq_len": float(width),
        "batch/padded_tokens": float(num_rows * width),
    }
    if teacher_term:
        stats["batch/num_rl_tokens"] = float(num_rl)
        stats["batch/num_ref_kl_tokens"] = float(num_ref_kl)
        stats["loss/teacher_tau"] = teacher_tau
        stats.update(sampler_teacher_kl(samples))
    return payload, stats


def sampler_teacher_kl(samples: Sequence[Sample]) -> dict[str, float]:
    """``log pi_teacher - log pi_sampler`` over the ref_kl tokens: token-weighted per env, and averaged over rows
    (each row's token mean, then the mean over rows), the weighting of the native trainer's ``ref_kl/mean``. The
    server's ``ref_kl`` uses the trainer's log-probs and weights every token alike."""
    per_env: dict[str, list[float]] = {}
    row_means = []
    for sample in samples:
        mask = sample.ref_kl_mask[1:]
        if sample.ref_logprobs is None or not mask.any():
            continue
        delta = (np.asarray(sample.ref_logprobs[1:], dtype=np.float64) - sample.inference_logprobs[1:])[mask]
        total = per_env.setdefault(sample.env_name or "unknown", [0.0, 0.0])
        total[0] += float(delta.sum())
        total[1] += float(delta.size)
        row_means.append(float(delta.mean()))
    stats = {f"ref_kl_sampler/{env}": value / count for env, (value, count) in per_env.items()}
    if row_means:
        stats["ref_kl_sampler/rowmean"] = float(np.mean(row_means))
    return stats
