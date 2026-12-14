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

"""The forward-backward payload of rl, ref_kl (opd) and mixed batches.

The batches come from prime-rl's own sample routing (and, on the micro-batch line, packing), so
the weight streams and the alignment of ``ref_logprobs`` are the orchestrator's.
"""

from __future__ import annotations

import numpy as np
import pytest
from prime_rl.orchestrator.algo.routing import stamp_loss_routing

from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.loss import check_teacher_term
from arctic_platform.integrations.prime_rl.payload import build_fwd_bwd_payload
from arctic_platform.integrations.prime_rl.payload import split_batch
from arctic_platform.integrations.prime_rl.payload import trainable

if SAMPLE_LINE:
    from prime_rl.transport.types import TrainingSample
else:
    from prime_rl.orchestrator.batch import build_bin_cost
    from prime_rl.orchestrator.batch import prepare_batch
    from prime_rl.transports.batch import TrainingSample

SEQ_LEN = 256


def _sample(prompt: int, completion: int, *, env: str, advantage: float | None, seed: int) -> TrainingSample:
    rng = np.random.default_rng(seed)
    length = prompt + completion
    return TrainingSample(
        token_ids=rng.integers(1, 1000, length).tolist(),
        mask=[False] * prompt + [True] * completion,
        logprobs=[0.0] * prompt + (-rng.random(completion)).tolist(),
        temperatures=[1.0] * length,
        env_name=env,
        advantages=None if advantage is None else [0.0] * prompt + [advantage] * completion,
    )


def rl_sample(prompt: int, completion: int, advantage: float, seed: int = 0) -> TrainingSample:
    return _sample(prompt, completion, env="rl-env", advantage=advantage, seed=seed)


def opd_sample(prompt: int, completion: int, seed: int = 0) -> TrainingSample:
    """An opd sample as the orchestrator builds it: no advantages, ref_kl routing, and the
    teacher's prefill scores over the whole sequence (0.0 for the leading token)."""
    sample = _sample(prompt, completion, env="opd-env", advantage=None, seed=seed)
    stamp_loss_routing(sample, "ref_kl")
    rng = np.random.default_rng(seed + 1000)
    sample.ref_logprobs = [0.0] + (-rng.random(prompt + completion - 1) * 3).tolist()
    return sample


def micro_batches(*samples: TrainingSample):
    """The batch the worker receives: prime-rl's micro batches of the samples, or the samples themselves."""
    if SAMPLE_LINE:
        return list(samples)
    [batches] = prepare_batch(list(samples), SEQ_LEN, 1, build_bin_cost(None))
    return batches


def build(
    *samples: TrainingSample, teacher_term: bool = True, adv_tau: float = 1.0, min_rows: int = 1, batch=None, **kwargs
):
    payload, stats = build_fwd_bwd_payload(
        micro_batches(*samples) if batch is None else batch,
        adv_tau=adv_tau,
        min_rows=min_rows,
        teacher_term=teacher_term,
        **kwargs,
    )
    context = {name: tensor.numpy() for name, tensor in payload["context"].items()}
    return payload, context, stats


def rows_by_length(context: dict, lengths: list[int]) -> list[int]:
    """Row index of each sample, matched by its unpadded length (lengths must be distinct)."""
    row_lengths = [int(n) for n in (context["input_ids"] != 0).sum(axis=1)]
    return [row_lengths.index(length) for length in lengths]


def server_teacher_term_count(context: dict) -> int:
    """What Cortex's teacher term counts: finite teacher log-probs inside the loss mask."""
    return int((np.isfinite(context["teacher_log_probs_shifted"]) & context["loss_mask"]).sum())


def test_rl_only_payload_is_unchanged():
    samples = [rl_sample(5, 7, 0.5, seed=1), rl_sample(3, 4, -1.25, seed=2)]
    payload, context, stats = build(*samples, teacher_term=False, adv_tau=2.0, min_rows=4)

    assert set(context) == {"input_ids", "loss_mask", "advantages", "old_log_probs_shifted"}
    assert set(stats) == {
        "batch/num_samples",
        "batch/num_tokens",
        "batch/num_loss_tokens",
        "batch/max_seq_len",
        "batch/padded_tokens",
    }
    assert context["input_ids"].shape == (4, 12)
    for sample, row in zip(samples, rows_by_length(context, [12, 7])):
        length = len(sample.token_ids)
        np.testing.assert_array_equal(context["input_ids"][row, :length], sample.token_ids)
        np.testing.assert_array_equal(context["loss_mask"][row, : length - 1], sample.mask[1:])
        # Every position carries the task advantage, as before: Cortex reads it only in the mask.
        np.testing.assert_allclose(context["advantages"][row, : length - 1], 2.0 * np.asarray(sample.advantages[1:]))
        np.testing.assert_allclose(context["old_log_probs_shifted"][row, : length - 1], sample.logprobs[1:])
    assert stats["batch/num_loss_tokens"] == 11
    # The two padding rows carry no loss.
    assert not context["loss_mask"][2:].any()


def test_rl_only_with_teacher_term_adds_an_empty_teacher_tensor():
    _, context, stats = build(rl_sample(5, 7, 0.5))
    assert np.isnan(context["teacher_log_probs_shifted"]).all()
    assert stats["batch/num_ref_kl_tokens"] == 0
    assert stats["loss/teacher_tau"] == 1.0
    assert check_teacher_term({"teacher_term_token_count": 0}, 0) == {}


def test_pure_ref_kl_payload():
    samples = [opd_sample(6, 9, seed=3), opd_sample(4, 5, seed=4)]
    _, context, stats = build(*samples)

    assert stats["batch/num_ref_kl_tokens"] == 14
    assert stats["batch/num_rl_tokens"] == 0
    assert stats["loss/teacher_tau"] == 1.0
    assert not context["advantages"].any(), "ref_kl tokens train on the teacher term alone"
    for sample, row in zip(samples, rows_by_length(context, [15, 9])):
        length = len(sample.token_ids)
        mask = np.asarray(sample.mask[1:])
        np.testing.assert_array_equal(context["loss_mask"][row, : length - 1], mask)
        teacher = context["teacher_log_probs_shifted"][row, : length - 1]
        # Shifted like the policy log-probs: column i scores token i + 1.
        np.testing.assert_allclose(teacher[mask], np.asarray(sample.ref_logprobs[1:], dtype=np.float32)[mask])
        assert np.isnan(teacher[~mask]).all()
        assert np.isnan(context["teacher_log_probs_shifted"][row, length - 1 :]).all()
    assert server_teacher_term_count(context) == stats["batch/num_ref_kl_tokens"]


def test_mixed_payload_keeps_per_component_normalization():
    rl = rl_sample(5, 7, 0.5, seed=5)  # 7 rl tokens
    opd = opd_sample(4, 5, seed=6)  # 5 ref_kl tokens
    _, context, stats = build(rl, opd, adv_tau=1.5)
    [rl_row, opd_row] = rows_by_length(context, [12, 9])

    assert stats["batch/num_rl_tokens"] == 7
    assert stats["batch/num_ref_kl_tokens"] == 5
    assert stats["batch/num_loss_tokens"] == 12
    # Cortex's token mean divides by the union (12): scale each component back to its own count.
    assert stats["loss/teacher_tau"] == pytest.approx(12 / 5)
    rl_mask = np.asarray(rl.mask[1:])
    np.testing.assert_allclose(context["advantages"][rl_row, :11][rl_mask], 1.5 * 0.5 * 12 / 7)
    assert np.isnan(context["teacher_log_probs_shifted"][rl_row]).all()
    assert not context["advantages"][opd_row].any()
    opd_mask = np.asarray(opd.mask[1:])
    assert np.isfinite(context["teacher_log_probs_shifted"][opd_row, :8][opd_mask]).all()
    assert server_teacher_term_count(context) == 5


def test_rl_tokens_of_zero_rl_weight_carry_no_loss():
    """prime-rl's train sink zeroes the rl weight of zero-advantage tokens; they leave the loss."""
    rl = rl_sample(5, 7, 0.0)
    rl.rl_weights = [0.0] * len(rl.token_ids)
    _, context, stats = build(rl, opd_sample(4, 5, seed=7))
    assert stats["batch/num_rl_tokens"] == 0
    assert stats["batch/num_loss_tokens"] == 5
    assert stats["loss/teacher_tau"] == 1.0


def test_ref_kl_needs_the_teacher_term():
    with pytest.raises(ValueError, match="enables no teacher term"):
        build(opd_sample(4, 5), teacher_term=False)


def test_ref_kl_needs_teacher_scores():
    sample = opd_sample(4, 5)
    sample.ref_logprobs = None
    with pytest.raises(ValueError, match="carry no ref_logprobs"):
        build(sample)


def test_ref_kl_rejects_non_finite_teacher_scores():
    sample = opd_sample(4, 5)
    sample.ref_logprobs[6] = float("-inf")
    with pytest.raises(ValueError, match="not finite"):
        build(sample)


def test_fractional_ref_kl_weights_are_rejected():
    sample = opd_sample(4, 5)
    sample.ref_kl_weights = [0.5 if trains else 0.0 for trains in sample.mask]
    with pytest.raises(ValueError, match="ref_kl weights must be 0 or 1"):
        build(sample)


def test_ce_is_still_rejected():
    sample = rl_sample(4, 5, 1.0)
    sample.ce_weights = [1.0 if trains else 0.0 for trains in sample.mask]
    with pytest.raises(ValueError, match="the ce loss component"):
        build(sample)


def test_teacher_term_check_fails_the_step_on_a_count_mismatch():
    _, context, stats = build(opd_sample(4, 5))
    expected = int(stats["batch/num_ref_kl_tokens"])
    metrics = {"teacher_term_token_count": float(server_teacher_term_count(context)), "teacher_log_ratio_sum": -2.5}
    assert check_teacher_term(metrics, expected) == {"ref_kl": pytest.approx(-2.5 / expected)}
    with pytest.raises(RuntimeError, match="covered 4 tokens, expected the 5"):
        check_teacher_term({"teacher_term_token_count": 4.0}, expected)
    with pytest.raises(RuntimeError, match="covered 0 tokens"):
        check_teacher_term({}, expected)


def replay_rows(*samples: TrainingSample):
    rows = trainable(split_batch(micro_batches(*samples)))
    for index, row in enumerate(rows):
        row.replay_id = f"rr1:id-{len(row.input_ids)}-{index}"
        row.replay_meta = {"replay_id": row.replay_id, "capture_len": len(row.input_ids) - 1}
    return rows


def test_router_replay_names_every_row():
    rows = replay_rows(opd_sample(6, 9, seed=3), opd_sample(4, 5, seed=4))
    payload, context, _ = build(batch=rows, router_replay=True)
    lengths = [len(row.input_ids) for row in rows]
    assert payload["rr_discard"] is True
    assert payload["rr_sample_ids"] == [row.replay_id for row in rows]
    assert payload["rr_replay_meta"] == [row.replay_meta for row in rows]
    # Row i of the payload is the sample whose replay id is the i-th.
    assert [int(n) for n in (context["input_ids"] != 0).sum(axis=1)] == lengths
    assert "rr_sample_ids" not in payload["kwargs"]


def test_router_replay_needs_every_id_and_no_padding():
    rows = replay_rows(opd_sample(6, 9, seed=3))
    with pytest.raises(ValueError, match="at least 2 trainable samples"):
        build(batch=rows, router_replay=True, min_rows=2)
    rows[0].replay_meta = None
    with pytest.raises(ValueError, match="replay id and capture record of every row"):
        build(batch=rows, router_replay=True)
    rows[0].replay_id = None
    with pytest.raises(ValueError, match="replay id and capture record of every row"):
        build(batch=rows, router_replay=True)


def test_without_router_replay_the_payload_has_no_replay_ids():
    payload, _, _ = build(batch=replay_rows(opd_sample(6, 9, seed=3)))
    assert not {"rr_sample_ids", "rr_replay_meta", "rr_discard"} & set(payload)


def test_sampler_teacher_kl_per_env_and_row_mean():
    long, short = opd_sample(6, 9, seed=3), opd_sample(4, 5, seed=4)
    _, _, stats = build(long, short, rl_sample(5, 7, 0.5, seed=5))

    deltas = []
    for sample in (long, short):
        mask = np.asarray(sample.mask[1:])
        teacher = np.asarray(sample.ref_logprobs[1:], dtype=np.float64)[mask]
        sampler = np.asarray(sample.logprobs[1:], dtype=np.float32)[mask]
        deltas.append(teacher - sampler)
    assert stats["ref_kl_sampler/opd-env"] == pytest.approx(np.concatenate(deltas).mean(), rel=1e-6)
    assert stats["ref_kl_sampler/rowmean"] == pytest.approx(np.mean([d.mean() for d in deltas]), rel=1e-6)
    assert "ref_kl_sampler/rl-env" not in stats, "rows without ref_kl tokens carry no teacher score"
