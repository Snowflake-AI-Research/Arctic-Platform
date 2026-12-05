"""Opt-in dense top-k sample log-probs, from a generate request to the worker's result row.

Each test runs ``InferenceWorker.generate`` with vLLM's own ``OutputProcessor``
as the engine's output path; only the engine core is replaced, by
``EngineCoreOutput`` steps laid out as the sampler lays out its logprob rows:
``[m, 1 + w]`` per step, column 0 the emitted token, then the batch's widest
top-w by log-prob, with m > 1 when speculative decoding emits several tokens.
The steps are synthetic, or come from vLLM's own sampler and rejection-sampler
log-prob code.
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from arctic_platform.inference.vllm.dense_sample_logprobs import (
    REQUEST_KEY,
    ensure_dense_sample_logprobs_patch,
    stage_sampling_params,
)

VOCAB, K, BATCH_K = 16, 4, 6
# Tokens emitted per engine step: 1 is a plain decode step; 3 and 4 are speculative steps
# (accepted drafts, then the resampled or bonus token). 300 tokens outgrow the first buffer.
STEP_SIZES = [1, 3, 4, 2] * 30
MASKED_ROW, OUTSIDE_ROW, INSIDE_ROW = 5, 6, 7
# (verify rows, tokens kept) per vLLM step: decode steps, a fully accepted speculative step, partly rejected ones.
VLLM_STEPS = [(1, 1), (4, 4), (4, 2), (3, 1), (1, 1)] * 4
SAMPLED_ONLY = {"logprobs": K, "return_sampled_logprobs_only": True}
DENSE = {**SAMPLED_ONLY, REQUEST_KEY: True}


def _target_rows():
    """Per generated token: the target log-probs (one row grammar-masked to 2 tokens) and the emitted id."""
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(sum(STEP_SIZES), VOCAB)).astype(np.float32)
    logits[MASKED_ROW, 2:] = -np.inf
    logprobs = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    probs = np.exp(logprobs.astype(np.float64))
    sampled = np.array([rng.choice(VOCAB, p=p / p.sum()) for p in probs])
    sampled[OUTSIDE_ROW] = np.argmin(logits[OUTSIDE_ROW])
    sampled[INSIDE_ROW] = np.argsort(-logits[INSIDE_ROW])[1]
    return logprobs, sampled


def _engine_rows(logprobs, sampled):
    """The ``[n, 1 + BATCH_K]`` ids, log-probs and ranks the sampler emits for these tokens."""
    order = np.argsort(-logprobs, axis=1, kind="stable")[:, :BATCH_K]
    ids = np.concatenate([sampled[:, None], order], axis=1).astype(np.int64)
    values = np.take_along_axis(logprobs, ids, axis=1)
    ranks = (logprobs >= values[:, :1]).sum(axis=1)
    return ids, values, ranks


def _synthetic_steps():
    from vllm.v1.outputs import LogprobsLists

    logprobs, sampled = _target_rows()
    ids, values, ranks = _engine_rows(logprobs, sampled)
    bounds = np.cumsum([0, *STEP_SIZES])
    return [
        (sampled[a:b].tolist(), LogprobsLists(ids[a:b], values[a:b], ranks[a:b]))
        for a, b in zip(bounds[:-1], bounds[1:])
    ]


def _generate(sampling_params: dict, steps=None) -> dict:
    """One request through the worker; ``steps`` are the engine's ``(token ids, LogprobsLists)`` per step."""
    from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
    from vllm.v1.engine.output_processor import OutputProcessor

    from arctic_platform.inference.server.worker import InferenceWorker, WorkerLifecycleState

    steps = _synthetic_steps() if steps is None else steps

    async def generate_once(prompt_input, params, request_id, **_kwargs):
        processor = OutputProcessor(None, log_stats=False)
        processor.add_request(
            EngineCoreRequest(
                request_id, prompt_input["prompt_token_ids"], None, params, None, 0.0, None, None, None,
                external_req_id=request_id,
            ),
            None,
        )
        for i, (token_ids, logprobs_lists) in enumerate(steps):
            out = processor.process_outputs([EngineCoreOutput(
                request_id,
                token_ids,
                new_logprobs=logprobs_lists,
                finish_reason=FinishReason.LENGTH if i == len(steps) - 1 else None,
            )])
        return out.request_outputs[0]

    worker_cls = InferenceWorker.__ray_metadata__.modified_class
    worker = worker_cls.__new__(worker_cls)
    worker.__dict__.update(
        state=WorkerLifecycleState.READY, _stream_cleanup_failed=False, _router_replay_tx=None,
        _replica_label=None, _reasoning_parser=None, _return_reasoning_content=False,
        _active_lora_int_id=None, _generate_once=generate_once,
    )
    return asyncio.run(worker.generate([3, 1, 4], {"max_tokens": 1000, **sampling_params}))


@pytest.fixture
def patched(monkeypatch):
    from vllm.v1.engine.logprobs import LogprobsProcessor

    from arctic_platform.inference.vllm.dense_prompt_logprobs import ensure_dense_prompt_logprobs_patch

    for name in ("from_new_request", "_update_sample_logprobs", "_update_prompt_logprobs"):
        monkeypatch.setattr(LogprobsProcessor, name, LogprobsProcessor.__dict__[name])
    # The order required_patches applies them in.
    ensure_dense_prompt_logprobs_patch()
    ensure_dense_sample_logprobs_patch()
    return LogprobsProcessor


def _assert_dense_rows_equal_dicts(dense, dicts):
    n = len(dicts)
    assert len(dense["token_ids"]) == len(dense["logprobs"]) == n
    assert dense["topk_token_ids"].dtype == torch.int32 and dense["topk_token_ids"].shape == (n * K,)
    assert dense["topk_logprobs"].dtype == torch.float32 and dense["topk_logprobs"].shape == (n * K,)

    ids = dense["topk_token_ids"].view(n, K).numpy()
    values = dense["topk_logprobs"].view(n, K).numpy()
    for row, (entries, token) in enumerate(zip(dicts, dense["token_ids"])):
        assert dense["logprobs"][row] == entries[token]["logprob"]
        filled = ids[row] >= 0
        for slot in np.flatnonzero(filled):
            assert entries[int(ids[row, slot])] == {"logprob": float(values[row, slot]), "rank": slot + 1}
        assert np.all(np.isneginf(values[row, ~filled]))
        # Beside the emitted token and the filled slots, the dict holds only the -inf ranked entries.
        rest = [e["logprob"] for t, e in entries.items() if t != token and t not in ids[row]]
        assert len(rest) == (~filled).sum() and np.all(np.isneginf(rest))


def test_dense_rows_equal_the_dict_path_row_for_row_across_speculative_steps(patched):
    dicts = _generate({"logprobs": K})["logprobs"]
    assert len(dicts) == sum(STEP_SIZES)
    _assert_dense_rows_equal_dicts(_generate(DENSE), dicts)


def test_dense_rows_are_the_top_k_of_the_target_row(patched):
    logprobs, sampled = _target_rows()
    dense = _generate(DENSE)
    n = len(sampled)
    ids = dense["topk_token_ids"].view(n, K).numpy()

    expected_ids = np.argsort(-logprobs, axis=1, kind="stable")[:, :K]
    expected_values = np.take_along_axis(logprobs, expected_ids, axis=1)
    np.testing.assert_array_equal(ids, np.where(np.isneginf(expected_values), -1, expected_ids))
    np.testing.assert_array_equal(dense["topk_logprobs"].view(n, K).numpy(), expected_values)
    np.testing.assert_array_equal(dense["logprobs"], logprobs[np.arange(n), sampled])
    assert (ids[MASKED_ROW] == -1).sum() == K - 2
    assert sampled[OUTSIDE_ROW] not in ids[OUTSIDE_ROW] and sampled[INSIDE_ROW] == ids[INSIDE_ROW, 1]


def _vllm_steps(greedy: bool):
    """Engine steps from vLLM's sampler code: each step draws with ``gumbel_sample``; a one-token step scores
    with ``compute_topk_scores`` (``Sampler``), a speculative step with ``RejectionSampler._get_logprobs_tensors``
    over its verify rows, keeping the first ``kept`` as the scheduler does.

    Returns the logits, each emitted token's logits row, and the steps.
    """
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    torch.manual_seed(0)
    logits = 3 * torch.randn(sum(m for m, _ in VLLM_STEPS), 2 * 1024 + 3)  # past the kernels' 1024-wide block
    logits[MASKED_ROW, 2:] = float("-inf")
    raw = SimpleNamespace(logprobs_mode="raw_logprobs")
    rejection = SimpleNamespace(enable_adaptive_verification=False, sampler=raw)
    rows, steps, start = [], [], 0
    for m, kept in VLLM_STEPS:
        verify = logits[start : start + m]
        sampled = gumbel_sample(
            verify, torch.zeros(m, dtype=torch.int32), torch.tensor([0.0 if greedy else 1.0]), torch.tensor([7]),
            torch.arange(start, start + m), apply_temperature=False, is_drafting=False,
        )
        if m == 1:
            tensors = compute_topk_scores(verify, BATCH_K, sampled)
        else:
            tensors = RejectionSampler._get_logprobs_tensors(
                rejection, sampled.view(1, m), torch.tensor([kept]), verify, torch.tensor([0, m]), np.array([0, m]),
                BATCH_K,
            )
        steps.append((sampled[:kept].tolist(), tensors.tolists().slice_request(0, kept)))
        rows.extend(range(start, start + kept))
        start += m
    return logits, rows, steps


@pytest.mark.skipif(
    not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="vLLM's sampler kernels are Triton: run on a GPU or with TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("greedy", [True, False], ids=["greedy", "sampled"])
def test_vllm_sampler_rows_give_the_target_top_k_and_the_sampled_log_prob_bit_for_bit(patched, greedy):
    logits, rows, steps = _vllm_steps(greedy)
    dense = _generate(DENSE, steps)
    _assert_dense_rows_equal_dicts(dense, _generate({"logprobs": K}, steps)["logprobs"])
    n = len(rows)
    ids = dense["topk_token_ids"].view(n, K).numpy()
    head = dense["topk_logprobs"].view(n, K).numpy()

    target = torch.log_softmax(logits[rows].double(), dim=-1).numpy()
    expected_ids = np.argsort(-target, axis=1, kind="stable")[:, :K]
    expected = np.take_along_axis(target, expected_ids, axis=1)
    np.testing.assert_array_equal(ids, np.where(np.isneginf(expected), -1, expected_ids))
    np.testing.assert_allclose(head, expected, rtol=1e-5)

    in_head = ids == np.array(dense["token_ids"])[:, None]
    row, slot = np.nonzero(in_head)
    sampled = np.array(dense["logprobs"], dtype=np.float32)
    np.testing.assert_array_equal(head[row, slot].view(np.int32), sampled[row].view(np.int32))
    if greedy:
        assert in_head[:, 0].all()
    else:
        assert in_head[:, 1:].any() and not in_head.any(axis=1).all()


def test_a_request_without_the_key_gets_the_row_it_got_before(patched):
    logprobs, sampled = _target_rows()
    ids, values, ranks = _engine_rows(logprobs, sampled)
    expected_dicts = []
    for row in range(len(sampled)):
        entries = {int(ids[row, 0]): {"logprob": float(values[row, 0]), "rank": int(ranks[row])}}
        entries.update({int(ids[row, j]): {"logprob": float(values[row, j]), "rank": j} for j in range(1, K + 1)})
        expected_dicts.append(entries)
    base = {"text": "", "token_ids": sampled.tolist(), "finish_reason": "length", "prompt_len": 3,
            "generation_len": len(sampled), "prefix_cache_len": 0}

    assert _generate(SAMPLED_ONLY) == {**base, "logprobs": values[:, 0].tolist()}
    assert _generate({"logprobs": K}) == {**base, "logprobs": expected_dicts}


def test_stage_moves_the_key_into_extra_args():
    params = {REQUEST_KEY: True, "logprobs": K, "extra_args": {"other": 1}}
    assert stage_sampling_params(params, sampled_logprobs_only=True)
    assert params == {"logprobs": K, "extra_args": {"other": 1, REQUEST_KEY: True}}

    plain = {"logprobs": K}
    assert not stage_sampling_params(plain, sampled_logprobs_only=True)
    assert plain == {"logprobs": K}


@pytest.mark.parametrize(
    "params, sampled_only",
    [
        ({REQUEST_KEY: False, "logprobs": K}, True),
        ({REQUEST_KEY: "true", "logprobs": K}, True),
        ({REQUEST_KEY: True, "logprobs": K}, False),
        ({REQUEST_KEY: True}, True),
        ({REQUEST_KEY: True, "logprobs": 0}, True),
        ({REQUEST_KEY: True, "logprobs": K, "logprob_token_ids": [1]}, True),
    ],
)
def test_stage_refuses_what_it_cannot_honour(params, sampled_only):
    with pytest.raises(ValueError, match=REQUEST_KEY):
        stage_sampling_params(params, sampled_logprobs_only=sampled_only)


def test_patch_is_idempotent_beside_the_dense_prompt_patch(patched):
    from arctic_platform.inference.vllm.dense_prompt_logprobs import ensure_dense_prompt_logprobs_patch

    methods = dict(patched.__dict__)
    ensure_dense_prompt_logprobs_patch()
    ensure_dense_sample_logprobs_patch()

    for name in ("from_new_request", "_update_sample_logprobs", "_update_prompt_logprobs"):
        assert patched.__dict__[name] is methods[name]
