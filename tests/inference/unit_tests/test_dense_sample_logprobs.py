"""Opt-in dense top-k sample log-probs, from a generate request to the worker's result row.

Each test runs ``InferenceWorker.generate`` with vLLM's own ``OutputProcessor``
as the engine's output path; only the engine core is replaced, by
``EngineCoreOutput`` steps laid out as the sampler lays out its logprob rows:
``[m, 1 + w]`` per step, column 0 the emitted token, then the batch's widest
top-w by log-prob, with m > 1 when speculative decoding emits several tokens.
"""

from __future__ import annotations

import asyncio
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


def _generate(sampling_params: dict) -> dict:
    from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.outputs import LogprobsLists

    from arctic_platform.inference.server.worker import InferenceWorker, WorkerLifecycleState

    logprobs, sampled = _target_rows()
    ids, values, ranks = _engine_rows(logprobs, sampled)
    bounds = np.cumsum([0, *STEP_SIZES])

    async def generate_once(prompt_input, params, request_id, **_kwargs):
        processor = OutputProcessor(None, log_stats=False)
        processor.add_request(
            EngineCoreRequest(
                request_id, prompt_input["prompt_token_ids"], None, params, None, 0.0, None, None, None,
                external_req_id=request_id,
            ),
            None,
        )
        for a, b in zip(bounds[:-1], bounds[1:]):
            out = processor.process_outputs([EngineCoreOutput(
                request_id,
                sampled[a:b].tolist(),
                new_logprobs=LogprobsLists(ids[a:b], values[a:b], ranks[a:b]),
                finish_reason=FinishReason.LENGTH if b == bounds[-1] else None,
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


def test_dense_rows_equal_the_dict_path_row_for_row_across_speculative_steps(patched):
    dense = _generate(DENSE)
    dicts = _generate({"logprobs": K})["logprobs"]
    n = sum(STEP_SIZES)
    assert len(dense["token_ids"]) == len(dense["logprobs"]) == len(dicts) == n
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
    "value, sampled_only, num_logprobs",
    [(False, True, K), ("true", True, K), (True, False, K), (True, True, None), (True, True, 0)],
)
def test_stage_refuses_what_it_cannot_honour(value, sampled_only, num_logprobs):
    with pytest.raises(ValueError, match=REQUEST_KEY):
        stage_sampling_params({REQUEST_KEY: value, "logprobs": num_logprobs}, sampled_logprobs_only=sampled_only)


def test_patch_is_idempotent_beside_the_dense_prompt_patch(patched):
    from arctic_platform.inference.vllm.dense_prompt_logprobs import ensure_dense_prompt_logprobs_patch

    methods = dict(patched.__dict__)
    ensure_dense_prompt_logprobs_patch()
    ensure_dense_sample_logprobs_patch()

    for name in ("from_new_request", "_update_sample_logprobs", "_update_prompt_logprobs"):
        assert patched.__dict__[name] is methods[name]
