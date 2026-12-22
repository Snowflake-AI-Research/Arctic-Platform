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
"""Checks for the vLLM-aligned Qwen4-Exp logprobs that need no GPU.

Bitwise agreement with the sampler is shown on a GPU against vLLM (scripts/check_vllm_aligned.py); these cover the
bookkeeping around vLLM's kernels: which tokens went through the prefill path, the merged hyper-connection weight,
the PrimeRL MoE layout, the supported configs and the stock-gradient logprobs.
"""

from __future__ import annotations

import types

import pytest
import torch

from arctic_platform.model.implementations.vllm_aligned import qwen4_exp


def _spans(lengths, prompts, prefill_chunk=0):
    """Packed sequences of ``lengths`` whose first ``prompts`` tokens are the prompt (trained after it)."""
    cu, trained = [0], []
    for length, prompt in zip(lengths, prompts):
        cu.append(cu[-1] + length)
        trained += [False] * (prompt - 1) + [True] * (length - prompt + 1)
    return qwen4_exp.sequence_spans(cu, torch.tensor(trained), prefill_chunk)


def test_prompts_are_prefilled_and_completions_decoded():
    assert _spans([10, 7], [4, 3]) == [(0, 10, 4), (10, 17, 3)]


def test_a_one_token_last_prefill_chunk_is_decoded():
    # 129 prompt tokens in chunks of 128: the 129th is a one-token query, a decode step in vLLM.
    assert _spans([140], [129], prefill_chunk=128) == [(0, 140, 128)]
    assert _spans([140], [130], prefill_chunk=128) == [(0, 140, 130)]
    assert _spans([140], [129]) == [(0, 140, 129)]


def test_a_one_token_prompt_is_decoded():
    assert _spans([5], [1]) == [(0, 5, 0)]


def test_a_sequence_without_trained_tokens_is_prefilled_whole():
    cu = [0, 6, 10]
    trained = torch.tensor([False] * 6 + [False, True, True, True])
    assert qwen4_exp.sequence_spans(cu, trained, 0) == [(0, 6, 6), (6, 10, 2)]


def test_down_inject_weight_pads_to_sixteen_rows():
    down, inject = torch.randn(256, 32), torch.randn(4, 32)
    merged = qwen4_exp.down_inject_weight(down, inject)
    assert merged.shape == (272, 32)
    assert torch.equal(merged[:256], down) and torch.equal(merged[256:260], inject)
    assert not merged[260:].any()
    assert qwen4_exp.down_inject_weight(torch.randn(12, 8), torch.randn(4, 8)).shape == (16, 8)


def test_rope_positions_fill_twelve_bf16_columns():
    assert qwen4_exp._ROPE_POSITION_COLUMNS == 12


def test_primerl_moe_maps_onto_the_transformers_layout():
    experts = types.SimpleNamespace(w1=torch.randn(3, 5, 8), w2=torch.randn(3, 8, 5), w3=torch.randn(3, 5, 8))
    shared = types.SimpleNamespace(w1=object(), w2=object(), w3=object())
    gate, shared_gate = object(), object()
    mlp = types.SimpleNamespace(router=types.SimpleNamespace(gate=gate), experts=experts, qwen_shared_expert=shared,
                                shared_expert_gate=shared_gate)  # fmt: skip
    view = qwen4_exp._moe_block(mlp, num_experts=3)
    assert view.gate is gate and view.shared_expert_gate is shared_gate
    assert torch.equal(view.experts.gate_up_proj, torch.cat((experts.w1, experts.w3), dim=1))
    assert view.experts.down_proj is experts.w2
    assert (view.shared_expert.gate_proj, view.shared_expert.up_proj, view.shared_expert.down_proj) == (
        shared.w1, shared.w3, shared.w2,
    )  # fmt: skip
    transformers_block = types.SimpleNamespace(gate=gate)
    assert qwen4_exp._moe_block(transformers_block, num_experts=3) is transformers_block
    with pytest.raises(ValueError, match="expert-parallel group"):
        qwen4_exp._moe_block(mlp, num_experts=6)


class _NgramEmbedding:
    def __init__(self, takes_positions: bool):
        self.calls = []
        if takes_positions:
            self.forward = self._forward_with_positions
        else:
            self.forward = self._forward

    def _forward(self, input_ids, cache):
        self.calls.append(input_ids.shape[1])
        return input_ids[..., None].float()

    def _forward_with_positions(self, input_ids, cache, position_ids=None):
        assert position_ids is not None
        return self._forward(input_ids, cache)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def test_ngram_lookup_is_one_call_when_the_embedding_takes_positions():
    tokens, positions, spans = torch.arange(7), torch.tensor([0, 1, 2, 0, 1, 2, 3]), [(0, 3, 3), (3, 7, 2)]
    primerl, stock = _NgramEmbedding(True), _NgramEmbedding(False)
    expected = tokens[:, None].float()
    assert torch.equal(qwen4_exp._ngram_embeddings(primerl, tokens, positions, spans), expected)
    assert torch.equal(qwen4_exp._ngram_embeddings(stock, tokens, positions, spans), expected)
    assert primerl.calls == [7] and stock.calls == [3, 4]


def _config(**overrides):
    fields = dict(model_type="qwen4_moe_text", hc_per_branch_norm=True, indexer_kv_heads=1, moe_backend=None)
    return types.SimpleNamespace(**{**fields, **overrides})


def test_supported_config():
    qwen4_exp.check_supported_config(_config())


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(model_type="qwen3_5_moe_text"), "covers"),
        (dict(model_type="qwen4_exp_text"), "covers"),
        (dict(hc_per_branch_norm=False), "per-stream"),
        (dict(indexer_kv_heads=2), "indexer key head"),
        (dict(moe_backend="mega_moe"), "mega-MoE"),
    ],
)
def test_unsupported_configs_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        qwen4_exp.check_supported_config(_config(**overrides))


def test_peft_adapters_are_refused():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model[0].lora_A = torch.nn.ModuleDict()
    with pytest.raises(ValueError, match="LoRA"):
        qwen4_exp._check_no_adapters(model)
    plain = torch.nn.Sequential(torch.nn.Linear(2, 2))
    qwen4_exp._check_no_adapters(plain)
    assert plain._vllm_aligned_adapters_checked


def test_reference_logprobs_from_transformers_logits():
    logits = torch.randn(1, 4, 6, requires_grad=True)
    model = types.SimpleNamespace(
        _vllm_aligned_stock_logprobs=False,
        _vllm_aligned_stock_forward=lambda **kwargs: types.SimpleNamespace(logits=logits),
    )
    labels = torch.tensor([[2, -100, 5, 0]])
    got = qwen4_exp._reference_logprobs(model, torch.zeros(1, 4, dtype=torch.long), None, labels, 0.5, {})
    expected = torch.log_softmax(logits[0].float() / 0.5, dim=-1)[torch.arange(4), labels[0].clamp(min=0)]
    assert torch.allclose(got, torch.where(labels[0] == -100, 0.0, expected))
    got.sum().backward()
    assert logits.grad is not None


def test_reference_logprobs_from_the_primerl_forward():
    seen = {}

    def forward(**kwargs):
        seen.update(kwargs)
        return {"logprobs": torch.ones(1, 3)}

    model = types.SimpleNamespace(_vllm_aligned_stock_logprobs=True, _vllm_aligned_stock_forward=forward)
    got = qwen4_exp._reference_logprobs(model, torch.zeros(1, 3, dtype=torch.long), "positions", "labels", 0.7,
                                        {"cu_seq_lens_q": "cu"})  # fmt: skip
    assert torch.equal(got, torch.ones(3))
    assert seen["dss_compute_logprobs"] and seen["temperature"] == 0.7 and seen["cu_seq_lens_q"] == "cu"


def test_reference_logprobs_from_the_primerl_logits_without_a_fused_head():
    logits = torch.randn(1, 3, 5)
    model = types.SimpleNamespace(_vllm_aligned_stock_logprobs=True,
                                  _vllm_aligned_stock_forward=lambda **kwargs: {"logits": logits})  # fmt: skip
    labels = torch.tensor([[4, -100, 1]])
    got = qwen4_exp._reference_logprobs(model, torch.zeros(1, 3, dtype=torch.long), None, labels, 1.0, {})
    expected = torch.log_softmax(logits[0], dim=-1)[torch.arange(3), labels[0].clamp(min=0)]
    assert torch.allclose(got, torch.where(labels[0] == -100, 0.0, expected))


def test_the_aligned_logprobs_take_the_stock_gradient(monkeypatch):
    value = torch.tensor([-1.0, -2.0, 0.0])
    reference = torch.tensor([-1.5, -2.5, 0.0], requires_grad=True)
    monkeypatch.setattr(qwen4_exp, "aligned_logprobs", lambda *args, **kwargs: value)
    monkeypatch.setattr(qwen4_exp, "_reference_logprobs", lambda *args: reference)
    model = types.SimpleNamespace(_vllm_aligned_adapters_checked=True)
    out = qwen4_exp._causal_lm_forward(model, input_ids=torch.zeros(1, 3, dtype=torch.long),
                                       labels=torch.tensor([[1, 2, -100]]), dss_compute_logprobs=True)  # fmt: skip
    assert torch.equal(out["logprobs"].detach(), value.view(1, 3))
    out["logprobs"].sum().backward()
    assert torch.equal(reference.grad, torch.ones(3))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(action_masks=torch.ones(1, 3)), "action_masks"),
        (dict(logits_to_keep=1), "logits_to_keep"),
        (dict(labels=None), "requires input_ids and labels"),
    ],
)
def test_unsupported_logprob_requests_are_refused(kwargs, message):
    args = dict(input_ids=torch.zeros(1, 3, dtype=torch.long), labels=torch.zeros(1, 3, dtype=torch.long),
                dss_compute_logprobs=True)  # fmt: skip
    with pytest.raises(ValueError, match=message):
        qwen4_exp._causal_lm_forward(types.SimpleNamespace(), **{**args, **kwargs})
