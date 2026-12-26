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
"""The vLLM-aligned GLM-5 logprob forward scores constrained positions under the sampler's action masks (grammar), as
the stock LM head does. On CPU: vLLM's batch-invariant matmul, RMSNorm and token-logprob kernels are replaced by their
plain torch equivalents, and the aligned forward's layers by fixed final hidden rows."""

import types

import pytest
import torch

VOCAB, HIDDEN = 100, 8


@pytest.fixture(autouse=True)
def _default_triton_linears(monkeypatch):
    """These CPU checks patch the Triton-matmul path; a Hugging Face matching load elsewhere sets ``ops.CUBLASLT_ENV``."""
    from arctic_platform.model.implementations.vllm_aligned import ops

    monkeypatch.delenv(ops.CUBLASLT_ENV, raising=False)


def _cpu_kernels(ops, patch=setattr) -> None:
    patch(ops, "_batch_invariant", lambda: types.SimpleNamespace(linear_batch_invariant=lambda x, w: x @ w.t()))
    patch(ops, "_token_logprobs_kernel",
          lambda logits, ids: torch.log_softmax(logits.float(), -1).gather(1, ids[:, None])[:, 0])  # fmt: skip
    patch(ops, "rms_norm", lambda x, weight, eps, *, fused: x)


def _masks(entries: dict[int, tuple[bool, tuple[int, ...]]]) -> dict | None:
    """The trainer's packed action masks for ``{source position: (allow, token ids)}`` (a target position is its
    source position + 1)."""
    from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries

    width = max(entries, default=0) + 2
    return action_masks_from_entries(seq_len=width, vocab_size=VOCAB,
                                     entries=[(p + 1, allow, ids) for p, (allow, ids) in entries.items()])  # fmt: skip


def _reference(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, entries: dict) -> torch.Tensor:
    """log_softmax of the masked logits at ``labels`` (0 at -100), the stock head's math in plain torch."""
    logits = hidden @ weight.t()
    keep = torch.ones_like(logits, dtype=torch.bool)
    for p, (allow, ids) in entries.items():
        if labels[p] == -100:
            continue
        hit = torch.zeros(VOCAB, dtype=torch.bool)
        hit[list(ids)] = True
        keep[p] = hit if allow else ~hit
    logprobs = torch.log_softmax(logits.masked_fill(~keep, float("-inf")), -1)
    return torch.where(labels >= 0, logprobs.gather(1, labels.clamp(min=0)[:, None])[:, 0], 0.0)


def test_lm_head_logprobs_score_each_constrained_position_under_its_action_mask(monkeypatch):
    from arctic_platform.model.implementations.vllm_aligned import ops

    _cpu_kernels(ops, monkeypatch.setattr)
    monkeypatch.setattr(ops, "_LM_HEAD_VOCAB_CHUNK", 16)  # several vocabulary slices, most masked out at a forced row
    torch.manual_seed(0)
    hidden = torch.randn(6, HIDDEN, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, requires_grad=True)
    labels = torch.tensor([40, 7, 12, 63, -100, 88])
    entries = {
        0: (True, (40,)),  # grammar-forced: one allowed token
        1: (True, (7, 9, 55)),
        2: (False, (3, 4, 5, 6)),  # a deny set
        4: (True, (11,)),  # at an ignored label: dropped
    }
    got = ops.lm_head_logprobs(hidden, weight, labels, token_chunk_size=4, action_masks=_masks(entries))
    assert got[0].item() == 0.0  # the sampler's logprob at a forced token is exactly 0
    assert got[4].item() == 0.0
    ref_hidden, ref_weight = hidden.detach().clone().requires_grad_(), weight.detach().clone().requires_grad_()
    want = _reference(ref_hidden, ref_weight, labels, entries)
    assert torch.allclose(got, want, atol=1e-6)
    assert not torch.allclose(got, _reference(hidden.detach(), weight.detach(), labels, {}), atol=1e-3)
    got.sum().backward()
    want.sum().backward()
    assert torch.isfinite(hidden.grad).all() and torch.isfinite(weight.grad).all()
    assert torch.allclose(hidden.grad, ref_hidden.grad, atol=1e-5)
    assert torch.allclose(weight.grad, ref_weight.grad, atol=1e-5)

    with pytest.raises(ValueError, match="action mask rejected sampled token id 63"):
        ops.lm_head_logprobs(hidden.detach(), weight.detach(), labels, action_masks=_masks({3: (False, (63,))}))


def _model(weight: torch.Tensor, **attrs) -> types.SimpleNamespace:
    backbone = types.SimpleNamespace(layers=[], config=types.SimpleNamespace(hc_mult=2))
    return types.SimpleNamespace(model=types.SimpleNamespace(language_model=backbone),
                                 lm_head=types.SimpleNamespace(weight=weight), _vllm_aligned_lm_head_fp32=False,
                                 _vllm_aligned_token_chunk_size=4, **attrs)  # fmt: skip


def _forward(glm5_next, patch, model, rows: torch.Tensor, labels: torch.Tensor, masks: dict | None, **kwargs):
    """``_causal_lm_forward`` (the DSS logprob forward) for one packed row, with ``rows`` as the aligned forward's
    final hidden rows (the expanded spans with a turn plan) and the trainer's ``action_masks`` in its kwargs."""
    patch(glm5_next, "_stock_layer_runner", lambda *args, **kw: None)
    patch(glm5_next, "_vllm_backward_runner", lambda *args, **kw: None)
    patch(glm5_next, "aligned_hidden", lambda *args, **kw: rows)
    ids = torch.arange(labels.numel())[None] + 10
    if masks is not None:
        kwargs["action_masks"] = masks
    out = glm5_next._causal_lm_forward(model, input_ids=ids, labels=labels[None], dss_compute_logprobs=True, **kwargs)
    return out["logprobs"].reshape(-1)


ENTRIES = {0: (True, (40,)), 1: (True, (7, 9)), 2: (False, (3, 4, 5)), 4: (True, (21,))}


def test_plan_free_forward_scores_its_rows_under_the_action_masks_in_value_and_gradient(monkeypatch):
    from arctic_platform.model.implementations.vllm_aligned import glm5_next
    from arctic_platform.model.implementations.vllm_aligned import ops

    _cpu_kernels(ops, monkeypatch.setattr)
    torch.manual_seed(1)
    weight = torch.randn(VOCAB, HIDDEN)
    labels = torch.tensor([40, 7, 12, 63, 21, 30])
    rows = torch.randn(6, HIDDEN, requires_grad=True)
    got = _forward(glm5_next, monkeypatch.setattr, _model(weight), rows, labels, _masks(ENTRIES))

    assert got[0].item() == 0.0 and got[4].item() == 0.0  # forced tokens: exactly 0, as the sampler reports them
    ref_rows = rows.detach().clone().requires_grad_()
    want = _reference(ref_rows, weight, labels, ENTRIES)
    assert torch.allclose(got, want, atol=1e-6)
    got.sum().backward()
    want.sum().backward()
    assert torch.allclose(rows.grad, ref_rows.grad, atol=1e-5)

    # Without masks the forward is unchanged: the full-vocabulary logprobs.
    plain = _forward(glm5_next, monkeypatch.setattr, _model(weight), rows.detach(), labels, None)
    assert torch.allclose(plain, _reference(rows.detach(), weight, labels, {}), atol=1e-6)


@pytest.mark.parametrize("masked", [True, False])
def test_planned_forward_scores_each_packed_position_at_its_output_row_under_its_mask(masked, monkeypatch):
    from arctic_platform.model.implementations.vllm_aligned import glm5_next
    from arctic_platform.model.implementations.vllm_aligned import ops
    from arctic_platform.model.implementations.vllm_aligned.turn_plan import PLAN_KWARG
    from arctic_platform.model.implementations.vllm_aligned.turn_plan import encode_turns

    _cpu_kernels(ops, monkeypatch.setattr)
    torch.manual_seed(3)
    weight = torch.randn(VOCAB, HIDDEN)
    # Two requests of one 12-token row; the second resumes at 8. The expanded spans are 14 rows, and packed
    # positions 10 and 11 are output by the second request's rows 12 and 13 (test_turn_layout_* has the layout).
    plan = encode_turns(12, [{"start": 0, "chunk_ends": [8], "prompt_end": 8, "end": 10, "outputs": [7, 8]},
                             {"start": 8, "chunk_ends": [11], "prompt_end": 11, "end": 12, "outputs": [10]}],
                        block_size=4)  # fmt: skip
    output_index = torch.tensor(list(range(10)) + [12, 13])
    labels = torch.tensor([-100] * 7 + [40, 7, 12, 21, 30])
    entries = {7: (True, (40,)), 8: (False, (3, 4)), 10: (True, (21, 22)), 2: (True, (5,))}  # 2: at a -100 label
    rows = torch.randn(14, HIDDEN, requires_grad=True)
    model = _model(weight, _vllm_aligned_backward="vllm", _vllm_aligned_kv_block_size=4)
    got = _forward(glm5_next, monkeypatch.setattr, model, rows, labels, _masks(entries) if masked else None,
                   **{PLAN_KWARG: plan[None]})  # fmt: skip

    ref_rows = rows.detach().clone().requires_grad_()
    want = _reference(ref_rows[output_index], weight, labels, entries if masked else {})
    assert torch.allclose(got, want, atol=1e-6)
    if masked:
        assert got[7].item() == 0.0
    got.sum().backward()
    want.sum().backward()
    assert torch.allclose(rows.grad, ref_rows.grad, atol=1e-5)
