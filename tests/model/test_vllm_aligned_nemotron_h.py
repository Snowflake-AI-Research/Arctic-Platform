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
"""Checks for the vLLM-aligned Nemotron-H (Mamba-2 / MoE / attention hybrid) logprobs.

Bitwise agreement with a sampler can only be shown on a GPU against vLLM. These CPU tests replace each vLLM kernel
with its formula (the Mamba-2 kernels by a token-at-a-time scan), so the aligned logprobs of packed sequences have to
match stock transformers Nemotron-H run one sequence at a time. That checks the projection split, the conv layout,
the prefill/decode split with its state handoff, the gated norm, the router and experts, the attention and the
residual carry. The gradient test checks that the fp32 recompute of the Mamba-2 layer and the stock experts give the
stock model's gradient; on a GPU, mamba-ssm's packed backward is checked against that recompute.
"""

from __future__ import annotations

import copy
import itertools
import types

import pytest
import torch
import torch.nn.functional as F
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

from arctic_platform.model.implementations.vllm_aligned import lora
from arctic_platform.model.implementations.vllm_aligned import nemotron_h
from arctic_platform.model.implementations.vllm_aligned import ops


def _rms(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _causal_attention(query, key, value, scale):
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query, key) * scale
    length = query.shape[0]
    mask = torch.ones(length, length, dtype=torch.bool).triu(1)
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1), value)


def _scan(x, dt, A, B, C, D, state):
    """Mamba-2 one token at a time: ``x [L, H, P]``, ``dt [L, H]`` after softplus, ``B``/``C [L, G, N]``, state
    ``[H, P, N]``."""
    heads = x.shape[1]
    B, C = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (B, C))
    outputs = []
    for t in range(x.shape[0]):
        state = (
            state * torch.exp(dt[t] * A)[:, None, None] + dt[t][:, None, None] * B[t][:, None, :] * x[t][:, :, None]
        )
        outputs.append((state * C[t][:, None, :]).sum(-1) + D[:, None] * x[t])
    return (torch.stack(outputs) if outputs else x.new_zeros((0,) + x.shape[1:])), state


class _FakeBatchInvariant:
    @staticmethod
    def linear_batch_invariant(x, weight, bias=None):
        return F.linear(x, weight, bias)

    @staticmethod
    def rms_norm_batch_invariant(x, weight, eps):
        return _rms(x, weight, eps)

    @staticmethod
    def mean_batch_invariant(x, dims, keepdim=False):
        return x.mean(dim=dims, keepdim=keepdim)


class _FakeCustomOps:
    @staticmethod
    def fused_add_rms_norm(inp, residual, weight, eps):
        residual.add_(inp)
        inp.copy_(_rms(residual, weight, eps))


class _FakeFaUtils:
    @staticmethod
    def flash_attn_supports_quant_query_input():
        return True

    @staticmethod
    def get_flash_attn_version(head_size=None, **_):
        return 3

    @staticmethod
    def flash_attn_varlen_func(*, q, k, v, out, cu_seqlens_q, seqused_k, softmax_scale, causal, block_table, **_):
        assert causal
        block_size = k.shape[1]
        for index in range(seqused_k.numel()):
            start, stop = int(cu_seqlens_q[index]), int(cu_seqlens_q[index + 1])
            length = int(seqused_k[index])
            blocks = block_table[index, : -(-length // block_size)].long()
            keys = k[blocks].reshape(-1, k.shape[2], k.shape[3])[:length]
            values = v[blocks].reshape(-1, v.shape[2], v.shape[3])[:length]
            out[start:stop] = _causal_attention(q[start:stop], keys, values, softmax_scale)
        return out


def _fake_trainer_flash_attn(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
    bounds = cu_q.tolist()
    return torch.cat([_causal_attention(q[a:b], k[a:b], v[a:b], softmax_scale) for a, b in itertools.pairwise(bounds)])


def _fake_token_logprobs(logits, token_ids):
    return torch.log_softmax(logits.float(), dim=-1).gather(1, token_ids[:, None]).squeeze(1)


def _fake_causal_conv1d_fn(x, weight, bias, *, conv_states, query_start_loc, cache_indices, has_initial_state,
                           activation):  # fmt: skip
    assert activation == "silu" and not bool(has_initial_state.any())
    assert x.stride(0) == 1, "the sampler passes the projection transposed, channel-last"
    assert bool((cache_indices > 0).all()), "slot 0 is vLLM's null block"
    out = torch.empty_like(x)
    for start, stop in itertools.pairwise(query_start_loc.tolist()):
        padded = F.pad(x[:, start:stop], (weight.shape[1] - 1, 0))
        out[:, start:stop] = F.silu(F.conv1d(padded[None], weight[:, None, :], bias, groups=weight.shape[0])[0])
    return out


class _FakeMambaKernels:
    decoded = 0

    @staticmethod
    def chunk_scan(x, dt, A, B, C, chunk_size, cu_seqlens, cu_chunk_seqlens, last_chunk_indices, seq_idx, out, *,
                   D, z, dt_bias, initial_states, dt_softplus, dt_limit, state_dtype):  # fmt: skip
        assert z is None and initial_states is None and dt_softplus and dt_limit == (0.0, float("inf"))
        chunks = cu_chunk_seqlens.diff()
        assert bool((chunks > 0).all()) and bool((chunks <= chunk_size).all())
        for seq, (start, stop) in enumerate(itertools.pairwise(cu_seqlens.tolist())):
            members = (seq_idx == seq).nonzero().flatten()
            assert int(cu_chunk_seqlens[members[0]]) == start and int(cu_chunk_seqlens[members[-1] + 1]) == stop
            assert int(last_chunk_indices[seq]) == int(members[-1])
        states = []
        for start, stop in itertools.pairwise(cu_seqlens.tolist()):
            dt_s = F.softplus(dt[start:stop].float() + dt_bias.float())
            y, state = _scan(x[start:stop].float(), dt_s, A, B[start:stop].float(), C[start:stop].float(), D.float(),
                             x.new_zeros(x.shape[1], x.shape[2], B.shape[2], dtype=state_dtype))  # fmt: skip
            out[start:stop] = y.to(out.dtype)
            states.append(state)
        return torch.stack(states)

    @staticmethod
    def state_update(state, x, dt, A, B, C, D, dt_bias, *, dt_softplus, state_batch_indices,
                     dst_state_batch_indices, out, cu_seqlens):  # fmt: skip
        assert dt_softplus and torch.equal(state_batch_indices, dst_state_batch_indices)
        assert dt.stride(-1) == 0 and A.stride(-1) == 0 and A.stride(-2) == 0, "vLLM ties dt and A across head_dim"
        for seq, (start, stop) in enumerate(itertools.pairwise(cu_seqlens.tolist())):
            slot = int(state_batch_indices[seq, 0])
            assert slot > 0
            dt_s = F.softplus(dt[start:stop, :, 0].float() + dt_bias[:, 0].float())
            y, final = _scan(x[start:stop].float(), dt_s, A[:, 0, 0], B[start:stop].float(), C[start:stop].float(),
                             D[:, 0].float(), state[slot])  # fmt: skip
            out[start:stop] = y.to(out.dtype)
            state[slot] = final
            _FakeMambaKernels.decoded += stop - start


def _fake_grouped_topk(x, logits, bias, g):
    scores = logits.float().sigmoid()
    ids = torch.topk(scores + bias, g.top_k, dim=-1).indices
    weights = scores.gather(1, ids)
    if g.norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids.to(torch.int32)


def _expert_update(x, a, b):
    """Each token's ``x @ A.T @ B.T`` with its expert's factors, ``a [tokens, rank, in]`` and ``b [tokens, out, rank]``."""
    return torch.einsum("tor,tr->to", b, torch.einsum("tri,ti->tr", a, x))


def _fake_moe_experts(x, weights, ids, w13, w2, top_k, activation="silu", lora=None):
    """vLLM's fused relu2 experts, exactly; with ``lora``, each projection's update added after its matmul."""
    assert activation == "relu2_no_mul" and w13.shape[1] == w2.shape[2]
    out = torch.zeros_like(x)
    for slot in range(top_k):
        expert = ids[:, slot].long()
        up = torch.einsum("th,tih->ti", x, w13[expert])
        if lora is not None:
            (up_a,), (up_b,), down_a, down_b = lora
            up = up + _expert_update(x, up_a[expert], up_b[expert])
        hidden = F.relu(up) ** 2
        down = torch.einsum("ti,thi->th", hidden, w2[expert])
        if lora is not None:
            down = down + _expert_update(hidden, down_a[expert], down_b[expert])
        out = out + weights[:, slot : slot + 1].to(x.dtype) * down
    return out


@pytest.fixture(autouse=True)
def _restore_cublaslt_env(monkeypatch):
    """The loader sets ``ops.CUBLASLT_ENV`` for the process; restore it so later CPU tests keep the Triton matmul."""
    monkeypatch.delenv(ops.CUBLASLT_ENV, raising=False)


@pytest.fixture
def fake_vllm(monkeypatch):
    monkeypatch.setattr(ops, "_batch_invariant", lambda: _FakeBatchInvariant)
    monkeypatch.setattr(ops, "_custom_ops", lambda: _FakeCustomOps)
    monkeypatch.setattr(ops, "_fa_utils", lambda: _FakeFaUtils)
    monkeypatch.setattr(ops, "_trainer_flash_attn_varlen_func", lambda: _fake_trainer_flash_attn)
    monkeypatch.setattr(ops, "_token_logprobs_kernel", _fake_token_logprobs)
    monkeypatch.setattr(ops, "_fp32_logits_linear", lambda: lambda x, w: x.float() @ w.float().t())
    monkeypatch.setattr(ops, "relu_squared", lambda x: F.relu(x) ** 2)
    monkeypatch.setattr(ops, "moe_experts", _fake_moe_experts)
    monkeypatch.setattr(nemotron_h, "_grouped_topk", _fake_grouped_topk)
    monkeypatch.setattr(nemotron_h, "_pin_mamba_kernels", lambda: None)
    monkeypatch.setattr(nemotron_h, "_mamba_ops", lambda: (_fake_causal_conv1d_fn, _FakeMambaKernels.chunk_scan,
                                                           _FakeMambaKernels.state_update))  # fmt: skip
    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    _FakeMambaKernels.decoded = 0


def _config(**overrides):
    values = dict(
        vocab_size=97, hidden_size=32, layers_block_type=["mamba", "moe", "attention", "mamba", "moe", "mamba"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, mamba_num_heads=4, mamba_head_dim=8, n_groups=2,
        ssm_state_size=8, conv_kernel=4, chunk_size=4, n_routed_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=16, moe_shared_expert_intermediate_size=24, n_group=1, topk_group=1,
        norm_topk_prob=True, routed_scaling_factor=2.5, mlp_hidden_act="relu2", mamba_hidden_act="silu",
        use_conv_bias=True, layer_norm_epsilon=1e-5, tie_word_embeddings=False,
    )  # fmt: skip
    values.update(overrides)
    return NemotronHConfig(**values)


def _model(seed=0, **overrides):
    torch.manual_seed(seed)
    model = NemotronHForCausalLM(_config(**overrides)).float().eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("norm.weight", "norm_f.weight", "dt_bias", "D")) or "e_score_correction_bias" in name:
                param.normal_(0.0, 0.3)
                if name.endswith("norm.weight") or name.endswith("norm_f.weight"):
                    param.add_(1.0)
            elif name.endswith("A_log"):
                param.uniform_(-1.0, 1.0)
            elif param.dim() >= 2:
                param.normal_(0.0, 0.2)
        for module in model.modules():
            if hasattr(module, "e_score_correction_bias"):
                module.e_score_correction_bias.normal_(0.0, 0.1)
    model.config._attn_implementation = "eager"
    return model


def _stock_logprobs(model, ids):
    with torch.no_grad():
        logits = model(input_ids=ids[None]).logits[0].float()
    return torch.log_softmax(logits[:-1], dim=-1).gather(1, ids[1:, None]).squeeze(1)


def _packed(sequences, prompt_lens):
    """Packed input, labels (the completion tokens), positions and cu_seqlens; a prompt of ``n`` tokens trains from
    position ``n - 1``."""
    input_ids = torch.cat(sequences)
    labels, positions = [], []
    for seq, prompt in zip(sequences, prompt_lens):
        label = torch.cat((seq[1:], torch.tensor([-100])))
        label[: prompt - 1] = -100
        labels.append(label)
        positions.append(torch.arange(seq.numel()))
    cu_seqlens = torch.cumsum(torch.tensor([0] + [seq.numel() for seq in sequences]), 0).to(torch.int32)
    return input_ids[None], torch.cat(labels)[None], torch.cat(positions)[None], cu_seqlens


def _sequences(seed=1):
    torch.manual_seed(seed)
    return [torch.randint(0, 97, (n,)) for n in (11, 7, 15)], [5, 3, 9]


def test_hybrid_kv_block_size_matches_vllm_for_nemotron_3_nano():
    config = types.SimpleNamespace(num_key_value_heads=2, head_dim=128, mamba_num_heads=64, mamba_head_dim=64,
                                   n_groups=8, ssm_state_size=128, conv_kernel=4)  # fmt: skip
    assert nemotron_h.hybrid_kv_block_size(config) == 2096  # "Setting attention block size to 2096 tokens"


def test_layout_prefills_through_the_first_trained_position():
    trained = torch.tensor([0, 0, 1, 1, 0, 0, 0, 0, 1, 0], dtype=torch.bool)
    lay = nemotron_h.MambaLayout.build(torch.tensor([0, 4, 10], dtype=torch.int32), trained, chunk_size=2,
                                       conv_width=3)  # fmt: skip
    assert lay.prefill_index.tolist() == [0, 1, 2, 4, 5, 6, 7, 8]
    assert lay.decode_index.tolist() == [3, 9]
    assert lay.prefill_cu.tolist() == [0, 3, 8] and lay.decode_cu.tolist() == [0, 1, 2]
    assert lay.chunk_cu.tolist() == [0, 2, 3, 5, 7, 8] and lay.chunk_seq.tolist() == [0, 0, 1, 1, 1]
    assert lay.last_chunk.tolist() == [1, 4]
    assert lay.prev_index[:5].tolist() == [[-1, -1], [-1, 0], [0, 1], [1, 2], [-1, -1]]


def test_a_one_token_prompt_is_refused():
    with pytest.raises(ValueError, match="at least two tokens"):
        nemotron_h.MambaLayout.build(torch.tensor([0, 3], dtype=torch.int32), torch.tensor([True, True, False]),
                                     chunk_size=4, conv_width=4)  # fmt: skip


def test_chunked_ssd_reference_is_the_scan():
    torch.manual_seed(0)
    L, H, P, N = 11, 4, 3, 5
    x, B, C = torch.randn(L, H, P), torch.randn(L, H, N), torch.randn(L, H, N)
    dt, A = F.softplus(torch.randn(L, H)), -torch.rand(H) - 0.1
    expected, _ = _scan(x, dt, A, B, C, torch.zeros(H), torch.zeros(H, P, N))
    torch.testing.assert_close(nemotron_h._ssd_reference(x, dt, A, B, C, chunk=4), expected, rtol=1e-5, atol=1e-5)


def _mamba_core_inputs(device, dtype, conv_bias=True):
    """A packed row of three sequences for the Mamba-2 core: its tensors, geometry, layout and output gradient."""
    torch.manual_seed(0)
    lengths, prompts = (300, 37, 131), (20, 5, 129)
    g = types.SimpleNamespace(mamba_heads=8, mamba_head_dim=8, n_groups=2, state_size=16, conv_width=4, chunk_size=128,
                              intermediate=64, conv_dim=128)  # fmt: skip
    cu = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device)
    trained = torch.cat([torch.arange(n) >= p - 1 for n, p in zip(lengths, prompts)]).to(device)
    lay = nemotron_h.MambaLayout.build(cu, trained, chunk_size=g.chunk_size, conv_width=g.conv_width)
    tokens = sum(lengths)
    tensors = [torch.randn(tokens, g.conv_dim), torch.randn(tokens, g.mamba_heads) - 2,
               0.3 * torch.randn(g.conv_dim, 1, g.conv_width), 0.1 * torch.randn(g.conv_dim) if conv_bias else None,
               torch.log(torch.arange(1.0, g.mamba_heads + 1)), torch.randn(g.mamba_heads),
               torch.randn(g.mamba_heads) - 2]  # fmt: skip
    tensors = [t.to(device, dtype) if t is not None else None for t in tensors]
    return tensors, g, lay, torch.randn(tokens, g.intermediate).to(device, dtype)


def _fake_packed_kernels():
    """causal-conv1d's and mamba-ssm's packed kernels as formulas, one sequence of ``seq_idx`` at a time."""

    def conv1d(x, weight, bias, activation, seq_idx):
        assert activation == "silu" and seq_idx.dtype == torch.int32 and x.stride(1) == 1, "channel-last"
        spans = [x[:, :, (seq_idx[0] == seq).nonzero().flatten()] for seq in seq_idx[0].unique()]
        return torch.cat([F.silu(F.conv1d(F.pad(span, (weight.shape[1] - 1, 0)), weight[:, None], bias,
                                          groups=weight.shape[0])) for span in spans], dim=2)  # fmt: skip

    def chunk_scan(x, dt, A, B, C, chunk_size, D, z, dt_bias, seq_idx, dt_softplus):
        assert z is None and dt_softplus
        heads = x.shape[2] // B.shape[2]
        B, C = B.repeat_interleave(heads, dim=2), C.repeat_interleave(heads, dim=2)
        out = []
        for seq in seq_idx[0].unique():
            i = (seq_idx[0] == seq).nonzero().flatten()
            y = nemotron_h._ssd_reference(x[0, i], F.softplus(dt[0, i] + dt_bias), A, B[0, i], C[0, i], chunk_size)
            out.append(y + x[0, i] * D[:, None])
        return torch.cat(out)[None]

    return conv1d, chunk_scan


@pytest.mark.parametrize("conv_bias", [True, False])
def test_packed_mamba_backward_is_the_per_sequence_backward(conv_bias):
    tensors, g, lay, grad = _mamba_core_inputs("cpu", torch.float32, conv_bias)
    want = nemotron_h._mamba_core_backward_per_sequence(tensors, grad, g, lay)
    leaves = [t.clone().requires_grad_(True) if t is not None else None for t in tensors]
    y = nemotron_h._mamba_core_packed(_fake_packed_kernels(), *leaves, g, lay.seq_cu)
    y.backward(grad)
    for leaf, expected in zip(leaves, want):
        assert (leaf is None) == (expected is None)
        if leaf is not None:
            torch.testing.assert_close(leaf.grad, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_mamba_ssm_backward_is_the_per_sequence_backward_on_a_gpu(monkeypatch):
    pytest.importorskip("mamba_ssm")
    pytest.importorskip("causal_conv1d")
    tensors, g, lay, grad = _mamba_core_inputs("cuda", torch.bfloat16)
    want = nemotron_h._mamba_core_backward_per_sequence(tensors, grad, g, lay)

    def refuse(*args):
        raise AssertionError("the per-sequence backward ran with mamba-ssm installed")

    monkeypatch.setattr(nemotron_h, "_mamba_core_backward_per_sequence", refuse)
    monkeypatch.setattr(nemotron_h, "_mamba_core_kernel", lambda xbc, *args: torch.zeros_like(grad))
    leaves = [t.clone().requires_grad_(True) for t in tensors]
    nemotron_h._MambaCore.apply(*leaves, g, lay).backward(grad)
    for name, leaf, expected in zip(("xbc", "dt", "conv_weight", "conv_bias", "A_log", "D", "dt_bias"), leaves, want):
        error = (leaf.grad.float() - expected.float()).norm() / expected.float().norm()
        assert leaf.grad.dtype == torch.bfloat16 and error < 1e-2, (name, float(error))


def test_aligned_logprobs_match_stock_per_sequence(fake_vllm):
    model = _model()
    sequences, prompts = _sequences()
    expected = [_stock_logprobs(model, seq)[prompt - 1 :] for seq, prompt in zip(sequences, prompts)]
    nemotron_h.apply_vllm_aligned_nemotron_h(model, token_chunk_size=8)
    input_ids, labels, positions, cu_seqlens = _packed(sequences, prompts)
    with torch.no_grad():
        logprobs = model(input_ids, position_ids=positions, labels=labels, dss_compute_logprobs=True,
                         cu_seq_lens_q=cu_seqlens)["logprobs"][0]  # fmt: skip
    for seq, prompt, start, want in zip(sequences, prompts, cu_seqlens.tolist(), expected):
        got = logprobs[start + prompt - 1 : start + seq.numel() - 1]
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    mamba_layers = nemotron_h._layer_types(model.config).count("mamba")
    assert mamba_layers == 3
    assert _FakeMambaKernels.decoded == mamba_layers * sum(s.numel() - p for s, p in zip(sequences, prompts))


@pytest.mark.parametrize("checkpoint", [False, True])
def test_gradient_is_the_stock_models_gradient_on_packed_sequences(fake_vllm, checkpoint):
    model = _model()
    sequences, prompts = _sequences()
    total = sum(_stock_logprobs_with_grad(model, seq)[prompt - 1 :].sum() for seq, prompt in zip(sequences, prompts))
    total.backward()
    expected = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    model.zero_grad(set_to_none=True)

    nemotron_h.apply_vllm_aligned_nemotron_h(model, token_chunk_size=8)
    model.model.gradient_checkpointing = checkpoint
    input_ids, labels, positions, cu_seqlens = _packed(sequences, prompts)
    logprobs = model(input_ids, position_ids=positions, labels=labels, dss_compute_logprobs=True,
                     cu_seq_lens_q=cu_seqlens)["logprobs"]  # fmt: skip
    logprobs.sum().backward()
    for name, want in expected.items():
        got = dict(model.named_parameters())[name].grad
        assert got is not None, name
        torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-4, msg=name)


def _stock_logprobs_with_grad(model, ids):
    logits = model(input_ids=ids[None]).logits[0].float()
    return torch.log_softmax(logits[:-1], dim=-1).gather(1, ids[1:, None]).squeeze(1)


def _fake_add_lora_kernel(y, x, served):
    """vLLM's LoRA shrink and expand, exactly: each output slice gains ``x @ A.T @ B.T``."""
    out, offset = y.clone(), 0
    for a, b in served:
        out[:, offset : offset + b.shape[0]] += (x @ a.t()) @ b.t()
        offset += b.shape[0]
    return out


_EXPERTS = ("experts.up_proj", "experts.down_proj")  # PEFT nests down_proj outermost, as vLLM reads it


@pytest.mark.parametrize(
    "targets, checkpoint, parameters",
    [
        (sorted(lora.NEMOTRON_H_TARGETS), False, ()),
        (sorted(lora.NEMOTRON_H_TARGETS), True, ()),
        (["in_proj", "v_proj"], False, ()),
        (sorted(lora.NEMOTRON_H_TARGETS), True, _EXPERTS),
        ([], False, _EXPERTS),
    ],
)
def test_lora_logprobs_and_gradients_are_the_stock_peft_models(
    fake_vllm, monkeypatch, targets, checkpoint, parameters
):
    """With a dense relu2 MLP layer besides the MoE layers, whose shared experts' up/down take the adapter too, and
    ``parameters`` the routed experts'."""
    peft = pytest.importorskip("peft")
    monkeypatch.setattr(lora, "add_lora_kernel", _fake_add_lora_kernel)
    layers = ["mamba", "moe", "attention", "mlp", "mamba", "moe"]
    model = _model(layers_block_type=layers, intermediate_size=40)
    extra = {"target_parameters": list(parameters)} if parameters else {}
    config = peft.LoraConfig(r=4, lora_alpha=6, target_modules=targets, lora_dropout=0.0, init_lora_weights=False,
                             **extra)  # fmt: skip
    torch.manual_seed(7)
    stock = peft.get_peft_model(model, config)
    aligned = copy.deepcopy(stock)
    sequences, prompts = _sequences()
    expected = [_stock_logprobs_with_grad(stock, seq)[prompt - 1 :] for seq, prompt in zip(sequences, prompts)]
    sum(logprobs.sum() for logprobs in expected).backward()

    base = aligned.get_base_model()
    nemotron_h.apply_vllm_aligned_nemotron_h(base, token_chunk_size=8)
    base.model.gradient_checkpointing = checkpoint
    input_ids, labels, positions, cu_seqlens = _packed(sequences, prompts)
    logprobs = base(input_ids, position_ids=positions, labels=labels, dss_compute_logprobs=True,
                    cu_seq_lens_q=cu_seqlens)["logprobs"][0]  # fmt: skip
    for seq, prompt, start, want in zip(sequences, prompts, cu_seqlens.tolist(), expected):
        got = logprobs[start + prompt - 1 : start + seq.numel() - 1]
        torch.testing.assert_close(got, want.detach(), rtol=1e-4, atol=1e-4)
    logprobs.sum().backward()

    stock_grads = {name: p.grad for name, p in stock.named_parameters() if p.grad is not None}
    aligned_grads = {name: p.grad for name, p in aligned.named_parameters() if p.grad is not None}
    assert aligned_grads.keys() == stock_grads.keys() and all("lora_" in name for name in stock_grads)
    if "down_proj" in targets:
        assert any("shared_experts.down_proj" in name for name in stock_grads)
        assert any("mixer.down_proj" in name for name in stock_grads)
    assert not parameters or any(".experts." in name for name in stock_grads)
    for name, want in stock_grads.items():
        torch.testing.assert_close(aligned_grads[name], want, rtol=2e-3, atol=2e-4, msg=name)


def test_lora_targets_are_the_attention_the_mamba_input_projection_and_the_relu2_mlps():
    adapter = {"peft_type": "LORA", "r": 4}
    lora.check_peft_config(
        {**adapter, "target_modules": sorted(lora.NEMOTRON_H_TARGETS)}, lora.NEMOTRON_H_TARGETS, all_linear=False
    )
    for refused in (["out_proj"], ["conv1d"], ["in_proj", "gate"], "all-linear"):
        with pytest.raises(ValueError, match="target_modules among"):
            lora.check_peft_config({**adapter, "target_modules": refused}, lora.NEMOTRON_H_TARGETS, all_linear=False)


def test_a_routed_expert_adapter_covers_both_projections():
    experts = {"peft_type": "LORA", "r": 4, "target_modules": [], "target_parameters": list(_EXPERTS)}
    check = dict(all_linear=False, expert_parameters=lora.NEMOTRON_H_EXPERT_PARAMETERS)
    lora.check_peft_config(experts, lora.NEMOTRON_H_TARGETS, **check)
    with pytest.raises(ValueError, match="together"):
        lora.check_peft_config({**experts, "target_parameters": ["experts.up_proj"]}, lora.NEMOTRON_H_TARGETS, **check)
    with pytest.raises(ValueError, match="routed experts of a MoE model only"):
        lora.check_peft_config(experts, lora.NEMOTRON_H_TARGETS, all_linear=False)


def test_a_routed_expert_adapter_nested_the_other_way_is_refused():
    """vLLM reads PEFT's outermost wrapper as the down projection."""
    factors = (torch.zeros(8, 6), torch.zeros(6, 8), 1.0)
    with pytest.raises(NotImplementedError, match="outermost"):
        lora.expert_lora({"up_proj": factors, "down_proj": factors}, "up_proj", 2, torch.float32, gated=False)


def test_without_dss_compute_logprobs_the_stock_forward_runs(fake_vllm):
    model = _model()
    ids = torch.randint(0, 97, (1, 6))
    with torch.no_grad():
        want = model(input_ids=ids).logits
    nemotron_h.apply_vllm_aligned_nemotron_h(model, token_chunk_size=8)
    with torch.no_grad():
        got = model(input_ids=ids).logits
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"moe_latent_size": 16}, "latent MoE"),
        ({"n_groups": 1}, "n_groups > 1"),
        ({"mlp_hidden_act": "silu"}, "mlp_hidden_act"),
        ({"use_bias": True}, "use_bias"),
    ],
)
def test_check_supported_config_rejects(overrides, message):
    with pytest.raises(ValueError, match=message):
        nemotron_h.check_supported_config(_config(**overrides))


def test_tensor_parallel_is_refused(fake_vllm):
    with pytest.raises(ValueError, match="tensor parallelism 1"):
        nemotron_h.apply_vllm_aligned_nemotron_h(_model(), token_chunk_size=8, tensor_parallel=2)
