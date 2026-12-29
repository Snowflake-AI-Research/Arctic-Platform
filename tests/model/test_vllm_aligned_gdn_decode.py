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

import logging

import pytest
import torch

pytest.importorskip("triton")

from arctic_platform.model.implementations.vllm_aligned import gdn_decode  # noqa: E402


@pytest.fixture
def first_call(monkeypatch):
    monkeypatch.setattr(gdn_decode, "_agrees_with_vllm", None)


def _call(state, vllm_kernel):
    q = torch.zeros(1, 3, 1, 4)
    v = torch.zeros(1, 3, 2, 4)
    a = b = torch.zeros(3, 2)
    return gdn_decode.decode_replay(
        torch.zeros(2), a, b, torch.zeros(2), q, q, v, state, torch.tensor([0, 3]), torch.tensor([1]), vllm_kernel
    )


def _kernel(calls, name, value):
    def kernel(*args):
        state = args[7] if len(args) > 1 else args[0]
        calls.append(name)
        state.fill_(value)
        return torch.full((1, 3, 2, 4), value)

    return kernel


def test_the_first_call_keeps_the_replay_when_it_has_vllms_bits(first_call, monkeypatch):
    calls = []
    monkeypatch.setattr(gdn_decode, "_replay", _kernel(calls, "replay", 1.0))
    state = torch.zeros(2, 2, 4, 4)
    assert torch.equal(_call(state, _kernel(calls, "vllm", 1.0)), torch.ones(1, 3, 2, 4))
    assert calls == ["vllm", "replay"] and gdn_decode._agrees_with_vllm is True

    calls.clear()
    _call(state, _kernel(calls, "vllm", 1.0))
    assert calls == ["replay"]


def test_the_first_call_falls_back_to_vllms_kernel_when_the_bits_differ(first_call, monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(gdn_decode, "_replay", _kernel(calls, "replay", 2.0))
    state = torch.zeros(2, 2, 4, 4)
    with caplog.at_level(logging.WARNING):
        out = _call(state, _kernel(calls, "vllm", 1.0))
    assert torch.equal(out, torch.ones(1, 3, 2, 4)) and torch.equal(state, torch.ones(2, 2, 4, 4))
    assert gdn_decode._agrees_with_vllm is False and "uses vLLM's kernel instead" in caplog.text

    calls.clear()
    _call(state, _kernel(calls, "vllm", 1.0))
    assert calls == ["vllm"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "num_k_heads, num_v_heads, lengths",
    [(16, 32, (700,)), (2, 4, (513, 1)), (16, 32, (1, 37, 300)), (16, 48, tuple(range(1, 70, 3)))],
)
def test_the_replay_has_the_bits_of_vllms_kernel(num_k_heads, num_v_heads, lengths):
    fla_ops = pytest.importorskip("vllm.third_party.flash_linear_attention.ops")
    generator = torch.Generator(device="cuda").manual_seed(0)
    tokens, runs, dim = sum(lengths), len(lengths), 128

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=generator, device="cuda") * scale).to(dtype)

    q, k = randn(1, tokens, num_k_heads, dim, scale=0.5), randn(1, tokens, num_k_heads, dim, scale=0.5)
    v = randn(1, tokens, num_v_heads, dim)
    a, b = randn(tokens, num_v_heads), randn(tokens, num_v_heads)
    A_log, dt_bias = randn(num_v_heads, dtype=torch.float32), randn(num_v_heads)
    state = randn(runs + 1, num_v_heads, dim, dim, scale=0.1, dtype=torch.float32)
    counts = torch.tensor(lengths, dtype=torch.int32)
    cu_seqlens = torch.cat((torch.zeros(1, dtype=torch.int32), torch.cumsum(counts, 0, dtype=torch.int32))).cuda()
    state_indices = torch.zeros((runs, int(counts.max())), dtype=torch.int32)
    for run, length in enumerate(lengths):
        state_indices[run, 0] = state_indices[run, length - 1] = run + 1

    expected_state = state.clone()
    expected, _ = fla_ops.fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=expected_state, inplace_final_state=True,
        cu_seqlens=cu_seqlens, ssm_state_indices=state_indices.cuda(), use_qk_l2norm_in_kernel=True,
    )  # fmt: skip
    slots = torch.arange(1, runs + 1, dtype=torch.int32, device="cuda")
    out = gdn_decode._replay(A_log, a, b, dt_bias, q, k, v, state, cu_seqlens, slots, dim**-0.5)
    assert torch.equal(out, expected.view_as(out))
    assert torch.equal(state, expected_state)
