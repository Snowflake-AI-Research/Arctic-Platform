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
"""Checks for the vLLM-aligned Qwen3 training forward.

Bitwise agreement with a sampler can only be shown on a GPU against vLLM itself. What these tests can show without one
is that the aligned forward computes the stock model's function and that its hand-written backward is that function's
gradient. The CPU tests replace each vLLM kernel with its exact float64 formula, so the aligned forward has to match
stock transformers Qwen3 run one sequence at a time; that checks the fused projection order, the norm placement, the
rotary convention, the packed layout and the paged cache it reads, the LM head and every custom backward. The GPU test
runs the real kernels and checks the property the sampler relies on: a sequence's logprobs do not depend on what else
is packed into the call.
"""

from __future__ import annotations

import copy
import importlib.util
import os

import pytest
import torch
import torch.nn.functional as F

from arctic_platform.model.implementations.vllm_aligned import lora as lora_module
from arctic_platform.model.implementations.vllm_aligned import ops


def _rms(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _causal_attention(query, key, value, scale):
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query, key) * scale
    length = query.shape[0]
    mask = torch.ones(length, length, dtype=torch.bool, device=query.device).triu(1)
    probs = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, value)


class _FakeBatchInvariant:
    @staticmethod
    def linear_batch_invariant(x, weight, bias=None):
        return F.linear(x, weight, bias)

    @staticmethod
    def rms_norm_batch_invariant(x, weight, eps):
        return _rms(x, weight, eps)


class _FakeCustomOps:
    @staticmethod
    def fused_add_rms_norm(inp, residual, weight, eps):
        residual.add_(inp)
        inp.copy_(_rms(residual, weight, eps))

    @staticmethod
    def rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox, rope_dim_offset=0, inverse=False):
        assert is_neox and rope_dim_offset == 0
        cos, sin = cos_sin_cache[positions].to(query.dtype).chunk(2, dim=-1)
        if inverse:
            sin = -sin
        half = head_size // 2
        for tensor in (query, key):
            heads = tensor.view(tensor.shape[0], -1, head_size)
            first, second = heads[..., :half].clone(), heads[..., half:].clone()
            heads[..., :half] = first * cos[:, None] - second * sin[:, None]
            heads[..., half:] = second * cos[:, None] + first * sin[:, None]


class _FakeFaUtils:
    calls: list[dict] = []

    @staticmethod
    def flash_attn_supports_quant_query_input():
        return True

    @staticmethod
    def get_flash_attn_version(head_size=None, **_):
        return 3

    @staticmethod
    def flash_attn_varlen_func(
        *, q, k, v, out, cu_seqlens_q, seqused_k, softmax_scale, causal, block_table, num_splits, **kwargs
    ):
        _FakeFaUtils.calls.append({"num_splits": num_splits, "scheduler_metadata": kwargs["scheduler_metadata"]})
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
    assert causal and torch.equal(cu_q, cu_k)
    bounds = cu_q.tolist()
    return torch.cat(
        [_causal_attention(q[a:b], k[a:b], v[a:b], softmax_scale) for a, b in zip(bounds[:-1], bounds[1:])]
    )


def _fake_token_logprobs(logits, token_ids):
    return torch.log_softmax(logits.float(), dim=-1).gather(1, token_ids[:, None]).squeeze(1)


def _fake_silu_and_mul(out, x):
    half = x.shape[-1] // 2
    out.copy_(F.silu(x[..., :half]) * x[..., half:])


@pytest.fixture(autouse=True)
def _restore_cublaslt_env(monkeypatch):
    """The loader sets ``ops.CUBLASLT_ENV`` for the process; restore it so later CPU tests keep the Triton matmul."""
    monkeypatch.delenv(ops.CUBLASLT_ENV, raising=False)


def _fake_moe_topk(x, logits, top_k, renormalize):
    """vLLM's softmax top-k router, exactly."""
    weights, ids = torch.topk(torch.softmax(logits.double(), dim=-1), top_k, dim=-1)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids.to(torch.int32)


def _expert_update(x, a, b):
    """Each token's ``x @ A.T @ B.T`` with its expert's factors, ``a [tokens, rank, in]`` and ``b [tokens, out, rank]``."""
    return torch.einsum("tor,tr->to", b, torch.einsum("tri,ti->tr", a, x))


def _fake_moe_experts(x, weights, ids, w13, w2, top_k, activation="silu", lora=None):
    """vLLM's fused experts, exactly: each slot's expert SwiGLU MLP scaled by its weight, summed over the slots; with
    ``lora``, each projection's update added after its matmul, as vLLM's LoRA experts add it."""
    out = torch.zeros_like(x)
    for slot in range(top_k):
        expert = ids[:, slot].long()
        gate_up = torch.einsum("th,tih->ti", x, w13[expert])
        if lora is not None:
            updates = [_expert_update(x, a[expert], b[expert]) for a, b in zip(lora[0], lora[1])]
            gate_up = gate_up + torch.cat(updates, dim=-1)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(gate) * up
        down = torch.einsum("ti,thi->th", hidden, w2[expert])
        if lora is not None:
            down = down + _expert_update(hidden, lora[2][expert], lora[3][expert])
        out = out + weights[:, slot : slot + 1].to(x.dtype) * down
    return out


@pytest.fixture
def fake_vllm(monkeypatch):
    monkeypatch.setattr(ops, "_batch_invariant", lambda: _FakeBatchInvariant)
    monkeypatch.setattr(ops, "_custom_ops", lambda: _FakeCustomOps)
    monkeypatch.setattr(ops, "moe_topk", _fake_moe_topk)
    monkeypatch.setattr(ops, "moe_experts", _fake_moe_experts)
    monkeypatch.setattr(ops, "_fa_utils", lambda: _FakeFaUtils)
    monkeypatch.setattr(ops, "_silu_and_mul_kernel", _fake_silu_and_mul)
    monkeypatch.setattr(ops, "_token_logprobs_kernel", _fake_token_logprobs)
    monkeypatch.setattr(ops, "_trainer_flash_attn_varlen_func", lambda: _fake_trainer_flash_attn)
    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    _FakeFaUtils.calls.clear()


def _tiny_qwen3(*, vocab_size=100, dtype=torch.float64, device="cpu", tie_word_embeddings=False, arch="qwen3",
                moe_intermediate=16):  # fmt: skip
    """A tiny Qwen3; with ``arch="qwen2"`` a tiny Qwen2 (q/k/v biases, made nonzero here, and no q/k norms); with
    ``arch="qwen3_moe"`` a tiny Qwen3-MoE (4 experts, 2 per token, the router made nonzero here)."""
    from transformers import Qwen2Config
    from transformers import Qwen2ForCausalLM
    from transformers import Qwen3Config
    from transformers import Qwen3ForCausalLM
    from transformers import Qwen3MoeConfig
    from transformers import Qwen3MoeForCausalLM

    torch.manual_seed(0)
    dims = dict(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
    )
    if arch == "qwen2":
        config, model_class = Qwen2Config(**dims), Qwen2ForCausalLM
    elif arch == "qwen3_moe":
        moe = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=moe_intermediate, norm_topk_prob=True)
        config, model_class = Qwen3MoeConfig(head_dim=8, **moe, **dims), Qwen3MoeForCausalLM
    else:
        config, model_class = Qwen3Config(head_dim=8, **dims), Qwen3ForCausalLM
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"  # the grouped-mm experts take no float64
    model = model_class(config).to(dtype=dtype, device=device)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.add_(0.1 * torch.randn_like(parameter))
            elif name.endswith("proj.bias") or name.endswith("mlp.gate.weight"):
                parameter.copy_(0.1 * torch.randn_like(parameter))
    return model


def _packed(sequences, *, device="cpu"):
    """Packed ``[1, T]`` input ids, positions and next-token labels; the last token of each sequence is ignored."""
    input_ids = torch.cat(sequences).unsqueeze(0).to(device)
    position_ids = torch.cat([torch.arange(len(sequence)) for sequence in sequences]).unsqueeze(0).to(device)
    labels = (
        torch.cat([torch.cat((sequence[1:], torch.tensor([-100]))) for sequence in sequences]).unsqueeze(0).to(device)
    )
    return input_ids, position_ids, labels


def _stock_logprobs(model, sequences):
    """Per-token logprobs of each sequence run on its own through the stock forward, concatenated."""
    pieces = []
    for sequence in sequences:
        logits = model(input_ids=sequence.unsqueeze(0)).logits[0]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        targets = torch.cat((sequence[1:], sequence.new_tensor([0])))
        picked = logprobs.gather(1, targets[:, None]).squeeze(1)
        pieces.append(torch.cat((picked[:-1], picked.new_zeros(1))))
    return torch.cat(pieces)


def _sequences(vocab_size):
    torch.manual_seed(1)
    return [torch.randint(0, vocab_size, (length,)) for length in (5, 17, 1, 9)]


def _relative_error(actual, expected):
    return float((actual - expected).abs().max() / expected.abs().max().clamp_min(1e-12))


@pytest.mark.parametrize(
    "vocab_size, tie, arch",
    [(100, False, "qwen3"), (128, True, "qwen3"), (100, False, "qwen2"), (100, False, "qwen3_moe")],
)
def test_aligned_forward_computes_the_stock_model_on_packed_sequences(fake_vllm, vocab_size, tie, arch):
    from arctic_platform.model.implementations.vllm_aligned.qwen3 import apply_vllm_aligned

    stock = _tiny_qwen3(vocab_size=vocab_size, tie_word_embeddings=tie, arch=arch)
    aligned = copy.deepcopy(stock)
    apply_vllm_aligned(aligned, kv_block_size=4, token_chunk_size=7)
    sequences = _sequences(vocab_size)
    input_ids, position_ids, labels = _packed(sequences)

    logprobs = aligned(input_ids=input_ids, position_ids=position_ids, labels=labels, dss_compute_logprobs=True)
    expected = _stock_logprobs(stock, sequences)

    assert logprobs["logprobs"].shape == (1, input_ids.shape[1])
    assert _relative_error(logprobs["logprobs"][0].double(), expected.double()) < 1e-5
    assert _FakeFaUtils.calls and all(call["num_splits"] == 1 for call in _FakeFaUtils.calls)
    assert all(call["scheduler_metadata"] is None for call in _FakeFaUtils.calls)


@pytest.mark.parametrize("arch", ["qwen3", "qwen2", "qwen3_moe"])
def test_aligned_backward_is_the_gradient_of_the_stock_model(fake_vllm, arch):
    from arctic_platform.model.implementations.vllm_aligned.qwen3 import apply_vllm_aligned

    stock = _tiny_qwen3(arch=arch)
    aligned = copy.deepcopy(stock)
    apply_vllm_aligned(aligned, kv_block_size=4, token_chunk_size=5)
    sequences = _sequences(stock.config.vocab_size)
    input_ids, position_ids, labels = _packed(sequences)
    torch.manual_seed(2)
    token_weights = torch.randn(input_ids.shape[1], dtype=torch.float64)

    out = aligned(input_ids=input_ids, position_ids=position_ids, labels=labels, dss_compute_logprobs=True)
    (out["logprobs"][0].double() * token_weights).sum().backward()
    (_stock_logprobs(stock, sequences).double() * token_weights).sum().backward()

    stock_grads = dict(stock.named_parameters())
    for name, parameter in aligned.named_parameters():
        expected = stock_grads[name].grad
        assert parameter.grad is not None, name
        assert _relative_error(parameter.grad, expected) < 1e-4, name


@pytest.mark.parametrize("arch", ["qwen3", "qwen2", "qwen3_moe"])
def test_gradient_checkpointing_reruns_each_layer_once_in_the_backward(fake_vllm, monkeypatch, arch):
    from arctic_platform.model.implementations.vllm_aligned.qwen3 import apply_vllm_aligned

    model = _tiny_qwen3(arch=arch)
    apply_vllm_aligned(model, kv_block_size=4, token_chunk_size=5)
    input_ids, position_ids, labels = _packed(_sequences(model.config.vocab_size))
    attention, calls = ops.paged_attention, []
    monkeypatch.setattr(ops, "paged_attention", lambda *args, **kwargs: calls.append(1) or attention(*args, **kwargs))

    def run():
        calls.clear()
        model.zero_grad()
        out = model(input_ids=input_ids, position_ids=position_ids, labels=labels, dss_compute_logprobs=True)
        forward_calls = len(calls)
        out["logprobs"].double().sum().backward()
        return forward_calls, len(calls), out["logprobs"].detach(), [p.grad.clone() for p in model.parameters()]

    num_layers = len(model.model.layers)
    model.train()
    forward_calls, total_calls, logprobs, grads = run()
    assert (forward_calls, total_calls) == (num_layers, num_layers)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    forward_calls, total_calls, checkpointed_logprobs, checkpointed_grads = run()
    assert (forward_calls, total_calls) == (num_layers, 2 * num_layers)
    assert torch.equal(checkpointed_logprobs, logprobs)
    assert all(torch.equal(a, b) for a, b in zip(checkpointed_grads, grads, strict=True))


def test_a_sequence_scores_the_same_alone_and_packed(fake_vllm):
    from arctic_platform.model.implementations.vllm_aligned.qwen3 import apply_vllm_aligned

    model = _tiny_qwen3()
    apply_vllm_aligned(model, kv_block_size=4)
    sequences = _sequences(model.config.vocab_size)
    alone_ids, alone_positions, alone_labels = _packed(sequences[1:2])
    packed_ids, packed_positions, packed_labels = _packed(sequences)
    start = len(sequences[0])

    alone = model(input_ids=alone_ids, position_ids=alone_positions, labels=alone_labels, dss_compute_logprobs=True)
    packed = model(
        input_ids=packed_ids, position_ids=packed_positions, labels=packed_labels, dss_compute_logprobs=True
    )

    torch.testing.assert_close(
        packed["logprobs"][0, start : start + len(sequences[1])], alone["logprobs"][0], rtol=1e-12, atol=1e-12
    )


class _SavedTensors:
    def __init__(self, *tensors):
        self.saved_tensors = tensors


@pytest.mark.parametrize("activation", ["silu_and_mul", "relu_squared"])
def test_the_mlp_activation_backward_in_row_pieces_is_the_whole_one(monkeypatch, activation):
    torch.manual_seed(0)
    x = torch.randn(2, 7, 8, dtype=torch.bfloat16)
    if activation == "silu_and_mul":
        function, grad = ops._SiluAndMul, torch.randn(2, 7, 4, dtype=torch.bfloat16)
        reference = lambda x: F.silu(x[..., :4]) * x[..., 4:]  # noqa: E731
    else:
        function, grad = ops._ReluSquared, torch.randn(2, 7, 8, dtype=torch.bfloat16)
        reference = lambda x: F.relu(x) ** 2  # noqa: E731

    monkeypatch.setattr(ops, "_BACKWARD_ROWS", 3)
    pieces = function.backward(_SavedTensors(x), grad)
    monkeypatch.setattr(ops, "_BACKWARD_ROWS", 1 << 20)
    whole = function.backward(_SavedTensors(x), grad)
    x32 = x.float().requires_grad_(True)
    reference(x32).backward(grad.float())

    assert pieces.shape == x.shape and pieces.dtype == x.dtype
    assert torch.equal(pieces, whole)
    torch.testing.assert_close(pieces.float(), x32.grad, rtol=1e-2, atol=1e-2)


def test_packed_layout_gives_each_sequence_its_own_pages():
    position_ids = torch.cat([torch.arange(n) for n in (5, 17, 1)]).unsqueeze(0)

    layout = ops.PackedLayout.build(position_ids, block_size=4)

    assert layout.cu_seqlens.tolist() == [0, 5, 22, 23]
    assert layout.seq_lens.tolist() == [5, 17, 1]
    assert layout.max_seqlen == 17
    assert layout.num_blocks == 2 + 5 + 1
    assert layout.block_table.tolist() == [[0, 1, 0, 0, 0], [2, 3, 4, 5, 6], [7, 0, 0, 0, 0]]
    expected_slots = list(range(0, 5)) + list(range(8, 25)) + [28]
    assert layout.slots.tolist() == expected_slots


def test_packed_layout_starts_a_sequence_at_each_row_of_a_batch():
    position_ids = torch.tensor([[0, 1, 2], [3, 4, 5]])

    layout = ops.PackedLayout.build(position_ids, block_size=16)

    assert layout.cu_seqlens.tolist() == [0, 3, 6]


def test_the_trainer_environment_must_not_disable_batch_invariance(monkeypatch):
    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "0")
    with pytest.raises(RuntimeError, match="needs it set to 1"):
        ops.require_batch_invariant_env()

    monkeypatch.delenv(ops.BATCH_INVARIANT_ENV)
    ops.require_batch_invariant_env()
    assert ops.os.environ[ops.BATCH_INVARIANT_ENV] == "1"


def _saved_tiny_qwen3(path, *, vocab_size=128, arch="qwen3"):
    model = _tiny_qwen3(vocab_size=vocab_size, dtype=torch.bfloat16, arch=arch)
    model.save_pretrained(path)
    return path


def _spec(path, **patches):
    from arctic_platform.model.config import ModelSpec
    from arctic_platform.model.config import Patches

    lm_head = patches.pop("lm_head", {"token_chunk_size": 8, "vocab_chunk_size": 64})
    return ModelSpec(
        model_path_or_name=str(path),
        loader="huggingface",
        dtype=patches.pop("dtype", "bfloat16"),
        attn_implementation="eager",
        loader_options={"vllm_aligned": True},
        patches=Patches(lm_head=lm_head, **patches),
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"liger": True}, "remove liger"),
        ({"compile": {}}, "remove compile"),
        ({"lm_head": None}, "needs patches.lm_head.token_chunk_size"),
        ({"dtype": "float32"}, "requires dtype bfloat16"),
        ({"peft": {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"], "lora_dropout": 0.05}}, "no dropout"),
        ({"peft": {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"], "use_dora": True}}, "use_dora"),
        ({"peft": {"peft_type": "LORA", "r": 4, "target_modules": ["embed_tokens"]}}, "target_modules among"),
        ({"peft": {"peft_type": "LORA", "r": 4, "target_modules": "q_proj|v_proj"}}, "target_modules among"),
        ({"peft": {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"], "bias": "all"}}, "bias='none'"),
        ({"peft": {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"], "use_rslora": True}}, "use_rslora"),
        (
            {"peft": {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"], "target_parameters": ["mlp.weight"]}},
            "routed experts of a MoE model only",
        ),
    ],
)
def test_the_loader_refuses_what_the_aligned_forward_cannot_honour(tmp_path, monkeypatch, overrides, message):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    path = _saved_tiny_qwen3(tmp_path)
    with pytest.raises(ValueError, match=message):
        load_huggingface(LoaderContext(spec=_spec(path, **overrides)))


def test_the_loader_refuses_a_model_type_it_does_not_reproduce(tmp_path, monkeypatch):
    from transformers import LlamaConfig

    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    LlamaConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=1, intermediate_size=48).save_pretrained(
        tmp_path
    )
    with pytest.raises(ValueError, match="supports model types"):
        load_huggingface(LoaderContext(spec=_spec(tmp_path)))


def test_the_loader_installs_the_aligned_forward_and_owns_the_lm_head_patch(tmp_path, monkeypatch):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    monkeypatch.delenv(ops.CUBLASLT_ENV, raising=False)  # restored after the test: the loader sets it
    path = _saved_tiny_qwen3(tmp_path)
    loaded = load_huggingface(LoaderContext(spec=_spec(path)))

    assert os.environ[ops.CUBLASLT_ENV] == "1"  # the matching sampler's cuBLASLt linears
    assert loaded.applied_patches == frozenset({"lm_head"})
    assert loaded.model._vllm_aligned is True
    assert loaded.model._vllm_aligned_token_chunk_size == 8
    assert loaded.model._vllm_aligned_lm_head_fp32 is False
    stock_keys = set(_tiny_qwen3(vocab_size=128).state_dict())
    assert set(loaded.model.state_dict()) == stock_keys


def test_lm_head_fp32_selects_the_fp32_head(tmp_path, monkeypatch):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    path = _saved_tiny_qwen3(tmp_path)
    lm_head = {"fp32": True, "token_chunk_size": 8, "vocab_chunk_size": 64}
    loaded = load_huggingface(LoaderContext(spec=_spec(path, lm_head=lm_head)))
    assert loaded.model._vllm_aligned_lm_head_fp32 is True


def test_the_loader_accepts_a_lora_adapter_the_sampler_serves_as_the_forward_computes_it(tmp_path, monkeypatch):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    path = _saved_tiny_qwen3(tmp_path)
    peft = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": "all-linear", "lora_dropout": 0.0}
    assert load_huggingface(LoaderContext(spec=_spec(path, peft=peft))).model._vllm_aligned is True


@pytest.mark.parametrize("target_modules", ["all-linear", ["q_proj", "gate"], ["q_proj", "down_proj"]])
def test_lora_on_a_moe_model_refuses_the_router_and_the_experts(tmp_path, monkeypatch, target_modules):
    """PEFT puts ``down_proj`` (and ``gate_proj``, ``up_proj``) on Qwen3-MoE's fused routed experts."""
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    path = _saved_tiny_qwen3(tmp_path, arch="qwen3_moe")
    peft = {"peft_type": "LORA", "r": 4, "target_modules": target_modules}
    with pytest.raises(ValueError, match="target_modules among"):
        load_huggingface(LoaderContext(spec=_spec(path, peft=peft)))


def test_a_routed_expert_adapter_needs_both_projections(tmp_path, monkeypatch):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    path = _saved_tiny_qwen3(tmp_path, arch="qwen3_moe")
    peft = {"peft_type": "LORA", "r": 4, "target_modules": [], "target_parameters": ["experts.gate_up_proj"]}
    with pytest.raises(ValueError, match="together"):
        load_huggingface(LoaderContext(spec=_spec(path, peft=peft)))


def test_the_loader_accepts_a_routed_expert_adapter(tmp_path, monkeypatch):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    path = _saved_tiny_qwen3(tmp_path, arch="qwen3_moe")
    peft = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj"],
            "target_parameters": ["experts.gate_up_proj", "experts.down_proj"]}  # fmt: skip
    assert load_huggingface(LoaderContext(spec=_spec(path, peft=peft))).model._vllm_aligned is True


def test_the_loader_accepts_a_lora_adapter_on_a_moe_models_attention(tmp_path, monkeypatch):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    path = _saved_tiny_qwen3(tmp_path, arch="qwen3_moe")
    peft = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
    assert load_huggingface(LoaderContext(spec=_spec(path, peft=peft))).model._vllm_aligned is True


def test_lora_with_a_tensor_parallel_sampler_is_refused(tmp_path, monkeypatch):
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    spec = _spec(_saved_tiny_qwen3(tmp_path), peft={"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"]})
    spec = spec.model_copy(update={"loader_options": {"vllm_aligned": True, "vllm_aligned_tensor_parallel": 2}})
    with pytest.raises(ValueError, match="tensor parallelism 1 only"):
        load_huggingface(LoaderContext(spec=spec))


def _fake_add_lora_kernel(y, x, served):
    """vLLM's shrink and expand, exactly: each output slice gains ``x @ A.T @ B.T``."""
    out, offset = y.clone(), 0
    for a, b in served:
        out[:, offset : offset + b.shape[0]] += (x @ a.t()) @ b.t()
        offset += b.shape[0]
    return out


def _tiny_qwen3_with_lora(target_modules, arch="qwen3", target_parameters=()):
    """A tiny Qwen3 under a PEFT LoRA adapter whose A and B are both random (PEFT starts B at zero). Its experts'
    intermediate size, 12, keeps a routed-expert adapter's factors from fitting transposed."""
    peft = pytest.importorskip("peft")
    extra = {"target_parameters": list(target_parameters)} if target_parameters else {}
    config = peft.LoraConfig(r=4, lora_alpha=6, target_modules=target_modules, lora_dropout=0.0,
                             init_lora_weights=False, **extra)  # fmt: skip
    torch.manual_seed(3)
    return peft.get_peft_model(_tiny_qwen3(arch=arch, moe_intermediate=12), config)


# PEFT nests the wrappers in list order; vLLM reads the outermost one as the down projection.
_EXPERT_PARAMETERS = ("experts.gate_up_proj", "experts.down_proj")


@pytest.mark.parametrize(
    "targets, arch, parameters",
    [
        (sorted(lora_module.DENSE_TARGETS), "qwen3", ()),
        (["q_proj", "v_proj", "down_proj"], "qwen3", ()),
        (sorted(lora_module.QWEN3_MOE_TARGETS), "qwen3_moe", ()),
        (sorted(lora_module.QWEN3_MOE_TARGETS), "qwen3_moe", _EXPERT_PARAMETERS),
        ([], "qwen3_moe", _EXPERT_PARAMETERS),
    ],
)
def test_the_aligned_forward_adds_the_adapter_as_the_stock_peft_model_does(
    fake_vllm, monkeypatch, targets, arch, parameters
):
    from arctic_platform.model.implementations.vllm_aligned.qwen3 import apply_vllm_aligned

    monkeypatch.setattr(lora_module, "add_lora_kernel", _fake_add_lora_kernel)
    stock = _tiny_qwen3_with_lora(targets, arch, parameters)
    aligned = copy.deepcopy(stock)
    apply_vllm_aligned(aligned.get_base_model(), kv_block_size=4, token_chunk_size=7)
    sequences = _sequences(stock.config.vocab_size)
    input_ids, position_ids, labels = _packed(sequences)
    torch.manual_seed(2)
    token_weights = torch.randn(input_ids.shape[1], dtype=torch.float64)

    out = aligned.get_base_model()(
        input_ids=input_ids, position_ids=position_ids, labels=labels, dss_compute_logprobs=True
    )
    expected = _stock_logprobs(stock, sequences)
    assert _relative_error(out["logprobs"][0].double(), expected.double()) < 1e-5

    (out["logprobs"][0].double() * token_weights).sum().backward()
    (expected.double() * token_weights).sum().backward()
    stock_grads = dict(stock.named_parameters())
    trained = [(name, p) for name, p in aligned.named_parameters() if p.requires_grad]
    assert trained and all("lora_" in name for name, _ in trained)
    assert not parameters or any(".experts." in name for name, _ in trained)
    for name, parameter in trained:
        assert parameter.grad is not None, name
        assert _relative_error(parameter.grad, stock_grads[name].grad) < 1e-4, name


def test_the_served_factors_are_cast_to_the_model_dtype_then_scaled():
    torch.manual_seed(0)
    a, b = torch.randn(4, 8), torch.randn(6, 4)
    served_a, served_b = lora_module._served(a, b, 0.37, torch.bfloat16)
    assert torch.equal(served_a, a.to(torch.bfloat16))
    assert torch.equal(served_b, b.to(torch.bfloat16) * 0.37)


def test_the_adapter_backward_in_row_pieces_is_the_whole_one(monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(7, 8, dtype=torch.float64, requires_grad=True)
    factors = [torch.randn(4, 8, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    factors = [factors[0], torch.randn(5, 4, dtype=torch.float64, requires_grad=True),
               factors[1], torch.randn(3, 4, dtype=torch.float64, requires_grad=True)]  # fmt: skip
    monkeypatch.setattr(lora_module, "add_lora_kernel", _fake_add_lora_kernel)
    grad = torch.randn(7, 8, dtype=torch.float64)

    def gradients(rows):
        monkeypatch.setattr(lora_module, "_BACKWARD_ROWS", rows)
        for tensor in (x, *factors):
            tensor.grad = None
        lora_module._AddLoRA.apply(torch.zeros(7, 8, dtype=torch.float64), x, (0.5, 2.0), *factors).backward(grad)
        return [tensor.grad.clone() for tensor in (x, *factors)]

    # The backward computes in fp32, so pieces sum A's and B's gradients over rows in another order.
    whole, pieces = gradients(1 << 20), gradients(3)
    for a, b in zip(whole, pieces):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    expected = torch.cat(
        [(x @ factors[0].t()) @ (factors[1] * 0.5).t(), (x @ factors[2].t()) @ (factors[3] * 2.0).t()], -1
    )
    reference = torch.autograd.grad((expected * grad).sum(), (x, *factors))
    for actual, wanted in zip(whole, reference):
        torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-5)


_HAS_CUDA_AND_VLLM = torch.cuda.is_available() and importlib.util.find_spec("vllm") is not None


@pytest.mark.integration
@pytest.mark.gpu_serial
@pytest.mark.skipif(not _HAS_CUDA_AND_VLLM, reason="needs CUDA and vLLM")
def test_real_kernels_score_a_sequence_bitwise_the_same_alone_and_packed(monkeypatch):
    """With vLLM's kernels, a sequence's logprobs and the stock model's agree, and packing changes no bit."""
    from transformers import Qwen3Config
    from transformers import Qwen3ForCausalLM

    from arctic_platform.model.implementations.vllm_aligned.qwen3 import apply_vllm_aligned

    monkeypatch.setenv(ops.BATCH_INVARIANT_ENV, "1")
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=1024,
    )
    config._attn_implementation = "eager"
    stock = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.float32)
    aligned = copy.deepcopy(stock).to(torch.bfloat16)
    apply_vllm_aligned(aligned)
    sequences = [torch.randint(0, 512, (length,)) for length in (33, 200, 7)]
    alone = _packed(sequences[1:2], device="cuda")
    packed = _packed(sequences, device="cuda")

    def score(inputs):
        input_ids, position_ids, labels = inputs
        return aligned(input_ids=input_ids, position_ids=position_ids, labels=labels, dss_compute_logprobs=True)[
            "logprobs"
        ][0]

    alone_logprobs = score(alone)
    packed_logprobs = score(packed)
    start = len(sequences[0])
    assert torch.equal(packed_logprobs[start : start + len(sequences[1])], alone_logprobs)

    with torch.no_grad():
        reference = _stock_logprobs(stock, [sequence.cuda() for sequence in sequences[1:2]])
    assert float((alone_logprobs - reference).abs().max()) < 5e-2

    alone_logprobs.sum().backward()
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) for parameter in aligned.parameters()
    )
