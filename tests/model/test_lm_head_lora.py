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
"""CPU unit tests for LoRA adapters targeting ``lm_head`` across Prime MoE and dense chunked heads."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model

from arctic_platform.model.implementations.gpu.lm_head import enable_chunked_lm_head_logprobs
from arctic_platform.model.implementations.gpu.lm_head import enable_fp32_lm_head
from arctic_platform.model.implementations.gpu.packing import IGNORE_INDEX
from arctic_platform.model.implementations.moe.layers.lm_head import FusedCrossEntropyOutputLinear
from arctic_platform.model.implementations.moe.layers.lm_head import FusedOutputLinear
from arctic_platform.model.implementations.moe.layers.lm_head import QuackFusedCrossEntropyOutputLinear
from arctic_platform.model.implementations.moe.layers.lm_head import VanillaOutputLinear
from arctic_platform.model.implementations.moe.layers.lm_head import inject_prime_lm_head
from arctic_platform.model.patches.peft import peft_targets_lm_head
from arctic_platform.model.weight_export import iter_lora_weights
from arctic_platform.model.weight_export import save_peft_adapters


class _TinyBackbone(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, input_ids=None, inputs_embeds=None, position_ids=None, **kwargs):
        del input_ids, position_ids, kwargs
        return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))


class _TinyConfig(SimpleNamespace):
    def get(self, key: str, default=None):
        return getattr(self, key, default)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class _TinyCausalLM(nn.Module):
    def __init__(
        self,
        hidden_size: int = 16,
        vocab_size: int = 37,
        *,
        lm_head_bias: bool = False,
        softcap: float | None = None,
    ):
        super().__init__()
        self.config = _TinyConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            final_logit_softcapping=softcap,
            tie_word_embeddings=False,
        )
        self.model = _TinyBackbone(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=lm_head_bias)

    def forward(self, input_ids=None, inputs_embeds=None, labels=None, logits_to_keep=0, **kwargs):
        del kwargs
        hidden = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds).last_hidden_state
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            hidden = hidden[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden)
        if self.config.final_logit_softcapping:
            sc = self.config.final_logit_softcapping
            logits = torch.tanh(logits / sc) * sc
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE_INDEX)
        return SimpleNamespace(logits=logits, loss=loss)


def _init_nonzero_lora(module: nn.Module, *, seed: int = 123) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if ".lora_A." in name or ".lora_B." in name:
                param.copy_(torch.randn(param.shape, generator=g, dtype=param.dtype) * 0.25)


def _dense_reference_logits(
    hidden: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    *,
    base_bias: torch.Tensor | None = None,
    lora_b_bias: torch.Tensor | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    logits = F.linear(hidden.float(), base_weight.float(), base_bias.float() if base_bias is not None else None)
    z = F.linear(hidden.float(), lora_a.float()) * scaling
    b_bias = lora_b_bias.float() * scaling if lora_b_bias is not None else None
    logits = logits + F.linear(z, lora_b.float(), b_bias)
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


@pytest.mark.parametrize("fp32_lm_head", [False, True])
@pytest.mark.parametrize("lora_bias", [False, True])
@pytest.mark.parametrize("use_rslora", [False, True])
def test_prime_fused_output_linear_lora_forward_and_backward_parity(fp32_lm_head, lora_bias, use_rslora):
    torch.manual_seed(7)
    b, s, h, v, r = 2, 5, 16, 41, 4
    model = _TinyCausalLM(hidden_size=h, vocab_size=v)
    inject_prime_lm_head(model, chunk_size=3, fp32_lm_head=fp32_lm_head)
    assert isinstance(model.lm_head, FusedOutputLinear)

    peft_model = get_peft_model(
        model,
        LoraConfig(r=r, lora_alpha=8, target_modules=["lm_head"], lora_bias=lora_bias, use_rslora=use_rslora),
    )
    _init_nonzero_lora(peft_model)

    hidden = torch.randn(b, s, h, requires_grad=True)
    labels = torch.randint(0, v, (b, s))
    temperature = torch.rand(b, s) * 0.7 + 0.5
    grad_out = torch.randn(b, s)

    lm_head = peft_model.base_model.model.lm_head
    out = lm_head(hidden, labels, temperature=temperature)
    (out["logprobs"] * grad_out).sum().backward()

    # Base weight is frozen: no gradient should be allocated for it.
    assert lm_head.base_layer.weight.grad is None
    assert lm_head.lora_A["default"].weight.grad is not None
    assert lm_head.lora_B["default"].weight.grad is not None
    if lora_bias:
        assert lm_head.lora_B["default"].bias.grad is not None

    # Reference computation via explicit dense logits.
    h_ref = hidden.detach().clone().requires_grad_(True)
    a_ref = lm_head.lora_A["default"].weight.detach().clone().requires_grad_(True)
    b_ref = lm_head.lora_B["default"].weight.detach().clone().requires_grad_(True)
    b_bias_ref = lm_head.lora_B["default"].bias.detach().clone().requires_grad_(True) if lora_bias else None
    scaling = lm_head.scaling["default"]

    logits_ref = _dense_reference_logits(
        h_ref,
        lm_head.base_layer.weight.detach(),
        a_ref,
        b_ref,
        scaling,
        lora_b_bias=b_bias_ref,
    )
    scaled_ref = logits_ref / temperature.unsqueeze(-1)
    log_probs_all = F.log_softmax(scaled_ref, dim=-1)
    probs_all = log_probs_all.exp()
    logprobs_ref = log_probs_all.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    entropy_ref = -(probs_all * log_probs_all).sum(dim=-1)
    (logprobs_ref * grad_out).sum().backward()

    torch.testing.assert_close(out["logprobs"], logprobs_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out["entropy"], entropy_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.lora_A["default"].weight.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.lora_B["default"].weight.grad, b_ref.grad, rtol=1e-5, atol=1e-5)
    if lora_bias:
        torch.testing.assert_close(lm_head.lora_B["default"].bias.grad, b_bias_ref.grad, rtol=1e-5, atol=1e-5)


def test_prime_fused_output_linear_lora_bf16_with_fp32_head():
    torch.manual_seed(11)
    b, s, h, v, r = 2, 4, 16, 35, 4
    model = _TinyCausalLM(hidden_size=h, vocab_size=v).to(torch.bfloat16)
    inject_prime_lm_head(model, chunk_size=2, fp32_lm_head=True)
    peft_model = get_peft_model(model, LoraConfig(r=r, lora_alpha=8, target_modules=["lm_head"]))
    _init_nonzero_lora(peft_model)

    hidden = torch.randn(b, s, h, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, v, (b, s))
    grad_out = torch.randn(b, s)

    lm_head = peft_model.base_model.model.lm_head
    out = lm_head(hidden, labels)
    (out["logprobs"] * grad_out).sum().backward()

    h_ref = hidden.detach().clone().requires_grad_(True)
    a_ref = lm_head.lora_A["default"].weight.detach().clone().requires_grad_(True)
    b_ref = lm_head.lora_B["default"].weight.detach().clone().requires_grad_(True)
    logits_ref = _dense_reference_logits(
        h_ref,
        lm_head.base_layer.weight.detach(),
        a_ref,
        b_ref,
        lm_head.scaling["default"],
    )
    logprobs_ref = F.log_softmax(logits_ref, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    (logprobs_ref * grad_out).sum().backward()

    torch.testing.assert_close(out["logprobs"], logprobs_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hidden.grad.float(), h_ref.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lm_head.lora_A["default"].weight.grad, a_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lm_head.lora_B["default"].weight.grad, b_ref.grad, rtol=1e-4, atol=1e-4)


def test_prime_fused_output_linear_lora_merge_unmerge_disable_and_group_ids():
    torch.manual_seed(17)
    b, s, h, v, r = 2, 4, 12, 29, 4
    model = _TinyCausalLM(hidden_size=h, vocab_size=v)
    inject_prime_lm_head(model, chunk_size=2, fp32_lm_head=True)
    peft_model = get_peft_model(model, LoraConfig(r=r, lora_alpha=8, target_modules=["lm_head"]))
    _init_nonzero_lora(peft_model)

    inputs_embeds = torch.randn(b, s, h)
    labels = torch.randint(0, v, (b, s))
    group_token_ids = torch.randint(0, v, (b, s, 3))

    out_unmerged = peft_model(inputs_embeds=inputs_embeds, labels=labels, group_token_ids=group_token_ids)
    assert "group_log_probs" in out_unmerged
    assert out_unmerged["group_log_probs"].shape == (b, s, 4)

    # Merged output must match unmerged exactly (no double-counting).
    peft_model.merge_adapter()
    out_merged = peft_model(inputs_embeds=inputs_embeds, labels=labels, group_token_ids=group_token_ids)
    torch.testing.assert_close(out_merged["logprobs"], out_unmerged["logprobs"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_merged["group_log_probs"], out_unmerged["group_log_probs"], rtol=1e-5, atol=1e-5)

    # Unmerge restores exact parity.
    peft_model.unmerge_adapter()
    out_reunmerged = peft_model(inputs_embeds=inputs_embeds, labels=labels, group_token_ids=group_token_ids)
    torch.testing.assert_close(out_reunmerged["logprobs"], out_unmerged["logprobs"], rtol=1e-5, atol=1e-5)

    # Disabled adapter matches pure base weight and differs from adapted output.
    with peft_model.disable_adapter():
        out_disabled = peft_model(inputs_embeds=inputs_embeds, labels=labels)
    assert not torch.allclose(out_disabled["logprobs"], out_unmerged["logprobs"])

    hidden = peft_model.base_model.model.model(inputs_embeds=inputs_embeds).last_hidden_state
    base_logits = F.linear(hidden.float(), peft_model.base_model.model.lm_head.base_layer.weight.float())
    base_logprobs = F.log_softmax(base_logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(out_disabled["logprobs"], base_logprobs, rtol=1e-5, atol=1e-5)


def test_prime_fused_output_linear_lora_multi_adapter_and_action_masks():
    torch.manual_seed(23)
    b, s, h, v = 1, 4, 12, 23
    model = _TinyCausalLM(hidden_size=h, vocab_size=v)
    inject_prime_lm_head(model, chunk_size=2, fp32_lm_head=True)
    peft_model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["lm_head"]))
    peft_model.add_adapter("second", LoraConfig(r=3, lora_alpha=6, target_modules=["lm_head"]))
    peft_model.base_model.set_adapter(["default", "second"])
    _init_nonzero_lora(peft_model, seed=99)

    hidden = torch.randn(b, s, h, requires_grad=True)
    labels = torch.tensor([[1, 2, 3, 4]])
    action_masks = {
        "seq_len": s,
        "vocab_size": v,
        "positions": [1, 3],
        "set_indices": [0, 1],
        "set_modes_allow": [True, True],
        "set_offsets": [0, 2, 4],
        "token_ids": [1, 5, 3, 7],
    }

    lm_head = peft_model.base_model.model.lm_head
    out = lm_head(hidden, labels, action_masks=action_masks)
    out["logprobs"].sum().backward()

    h_ref = hidden.detach().clone().requires_grad_(True)
    logits_ref = F.linear(h_ref.float(), lm_head.base_layer.weight.detach().float())
    adapter_refs = {}
    for name in ("default", "second"):
        a_ref = lm_head.lora_A[name].weight.detach().clone().requires_grad_(True)
        b_ref = lm_head.lora_B[name].weight.detach().clone().requires_grad_(True)
        adapter_refs[name] = (a_ref, b_ref)
        logits_ref = logits_ref + F.linear(F.linear(h_ref.float(), a_ref) * lm_head.scaling[name], b_ref)

    masked_logits = logits_ref.clone()
    for pos, allowed in ((0, [1, 5]), (2, [3, 7])):
        row_mask = torch.full((v,), float("-inf"))
        row_mask[allowed] = 0.0
        masked_logits[0, pos] = masked_logits[0, pos] + row_mask
    logprobs_ref = F.log_softmax(masked_logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    logprobs_ref.sum().backward()

    torch.testing.assert_close(out["logprobs"], logprobs_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    for name, (a_ref, b_ref) in adapter_refs.items():
        torch.testing.assert_close(lm_head.lora_A[name].weight.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(lm_head.lora_B[name].weight.grad, b_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("fp32_lm_head", [False, True])
def test_prime_vanilla_output_linear_lora_parity(fp32_lm_head):
    torch.manual_seed(31)
    b, s, h, v, r = 2, 3, 12, 25, 4
    model = _TinyCausalLM(hidden_size=h, vocab_size=v)
    inject_prime_lm_head(model, chunk_size=None, fp32_lm_head=fp32_lm_head)
    assert isinstance(model.lm_head, VanillaOutputLinear)

    peft_model = get_peft_model(model, LoraConfig(r=r, lora_alpha=8, target_modules=["lm_head"]))
    _init_nonzero_lora(peft_model)

    hidden = torch.randn(b, s, h, requires_grad=True)
    grad_out = torch.randn(b, s, v)
    lm_head = peft_model.base_model.model.lm_head
    out = lm_head(hidden)
    (out["logits"] * grad_out).sum().backward()

    h_ref = hidden.detach().clone().requires_grad_(True)
    a_ref = lm_head.lora_A["default"].weight.detach().clone().requires_grad_(True)
    b_ref = lm_head.lora_B["default"].weight.detach().clone().requires_grad_(True)
    logits_ref = _dense_reference_logits(
        h_ref,
        lm_head.base_layer.weight.detach(),
        a_ref,
        b_ref,
        lm_head.scaling["default"],
    )
    (logits_ref * grad_out).sum().backward()

    torch.testing.assert_close(out["logits"], logits_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.lora_A["default"].weight.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.lora_B["default"].weight.grad, b_ref.grad, rtol=1e-5, atol=1e-5)


def test_prime_fused_and_quack_ce_heads_with_lora(monkeypatch):
    # Stub Liger so FusedCrossEntropyOutputLinear constructs on CPU without liger_kernel installed.
    liger_pkg = types.ModuleType("liger_kernel")
    liger_tr = types.ModuleType("liger_kernel.transformers")
    liger_flce = types.ModuleType("liger_kernel.transformers.fused_linear_cross_entropy")

    class _StubLigerCE(nn.Module):
        def __init__(self, ignore_index=-100, reduction="mean", softcap=None, accum_dtype=None):
            super().__init__()
            self.ignore_index = ignore_index
            self.reduction = reduction
            self.softcap = softcap
            self.accum_dtype = accum_dtype

        def forward(self, weight, hidden_flat, labels_flat):
            logits = F.linear(hidden_flat.float(), weight.float())
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            return F.cross_entropy(logits, labels_flat, ignore_index=self.ignore_index, reduction=self.reduction)

    liger_flce.LigerFusedLinearCrossEntropyLoss = _StubLigerCE
    monkeypatch.setitem(sys.modules, "liger_kernel", liger_pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", liger_tr)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.fused_linear_cross_entropy", liger_flce)

    torch.manual_seed(41)
    b, s, h, v, r = 2, 4, 12, 31, 4

    for head_kind, softcap in (("liger", 15.0), ("quack", None)):
        model = _TinyCausalLM(hidden_size=h, vocab_size=v, softcap=softcap)
        inject_prime_lm_head(model, fused_cross_entropy=head_kind)
        expected_cls = FusedCrossEntropyOutputLinear if head_kind == "liger" else QuackFusedCrossEntropyOutputLinear
        assert isinstance(model.lm_head, expected_cls)

        peft_model = get_peft_model(model, LoraConfig(r=r, lora_alpha=8, target_modules=["lm_head"]))
        _init_nonzero_lora(peft_model)
        lm_head = peft_model.base_model.model.lm_head

        # Case 1: labels with IGNORE_INDEX -> exact CE loss and gradients.
        hidden = torch.randn(b, s, h, requires_grad=True)
        labels = torch.tensor([[1, IGNORE_INDEX, 5, 7], [IGNORE_INDEX, 2, 3, 4]])
        out = lm_head(hidden, labels)
        out["loss"].backward()

        h_ref = hidden.detach().clone().requires_grad_(True)
        a_ref = lm_head.lora_A["default"].weight.detach().clone().requires_grad_(True)
        b_ref = lm_head.lora_B["default"].weight.detach().clone().requires_grad_(True)
        logits_ref = _dense_reference_logits(
            h_ref,
            lm_head.base_layer.weight.detach(),
            a_ref,
            b_ref,
            lm_head.scaling["default"],
            softcap=softcap,
        )
        loss_ref = F.cross_entropy(logits_ref.reshape(-1, v), labels.reshape(-1), ignore_index=IGNORE_INDEX)
        loss_ref.backward()

        torch.testing.assert_close(out["loss"], loss_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(lm_head.lora_A["default"].weight.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(lm_head.lora_B["default"].weight.grad, b_ref.grad, rtol=1e-5, atol=1e-5)

        # Case 2: labels is None -> returns logits with LoRA applied.
        out_logits = lm_head(hidden.detach(), labels=None)
        expected_logits = _dense_reference_logits(
            hidden.detach(),
            lm_head.base_layer.weight.detach(),
            lm_head.lora_A["default"].weight.detach(),
            lm_head.lora_B["default"].weight.detach(),
            lm_head.scaling["default"],
            softcap=None,
        )
        torch.testing.assert_close(out_logits["logits"], expected_logits, rtol=1e-5, atol=1e-5)

        # Case 3: all labels ignored -> finite 0.0 loss and 0.0 gradients (no NaN).
        peft_model.zero_grad()
        hidden_ign = torch.randn(b, s, h, requires_grad=True)
        all_ignored = torch.full((b, s), IGNORE_INDEX, dtype=torch.long)
        out_ign = lm_head(hidden_ign, all_ignored)
        assert out_ign["loss"].item() == 0.0
        out_ign["loss"].backward()
        assert torch.all(lm_head.lora_A["default"].weight.grad == 0.0)
        assert torch.all(lm_head.lora_B["default"].weight.grad == 0.0)


def test_prime_lm_head_force_zero_loss_touches_active_lora_params():
    torch.manual_seed(53)
    h, v = 12, 23
    for head in (
        FusedOutputLinear(h, v, chunk_size=2),
        VanillaOutputLinear(h, v),
        QuackFusedCrossEntropyOutputLinear(h, v, chunk_size=2),
    ):
        wrapper = nn.Module()
        wrapper.lm_head = head
        peft_model = get_peft_model(wrapper, LoraConfig(r=4, lora_alpha=8, target_modules=["lm_head"]))
        _init_nonzero_lora(peft_model)

        # Hidden states frozen: only lm_head LoRA parameters are trainable.
        hidden = torch.randn(1, 3, h)
        lm_head = peft_model.base_model.model.lm_head
        out = lm_head(hidden, dss_force_zero_loss=True)
        assert out["loss"].item() == 0.0
        out["loss"].backward()
        assert lm_head.lora_A["default"].weight.grad is not None
        assert lm_head.lora_B["default"].weight.grad is not None
        assert torch.all(lm_head.lora_A["default"].weight.grad == 0.0)
        assert torch.all(lm_head.lora_B["default"].weight.grad == 0.0)


@pytest.mark.parametrize("fp32_lm_head", [False, True])
@pytest.mark.parametrize("lm_head_bias", [False, True])
def test_dense_chunked_lm_head_logprobs_with_lora_parity(fp32_lm_head, lm_head_bias):
    torch.manual_seed(61)
    b, s, h, v, r = 2, 5, 16, 37, 4
    softcap = 20.0
    model = _TinyCausalLM(hidden_size=h, vocab_size=v, lm_head_bias=lm_head_bias, softcap=softcap)
    enable_chunked_lm_head_logprobs(model, token_chunk_size=3, vocab_chunk_size=13, fp32_lm_head=fp32_lm_head)
    peft_model = get_peft_model(model, LoraConfig(r=r, lora_alpha=8, target_modules=["lm_head"]))
    _init_nonzero_lora(peft_model)

    inputs_embeds = torch.randn(b, s, h, requires_grad=True)
    labels = torch.randint(0, v, (b, s))
    temperature = torch.rand(b, s) * 0.5 + 0.7
    group_token_ids = torch.randint(0, v, (b, s, 3))
    grad_out = torch.randn(b, s)

    outputs = peft_model(
        inputs_embeds=inputs_embeds,
        labels=labels,
        temperature=temperature,
        dss_compute_logprobs=True,
    )
    (outputs["logprobs"] * grad_out).sum().backward()

    lm_head = peft_model.base_model.model.lm_head
    assert lm_head.base_layer.weight.grad is None
    assert lm_head.lora_A["default"].weight.grad is not None
    assert lm_head.lora_B["default"].weight.grad is not None

    # Reference through explicit dense logits.
    emb_ref = inputs_embeds.detach().clone().requires_grad_(True)
    hidden_ref = peft_model.base_model.model.model(inputs_embeds=emb_ref).last_hidden_state
    a_ref = lm_head.lora_A["default"].weight.detach().clone().requires_grad_(True)
    b_ref = lm_head.lora_B["default"].weight.detach().clone().requires_grad_(True)
    logits_ref = _dense_reference_logits(
        hidden_ref,
        lm_head.base_layer.weight.detach(),
        a_ref,
        b_ref,
        lm_head.scaling["default"],
        base_bias=lm_head.base_layer.bias.detach() if lm_head_bias else None,
        softcap=softcap,
    )
    logprobs_ref = (
        F.log_softmax(logits_ref / temperature.unsqueeze(-1), dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    )
    (logprobs_ref * grad_out).sum().backward()

    torch.testing.assert_close(outputs["logprobs"], logprobs_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inputs_embeds.grad, emb_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.lora_A["default"].weight.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.lora_B["default"].weight.grad, b_ref.grad, rtol=1e-5, atol=1e-5)

    # Grouped logprobs (requires neutral temperature=1) with LoRA active.
    grouped_out = peft_model(
        inputs_embeds=inputs_embeds.detach(),
        labels=labels,
        group_token_ids=group_token_ids,
        dss_compute_logprobs=True,
    )
    assert grouped_out["group_log_probs"].shape == (b, s, 4)

    # Merge / disable parity on chunked dense forward.
    peft_model.merge_adapter()
    out_merged = peft_model(
        inputs_embeds=inputs_embeds.detach(),
        labels=labels,
        temperature=temperature,
        dss_compute_logprobs=True,
    )
    torch.testing.assert_close(out_merged["logprobs"], outputs["logprobs"].detach(), rtol=1e-5, atol=1e-5)

    with peft_model.disable_adapter():
        out_disabled = peft_model(
            inputs_embeds=inputs_embeds.detach(),
            labels=labels,
            temperature=temperature,
            dss_compute_logprobs=True,
        )
    assert not torch.allclose(out_disabled["logprobs"], outputs["logprobs"].detach())


@pytest.mark.parametrize("enable_before_peft", [True, False])
def test_enable_fp32_lm_head_preserves_lora_in_both_orders(enable_before_peft):
    torch.manual_seed(71)
    model = _TinyCausalLM(hidden_size=12, vocab_size=23).to(torch.bfloat16)
    if enable_before_peft:
        enable_fp32_lm_head(model)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["lm_head"]))
    _init_nonzero_lora(peft_model)
    if not enable_before_peft:
        enable_fp32_lm_head(peft_model.base_model.model)

    inputs_embeds = torch.randn(1, 3, 12, dtype=torch.bfloat16)
    logits = peft_model(inputs_embeds=inputs_embeds).logits
    assert logits.dtype == torch.float32

    with peft_model.disable_adapter():
        base_logits = peft_model(inputs_embeds=inputs_embeds).logits
    assert base_logits.dtype == torch.float32
    assert not torch.allclose(logits, base_logits)


def test_peft_targets_lm_head_and_liger_patch_disables_fused_lce(monkeypatch):
    from transformers import LlamaConfig
    from transformers import LlamaForCausalLM

    from arctic_platform.model.patches.liger import apply_liger

    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg)

    assert peft_targets_lm_head(model, None) is False
    assert peft_targets_lm_head(model, {"peft_type": "LORA", "target_modules": ["q_proj"]}) is False
    assert peft_targets_lm_head(model, {"peft_type": "LORA", "target_modules": "all-linear"}) is False
    assert peft_targets_lm_head(model, {"peft_type": "LORA", "target_modules": ["q_proj", "lm_head"]}) is True
    assert peft_targets_lm_head(model, {"peft_type": "LORA", "target_modules": r".*lm_head"}) is True
    assert (
        peft_targets_lm_head(
            model,
            {"peft_type": "LORA", "target_modules": ["q_proj", "lm_head"], "exclude_modules": ["lm_head"]},
        )
        is False
    )
    assert (
        peft_targets_lm_head(
            model,
            {"peft_type": "LORA", "target_modules": ["q_proj"], "modules_to_save": ["lm_head"]},
        )
        is True
    )

    recorded_kwargs = []
    liger_pkg = types.ModuleType("liger_kernel")
    liger_tr = types.ModuleType("liger_kernel.transformers")
    liger_mp = types.ModuleType("liger_kernel.transformers.monkey_patch")
    liger_mp._apply_liger_kernel_to_instance = lambda **kw: recorded_kwargs.append(kw)
    monkeypatch.setitem(sys.modules, "liger_kernel", liger_pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", liger_tr)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.monkey_patch", liger_mp)

    ctx_with_lm_head = SimpleNamespace(
        spec=SimpleNamespace(patches=SimpleNamespace(peft={"peft_type": "LORA", "target_modules": ["lm_head"]}))
    )
    apply_liger(model, ctx_with_lm_head)
    assert recorded_kwargs[-1]["fused_linear_cross_entropy"] is False
    assert recorded_kwargs[-1]["rms_norm"] is True
    assert recorded_kwargs[-1]["swiglu"] is True

    ctx_without_lm_head = SimpleNamespace(
        spec=SimpleNamespace(patches=SimpleNamespace(peft={"peft_type": "LORA", "target_modules": ["q_proj"]}))
    )
    apply_liger(model, ctx_without_lm_head)
    assert recorded_kwargs[-1]["fused_linear_cross_entropy"] is True


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_lm_head_lora_export_and_checkpoint_reload_parity(tmp_path, tie_word_embeddings):
    from transformers import LlamaConfig
    from transformers import LlamaForCausalLM

    torch.manual_seed(83)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
    )
    base_model = LlamaForCausalLM(cfg)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    enable_chunked_lm_head_logprobs(base_model, token_chunk_size=2, vocab_chunk_size=16, fp32_lm_head=True)
    peft_model = get_peft_model(base_model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "lm_head"]))
    _init_nonzero_lora(peft_model)

    # Streamed LoRA weight sync keys.
    synced = dict(iter_lora_weights(peft_model, is_master=True, is_zero3=False))
    assert "base_model.model.lm_head.lora_A.weight" in synced
    assert "base_model.model.lm_head.lora_B.weight" in synced
    torch.testing.assert_close(
        synced["base_model.model.lm_head.lora_A.weight"],
        peft_model.base_model.model.lm_head.lora_A["default"].weight.detach(),
    )
    torch.testing.assert_close(
        synced["base_model.model.lm_head.lora_B.weight"],
        peft_model.base_model.model.lm_head.lora_B["default"].weight.detach(),
    )

    # Save PEFT adapter checkpoint and reload onto a fresh base model.
    save_peft_adapters(peft_model, str(tmp_path))
    reloaded_base = LlamaForCausalLM(cfg)
    reloaded_base.load_state_dict(base_state)
    enable_chunked_lm_head_logprobs(reloaded_base, token_chunk_size=2, vocab_chunk_size=16, fp32_lm_head=True)
    reloaded = PeftModel.from_pretrained(reloaded_base, str(tmp_path / "default"))

    input_ids = torch.randint(0, 32, (2, 4))
    labels = torch.randint(0, 32, (2, 4))
    with torch.no_grad():
        out_orig = peft_model(input_ids=input_ids, labels=labels, dss_compute_logprobs=True)
        out_reloaded = reloaded(input_ids=input_ids, labels=labels, dss_compute_logprobs=True)
    torch.testing.assert_close(out_orig["logprobs"], out_reloaded["logprobs"], rtol=0, atol=0)
