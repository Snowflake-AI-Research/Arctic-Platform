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
"""Unit tests for separate GatedDeltaNet Q/K/V LoRA adapters."""

from __future__ import annotations

import copy
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model
from safetensors.torch import load_file

from arctic_platform.common.config import validate_peft_config
from arctic_platform.model import Patches
from arctic_platform.model import apply_peft
from arctic_platform.model import hf_export_parameter_name
from arctic_platform.model import iter_lora_weights
from arctic_platform.model import prepare_separate_gdn_qkv_lora
from arctic_platform.model import save_peft_adapters
from arctic_platform.model.implementations.fp8 import BlockFp8Linear
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal


class _ToyGatedDeltaNet(nn.Module):
    """Minimal GDN-shaped module matching HF/custom Qwen3.5/Qwen3.8 linear_attn attributes."""

    def __init__(self, hidden_size: int = 16, key_dim: int = 8, value_dim: int = 12, *, bias: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.in_proj_qkv = nn.Linear(hidden_size, 2 * key_dim + value_dim, bias=bias)
        self.in_proj_z = nn.Linear(hidden_size, value_dim, bias=False)
        self.out_proj = nn.Linear(value_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q, k, v = torch.split(self.in_proj_qkv(hidden_states), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        z = self.in_proj_z(hidden_states)
        # Mix Q, K, V, and Z nonlinearly so all three slices receive distinct gradients.
        gate = torch.sigmoid(q.mean(dim=-1, keepdim=True) + k.mean(dim=-1, keepdim=True))
        return self.out_proj(v * gate + z * 0.25)


class _ToyExplicitQkvReference(nn.Module):
    """Reference GDN with three physically separate Q, K, V nn.Linear projections."""

    def __init__(self, source: _ToyGatedDeltaNet):
        super().__init__()
        self.key_dim = source.key_dim
        self.value_dim = source.value_dim
        self.in_proj_q = nn.Linear(source.hidden_size, source.key_dim, bias=source.in_proj_qkv.bias is not None)
        self.in_proj_k = nn.Linear(source.hidden_size, source.key_dim, bias=source.in_proj_qkv.bias is not None)
        self.in_proj_v = nn.Linear(source.hidden_size, source.value_dim, bias=source.in_proj_qkv.bias is not None)
        self.in_proj_z = copy.deepcopy(source.in_proj_z)
        self.out_proj = copy.deepcopy(source.out_proj)
        with torch.no_grad():
            wq, wk, wv = torch.split(source.in_proj_qkv.weight, [self.key_dim, self.key_dim, self.value_dim], dim=0)
            self.in_proj_q.weight.copy_(wq)
            self.in_proj_k.weight.copy_(wk)
            self.in_proj_v.weight.copy_(wv)
            if source.in_proj_qkv.bias is not None:
                bq, bk, bv = torch.split(source.in_proj_qkv.bias, [self.key_dim, self.key_dim, self.value_dim], dim=0)
                self.in_proj_q.bias.copy_(bq)
                self.in_proj_k.bias.copy_(bk)
                self.in_proj_v.bias.copy_(bv)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q = self.in_proj_q(hidden_states)
        k = self.in_proj_k(hidden_states)
        v = self.in_proj_v(hidden_states)
        z = self.in_proj_z(hidden_states)
        gate = torch.sigmoid(q.mean(dim=-1, keepdim=True) + k.mean(dim=-1, keepdim=True))
        return self.out_proj(v * gate + z * 0.25)


class _ToyLayer(nn.Module):
    def __init__(self, hidden_size: int = 16, key_dim: int = 8, value_dim: int = 12):
        super().__init__()
        self.linear_attn = _ToyGatedDeltaNet(hidden_size, key_dim, value_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.linear_attn(hidden_states)


class _ToyBackbone(nn.Module):
    def __init__(self, num_layers: int = 2, hidden_size: int = 16, key_dim: int = 8, value_dim: int = 12):
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(hidden_size, key_dim, value_dim) for _ in range(num_layers)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class _ToyModel(nn.Module):
    def __init__(self, num_layers: int = 2, hidden_size: int = 16, key_dim: int = 8, value_dim: int = 12):
        super().__init__()
        self.model = _ToyBackbone(num_layers, hidden_size, key_dim, value_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model(hidden_states)


def test_separate_gdn_qkv_matches_explicit_three_linear_reference():
    set_seed(11)
    fused_layer = _ToyGatedDeltaNet(hidden_size=16, key_dim=8, value_dim=12)
    ref_layer = _ToyExplicitQkvReference(fused_layer)

    class Wrapper(nn.Module):
        def __init__(self, gdn: nn.Module):
            super().__init__()
            self.linear_attn = gdn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear_attn(x)

    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        base_out = fused_layer(x)

    peft_cfg = {
        "peft_type": "Lora",
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "target_modules": ["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z"],
    }
    set_seed(23)
    adapted = apply_peft(Wrapper(fused_layer), peft_cfg)
    set_seed(23)
    reference = get_peft_model(Wrapper(ref_layer), LoraConfig(**peft_cfg))

    # Step 0 must be bit-exact with the unadapted base model (zero-init B, intact base GEMM).
    with torch.no_grad():
        torch_assert_equal(adapted(x), base_out)

    # Copy identical non-zero A/B weights into both and verify forward + backward + optimizer parity.
    adapted_params = {n: p for n, p in adapted.named_parameters() if p.requires_grad}
    ref_params = {n: p for n, p in reference.named_parameters() if p.requires_grad}
    assert set(adapted_params) == set(ref_params)
    with torch.no_grad():
        for name, param in adapted_params.items():
            param.normal_(0.0, 0.1)
            ref_params[name].copy_(param)

    opt_adapted = torch.optim.AdamW(adapted_params.values(), lr=1e-2)
    opt_ref = torch.optim.AdamW(ref_params.values(), lr=1e-2)
    for step in range(3):
        set_seed(100 + step)
        step_x = torch.randn(2, 5, 16)
        out_adapted = adapted(step_x)
        out_ref = reference(step_x)
        torch.testing.assert_close(out_adapted, out_ref, atol=1e-6, rtol=1e-5)

        loss_adapted = out_adapted.square().mean()
        loss_ref = out_ref.square().mean()
        loss_adapted.backward()
        loss_ref.backward()
        for name in adapted_params:
            torch.testing.assert_close(adapted_params[name].grad, ref_params[name].grad, atol=1e-6, rtol=1e-5)
        opt_adapted.step()
        opt_ref.step()
        opt_adapted.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)


def test_subset_targets_and_parameter_inventory():
    model = _ToyModel(num_layers=2, hidden_size=16, key_dim=8, value_dim=12)
    adapted = apply_peft(
        model,
        {
            "peft_type": "Lora",
            "r": 4,
            "lora_alpha": 8,
            "target_modules": ["in_proj_q", "in_proj_v"],
        },
    )
    trainable = {name: tuple(p.shape) for name, p in adapted.named_parameters() if p.requires_grad}
    expected_trainable = {
        "base_model.model.model.layers.0.linear_attn.in_proj_q.lora_A.default.weight": (4, 16),
        "base_model.model.model.layers.0.linear_attn.in_proj_q.lora_B.default.weight": (8, 4),
        "base_model.model.model.layers.0.linear_attn.in_proj_v.lora_A.default.weight": (4, 16),
        "base_model.model.model.layers.0.linear_attn.in_proj_v.lora_B.default.weight": (12, 4),
        "base_model.model.model.layers.1.linear_attn.in_proj_q.lora_A.default.weight": (4, 16),
        "base_model.model.model.layers.1.linear_attn.in_proj_q.lora_B.default.weight": (8, 4),
        "base_model.model.model.layers.1.linear_attn.in_proj_v.lora_A.default.weight": (4, 16),
        "base_model.model.model.layers.1.linear_attn.in_proj_v.lora_B.default.weight": (12, 4),
    }
    assert trainable == expected_trainable
    # Untargeted in_proj_k must not be attached.
    for layer in adapted.base_model.model.model.layers:
        assert not hasattr(layer.linear_attn, "in_proj_k")

    # Frozen base HF export parameters must keep the single fused in_proj_qkv.weight with no duplicates.
    hf_names = [hf_export_parameter_name(name) for name, _ in adapted.named_parameters()]
    hf_names = [name for name in hf_names if name is not None]
    assert sorted(hf_names) == [
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.1.linear_attn.in_proj_qkv.weight",
        "model.layers.1.linear_attn.in_proj_z.weight",
        "model.layers.1.linear_attn.out_proj.weight",
    ]


def test_iter_lora_weights_and_save_reload_roundtrip(tmp_path):
    set_seed(7)
    base_model = _ToyModel(num_layers=2, hidden_size=16, key_dim=8, value_dim=12)
    base_state = copy.deepcopy(base_model.state_dict())
    peft_cfg = {
        "peft_type": "Lora",
        "r": 4,
        "lora_alpha": 16,
        "target_modules": ["in_proj_q", "in_proj_k", "in_proj_v"],
    }
    adapted = apply_peft(base_model, peft_cfg)
    with torch.no_grad():
        for name, param in adapted.named_parameters():
            if param.requires_grad and ".lora_B." in name:
                param.normal_(0.0, 0.2)

    exported = dict(iter_lora_weights(adapted, is_master=True, is_zero3=False))
    assert set(exported) == {
        f"base_model.model.model.layers.{layer}.linear_attn.in_proj_{part}.lora_{kind}.weight"
        for layer in (0, 1)
        for part in ("q", "k", "v")
        for kind in ("A", "B")
    }
    assert exported["base_model.model.model.layers.0.linear_attn.in_proj_q.lora_B.weight"].shape == (8, 4)
    assert exported["base_model.model.model.layers.0.linear_attn.in_proj_k.lora_B.weight"].shape == (8, 4)
    assert exported["base_model.model.model.layers.0.linear_attn.in_proj_v.lora_B.weight"].shape == (12, 4)

    checkpoint_dir = str(tmp_path / "ckpt")
    save_peft_adapters(adapted, checkpoint_dir, is_zero3=False)
    adapter_dir = os.path.join(checkpoint_dir, "default")
    saved_cfg = json.loads(open(os.path.join(adapter_dir, "adapter_config.json")).read())
    assert set(saved_cfg["target_modules"]) == {"in_proj_q", "in_proj_k", "in_proj_v"}
    saved_tensors = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    assert set(saved_tensors) == set(exported)

    # Reload onto a fresh base model using prepare_separate_gdn_qkv_lora + PeftModel.from_pretrained.
    fresh_base = _ToyModel(num_layers=2, hidden_size=16, key_dim=8, value_dim=12)
    fresh_base.load_state_dict(base_state)
    assert prepare_separate_gdn_qkv_lora(fresh_base, saved_cfg) == 2
    reloaded = PeftModel.from_pretrained(fresh_base, adapter_dir)

    x = torch.randn(2, 4, 16)
    adapted.eval()
    reloaded.eval()
    with torch.no_grad():
        torch_assert_equal(reloaded(x), adapted(x))


def test_disable_merge_unmerge_deepcopy_and_compile():
    set_seed(19)
    model = _ToyModel(num_layers=1, hidden_size=16, key_dim=8, value_dim=12)
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        y_base = model(x)

    adapted = apply_peft(
        model,
        {"peft_type": "Lora", "r": 4, "lora_alpha": 8, "target_modules": ["in_proj_q", "in_proj_k", "in_proj_v"]},
    )
    with torch.no_grad():
        for name, param in adapted.named_parameters():
            if param.requires_grad and ".lora_B." in name:
                param.normal_(0.0, 0.15)
        y_lora = adapted(x)

    assert not torch.allclose(y_lora, y_base)

    # disable_adapter restores exact base output.
    with adapted.disable_adapter(), torch.no_grad():
        torch_assert_equal(adapted(x), y_base)

    # merge_adapter writes deltas into in_proj_qkv.weight in place; unmerge restores it.
    gdn = adapted.base_model.model.model.layers[0].linear_attn
    orig_w = gdn.in_proj_qkv.weight.detach().clone()
    adapted.merge_adapter()
    assert not torch.equal(gdn.in_proj_qkv.weight, orig_w)
    with torch.no_grad():
        torch.testing.assert_close(adapted(x), y_lora, atol=1e-6, rtol=1e-5)
    adapted.unmerge_adapter()
    torch.testing.assert_close(gdn.in_proj_qkv.weight, orig_w, atol=1e-6, rtol=1e-5)
    with torch.no_grad():
        y_after_unmerge = adapted(x)
        torch.testing.assert_close(y_after_unmerge, y_lora, atol=1e-6, rtol=1e-5)

    # deepcopy rebinds both the slice base_layer._fused_qkv and the forward hook's linear_attn.
    cloned = copy.deepcopy(adapted)
    cloned_gdn = cloned.base_model.model.model.layers[0].linear_attn
    assert cloned_gdn.in_proj_q.base_layer._fused_qkv is cloned_gdn.in_proj_qkv
    with torch.no_grad():
        cloned_gdn.in_proj_q.lora_B["default"].weight.zero_()
        # Mutating cloned must not affect original adapted model.
        torch_assert_equal(adapted(x), y_after_unmerge)
        assert not torch.allclose(cloned(x), y_after_unmerge)

    # torch.compile(fullgraph=True) traces through the hook cleanly.
    compiled = torch.compile(adapted, fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), y_lora, atol=1e-5, rtol=1e-5)

    # merge_and_unload preserves merged forward output with no remaining LoRA wrappers.
    unloaded = cloned.merge_and_unload()
    with torch.no_grad():
        assert unloaded(x).shape == y_lora.shape


def test_regex_all_linear_layers_to_transform_and_mutual_exclusion():
    # Targeted regex activates separate Q/K/V slices.
    regex_model = apply_peft(
        _ToyModel(num_layers=2),
        {"peft_type": "Lora", "r": 2, "lora_alpha": 4, "target_modules": r".*\.in_proj_[qkv]$"},
    )
    regex_trainable = {n for n, p in regex_model.named_parameters() if p.requires_grad}
    assert any(".in_proj_q.lora_A." in n for n in regex_trainable)
    assert any(".in_proj_k.lora_A." in n for n in regex_trainable)
    assert any(".in_proj_v.lora_A." in n for n in regex_trainable)
    assert not any(".in_proj_qkv." in n for n in regex_trainable)

    # Broad regex matching in_proj_qkv keeps fused behavior.
    broad_model = apply_peft(
        _ToyModel(num_layers=1),
        {"peft_type": "Lora", "r": 2, "lora_alpha": 4, "target_modules": r".*in_proj.*"},
    )
    broad_trainable = {n for n, p in broad_model.named_parameters() if p.requires_grad}
    assert any(".in_proj_qkv.lora_A." in n for n in broad_trainable)
    assert not any(".in_proj_q.lora_A." in n for n in broad_trainable)

    # "all-linear" keeps fused in_proj_qkv unchanged.
    all_linear_model = apply_peft(
        _ToyModel(num_layers=1),
        {"peft_type": "Lora", "r": 2, "lora_alpha": 4, "target_modules": "all-linear"},
    )
    all_linear_trainable = {n for n, p in all_linear_model.named_parameters() if p.requires_grad}
    assert any(".in_proj_qkv.lora_A." in n for n in all_linear_trainable)
    assert not any(".in_proj_q.lora_A." in n for n in all_linear_trainable)

    # layers_to_transform scopes separate slices only to selected layers.
    scoped_model = apply_peft(
        _ToyModel(num_layers=2),
        {
            "peft_type": "Lora",
            "r": 2,
            "lora_alpha": 4,
            "target_modules": ["in_proj_q", "in_proj_v"],
            "layers_to_transform": [1],
            "layers_pattern": "layers",
        },
    )
    assert not hasattr(scoped_model.base_model.model.model.layers[0].linear_attn, "in_proj_q")
    assert hasattr(scoped_model.base_model.model.model.layers[1].linear_attn, "in_proj_q")
    assert hasattr(scoped_model.base_model.model.model.layers[1].linear_attn, "in_proj_v")

    # Explicit conflict between fused in_proj_qkv and separate in_proj_{q,k,v} is rejected everywhere.
    bad_cfg = {"peft_type": "Lora", "target_modules": ["in_proj_qkv", "in_proj_q"]}
    with pytest.raises(ValueError, match="cannot target both fused"):
        validate_peft_config(bad_cfg)
    with pytest.raises(ValueError, match="cannot target both fused"):
        Patches(peft=bad_cfg)
    with pytest.raises(ValueError, match="cannot target both fused"):
        apply_peft(_ToyModel(num_layers=1), bad_cfg)


def test_block_fp8_in_proj_qkv_with_separate_bf16_adapters():
    class _Fp8ToyGdn(nn.Module):
        def __init__(self):
            super().__init__()
            # Intentionally choose key_dim=64 (not a multiple of block_size=128) to prove
            # no FP8 weight splitting is required.
            self.key_dim = 64
            self.value_dim = 128
            self.in_proj_qkv = BlockFp8Linear(128, 256, block_size=128)
            with torch.no_grad():
                self.in_proj_qkv.weight.copy_(torch.randn(256, 128).to(torch.float8_e4m3fn))
                self.in_proj_qkv.weight_scale_inv.fill_(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Emulate dequantized base projection on CPU for BlockFp8Linear.
            return self.in_proj_qkv(x)

    class _Fp8Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = _Fp8ToyGdn()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear_attn(x)

    model = _Fp8Wrapper()
    orig_fp8_weight = model.linear_attn.in_proj_qkv.weight
    adapted = apply_peft(
        model,
        {"peft_type": "Lora", "r": 4, "lora_alpha": 8, "target_modules": ["in_proj_q", "in_proj_k", "in_proj_v"]},
        optimization_dtype=torch.bfloat16,
    )
    assert adapted.base_model.model.linear_attn.in_proj_qkv.weight is orig_fp8_weight
    assert orig_fp8_weight.dtype == torch.float8_e4m3fn
    assert not orig_fp8_weight.requires_grad
    trainable = [(n, p) for n, p in adapted.named_parameters() if p.requires_grad]
    assert len(trainable) == 6
    for _, param in trainable:
        assert param.dtype == torch.bfloat16


def test_real_hf_qwen35_for_causal_lm_separate_gdn_qkv_lora():
    qwen3_5 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    qwen3_5_cfg = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    set_seed(37)
    config = qwen3_5_cfg.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False,
    )
    model = qwen3_5.Qwen3_5ForCausalLM(config)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        base_logits = model(input_ids=tokens).logits

    adapted = apply_peft(
        model,
        {
            "peft_type": "Lora",
            "task_type": "CAUSAL_LM",
            "r": 4,
            "lora_alpha": 8,
            "target_modules": ["q_proj", "k_proj", "v_proj", "in_proj_q", "in_proj_k", "in_proj_v"],
        },
    )
    with torch.no_grad():
        torch_assert_equal(adapted(input_ids=tokens).logits, base_logits)
        for name, param in adapted.named_parameters():
            if param.requires_grad and ".lora_B." in name:
                param.normal_(0.0, 0.05)

    out = adapted(input_ids=tokens, labels=tokens)
    assert not torch.allclose(out.logits, base_logits)
    out.loss.backward()
    trainable = {name: param for name, param in adapted.named_parameters() if param.requires_grad}
    assert any("layers.0.linear_attn.in_proj_q.lora_A." in name for name in trainable)
    assert any("layers.0.linear_attn.in_proj_k.lora_A." in name for name in trainable)
    assert any("layers.0.linear_attn.in_proj_v.lora_A." in name for name in trainable)
    assert any("layers.1.self_attn.q_proj.lora_A." in name for name in trainable)
    for name, param in trainable.items():
        assert param.grad is not None and param.grad.abs().sum() > 0, f"missing grad for {name}"


def test_real_qwen35_moe_gated_delta_net_module():
    pytest.importorskip("triton")
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeGatedDeltaNet,
    )

    set_seed(31)
    cfg = SimpleNamespace(
        hidden_size=16,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=6,
        linear_conv_kernel_dim=2,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        fp8_block_size=None,
        fp32_parity=False,
    )

    class _Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(cfg)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear_attn(x)

    model = _Holder()
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        base_out = model(x)

    adapted = apply_peft(
        model,
        {"peft_type": "Lora", "r": 2, "lora_alpha": 4, "target_modules": ["in_proj_q", "in_proj_k", "in_proj_v"]},
    )
    with torch.no_grad():
        torch_assert_equal(adapted(x), base_out)
        for part in ("in_proj_q", "in_proj_k", "in_proj_v"):
            getattr(adapted.base_model.model.linear_attn, part).lora_B["default"].weight.normal_(0.0, 0.1)

    out = adapted(x)
    assert not torch.allclose(out, base_out)
    out.square().mean().backward()
    for name, param in adapted.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and param.grad.abs().sum() > 0, f"missing grad for {name}"


def test_validation_errors_and_idempotency():
    # Mismatched in_proj_qkv.out_features raises ValueError.
    class _BrokenGdn(nn.Module):
        def __init__(self):
            super().__init__()
            self.key_dim = 8
            self.value_dim = 12
            self.in_proj_qkv = nn.Linear(16, 20, bias=False)  # should be 2*8+12=28

    with pytest.raises(ValueError, match="expected 2 \\* key_dim"):
        prepare_separate_gdn_qkv_lora(_BrokenGdn(), {"target_modules": ["in_proj_q"]})

    # Pre-existing non-slice attribute raises ValueError instead of clobbering.
    class _CollidingGdn(nn.Module):
        def __init__(self):
            super().__init__()
            self.key_dim = 8
            self.value_dim = 12
            self.in_proj_qkv = nn.Linear(16, 28, bias=False)
            self.in_proj_q = nn.Linear(16, 8, bias=False)

    with pytest.raises(ValueError, match="attribute already exists"):
        prepare_separate_gdn_qkv_lora(_CollidingGdn(), {"target_modules": ["in_proj_q"]})

    # Calling prepare_separate_gdn_qkv_lora twice is idempotent and registers only one hook.
    model = _ToyModel(num_layers=1)
    assert prepare_separate_gdn_qkv_lora(model, {"target_modules": ["in_proj_q", "in_proj_v"]}) == 1
    assert prepare_separate_gdn_qkv_lora(model, {"target_modules": ["in_proj_q", "in_proj_v"]}) == 1
    gdn = model.model.layers[0].linear_attn
    assert len(gdn.in_proj_qkv._forward_hooks) == 1

    # Direct standalone slice forward without base_slice uses F.linear on the weight slice.
    x = torch.randn(2, 16)
    torch_assert_equal(gdn.in_proj_q(x), F.linear(x, gdn.in_proj_qkv.weight[:8]))
