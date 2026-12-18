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
"""Offline Qwen LoRA parity: real PEFT, optimizer updates, and adapter reload."""

from __future__ import annotations

import copy
import sys
from types import SimpleNamespace

import pytest
import torch
from peft import IA3Config
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM

from arctic_platform.model import LoaderContext
from arctic_platform.model import ModelSpec
from arctic_platform.model import Patches
from arctic_platform.model import apply_patches
from arctic_platform.model import apply_peft
from arctic_platform.model import build_model
from arctic_platform.model.patches.peft import apply_peft_patch
from arctic_platform.model.patches.peft import attach_unfused_expert_lora_factors
from arctic_platform.model.patches.peft import cast_lora_adapters_off_fp8
from arctic_platform.model.patches.peft import cast_trainable_params_off_fp8
from arctic_platform.model.patches.peft import install_unfused_expert_lora_activation
from arctic_platform.model.patches.peft import is_peft_lora_param
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import execute_subprocess_async
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal


def _tiny_qwen():
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            attention_dropout=0.0,
            use_cache=False,
        )
    )


class TestPeft(TestCasePlus):
    def test_client_config_imports_without_training_dependencies(self):
        code = """
import importlib.abc
import sys

class BlockTrainingImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'arctic_platform.model' or fullname.split('.')[0] in {'torch', 'peft', 'transformers', 'deepspeed'}:
            raise AssertionError(f'unexpected training import: {fullname}')

sys.meta_path.insert(0, BlockTrainingImports())
from arctic_platform.client.config import TrainingConfig
from pydantic import ValidationError
assert TrainingConfig().peft is None
assert TrainingConfig(peft={'peft_type': 'LORA'}).peft == {'peft_type': 'LORA'}
try:
    TrainingConfig(peft={})
except ValidationError:
    pass
else:
    raise AssertionError('empty PEFT config accepted')
print('PEFT client config validated without training dependencies')
"""
        execute_subprocess_async([sys.executable, "-c", code], env=self.get_env(), timeout=30)

    def _training_parity(self, device, dtype):
        base_dir = self.get_auto_remove_tmp_dir_str()
        adapter_dir = self.get_auto_remove_tmp_dir_str()
        set_seed(41)
        _tiny_qwen().to(dtype=dtype).save_pretrained(base_dir)
        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.1,
            "target_modules": ["q_proj", "v_proj", "gate_proj", "down_proj"],
        }
        spec = ModelSpec(
            model_path_or_name=base_dir,
            loader="huggingface",
            dtype=str(dtype).removeprefix("torch."),
            attn_implementation="eager",
            patches=Patches(gradient_checkpointing=True, peft=config),
        )
        self.assertEqual(ModelSpec.model_validate_json(spec.model_dump_json()), spec)

        set_seed(42)
        reference = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype, attn_implementation="eager")
        reference.gradient_checkpointing_enable()
        reference = get_peft_model(reference, LoraConfig(**config))
        reference.enable_input_require_grads()
        reference.to(device)
        base_weights = {name: p.detach().clone() for name, p in reference.named_parameters() if not p.requires_grad}
        adapters = {name: p.detach().clone() for name, p in reference.named_parameters() if p.requires_grad}
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], device=device)

        def train(model):
            model.train()
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
            metrics = []
            for step in range(3):
                set_seed(50 + step)
                loss = model(input_ids=tokens, labels=tokens).loss
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                metrics.append((loss.detach().clone(), norm.detach().clone()))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            return metrics

        expected = train(reference)
        set_seed(42)
        loaded = build_model(spec)
        self.assertEqual(loaded.applied_patches, frozenset({"gradient_checkpointing", "peft"}))
        wrapped = loaded.model
        apply_patches(loaded, LoaderContext(spec=spec))
        self.assertIs(loaded.model, wrapped)
        actual = loaded.model.to(device)
        observed = train(actual)
        for (loss, norm), (expected_loss, expected_norm) in zip(observed, expected, strict=True):
            torch_assert_equal(loss, expected_loss)
            torch_assert_equal(norm, expected_norm)
        for name, param in actual.named_parameters():
            torch_assert_equal(param, dict(reference.named_parameters())[name])
            if name in base_weights:
                torch_assert_equal(param, base_weights[name])
            else:
                self.assertTrue(is_peft_lora_param(name, param))
        self.assertTrue(any(not torch.equal(dict(actual.named_parameters())[name], p) for name, p in adapters.items()))

        actual.eval()
        with torch.no_grad():
            expected_logits = actual(input_ids=tokens).logits
        actual.save_pretrained(adapter_dir)
        reloaded_base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype, attn_implementation="eager")
        reloaded = PeftModel.from_pretrained(reloaded_base, adapter_dir).to(device).eval()
        with torch.no_grad():
            torch_assert_equal(reloaded(input_ids=tokens).logits, expected_logits)

    def test_cpu_qwen_training_and_reload(self):
        self._training_parity("cpu", torch.float32)

    @require_torch_gpu
    def test_cuda_qwen_training_and_reload(self):
        self._training_parity("cuda", torch.bfloat16)

    def test_fp8_base_keeps_adapter_optimization_dtype(self):
        class Projections(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(16, 16, bias=False)
                self.proj.weight = nn.Parameter(self.proj.weight.to(torch.float8_e4m3fn), requires_grad=False)

            def forward(self, x):
                return self.proj(x)

        for dtype in (torch.bfloat16, torch.float32):
            model = Projections()
            original = model.proj.weight
            adapted = apply_peft(
                model,
                {"peft_type": "Lora", "target_modules": ["proj"]},
                optimization_dtype=dtype,
            )
            self.assertIs(adapted.base_model.model.proj.base_layer.weight, original)
            self.assertEqual(original.dtype, torch.float8_e4m3fn)
            self.assertFalse(original.requires_grad)
            trainable = [(name, p) for name, p in adapted.named_parameters() if p.requires_grad]
            self.assertEqual(len(trainable), 2)
            for name, param in trainable:
                self.assertTrue(is_peft_lora_param(name, param))
                self.assertEqual(param.dtype, dtype)
            self.assertEqual(cast_lora_adapters_off_fp8(adapted, dtype), 0)

    def test_disabled_peft_preserves_model(self):
        model = nn.Linear(2, 2)
        self.assertIs(apply_peft(model, None), model)

    def test_serialized_lora_config(self):
        config = LoraConfig(target_modules=["q_proj", "v_proj"], r=4).to_dict()
        expected = copy.deepcopy(config)
        model = apply_peft(_tiny_qwen(), config)
        self.assertIsInstance(model.peft_config["default"], LoraConfig)
        self.assertEqual(config, expected)
        self.assertTrue(any("lora_A" in name for name, _ in model.named_parameters()))

    def test_fp8_casts_all_trainables_and_preserves_aliases(self):
        model = nn.Module()
        model.proj = nn.Linear(16, 16)
        model.head = nn.Linear(16, 16)
        model.requires_grad_(False)
        model.to(dtype=torch.float8_e4m3fn)
        base = model.proj.weight
        original = base.detach().view(torch.uint8).clone()
        model = apply_peft(
            model,
            {
                "peft_type": "LORA",
                "target_modules": ["proj"],
                "modules_to_save": ["head"],
                "bias": "all",
            },
        )
        trainables = {name: param for name, param in model.named_parameters() if param.requires_grad}
        self.assertTrue(any("modules_to_save" in n for n in trainables))
        self.assertTrue(any("base_layer.bias" in n for n in trainables))
        for param in trainables.values():
            self.assertEqual(param.dtype, torch.bfloat16)
        self.assertFalse(base.requires_grad)
        self.assertEqual(base.dtype, torch.float8_e4m3fn)
        torch_assert_equal(base.view(torch.uint8), original)
        optimizer = torch.optim.AdamW(trainables.values(), lr=0.01)
        sum(param.float().sum() for param in trainables.values()).backward()
        optimizer.step()
        torch_assert_equal(base.view(torch.uint8), original)

        tied = nn.Module()
        tied.left = nn.Linear(2, 2, bias=False)
        tied.right = nn.Linear(2, 2, bias=False)
        tied.left.weight = nn.Parameter(tied.left.weight.to(torch.float8_e4m3fn))
        tied.right.weight = tied.left.weight
        parameter = tied.left.weight
        self.assertEqual(cast_trainable_params_off_fp8(tied), 1)
        self.assertIs(tied.left.weight, parameter)
        self.assertIs(tied.right.weight, parameter)

    def test_fp8_ia3_trainables(self):
        model = nn.Module()
        model.proj = nn.Linear(16, 16, bias=False)
        model.requires_grad_(False)
        model.to(dtype=torch.float8_e4m3fn)
        model = apply_peft(
            model,
            IA3Config(target_modules=["proj"], feedforward_modules=["proj"]).to_dict(),
        )
        trainables = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainables)
        self.assertTrue(all("ia3_" in n and p.dtype == torch.bfloat16 for n, p in trainables))

    def test_peft_does_not_mutate_config(self):
        config = {"peft_type": "Lora", "target_modules": ["q_proj"], "r": 4}
        expected = copy.deepcopy(config)
        apply_peft(_tiny_qwen(), config)
        self.assertEqual(config, expected)


@pytest.mark.parametrize("config", [{}, {"r": 4}, {"peft_type": "Missing"}, {"peft_type": 5}])
def test_invalid_peft_type(config):
    with pytest.raises(ValueError, match="PEFT type|peft_type"):
        apply_peft(nn.Linear(2, 2), config)


def test_empty_patch_cannot_enable_dense_training():
    with pytest.raises(ValueError, match="peft_type"):
        Patches(peft={})


def test_dense_model_spec_forwards_peft():
    config = {"peft_type": "Lora", "target_modules": ["q_proj"]}
    spec = ModelSpec(
        model_path_or_name="unused",
        attn_implementation="eager",
        loader="huggingface",
        patches=Patches(peft=config),
    )
    assert spec.patches.peft == config


@pytest.mark.parametrize("loader", ["qwen3_5_moe", "glm_moe_dsa", "generic_moe", "glm5_next", "qwen4_exp"])
def test_custom_moe_loaders_accept_peft(loader):
    spec = ModelSpec(
        model_path_or_name="unused",
        loader=loader,
        patches=Patches(peft={"peft_type": "Lora"}),
    )
    assert spec.patches.peft == {"peft_type": "Lora"}


def test_unfused_expert_lora_uses_ap_owned_factor_store():
    from peft.tuners.lora.layer import ParamWrapper

    class GroupedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.ones(2, 8, 6))
            self.w2 = nn.Parameter(torch.ones(2, 6, 8))
            self.w3 = nn.Parameter(torch.ones(2, 8, 6))

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = GroupedExperts()

    model = get_peft_model(
        Tiny(),
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=[],
            target_parameters=["experts.w1", "experts.w2", "experts.w3"],
        ),
        autocast_adapter_dtype=False,
    )
    original = ParamWrapper._activate_lora
    try:
        assert install_unfused_expert_lora_activation() == 1
        assert attach_unfused_expert_lora_factors(model) == 3
        base = model.experts
        while isinstance(base, ParamWrapper):
            base = base.get_base_layer()
        assert set(base._ap_lora_ab) == {"w1", "w2", "w3"}
        assert not hasattr(base, "_dss_lora_ab")
    finally:
        ParamWrapper._activate_lora = original
        for attr in ("_ap_activate_lora_original", "_ap_skip_fused_expert_delta"):
            if hasattr(ParamWrapper, attr):
                delattr(ParamWrapper, attr)


@pytest.mark.parametrize(
    "peft_config",
    [
        {
            "peft_type": "IA3",
            "target_modules": ["proj"],
            "feedforward_modules": ["proj"],
            "task_type": "FEATURE_EXTRACTION",
        },
        {
            "peft_type": "Lora",
            "r": 4,
            "lora_alpha": 8,
            "target_modules": ["proj"],
            "modules_to_save": ["head"],
        },
        {
            "peft_type": "Lora",
            "r": 4,
            "lora_alpha": 8,
            "target_modules": ["proj"],
            "use_dora": True,
        },
        {
            "peft_type": "Lora",
            "r": 4,
            "lora_alpha": 8,
            "bias": "all",
            "target_modules": ["proj"],
        },
    ],
)
def test_peft_patch_allows_trainables_outside_lora_export(peft_config):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)
            self.head = nn.Linear(8, 4)

        def forward(self, hidden):
            return self.head(self.proj(hidden))

    wrapped = apply_peft_patch(
        Net(),
        LoaderContext(
            spec=SimpleNamespace(
                dtype="float32",
                patches=SimpleNamespace(peft=peft_config),
                parallelism=SimpleNamespace(expert_parallel=1),
            )
        ),
    )
    trainable = [name for name, param in wrapped.named_parameters() if param.requires_grad]
    assert trainable
    assert any("lora_A" not in name and "lora_B" not in name for name in trainable)


def _adapter_names(model):
    return sorted(name for name, _ in model.named_parameters() if "lora_" in name)


@pytest.mark.parametrize("exclude_modules", [None, ["v_proj"], r".*\.layers\.0\..*"])
def test_text_only_adapters_unchanged_by_vision_policy(exclude_modules):
    config = {"peft_type": "LORA", "r": 4, "target_modules": "all-linear", "exclude_modules": exclude_modules}
    set_seed(0)
    expected = get_peft_model(_tiny_qwen(), LoraConfig(**{k: v for k, v in config.items() if k != "peft_type"}))
    set_seed(0)
    actual = apply_peft(_tiny_qwen(), config)

    assert _adapter_names(actual) == _adapter_names(expected)
    assert _adapter_names(actual)
    assert actual.peft_config["default"].exclude_modules == expected.peft_config["default"].exclude_modules


class _TinyVLM(nn.Module):
    def __init__(self, model_type="qwen4_exp"):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type)
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.proj = nn.Linear(4, 4)
        self.model.visual.down = nn.Linear(4, 4)
        self.model.language_model = nn.Module()
        self.model.language_model.proj = nn.Linear(4, 4)
        self.model.language_model.down = nn.Linear(4, 4)


@pytest.mark.parametrize("exclude_modules", [None, ["down"], {"down", "other"}, r".*\.down"])
def test_vision_policy_merges_caller_exclusions(exclude_modules):
    config = {"peft_type": "LORA", "r": 2, "target_modules": ["proj", "down"], "exclude_modules": exclude_modules}
    model = apply_peft(_TinyVLM(), config)

    adapted = {name.split(".lora_")[0].removeprefix("base_model.model.") for name in _adapter_names(model)}
    expected = {"model.language_model.proj"}
    if exclude_modules is None:
        expected.add("model.language_model.down")
    assert adapted == expected
    assert config["exclude_modules"] == exclude_modules
    if isinstance(exclude_modules, set):
        assert model.peft_config["default"].exclude_modules.endswith(r"|(?:(?:.*\.)?down)|(?:(?:.*\.)?other)")


def test_vision_policy_covers_target_parameters():
    targets = ["proj.weight", "model.language_model.down.weight"]
    config = {"peft_type": "LORA", "r": 2, "target_modules": [], "target_parameters": targets}
    model = apply_peft(_TinyVLM(), config)

    adapted = {name.split(".lora_")[0].removeprefix("base_model.model.") for name in _adapter_names(model)}
    assert adapted == {"model.language_model.proj", "model.language_model.down"}
    assert config["target_parameters"] == targets

    with pytest.raises(ValueError, match="only match the frozen vision tower"):
        apply_peft(_TinyVLM(), {**config, "target_parameters": ["visual.proj.weight"]})


def test_a_vision_model_with_no_media_spec_keeps_adapters_on_its_tower():
    """The policy follows the media spec: a VLM this repo does not train on media keeps main's PEFT behaviour."""
    config = {"peft_type": "LORA", "r": 2, "target_modules": ["proj", "down"]}
    model = apply_peft(_TinyVLM(model_type="qwen3_vl"), config)

    adapted = {name.split(".lora_")[0].removeprefix("base_model.model.") for name in _adapter_names(model)}
    assert adapted == {
        "model.visual.proj",
        "model.visual.down",
        "model.language_model.proj",
        "model.language_model.down",
    }
    assert model.peft_config["default"].exclude_modules is None


def test_vera_keeps_its_adapters_off_the_vision_tower():
    """VeRA has no exclude_modules: the vision tower is kept out of its target_modules instead."""
    peft = pytest.importorskip("peft")
    if not hasattr(peft, "VeraConfig"):
        pytest.skip("this PEFT has no VeRA")
    config = {"peft_type": "VERA", "r": 2, "target_modules": ["proj", "down"]}
    model = apply_peft(_TinyVLM(), config)

    adapted = {
        name.split(".vera_")[0].removeprefix("base_model.model.")
        for name, _ in model.named_parameters()
        if ".vera_lambda" in name
    }
    assert adapted == {"model.language_model.proj", "model.language_model.down"}
    assert config["target_modules"] == ["proj", "down"]

    with pytest.raises(ValueError, match='"all-linear" would reach the frozen vision tower'):
        apply_peft(_TinyVLM(), {**config, "target_modules": "all-linear"})


def test_a_caller_exclusion_with_inline_flags_still_compiles():
    """A caller's regex that opens with global inline flags, as (?i), keeps them for its own part only."""
    config = {"peft_type": "LORA", "r": 2, "target_modules": ["proj", "down"], "exclude_modules": r"(?i).*\.DOWN"}
    model = apply_peft(_TinyVLM(), config)

    adapted = {name.split(".lora_")[0].removeprefix("base_model.model.") for name in _adapter_names(model)}
    assert adapted == {"model.language_model.proj"}


def test_the_harness_reads_the_vision_exclusion_as_no_exclusion():
    """The correctness harness compares an adapter's saved config, which carries apply_peft's vision exclusion,
    with the config it asked for, which does not: the two describe the same adapter."""
    from arctic_platform.correctness.harness.lora import _topology
    from arctic_platform.model.patches.peft import vision_exclusion
    from arctic_platform.model.patches.peft import vision_exclusion_prefix

    asked = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["q_proj", "v_proj"]}
    saved = {**asked, "exclude_modules": vision_exclusion("model.visual")}
    assert vision_exclusion_prefix(saved["exclude_modules"]) == "model.visual"
    assert _topology(saved) == _topology(asked)
    # Any other exclusion is still one the shared adapter does not support.
    with pytest.raises(ValueError, match="does not support exclude_modules"):
        _topology({**saved, "exclude_modules": saved["exclude_modules"] + r"|(?:(?:.*\.)?down)"})


class _TinyGroupedExperts(nn.Module):
    def __init__(self, num_experts: int, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(num_experts, hidden, dim) * 0.1)
        self.w2 = nn.Parameter(torch.randn(num_experts, dim, hidden) * 0.1)
        self.w3 = nn.Parameter(torch.randn(num_experts, hidden, dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.einsum("ebd,ehd->ebh", x, self.w1)
        up = torch.einsum("ebd,ehd->ebh", x, self.w3)
        hidden = torch.nn.functional.silu(gate) * up
        return torch.einsum("ebh,edh->ebd", hidden, self.w2)


class _TinyDense2D(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(hidden, dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.w1)


class _TinySharedExpertModel(nn.Module):
    def __init__(self, num_experts: int, dim: int, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.experts = _TinyGroupedExperts(num_experts, dim, hidden)
        self.dense = _TinyDense2D(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        moe_out = self.experts(q)
        dense_out = self.dense(q).sum(dim=-1, keepdim=True)
        return moe_out + dense_out


def _find_param_wrappers(model: nn.Module) -> dict[tuple[str, str], nn.Module]:
    from peft.tuners.lora.layer import ParamWrapper

    found = {}
    for module_name, module in model.named_modules():
        if isinstance(module, ParamWrapper):
            clean = module_name.replace(".base_layer", "")
            found[(clean, module.parameter_name)] = module
    return found


@pytest.mark.parametrize("num_experts", [1, 4])
def test_shared_expert_lora_shapes_parity_merge_and_isolation(num_experts: int):
    from arctic_platform.model.patches.peft import is_shared_expert_lora_param

    torch.manual_seed(123 + num_experts)
    dim, hidden, rank, alpha = 10, 12, 3, 6
    base_model = _TinySharedExpertModel(num_experts, dim, hidden)
    ref_base = copy.deepcopy(base_model)

    peft_cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": ["q_proj"],
        "target_parameters": ["experts.w1", "experts.w2", "experts.w3", "dense.w1"],
        "share_expert_lora_factors": True,
    }
    cfg_snapshot = copy.deepcopy(peft_cfg)
    wrapped = apply_peft(base_model, peft_cfg)
    assert peft_cfg == cfg_snapshot
    assert isinstance(wrapped.peft_config["default"], LoraConfig)

    wrappers = _find_param_wrappers(wrapped)
    w1_wrap = wrappers[("base_model.model.experts", "w1")]
    w2_wrap = wrappers[("base_model.model.experts", "w2")]
    w3_wrap = wrappers[("base_model.model.experts", "w3")]
    dense_wrap = wrappers[("base_model.model.dense", "w1")]

    assert tuple(w1_wrap.lora_A["default"].weight.shape) == (rank, dim)
    assert tuple(w1_wrap.lora_B["default"].weight.shape) == (hidden, num_experts * rank)
    assert is_shared_expert_lora_param(w1_wrap.lora_A["default"].weight)
    assert not is_shared_expert_lora_param(w1_wrap.lora_B["default"].weight)

    assert tuple(w3_wrap.lora_A["default"].weight.shape) == (rank, dim)
    assert tuple(w3_wrap.lora_B["default"].weight.shape) == (hidden, num_experts * rank)
    assert is_shared_expert_lora_param(w3_wrap.lora_A["default"].weight)
    assert not is_shared_expert_lora_param(w3_wrap.lora_B["default"].weight)

    assert tuple(w2_wrap.lora_A["default"].weight.shape) == (num_experts * rank, hidden)
    assert tuple(w2_wrap.lora_B["default"].weight.shape) == (dim, rank)
    assert not is_shared_expert_lora_param(w2_wrap.lora_A["default"].weight)
    assert is_shared_expert_lora_param(w2_wrap.lora_B["default"].weight)

    assert not is_shared_expert_lora_param(dense_wrap.lora_A["default"].weight)
    assert not is_shared_expert_lora_param(dense_wrap.lora_B["default"].weight)
    assert tuple(dense_wrap.lora_A["default"].weight.shape) == (rank, dim)
    assert tuple(dense_wrap.lora_B["default"].weight.shape) == (hidden, rank)

    expert_trainable = sum(
        p.numel()
        for w in (w1_wrap, w2_wrap, w3_wrap)
        for p in (w.lora_A["default"].weight, w.lora_B["default"].weight)
    )
    expected_expert_trainable = (
        (rank * dim + num_experts * hidden * rank)
        + (rank * dim + num_experts * hidden * rank)
        + (num_experts * rank * hidden + dim * rank)
    )
    assert expert_trainable == expected_expert_trainable

    with torch.no_grad():
        for name, param in wrapped.named_parameters():
            if param.requires_grad:
                param.copy_(torch.randn_like(param) * 0.2)

    ref_wrapped = apply_peft(
        ref_base,
        {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "target_modules": ["q_proj"],
            "target_parameters": ["experts.w1", "experts.w2", "experts.w3", "dense.w1"],
            "share_expert_lora_factors": False,
        },
    )
    ref_wrappers = _find_param_wrappers(ref_wrapped)
    assert tuple(ref_wrappers[("base_model.model.experts", "w1")].lora_A["default"].weight.shape) == (
        num_experts * rank,
        dim,
    )
    assert tuple(ref_wrappers[("base_model.model.experts", "w2")].lora_B["default"].weight.shape) == (
        dim,
        num_experts * rank,
    )
    with torch.no_grad():
        ref_params = dict(ref_wrapped.named_parameters())
        for name, param in wrapped.named_parameters():
            if param.requires_grad and "experts" not in name:
                ref_params[name].copy_(param)
        for key in ("w1", "w3"):
            src = wrappers[("base_model.model.experts", key)]
            dst = ref_wrappers[("base_model.model.experts", key)]
            a_shared = src.lora_A["default"].weight
            dst.lora_A["default"].weight.copy_(
                a_shared.unsqueeze(0).expand(num_experts, -1, -1).reshape(num_experts * rank, dim)
            )
            dst.lora_B["default"].weight.copy_(src.lora_B["default"].weight)
        src_w2 = w2_wrap
        dst_w2 = ref_wrappers[("base_model.model.experts", "w2")]
        dst_w2.lora_A["default"].weight.copy_(src_w2.lora_A["default"].weight)
        b_shared = src_w2.lora_B["default"].weight
        dst_w2.lora_B["default"].weight.copy_(
            b_shared.unsqueeze(2).expand(-1, -1, num_experts).reshape(dim, rank * num_experts)
        )

    x = torch.randn(num_experts, 5, dim)
    out_shared = wrapped(x)
    out_ref = ref_wrapped(x)
    torch.testing.assert_close(out_shared, out_ref, rtol=1e-5, atol=1e-5)

    weight_loss = torch.randn_like(out_shared)
    (out_shared * weight_loss).sum().backward()
    (out_ref * weight_loss).sum().backward()

    for key in ("w1", "w3"):
        src = wrappers[("base_model.model.experts", key)]
        dst = ref_wrappers[("base_model.model.experts", key)]
        torch.testing.assert_close(
            src.lora_A["default"].weight.grad,
            dst.lora_A["default"].weight.grad.reshape(num_experts, rank, dim).sum(dim=0),
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            src.lora_B["default"].weight.grad,
            dst.lora_B["default"].weight.grad,
            rtol=1e-5,
            atol=1e-5,
        )
    torch.testing.assert_close(
        w2_wrap.lora_A["default"].weight.grad,
        dst_w2.lora_A["default"].weight.grad,
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        w2_wrap.lora_B["default"].weight.grad,
        dst_w2.lora_B["default"].weight.grad.reshape(dim, rank, num_experts).sum(dim=2),
        rtol=1e-5,
        atol=1e-5,
    )

    orig_w1 = w1_wrap.get_param().detach().clone()
    orig_w2 = w2_wrap.get_param().detach().clone()
    wrapped.merge_adapter()
    with torch.no_grad():
        merged_out = wrapped(x)
    torch.testing.assert_close(merged_out, out_shared.detach(), rtol=1e-5, atol=1e-5)
    wrapped.unmerge_adapter()
    torch.testing.assert_close(w1_wrap.get_param(), orig_w1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w2_wrap.get_param(), orig_w2, rtol=1e-5, atol=1e-5)


def test_shared_expert_lora_fp8_unfused_output_parity():
    from peft.tuners.lora.layer import ParamWrapper

    from arctic_platform.model.implementations.fp8 import expert_lora_output

    torch.manual_seed(77)
    num_experts, dim, hidden, rank = 4, 8, 12, 3

    class Fp8GroupedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(num_experts, hidden, dim).to(torch.float8_e4m3fn), requires_grad=False)
            self.w2 = nn.Parameter(torch.randn(num_experts, dim, hidden).to(torch.float8_e4m3fn), requires_grad=False)
            self.w3 = nn.Parameter(torch.randn(num_experts, hidden, dim).to(torch.float8_e4m3fn), requires_grad=False)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Fp8GroupedExperts()

    wrapped = apply_peft(
        Tiny(),
        {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": 6,
            "target_modules": [],
            "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
            "share_expert_lora_factors": True,
        },
        optimization_dtype=torch.float32,
    )
    with torch.no_grad():
        for p in wrapped.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.2)

    assert attach_unfused_expert_lora_factors(wrapped) == 3
    base = wrapped.base_model.model.experts
    while isinstance(base, ParamWrapper):
        base = base.get_base_layer()

    wrappers = _find_param_wrappers(wrapped)
    for key, in_dim in (("w1", dim), ("w3", dim), ("w2", hidden)):
        delta = wrappers[("base_model.model.experts", key)].get_delta_weight("default").float()
        assert len(base._ap_lora_ab[key]) == 4
        for expert_idx in range(num_experts):
            x = torch.randn(5, in_dim)
            actual = expert_lora_output(x, fused_delta=None, ab=base._ap_lora_ab[key], expert_idx=expert_idx)
            expected = torch.nn.functional.linear(x, delta[expert_idx])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_shared_expert_lora_grouped_rows_parity(monkeypatch):
    from arctic_platform.model.implementations.fp8 import expert_lora_output
    from arctic_platform.model.implementations.fp8 import grouped_expert_lora_rows

    def fake_grouped_mm(lhs, rhs, offs):
        outs = []
        start = 0
        for e, end in enumerate(offs.tolist()):
            if end > start:
                outs.append(lhs[start:end] @ rhs[e])
            start = end
        return torch.cat(outs, dim=0)

    monkeypatch.setattr(torch, "_grouped_mm", fake_grouped_mm)

    torch.manual_seed(91)
    num_experts, dim, hidden, rank, scaling = 4, 8, 12, 3, 2.0
    counts = [3, 0, 2, 4]
    rows = sum(counts)
    offsets = torch.tensor(counts, dtype=torch.int32).cumsum(0)

    # Shared A (w1/w3)
    x_in = torch.randn(rows + 2, dim)
    a_shared = torch.randn(rank, dim)
    b_per_expert = torch.randn(hidden, num_experts * rank)
    actual_a = grouped_expert_lora_rows(x_in, (a_shared, b_per_expert, rank, scaling), offsets, rows)
    start = 0
    expected_chunks = []
    for e, c in enumerate(counts):
        if c:
            expected_chunks.append(
                expert_lora_output(
                    x_in[start : start + c],
                    fused_delta=None,
                    ab=(a_shared, b_per_expert, rank, scaling),
                    expert_idx=e,
                )
            )
        start += c
    torch.testing.assert_close(actual_a, torch.cat(expected_chunks, dim=0), rtol=1e-5, atol=1e-5)

    # Shared B (w2)
    x_hid = torch.randn(rows + 2, hidden)
    a_per_expert = torch.randn(num_experts * rank, hidden)
    b_shared = torch.randn(dim, rank)
    actual_b = grouped_expert_lora_rows(x_hid, (a_per_expert, b_shared, rank, scaling), offsets, rows)
    start = 0
    expected_chunks = []
    for e, c in enumerate(counts):
        if c:
            expected_chunks.append(
                expert_lora_output(
                    x_hid[start : start + c],
                    fused_delta=None,
                    ab=(a_per_expert, b_shared, rank, scaling),
                    expert_idx=e,
                )
            )
        start += c
    torch.testing.assert_close(actual_b, torch.cat(expected_chunks, dim=0), rtol=1e-5, atol=1e-5)


def test_shared_expert_lora_deepspeed_ep_tagging():
    from arctic_platform.model.implementations.moe.deepspeed_integration import tag_expert_lora_adapters_for_deepspeed
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.patches.peft import is_shared_expert_lora_param

    class FakeMoE(MoE):
        def __init__(self):
            nn.Module.__init__(self)
            self.experts = _TinyGroupedExperts(num_experts=2, dim=8, hidden=12)

    class ModelWithMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = FakeMoE()

    wrapped = apply_peft(
        ModelWithMoE(),
        {
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 4,
            "target_modules": [],
            "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
            "share_expert_lora_factors": True,
        },
    )
    tagged = tag_expert_lora_adapters_for_deepspeed(wrapped, "ep_size_4")
    assert tagged == 3

    shared_count = 0
    sharded_count = 0
    for _, param in wrapped.named_parameters():
        if not param.requires_grad:
            continue
        if is_shared_expert_lora_param(param):
            shared_count += 1
            assert getattr(param, "allreduce", True) is True
            assert getattr(param, "group_name", None) is None
            assert getattr(param, "_ap_shared_expert_ep_group_name", None) == "ep_size_4"
        else:
            sharded_count += 1
            assert getattr(param, "allreduce", True) is False
            assert getattr(param, "group_name", None) == "ep_size_4"
    assert shared_count == 3
    assert sharded_count == 3


def test_shared_expert_lora_validation_errors():
    model = _TinySharedExpertModel(num_experts=2, dim=8, hidden=12)

    with pytest.raises(ValueError, match="share_expert_lora_factors must be a bool"):
        apply_peft(
            copy.deepcopy(model),
            {"peft_type": "LORA", "target_parameters": ["experts.w1"], "share_expert_lora_factors": 1},
        )

    with pytest.raises(ValueError, match="requires non-empty target_parameters"):
        apply_peft(
            copy.deepcopy(model),
            {"peft_type": "LORA", "target_modules": ["q_proj"], "share_expert_lora_factors": True},
        )

    with pytest.raises(ValueError, match="no 3-D expert parameters were wrapped"):
        apply_peft(
            copy.deepcopy(model),
            {"peft_type": "LORA", "target_parameters": ["dense.w1"], "share_expert_lora_factors": True},
        )

    class BadExpert(nn.Module):
        def __init__(self):
            super().__init__()
            self.w4 = nn.Parameter(torch.randn(2, 8, 8))

    class BadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = BadExpert()

    with pytest.raises(ValueError, match="supports only"):
        apply_peft(
            BadModel(),
            {"peft_type": "LORA", "target_parameters": ["experts.w4"], "share_expert_lora_factors": True},
        )

    with pytest.raises(ValueError, match="init_lora_weights"):
        apply_peft(
            copy.deepcopy(model),
            {
                "peft_type": "LORA",
                "target_parameters": ["experts.w1"],
                "init_lora_weights": "pissa",
                "share_expert_lora_factors": True,
            },
        )
