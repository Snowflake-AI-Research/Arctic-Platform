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

"""The ``moe.freeze_router`` model option: which parameters it freezes and what still sees them."""

import json

import pytest
import torch
from torch import nn

from arctic_platform.common import option_registry
from arctic_platform.common.deepspeed_engine import build_training_optimizer
from arctic_platform.common.optimizer import OptimizerSettings
from arctic_platform.model import ModelSpec
from arctic_platform.model import ParallelismConfig
from arctic_platform.model import Patches
from arctic_platform.model import build_model
from arctic_platform.model import dense_model_spec
from arctic_platform.model import ds_worker_dense_model_spec
from arctic_platform.model import ds_worker_moe_model_spec
from arctic_platform.model import freeze_moe_router
from arctic_platform.model import loader as loader_mod
from arctic_platform.model import register_loader
from arctic_platform.model.implementations.moe.vllm_weights import named_weight_sync_tensors
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loaders.generic_moe import GenericMoeOptions
from arctic_platform.model.loaders.glm_moe_dsa import GlmMoeDsaOptions
from arctic_platform.model.loaders.inkling import InklingOptions
from arctic_platform.model.loaders.inkling2 import Inkling2Options
from arctic_platform.model.loaders.qwen3_5_moe import Qwen3_5MoeOptions
from arctic_platform.model.weight_export import iter_model_weights
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal

LAYERS = 2
MOE_PROFILES = (
    "qwen3_5_moe",
    "generic_moe",
    "glm_moe_dsa",
    "glm5_next",
    "qwen4_exp",
    "deepseek_v4",
    "deepseek_v41",
    "inkling",
    "inkling2",
)


@pytest.fixture(autouse=True)
def _restore_loaders():
    loaders = dict(loader_mod._LOADERS)
    default = loader_mod._DEFAULT_LOADER
    yield
    loader_mod._LOADERS.clear()
    loader_mod._LOADERS.update(loaders)
    loader_mod._DEFAULT_LOADER = default
    loader_mod._load_hf_config.cache_clear()


def _custom_qwen3_5_moe() -> nn.Module:
    """A tiny Qwen3.5-MoE built from the engine's own implementation, the one the expert-parallel loader trains."""
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
    )

    config = Qwen3_5MoeConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention"] * LAYERS,
        pad_token_id=0,
    )
    config.use_grouped_mm = False
    config._attn_implementation = "sdpa"
    set_seed(0)
    return qwen.Qwen3_5MoeForCausalLM(config)


def _hf_qwen3_5_moe_checkpoint(path) -> str:
    """Save a tiny Transformers Qwen3.5-MoE text model, the one the huggingface loader trains, and return its path."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    config = Qwen3_5MoeTextConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention"] * LAYERS,
        pad_token_id=0,
    )
    set_seed(0)
    Qwen3_5MoeForCausalLM(config).save_pretrained(path)
    return str(path)


def _hf_spec(path: str, **training_options) -> ModelSpec:
    return dense_model_spec(
        model_path=path,
        dtype="float32",
        attn_implementation="sdpa",
        sequence_parallel=1,
        liger=False,
        training_options=training_options,
    )


def _frozen(model: nn.Module) -> set[str]:
    return {name for name, parameter in model.named_parameters() if not parameter.requires_grad}


def _optimized(model: nn.Module) -> set[str]:
    optimizer = build_training_optimizer(model, OptimizerSettings(name="torch_adamw"), {}, fused=False)
    ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    return {name for name, parameter in model.named_parameters() if id(parameter) in ids}


def _register_loader(model: nn.Module, options=None) -> None:
    @register_loader("fake_moe", options=options)
    def _load(ctx) -> LoadedModel:
        return LoadedModel(model=model)


class TestRegistration:
    def test_option_is_registered_for_the_trainer(self):
        entry = {option.key: option for option in option_registry.options()}["moe.freeze_router"]
        assert (entry.runs_in, entry.goal) == ("trainer", "parity")
        assert "patches.freeze_moe_router" in entry.source and "loader_options.freeze_moe_router" in entry.source

    @pytest.mark.parametrize("profile", ("huggingface",) + MOE_PROFILES)
    def test_profiles_that_load_moe_models_support_it(self, profile):
        assert option_registry.settle(profile)["moe.freeze_router"].status == "supports"

    def test_dflash2_does_not_apply(self):
        assert option_registry.settle("dflash2")["moe.freeze_router"].status == "not_applicable"

    @pytest.mark.parametrize(
        "options_model", [Qwen3_5MoeOptions, GenericMoeOptions, GlmMoeDsaOptions, InklingOptions, Inkling2Options]
    )
    def test_custom_loader_options_accept_it_and_default_off(self, options_model):
        assert options_model().freeze_moe_router is False
        assert options_model(freeze_moe_router=True).freeze_moe_router is True

    def test_patch_defaults_off(self):
        assert Patches().freeze_moe_router is False


class TestCustomQwen3_5Moe:
    def test_freezes_exactly_the_router_of_every_layer(self):
        model = _custom_qwen3_5_moe()
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        routers = {f"model.layers.{layer}.mlp.router.gate.weight" for layer in range(LAYERS)}

        assert freeze_moe_router(model) == LAYERS
        assert _frozen(model) == routers
        assert all(
            model.get_parameter(f"model.layers.{layer}.shared_expert_gate.weight").requires_grad
            for layer in range(LAYERS)
        )
        assert _optimized(model) == set(before) - routers
        state = model.state_dict()
        synced = dict(named_weight_sync_tensors(model, include_export_buffers=False))
        for name in routers:
            torch_assert_equal(state[name], before[name])
            torch_assert_equal(synced[name], before[name])

    def test_loader_option_freezes_through_the_qwen3_5_moe_loader(self, monkeypatch):
        from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen

        model = _custom_qwen3_5_moe()
        monkeypatch.setattr(qwen, "load_qwen3_5_moe_model", lambda **kwargs: model)
        spec = ModelSpec(
            model_path_or_name="local-checkpoint",
            loader="qwen3_5_moe",
            parallelism=ParallelismConfig(expert_parallel=2),
            loader_options={"freeze_moe_router": True, "weight_conversion_cache_dir": ""},
        )
        assert build_model(spec, parallel_groups={"ep_group": object()}).model is model
        assert _frozen(model) == {f"model.layers.{layer}.mlp.router.gate.weight" for layer in range(LAYERS)}

    def test_loader_option_off_freezes_nothing(self, monkeypatch):
        from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen

        model = _custom_qwen3_5_moe()
        monkeypatch.setattr(qwen, "load_qwen3_5_moe_model", lambda **kwargs: model)
        spec = ModelSpec(
            model_path_or_name="local-checkpoint",
            loader="qwen3_5_moe",
            parallelism=ParallelismConfig(expert_parallel=2),
            loader_options={"weight_conversion_cache_dir": ""},
        )
        build_model(spec, parallel_groups={"ep_group": object()})
        assert _frozen(model) == set()


class TestHuggingfaceQwen3_5Moe:
    def test_patch_freezes_the_router_and_keeps_it_in_the_weights(self, tmp_path):
        path = _hf_qwen3_5_moe_checkpoint(tmp_path)
        spec = _hf_spec(path, freeze_moe_router=True)
        assert spec.patches.freeze_moe_router is True
        model = build_model(spec).model
        routers = {f"model.layers.{layer}.mlp.gate.weight" for layer in range(LAYERS)}
        names = {name for name, _ in model.named_parameters()}

        assert _frozen(model) == routers
        assert all(
            model.get_parameter(f"model.layers.{layer}.mlp.shared_expert_gate.weight").requires_grad
            for layer in range(LAYERS)
        )
        assert _optimized(model) == names - routers
        before = {name: model.get_parameter(name).detach().clone() for name in routers}
        exported = dict(iter_model_weights(model, "vllm", is_master=True, is_zero3=False))
        assert routers <= set(exported) and routers <= set(model.state_dict())

        optimizer = build_training_optimizer(model, OptimizerSettings(name="torch_adamw", lr=1e-2), {}, fused=False)
        input_ids = torch.tensor([[2, 3, 4, 5, 6, 7]])
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
        assert all(model.get_parameter(name).grad is None for name in routers)
        assert model.get_parameter("model.layers.0.mlp.shared_expert_gate.weight").grad is not None
        optimizer.step()
        for name in routers:
            torch_assert_equal(model.get_parameter(name), before[name])

    def test_option_off_trains_every_parameter(self, tmp_path):
        model = build_model(_hf_spec(_hf_qwen3_5_moe_checkpoint(tmp_path))).model
        assert _frozen(model) == set()
        assert _optimized(model) == {name for name, _ in model.named_parameters()}

    def test_unset_training_option_leaves_the_patch_off(self, tmp_path):
        path = _hf_qwen3_5_moe_checkpoint(tmp_path)
        assert _hf_spec(path, freeze_moe_router=None).patches.freeze_moe_router is False


class TestErrors:
    def test_dense_model_fails_through_the_patch(self):
        _register_loader(nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)))
        spec = ModelSpec(model_path_or_name="dense", loader="fake_moe", patches=Patches(freeze_moe_router=True))
        with pytest.raises(ValueError, match="no MoE router"):
            build_model(spec)

    def test_dense_model_fails_through_the_loader_option(self):
        from pydantic import BaseModel

        class _Options(BaseModel):
            freeze_moe_router: bool = False

        _register_loader(nn.Linear(4, 4), options=_Options)
        spec = ModelSpec(model_path_or_name="dense", loader="fake_moe", loader_options={"freeze_moe_router": True})
        with pytest.raises(ValueError, match="no MoE router"):
            build_model(spec)

    def test_moe_block_without_a_router_fails(self):
        block = nn.Module()
        block.experts = nn.ModuleList([nn.Linear(4, 4)])
        with pytest.raises(ValueError, match="has no router or gate"):
            freeze_moe_router(nn.ModuleDict({"block": block}))


class TestWorkerSpecs:
    @pytest.mark.parametrize("model_options, expected", [({"moe": {"freeze_router": True}}, True), ({}, False)])
    def test_moe_worker_spec_maps_the_model_option(self, tmp_path, model_options, expected):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe_text"}))
        config = {"attn_implementation": "flash_attention_3", "ep_size": 2, "model_options": model_options}
        spec = ds_worker_moe_model_spec(str(tmp_path), config)
        assert spec.loader == "qwen3_5_moe"
        assert spec.loader_options["freeze_moe_router"] is expected

    @pytest.mark.parametrize(
        "extra, expected",
        [
            ({"model_options": {"moe": {"freeze_router": True}}}, True),
            ({"model_options": {"moe": {"freeze_router": True}}, "freeze_moe_router": True}, True),
            ({"model_options": {"moe": {"freeze_router": False}}}, False),
            ({"freeze_moe_router": True}, True),
            ({"model_options": {"lm_head": {"fp32": True}}}, False),
            ({}, False),
        ],
    )
    def test_dense_worker_spec_maps_the_model_option(self, extra, expected):
        config = {"attn_implementation": "sdpa", **extra}
        spec = ds_worker_dense_model_spec("Qwen/Qwen3.5-35B-A3B", config, dtype="bfloat16", sequence_parallel=1)
        assert spec.loader == "huggingface"
        assert spec.patches.freeze_moe_router is expected

    def test_dense_worker_spec_refuses_a_conflicting_flat_key(self):
        config = {
            "attn_implementation": "sdpa",
            "model_options": {"moe": {"freeze_router": True}},
            "freeze_moe_router": False,
        }
        with pytest.raises(ValueError, match="conflicting model_options.moe.freeze_router and freeze_moe_router"):
            ds_worker_dense_model_spec("Qwen/Qwen3.5-35B-A3B", config, dtype="bfloat16", sequence_parallel=1)
