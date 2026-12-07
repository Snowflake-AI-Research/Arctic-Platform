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
"""Nemotron-H LoRA adapters are saved and synced under the modules the checkpoint and vLLM serve."""

from __future__ import annotations

import json

import pytest
import torch
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model
from safetensors.torch import load_file
from safetensors.torch import save_file

from arctic_platform.common.peft import TRAINER_TO_SERVED_LORA_NAME
from arctic_platform.common.peft import nemotron_h_served_lora_name
from arctic_platform.model import PEFT_ADAPTER_DIRNAME
from arctic_platform.model import iter_lora_weights
from arctic_platform.model import save_peft_adapters
from arctic_platform.model.implementations.nemotron_h.configuration_nemotron_h import NemotronHConfig
from arctic_platform.model.implementations.nemotron_h.converting_nemotron_h import convert_prime_layer_to_hf
from arctic_platform.model.implementations.nemotron_h.converting_nemotron_h import convert_prime_to_hf
from arctic_platform.model.implementations.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

ATTENTION_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


@pytest.mark.parametrize(
    "name, served",
    [
        (
            "base_model.model.model.layers.12.self_attn.k_proj.lora_A.weight",
            "base_model.model.model.layers.12.mixer.k_proj.lora_A.weight",
        ),
        ("model.layers.0.mamba.in_proj.lora_B.weight", "model.layers.0.mixer.in_proj.lora_B.weight"),
        ("model.layers.0.mamba.out_proj.lora_A.weight", "model.layers.0.mixer.out_proj.lora_A.weight"),
        (
            "model.layers.3.mlp.shared_expert.down_proj.lora_B.weight",
            "model.layers.3.mixer.shared_experts.down_proj.lora_B.weight",
        ),
        ("model.layers.3.mlp.fc2_latent_proj.lora_A.weight", "model.layers.3.mixer.fc2_latent_proj.lora_A.weight"),
        ("model.layers.3.mlp.experts.w1.lora_A.weight", "model.layers.3.mixer.experts.w1.lora_A.weight"),
        ("model.layers.12.mixer.q_proj.lora_A.weight", "model.layers.12.mixer.q_proj.lora_A.weight"),
        ("lm_head.lora_A.weight", "lm_head.lora_A.weight"),
    ],
)
def test_nemotron_h_served_lora_name(name, served):
    assert nemotron_h_served_lora_name(name) == served
    assert NemotronHForCausalLM.vllm_lora_name(name) == served
    assert TRAINER_TO_SERVED_LORA_NAME["nemotron_h"](name) == served


@pytest.mark.parametrize(
    "layer_type, module",
    [
        ("attention", "self_attn.q_proj"),
        ("attention", "self_attn.o_proj"),
        ("mamba", "mamba.in_proj"),
        ("mamba", "mamba.out_proj"),
        ("moe", "mlp.shared_expert.up_proj"),
        ("moe", "mlp.shared_expert.down_proj"),
        ("moe", "mlp.fc1_latent_proj"),
        ("moe", "mlp.fc2_latent_proj"),
    ],
)
def test_served_lora_names_follow_the_checkpoint_converter(layer_type, module):
    name = f"model.layers.7.{module}.weight"
    state = {name: torch.empty(0)}
    convert_prime_layer_to_hf(state, 7, layer_type)
    [converted] = state

    assert nemotron_h_served_lora_name(name) == converted


def _tiny_trainer() -> NemotronHForCausalLM:
    # Attention layers only: the trainer's Mamba and MoE layers need GPU kernels.
    config = NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        layers_block_type=["attention", "attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    config._attn_implementation = "sdpa"
    return NemotronHForCausalLM(config).float()


def _served_reference(trainer: NemotronHForCausalLM):
    """Transformers' Nemotron-H, whose ``model.layers.N.mixer`` tree is the one vLLM serves, with the trainer's weights."""
    from transformers import NemotronHConfig as HFNemotronHConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM as HFNemotronHForCausalLM

    config = trainer.config
    reference = HFNemotronHForCausalLM(
        HFNemotronHConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            layers_block_type=list(config.layers_block_type),
            num_hidden_layers=len(config.layers_block_type),
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            layer_norm_epsilon=config.layer_norm_epsilon,
        )
    ).float()
    state = {name: tensor.clone() for name, tensor in trainer.state_dict().items()}
    convert_prime_to_hf(state, list(config.layers_block_type))
    reference.load_state_dict({name.replace("backbone.", "model.", 1): tensor for name, tensor in state.items()})
    return reference


def _logits(causal_lm, input_ids: torch.Tensor) -> torch.Tensor:
    """Logits from the decoder and LM head, past each family's own ``forward`` contract."""
    base = causal_lm.get_base_model() if isinstance(causal_lm, PeftModel) else causal_lm
    with torch.no_grad():
        if isinstance(base, NemotronHForCausalLM):
            hidden = base.model(input_ids=input_ids, position_ids=torch.arange(input_ids.shape[1])[None])
        else:
            hidden = base.model(input_ids=input_ids, use_cache=False)
        return base.lm_head(hidden.last_hidden_state)


def _adapted_trainer():
    """The trainer with a nonzero adapter, and a factory for served references holding its base weights."""
    torch.manual_seed(0)
    trainer = _tiny_trainer()
    base_state = {name: tensor.clone() for name, tensor in trainer.state_dict().items()}

    def reference():
        base = _tiny_trainer()
        base.load_state_dict(base_state)
        return _served_reference(base)

    model = get_peft_model(trainer, LoraConfig(r=4, lora_alpha=8, target_modules=ATTENTION_TARGETS))
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.5)
    return model, reference


def test_saved_and_synced_adapters_use_served_names(tmp_path):
    model, _ = _adapted_trainer()
    served = {
        f"base_model.model.model.layers.{index}.mixer.{module}.lora_{kind}.weight"
        for index in range(2)
        for module in ATTENTION_TARGETS
        for kind in "AB"
    }

    save_peft_adapters(model, str(tmp_path))
    synced = dict(iter_lora_weights(model, is_master=True, is_zero3=False))

    saved = load_file(str(tmp_path / PEFT_ADAPTER_DIRNAME / "adapter_model.safetensors"))
    assert set(saved) == served
    assert set(synced) == served
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            export_name = nemotron_h_served_lora_name(name.replace(".default.weight", ".weight"))
            torch.testing.assert_close(saved[export_name], parameter, rtol=0, atol=0)
            torch.testing.assert_close(synced[export_name], parameter, rtol=0, atol=0)
    with open(tmp_path / PEFT_ADAPTER_DIRNAME / "adapter_config.json") as f:
        assert sorted(json.load(f)["target_modules"]) == sorted(ATTENTION_TARGETS)


def test_served_layout_reproduces_the_trainers_adapter(tmp_path):
    """A nonzero adapter, saved by the trainer, changes the served layout's logits exactly as it changes the trainer's."""
    model, reference = _adapted_trainer()
    input_ids = torch.randint(0, 64, (1, 9))
    base_logits = _logits(reference(), input_ids)
    trainer_logits = _logits(model, input_ids)
    assert (trainer_logits - base_logits).abs().max() > 1e-2

    save_peft_adapters(model, str(tmp_path))
    served = PeftModel.from_pretrained(reference(), str(tmp_path / PEFT_ADAPTER_DIRNAME))

    torch.testing.assert_close(_logits(served, input_ids), trainer_logits, rtol=1e-4, atol=1e-4)


def test_pack_saved_under_trainer_names_serves_after_the_load_rename(tmp_path):
    """Packs saved before the rename bind nothing in the served layout until the sampler renames them on load."""
    model, reference = _adapted_trainer()
    input_ids = torch.randint(0, 64, (1, 9))
    base_logits = _logits(reference(), input_ids)
    trainer_logits = _logits(model, input_ids)
    legacy_dir = tmp_path / "legacy"
    model.save_pretrained(str(legacy_dir), safe_serialization=True)
    legacy = load_file(str(legacy_dir / "adapter_model.safetensors"))
    assert legacy and all(".self_attn." in name for name in legacy)

    unrenamed = PeftModel.from_pretrained(reference(), str(legacy_dir))
    torch.testing.assert_close(_logits(unrenamed, input_ids), base_logits)

    renamed_dir = tmp_path / "renamed"
    renamed_dir.mkdir()
    (renamed_dir / "adapter_config.json").write_text((legacy_dir / "adapter_config.json").read_text())
    rename = TRAINER_TO_SERVED_LORA_NAME["nemotron_h"]
    save_file(
        {rename(name): tensor for name, tensor in legacy.items()}, str(renamed_dir / "adapter_model.safetensors")
    )
    renamed = PeftModel.from_pretrained(reference(), str(renamed_dir))

    torch.testing.assert_close(_logits(renamed, input_ids), trainer_logits, rtol=1e-4, atol=1e-4)
