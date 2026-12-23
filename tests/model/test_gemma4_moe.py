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

"""Text training of a Gemma 4 mixture-of-experts checkpoint with a vision tower: Gemma 4 26B-A4B and MedGemma 2."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import load_file
from transformers import Gemma4Config
from transformers import Gemma4ForConditionalGeneration

from arctic_platform.model import build_model
from arctic_platform.model.dense_spec import dense_model_spec
from arctic_platform.model.weight_export import iter_lora_weights
from arctic_platform.model.weight_export import iter_model_weights
from arctic_platform.model.weight_export import requires_hf_weight_sync
from arctic_platform.testing_utils import set_seed

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
LANGUAGE_MODEL = "model.language_model."


@pytest.fixture
def checkpoint(tmp_path):
    config = Gemma4Config(
        text_config=dict(
            vocab_size=300,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            num_global_key_value_heads=1,
            global_head_dim=32,
            # The full-attention layer has no v_proj: it reuses the keys as values.
            attention_k_eq_v=True,
            sliding_window=8,
            hidden_size_per_layer_input=0,
            num_kv_shared_layers=0,
            enable_moe_block=True,
            num_experts=4,
            top_k_experts=2,
        ),
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        ),
        audio_config=None,
    )
    set_seed(3)
    Gemma4ForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(tmp_path)
    return str(tmp_path)


def _build(path, **training_options):
    spec = dense_model_spec(
        model_path=path,
        dtype="bfloat16",
        attn_implementation="sdpa",
        sequence_parallel=1,
        liger=False,
        training_options=training_options,
    )
    return build_model(spec).model.train()


def _lora(target_modules):
    return dict(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        target_modules=target_modules,
    )


def _backward(model):
    tokens = torch.randint(0, 300, (2, 32), generator=torch.Generator().manual_seed(7))
    model(input_ids=tokens, labels=tokens).loss.backward()
    return {
        name.replace("._checkpoint_wrapped_module", ""): parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def test_attention_targets_adapt_the_language_model_only(checkpoint):
    model = _build(checkpoint, peft_config=_lora(ATTENTION))

    adapted = {
        name.split(".lora_")[0].removeprefix("base_model.model.")
        for name, _ in model.named_parameters()
        if ".lora_" in name
    }
    sliding, full = (f"{LANGUAGE_MODEL}layers.{index}.self_attn." for index in range(2))
    assert adapted == {sliding + name for name in ATTENTION} | {full + name for name in ("q_proj", "k_proj", "o_proj")}


def test_all_linear_leaves_the_vision_tower_alone(checkpoint):
    model = _build(checkpoint, peft_config=_lora("all-linear"))
    adapted = [name for name, _ in model.named_parameters() if ".lora_" in name]
    assert any(LANGUAGE_MODEL in name for name in adapted)
    assert not [name for name in adapted if "vision_tower" in name]


def test_every_synced_adapter_is_trained(checkpoint):
    model = _build(checkpoint, peft_config=_lora(ATTENTION), activation_checkpointing=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.fill_(0.01)
    trained = {name for name, grad in _backward(model).items() if grad.count_nonzero() > 0}
    synced = {name for name, _ in iter_lora_weights(model, is_master=True, is_zero3=False)}
    assert {name.replace(".default", "") for name in trained} == synced


def test_full_training_reaches_every_expert_and_router(checkpoint):
    grads = _backward(_build(checkpoint))
    experts = [name for name in grads if ".experts." in name]
    routers = [name for name in grads if ".router." in name]
    assert (len(experts), len(routers)) == (2 * 2, 2 * 3)
    for name in experts:
        assert grads[name].flatten(1).count_nonzero(dim=1).all(), name
    for name in routers:
        assert grads[name].count_nonzero() > 0, name


def test_periodic_checkpointing_finds_the_layers(checkpoint):
    model = _build(checkpoint, activation_checkpointing=2)
    wrapped = [type(layer).__name__ for layer in model.model.language_model.layers]
    assert wrapped == ["CheckpointWrapper", "Gemma4TextDecoderLayer"]
    grads, expected = _backward(model), _backward(_build(checkpoint))
    assert grads.keys() == expected.keys()
    for name, grad in grads.items():
        assert torch.equal(grad, expected[name]), name


def test_weight_sync_sends_the_checkpoints_own_names(checkpoint):
    model = _build(checkpoint)
    assert requires_hf_weight_sync(model, checkpoint)
    sent = dict(iter_model_weights(model, "hf", is_master=True, is_zero3=False, checkpoint_dir=checkpoint))
    stored = load_file(f"{checkpoint}/model.safetensors")
    # Each layer's fixed output scale is a buffer: training never changes it.
    parameters = {name: tensor for name, tensor in stored.items() if not name.endswith(".layer_scalar")}
    assert sent.keys() == parameters.keys()
    for name, tensor in sent.items():
        assert torch.equal(tensor.cpu(), parameters[name]), name
