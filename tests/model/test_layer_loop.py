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

"""``layer_loop`` in the trainer.

The reference is a checkpoint with the looped layers written out: every tensor of a looped layer is stored once per
pass, and its config names the longer stack. Loading the stock checkpoint with ``layer_loop`` has to give that model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from arctic_platform.model import ModelSpec
from arctic_platform.model import Patches
from arctic_platform.model import build_model
from arctic_platform.model.weight_export import iter_lora_weights
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal

LINEAR = "linear_attention"
FULL = "full_attention"
STOCK_TYPES = [LINEAR, LINEAR, LINEAR, FULL, LINEAR, FULL]
LOOP = dict(start=2, length=2, passes=2)
# The stock layer behind each layer of the unrolled stack, and its type.
ORDER = [0, 1, 2, 3, 2, 3, 4, 5]
UNROLLED_TYPES = [LINEAR, LINEAR, LINEAR, FULL, LINEAR, FULL, LINEAR, FULL]
LORA = dict(
    peft_type="LORA",
    task_type="CAUSAL_LM",
    r=2,
    lora_alpha=4,
    lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
LAYER = re.compile(r"(^|\.)layers\.(\d+)\.")


def _save_stock(path: Path, layout: str) -> None:
    text = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=list(STOCK_TYPES),
        tie_word_embeddings=False,
    )
    set_seed(3)
    if layout == "flat":
        model = Qwen3_5ForCausalLM(text)
    else:
        vision = dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=32,
            patch_size=2,
            spatial_merge_size=1,
            temporal_patch_size=1,
            num_position_embeddings=16,
        )
        model = Qwen3_5ForConditionalGeneration(
            Qwen3_5Config(text_config=text.to_dict(), vision_config=vision, tie_word_embeddings=False)
        )
    # The norms start at zero weight, which would hide a norm that was not carried over.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.2)
    model.to(torch.bfloat16).save_pretrained(path)


def _write_out_layers(stock: Path, path: Path) -> None:
    path.mkdir()
    written = {}
    for name, tensor in load_file(stock / "model.safetensors").items():
        match = LAYER.search(name)
        targets = [None] if match is None else [i for i, source in enumerate(ORDER) if source == int(match.group(2))]
        for target in targets:
            new = name if target is None else LAYER.sub(rf"\g<1>layers.{target}.", name, count=1)
            written[new] = tensor.clone()
    save_file(written, path / "model.safetensors", metadata=dict(format="pt"))
    config = json.loads((stock / "config.json").read_text())
    text = config.get("text_config", config)
    text.update(num_hidden_layers=len(ORDER), layer_types=UNROLLED_TYPES)
    (path / "config.json").write_text(json.dumps(config))


def _build(path: Path, *, loop: dict | None = None, checkpointing: bool = False, peft: dict | None = LORA):
    return build_model(
        ModelSpec(
            model_path_or_name=str(path),
            loader="huggingface",
            attn_implementation="sdpa",
            text_config_overrides={} if loop is None else dict(layer_loop=loop),
            patches=Patches(gradient_checkpointing=checkpointing, peft=peft),
        )
    ).model


def _set_adapters(model) -> None:
    """Give every adapter tensor its own value, drawn from its name so that two models agree by name."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                generator = torch.Generator().manual_seed(sum(name.encode()) * len(name))
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)


def _train_step(model):
    tokens = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(7))
    model.train()
    output = model(input_ids=tokens, labels=tokens)
    output.loss.backward()
    grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    return output.logits.detach(), grads


@pytest.fixture(params=["flat", "composite"])
def checkpoints(tmp_path, request):
    stock, written = tmp_path / "stock", tmp_path / "written_out"
    _save_stock(stock, request.param)
    _write_out_layers(stock, written)
    return stock, written


@pytest.mark.parametrize("checkpointing", [False, True])
def test_a_looped_model_trains_like_its_layers_written_out(checkpoints, checkpointing):
    stock, written = checkpoints
    results = []
    for path, loop in ((stock, LOOP), (written, None)):
        model = _build(path, loop=loop, checkpointing=checkpointing)
        _set_adapters(model)
        results.append(_train_step(model))
    (logits, grads), (expected_logits, expected_grads) = results
    torch_assert_equal(logits, expected_logits)
    assert grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        assert grad.count_nonzero() > 0, name
        torch_assert_equal(grad, expected_grads[name], msg=name)


def test_the_passes_share_one_copy_of_the_checkpoint(checkpoints):
    stock, _ = checkpoints
    stored = sum(tensor.numel() for tensor in load_file(stock / "model.safetensors").values())
    model = _build(stock, loop=LOOP)
    assert sum(p.numel() for p in model.parameters() if not p.requires_grad) == stored


def test_the_sampler_is_sent_an_adapter_for_every_pass(checkpoints):
    stock, _ = checkpoints
    model = _build(stock, loop=LOOP)
    sent = dict(iter_lora_weights(model, is_master=True, is_zero3=False))
    per_layer = {index: 0 for index in range(len(ORDER))}
    for name in sent:
        match = LAYER.search(name)
        assert match is not None, name
        per_layer[int(match.group(2))] += 1
    # An A and a B for the three MLP projections, and in a full-attention layer for q, k, v and o as well.
    assert per_layer == {index: 14 if kind == FULL else 6 for index, kind in enumerate(UNROLLED_TYPES)}


def test_every_pass_keeps_its_own_cache(checkpoints):
    stock, _ = checkpoints
    model = _build(stock, loop=LOOP).eval()
    prompt = torch.randint(0, 64, (1, 9), generator=torch.Generator().manual_seed(7))
    settings = dict(max_new_tokens=6, do_sample=False, output_logits=True, return_dict_in_generate=True)
    cached = model.generate(prompt, use_cache=True, **settings)
    recomputed = model.generate(prompt, use_cache=False, **settings)
    torch_assert_equal(cached.sequences, recomputed.sequences)


def test_the_built_model_describes_the_stack_it_runs(checkpoints):
    stock, _ = checkpoints
    text_config = _build(stock, loop=LOOP).config.get_text_config()
    assert text_config.num_hidden_layers == 8
    assert text_config.layer_types == UNROLLED_TYPES


def test_a_loop_the_model_cannot_run_is_refused_before_its_weights_load(tmp_path):
    stock, config_only = tmp_path / "stock", tmp_path / "config_only"
    _save_stock(stock, "composite")
    config_only.mkdir()
    (config_only / "config.json").write_text((stock / "config.json").read_text())
    with pytest.raises(ValueError, match="layers 5 to 6, .* 6 layers"):
        _build(config_only, loop=dict(start=5, length=2, passes=2))


def test_a_looped_model_trains_only_lora(checkpoints):
    # Full-weight sync would send the shared layers under the first pass's names and leave the sampler's other
    # passes on the old weights.
    stock, _ = checkpoints
    with pytest.raises(ValueError, match="LoRA"):
        _build(stock, loop=LOOP, peft=None)
