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

"""A checkpoint that holds each looped layer once loads into every pass of the sampler's unrolled stack."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import AutoWeightsLoader

from arctic_platform.inference.vllm.layer_loop import ensure_layer_loop_patch


class _TextModel(nn.Module):
    """The shape of vLLM's text models: ``config`` beside ``layers``, with weights named from the layer list on."""

    def __init__(self, num_layers, layer_loop=None):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=num_layers)
        if layer_loop is not None:
            self.config.layer_loop = layer_loop
        self.embed_tokens = nn.Embedding(1, 1)
        self.layers = nn.ModuleList(nn.Linear(1, 1, bias=False) for _ in range(num_layers))
        self.norm = nn.LayerNorm(1, bias=False)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.fill_(-1.0)

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(weights)


class _CausalLM(nn.Module):
    """The outer model, which shares the text config and hands the text model its weights."""

    def __init__(self, text_model):
        super().__init__()
        self.config = text_model.config
        self.model = text_model
        self.lm_head = nn.Linear(1, 1, bias=False)

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(weights)


def _checkpoint(num_layers):
    """Every layer's weight is its own index; a generator, as vLLM streams a checkpoint."""
    yield "model.embed_tokens.weight", torch.full((1, 1), 10.0)
    for index in range(num_layers):
        yield f"model.layers.{index}.weight", torch.full((1, 1), float(index))
    yield "model.norm.weight", torch.full((1,), 11.0)
    yield "lm_head.weight", torch.full((1, 1), 12.0)


def _load(num_layers, checkpoint_layers, layer_loop=None):
    ensure_layer_loop_patch()
    model = _CausalLM(_TextModel(num_layers, layer_loop))
    loaded = model.load_weights(_checkpoint(checkpoint_layers))
    return model, loaded


@pytest.mark.parametrize(
    "layer_loop, expected",
    [
        (dict(start=1, length=2, passes=2), [0, 1, 2, 1, 2, 3]),
        (dict(start=1, length=2, passes=3), [0, 1, 2, 1, 2, 1, 2, 3]),
        (dict(start=2, length=2, passes=2), [0, 1, 2, 3, 2, 3]),
    ],
)
def test_every_pass_gets_the_looped_layers_weights(layer_loop, expected):
    model, loaded = _load(len(expected), 4, layer_loop)
    assert [layer.weight.item() for layer in model.model.layers] == expected
    assert (model.model.embed_tokens.weight.item(), model.model.norm.weight.item(), model.lm_head.weight.item()) == (
        10.0,
        11.0,
        12.0,
    )
    # vLLM refuses to serve a model with a parameter missing from this set.
    assert loaded == {name for name, _ in model.named_parameters()}


def test_a_model_without_a_loop_loads_as_before():
    model, loaded = _load(4, 4)
    assert [layer.weight.item() for layer in model.model.layers] == [0, 1, 2, 3]
    assert loaded == {name for name, _ in model.named_parameters()}


def test_a_checkpoint_with_the_layers_written_out_is_not_a_loop_checkpoint():
    with pytest.raises(ValueError, match="layer 4, .* 4 layers"):
        _load(6, 6, dict(start=1, length=2, passes=2))
