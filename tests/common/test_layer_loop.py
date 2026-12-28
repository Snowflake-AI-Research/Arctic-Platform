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

"""The ``layer_loop`` text config override: which layers run, in which order, and the config both engines read."""

from __future__ import annotations

import pytest
from transformers import AutoConfig
from transformers import Qwen3Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from arctic_platform.common.layer_loop import LayerLoop
from arctic_platform.common.text_config_overrides import apply_text_config_overrides
from arctic_platform.common.text_config_overrides import text_config_hf_overrides

LINEAR = "linear_attention"
FULL = "full_attention"

# Four layers whose types all differ from their neighbours' position after the loop, so a wrong order shows.
STOCK_TYPES = [LINEAR, FULL, LINEAR, LINEAR]
LOOP = dict(start=1, length=2, passes=2)
UNROLLED_TYPES = [LINEAR, FULL, LINEAR, FULL, LINEAR, LINEAR]


def _config(layout: str) -> Qwen3_5Config | Qwen3_5TextConfig:
    text = Qwen3_5TextConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        vocab_size=64,
        layer_types=list(STOCK_TYPES),
    )
    return text if layout == "flat" else Qwen3_5Config(text_config=text.to_dict())


@pytest.mark.parametrize(
    "loop, num_layers, order",
    [
        (dict(start=1, length=2, passes=2), 5, [0, 1, 2, 1, 2, 3, 4]),
        (dict(start=1, length=2, passes=3), 5, [0, 1, 2, 1, 2, 1, 2, 3, 4]),
        (dict(start=0, length=2, passes=2), 2, [0, 1, 0, 1]),
        (dict(start=2, length=1, passes=2), 3, [0, 1, 2, 2]),
    ],
)
def test_the_looped_layers_run_again_before_the_layers_after_them(loop, num_layers, order):
    assert LayerLoop(**loop).source_layers(num_layers) == order


def test_a_loop_past_the_last_layer_is_refused():
    with pytest.raises(ValueError, match="layers 3 to 4, .* 4 layers"):
        LayerLoop(start=3, length=2, passes=2).source_layers(4)


@pytest.mark.parametrize(
    "bad",
    [
        dict(start=-1, length=2, passes=2),
        dict(start=1, length=0, passes=2),
        dict(start=1, length=2, passes=1),
        dict(start=1, length=2),
        dict(start=1, length=2, passes=2, stride=4),
    ],
)
def test_a_malformed_loop_is_refused(bad):
    with pytest.raises(ValueError):
        apply_text_config_overrides(_config("flat"), dict(layer_loop=bad))


@pytest.mark.parametrize("layout", ["flat", "composite"])
def test_the_override_describes_the_unrolled_stack(layout):
    config = _config(layout)
    apply_text_config_overrides(config, dict(layer_loop=LOOP, max_position_embeddings=4096))
    text = config.get_text_config()
    assert text.num_hidden_layers == 6
    assert text.layer_types == UNROLLED_TYPES
    assert text.layer_loop == LOOP
    assert text.max_position_embeddings == 4096


@pytest.mark.parametrize("layout", ["flat", "composite"])
def test_the_sampler_is_told_the_same_stack_as_the_trainer(tmp_path, layout):
    _config(layout).save_pretrained(tmp_path)
    values = dict(layer_loop=LOOP, num_hidden_layers=6, layer_types=UNROLLED_TYPES)
    expected = values if layout == "flat" else dict(text_config=values)
    assert text_config_hf_overrides(str(tmp_path), dict(layer_loop=LOOP)) == expected


def test_overrides_without_a_loop_send_only_their_own_keys(tmp_path):
    _config("composite").save_pretrained(tmp_path)
    overrides = dict(max_position_embeddings=4096)
    assert text_config_hf_overrides(str(tmp_path), overrides) == dict(text_config=overrides)


def test_a_stack_is_unrolled_once(tmp_path):
    config = _config("flat")
    apply_text_config_overrides(config, dict(layer_loop=LOOP))
    config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="already"):
        apply_text_config_overrides(AutoConfig.from_pretrained(tmp_path), dict(layer_loop=LOOP))


def test_a_family_without_loop_support_is_refused():
    config = Qwen3Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, vocab_size=64)
    with pytest.raises(ValueError, match="qwen3"):
        apply_text_config_overrides(config, dict(layer_loop=LOOP))
