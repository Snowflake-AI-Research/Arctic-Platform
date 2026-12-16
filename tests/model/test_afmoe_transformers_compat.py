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

import torch

from arctic_platform.model.implementations.afmoe.configuration_afmoe import AfmoeConfig
from arctic_platform.model.implementations.afmoe.modeling_afmoe import AfmoeModel
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal


def test_afmoe_causal_masks_and_backward():
    set_seed(0)
    config = AfmoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_dense_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        sliding_window=4,
        global_attn_every_n_layers=2,
        use_cache=False,
        pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    model = AfmoeModel(config).train()
    hidden = model(input_ids=torch.tensor([[1, 2, 3, 4]])).last_hidden_state
    changed = model(input_ids=torch.tensor([[1, 2, 7, 8]])).last_hidden_state
    torch_assert_equal(hidden[:, :2], changed[:, :2])
    hidden.square().mean().backward()
    assert torch.isfinite(model.embed_tokens.weight.grad).all()
