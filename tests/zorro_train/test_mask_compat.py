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
from transformers import Qwen3Config
from transformers.masking_utils import create_causal_mask

from arctic_platform.rl.zorro_train.qwen_model_patcher import _build_mask_kwargs


def test_build_mask_kwargs_uses_installed_cache_api():
    config = Qwen3Config(hidden_size=16, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    config._attn_implementation = "eager"
    inputs = torch.zeros(1, 4, 16)
    kwargs = _build_mask_kwargs(create_causal_mask, config, inputs, None, None, None, None)
    mask = create_causal_mask(**kwargs)
    assert mask[0, 0, 0, 1] < 0
    assert mask[0, 0, 1, 0] == 0
