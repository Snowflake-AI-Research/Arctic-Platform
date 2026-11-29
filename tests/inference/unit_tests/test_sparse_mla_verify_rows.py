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

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.attention import sparse_mla_attention

from arctic_platform.inference.vllm import plugin


@pytest.mark.parametrize(
    "is_prefilling, dense",
    [
        ([True, True], True),  # prompt chunks keep dense MHA
        ([False, False], False),  # speculative verify rows built as prefills run sparse MQA
        ([True, False], False),  # a batch mixing both runs sparse MQA
        (None, True),  # microbatch slices carry no is_prefilling
    ],
)
def test_dense_mha_only_for_rows_that_are_prefilling(monkeypatch, is_prefilling, dense):
    monkeypatch.setenv("ARCTIC_INFERENCE_ENABLED", "0")
    # The builder's own choice for a batch whose prefill-classified rows fit index_topk: dense MHA.
    built = SimpleNamespace(num_decodes=1, num_prefills=2, prefill=SimpleNamespace(use_dense_mha=True))
    monkeypatch.setattr(sparse_mla_attention.SparseMLACommonMetadataBuilder, "build", lambda *args: built)
    plugin.arctic_inference_plugin()
    rows = None if is_prefilling is None else torch.tensor([False, *is_prefilling])  # row 0: a 1-token decode
    metadata = sparse_mla_attention.SparseMLACommonMetadataBuilder.build(
        None, 0, SimpleNamespace(is_prefilling=rows)
    )
    assert metadata.prefill.use_dense_mha == dense
