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

"""Sparse MLA: rows that are not prefilling never take the dense-MHA prefill path.

The dense-MHA prefill path attends to each request's cached context through a gather planned on the host from
``CommonAttentionMetadata.seq_lens_cpu_upper_bound``. That bound is exact for prefill rows, but for a speculative
verify row under async scheduling it counts the previous step's rejected draft tokens as accepted. The plan then
covers the step's own first tokens too, so every row of the request attends to them without a causal mask.

A verify row reaches that path when the builder's reorder threshold is below the verify length. Under decode context
parallelism with ``cp_kv_cache_interleave_size != 1`` the threshold is 1, so every multi-token decode is built as a
prefill. Such rows run sparse MQA instead, which reads the device sequence lengths and the indexer's per-row top-k.
Batches of prefilling rows keep dense MHA.
"""

from functools import wraps


def ensure_sparse_mla_verify_rows_skip_dense_mha() -> None:
    from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonMetadataBuilder

    original = SparseMLACommonMetadataBuilder.build
    if getattr(original, "_arctic_verify_rows", False):
        return

    @wraps(original)
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = original(self, common_prefix_len, common_attn_metadata, fast_build)
        is_prefilling = common_attn_metadata.is_prefilling
        # Microbatch slices (vllm/v1/worker/ubatch_utils.py) carry no is_prefilling.
        if metadata.prefill is not None and metadata.prefill.use_dense_mha and is_prefilling is not None:
            rows = slice(metadata.num_decodes, metadata.num_decodes + metadata.num_prefills)
            metadata.prefill.use_dense_mha = bool(is_prefilling[rows].all())
        return metadata

    build._arctic_verify_rows = True
    SparseMLACommonMetadataBuilder.build = build
