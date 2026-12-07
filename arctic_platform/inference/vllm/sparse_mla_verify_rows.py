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
Eager batches of prefilling rows keep their original path. FULL graphs use the path selected at capture.
"""

from functools import wraps


def ensure_sparse_mla_verify_rows_skip_dense_mha() -> None:
    from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonMetadataBuilder
    from vllm.v1.worker import ubatch_utils

    original = SparseMLACommonMetadataBuilder.build
    if getattr(original, "_arctic_verify_rows", False):
        return

    make_slice = getattr(ubatch_utils, "_make_metadata_with_slice", None)
    if make_slice is not None:
        @wraps(make_slice)
        def slice_with_phase(ubatch_slice, attn_metadata):
            result = make_slice(ubatch_slice, attn_metadata)
            if attn_metadata.is_prefilling is not None:
                result.is_prefilling = attn_metadata.is_prefilling[ubatch_slice.request_slice]
            return result

        ubatch_utils._make_metadata_with_slice = slice_with_phase

    @wraps(original)
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = original(self, common_prefix_len, common_attn_metadata, fast_build)
        prefill = metadata.prefill
        is_prefilling = common_attn_metadata.is_prefilling
        if prefill is not None and is_prefilling is not None:
            rows = slice(metadata.num_decodes, metadata.num_decodes + metadata.num_prefills)
            if not is_prefilling[rows].all():
                # Host context lengths can include rejected drafts under async scheduling.
                prefill.use_dense_mha = False
                prefill.topk_mask_workspace = None
        return metadata

    build._arctic_verify_rows = True
    SparseMLACommonMetadataBuilder.build = build
