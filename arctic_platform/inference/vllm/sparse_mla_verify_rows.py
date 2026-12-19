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

"""Keep speculative verify rows off sparse MLA's MHA prefill paths."""

from functools import wraps


def ensure_sparse_mla_verify_rows_skip_mha() -> None:
    from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonMetadataBuilder
    from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute

    original = SparseMLACommonMetadataBuilder.build
    if getattr(original, "_arctic_verify_rows", False):
        return

    @wraps(original)
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = original(self, common_prefix_len, common_attn_metadata, fast_build)
        prefill = metadata.prefill
        is_prefilling = common_attn_metadata.is_prefilling
        if prefill is not None and is_prefilling is not None:
            rows = slice(metadata.num_decodes, metadata.num_decodes + metadata.num_prefills)
            if not is_prefilling[rows].all():
                # Host context lengths can include rejected drafts under async scheduling.
                prefill.route = SparseMLAPrefillRoute.SPARSE_MQA
                prefill.topk_mask_workspace = None
        return metadata

    build._arctic_verify_rows = True
    SparseMLACommonMetadataBuilder.build = build
