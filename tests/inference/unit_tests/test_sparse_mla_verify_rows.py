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

import numpy as np
import pytest
import torch
pytest.importorskip("vllm")

from vllm.model_executor.layers.attention import mla_attention
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl, SparseMLACommonMetadataBuilder,
)
from vllm.utils import torch_utils
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadataBuilder
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.ubatch_utils import _slice_input_batch
from vllm.v1.worker.ubatch_utils import UBatchSlice

pytestmark = pytest.mark.skipif(
    not hasattr(mla_attention.MLACommonPrefillMetadata, "use_dense_mha"),
    reason="vLLM 0.35 picks the sparse MLA prefill path by route; these cases still assert use_dense_mha",
)

from arctic_platform.inference.vllm.sparse_mla_verify_rows import ensure_sparse_mla_verify_rows_skip_mha


@pytest.fixture
def patch(monkeypatch):
    monkeypatch.setattr(mla_attention, "PIN_MEMORY", False)
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(SparseMLACommonMetadataBuilder, "build", SparseMLACommonMetadataBuilder.build)
    ensure_sparse_mla_verify_rows_skip_mha()
    wrapped = SparseMLACommonMetadataBuilder.build
    ensure_sparse_mla_verify_rows_skip_mha()
    assert SparseMLACommonMetadataBuilder.build is wrapped


def common_metadata(query_lens, contexts, rejected, phase):
    query = torch.tensor(query_lens, dtype=torch.int32)
    offsets = torch.nn.functional.pad(query.cumsum(0, dtype=torch.int32), (1, 0))
    seq_lens = query + torch.tensor(contexts, dtype=torch.int32)
    upper = seq_lens + torch.tensor(rejected, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=offsets, query_start_loc_cpu=offsets, seq_lens=seq_lens,
        num_reqs=len(query), num_actual_tokens=sum(query_lens), max_query_len=max(query_lens),
        max_seq_len=int(upper.max()), block_table_tensor=torch.zeros(len(query), 128, dtype=torch.int32),
        slot_mapping=torch.arange(sum(query_lens)), seq_lens_cpu_upper_bound=upper,
        is_prefilling=torch.tensor(phase) if phase is not None else None,
    )


def build_on_cpu(common, dcp=8, capture=False):
    builder = FlashMLASparseMetadataBuilder.__new__(FlashMLASparseMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.model_config = SimpleNamespace(dtype=torch.bfloat16)
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None, sparse_mla_force_mqa=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    builder.kv_cache_spec = SimpleNamespace(block_size=64)
    builder.use_pcp = builder.use_shardq = False
    builder.dcp_world_size = dcp
    builder.cp_kv_cache_interleave_size = builder.dcp_local_block_size = 4
    builder.dcp_virtual_block_size = 4 * dcp
    builder.dcp_manager = None
    builder.topk_mask_workspace = torch.empty(1_200_000, dtype=torch.int32)
    builder.topk_tokens = 2048
    builder._init_reorder_batch_threshold(128, supports_dcp_with_varlen=False)
    builder.chunked_prefill_workspace_size = 2048
    builder.chunked_prefill_workspace = torch.empty(2048 + 2048 // dcp, 1)
    query = common.query_start_loc_cpu.diff()
    common._token_to_req_indices_cache = torch.arange(common.num_reqs, dtype=torch.int32).repeat_interleave(query)
    builder.req_id_per_token_buffer = torch.empty_like(common._token_to_req_indices_cache)
    builder._context_lens_cpu = torch.empty(common.num_reqs, dtype=torch.int32)
    builder._prefill_backend = SimpleNamespace(prepare_metadata=lambda prefill: None)
    builder.use_fp8_kv_cache = builder.fp8_use_mixed_batch = False
    return builder.build_for_cudagraph_capture(common) if capture else builder.build(0, common)


@pytest.mark.parametrize(
    "phase,rejected,dense",
    [([True, True], 0, True), ([False], 3, False), ([True, False], 3, False), (None, 0, True)],
)
def test_prefill_selection_uses_request_phase(patch, phase, rejected, dense):
    n = len(phase) if phase else 1
    common = common_metadata([1] + [8] * n, [16] + [0] * (n - 1) + [33], [0] * n + [rejected],
                             [False, *phase] if phase is not None else None)
    metadata = build_on_cpu(common)
    assert metadata.prefill.use_dense_mha == dense
    assert (metadata.prefill.topk_mask_workspace is not None) == dense
    if rejected:
        assert metadata.prefill.chunked_context.context_lens_list[-1] == 36


def test_capture_dummy_uses_sparse_path(patch):
    common = common_metadata([8], [33], [3], [False])
    metadata = build_on_cpu(common, capture=True)
    assert metadata.prefill is not None
    assert not metadata.prefill.use_dense_mha
    assert metadata.prefill.topk_mask_workspace is None


def test_v2_microbatch_preserves_phase(patch):
    buffers = InputBuffers(2, 16, torch.device("cpu"))
    batch = InputBatch.make_dummy(2, 16, buffers)
    batch.seq_lens[:] = torch.tensor([8, 41], dtype=torch.int32)
    batch.seq_lens_cpu_upper_bound[:] = torch.tensor([8, 44], dtype=torch.int32)
    batch.is_prefilling_np[:] = np.array([True, False])
    sliced = _slice_input_batch(batch, UBatchSlice(slice(1, 2), slice(8, 16)),
                                torch.empty(2, dtype=torch.int32), torch.empty(1, dtype=torch.int32))
    assert sliced.is_prefilling_np.tolist() == [False]
    assert sliced.seq_lens_cpu_upper_bound.tolist() == [44]
    metadata = build_on_cpu(common_metadata([8], [33], [3], sliced.is_prefilling_np.tolist()))
    assert not metadata.prefill.use_dense_mha
    assert metadata.prefill.topk_mask_workspace is None


def test_masked_mha_cannot_reenter_for_long_mixed_batch(patch):
    common = common_metadata([8, 7, 4096], [64, 1014, 0], [0, 2, 0], [False, False, True])
    metadata = build_on_cpu(common, dcp=1)
    assert (metadata.num_decodes, metadata.num_prefills) == (1, 2)
    assert metadata.prefill_max_seq_len > metadata.topk_tokens
    assert metadata.prefill.chunked_context.context_lens_list == [1016, 0]
    layer = SimpleNamespace(
        hisparse_cache=None, prefill_backend=metadata.prefill.prefill_backend,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
        attn_backend=SimpleNamespace(get_name=lambda: "FLASHMLA_SPARSE"),
        impl=SimpleNamespace(masked_mha_available=True, dcp_world_size=1,
                             masked_mha_workspace_fits=SparseMLACommonImpl.masked_mha_workspace_fits),
        _vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=8),
                                     attention_config=SimpleNamespace(sparse_mla_force_mqa=False)),
    )
    assert not metadata.prefill.use_dense_mha
    assert metadata.prefill.topk_mask_workspace is None
    assert not mla_attention.MLAAttention._use_sparse_mha(layer, metadata)
