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
from packaging.version import Version
from vllm import __version__ as vllm_version

if Version(vllm_version) >= Version("0.34.0"):
    pytest.skip("ModelRunner V1 metadata applies to vLLM 0.33", allow_module_level=True)
from vllm.model_executor.layers.attention import mla_attention
from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonImpl
from vllm.utils import torch_utils
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadataBuilder
from vllm.v1.worker.ubatch_utils import UBatchSlice, split_attn_metadata

from arctic_platform.inference.vllm import plugin


@pytest.fixture(autouse=True)
def cpu_plugin(monkeypatch):
    monkeypatch.setenv("ARCTIC_INFERENCE_ENABLED", "0")
    monkeypatch.setattr(mla_attention, "PIN_MEMORY", False)
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    plugin.arctic_inference_plugin()


def common_metadata(query_lens, contexts, rejected, phase):
    query = torch.tensor(query_lens, dtype=torch.int32)
    offsets = torch.nn.functional.pad(query.cumsum(0, dtype=torch.int32), (1, 0))
    seq_lens = query + torch.tensor(contexts, dtype=torch.int32)
    upper = seq_lens + torch.tensor(rejected, dtype=torch.int32)
    n = len(query)
    return CommonAttentionMetadata(
        query_start_loc=offsets, query_start_loc_cpu=offsets, seq_lens=seq_lens,
        num_reqs=n, num_actual_tokens=sum(query_lens), max_query_len=max(query_lens), max_seq_len=int(upper.max()),
        block_table_tensor=torch.zeros(n, 32, dtype=torch.int32), slot_mapping=torch.arange(sum(query_lens)),
        seq_lens_cpu_upper_bound=upper, is_prefilling=torch.tensor(phase) if phase is not None else None,
    )


def build_on_cpu(common, dcp=8):
    # Supply the buffers normally allocated for a CUDA worker and its DCP group.
    builder = FlashMLASparseMetadataBuilder.__new__(FlashMLASparseMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.model_config = SimpleNamespace(dtype=torch.bfloat16)
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None, sparse_mla_force_mqa=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    builder.kv_cache_spec = SimpleNamespace(block_size=64)
    builder.use_pcp = False
    builder.dcp_world_size = dcp
    builder.cp_kv_cache_interleave_size = builder.dcp_local_block_size = 4
    builder.dcp_virtual_block_size = 4 * dcp
    builder.dcp_manager = None
    builder.topk_mask_workspace = torch.empty(32768, dtype=torch.int32)
    builder.topk_tokens = 2048
    builder._init_reorder_batch_threshold(128, supports_dcp_with_varlen=False)
    builder.chunked_prefill_workspace_size = 2048
    builder.chunked_prefill_workspace = torch.empty(2048 + 2048 // dcp, 1)
    # Precompute request IDs on CPU in place of the Triton search.
    query = common.query_start_loc_cpu.diff()
    common._token_to_req_indices_cache = torch.arange(common.num_reqs, dtype=torch.int32).repeat_interleave(query)
    builder.req_id_per_token_buffer = torch.empty_like(common._token_to_req_indices_cache)
    builder._context_lens_cpu = torch.empty(common.num_reqs, dtype=torch.int32)
    builder._prefill_backend = SimpleNamespace(prepare_metadata=lambda prefill: None)
    builder.use_fp8_kv_cache = builder.fp8_use_mixed_batch = False
    return builder.build(0, common)


@pytest.mark.parametrize(
    "phase, rejected, dense",
    [
        ([True, True], 0, True),
        ([False], 3, False),
        ([True, False], 3, False),
        (None, 0, True),
    ],
)
@pytest.mark.parametrize("ubatch", [False, True])
def test_dense_context_contains_only_previous_positions(phase, rejected, dense, ubatch):
    # One single-token decode, then eight queries per prefill-classified request.
    n = len(phase) if phase else 1
    p = 33
    common = common_metadata(
        [1] + [8] * n, [16] + [0] * (n - 1) + [p], [0] * n + [rejected],
        [False, *phase] if phase is not None else None,
    )
    if ubatch:
        [common] = split_attn_metadata([UBatchSlice(slice(1, n + 1), slice(1, 1 + 8 * n))], common)
    metadata = build_on_cpu(common)
    assert (metadata.num_decodes, metadata.num_prefills) == (int(not ubatch), n)
    # Only the last request has cached prefill context. Tag each emulated rank's gather with global KV positions.
    [chunk] = metadata.prefill.chunked_context.chunks
    local = torch.arange(chunk.num_local_context_tokens) + chunk.local_starts[0]
    ranks = torch.arange(8)[:, None]
    tagged = ((local // 4) * 32 + ranks * 4 + local % 4).reshape(-1, 1, 1)
    positions, _ = mla_attention.reorg_kvcache(
        tagged, tagged, chunk.padded_local_seq_lens, chunk.local_context_lens_allranks,
        chunk.local_starts, chunk.num_context_tokens, chunk.max_seq_len, chunk.num_local_context_tokens,
    )
    if metadata.prefill.use_dense_mha:
        assert sorted(positions.flatten().tolist()) == list(range(p))
    assert metadata.prefill.use_dense_mha == dense


def test_masked_mha_selector_cannot_restore_dense_for_short_verify():
    p = 1014
    common = common_metadata([8, 7, 512], [64, p, 0], [0, 2, 0], [False, False, True])
    metadata = build_on_cpu(common, dcp=1)
    assert (metadata.num_decodes, metadata.num_prefills) == (1, 2)
    # SM100 FlashMLA, bf16, TP8. The 512-token prompt qualifies the suffix for the masked-MHA heuristic.
    layer = SimpleNamespace(
        hisparse_cache=None, prefill_backend=metadata.prefill.prefill_backend, qk_nope_head_dim=128,
        qk_rope_head_dim=64, v_head_dim=128, attn_backend=SimpleNamespace(get_name=lambda: "FLASHMLA_SPARSE"),
        impl=SimpleNamespace(masked_mha_available=True, dcp_world_size=1,
                             masked_mha_workspace_fits=SparseMLACommonImpl.masked_mha_workspace_fits),
        _vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=8),
                                     attention_config=SimpleNamespace(sparse_mla_force_mqa=False)),
    )
    assert metadata.prefill_max_seq_len <= metadata.topk_tokens
    if mla_attention.MLAAttention._use_sparse_mha(layer, metadata):
        # At this length SparseMLACommonImpl.forward_mha takes its dense branch.
        [chunk] = metadata.prefill.chunked_context.chunks
        assert chunk.num_context_tokens <= p
