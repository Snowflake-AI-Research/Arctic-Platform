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
from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector
from vllm.distributed.aux_output_connector.routed_experts import routed_experts_keys
from vllm.distributed.aux_output_connector.store import BlockObject, BlockObjectStore
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
from vllm.v1.kv_cache_interface import (
    KVCacheConfig, KVCacheGroup, MambaSpec, MLAAttentionSpec, get_reusable_prefix_length,
)
from vllm.v1.request import Request, RequestStatus

from arctic_platform.inference.vllm.required_patches import apply_required_vllm_patches

BLOCK = 16


def _request(request_id, tokens):
    params = SamplingParams(max_tokens=10_000)
    params.update_from_generation_config({}, eos_token_id=None)
    return Request(
        request_id=request_id,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def _cache(dcp, retention=None, lookahead=0):
    config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"mla": FullAttentionManager.layer_config(
                MLAAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
            )}),
            KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(
                MambaSpec(block_size=BLOCK, shapes=((1,),), dtypes=(torch.float32,)), enable_prefix_caching=True
            )}),
        ],
        prefix_cache_retention_interval=retention,
    )
    return KVCacheManager(
        config,
        max_model_len=1 << 16,
        enable_caching=True,
        hash_block_size=BLOCK,
        scheduler_block_size=BLOCK * dcp,
        dcp_world_size=dcp,
        num_hash_lookahead_tokens=lookahead,
    )


@pytest.fixture(autouse=True)
def _apply_patches():
    apply_required_vllm_patches()
    init_none_hash(sha256)


def _scheduler(manager, dcp, lookahead=0):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.cache_config = SimpleNamespace(block_size=BLOCK)
    scheduler.block_size = BLOCK * dcp
    scheduler.hash_block_size = BLOCK
    scheduler.use_eagle_block_drop = False
    scheduler.mamba_partial_cache_hit = manager.coordinator.enable_partial_hash_hits
    scheduler.mamba_has_prefill_checkpoint_blocks = False
    scheduler.mamba_shared_prefix_checkpoint = False
    scheduler.num_hash_lookahead_tokens = lookahead
    return scheduler


def _finish(dcp, prompt_len, output_len, capture=False, retention=None, lookahead=0):
    manager = _cache(dcp, retention, lookahead)
    scheduler = _scheduler(manager, dcp, lookahead)
    scheduler.connector = None
    scheduler.aux_output_connector = AuxOutputSchedulerConnector(manager, manager.kv_cache_config.num_blocks) if capture else None
    first = _request("first", list(range(prompt_len)))
    first.status = RequestStatus.RUNNING
    while first.num_computed_tokens < prompt_len:
        size = scheduler._mamba_block_aligned_split(first, prompt_len - first.num_computed_tokens)
        assert size > 0
        assert manager.allocate_slots(first, size) is not None
        first.num_computed_tokens += size
    for step in range(output_len - 1):
        first.append_output_token_ids(10_000 + step)
        assert manager.allocate_slots(first, 1) is not None
        first.num_computed_tokens += 1

    # The next async step has been scheduled when the stop arrives.
    assert manager.allocate_slots(first, 1) is not None
    first.num_computed_tokens += 1
    first.num_in_flight_tokens = 1
    first.num_output_placeholders = 1
    first.append_output_token_ids(10_000 + output_len - 1)
    first.status = RequestStatus.FINISHED_STOPPED
    assert scheduler._handle_stopped_request(first)
    if capture:
        scheduler.aux_output_connector.request_finished(first)
    manager.free(first)
    manager.new_step_starts()
    return scheduler, first


@pytest.mark.parametrize("prompt_len, output_len", [(130, 206), (257, 300)])
def test_continuation_reuses_the_last_computed_boundary(prompt_len, output_len):
    for dcp in (1, 8):
        scheduler, first = _finish(dcp, prompt_len, output_len)
        manager = scheduler.kv_cache_manager
        computed = prompt_len + output_len - 1
        boundary = computed // BLOCK * BLOCK
        if first.num_tokens % BLOCK == 0:
            assert manager.block_pool.get_cached_block(first.block_hashes[-1], [0]) is None

        follow_up = _request("follow_up", list(first.all_token_ids) + [20_000])
        blocks, hit, _ = manager.get_computed_blocks(follow_up)
        assert hit == boundary
        allocated = manager.allocate_slots(follow_up, 1, new_computed_blocks=blocks, num_new_computed_tokens=hit)
        assert allocated is not None
        if hit % (BLOCK * dcp):
            source = blocks.blocks[0][-1]
            destination = manager.get_blocks(follow_up.request_id).blocks[0][-1]
            copies, retained = manager.take_kv_cache_block_copies()
            assert destination is not source
            assert (source.block_id, destination.block_id) in [(c.src_block_id, c.dst_block_id) for c in copies]
            manager.block_pool.free_blocks(retained)


@pytest.mark.parametrize("output_len, expected", [(4, 288), (37, 336), (141, 432)])
def test_routed_prompt_and_continuation_reuse(output_len, expected):
    scheduler, first = _finish(dcp=8, prompt_len=300, output_len=output_len, capture=True)
    manager = scheduler.kv_cache_manager
    routes = scheduler.aux_output_connector
    resend = _request("resend", list(first.prompt_token_ids))
    continuation = _request("continuation", list(first.all_token_ids))
    prompt_blocks, prompt_hit, _, _ = scheduler._get_local_prefix_cache_hit(resend, routes.max_cache_hit(resend))
    tail_blocks, tail_hit, _, _ = scheduler._get_local_prefix_cache_hit(
        continuation, routes.max_cache_hit(continuation)
    )
    assert (prompt_hit, tail_hit) == (288, expected)
    block = prompt_blocks.blocks[0][-1]
    tail = tail_blocks.blocks[0][-1]
    if prompt_hit // manager.coordinator.scheduler_block_size == tail_hit // manager.coordinator.scheduler_block_size:
        assert tail is block

    metadata = routes.build_connector_meta(SimpleNamespace(num_scheduled_tokens={}), {})
    keys = routed_experts_keys(first.block_hashes[:tail_hit // BLOCK], "0")
    rows = [BlockObject(key, bytes([i]) * BLOCK) for i, key in enumerate(keys)]
    store = BlockObjectStore(max_bytes=tail_hit, object_nbytes=BLOCK)
    store.put(rows, retain_keys=routed_experts_keys(metadata.retained_block_hashes, "0"))
    store.put([BlockObject("competing", bytes(BLOCK))])
    assert store.get_concatenated(keys) == b"".join(row.payload for row in rows)
    routes.reset()
    reset = routes.build_connector_meta(SimpleNamespace(num_scheduled_tokens={}), {})
    assert sorted(reset.released_block_hashes) == sorted(metadata.retained_block_hashes)
    store.put([], release_keys=routed_experts_keys(reset.released_block_hashes, "0"))
    store.close()
    assert routes.max_cache_hit(continuation) < tail_hit

    manager.evict_blocks({block.block_id, tail.block_id})
    for hit in (prompt_hit, tail_hit):
        assert manager.block_pool.get_cached_block(first.block_hashes[hit // BLOCK - 1], [0]) is None


def test_sparse_retention_keeps_the_decode_resume_hit():
    # vLLM 0.35's Mamba manager caches the latest decode-crossed state on free under sparse
    # retention (keep_decode_resume_state), so every retention reaches the dense hit.
    hits = []
    for retention in (0, BLOCK * 8, None):
        scheduler, parent = _finish(8, 300, 37, retention=retention)
        manager = scheduler.kv_cache_manager
        assert manager.block_pool.get_cached_block(parent.block_hashes[336 // BLOCK - 1], [0])
        hits.append(manager.get_computed_blocks(_request("follow_up", list(parent.all_token_ids)))[1])
    assert hits == [336, 336, 336]


def test_routed_prompt_route_ends_at_the_reusable_prefix_under_lookahead():
    # With hash lookahead (EAGLE), a resend reuses at most get_reusable_prefix_length(prompt, lookahead)
    # tokens, so the prompt's partial route is kept there, not one token before the prompt end.
    prompt_len, lookahead = 289, 2
    scheduler, first = _finish(dcp=8, prompt_len=prompt_len, output_len=37, capture=True, lookahead=lookahead)
    routes = scheduler.aux_output_connector
    reusable = get_reusable_prefix_length(prompt_len, lookahead) // BLOCK
    assert reusable != (prompt_len - 1) // BLOCK

    def kept(end):
        return maybe_convert_block_hash(first.block_hashes[end - 1]) in routes._kv_cached

    assert kept(reusable)
    assert not kept((prompt_len - 1) // BLOCK)
