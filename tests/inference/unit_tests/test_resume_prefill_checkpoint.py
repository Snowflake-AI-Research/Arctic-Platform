# Copyright 2026 Snowflake Inc.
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
"""CPU replay and next-turn lookup with vLLM's split, cache manager and completion hold."""

import random
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import compute_mamba_prefill_checkpoints
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, MambaSpec, MLAAttentionSpec
from vllm.v1.request import Request, RequestStatus

from arctic_platform.inference.vllm.required_patches import apply_required_vllm_patches
from arctic_platform.inference.vllm.resume_prefill_checkpoint import (
    RESUME_PREFILL_CHECKPOINT_KEY,
    bind_resume_prefill_checkpoint,
)

HASH = 16
DCP = 8
RETENTION = HASH * DCP
# A budget that is not a multiple of the retention interval, so chunk ends drift off retained positions.
BUDGET = 200


@pytest.fixture(autouse=True)
def _patches():
    apply_required_vllm_patches()
    init_none_hash(sha256)


def _scheduler(key, *, retention=RETENTION, state_block=HASH, speculative=False):
    config = KVCacheConfig(
        num_blocks=4_096,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"mla": KVCacheLayerConfig(
                FullAttentionManager.config(),
                MLAAttentionSpec(block_size=HASH, num_kv_heads=1, head_size=1, dtype=torch.float32),
            )}),
            KVCacheGroup.from_layers({"mamba": KVCacheLayerConfig(
                MambaManager.config(
                    enable_prefix_caching=True, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16,
                ),
                MambaSpec(block_size=state_block, shapes=((1,),), dtypes=(torch.float32,)),
            )}),
        ],
        prefix_cache_retention_interval=retention,
    )
    max_len = 2 * state_block if state_block > HASH else 1 << 16
    manager = KVCacheManager(config, max_model_len=max_len, scheduler_block_size=RETENTION, hash_block_size=HASH,
                             enable_caching=True, dcp_world_size=DCP)  # fmt: skip
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.vllm_config = SimpleNamespace(
        additional_config={RESUME_PREFILL_CHECKPOINT_KEY: key}, speculative_config=object() if speculative else None
    )
    scheduler.kv_cache_manager = manager
    scheduler.cache_config = SimpleNamespace(block_size=HASH)
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    scheduler.block_size = RETENTION
    scheduler.hash_block_size = HASH
    scheduler.max_num_scheduled_tokens = BUDGET
    scheduler.use_eagle_block_drop = False
    scheduler.num_hash_lookahead_tokens = 0
    scheduler.mamba_partial_cache_hit = manager.coordinator.enable_partial_hash_hits
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_prefill_checkpoint_alignment = 16
    scheduler.mamba_shared_prefix_checkpoint = False
    # What the patched `Scheduler.__init__` runs after vLLM's own.
    bind_resume_prefill_checkpoint(scheduler)
    return scheduler


def _request(request_id, tokens):
    params = SamplingParams(max_tokens=1 << 15)
    params.update_from_generation_config({}, eos_token_id=None)
    request = Request(request_id=request_id, prompt_token_ids=tokens, sampling_params=params, pooling_params=None,
                      block_hasher=get_request_block_hasher(HASH, sha256))  # fmt: skip
    return request


class _Engine:
    def __init__(self, key, decodes, **layout):
        self.scheduler = _scheduler(key, **layout)
        self.manager = self.scheduler.kv_cache_manager
        self.mamba = next(
            m for m in self.manager.coordinator.single_type_managers if isinstance(m, MambaManager)
        )
        self.decodes = decodes  # other requests' decode tokens in every step
        self.waiting, self.running, self.chunks, self.state_at, self.ends = [], [], {}, {}, {}

    def _run(self, request, num_new, hit=0, blocks=None):
        start = request.num_computed_tokens + hit
        extra = dict(new_computed_blocks=blocks, num_new_computed_tokens=hit) if hit else {}
        assert self.manager.allocate_slots(request, num_new, **extra) is not None
        request.num_computed_tokens = start + num_new
        if start < request.num_tokens - 1:
            self.chunks.setdefault(request.request_id, []).append((start, request.num_computed_tokens))
        # Mamba kernels write the running state at the chunk end and an exported checkpoint into its reserved block.
        table = self.mamba.req_to_blocks[request.request_id]
        running = table[cdiv(request.num_computed_tokens, self.mamba.block_size) - 1]
        self.state_at[running.block_id] = request.num_computed_tokens
        (offset,), (col,) = compute_mamba_prefill_checkpoints(
            [request.num_computed_tokens],
            [num_new],
            HASH,
            self.mamba.block_size,
            16,
            self.mamba.cache_hit_alignment_tokens,
            0,
        )
        if offset and not table[col].is_null:
            self.state_at[table[col].block_id] = start + offset
        for block in table:
            if not block.is_null and block.block_hash is not None:
                assert self.state_at[block.block_id] == block.block_hash_num_tokens

    def step(self):
        budget = BUDGET - self.decodes
        self.manager.new_step_starts()
        for request in self.running:
            num_new = min(request.num_tokens - request.num_computed_tokens, budget)
            num_new = self.scheduler._mamba_block_aligned_split(request, num_new)
            if num_new > 0:
                self._run(request, num_new)
                budget -= num_new
        for request in list(self.waiting):
            blocks, hit, _ = self.manager.get_computed_blocks(request)
            num_new = self.scheduler._mamba_block_aligned_split(request, min(request.num_tokens - hit, budget), hit)
            if num_new <= 0:
                break
            self._run(request, num_new, hit, blocks if hit else None)
            request.status = RequestStatus.RUNNING
            self.waiting.remove(request)
            self.running.append(request)
            budget -= num_new
        _, retained = self.manager.take_kv_cache_block_copies()
        self.manager.block_pool.free_blocks(retained)
        for request in list(self.running):
            if request.num_computed_tokens == request.num_tokens:
                request.append_output_token_ids(30_000 + request.num_tokens)
                if request.num_tokens == self.ends.get(request.request_id):
                    self.running.remove(request)  # finished

    def run_until(self, done):
        while not done():
            self.step()

    def preempt_all(self, clear_cache=True):
        """Recompute running requests after preemption."""
        while self.running:
            request = self.running.pop()
            self.manager.free(request)
            request.status = RequestStatus.PREEMPTED
            request.num_computed_tokens = 0
            self.chunks.pop(request.request_id, None)
            self.waiting.insert(0, request)
        if clear_cache:
            assert self.manager.reset_prefix_cache()


def _turns(key, prompts, ends=None, decodes=8, clear_cache=True, **layout):
    engine = _Engine(key, decodes, **layout)
    requests = []
    for i, (prompt, _, _) in enumerate(prompts):
        requests.append(_request(f"r{i}", [(997 * i + 13 * t) % 20_000 + 1 for t in range(prompt)]))
        engine.waiting.append(requests[-1])
    if ends is None:
        engine.run_until(
            lambda: all(r.num_output_tokens >= before for r, (_, before, _) in zip(requests, prompts, strict=True))
        )
        ends = [r.num_tokens + after for r, (_, _, after) in zip(requests, prompts, strict=True)]
        engine.preempt_all(clear_cache)
    engine.ends = {r.request_id: end for r, end in zip(requests, ends, strict=True)}
    engine.run_until(lambda: not engine.running and not engine.waiting)
    states = [
        sorted(b.block_hash_num_tokens for b in engine.mamba.req_to_blocks[r.request_id]
               if not b.is_null and b.block_hash is not None)
        for r in requests
    ]  # fmt: skip
    for request in requests:
        engine.manager.free(request)
    hits = []
    for request in requests:
        follow_up = _request(f"{request.request_id}+", [*request.all_token_ids, *range(40_000, 40_010)])
        hits.append(engine.manager.get_computed_blocks(follow_up)[1])
    return hits, ends, [engine.chunks.get(r.request_id) for r in requests], states


# (prompt, decoded before the sync, decoded after it); the replay boundary is 16 * floor((prompt - 1) / 16).
ALONE = {
    "boundary between retained states": [(406, 25, 25)],
    "boundary is a retention multiple": [(650, 25, 25)],
    "nothing retained below the boundary": [(300, 25, 25)],
    "decode crossed a retention multiple before the sync": [(496, 40, 10)],
}
STORM = [(406, 25, 25), (650, 25, 40), (300, 60, 5), (496, 40, 10), (1_000, 140, 3), (333, 3, 200), (777, 1, 1)]


@pytest.mark.parametrize("prompts", [*ALONE.values(), STORM], ids=[*ALONE, "several requests recompute at once"])
def test_recomputed_turn_hits_where_a_never_preempted_turn_does(prompts):
    fixed, ends, _, _ = _turns(True, prompts)
    today, ends_today, _, _ = _turns(False, prompts)
    never_preempted, *_ = _turns(True, prompts, ends)
    assert ends_today == ends
    assert fixed == never_preempted
    # The case exercises the defect: without the key some recomputed turn hits short of it.
    assert any(t < n for t, n in zip(today, never_preempted, strict=True))


@pytest.mark.parametrize("prompts", ALONE.values(), ids=ALONE)
def test_a_recompute_alone_ends_at_most_one_more_chunk(prompts):
    # Together, the budget a stop leaves goes to the next request, which can shift its chunks.
    (chunks_fixed,), (chunks_today,) = _turns(True, prompts)[2], _turns(False, prompts)[2]
    assert len(chunks_today) <= len(chunks_fixed) <= len(chunks_today) + 1


@pytest.mark.parametrize("prompts", [*ALONE.values(), STORM], ids=[*ALONE, "several requests at once"])
def test_requests_that_are_not_preempted_are_untouched(prompts):
    ends = [prompt + before + after for prompt, before, after in prompts]
    assert _turns(True, prompts, ends) == _turns(False, prompts, ends)


def test_without_the_key_the_scheduler_keeps_the_default_split():
    from arctic_platform.inference.vllm.hybrid_state_fixes import SchedulerPatch

    native = Scheduler.__dict__["_mamba_block_aligned_split"]
    assert native is SchedulerPatch._mamba_block_aligned_split
    assert "_mamba_block_aligned_split" not in vars(_scheduler(False))
    assert vars(_scheduler(True))["_mamba_block_aligned_split"] is not native
    with pytest.raises(ValueError, match=RESUME_PREFILL_CHECKPOINT_KEY):
        _scheduler("true")


@pytest.mark.parametrize("prompts, boundary", [([(406, 25, 25)], 400), ([(406, 130, 2)], 512)])
def test_prompt_only_retention_preserves_latest_reusable_checkpoint(prompts, boundary):
    replay, ends, chunks, _ = _turns(True, prompts, retention=0)
    assert replay == _turns(False, prompts, ends, retention=0)[0] == [boundary]
    assert _turns(False, prompts, retention=0)[0][0] < boundary
    assert any(end == boundary for _, end in chunks[0])


@pytest.mark.parametrize("retention", [0, RETENTION])
def test_preemption_without_cache_reset_reuses_available_states(retention):
    prompts = [(406, 25, 25), (496, 40, 10)]
    replay, ends, _, _ = _turns(True, prompts, retention=retention, clear_cache=False)
    assert replay == _turns(False, prompts, ends, retention=retention)[0]


@pytest.mark.parametrize("retention", [0, RETENTION, RETENTION * 2])
def test_random_replays_hit_where_never_preempted_requests_do(retention):
    rng = random.Random(retention)
    for _ in range(12):
        prompts = [
            (rng.randrange(30, 900), rng.randrange(1, 200), rng.randrange(1, 60)) for _ in range(rng.choice([1, 3]))
        ]
        fixed, ends, _, _ = _turns(True, prompts, retention=retention)
        assert fixed == _turns(False, prompts, ends, retention=retention)[0]


def test_uncovered_layouts_keep_native_split():
    for layout in (dict(speculative=True), dict(state_block=64), dict(retention=None)):
        assert "_mamba_block_aligned_split" not in vars(_scheduler(True, **layout))
    scheduler = _scheduler(False)
    scheduler.vllm_config.additional_config[RESUME_PREFILL_CHECKPOINT_KEY] = True
    scheduler.kv_cache_manager.coordinator.single_type_managers = tuple(
        manager for manager in scheduler.kv_cache_manager.coordinator.single_type_managers
        if not isinstance(manager, MambaManager)
    )
    bind_resume_prefill_checkpoint(scheduler)
    assert "_mamba_block_aligned_split" not in vars(scheduler)
