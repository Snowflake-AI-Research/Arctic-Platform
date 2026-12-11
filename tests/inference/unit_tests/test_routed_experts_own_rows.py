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
"""A request's routed-experts capture carries the experts it computed each position with.

Real vLLM scheduler-side and worker-side aux-output connectors, store, buffer and materialization, and a real hybrid
``KVCacheManager`` (MLA + Mamba groups) with decode context parallelism 1 or 8. Each step's forward routes every
position on experts distinct per request, admission and position, so a capture row names the computation it came from.
"""

import hashlib
from threading import Lock
from types import SimpleNamespace
from weakref import finalize

import numpy as np
import pytest
import torch
from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector
from vllm.distributed.aux_output_connector.routed_experts import RoutedExpertsBuffer
from vllm.distributed.aux_output_connector.store import BackgroundBlockObjectStore, BlockObjectStore
from vllm.distributed.aux_output_connector.worker import AuxOutputWorkerConnector
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, MambaSpec, MLAAttentionSpec
from vllm.v1.request import Request, RequestStatus

from arctic_platform.inference.vllm.required_patches import apply_required_vllm_patches

BLOCK, L, K = 16, 3, 2  # hash block, MoE layers, top-k


@pytest.fixture(autouse=True)
def _patches():
    apply_required_vllm_patches()
    init_none_hash(sha256)


def _request(name, tokens, *, max_tokens=2, cold=False):
    params = SamplingParams(max_tokens=max_tokens, prompt_logprobs=0 if cold else None)
    params.update_from_generation_config({}, eos_token_id=None)
    return Request(request_id=name, prompt_token_ids=tokens, sampling_params=params, pooling_params=None,
                   block_hasher=get_request_block_hasher(BLOCK, sha256))  # fmt: skip


class _Engine:
    """Drives the real connectors and cache manager one scheduler step at a time."""

    def __init__(self, dcp, budget=64):
        config = KVCacheConfig(
            num_blocks=256, kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroup.from_layers({"mla": KVCacheLayerConfig(FullAttentionManager.config(),
                    MLAAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32))}),
                KVCacheGroup.from_layers({"mamba": KVCacheLayerConfig(MambaManager.config(enable_prefix_caching=True),
                    MambaSpec(block_size=BLOCK, shapes=((1,),), dtypes=(torch.float32,)))}),
            ],
        )  # fmt: skip
        self.manager = KVCacheManager(config, max_model_len=1 << 12, enable_caching=True, hash_block_size=BLOCK,
                                      scheduler_block_size=BLOCK * dcp, dcp_world_size=dcp)  # fmt: skip
        s = self.sched = Scheduler.__new__(Scheduler)
        s.kv_cache_manager, s.connector, s.running = self.manager, None, []
        s.cache_config, s.block_size, s.hash_block_size = SimpleNamespace(block_size=BLOCK), BLOCK * dcp, BLOCK
        s.use_eagle_block_drop, s.num_hash_lookahead_tokens = False, 0
        s.mamba_partial_cache_hit = self.manager.coordinator.enable_partial_hash_hits
        s.mamba_has_prefill_checkpoint_blocks = s.mamba_shared_prefix_checkpoint = False
        s.max_num_scheduled_tokens, s.scheduler_config = budget, SimpleNamespace(long_prefill_token_threshold=0)
        s.aux_output_connector = self.aux = AuxOutputSchedulerConnector(self.manager, num_objects=1024)
        w = self.worker = AuxOutputWorkerConnector.__new__(AuxOutputWorkerConnector)
        w._store = BackgroundBlockObjectStore(BlockObjectStore(max_bytes=1 << 20, object_nbytes=BLOCK * L * K * 2),
                                              max_pending_batches=16)  # fmt: skip
        w._buffer = RoutedExpertsBuffer(np.dtype(np.uint16), (L, K), BLOCK, 8, budget + 8, 1)
        w._requests, w._generation, w._step_metadata, w._pending_outputs = {}, 0, None, []
        w._lock, w._max_concurrent_batches = Lock(), 1
        finalize(self, w.close)
        self.budget = budget
        self.live, self.attempt, self.hits, self.blocks, self.pages = {}, {}, {}, {}, {}
        self.used, self.capture, self.steps = {}, {}, 0

    def own(self, request, start, n):
        """The experts this admission of ``request`` routes positions ``start..start+n`` to."""
        seed = f"{request.request_id}/{self.attempt[request.request_id]}"
        digests = b"".join(hashlib.sha256(f"{seed}/{p}".encode()).digest() for p in range(start, start + n))
        return (np.frombuffer(digests, np.uint8).reshape(n, 32)[:, : L * K] % 64).astype(np.uint16).reshape(n, L, K)

    def chunk(self, r, budget, hit=0, blocks=None):
        """The step's tokens for ``r``, allocated; None when the cache manager refuses a waiting request."""
        computed = r.num_computed_tokens + hit
        if computed >= r.num_prompt_tokens:
            n = 1
        else:
            n = self.sched._mamba_block_aligned_split(r, min(r.num_prompt_tokens - computed, budget), hit)
        return (
            n if self.manager.allocate_slots(r, n, num_new_computed_tokens=hit, new_computed_blocks=blocks) else None
        )

    def schedule(self, waiting):
        """Running requests first, then waiting ones in order, as Scheduler.schedule; returns the step's batch."""
        self.manager.new_step_starts()
        batch, budget = [], self.budget
        for r in self.sched.running:
            n = self.chunk(r, budget)
            assert n is not None
            batch.append((r, n))
            budget -= n
        for r in list(waiting):
            if budget <= 0:
                break
            blocks, hit, _, _ = self.sched._get_local_prefix_cache_hit(r, self.aux.max_cache_hit(r))
            n = self.chunk(r, budget, hit, blocks)
            if n is None:  # vLLM stops admitting for this step
                break
            r.num_computed_tokens, r.status = hit, RequestStatus.RUNNING
            self.hits[r.request_id], self.blocks[r.request_id] = hit, blocks
            waiting.remove(r)
            self.sched.running.append(r)
            self.live[r.request_id] = r
            self.attempt[r.request_id] = self.attempt.get(r.request_id, -1) + 1
            batch.append((r, n))
            budget -= n
        return batch

    def step(self, waiting=(), drafts=None):
        """One scheduler step and forward, then the scheduler consumes the step's output. ``drafts`` maps a decoding
        request to draft positions verified in this step and all rejected."""
        batch = [(r, n + (drafts or {}).get(r.request_id, 0)) for r, n in self.schedule(waiting)]
        metadata = self.aux.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={r.request_id: n for r, n in batch}), dict(self.live)
        )
        self.worker.begin_step(metadata)
        self.steps += 1
        if not batch:  # a step that runs no request still delivers the metadata
            return
        qsl = np.concatenate([[0], np.cumsum([n for _, n in batch])]).astype(np.int64)
        starts = np.array([r.num_computed_tokens for r, _ in batch], np.int64)
        rows = np.concatenate([self.own(r, r.num_computed_tokens, n) for r, n in batch])
        rejected = np.array([(drafts or {}).get(r.request_id, 0) for r, _ in batch], np.int64)
        for end, count in zip(qsl[1:], rejected):
            rows[end - count : end] = np.iinfo(rows.dtype).max
        sampled = np.array([int(r.num_computed_tokens + n >= r.num_prompt_tokens) for r, n in batch])
        output = self.worker._commit_output(SimpleNamespace(
            request_ids=[r.request_id for r, _ in batch], token_starts=starts, query_start_loc=qsl,
            routed_experts=rows, num_sampled=sampled, num_rejected=rejected))  # fmt: skip
        for (r, n), at, emit, drop in zip(batch, qsl, sampled, rejected):
            accepted = n - drop
            used = self.used.setdefault(r.request_id, {})
            for p in range(accepted):
                used[r.num_computed_tokens + p] = rows[at + p]
            r.num_computed_tokens += accepted
            if emit:
                r.append_output_token_ids(50_000 + len(r.output_token_ids))
                got = self.aux.take_output(r, output)
                capture = self.capture.setdefault(r.request_id, [])
                assert got is not None and len(capture) + len(got) == r.num_tokens - 1
                capture.extend(got)
            if r.num_output_tokens == r.sampling_params.max_tokens:
                self.finish(r)

    def finish(self, r, preempt=False):
        if not preempt:  # Scheduler._handle_stopped_request, with #543's endpoints
            r.status = RequestStatus.FINISHED_LENGTH_CAPPED
            r.num_in_flight_tokens = r.num_output_placeholders = 0
            assert self.sched._handle_stopped_request(r)
        self.pages[r.request_id] = [block.block_id for block in self.manager.get_blocks(r.request_id).blocks[0]]
        self.aux.request_finished(r)
        self.manager.free(r)
        self.sched.running.remove(r)
        if preempt:  # Scheduler._preempt_request
            r.status, r.num_computed_tokens = RequestStatus.PREEMPTED, 0
            self.capture.pop(r.request_id, None)
        else:
            del self.live[r.request_id]

    def run(self, *requests):
        waiting = list(requests)
        while waiting or self.sched.running:
            self.step(waiting)

    def mismatch(self, name):
        """Captured positions whose returned experts are not the ones the request computed them with."""
        used, capture = self.used[name], self.capture[name]
        return [p for p, row in enumerate(capture) if p in used and not np.array_equal(row, used[p])]

    def rows(self, name, positions):
        return np.array(self.capture[name])[positions]


SHARED = list(range(1000, 1000 + 5 * BLOCK))  # five whole blocks, shorter than a DCP 8 page


@pytest.mark.parametrize("dcp", [1, 8])
def test_a_request_reexecuting_held_blocks_returns_the_experts_it_computed(dcp):
    """The tracker reproduction: B executes the five blocks A published and still holds, in a prefill longer than one
    step (DCP 8: its hit is floored to the page, 0; DCP 1: it skips the cache read for prompt log-probs)."""
    engine = _Engine(dcp)
    engine.run(_request("a", SHARED + list(range(2000, 2053))))
    engine.run(_request("b", SHARED + list(range(3000, 3053)), cold=dcp == 1))
    assert engine.hits["b"] == 0
    assert engine.mismatch("b") == [] and engine.mismatch("a") == []
    shared = slice(0, len(SHARED))
    assert (engine.rows("a", shared) != engine.rows("b", shared)).any(axis=(1, 2)).all()


def test_an_identical_prompt_prefilled_alongside_returns_its_own_experts():
    """DCP 8, two identical prompts admitted in one step: B's first chunk shares the step with A's whole prefill, so B
    computes the blocks A publishes, over two steps, from a hit floored to the page."""
    engine = _Engine(8, budget=128)
    prompt = SHARED + list(range(2000, 2020))  # six whole blocks, inside the first DCP 8 page
    engine.run(_request("a", prompt), _request("b", prompt))
    assert engine.hits == {"a": 0, "b": 0} and engine.steps > 2
    assert engine.mismatch("a") == engine.mismatch("b") == []
    blocks = slice(BLOCK, 6 * BLOCK)  # B's first block shares A's batch, where the later payload is kept
    assert (engine.rows("a", blocks) != engine.rows("b", blocks)).any(axis=(1, 2)).all()


def test_a_multi_step_prefill_returns_cached_rows_below_its_hit_and_its_own_above():
    """DCP 8: B's hit covers A's first page; B computes A's next two held blocks and its own text in three steps."""
    engine = _Engine(8)
    common = list(range(1000, 1000 + 10 * BLOCK))
    engine.run(_request("a", common + list(range(2000, 2040))))
    engine.run(_request("b", common + list(range(3000, 3040))))
    hit = engine.hits["b"]
    assert hit == 8 * BLOCK
    served = slice(0, hit)
    assert engine.mismatch("b") == [] and np.array_equal(engine.rows("a", served), engine.rows("b", served))


def test_a_request_preempted_before_its_first_output_returns_the_experts_of_its_recompute():
    engine = _Engine(8)
    a = _request("a", SHARED + list(range(2000, 2053)))
    engine.step([a])  # the first chunk publishes four blocks; nothing is emitted yet
    assert "a" not in engine.capture
    engine.finish(a, preempt=True)
    engine.step()
    engine.run(a)
    assert engine.attempt["a"] == 1 and engine.mismatch("a") == []


def test_a_continuation_returns_the_stored_rows_of_its_hit_unchanged():
    engine = _Engine(1)
    a = _request("a", SHARED + list(range(2000, 2053)))
    engine.run(a)
    engine.run(_request("c", list(a.all_token_ids) + list(range(4000, 4040))))
    hit = engine.hits["c"]
    assert hit == (a.num_tokens - 1) // BLOCK * BLOCK
    assert np.array_equal(engine.rows("a", slice(0, hit)), engine.rows("c", slice(0, hit)))
    assert engine.mismatch("c") == []


def test_a_reexecution_after_a_prefix_cache_reset_returns_its_own_experts():
    engine = _Engine(8)
    engine.run(_request("a", SHARED + list(range(2000, 2053))))
    engine.aux.reset()
    assert engine.manager.reset_prefix_cache()
    engine.run(_request("b", SHARED + list(range(3000, 3053))))
    assert engine.mismatch("b") == []


@pytest.mark.parametrize("finish_prefill", [True, False], ids=["emit", "shutdown"])
def test_staged_prefill_is_released(finish_prefill):
    engine = _Engine(1)
    a = _request("a", list(range(1000, 1080)))
    engine.step([a])
    assert "a" in engine.worker._buffer._own
    if finish_prefill:
        engine.step()
        assert a.num_output_tokens == 1
    else:
        engine.worker.close()
    assert "a" not in engine.worker._buffer._own


def test_rejected_draft_positions_are_neither_returned_nor_kept():
    engine = _Engine(1)
    a = _request("a", list(range(2000, 2020)), max_tokens=3)
    engine.step([a])
    while not a.num_output_tokens:  # the prefill, up to the first output token
        engine.step()
    engine.step(drafts={"a": 2})  # one decode position verified with two drafts, both rejected
    engine.run()
    assert len(engine.capture["a"]) == a.num_tokens - 1 and engine.mismatch("a") == []


def test_known_limit_a_short_continuation_reads_the_first_registered_page():
    """Not desired, documented: identical prompts at DCP 8 each compute the prompt's last page and each register its
    final hash boundary. When a continuation's decoded tail ends inside the block of that boundary, the lookup returns
    the first-registered page, so B's continuation runs on A's KV while B's capture carries the experts B computed."""
    # The hit inside a DCP page needs the endpoint the decoded-tail prefix-hit patch retains.
    pytest.importorskip("arctic_platform.inference.vllm.decoded_tail_prefix_hit")
    engine = _Engine(8, budget=128)
    prompt = SHARED + list(range(2000, 2020))
    a, b = _request("a", prompt), _request("b", prompt)
    engine.run(a, b)
    c = _request("c", list(b.all_token_ids) + list(range(4000, 4004)))
    blocks, hit, _, _ = engine.sched._get_local_prefix_cache_hit(c, engine.aux.max_cache_hit(c))
    assert engine.hits == {"a": 0, "b": 0} and hit == 6 * BLOCK
    assert engine.pages["a"][0] != engine.pages["b"][0] and blocks.blocks[0][0].block_id == engine.pages["a"][0]
    assert engine.mismatch("b") == []  # B's capture is its own
    blocks_b_computed = slice(BLOCK, hit)
    assert (engine.rows("a", blocks_b_computed) != engine.rows("b", blocks_b_computed)).any(axis=(1, 2)).all()
