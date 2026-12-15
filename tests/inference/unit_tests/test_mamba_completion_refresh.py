"""CPU completion ordering: real vLLM managers and block-pool methods, synthetic storage, no GPU kernels."""

from collections import deque
import itertools
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator, KVCacheCoordinator, replay_boundaries
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec, prefix_lookup_groups
from vllm.v1.request import RequestStatus

from arctic_platform.inference.vllm import mamba_completion_refresh
from arctic_platform.inference.vllm import packed_kv_pages
from arctic_platform.inference.vllm import window_prefix_hits


@pytest.fixture(scope="module", autouse=True)
def manager_methods():
    """Patch vLLM's managers once, through the required entry point's helper, with the opt-in KV patches
    (packed_kv_pages, window_prefix_hits) installed alongside; they stay inert without their keys."""
    mamba_completion_refresh.ensure_mamba_completion_refresh()
    packed_kv_pages.ensure_packed_kv_pages_patch()
    window_prefix_hits.ensure_window_prefix_hits_patch()


def test_hash_grain_window_holds_the_block_a_hit_inside_a_block_needs():
    config = SlidingWindowManager.config(sliding_window=2_048)
    assert SlidingWindowManager._contiguous_blocks_for_hit(config, 640) == 4
    assert window_prefix_hits.HashGrainSlidingWindowManager._contiguous_blocks_for_hit(config, 640) == 5


ns = {
    "free_blocks": BlockPool.free_blocks,
    "get_new_blocks": BlockPool.get_new_blocks,
    "_drain_deferred_frees": Scheduler._drain_deferred_frees,
}


def mamba_group(kv_cache_group_id=0):
    spec = MambaSpec(block_size=1, shapes=((1,),), dtypes=(torch.float32,))
    config = MambaManager.layer_config(spec, enable_prefix_caching=True, num_prefill_checkpoint_blocks=1)
    return KVCacheGroup.from_layers({f"mamba{kv_cache_group_id}": config})


def mamba_manager(pool, kv_cache_group_id=0, group=None):
    return MambaManager(
        group or mamba_group(kv_cache_group_id),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=kv_cache_group_id,
        scheduler_block_size=1,
    )


class Queue:
    def __init__(self):
        self.blocks = deque()

    def append_n(self, blocks):
        self.blocks.extend(blocks)

    def prepend_n(self, blocks):
        self.blocks.extendleft(reversed(blocks))

    def popleft_n(self, n):
        return [self.blocks.popleft() for _ in range(n)]

    def remove(self, block):
        self.blocks.remove(block)


class Block:
    def __init__(self, name, pool):
        self.name = self.block_hash = name
        self.pool = pool._weak_self
        self.is_null = False
        self.ref_cnt = 1
        self.block_id = len(pool.ids)
        pool.ids.append(self)


def setup(retained, active_last=False):
    queue = Queue()
    mapping = {}
    pool = SimpleNamespace(
        free_block_queue=queue,
        enable_caching=True,
        hash_block_size=1,
        _reuse_watchers={},
        metrics_collector=None,
        cached_block_hash_to_block=SimpleNamespace(get_one_block=mapping.get),
    )
    pool._weak_self = lambda: pool
    pool.ids = []
    pool.free_blocks = lambda blocks: ns["free_blocks"](pool, blocks)
    pool.get_num_free_blocks = lambda: len(queue.blocks)

    def evict(block):
        mapping.pop(block.block_hash, None)
        block.block_hash = None

    pool._maybe_evict_cached_block = evict
    null = Block("NULL", pool)
    null.is_null = True
    blocks = {i: Block(f"M{i}", pool) for i in retained}
    mapping.update((b.block_hash, b) for b in blocks.values())
    pool.null_block = null
    obj = mamba_manager(pool)
    obj.req_to_blocks["r"] = [blocks.get(i, null) for i in range(1, 9)]
    obj._allocated_block_reqs.add("r")
    obj.num_cached_block["r"] = 8
    for i in range(1, 8 if active_last else 9):
        obj._remove_blocks_in_range("r", i - 1, i)
    return obj, pool, blocks, mapping


def finish(obj, deferred):
    pool = obj.block_pool
    if deferred:
        blocks = obj.pop_blocks_for_free("r")
        scheduler = SimpleNamespace(
            deferred_frees=deque([(2, blocks)]), processed_step_seq=1, kv_cache_manager=SimpleNamespace(block_pool=pool)
        )
        snapshot = tuple(pool.free_block_queue.blocks)
        ns["_drain_deferred_frees"](scheduler)
        assert tuple(pool.free_block_queue.blocks) == snapshot
        assert len(scheduler.deferred_frees) == 1
        scheduler.processed_step_seq = 2
        ns["_drain_deferred_frees"](scheduler)
        assert not scheduler.deferred_frees
    else:
        obj.free("r")
    assert "r" not in obj.req_to_blocks
    assert "r" not in getattr(obj, "_retired_checkpoint_hashes", {})


@pytest.mark.parametrize("retained", [(8,), (4, 8), tuple(range(1, 9))])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("active_last", [False, True])
def test_completion_eviction_order(retained, deferred, active_last):
    obj, pool, blocks, mapping = setup(retained, active_last)
    finish(obj, deferred)
    assert pool.get_num_free_blocks() == len(retained)
    assert all(b.ref_cnt == 0 for b in blocks.values())
    order = [b.name for b in pool.free_block_queue.blocks]
    expected = [f"M{i}" for i in reversed(retained)]
    assert order == expected, (retained, deferred, active_last, order, expected)
    hits = [max(retained)]
    for _ in retained:
        ns["get_new_blocks"](pool, 1)
        hits.append(max((i for i, b in blocks.items() if b.block_hash is not None), default=0))
    assert hits == [*reversed(retained), 0], hits


@pytest.mark.parametrize("kind", ["stale_hash", "shared_ref", "alias_duplicate", "moved_hash"])
def test_completion_preserves_residency_and_references(kind):
    obj, pool, blocks, mapping = setup((4, 8))
    old = blocks[4]
    if kind == "stale_hash":
        mapping.pop("M4")
        old.block_hash = "OTHER"
        mapping["OTHER"] = old
    elif kind == "shared_ref":
        pool.free_block_queue.remove(old)
        old.ref_cnt = 1
    elif kind == "alias_duplicate":
        mapping["M4"] = blocks[8]
    elif kind == "moved_hash":
        pool.free_block_queue.remove(old)
        old.block_hash = "OTHER"
        old.ref_cnt = 1
        moved = Block("M4", pool)
        moved.ref_cnt = 0
        mapping["M4"] = moved
        pool.free_block_queue.append_n([moved])
    # The request holds its newest checkpoint until completion releases it.
    newest = blocks[8]
    assert newest.ref_cnt == 1 and newest not in pool.free_block_queue.blocks
    before_count = pool.get_num_free_blocks() + 1
    before_refs = {id(b): b.ref_cnt for b in (*blocks.values(), *mapping.values())}
    before_refs[id(newest)] = 0
    finish(obj, True)
    assert pool.get_num_free_blocks() == before_count
    assert all(b.ref_cnt == before_refs[id(b)] for b in (*blocks.values(), *mapping.values()))
    order = [b.name for b in pool.free_block_queue.blocks]
    assert len({id(b) for b in pool.free_block_queue.blocks}) == len(order)
    if kind in {"stale_hash", "alias_duplicate"}:
        assert pool.free_block_queue.blocks[0] is old
    if kind == "shared_ref":
        assert old not in pool.free_block_queue.blocks
    if kind == "moved_hash":
        assert order == ["M8", "M4"]


def test_skipped_checkpoint_rejoins_fenced_release():
    obj, pool, blocks, mapping = setup((4, 8), active_last=True)
    # The final state can be retired separately after the range cursor passed it.
    obj._num_retired_blocks["r"] = 8
    obj.last_state_block_idx["r"] = 7
    obj.remove_skipped_blocks("r", 9)
    assert blocks[8].ref_cnt == 1  # held by the request until completion
    finish(obj, True)
    assert [b.name for b in pool.free_block_queue.blocks] == ["M8", "M4"]


@pytest.mark.parametrize("attention_first", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_hybrid_completion_retains_a_partial_hit(attention_first, deferred, monkeypatch):
    from vllm.v1.core import single_type_kv_cache_manager

    monkeypatch.setattr(single_type_kv_cache_manager, "resolve_block_hashes", lambda hashes, *args, **kwargs: hashes)
    obj, pool, states, mapping = setup((4, 8))
    attention = [Block(f"A{i}", pool) for i in range(1, 9)]
    mapping.update((block.block_hash, block) for block in attention)
    manager = SimpleNamespace(
        cache_blocks_on_free=lambda request: None,
        pop_blocks_for_free=lambda request_id: attention,
        free=lambda request_id: pool.free_blocks(reversed(attention)),
    )
    managers = [manager, obj] if attention_first else [obj, manager]
    coordinator = SimpleNamespace(single_type_managers=managers)
    request = SimpleNamespace(
        request_id="r", status=RequestStatus.FINISHED_STOPPED, shared_prefix_boundary=0, block_hashes=list(range(8))
    )
    if deferred:
        blocks = KVCacheCoordinator.pop_blocks_for_free(coordinator, request)
        scheduler = SimpleNamespace(
            deferred_frees=deque([(2, blocks)]), processed_step_seq=1, kv_cache_manager=SimpleNamespace(block_pool=pool)
        )
        ns["_drain_deferred_frees"](scheduler)
        assert pool.get_num_free_blocks() == 0
        scheduler.processed_step_seq = 2
        ns["_drain_deferred_frees"](scheduler)
    else:
        KVCacheCoordinator.free(coordinator, request)
    pool.hash_block_size = 1
    pool.get_cached_block = lambda h, groups: (
        [mapping[f"{groups[0]}{h + 1}"]] if f"{groups[0]}{h + 1}" in mapping else None
    )
    hits = []
    while True:
        attention_hit = FullAttentionManager.find_longest_cache_hit(
            range(8), 8, ["A"], pool, 1, FullAttentionManager.config(), 1
        )[1]
        hits.append(MambaManager.find_longest_cache_hit(range(8), attention_hit, ["M"], pool, 1, obj.manager_config, 1)[1])
        if not pool.get_num_free_blocks():
            break
        ns["get_new_blocks"](pool, 1)
    assert hits[0] == 8 and hits[-1] == 0
    assert 4 in hits, hits
    assert hits == sorted(hits, reverse=True)


PROMPT, DECODED, WINDOW = 8, 14, 3


def hybrid_turn(*, eagle, window, churn, deferred, resend=False):
    """One finished turn of a hybrid request; returns what the next, longer turn (or an identical resend) can reuse.

    Real vLLM retention masks, retirement, completion release, per-group hit finders and
    hybrid reconciliation; positions are tokens (block size 1). Decode runs past the
    sliding window, so the boundary's recurrent state and window tail retire while the
    attention blocks stay referenced. vLLM 0.35 has no per-manager EAGLE flag: ``eagle``
    is one hash lookahead token, which moves the replay boundary.
    """
    queue, mapping = Queue(), {}
    pool = SimpleNamespace(
        free_block_queue=queue,
        enable_caching=True,
        _reuse_watchers={},
        metrics_collector=None,
        cached_block_hash_to_block=SimpleNamespace(get_one_block=mapping.get),
        hash_block_size=1,
    )
    pool._weak_self = lambda: pool
    pool.ids = []
    pool.free_blocks = lambda blocks: ns["free_blocks"](pool, blocks)
    pool.get_num_free_blocks = lambda: len(queue.blocks)
    pool.get_cached_block = lambda h, gids: (
        [mapping[(g, h)] for g in gids] if all((g, h) in mapping for g in gids) else None
    )

    def evict(block):
        mapping.pop(block.block_hash, None)
        block.block_hash = None

    pool._maybe_evict_cached_block = evict
    pool.null_block = Block("NULL", pool)
    pool.null_block.is_null = True

    def new(key, hashed=True, ref=1):
        block = Block(key, pool)
        block.ref_cnt = ref
        if hashed:
            mapping[key] = block
        else:
            block.block_hash = None
        return block

    others = [new(("other", i), ref=0) for i in range(4)]
    queue.append_n(others)
    attention_spec = AttentionSpec(block_size=1, num_kv_heads=1, head_size=1, dtype=torch.float32, dcp_sharded=False)
    groups = [KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(attention_spec)})]
    attention_blocks = [new((0, i)) for i in range(DECODED)]
    attention = SimpleNamespace(
        block_size=1,
        block_pool=pool,
        dcp_world_size=1,
        retains_longer_hit=False,
        cache_blocks_on_free=lambda request: None,
        pop_blocks_for_free=lambda request_id: attention_blocks,
        free=lambda request_id: pool.free_blocks(reversed(attention_blocks)),
    )
    groups.append(mamba_group(1))
    mamba = mamba_manager(pool, kv_cache_group_id=1, group=groups[1])
    managers = [attention, mamba]
    if window:
        config = SlidingWindowManager.layer_config(attention_spec, sliding_window=WINDOW)
        groups.append(KVCacheGroup.from_layers({"window": config}))
        sliding = SlidingWindowManager(
            groups[2], block_pool=pool, enable_caching=True, kv_cache_group_id=2, scheduler_block_size=1
        )
        managers.append(sliding)
    coordinator = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        attention_groups=prefix_lookup_groups(groups),
        single_type_managers=managers,
        _cache_hit_alignment_tokens=1,
    )
    # Retention 0 (the default): only the replay boundary's state and window tail are hashed.
    boundaries = replay_boundaries(PROMPT, 1 if eagle else 0)
    states = MambaManager.reachable_block_mask(0, DECODED - 1, 1, 1, mamba.manager_config, 0, boundaries)
    mamba.req_to_blocks["r"] = [new((1, i)) if keep else pool.null_block for i, keep in enumerate(states)]
    mamba.req_to_blocks["r"].append(new(("running state",), hashed=False))
    mamba._allocated_block_reqs.add("r")
    if window:
        tail = SlidingWindowManager.reachable_block_mask(0, DECODED, 1, 1, sliding.manager_config, 0, boundaries)
        sliding.req_to_blocks["r"] = [new((2, i), hashed=keep) for i, keep in enumerate(tail)]
    owned = {m.kv_cache_group_id: [b for b in m.req_to_blocks["r"] if not b.is_null] for m in managers[1:]}
    for processed in (PROMPT, DECODED):  # end of prefill, then decode past the window
        for manager in managers[1:]:
            manager.remove_skipped_blocks("r", processed)
    taken = ns["get_new_blocks"](pool, pool.get_num_free_blocks()) if churn else []
    held = {
        m.kv_cache_group_id: sum(
            b.ref_cnt > 0 and b not in taken and not any(b is t for t in m.req_to_blocks["r"])
            for b in owned[m.kv_cache_group_id]
        )
        for m in managers[1:]
    }
    live_window = sum(not b.is_null for b in sliding.req_to_blocks["r"]) if window else 0
    request = SimpleNamespace(
        request_id="r", status=RequestStatus.FINISHED_STOPPED, shared_prefix_boundary=0, block_hashes=[]
    )
    if deferred:
        blocks = KVCacheCoordinator.pop_blocks_for_free(coordinator, request)
        scheduler = SimpleNamespace(
            deferred_frees=deque([(2, blocks)]), processed_step_seq=1, kv_cache_manager=SimpleNamespace(block_pool=pool)
        )
        ns["_drain_deferred_frees"](scheduler)
        scheduler.processed_step_seq = 2
        ns["_drain_deferred_frees"](scheduler)
    else:
        KVCacheCoordinator.free(coordinator, request)
    everything = [*others, *attention_blocks, *itertools.chain(*owned.values())]
    assert pool.get_num_free_blocks() == len(everything) - len(taken)
    assert all(b.ref_cnt == 0 for b in everything if b not in taken)
    if resend:  # the identical prompt again: hashes of the prompt only, capped one token short
        hit = HybridKVCacheCoordinator.find_longest_cache_hit(coordinator, list(range(PROMPT)), PROMPT - 1)[1]
    else:
        hit = HybridKVCacheCoordinator.find_longest_cache_hit(coordinator, list(range(DECODED + 2)), DECODED + 1)[1]
    return SimpleNamespace(
        hit=hit,
        boundary=min(boundaries) if resend else max(boundaries),
        held=held,
        live_window=live_window,
        tail=WINDOW - 1,  # cdiv(WINDOW - 1, block_size 1): the window tail a hit needs
        window_cap=SlidingWindowManager.max_admission_blocks(sliding.manager_config, 1, 0, DECODED + 2) if window else None,
    )


@pytest.mark.parametrize("eagle,window", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("churn", [False, True])
def test_hybrid_turn_keeps_its_boundary_through_the_run(eagle, window, churn, deferred, manager_methods):
    """Allocation churn while a request decodes must not cost the next turn its prefix."""
    turn = hybrid_turn(eagle=eagle, window=window, churn=churn, deferred=deferred)
    assert turn.hit == turn.boundary, turn


@pytest.mark.parametrize("eagle,window", [(False, False), (False, True), (True, True)])
def test_hybrid_turn_holds_at_most_one_boundary_per_group(eagle, window, manager_methods):
    """The extra pages a running request keeps are one recurrent state and one window tail."""
    turn = hybrid_turn(eagle=eagle, window=window, churn=True, deferred=False)
    assert turn.held[1] <= 1, turn
    if window:
        assert turn.held[2] <= turn.tail, turn
        # vLLM's admission invariant: a request's real-held window blocks stay within its cap.
        assert turn.live_window + turn.held[2] <= turn.window_cap, turn


@pytest.mark.parametrize("eagle,window", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("deferred", [False, True])
def test_identical_resend_hits_on_an_idle_engine(eagle, window, deferred, manager_methods):
    """An identical prompt sent again after the first finished reuses at least its replay boundary."""
    turn = hybrid_turn(eagle=eagle, window=window, churn=False, deferred=deferred, resend=True)
    # vLLM 0.32 moved the EAGLE margin out of the finder, so its resend hit can sit one block higher.
    assert turn.hit >= turn.boundary > 0, turn
