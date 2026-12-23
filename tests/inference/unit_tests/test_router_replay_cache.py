import logging
import threading
import time
from collections import OrderedDict

import pytest
import torch

from arctic_platform.inference.server.router_replay import (
    RouterReplayCacheTX,
    RouterReplayDuplicateError,
)
from arctic_platform.inference.server.router_replay.cache import RouterReplayCacheFull
from arctic_platform.inference.server.router_replay.all2all import (
    _compute_plan,
    _PerRankManifest,
)
from arctic_platform.inference.server.router_replay.cache import RouterReplayCacheFull


def _tensor(seq_len: int = 4, n_layers: int = 2, top_k: int = 2, base: int = 1) -> torch.Tensor:
    values = torch.arange(seq_len * n_layers * top_k, dtype=torch.int32) + base
    return values.reshape(seq_len, n_layers, top_k)


def test_tx_cache_default_ttl_is_24_hours(monkeypatch):
    monkeypatch.delenv("ARCTIC_ROUTER_REPLAY_TX_TTL_S", raising=False)

    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    assert cache.ttl_s == 24 * 60 * 60


@pytest.mark.parametrize("as_numpy", [True, False])
def test_host_tx_cache_owns_its_entry_rather_than_the_callers_buffer(as_numpy):
    source = torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2)
    expected = source.clone()
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    cache.put("rr1:a", source.numpy() if as_numpy else source)
    source.fill_(0)

    assert torch.equal(cache.get("rr1:a").tensor(), expected)


def test_tx_cache_evicts_lru_when_full(monkeypatch):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_EVICT_MIN_AGE_S", "0")
    one = _tensor(seq_len=4)
    bytes_one = one.numel()
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=bytes_one)

    cache.put("sid-1", one)
    cache.put("sid-2", one)

    assert "sid-1" not in cache
    assert "sid-2" in cache
    assert cache.stats()["bytes_in_use"] == bytes_one
    assert cache.stats()["n_evicted_lru"] == 1


def test_tx_rejects_an_oversized_capture_without_evicting_an_existing_capture():
    one = _tensor(seq_len=4).to(torch.uint8)
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=one.numel())
    cache.put_new("rr1:kept", one)

    with pytest.raises(RouterReplayCacheFull):
        cache.put_new("rr1:oversized", _tensor(seq_len=5))

    assert cache.held_sample_ids() == ["rr1:kept"]
    assert torch.equal(cache.get("rr1:kept").tensor(), one)


@pytest.mark.parametrize("remove", ["discard", "clear"])
def test_borrowed_prefix_remains_charged_after_removal(remove):
    cache = RouterReplayCacheTX("cpu", max_bytes=16)
    cache.put("parent", torch.zeros((12, 1, 1), dtype=torch.uint8))
    first = cache.acquire_prefix("parent")
    second = cache.acquire_prefix("parent")
    if remove == "discard":
        cache.discard(["parent"])
    else:
        cache.clear()
    assert cache.stats()["bytes_in_use"] == 12
    with pytest.raises(RouterReplayCacheFull):
        cache.put("new", torch.zeros((8, 1, 1), dtype=torch.uint8))
    cache.release_prefix(first)
    assert cache.stats()["bytes_in_use"] == 12
    cache.release_prefix(second)
    assert cache.stats()["bytes_in_use"] == 0
    cache.put("new", torch.zeros((8, 1, 1), dtype=torch.uint8))
    assert cache.stats()["bytes_in_use"] == 8


def test_eviction_does_not_free_a_borrowed_prefix(monkeypatch):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_EVICT_MIN_AGE_S", "0")
    cache = RouterReplayCacheTX("cpu", max_bytes=8)
    cache.put("parent", torch.zeros((4, 1, 1), dtype=torch.uint8))
    prefix = cache.acquire_prefix("parent")
    cache.put("other", torch.ones((4, 1, 1), dtype=torch.uint8))
    cache.put("new", torch.ones((4, 1, 1), dtype=torch.uint8))
    assert "parent" not in cache and cache.stats()["bytes_in_use"] == 8
    cache.release_prefix(prefix)
    assert cache.stats()["bytes_in_use"] == 4


def test_tx_cache_logs_lru_eviction(monkeypatch, caplog):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_EVICT_MIN_AGE_S", "0")
    one = _tensor(seq_len=4)
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=one.numel())
    caplog.set_level(logging.WARNING, logger="arctic_platform.inference.server.router_replay.cache")

    cache.put("sid-1", one)
    cache.put("sid-2", one)

    messages = [record.getMessage() for record in caplog.records]
    assert any("reason=lru" in message for message in messages)
    assert any("new_sample_id=sid-2" in message for message in messages)
    assert any("evicted_count=1" in message for message in messages)
    assert any("evicted_sample_ids_head=['sid-1']" in message for message in messages)
    assert any(f"max_bytes={one.numel()}" in message for message in messages)


def test_tx_cache_logs_ttl_eviction(monkeypatch, caplog):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_TTL_S", "0.001")
    one = _tensor(seq_len=4)
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    caplog.set_level(logging.WARNING, logger="arctic_platform.inference.server.router_replay.cache")

    cache.put("sid-old", one)
    time.sleep(0.01)
    cache.put("sid-new", one)

    messages = [record.getMessage() for record in caplog.records]
    assert any("reason=ttl" in message for message in messages)
    assert any("new_sample_id=sid-new" in message for message in messages)
    assert any("evicted_count=1" in message for message in messages)
    assert any("evicted_sample_ids_head=['sid-old']" in message for message in messages)


def test_tx_cache_snapshot_keeps_tensor_ref_after_discard():
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tensor = _tensor(seq_len=4)
    cache.put("sid-1", tensor)

    snapshot = cache.snapshot()
    removed = cache.discard(["sid-1"])

    assert removed == 1
    assert "sid-1" not in cache
    assert torch.equal(snapshot["sid-1"].tensor(), tensor.to(torch.uint8))


def _held_bytes(cache):
    """The bytes of the distinct chunks the entries hold, recounted from the entries."""
    chunks = {id(chunk): chunk for capture in cache.snapshot().values() for chunk in capture.chunks}
    return sum(chunk.nbytes for chunk in chunks.values())


def test_a_prefix_shared_by_continuations_is_counted_once_and_kept_until_its_last_holder_goes():
    row = 2 * 2  # bytes per position
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    cache.put_new("rr1:parent", _tensor(seq_len=4))
    parent = cache.get("rr1:parent")
    cache.put_new("rr1:child", _tensor(seq_len=2, base=50), prefix=parent)
    cache.put_new("rr1:sibling", _tensor(seq_len=3, base=90), prefix=parent)

    assert cache.get("rr1:child").chunks[0] is cache.get("rr1:sibling").chunks[0] is parent.chunks[0]
    assert torch.equal(cache.get("rr1:sibling").tensor(), torch.cat([_tensor(4), _tensor(3, base=90)]).to(torch.uint8))
    assert cache.stats()["bytes_in_use"] == (4 + 2 + 3) * row == _held_bytes(cache)
    # The parent is sent (and discarded) while both continuations live: its rows stay, counted once.
    assert cache.discard(["rr1:parent"]) == 1
    assert cache.stats()["bytes_in_use"] == (4 + 2 + 3) * row == _held_bytes(cache)
    cache.discard(["rr1:child"])
    assert cache.stats()["bytes_in_use"] == (4 + 3) * row == _held_bytes(cache)
    cache.discard(["rr1:sibling"])
    assert cache.stats()["bytes_in_use"] == 0
    assert torch.equal(parent.tensor(), _tensor(4).to(torch.uint8))  # a holder outside the cache keeps its rows


def test_eviction_at_the_cap_frees_a_shared_prefix_with_its_last_holder(monkeypatch):
    now = [0.0]
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_EVICT_MIN_AGE_S", "0")
    monkeypatch.setattr("arctic_platform.inference.server.router_replay.cache.time.monotonic", lambda: now[0])
    row = 2 * 2
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=(4 + 2 + 3) * row)

    def at(t, action, *args, **kwargs):
        now[0] = t
        return action(*args, **kwargs)

    at(1, cache.put_new, "rr1:parent", _tensor(seq_len=4))
    at(3, cache.put_new, "rr1:child", _tensor(seq_len=2, base=50), prefix=at(2, cache.get, "rr1:parent"))
    in_flight = at(4, cache.get, "rr1:parent")
    at(5, cache.put_new, "rr1:sibling", _tensor(seq_len=3, base=90), prefix=in_flight)
    assert cache.stats()["bytes_in_use"] == cache.max_bytes

    # Least recently used first: the child frees its own 2 rows, the parent nothing (the sibling holds its rows),
    # the sibling its 3 rows and the parent's 4.
    at(6, cache.put_new, "rr1:new", _tensor(seq_len=2, base=20))
    assert cache.held_sample_ids() == ["rr1:new"]
    assert cache.stats()["n_evicted_lru"] == 3 and cache.stats()["bytes_in_use"] == 2 * row == _held_bytes(cache)

    # A request admitted with the evicted parent stores its continuation: the parent's rows are counted again.
    with pytest.raises(RouterReplayCacheFull):
        at(7, cache.put_new, "rr1:late", _tensor(seq_len=6, base=30), prefix=in_flight)
    assert "rr1:late" not in cache and cache.stats()["bytes_in_use"] == _held_bytes(cache)
    cache.discard(["rr1:new"])
    at(8, cache.put_new, "rr1:late", _tensor(seq_len=2, base=30), prefix=in_flight)
    assert cache.stats()["bytes_in_use"] == (4 + 2) * row == _held_bytes(cache)
    assert torch.equal(cache.get("rr1:late").tensor(), torch.cat([_tensor(4), _tensor(2, base=30)]).to(torch.uint8))


def test_cache_peak_bytes_in_use_survives_removal_and_eviction(monkeypatch):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_EVICT_MIN_AGE_S", "0")
    tensor = _tensor(seq_len=4)
    entry_bytes = tensor.numel()
    cache = RouterReplayCacheTX(
        device=torch.device("cpu"),
        max_bytes=3 * entry_bytes,
    )

    cache.put("sid-1", tensor)
    cache.put("sid-2", tensor)
    cache.put("sid-3", tensor)
    peak_bytes = 3 * entry_bytes

    cache.pop("sid-1")
    assert cache.stats()["peak_bytes_in_use"] == peak_bytes

    cache.discard(["sid-2"])
    assert cache.stats()["peak_bytes_in_use"] == peak_bytes

    cache.put("sid-4", tensor)
    cache.put("sid-5", tensor)
    cache.put("sid-6", tensor)
    assert cache.stats()["n_evicted_lru"] > 0
    assert cache.stats()["peak_bytes_in_use"] == peak_bytes

    cache.clear()
    stats = cache.stats()
    assert stats["bytes_in_use"] == 0
    assert stats["peak_bytes_in_use"] == peak_bytes


def test_tx_cache_put_new_rejects_duplicate_exact_id_without_overwrite():
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    original = _tensor(seq_len=4, base=1)
    replacement = _tensor(seq_len=4, base=20)
    cache.put_new("rr1:attempt-1", original)

    with pytest.raises(RouterReplayDuplicateError, match="rr1:attempt-1"):
        cache.put_new("rr1:attempt-1", replacement)

    assert torch.equal(cache.get("rr1:attempt-1").tensor(), original.to(torch.uint8))
    assert cache.stats()["n_duplicate_rejected"] == 1


def test_tx_cache_absent_exact_discard_suppresses_late_put_new():
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    assert cache.discard(["rr1:late"]) == 0
    cache.put_new("rr1:late", _tensor())

    assert "rr1:late" not in cache
    assert cache.stats()["bytes_in_use"] == 0
    assert cache.stats()["n_put"] == 0


def test_tx_cache_tombstone_precheck_skips_materialization(monkeypatch):
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    cache.discard(["rr1:late"])
    coerce_calls = []

    def record_coerce(value):
        coerce_calls.append(value)
        return value

    monkeypatch.setattr(cache, "_coerce", record_coerce)

    cache.put_new("rr1:late", _tensor())

    assert coerce_calls == []
    assert "rr1:late" not in cache


def test_tx_cache_discard_cannot_complete_during_same_id_materialization(
    monkeypatch,
):
    class TrackingLock:
        def __init__(self):
            self.lock = threading.Lock()
            self.waiting = threading.Event()

        def acquire(self):
            if self.lock.locked():
                self.waiting.set()
            return self.lock.acquire()

        def release(self):
            self.lock.release()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *_args):
            self.release()

    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    sample_id = "rr1:race"
    lock_index = cache._tombstone_order_lock_index(sample_id)
    tracking_lock = TrackingLock()
    cache._tombstone_order_locks[lock_index] = tracking_lock
    coerce_started = threading.Event()
    allow_coerce = threading.Event()
    events = []
    errors = []
    original_coerce = cache._coerce

    def blocking_coerce(value):
        coerce_started.set()
        allow_coerce.wait()
        events.append("materialized")
        return original_coerce(value)

    def put():
        try:
            cache.put_new(sample_id, _tensor())
            events.append("put_done")
        except BaseException as exc:
            errors.append(exc)

    def discard():
        try:
            cache.discard([sample_id])
            events.append("discard_done")
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(cache, "_coerce", blocking_coerce)
    put_thread = threading.Thread(target=put)
    discard_thread = threading.Thread(target=discard)
    put_thread.start()
    assert coerce_started.wait(timeout=1)
    discard_thread.start()
    assert tracking_lock.waiting.wait(timeout=1)
    allow_coerce.set()
    put_thread.join(timeout=1)
    discard_thread.join(timeout=1)

    assert errors == []
    assert not put_thread.is_alive()
    assert not discard_thread.is_alive()
    assert events[0] == "materialized" and set(events[1:]) == {"put_done", "discard_done"}
    assert sample_id not in cache
    assert cache.stats()["n_put"] == 1 and cache.stats()["n_discard"] == 1
    assert cache.stats()["n_evicted_lru"] == 0


def test_tx_cache_unrelated_exact_ids_materialize_concurrently(monkeypatch):
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    first_id = "rr1:first"
    first_lock = cache._tombstone_order_lock(first_id)
    second_id = next(
        f"rr1:second-{index}"
        for index in range(1_000)
        if cache._tombstone_order_lock(f"rr1:second-{index}") is not first_lock
    )
    first_started = threading.Event()
    allow_first = threading.Event()
    second_done = threading.Event()
    errors = []
    original_coerce = cache._coerce
    calls = 0
    calls_lock = threading.Lock()

    def blocking_first_coerce(value):
        nonlocal calls
        with calls_lock:
            calls += 1
            call = calls
        if call == 1:
            first_started.set()
            allow_first.wait()
        return original_coerce(value)

    def put(sample_id, done=None):
        try:
            cache.put_new(sample_id, _tensor())
            if done is not None:
                done.set()
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(cache, "_coerce", blocking_first_coerce)
    first_thread = threading.Thread(target=put, args=(first_id,))
    second_thread = threading.Thread(target=put, args=(second_id, second_done))
    first_thread.start()
    assert first_started.wait(timeout=1)
    second_thread.start()
    assert second_done.wait(timeout=1)
    allow_first.set()
    first_thread.join(timeout=1)
    second_thread.join(timeout=1)

    assert errors == []
    assert first_id in cache
    assert second_id in cache


def test_tx_cache_late_put_new_does_not_evict_replacement(monkeypatch):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_EVICT_MIN_AGE_S", "0")
    tensor = _tensor()
    cache = RouterReplayCacheTX(
        device=torch.device("cpu"),
        max_bytes=tensor.numel(),
    )

    cache.discard(["rr1:late"])
    cache.put_new("rr1:replacement", tensor)
    cache.put_new("rr1:late", _tensor(base=20))

    assert "rr1:late" not in cache
    assert torch.equal(cache.get("rr1:replacement").tensor(), tensor.to(torch.uint8))
    assert cache.stats()["n_evicted_lru"] == 0


def test_tx_cache_exact_tombstone_expires_with_cache_ttl(monkeypatch):
    now = [100.0]
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_TTL_S", "10")
    monkeypatch.setattr(
        "arctic_platform.inference.server.router_replay.cache.time.monotonic",
        lambda: now[0],
    )
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    cache.discard(["rr1:late"])
    now[0] += cache.ttl_s
    cache.put_new("rr1:late", _tensor())

    assert "rr1:late" in cache


def test_tx_cache_repeated_discard_refreshes_tombstone_ttl(monkeypatch):
    now = [100.0]
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_TTL_S", "10")
    monkeypatch.setattr(
        "arctic_platform.inference.server.router_replay.cache.time.monotonic",
        lambda: now[0],
    )
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    cache.discard(["rr1:late"])
    now[0] += 5
    cache.discard(["rr1:late"])
    assert len(cache._tombstones) == 1
    now[0] += 5
    cache.put_new("rr1:late", _tensor())
    assert "rr1:late" not in cache

    now[0] += 5
    cache.put_new("rr1:late", _tensor())
    assert "rr1:late" in cache


def test_tx_cache_tombstone_expiry_work_is_bounded_by_expired_prefix(monkeypatch):
    class CountingOrderedDict(OrderedDict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.items_yielded = 0

        def items(self):
            for item in super().items():
                self.items_yielded += 1
                yield item

    now = [100.0]
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_TTL_S", "10")
    monkeypatch.setattr(
        "arctic_platform.inference.server.router_replay.cache.time.monotonic",
        lambda: now[0],
    )
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    cache.discard([f"rr1:retained-{index}" for index in range(10_000)])
    tombstones = CountingOrderedDict(cache._tombstones)
    cache._tombstones = tombstones

    cache.put_new("rr1:new", _tensor())

    assert tombstones.items_yielded == 2
    assert "rr1:new" in cache

    tombstones.items_yielded = 0
    cache.discard(["rr1:another"])
    assert tombstones.items_yielded == 1


def test_tx_cache_clear_removes_exact_tombstones():
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    cache.discard(["rr1:late"])
    assert cache.clear() == 0
    cache.put_new("rr1:late", _tensor())

    assert "rr1:late" in cache


def test_tx_cache_absent_legacy_discard_preserves_overwrite_behavior():
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    original = _tensor(base=1)
    replacement = _tensor(base=20)

    assert cache.discard(["trajectory-1"]) == 0
    cache.put("trajectory-1", original)
    cache.put("trajectory-1", replacement)

    assert torch.equal(cache.get("trajectory-1").tensor(), replacement.to(torch.uint8))
    assert cache.stats()["n_overwrite"] == 1


def test_all2all_rejects_duplicate_exact_id_across_senders():
    manifests = [
        _PerRankManifest(
            role="sender",
            rank=2,
            held=["rr1:attempt-1"],
            shapes={"rr1:attempt-1": [4, 2, 2]},
        ),
        _PerRankManifest(
            role="sender",
            rank=3,
            held=["rr1:attempt-1"],
            shapes={"rr1:attempt-1": [4, 2, 2]},
        ),
        _PerRankManifest(role="receiver", rank=0, needed=["rr1:attempt-1"]),
    ]

    with pytest.raises(RouterReplayDuplicateError) as exc_info:
        _compute_plan(manifests)

    assert exc_info.value.owners == {"rr1:attempt-1": [2, 3]}


def test_all2all_legacy_duplicate_uses_lowest_rank_with_warning(caplog):
    caplog.set_level(logging.WARNING, logger="arctic_platform.inference.server.router_replay.all2all")
    manifests = [
        _PerRankManifest(
            role="sender",
            rank=3,
            held=["trajectory-1"],
            shapes={"trajectory-1": [4, 2, 2]},
        ),
        _PerRankManifest(
            role="sender",
            rank=2,
            held=["trajectory-1"],
            shapes={"trajectory-1": [4, 2, 2]},
        ),
        _PerRankManifest(role="receiver", rank=0, needed=["trajectory-1"]),
    ]

    plan, missing = _compute_plan(manifests)

    assert missing == set()
    assert plan[0].sender_rank == 2
    assert "legacy duplicate ids use lowest-rank owner count=1" in caplog.text


def test_tx_snapshot_preserves_lru_order(monkeypatch):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_EVICT_MIN_AGE_S", "0")
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_TX_LOW_WATERMARK_RATIO", "1")
    one = _tensor(seq_len=1)
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=8)
    cache.put("first", one)
    cache.put("second", one)
    cache.get("first")
    cache.snapshot()
    cache.put("third", one)
    assert set(cache.snapshot()) == {"first", "third"}
