"""A router-replay exchange in which one rank fails or stalls must end on every rank.

Real ``RouterReplayGroup`` over vLLM's ``StatelessProcessGroup`` (a TCP store on
localhost); only the NCCL communicator is faked. A fake ``group_end`` blocks the
way a launched NCCL kernel does: until its sends are taken and its receives
filled, in posted order, or until the communicator is aborted.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections import defaultdict, deque
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.utils import StatelessProcessGroup

from arctic_platform.inference.server.replica_pool import ReplicaPool
from arctic_platform.inference.server.router_replay import (
    RouterReplayCacheRX,
    RouterReplayCacheTX,
    RouterReplayExchangeError,
    RouterReplayGroup,
    all2all,
)
from arctic_platform.inference.server.scheduler import Scheduler
from arctic_platform.inference.server.worker import InferenceWorker, WorkerLifecycleState

NCCL_LAUNCH_OOM = RuntimeError("NCCL error: unhandled cuda error (run with NCCL_DEBUG=INFO for details)")
CAPTURE_SHAPE = (4, 2, 2)  # 16 uint8 bytes


class _Msg:
    def __init__(self, tensor):
        self.tensor = tensor
        self.taken = False


class _Net:
    def __init__(self):
        self.cv = threading.Condition()
        self.wires = defaultdict(deque)  # (src, dst) -> messages in send order
        self.world_size = 0
        self.barrier_epoch = 0
        self.barrier_ranks = set()


class _Comm:
    """One rank's NCCL communicator; ``stalled`` holds group_end until an external release."""

    def __init__(self, net, rank, fail=None, stalled=None):
        self.net, self.rank, self.fail, self.stalled = net, rank, fail, stalled
        self.disabled = False
        self.trace = []

    def group_start(self):
        self.trace.append(("group_start",))
        self._out, self._in = [], []

    def send(self, tensor, dst):
        if not self.disabled:
            self.trace.append(("send", dst, tensor.numel()))
            self._out.append((dst, _Msg(tensor.clone())))

    def recv(self, tensor, src):
        if not self.disabled:
            self.trace.append(("recv", src, tensor.numel()))
            self._in.append((src, tensor))

    def all_reduce(self, tensor, out_tensor=None):
        self.trace.append(("all_reduce", tensor.numel()))
        with self.net.cv:
            epoch = self.net.barrier_epoch
            self.net.barrier_ranks.add(self.rank)
            if len(self.net.barrier_ranks) == self.net.world_size:
                self.net.barrier_ranks.clear()
                self.net.barrier_epoch += 1
                self.net.cv.notify_all()
            while self.net.barrier_epoch == epoch and not self.disabled:
                self.net.cv.wait(0.01)
            if self.disabled:
                raise RuntimeError("NCCL error: communicator aborted")
        return out_tensor if out_tensor is not None else tensor

    def group_end(self):
        self.trace.append(("group_end",))
        if self.stalled is not None:
            self.stalled.wait()
        if self.fail is not None:
            raise self.fail
        with self.net.cv:
            for dst, msg in self._out:
                self.net.wires[(self.rank, dst)].append(msg)
            self.net.cv.notify_all()
            pending, sent = list(self._in), [msg for _, msg in self._out]
            while pending or not all(msg.taken for msg in sent):
                if self.disabled:
                    raise RuntimeError("NCCL error: internal error - communicator aborted")
                wire = self.net.wires[(pending[0][0], self.rank)] if pending else None
                if wire:
                    msg = wire.popleft()
                    pending.pop(0)[1].copy_(msg.tensor)
                    msg.taken = True
                    self.net.cv.notify_all()
                else:
                    self.net.cv.wait(0.01)

    def destroy(self):
        with self.net.cv:
            self.disabled = True
            self.trace.append(("abort",))
            self.net.cv.notify_all()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_all(calls, timeout_s):
    """Run one call per rank in its own thread; ranks still running at ``timeout_s`` are reported as hung."""
    outcomes = {rank: ("hung", None) for rank in calls}
    finished = {}

    def run(rank, call):
        try:
            outcomes[rank] = ("ok", call())
        except Exception as exc:
            outcomes[rank] = ("error", exc)
        finished[rank] = time.monotonic()

    start = time.monotonic()
    threads = [threading.Thread(target=run, args=item, daemon=True) for item in calls.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0.0, start + timeout_s - time.monotonic()))
    return outcomes, {rank: at - start for rank, at in finished.items()}


def _groups(roles, net, store_timeout_s, comms=None):
    """One real group per rank over a real TCP store; ``comms`` overrides a rank's fake communicator."""
    net.world_size = len(roles)
    port = _free_port()
    pgs, _ = _run_all(
        {
            rank: (lambda rank=rank: StatelessProcessGroup.create(
                host="127.0.0.1", port=port, rank=rank, world_size=len(roles), store_timeout=store_timeout_s,
            ))
            for rank in range(len(roles))
        },
        timeout_s=30,
    )
    comms = comms or {}
    return [
        RouterReplayGroup(
            role=role, rank=rank, world_size=len(roles), pg=pgs[rank][1],
            nccl=comms.get(rank) or _Comm(net, rank), device=torch.device("cpu"),
        )
        for rank, role in enumerate(roles)
    ]


def _tx(**captures):
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    for sid, value in captures.items():
        cache.put(f"rr1:{sid}", torch.full(CAPTURE_SHAPE, value, dtype=torch.uint8))
    return cache


def _rx():
    return RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)


@pytest.fixture(autouse=True)
def _cpu_stream(monkeypatch):
    # The receive path synchronizes the CUDA stream; the fake communicator blocks in group_end instead.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: SimpleNamespace(synchronize=lambda: None))


@pytest.fixture
def rebuilt(monkeypatch):
    """Communicators built after an abort, by rank, on fresh connections; each build broadcasts a unique id."""
    built = {}

    def new_communicator(pg, device):
        pg.broadcast_obj("unique-id" if pg.rank == 0 else None, src=0)
        rebuilt.net.world_size = pg.world_size
        built[pg.rank] = _Comm(rebuilt.net, pg.rank)
        return built[pg.rank]

    rebuilt = SimpleNamespace(built=built, net=_Net())
    monkeypatch.setattr(all2all, "_new_communicator", new_communicator, raising=False)
    return rebuilt


def _four_ranks(net, store_timeout_s, comms=None):
    """Receivers 0, 1 and senders 2, 3; each receiver needs a capture from rank 3 first."""
    groups = _groups(["receiver", "receiver", "sender", "sender"], net, store_timeout_s, comms)
    txs = {2: _tx(a=1, b=2), 3: _tx(c=3, d=4)}
    rxs = {0: _rx(), 1: _rx()}
    calls = {
        0: lambda: groups[0].recv(rxs[0], needed_sample_ids=["rr1:c", "rr1:a"]),
        1: lambda: groups[1].recv(rxs[1], needed_sample_ids=["rr1:d", "rr1:b"]),
        2: lambda: groups[2].send(txs[2]),
        3: lambda: groups[3].send(txs[3]),
    }
    return groups, txs, rxs, calls


def test_healthy_exchange_moves_the_expected_bytes_and_runs_completion_barrier():
    net = _Net()
    groups, txs, rxs, calls = _four_ranks(net, store_timeout_s=30)

    outcomes, _ = _run_all(calls, timeout_s=10)

    assert {rank: kind for rank, (kind, _) in outcomes.items()} == dict.fromkeys(range(4), "ok")
    n = 16
    assert [group.nccl.trace for group in groups] == [
        [("group_start",), ("recv", 3, n), ("recv", 2, n), ("group_end",), ("all_reduce", 1)],
        [("group_start",), ("recv", 3, n), ("recv", 2, n), ("group_end",), ("all_reduce", 1)],
        [("group_start",), ("send", 0, n), ("send", 1, n), ("group_end",), ("all_reduce", 1)],
        [("group_start",), ("send", 0, n), ("send", 1, n), ("group_end",), ("all_reduce", 1)],
    ]
    for rx, wanted in ((rxs[0], {"rr1:c": 3, "rr1:a": 1}), (rxs[1], {"rr1:d": 4, "rr1:b": 2})):
        for sid, value in wanted.items():
            assert torch.equal(rx.pop(sid), torch.full(CAPTURE_SHAPE, value, dtype=torch.uint8))
    assert len(txs[2]) == len(txs[3]) == 0  # consumed, as before


def test_a_rank_that_fails_in_its_send_ends_the_exchange_on_every_rank_and_the_next_one_rebuilds(rebuilt):
    net = _Net()
    groups, txs, _, calls = _four_ranks(net, store_timeout_s=30, comms={3: _Comm(net, 3, fail=NCCL_LAUNCH_OOM)})

    outcomes, ended_at = _run_all(calls, timeout_s=10)

    hung = [rank for rank, (kind, _) in outcomes.items() if kind == "hung"]
    assert hung == [], f"ranks {hung} still blocked 10 s after rank 3 failed"
    # Ended by rank 3's published failure, not by the deadline (30 s from the store timeout).
    assert max(ended_at.values()) < 5
    errors = [error for _, error in outcomes.values()]
    assert all(isinstance(error, RouterReplayExchangeError) for error in errors)
    assert len({str(error) for error in errors}) == 1
    assert "rank 3 failed: RuntimeError: NCCL error: unhandled cuda error" in str(errors[0])
    assert [len(txs[2]), len(txs[3])] == [2, 2]  # nothing is discarded by a failed exchange
    assert all(("abort",) in group.nccl.trace for group in groups)

    # The next exchange rebuilds the communicator on every rank and moves the data.
    rxs = {0: _rx(), 1: _rx()}
    outcomes, _ = _run_all({
        0: lambda: groups[0].recv(rxs[0], needed_sample_ids=["rr1:c", "rr1:a"]),
        1: lambda: groups[1].recv(rxs[1], needed_sample_ids=["rr1:d", "rr1:b"]),
        2: lambda: groups[2].send(txs[2]),
        3: lambda: groups[3].send(txs[3]),
    }, timeout_s=10)

    assert {rank: kind for rank, (kind, _) in outcomes.items()} == dict.fromkeys(range(4), "ok")
    assert sorted(rebuilt.built) == [0, 1, 2, 3]
    assert all(group.nccl is rebuilt.built[rank] for rank, group in enumerate(groups))
    assert torch.equal(rxs[0].pop("rr1:c"), torch.full(CAPTURE_SHAPE, 3, dtype=torch.uint8))
    assert [group.stats()["n_comm_rebuilds"] for group in groups] == [1, 1, 1, 1]
    for group in groups:
        group.close()
    assert all(("abort",) in comm.trace for comm in rebuilt.built.values())  # closing destroys a rebuilt comm


def test_completed_sender_keeps_its_capture_until_every_rank_succeeds(rebuilt):
    net = _Net()
    first_transfer_done = threading.Event()

    class CompletedSender(_Comm):
        def group_end(self):
            super().group_end()
            first_transfer_done.set()

    class FailingSender(_Comm):
        def group_end(self):
            assert first_transfer_done.wait(5)
            raise NCCL_LAUNCH_OOM

    groups = _groups(
        ["receiver", "receiver", "sender", "sender"], net, store_timeout_s=5,
        comms={2: CompletedSender(net, 2), 3: FailingSender(net, 3)},
    )
    txs = {2: _tx(a=1), 3: _tx(b=2)}

    def calls():
        return {
            0: lambda: groups[0].recv(_rx(), needed_sample_ids=["rr1:a"]),
            1: lambda: groups[1].recv(_rx(), needed_sample_ids=["rr1:b"]),
            2: lambda: groups[2].send(txs[2]),
            3: lambda: groups[3].send(txs[3]),
        }

    outcomes, _ = _run_all(calls(), timeout_s=10)
    assert all(isinstance(error, RouterReplayExchangeError) for _, error in outcomes.values())
    assert txs[2].held_sample_ids() == ["rr1:a"]
    assert txs[3].held_sample_ids() == ["rr1:b"]

    outcomes, _ = _run_all(calls(), timeout_s=10)
    assert {rank: kind for rank, (kind, _) in outcomes.items()} == dict.fromkeys(range(4), "ok")
    assert len(txs[2]) == len(txs[3]) == 0


class _UnresponsiveStore:
    def __init__(self, store):
        self._store = store
        self.entered = threading.Event()
        self.release = threading.Event()

    def __getattr__(self, name):
        if name in ("check", "compare_set"):
            def block(*_args):
                self.entered.set()
                self.release.wait()
                raise TimeoutError("store stalled")

            return block
        return getattr(self._store, name)


def test_unresponsive_store_cannot_hold_a_completed_exchange(monkeypatch):
    monkeypatch.setattr(all2all, "_ABORT_POLL_S", 0.01)
    monkeypatch.setattr(all2all, "_STORE_OP_TIMEOUT_S", 0.1, raising=False)
    group = _groups(["sender", "receiver"], _Net(), store_timeout_s=2)[0]
    store = _UnresponsiveStore(group.pg.store)
    group.pg.store = store

    def run():
        assert store.entered.wait(1)
        return 1

    try:
        outcomes, _ = _run_all({0: lambda: group._bounded("key", [], run)}, timeout_s=2)
        assert isinstance(outcomes[0][1], RouterReplayExchangeError)
        assert group.nccl.disabled
    finally:
        store.release.set()


def test_unresponsive_store_cannot_prevent_a_local_abort(monkeypatch):
    monkeypatch.setattr(all2all, "_STORE_OP_TIMEOUT_S", 0.1, raising=False)
    group = _groups(["sender", "receiver"], _Net(), store_timeout_s=2)[0]
    store = _UnresponsiveStore(group.pg.store)
    group.pg.store = store

    def fail():
        raise NCCL_LAUNCH_OOM

    try:
        outcomes, _ = _run_all({0: lambda: group._bounded("key", [], fail)}, timeout_s=2)
        assert isinstance(outcomes[0][1], RouterReplayExchangeError)
        assert group.nccl.disabled
    finally:
        store.release.set()


def test_unresponsive_manifest_poisoned_group_cannot_be_reused():
    release = threading.Event()
    calls = []
    store = SimpleNamespace(timeout=timedelta(seconds=0.2))

    def gather(_manifest):
        calls.append(1)
        release.wait()
        return []

    group = RouterReplayGroup(
        role="sender", rank=0, world_size=2, pg=SimpleNamespace(store=store, all_gather_obj=gather),
        nccl=_Comm(_Net(), 0), device=torch.device("cpu"),
    )
    try:
        for _ in range(2):
            outcomes, _ = _run_all({0: lambda: group.send(_tx(a=1))}, timeout_s=1)
            assert isinstance(outcomes[0][1], RouterReplayExchangeError)
        assert calls == [1]
        assert group.nccl.trace == []
    finally:
        release.set()


def test_successful_completion_does_not_create_store_keys():
    groups = _groups(["receiver", "sender"], _Net(), store_timeout_s=5)
    key = "test-completion"
    outcomes, _ = _run_all({
        rank: lambda group=group: group._bounded(key, [], lambda: 1, barrier=True)
        for rank, group in enumerate(groups)
    }, timeout_s=5)
    assert {rank: kind for rank, (kind, _) in outcomes.items()} == {0: "ok", 1: "ok"}
    assert not groups[0].pg.store.check([key])
    assert all(group.nccl.trace == [("all_reduce", 1)] for group in groups)


def test_a_failure_in_the_completion_barrier_aborts_every_rank():
    net = _Net()

    class FailingBarrier(_Comm):
        def all_reduce(self, tensor, out_tensor=None):
            raise NCCL_LAUNCH_OOM

    groups = _groups(["receiver", "sender"], net, store_timeout_s=2, comms={1: FailingBarrier(net, 1)})
    outcomes, _ = _run_all({
        rank: lambda group=group: group._bounded("barrier-failure", [], lambda: 1, barrier=True)
        for rank, group in enumerate(groups)
    }, timeout_s=5)
    assert all(isinstance(error, RouterReplayExchangeError) for _, error in outcomes.values())


def test_a_store_failure_after_commit_does_not_undo_a_success(monkeypatch):
    monkeypatch.setattr(all2all, "_ABORT_POLL_S", 0.01)
    group = _groups(["sender"], _Net(), store_timeout_s=2)[0]
    entered, release = threading.Event(), threading.Event()

    def fail_watch(_key):
        entered.set()
        assert release.wait(2)
        raise RuntimeError("store disconnected")

    monkeypatch.setattr(group, "_published", fail_watch)

    def run():
        assert entered.wait(1)
        return 1

    outcomes = {}
    thread = threading.Thread(
        target=lambda: outcomes.update(_run_all({0: lambda: group._bounded("key", [], run, barrier=True)}, 3)[0]),
        daemon=True,
    )
    thread.start()
    try:
        assert group._committed.wait(2)
        release.set()
        thread.join(3)
        assert outcomes[0] == ("ok", 1)
        assert not group.nccl.disabled
    finally:
        release.set()


def test_a_peer_without_completion_barrier_keeps_the_legacy_protocol(monkeypatch):
    net = _Net()
    groups = _groups(["receiver", "sender"], net, store_timeout_s=5)
    build = groups[1]._build_send_manifest

    def legacy_manifest(*args, **kwargs):
        manifest = build(*args, **kwargs)
        manifest.supports_completion_barrier = False
        return manifest

    monkeypatch.setattr(groups[1], "_build_send_manifest", legacy_manifest)
    tx, rx = _tx(a=1), _rx()
    outcomes, _ = _run_all({
        0: lambda: groups[0].recv(rx, needed_sample_ids=["rr1:a"]),
        1: lambda: groups[1].send(tx),
    }, timeout_s=5)
    assert {rank: kind for rank, (kind, _) in outcomes.items()} == {0: "ok", 1: "ok"}
    assert torch.equal(rx.pop("rr1:a"), torch.full(CAPTURE_SHAPE, 1, dtype=torch.uint8))


def test_a_rank_stuck_inside_group_end_cannot_hold_its_peers_past_the_deadline():
    net = _Net()
    # The store timeout (2 s) is the deadline's fixed part; 32 B at the floor rate adds nothing measurable.
    release = threading.Event()
    comm = _Comm(net, 3, stalled=release)
    _, _, _, calls = _four_ranks(net, store_timeout_s=2, comms={3: comm})
    try:
        outcomes, ended_at = _run_all(calls, timeout_s=7)
        for rank in (0, 1, 2):
            assert isinstance(outcomes[rank][1], RouterReplayExchangeError)
            assert 2 <= ended_at[rank] < 6
        errors = {str(outcomes[rank][1]) for rank in (0, 1, 2)}
        assert len(errors) == 1 and "exceeded its deadline of 2 s" in errors.pop()
    finally:
        # This fake models a native call that outlives destroy(). Release its thread after checking peers.
        release.set()


class _StoreLostAfterGather:
    """A rank's store after the manifest gather: the watchdog's ``check`` and ``compare_set`` fail."""

    def __init__(self, store):
        self._store = store

    def __getattr__(self, name):
        if name in ("check", "compare_set"):
            raise RuntimeError("connection reset by peer")
        return getattr(self._store, name)


def test_a_rank_that_loses_the_store_aborts_its_own_exchange():
    net = _Net()
    release = threading.Event()
    groups = _groups(["receiver", "sender"], net, store_timeout_s=30, comms={1: _Comm(net, 1, stalled=release)})
    groups[0].pg.store = _StoreLostAfterGather(groups[0].pg.store)
    tx = _tx(a=1)
    try:
        outcomes, ended_at = _run_all({
            0: lambda: groups[0].recv(_rx(), needed_sample_ids=["rr1:a"]),
            1: lambda: groups[1].send(tx),
        }, timeout_s=5)
        assert outcomes[0][0] == "error", "the receiver stayed blocked after losing the store"
        assert str(outcomes[0][1]) == all2all._STORE_UNREACHABLE and ended_at[0] < 3
    finally:
        release.set()


def test_a_rank_posts_no_round_once_an_abort_began():
    manifests = [
        all2all._PerRankManifest(role="receiver", rank=0, needed=["rr1:a"]),
        all2all._PerRankManifest(role="sender", rank=1, held=["rr1:a"], shapes={"rr1:a": [16]}),
    ]
    plan, _ = all2all._compute_plan(manifests)
    sender = _groups(["receiver", "sender"], _Net(), store_timeout_s=5)[1]
    # A peer's failure was seen between two rounds; vLLM disables the communicator only after its abort finishes.
    sender._abort_reason = "rank 0 failed: RuntimeError: x"
    cache = RouterReplayCacheTX("cpu", 1024)
    cache.put("rr1:a", torch.zeros(16, dtype=torch.uint8))
    snapshot = cache.snapshot()

    outcomes, _ = _run_all(
        {1: lambda: sender._run_data_exchange_send(all2all._plan_rounds(manifests, plan), snapshot)}, timeout_s=2,
    )

    assert isinstance(outcomes[1][1], RouterReplayExchangeError) and sender.nccl.trace == []


def test_missing_manifest_rank_fails_the_participants_before_nccl():
    groups = _groups(["receiver", "sender", "sender"], _Net(), store_timeout_s=2)
    tx = _tx(a=1)
    outcomes, _ = _run_all({
        0: lambda: groups[0].recv(_rx(), needed_sample_ids=["rr1:a"]),
        2: lambda: groups[2].send(tx),
    }, timeout_s=7)

    errors = [error for _, error in outcomes.values()]
    assert all(isinstance(error, RouterReplayExchangeError) for error in errors)
    assert str(errors[0]) == str(errors[1])
    assert all(group.nccl.trace == [] for group in groups)
    assert tx.held_sample_ids() == ["rr1:a"]


def test_late_rebuild_retires_its_communicator_without_advancing_the_next_manifest(monkeypatch):
    groups = _groups(["receiver", "sender"], _Net(), store_timeout_s=1)
    groups[1]._comm_aborted = True
    release = threading.Event()
    retired = [threading.Event() for _ in groups]

    def delayed_build(pg, device):
        release.wait()
        pg.broadcast_obj("unique-id" if pg.rank == 0 else None, src=0)
        return SimpleNamespace(destroy=retired[pg.rank].set)

    monkeypatch.setattr(all2all, "_new_communicator", delayed_build)
    tx = _tx(a=1)
    try:
        outcomes, _ = _run_all({
            0: lambda: groups[0].recv(_rx(), needed_sample_ids=["rr1:a"]),
            1: lambda: groups[1].send(tx),
        }, timeout_s=5)
        errors = [error for _, error in outcomes.values()]
        assert all(isinstance(error, RouterReplayExchangeError) for error in errors)
        assert str(errors[0]) == str(errors[1])
        assert "could not rebuild" in str(errors[0])
    finally:
        release.set()

    assert all(event.wait(3) for event in retired)
    assert groups[0].pg.broadcast_send_counter == groups[1].pg.broadcast_recv_src_counter[0] == 1
    assert tx.held_sample_ids() == ["rr1:a"]


def test_a_staging_sender_that_cannot_fit_a_round_is_refused_on_every_rank_before_any_transfer(monkeypatch):
    monkeypatch.setattr(all2all, "_device_free_bytes", lambda device: 31, raising=False)
    net = _Net()
    groups = _groups(["receiver", "sender", "sender"], net, store_timeout_s=30)
    # Rank 1 stages its host-memory captures onto its NCCL device: 32 B in one round, 31 B free.
    groups[1].device = torch.device("cuda:0")
    txs = {1: _tx(a=1, b=2), 2: _tx(c=3)}
    rx = _rx()
    calls = {
        0: lambda: groups[0].recv(rx, needed_sample_ids=["rr1:a", "rr1:b", "rr1:c"]),
        1: lambda: groups[1].send(txs[1]),
        2: lambda: groups[2].send(txs[2]),
    }

    outcomes, _ = _run_all(calls, timeout_s=10)

    hung = [rank for rank, (kind, _) in outcomes.items() if kind == "hung"]
    assert hung == [], f"ranks {hung} still blocked 10 s after rank 1 could not stage its round"
    assert all(isinstance(error, RouterReplayExchangeError) for _, error in outcomes.values())
    errors = {str(error) for _, error in outcomes.values()}
    assert errors == {
        "router-replay send refused before any transfer: "
        "rank 1 needs 32 B on its NCCL device for one round, 31 B free"
    }
    assert all(group.nccl.trace == [] for group in groups)  # no NCCL call on any rank
    assert [len(txs[1]), len(txs[2])] == [2, 1]
    assert all(group.stats()["n_aborts"] == 0 for group in groups)  # the communicator is untouched


def test_unfit_senders_compare_each_senders_largest_round_with_its_own_free_bytes():
    manifests = [
        all2all._PerRankManifest(role="receiver", rank=0, needed=["rr1:a", "rr1:b", "rr1:c"]),
        all2all._PerRankManifest(
            role="sender", rank=1, held=["rr1:a", "rr1:b"], shapes={"rr1:a": [16], "rr1:b": [16]},
            staging_bytes=16, supports_staged_rounds=True, free_bytes=16,
        ),
        all2all._PerRankManifest(
            role="sender", rank=2, held=["rr1:c"], shapes={"rr1:c": [40]}, free_bytes=39,
        ),
    ]
    for m in manifests:
        m.supports_staged_rounds = True
    plan, _ = all2all._compute_plan(manifests)
    rounds = all2all._plan_rounds(manifests, plan)

    # Rank 1's 16-byte rounds fit its 16 free bytes exactly; rank 2's 40 bytes do not fit 39.
    assert all2all._unfit_senders(manifests, rounds) == [
        "rank 2 needs 40 B on its NCCL device for one round, 39 B free"
    ]


# ---------------------------------------------------------------------------
# Through the worker and the replica pool
# ---------------------------------------------------------------------------


class _Engine:
    def __init__(self):
        self.paused = False

    async def is_paused(self):
        return self.paused

    async def pause_generation(self, mode, clear_cache):
        self.paused = True

    async def resume_generation(self):
        self.paused = False

    async def collective_rpc(self, method):
        return None

    async def check_health(self):
        return None


def _worker(group, cache_tx):
    worker = InferenceWorker()
    worker.llm = _Engine()
    worker.state = WorkerLifecycleState.READY
    worker._router_replay_group = group
    worker._router_replay_tx = cache_tx
    return worker


class _Handle:
    """A Ray actor handle that runs the real worker's coroutine on the caller's loop."""

    def __init__(self, worker):
        for name in ("freeze_generation", "resume_generation", "send_router_replay"):
            setattr(self, name, SimpleNamespace(remote=getattr(worker, name)))


def test_pool_send_with_a_failing_sender_returns_resumes_every_engine_and_fails_the_receiver():
    net = _Net()
    groups = _groups(
        ["receiver", "sender", "sender"], net, store_timeout_s=30,
        comms={2: _Comm(net, 2, fail=NCCL_LAUNCH_OOM)},
    )
    workers = [_worker(groups[1], _tx(a=1)), _worker(groups[2], _tx(b=2))]
    pool = ReplicaPool()
    pool._workers = [_Handle(worker) for worker in workers]
    pool._scheduler = Scheduler(pool._workers, capacity=1)
    rx = _rx()

    outcomes, _ = _run_all({
        0: lambda: groups[0].recv(rx, needed_sample_ids=["rr1:b", "rr1:a"]),
        "pool": lambda: asyncio.run(pool.send_router_replay()),
    }, timeout_s=10)

    assert outcomes["pool"][0] == "ok", "the pool's send did not return within 10 s"
    reason = "rank 2 failed: RuntimeError: NCCL error: unhandled cuda error (run with NCCL_DEBUG=INFO for details)"
    assert outcomes["pool"][1]["workers"] == [{"status": "error", "message": reason}] * 2
    assert outcomes[0][0] == "error" and str(outcomes[0][1]) == reason
    assert not any(worker.llm.paused for worker in workers)
    assert not pool._scheduler.paused


def test_worker_answers_discards_and_health_checks_during_a_send_and_keeps_its_cache_consistent(monkeypatch):
    net = _Net()
    groups = _groups(["receiver", "sender"], net, store_timeout_s=5)
    cache = _tx(a=1, b=2, c=3, d=4)
    sent_a = cache.get("rr1:a").tensor()
    cache.put("turn", torch.full_like(sent_a, 5))
    worker = _worker(groups[1], cache)
    rx = _rx()
    snapshot_taken = threading.Event()
    snapshot = cache.snapshot

    def take_snapshot():
        captures = snapshot()
        snapshot_taken.set()
        return captures

    monkeypatch.setattr(cache, "snapshot", take_snapshot)

    async def run():
        send = asyncio.create_task(worker.send_router_replay())
        assert await asyncio.to_thread(snapshot_taken.wait, 3)
        assert not send.done()
        discarded = await worker.discard_router_replay(["rr1:a", "rr1:c"])
        healthy = await worker.is_healthy()
        worker.drain_metrics()
        assert not send.done()  # Answered during the send: it cannot finish before the receiver starts.
        cache.put("turn", torch.full_like(sent_a, 6))  # A later generation replaces the legacy ID.
        result, _ = await asyncio.gather(
            send, asyncio.to_thread(groups[0].recv, rx, needed_sample_ids=["rr1:a", "rr1:b", "turn"]),
        )
        return result, discarded, healthy

    result, discarded, healthy = asyncio.run(run())
    assert healthy and discarded["removed"] == 2
    assert result["tensors_sent"] == 3
    assert torch.equal(rx.pop("rr1:a"), sent_a)
    assert torch.equal(rx.pop("turn"), torch.full_like(sent_a, 5))
    assert torch.equal(cache.get("turn").tensor(), torch.full_like(sent_a, 6))
    assert cache.held_sample_ids() == ["rr1:d", "turn"]
    assert cache.stats()["bytes_in_use"] == 32
    assert cache.stats()["n_discard"] == 3
