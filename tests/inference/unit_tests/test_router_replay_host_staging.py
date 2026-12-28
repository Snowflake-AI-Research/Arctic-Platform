"""Host-cache sends through pinned chunks: the bytes and NCCL schedule of the in-place send, copied in ahead.

CUDA is simulated on CPU. A copy queued on the side stream runs as late as it legally can (when an event recorded
after it is synchronized or waited on), so a send that reads a buffer before its copy, or a chunk refilled before
its copy out finished, delivers wrong bytes here as it would on a GPU.
"""

import contextlib
import itertools
import weakref
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from arctic_platform.inference.server.router_replay import all2all
from arctic_platform.inference.server.router_replay import RouterReplayCacheRX, RouterReplayCacheTX
from arctic_platform.inference.server.router_replay.all2all import (
    RouterReplayGroup,
    _compute_plan,
    _PerRankManifest,
    _plan_rounds,
)


class _Sim:
    def __init__(self):
        self.log = []
        self.pending = []  # (sequence number, destination, source) of copies queued on the side stream
        self.issued = 0
        self.device_buffers = []
        self.max_live_device_buffers = 0
        self.max_live_device_bytes = 0

    def run_until(self, upto):
        while self.pending and self.pending[0][0] < upto:
            _, dst, src = self.pending.pop(0)
            with torch._C.DisableTorchFunctionSubclass():
                dst.copy_(src)


SIM = None


class _Device(torch.Tensor):
    """A device buffer: a non-blocking copy into it is queued, not run."""

    def record_stream(self, stream):
        SIM.log.append(("record_stream", stream.name))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(func, "__name__", "") == "copy_" and kwargs.get("non_blocking"):
            SIM.pending.append((SIM.issued, args[0], args[1]))
            SIM.issued += 1
            return args[0]
        return super().__torch_function__(func, types, args, kwargs)


class _Stream:
    def __init__(self, name):
        self.name = name

    def wait_event(self, event):
        SIM.log.append(("wait", self.name, event.id))
        SIM.run_until(event.upto)

    def synchronize(self):
        SIM.run_until(SIM.issued)


class _Event:
    ids = itertools.count()

    def __init__(self, *args, **kwargs):
        self.id = next(self.ids)
        self.upto = None

    def record(self, stream=None):
        self.upto = SIM.issued
        SIM.log.append(("record", stream.name, self.id))

    def synchronize(self):
        SIM.log.append(("sync", self.id))
        SIM.run_until(self.upto)


@pytest.fixture
def sim(monkeypatch):
    global SIM
    SIM = _Sim()
    send_stream = _Stream("send")
    active_stream = send_stream
    real_empty = torch.empty

    @contextlib.contextmanager
    def use_stream(stream):
        nonlocal active_stream
        previous, active_stream = active_stream, stream
        try:
            yield
        finally:
            active_stream = previous

    def empty(size, *, device=None, **kwargs):
        if device is None or torch.device(device).type != "cuda":
            return real_empty(size, device=device, **kwargs)
        buf = torch.zeros(size, **kwargs).as_subclass(_Device)
        SIM.log.append(("alloc", size, active_stream.name))
        SIM.device_buffers = [(ref, size) for ref, size in SIM.device_buffers if not ref.expired()]
        SIM.device_buffers.append((StorageWeakRef(buf.untyped_storage()), size))
        SIM.max_live_device_buffers = max(SIM.max_live_device_buffers, len(SIM.device_buffers))
        SIM.max_live_device_bytes = max(SIM.max_live_device_bytes, sum(size for _, size in SIM.device_buffers))
        return buf

    monkeypatch.setattr(all2all, "_PINNED_CHUNK_BYTES", 8)
    monkeypatch.setattr(all2all, "_pinned_host_buffer", lambda n: torch.zeros(n, dtype=torch.uint8))
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: _Stream("copy"))
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: send_stream)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: SIM.log.append(("empty_cache",)))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (4096, 1 << 30))
    monkeypatch.setattr(all2all, "_device_free_bytes", lambda *_: 4096)
    return SIM


class _PG:
    def __init__(self, peers):
        self.peers = list(peers)
        self.store = SimpleNamespace(timeout=timedelta(seconds=300), check=lambda keys: False)

    def all_gather_obj(self, mine):
        return [mine if m.rank == mine.rank else m for m in self.peers]


class _NCCL:
    """Loopback: ``send`` copies what the buffer holds now; ``recv`` fills from ``recv_values`` in order."""

    def __init__(self, recv_values=(), fail_at_fuse=None):
        self.recv_values = list(recv_values)
        self.fail_at_fuse = fail_at_fuse
        self.fuses = []

    def group_start(self):
        self.fuses.append([])
        if SIM is not None:
            SIM.log.append(("group_start",))

    def group_end(self):
        if len(self.fuses) == self.fail_at_fuse:
            raise RuntimeError("simulated NCCL failure")

    def send(self, tensor, dst, stream=None):
        self.fuses[-1].append((dst, tensor.as_subclass(torch.Tensor).clone()))

    def recv(self, tensor, src):
        tensor.copy_(self.recv_values.pop(0))
        self.fuses[-1].append((src, tensor.clone()))


def _sender_manifest(rank, held):
    return _PerRankManifest(
        role="sender", rank=rank, held=list(held), shapes={sid: [1, 2, 2] for sid in held},
        supports_allow_missing=True, supports_staged_rounds=True, supports_token_ranges=True,
        supports_active_sender_budgets=True,
    )


def _receiver_manifest(rank, needed, token_ranges=None):
    return _PerRankManifest(
        role="receiver", rank=rank, needed=list(needed), supports_allow_missing=True,
        supports_staged_rounds=True, token_ranges=token_ranges, supports_token_ranges=True,
        supports_active_sender_budgets=True,
    )


def _reference_send(rounds, snapshot, rank, nccl):
    """The sender loop before host staging, verbatim but for the CUDA sync: copy each tensor, send the round."""
    for ops in [[op for op in ops if op.sender_rank == rank] for ops in rounds]:
        staged = []
        for op in ops:
            t = snapshot[op.sample_id].tensor()
            if op.token_range is not None:
                t = t[op.token_range[0] : op.token_range[1]]
            staged.append((op, t.to("cpu").contiguous().view(torch.uint8)))
        nccl.group_start()
        for op, t in staged:
            if op.token_range is None or t.numel() > 0:
                nccl.send(t, dst=op.recv_rank)
        nccl.group_end()


def _captures(lengths, dtype=torch.uint8):
    gen = torch.Generator().manual_seed(0)
    high = 256 if dtype == torch.uint8 else 65536
    return {
        f"rr1:{i}": torch.randint(0, high, (n, 2, 2), generator=gen, dtype=torch.int64).to(dtype)
        for i, n in enumerate(lengths)
    }


def _host_sender(captures, receivers, staging_bytes, rank=2):
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 30)
    for sid, capture in captures.items():
        tx.put(sid, capture)
    peers = [*receivers, _sender_manifest(rank, []), _sender_manifest(rank + 1, [])]
    group = RouterReplayGroup(
        role="sender", rank=rank, world_size=len(peers), pg=_PG(peers), nccl=_NCCL(),
        device=torch.device("cuda:0"), staging_bytes=staging_bytes,
    )
    return tx, group, peers


def _reference_fuses(tx, group, peers):
    snapshot = tx.snapshot()
    mine = group._build_send_manifest(snapshot, cache_device=tx.device)
    manifests = [mine if m.rank == mine.rank else m for m in peers]
    plan, _ = _compute_plan(manifests)
    nccl = _NCCL()
    _reference_send(_plan_rounds(manifests, plan), snapshot, group.rank, nccl)
    return nccl.fuses


def _same_fuses(a, b):
    return len(a) == len(b) and all(
        len(x) == len(y) and all(dx == dy and torch.equal(tx, ty) for (dx, tx), (dy, ty) in zip(x, y, strict=True))
        for x, y in zip(a, b, strict=True)
    )


# Round shapes: (capture lengths in positions of 4 bytes, receivers' needs and token ranges, staging budget).
SHAPES = {
    "one round": ([3, 5, 2], [(0, None), (1, None)], 1 << 20),
    "many rounds": ([3, 5, 2, 7, 1, 4], [(0, None), (1, None)], 24),
    "oversize capture": ([2, 40, 3, 1], [(0, None)], 16),
    "two oversize in a row": ([30, 30, 2], [(0, None)], 16),
    "slices": ([6, 9, 4], [(0, {"rr1:0": (0, 3), "rr1:1": (4, 9)}), (1, {"rr1:0": (3, 6), "rr1:2": (4, 4)})], 16),
    "empty capture": ([0, 3, 0], [(0, None)], 8),
}


def _receivers(captures, spec):
    return [_receiver_manifest(rank, list(captures), ranges) for rank, ranges in spec]


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_staged_send_puts_the_same_bytes_in_the_same_fuses_as_the_in_place_send(sim, shape, dtype):
    lengths, spec, budget = SHAPES[shape]
    captures = _captures(lengths, dtype)
    tx, group, peers = _host_sender(captures, _receivers(captures, spec), budget)
    expected = _reference_fuses(tx, group, peers)

    group.send(tx)

    assert _same_fuses(group.nccl.fuses, expected)
    assert sum(len(f) for f in expected) > 0
    assert len(tx) == 0  # every sent capture discarded, as before
    assert ("empty_cache",) in sim.log


@pytest.mark.parametrize("send_while_generating", [False, True])
def test_captures_stored_during_a_send_stay_and_the_wire_carries_the_snapshot(sim, send_while_generating):
    captures = dict(zip(["a", "b", "rr1:c"], _captures([3, 5, 2]).values()))
    tx, group, peers = _host_sender(captures, [_receiver_manifest(0, list(captures))], 16)
    tx.send_while_generating = send_while_generating
    expected = _reference_fuses(tx, group, peers)
    newer, late = torch.full((4, 2, 2), 7, dtype=torch.uint8), torch.ones(2, 2, 2, dtype=torch.uint8)
    gather = group.pg.all_gather_obj

    def gather_while_captures_are_stored(mine):
        tx.put("a", newer)  # a legacy id is replaced on put, here before its bytes are staged
        tx.put_new("rr1:late", late)
        return gather(mine)

    group.pg.all_gather_obj = gather_while_captures_are_stored
    group.send(tx)

    assert _same_fuses(group.nccl.fuses, expected) and len(group.nccl.fuses) == 3
    assert sorted(tx.held_sample_ids()) == ["a", "rr1:late"]
    assert torch.equal(tx.get("rr1:late").tensor(), late)
    assert torch.equal(tx.get("a").tensor(), newer)


@pytest.mark.parametrize("rows", [2, 5], ids=["routing rows only", "wider capture"])
@pytest.mark.parametrize("nccl_device", ["cuda:0", "cpu"], ids=["staged from host", "sent in place"])
def test_a_continuation_sends_the_manifest_and_bytes_of_the_flat_capture_it_replaces(sim, rows, nccl_device):
    # Three calls of one trajectory, each continuing the previous call's capture; widths as uint16 bytes.
    gen = torch.Generator().manual_seed(0)
    own = [torch.randint(0, 65536, (n, rows, 2), generator=gen).to(torch.uint16) for n in (5, 3, 4)]
    ids = ["rr1:0", "rr1:1", "rr1:2"]
    # Windows that cross chunk edges, lie inside one chunk, and are empty.
    receivers = [
        _receiver_manifest(0, ids, {"rr1:1": (4, 8), "rr1:2": (2, 11)}),
        _receiver_manifest(1, ids[1:], {"rr1:1": (5, 7), "rr1:2": (12, 12)}),
    ]
    sent = []
    for chained in (True, False):
        tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
        for k, sid in enumerate(ids):
            if chained:
                tx.put_new(sid, own[k], prefix=tx.get(ids[k - 1]) if k else None)
            else:
                tx.put_new(sid, torch.cat(own[: k + 1]))
        assert len(tx.get("rr1:2").chunks) == (3 if chained else 1)
        peers = [*receivers, _sender_manifest(2, []), _sender_manifest(3, [])]
        group = RouterReplayGroup(
            role="sender", rank=2, world_size=len(peers), pg=_PG(peers), nccl=_NCCL(),
            device=torch.device(nccl_device), staging_bytes=24,
        )
        manifest = group._build_send_manifest(tx.snapshot(), cache_device=tx.device)
        group.send(tx)
        sent.append(((manifest.held, manifest.shapes, manifest.dtypes, manifest.staging_bytes), group.nccl.fuses))
        assert len(tx) == 0

    (chain_manifest, chain_fuses), (flat_manifest, flat_fuses) = sent
    assert chain_manifest == flat_manifest
    assert _same_fuses(chain_fuses, flat_fuses) and sum(len(f) for f in flat_fuses) == 4


def test_gpu_cache_bounds_flattened_captures_across_receivers(sim, monkeypatch):
    tx = RouterReplayCacheTX("cpu", 1024)
    tx.put("parent", torch.ones((1, 2, 2), dtype=torch.uint8))
    tx.put("child", torch.full((1, 2, 2), 2, dtype=torch.uint8), prefix=tx.get("parent"))
    snapshot = tx.snapshot()
    group = RouterReplayGroup(
        role="sender", rank=4, world_size=5, pg=_PG([]), nccl=_NCCL(),
        device=torch.device("cuda:0"), staging_bytes=16,
    )
    manifest = group._build_send_manifest(snapshot, cache_device=group.device)
    receivers = [_receiver_manifest(i, ["child"]) for i in range(4)]
    plan, missing = _compute_plan([*receivers, manifest])
    rounds = _plan_rounds([*receivers, manifest], plan)
    assert not missing and [sum(op.nbytes for op in ops) for ops in rounds] == [16, 16]

    original = type(snapshot["child"]).tensor
    flattened = []
    peak = 0

    def track(capture, *args):
        nonlocal peak
        value = original(capture, *args)
        flattened.append(weakref.ref(value))
        peak = max(peak, sum(t.nbytes for ref in flattened if (t := ref()) is not None))
        return value

    monkeypatch.setattr(type(snapshot["child"]), "tensor", track)
    group.device = torch.device("cpu")
    group._run_data_exchange_send(rounds, snapshot, budget=manifest.staging_bytes, stage_from_host=False)
    assert peak == 16
    assert sum(len(fuse) for fuse in group.nccl.fuses) == 4


def test_a_sender_holding_nothing_needed_still_joins_every_fuse(sim):
    captures = _captures([3, 5, 2, 7])
    receivers = [_receiver_manifest(0, list(captures))]
    # The captures live on another sender (rank 3), whose small budget splits the plan; this sender holds none.
    other = _sender_manifest(3, list(captures))
    other.shapes = {sid: list(capture.shape) for sid, capture in captures.items()}
    other.staging_bytes = 16
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    group = RouterReplayGroup(
        role="sender", rank=2, world_size=4, pg=_PG([*receivers, _sender_manifest(2, []), other]), nccl=_NCCL(),
        device=torch.device("cuda:0"), staging_bytes=None,
    )

    group.send(tx)

    assert [len(f) for f in group.nccl.fuses] == [0, 0, 0, 0]
    assert group._stager is None
    assert ("empty_cache",) not in sim.log


def test_each_receiver_lands_exactly_what_the_host_cache_held(sim):
    lengths, spec, budget = SHAPES["slices"]
    captures = _captures(lengths, torch.uint16)
    receivers = _receivers(captures, spec)
    tx, sender, peers = _host_sender(captures, receivers, budget)
    sender_manifest = sender._build_send_manifest(tx.snapshot(), cache_device=tx.device)
    sender.send(tx)

    for rank, ranges in spec:
        wire = [t for fuse in sender.nccl.fuses for dst, t in fuse if dst == rank]
        manifests = [sender_manifest if m.rank == sender.rank else m for m in peers]
        receiver = RouterReplayGroup(
            role="receiver", rank=rank, world_size=len(peers), pg=_PG(manifests), nccl=_NCCL(wire),
            device=torch.device("cpu"),
        )
        rx = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)
        receiver.recv(rx, needed_sample_ids=list(captures), token_ranges=ranges)
        for sid, capture in captures.items():
            start, end = (ranges or {}).get(sid, (0, capture.shape[0]))
            assert torch.equal(rx.pop(sid), capture[start:end])


def _round_events(log):
    """Per round: the log index of its last copy into the device buffer and of the host wait on its sends."""
    recorded = {e[2]: i for i, e in enumerate(log) if e[0] == "record"}
    staged = [recorded[e[2]] for e in log if e[0] == "wait" and e[1] == "send"]
    sent_ids = [e[2] for e in log if e[0] == "record" and e[1] == "send"]
    syncs = {}
    for i, e in enumerate(log):
        if e[0] == "sync":
            syncs.setdefault(e[1], i)  # the first wait on each event
    return staged, [syncs.get(event_id) for event_id in sent_ids]


def test_next_round_is_copied_in_while_the_current_one_is_on_the_wire(sim):
    captures = _captures([3, 5, 2, 7, 1, 4])
    tx, group, _ = _host_sender(captures, [_receiver_manifest(0, list(captures))], 24)
    group.send(tx)

    staged, sent_syncs = _round_events(sim.log)
    assert len(staged) == len(sent_syncs) >= 3
    for k in range(len(staged) - 1):
        # Round k+1 is staged before the host waits for round k's sends.
        assert staged[k + 1] < sent_syncs[k]
    starts = [i for i, e in enumerate(sim.log) if e[0] == "group_start"]
    waits = [i for i, e in enumerate(sim.log) if e[0] == "wait" and e[1] == "send"]
    assert len(waits) == len(starts) and all(w < s for w, s in zip(waits, starts, strict=True))
    allocs = [e[2] for e in sim.log if e[0] == "alloc"]
    assert 2 <= len(allocs) <= len(staged) and set(allocs) == {"copy"}  # a slot's buffer can serve several rounds
    assert [e[1] for e in sim.log if e[0] == "record_stream"] == ["send"] * len(allocs)
    assert sim.max_live_device_buffers <= 2

def test_a_sender_whose_first_rounds_are_empty_sends_its_later_round(sim):
    captures = _captures([2, 2, 2])
    group = RouterReplayGroup(
        role="sender", rank=1, world_size=2, pg=_PG([]), nccl=_NCCL(), device=torch.device("cuda:0"), staging_bytes=8
    )
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tx.put("rr1:0", captures["rr1:0"])
    op = all2all._TransferOp(sender_rank=1, recv_rank=0, sample_id="rr1:0", shape=(2, 2, 2), dtype=torch.uint8)

    group._send_staged([[], [], [op]], tx.snapshot(), 8)

    assert [len(fuse) for fuse in group.nccl.fuses] == [0, 0, 1]
    assert torch.equal(group.nccl.fuses[2][0][1], captures["rr1:0"].contiguous().view(torch.uint8))
    assert group._stager._slabs == [None, None]


def test_an_oversize_round_waits_for_the_wire_instead_of_doubling_device_memory(sim):
    captures = _captures([2, 40, 30, 1])
    tx, group, _ = _host_sender(captures, [_receiver_manifest(0, list(captures))], 16)
    group.send(tx)

    allocs, sent_syncs = _round_events(sim.log)
    sizes = [e[1] for e in sim.log if e[0] == "alloc"]
    for k in range(len(allocs) - 1):
        if sizes[k] + sizes[k + 1] > 2 * 16:
            assert sent_syncs[k] < allocs[k + 1]
        else:
            assert allocs[k + 1] < sent_syncs[k]
    assert max(sizes) == 160
    assert sim.max_live_device_bytes == 160


def test_a_failure_mid_send_keeps_the_cache_and_the_next_send_is_exact(sim):
    captures = _captures([3, 5, 2, 7, 1, 4])
    receivers = [_receiver_manifest(0, list(captures))]
    tx, group, peers = _host_sender(captures, receivers, 24)
    expected = _reference_fuses(tx, group, peers)
    group.nccl = _NCCL(fail_at_fuse=2)

    with pytest.raises(RuntimeError, match="simulated NCCL failure"):
        group.send(tx)
    assert sorted(tx.held_sample_ids()) == sorted(captures)

    group.nccl = _NCCL()
    group.send(tx)
    assert _same_fuses(group.nccl.fuses, expected)
    assert len(tx) == 0


def test_budget_comes_from_free_device_memory_unless_set(sim, monkeypatch):
    monkeypatch.delenv("ARCTIC_ROUTER_REPLAY_STAGING_BYTES", raising=False)
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tx.put("rr1:a", torch.zeros((1, 2, 2), dtype=torch.uint8))
    auto = RouterReplayGroup(role="sender", rank=1, world_size=2, pg=_PG([]), nccl=None, device=torch.device("cuda:0"))
    explicit = RouterReplayGroup(
        role="sender", rank=1, world_size=2, pg=_PG([]), nccl=None, device=torch.device("cuda:0"), staging_bytes=1234,
    )

    assert auto._build_send_manifest(tx.snapshot(), cache_device=tx.device).staging_bytes == 4096 // 4
    assert explicit._build_send_manifest(tx.snapshot(), cache_device=tx.device).staging_bytes == 1234
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (8, 1 << 30))
    assert auto._build_send_manifest(tx.snapshot(), cache_device=tx.device).staging_bytes == 2


def test_staged_send_uses_the_stream_that_waits_for_its_copy(sim, monkeypatch):
    captures = _captures([2])
    tx, group, _ = _host_sender(captures, [_receiver_manifest(0, list(captures))], 16)
    group.device = torch.device("cuda:1")
    send_stream = _Stream("send")
    ambient_stream = _Stream("other-device")

    def current_stream(device=None):
        return send_stream if device == group.device else ambient_stream

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    used_streams = []

    def send(tensor, dst, stream=None):
        used_streams.append(stream or ambient_stream)

    monkeypatch.setattr(group.nccl, "send", send)

    group.send(tx)

    assert used_streams == [send_stream]


def test_a_cache_on_the_nccl_device_sends_in_place_without_staging(sim, monkeypatch):
    def no_stager(*a, **k):
        raise AssertionError("a cache on the NCCL device must not stage")

    monkeypatch.setattr(all2all, "_PinnedStager", no_stager)
    monkeypatch.setattr(torch.cuda, "mem_get_info", no_stager)
    lengths, spec, _ = SHAPES["slices"]
    captures = _captures(lengths)
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    for sid, capture in captures.items():
        tx.put(sid, capture)
    peers = [*_receivers(captures, spec), _sender_manifest(2, [])]
    group = RouterReplayGroup(
        role="sender", rank=2, world_size=len(peers), pg=_PG(peers), nccl=_NCCL(), device=torch.device("cpu"),
    )
    expected = _reference_fuses(tx, group, peers)

    group.send(tx)

    assert group._build_send_manifest(captures, cache_device=torch.device("cpu")).staging_bytes is None
    assert _same_fuses(group.nccl.fuses, expected)
    assert ("empty_cache",) not in sim.log
