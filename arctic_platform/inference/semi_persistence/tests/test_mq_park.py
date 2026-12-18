"""A parked rank must reach the parked reader whichever way vLLM's busy loop reads the queue.

``park_rank`` swaps ``WorkerProc.rpc_broadcast_mq`` for a ``_ParkedReader``. vLLM
0.34's ``worker_busy_loop`` read that attribute on every iteration; 0.35 binds
it to a local before the loop, so the swap alone never reached it: the rank
kept blocking on the closed queue, ``rank<R>.parked`` never appeared, and every
multi-node dump failed with ``message-queue park failed`` (GLM-5.3-Flash TP16).

The doubles stand in for vLLM's ``WorkerProc`` and ``MessageQueue``; the park,
the file handshake and the unpark are the real ``mq_plane`` code.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types

import pytest

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PKG)

import mq_plane  # noqa: E402


class _Reader:
    def __init__(self, items):
        self.items = list(items)

    def dequeue(self, *args, **kwargs):
        return self.items.pop(0)

    def wait_until_ready(self):
        pass


class _Writer:
    def __init__(self, *args, **kwargs):
        self.sent = []

    def enqueue(self, item):
        self.sent.append(item)

    def export_handle(self):
        return "response-handle"

    def wait_until_ready(self):
        pass


class WorkerProc:
    """The two loop shapes; ``park_rank`` runs inside an RPC, so it finds ``self`` on the stack."""

    def __init__(self):
        self.rank = 0
        self.rpc_broadcast_mq = _Reader(["park"])
        self.worker_response_mq = _Writer()

    def rpc(self, unpark_dir):
        mq_plane.park_rank(None, unpark_dir)
        self.worker_response_mq.enqueue("park ack")

    def loop_034(self, n):
        return [self.rpc_broadcast_mq.dequeue(indefinite=True) for _ in range(n)]

    def loop_035(self, n):
        rpc_mq = self.rpc_broadcast_mq
        return [rpc_mq.dequeue(indefinite=True) for _ in range(n)]


@pytest.fixture
def vllm(monkeypatch):
    executor = types.ModuleType("vllm.v1.executor.multiproc_executor")
    executor.WorkerProc = WorkerProc
    shm = types.ModuleType("vllm.distributed.device_communicators.shm_broadcast")
    restored = _Reader(["first after unpark", "second after unpark"])
    shm.MessageQueue = type("MessageQueue", (_Writer,), {
        "create_from_handle": staticmethod(lambda handle, rank: restored)})
    monkeypatch.setitem(sys.modules, executor.__name__, executor)
    monkeypatch.setitem(sys.modules, shm.__name__, shm)
    monkeypatch.setattr(mq_plane, "_nap", time.sleep)
    return restored


@pytest.mark.parametrize("loop", ["loop_034", "loop_035"])
def test_park_reaches_the_busy_loop_and_unpark_resumes_it(vllm, tmp_path, loop):
    proc = WorkerProc()
    got = []

    def busy_loop():
        # The RPC that parks arrives on the original queue, as it does on the cluster.
        rpc_mq = proc.rpc_broadcast_mq
        assert rpc_mq.dequeue() == "park"
        proc.rpc(str(tmp_path))
        if loop == "loop_035":
            got.extend(rpc_mq.dequeue(indefinite=True) for _ in range(2))
        else:
            got.extend(getattr(proc, loop)(2))

    thread = threading.Thread(target=busy_loop, daemon=True)
    thread.start()
    parked = tmp_path / "rank0.parked"
    deadline = time.monotonic() + 5
    while not parked.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert parked.exists(), "the busy loop never reached the parked reader"

    mq_plane.write_orders(str(tmp_path), "broadcast-handle", [0])
    thread.join(5)

    assert got == ["first after unpark", "second after unpark"]
    assert proc.rpc_broadcast_mq is vllm
    assert (tmp_path / "rank0.out").exists()


def test_a_second_park_still_reaches_a_loop_bound_to_the_first_reader(vllm, tmp_path):
    proc = WorkerProc()
    loop_mq = proc.rpc_broadcast_mq
    mq_plane._follow_proc_reader(proc, loop_mq)
    proc.rpc_broadcast_mq = _Reader(["from the reader the last unpark built"])

    assert loop_mq.dequeue(indefinite=True) == "from the reader the last unpark built"
