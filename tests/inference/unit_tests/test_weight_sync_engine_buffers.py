from __future__ import annotations

import sys
import types
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

if "ray" not in sys.modules:
    ray_module = types.ModuleType("ray")
    ray_module.actor = SimpleNamespace(ActorHandle=object)

    def remote(*args, **kwargs):
        if args and len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorator(obj):
            return obj

        return decorator

    ray_module.remote = remote
    ray_module.init = lambda *args, **kwargs: None
    ray_module.nodes = lambda: []
    ray_module.get = lambda *args, **kwargs: None
    ray_module.kill = lambda *args, **kwargs: None
    sys.modules["ray"] = ray_module

if "vllm" not in sys.modules:
    vllm_module = types.ModuleType("vllm")
    config_module = types.ModuleType("vllm.config")
    loggers_module = types.ModuleType("vllm.v1.metrics.loggers")
    stats_module = types.ModuleType("vllm.v1.metrics.stats")

    class VllmConfig:
        pass

    class StatLoggerBase:
        pass

    class IterationStats:
        pass

    class SchedulerStats:
        pass

    config_module.VllmConfig = VllmConfig
    loggers_module.StatLoggerBase = StatLoggerBase
    stats_module.IterationStats = IterationStats
    stats_module.SchedulerStats = SchedulerStats

    sys.modules["vllm"] = vllm_module
    sys.modules["vllm.config"] = config_module
    sys.modules["vllm.v1"] = types.ModuleType("vllm.v1")
    sys.modules["vllm.v1.metrics"] = types.ModuleType("vllm.v1.metrics")
    sys.modules["vllm.v1.metrics.loggers"] = loggers_module
    sys.modules["vllm.v1.metrics.stats"] = stats_module

if "arctic_platform.inference.server" not in sys.modules:
    package_root = Path(__file__).parents[3] / "arctic_platform" / "inference" / "server"
    server_module = types.ModuleType("arctic_platform.inference.server")
    server_module.__path__ = [str(package_root)]
    weight_sync_module = types.ModuleType("arctic_platform.inference.server.weight_sync")
    weight_sync_module.__path__ = [str(package_root / "weight_sync")]
    sys.modules["arctic_platform.inference.server"] = server_module
    sys.modules["arctic_platform.inference.server.weight_sync"] = weight_sync_module

from arctic_platform.inference.server.weight_sync.engine import NCCLEngine


class _FakeStream:
    def __init__(self) -> None:
        self.ops: list[tuple] = []

    def wait_event(self, event) -> None:
        self.ops.append(("wait_event", event.name))

    def wait_stream(self, stream) -> None:
        self.ops.append(("wait_stream", stream))

    def synchronize(self) -> None:
        self.ops.append(("synchronize",))


class _FakeEvent:
    _next = 0

    def __init__(self) -> None:
        self.name = f"event-{_FakeEvent._next}"
        _FakeEvent._next += 1
        self.recorded_on = None

    def record(self, stream) -> None:
        self.recorded_on = stream
        stream.ops.append(("record_event", self.name))


def test_receive_weights_waits_for_consumer_before_reusing_bucket(monkeypatch):
    default_stream = _FakeStream()
    nccl_stream = _FakeStream()

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: default_stream)

    engine = NCCLEngine.__new__(NCCLEngine)
    engine.is_sender = False
    engine.device = torch.device("cpu")
    engine._nccl_stream = nccl_stream
    engine._data_bufs = [
        torch.zeros(8, dtype=torch.uint8),
        torch.zeros(8, dtype=torch.uint8),
    ]
    engine._meta_by_buf = {}

    recv_metas = [
        (
            0,
            {
                "is_last": False,
                "tensors": [
                    {
                        "name": "a",
                        "shape": [1],
                        "dtype": "torch.uint8",
                        "offset": 0,
                        "nbytes": 1,
                    }
                ],
            },
        ),
        (
            1,
            {
                "is_last": False,
                "tensors": [
                    {
                        "name": "b",
                        "shape": [1],
                        "dtype": "torch.uint8",
                        "offset": 0,
                        "nbytes": 1,
                    }
                ],
            },
        ),
        (
            0,
            {
                "is_last": True,
                "tensors": [
                    {
                        "name": "c",
                        "shape": [1],
                        "dtype": "torch.uint8",
                        "offset": 0,
                        "nbytes": 1,
                    }
                ],
            },
        ),
    ]

    def recv_pair(idx, stream):
        expected_idx, metadata = recv_metas.pop(0)
        assert idx == expected_idx
        stream.ops.append(("recv_pair", idx))
        engine._meta_by_buf[idx] = metadata

    def parse_meta(idx):
        return engine._meta_by_buf[idx]

    engine._recv_pair = recv_pair
    engine._parse_meta = parse_meta

    assert [name for name, _ in engine.receive_weights()] == ["a", "b", "c"]

    assert nccl_stream.ops[:3] == [
        ("wait_stream", default_stream),
        ("recv_pair", 0),
        ("synchronize",),
    ]
    reuse_idx = nccl_stream.ops.index(("recv_pair", 0), 4)
    assert ("wait_event", "event-0") in nccl_stream.ops[:reuse_idx]
    assert ("record_event", "event-0") in default_stream.ops


def test_bucket_transfer_chunks_and_reassembles_oversized_tensor(monkeypatch):
    default_stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: default_stream)

    sender = NCCLEngine.__new__(NCCLEngine)
    sender.is_sender = True
    sender.device = torch.device("cpu")
    sender.bucket_size = 4
    sender._port = 1234
    sender._nccl_stream = _FakeStream()
    sender._data_bufs = [
        torch.zeros(4, dtype=torch.uint8),
        torch.zeros(4, dtype=torch.uint8),
    ]
    sender.ensure_staging_buffers = lambda: None

    buckets = []

    def flush(idx, meta, *, is_last, prev_idx):
        del prev_idx
        buckets.append(
            (
                idx,
                {"tensors": [dict(entry) for entry in meta], "is_last": is_last},
                sender._data_bufs[idx].clone(),
            )
        )

    sender._flush_bucket_send = flush
    result = sender.send_weights(
        [
            ("large", torch.arange(10, dtype=torch.uint8)),
            ("tail", torch.tensor([10, 11], dtype=torch.uint8)),
        ]
    )

    assert result["params_sent"] == 2
    assert result["buckets"] == 3
    assert [metadata["is_last"] for _, metadata, _ in buckets] == [
        False,
        False,
        True,
    ]
    assert [metadata["tensors"][0].get("tensor_offset") for _, metadata, _ in buckets] == [0, 4, 8]
    assert buckets[-1][1]["tensors"][1]["name"] == "tail"
    assert [data.tolist() for _, _, data in buckets] == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
    ]

    receiver = NCCLEngine.__new__(NCCLEngine)
    receiver.is_sender = False
    receiver.device = torch.device("cpu")
    receiver._nccl_stream = _FakeStream()
    receiver._data_bufs = [
        torch.zeros(4, dtype=torch.uint8),
        torch.zeros(4, dtype=torch.uint8),
    ]
    receiver.ensure_staging_buffers = lambda: None
    receiver._meta_by_buf = {}
    pending = list(buckets)

    def recv_pair(idx, stream):
        expected_idx, metadata, data = pending.pop(0)
        assert idx == expected_idx
        receiver._data_bufs[idx].copy_(data)
        receiver._meta_by_buf[idx] = metadata
        stream.ops.append(("recv_pair", idx))

    receiver._recv_pair = recv_pair
    receiver._parse_meta = lambda idx: receiver._meta_by_buf[idx]

    received = {name: tensor.clone() for name, tensor in receiver.receive_weights()}
    torch.testing.assert_close(received["large"], torch.arange(10, dtype=torch.uint8))
    torch.testing.assert_close(received["tail"], torch.tensor([10, 11], dtype=torch.uint8))


@pytest.mark.parametrize("direct", [False, True])
def test_sender_lets_go_of_each_tensor_before_asking_for_the_next(monkeypatch, direct):
    # An expert-parallel export gathers its next tensor when asked for it; the sender must not still hold this one.
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    sender = NCCLEngine.__new__(NCCLEngine)
    sender.is_sender = True
    sender.device = torch.device("cpu")
    sender.bucket_size = 4
    sender._port = 1234
    sender._nccl_stream = _FakeStream()
    sender._data_bufs = [torch.zeros(4, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)]
    sender.ensure_staging_buffers = lambda: None
    sender._flush_bucket_send = lambda idx, meta, *, is_last, prev_idx: None
    sender._send_one_direct = lambda name, w, stream: None
    sender._write_meta = lambda idx, entries, *, is_last: None
    sender._meta_bufs = [None]
    sender._send_buf = lambda buf, stream: None
    still_held = []

    def gathered():
        previous = None
        for size in (10, 2, 10, 2):  # with a 4-byte bucket: chunked and packed tensors
            if previous is not None:
                still_held.append(previous() is not None)
            tensor = torch.arange(size, dtype=torch.uint8)
            previous = weakref.ref(tensor)
            yield f"w{size}", tensor
            del tensor

    (sender.send_weights_direct if direct else sender.send_weights)(gathered())

    assert still_held == [False, False, False]


@pytest.mark.parametrize("bucket_size", [11, 12, 32])
def test_mixed_dtype_bucket_roundtrip_preserves_exact_values(monkeypatch, bucket_size):
    default = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: default)
    sender = NCCLEngine.__new__(NCCLEngine)
    sender.is_sender = True
    sender.device = torch.device("cpu")
    sender.bucket_size = bucket_size
    sender._port = 1234
    sender._nccl_stream = _FakeStream()
    sender._data_bufs = [torch.zeros(bucket_size, dtype=torch.uint8) for _ in range(2)]
    buckets = []

    def flush(idx, meta, *, is_last, prev_idx):
        buckets.append((idx, {"tensors": [dict(x) for x in meta], "is_last": is_last}, sender._data_bufs[idx].clone()))

    sender._flush_bucket_send = flush
    weights = [
        ("bf16_scalar", torch.tensor([1.5], dtype=torch.bfloat16)),
        ("fp32_gate", torch.tensor([0.125, -3.5], dtype=torch.float32)),
        ("byte", torch.tensor([7], dtype=torch.uint8)),
        ("fp64_scale", torch.tensor([2.75], dtype=torch.float64)),
        ("large", torch.arange(10, dtype=torch.float32)),
        ("tail", torch.tensor([0.5], dtype=torch.bfloat16)),
    ]
    sender.send_weights(weights)
    for _, metadata, _ in buckets:
        for entry in metadata["tensors"]:
            if "tensor_offset" not in entry:
                dtype = getattr(torch, entry["dtype"].removeprefix("torch."))
                assert entry["offset"] % dtype.itemsize == 0
            assert entry["offset"] + entry["nbytes"] <= bucket_size

    receiver = NCCLEngine.__new__(NCCLEngine)
    receiver.is_sender = False
    receiver.device = torch.device("cpu")
    receiver._nccl_stream = _FakeStream()
    receiver._data_bufs = [torch.zeros(bucket_size, dtype=torch.uint8) for _ in range(2)]
    metadata_by_buffer = {}

    def receive(idx, stream):
        expected, metadata, data = buckets.pop(0)
        assert idx == expected
        receiver._data_bufs[idx].copy_(data)
        metadata_by_buffer[idx] = metadata

    receiver._recv_pair = receive
    receiver._parse_meta = metadata_by_buffer.__getitem__
    received = {name: value.clone() for name, value in receiver.receive_weights()}
    assert received.keys() == dict(weights).keys()
    for name, expected in weights:
        assert received[name].dtype == expected.dtype
        assert torch.equal(received[name], expected)


def test_receiver_accepts_unaligned_fp32_from_older_sender(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    expected = torch.tensor([0.125, -3.5], dtype=torch.float32)
    receiver = NCCLEngine.__new__(NCCLEngine)
    receiver.is_sender = False
    receiver.device = torch.device("cpu")
    receiver._nccl_stream = _FakeStream()
    data = torch.zeros(16, dtype=torch.uint8)
    data[2:10].copy_(expected.view(torch.uint8))
    receiver._data_bufs = [data, torch.zeros_like(data)]
    receiver._recv_pair = lambda idx, stream: None
    receiver._parse_meta = lambda idx: {
        "is_last": True,
        "tensors": [{"name": "gate", "shape": [2], "dtype": "torch.float32", "offset": 2, "nbytes": 8}],
    }
    received = dict(receiver.receive_weights())["gate"]
    assert torch.equal(received, expected)
    assert received.storage_offset() % expected.element_size() == 0


@pytest.mark.parametrize("case", ["nonfinal", "singleton", "split"])
def test_bucket_metadata_limit(monkeypatch, case):
    from arctic_platform.inference.server.weight_sync.engine import META_BUF_SIZE, _META_PAYLOAD_LIMIT, _bucket_meta_nbytes

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    sender = NCCLEngine.__new__(NCCLEngine)
    sender.is_sender = True
    sender.device = torch.device("cpu")
    sender.bucket_size = 2048
    sender._port = 1234
    sender._nccl_stream = _FakeStream()
    sender._data_bufs = [torch.empty(2048, dtype=torch.uint8) for _ in range(2)]
    sender._meta_bufs = [torch.empty(META_BUF_SIZE, dtype=torch.uint8) for _ in range(2)]
    delivered = []

    def flush(idx, meta, *, is_last, prev_idx):
        sender._write_meta(idx, meta, is_last=is_last)
        delivered.extend(entry["name"] for entry in sender._parse_meta(idx)["tensors"])

    sender._flush_bucket_send = flush
    if case != "nonfinal":
        size = 1 if case == "singleton" else sender.bucket_size
        entry = dict(name="", shape=[size], dtype="torch.bfloat16", offset=0, nbytes=min(2 * size, sender.bucket_size))
        if case == "split":
            entry.update(tensor_offset=sender.bucket_size, tensor_nbytes=2 * size)
        name = "x" * (_META_PAYLOAD_LIMIT - _bucket_meta_nbytes([entry], is_last=True))
        sender.send_weights([(name, torch.ones(size, dtype=torch.bfloat16))])
        assert delivered == [name] * (2 if case == "split" else 1)
        return

    entries = [
        dict(name=str(i).zfill(4), shape=[1], dtype="torch.bfloat16", offset=2 * i, nbytes=2) for i in range(1024)
    ]
    # Fill the metadata exactly with "true", then force a flush with "false".
    pad, remainder = divmod(_META_PAYLOAD_LIMIT - _bucket_meta_nbytes(entries, is_last=True), len(entries))
    for i, entry in enumerate(entries):
        entry["name"] += "x" * (pad + (i < remainder))
    assert _bucket_meta_nbytes(entries, is_last=True) == _META_PAYLOAD_LIMIT
    weights = [(e["name"], torch.ones(1, dtype=torch.bfloat16)) for e in entries]
    weights.append(("extra", torch.zeros(1)))
    sender.send_weights(weights)
    assert delivered == [name for name, _ in weights]
