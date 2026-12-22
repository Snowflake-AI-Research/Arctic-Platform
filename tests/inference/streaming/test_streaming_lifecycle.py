"""Regression coverage for streaming cleanup, admission, and lifecycle safety."""

import asyncio
import time
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from test_review_regressions import local_worker
from arctic_platform.inference.server.config import ModelConfig
from arctic_platform.inference.server.replica_pool import ReplicaPool
from arctic_platform.inference.server.scheduler import Scheduler
from arctic_platform.inference.server.streaming import StreamLimits
from arctic_platform.inference.server.testing import RemoteMock
from arctic_platform.inference.server.worker import InferenceWorker
from arctic_platform.inference.server.worker import WorkerLifecycleState


WEIGHT_METHODS = (
    "sync_weights",
    "sync_weights_broadcast",
    "sync_lora_weights_broadcast",
    "sync_spec_weights",
)
MUTATIONS = [("sleep", None)] + [
    (method, strategy)
    for method in WEIGHT_METHODS
    for strategy in ("pause", "drain", "skip", "hotswap")
    if method != "sync_spec_weights" or strategy != "pause"
]


def make_handle():
    handle = MagicMock()
    for method in (*WEIGHT_METHODS, "sleep", "wake_up", "pause_generation",
                   "resume_generation", "abort_stream"):
        getattr(handle, method).remote = AsyncMock(return_value={"status": "aborted"})
    handle.generate.remote = RemoteMock(return_value={"text": "legacy", "token_ids": [1]})
    return handle


def make_pool(replicas=1):
    """A pool of *replicas* mock workers; returns it and the first worker."""
    handles = [make_handle() for _ in range(replicas)]
    pool = ReplicaPool()
    pool._config = ModelConfig(model="fake")
    pool._workers = handles
    pool._scheduler = Scheduler(handles, capacity=1024)
    pool._reset_prefix_cache_after_weight_sync = AsyncMock(return_value={"status": "ok"})
    return pool, handles[0]


async def mutate(pool, method, strategy):
    if method == "sleep":
        return await pool.sleep()
    kwargs = dict(master_addr="127.0.0.1", master_port=12345, strategy=strategy)
    if method == "sync_lora_weights_broadcast":
        kwargs["lora_config"] = {}
    return await getattr(pool, method)(**kwargs)


@pytest.mark.parametrize("ignore_cancellation", [False, True])
def test_cancel_during_iterator_close_blocks_mutation(ignore_cancellation):
    async def scenario():
        worker = local_worker()
        entered = asyncio.Event()
        cancelled = asyncio.Event()
        release = asyncio.Event()
        close_tasks = []

        class ControlledOutput:
            sent = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self.sent:
                    raise StopAsyncIteration
                self.sent = True
                return SimpleNamespace(prompt_token_ids=[1], outputs=[SimpleNamespace(
                    index=0, text="x", token_ids=[2], finish_reason="stop"
                )])

            async def aclose(self):
                close_tasks.append(asyncio.current_task())
                entered.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    if ignore_cancellation:
                        await release.wait()
                    else:
                        raise

        worker.llm.generate = lambda *args, **kwargs: ControlledOutput()
        worker.llm.pause_generation = AsyncMock()
        worker.start_stream(
            "closing", "prompt", {"max_tokens": 1}, 20,
            asdict(StreamLimits(cleanup_timeout_s=0.05)),
        )
        session = worker._engine_streams["closing"]
        try:
            await asyncio.wait_for(entered.wait(), 1)
            result = await asyncio.wait_for(worker.abort_stream("closing"), 1)
            assert result["status"] == "cleanup_unconfirmed"
            assert cancelled.is_set()
            if not ignore_cancellation:
                assert close_tasks[0].done()
            with pytest.raises(RuntimeError, match="cleanup unconfirmed"):
                await worker.pause_generation()
            worker.llm.pause_generation.assert_not_awaited()
        finally:
            release.set()
            await asyncio.gather(session.pump, *close_tasks, return_exceptions=True)
            session.watchdog.cancel()

    asyncio.run(scenario())


@pytest.mark.parametrize("prefix_routing, routing_key, strict", [
    (False, None, False), (True, None, False), (True, None, True), (False, "key", False),
])
def test_quarantine_blocks_legacy_dispatch_until_worker_replacement(prefix_routing, routing_key, strict):
    async def scenario():
        pool, handle = make_pool()
        scheduler = pool._scheduler
        scheduler._prefix_routing = prefix_routing
        stream = scheduler.stream_generate("failed", "prompt")
        stream.worker = scheduler._workers[0]
        stream.worker.active_requests = stream.worker.streaming_requests = 1
        handle.abort_stream.remote.return_value = {"status": "cleanup_unconfirmed"}
        await stream.abort()
        scheduler.mark_worker_available(0)
        try:
            assert not scheduler.is_worker_available(0)
            stream.worker.available = True
            future = scheduler.submit("prompt", {}, routing_key=routing_key, strict=strict)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(future), 0.02)
            handle.generate.remote.assert_not_awaited()
            replacement = MagicMock()
            replacement.generate.remote = RemoteMock(return_value={"text": "recovered"})
            scheduler.update_worker_handle(0, replacement)
            scheduler.mark_worker_available(0)
            assert (await asyncio.wait_for(future, 1))["text"] == "recovered"
            replacement.generate.remote.assert_awaited_once()
        finally:
            await scheduler.shutdown()

    asyncio.run(scenario())


def test_generator_cancel_failure_quarantines_worker(monkeypatch):
    async def scenario():
        pool, _ = make_pool()
        scheduler = pool._scheduler
        stream = scheduler.stream_generate("cancel", "prompt")
        stream.worker = scheduler._workers[0]
        stream.worker.active_requests = stream.worker.streaming_requests = 1
        stream.remote_stream = object()
        monkeypatch.setattr("ray.cancel", MagicMock(side_effect=RuntimeError("cancel failed")))
        result = await stream.abort()
        assert result["status"] == "cleanup_unconfirmed"
        scheduler.mark_worker_available(0)
        assert not scheduler.is_worker_available(0)
        await scheduler.shutdown()

    asyncio.run(scenario())


def test_worker_rejects_legacy_generation_after_uncertain_cleanup():
    async def scenario():
        worker = local_worker()
        worker._stream_cleanup_failed = True
        with pytest.raises(RuntimeError, match="cleanup unconfirmed"):
            await worker.generate("prompt", {})
        assert not worker.llm.calls

    asyncio.run(scenario())


@pytest.mark.parametrize("method", WEIGHT_METHODS)
@pytest.mark.parametrize("failed", [False, True])
def test_skip_sync_does_not_clear_quarantine(method, failed):
    async def scenario():
        pool, handle = make_pool()
        scheduler = pool._scheduler
        state = scheduler._workers[0]
        state.quarantined = True
        state.available = False
        if failed:
            getattr(handle, method).remote.side_effect = RuntimeError("sync failed")
        try:
            await mutate(pool, method, "skip")
        except RuntimeError:
            assert failed
        assert not scheduler.is_worker_available(0)
        await scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("method,strategy", MUTATIONS)
@pytest.mark.parametrize("state", ["unread", "queued", "running"])
def test_mutation_aborts_all_scheduler_streams_before_engine_work(method, strategy, state):
    async def scenario():
        pool, handle = make_pool()
        scheduler = pool._scheduler
        scheduler.pause()
        stream = pool.stream_generate("existing", "prompt")
        reader = None
        if state == "queued":
            reader = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
        elif state == "running":
            stream.worker = scheduler._workers[0]
            stream.worker.active_requests = stream.worker.streaming_requests = 1

        async def engine_mutation(*args, **kwargs):
            assert stream.closed
            assert not scheduler._streams
            with pytest.raises(RuntimeError, match="not available"):
                pool.stream_generate("during-mutation", "prompt")
            return {"status": "ok"}

        getattr(handle, method).remote.side_effect = engine_mutation
        try:
            await asyncio.wait_for(mutate(pool, method, strategy), 1)
            assert stream.closed
            assert stream.error == "lifecycle_change"
            getattr(handle, method).remote.assert_awaited_once()
            if method == "sleep":
                await pool.wake_up()
            follow_up = pool.stream_generate("after-mutation", "prompt")
            await follow_up.aclose()
        finally:
            await stream.abort()
            if reader is not None:
                await asyncio.gather(reader, return_exceptions=True)
            await scheduler.shutdown()

    asyncio.run(scenario())


def test_scale_up_keeps_stream_admission_open():
    async def scenario():
        pool, _ = make_pool()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def initialize(*args):
            entered.set()
            await release.wait()

        new_handle = MagicMock()
        new_handle.initialize.remote = AsyncMock(side_effect=initialize)
        pool._make_worker = lambda *args, **kwargs: new_handle
        pool._engine_kwargs = lambda: {}
        scaling = asyncio.create_task(pool.scale_up(2))
        try:
            await entered.wait()
            stream = pool.stream_generate("during-scale-up", "prompt")
            assert not stream.closed
            assert (await pool.generate("prompt", {}))[0]["text"] == "legacy"
            await stream.aclose()
        finally:
            release.set()
            await scaling
            await pool._scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("method,strategy", MUTATIONS)
def test_uncertain_stream_cleanup_prevents_engine_mutation(method, strategy):
    async def scenario():
        pool, handle = make_pool()
        scheduler = pool._scheduler
        stream = pool.stream_generate("uncertain", "prompt")
        stream.worker = scheduler._workers[0]
        stream.worker.active_requests = stream.worker.streaming_requests = 1
        handle.abort_stream.remote.return_value = {"status": "cleanup_unconfirmed"}
        healthy = MagicMock()
        healthy.generate.remote = RemoteMock(return_value={"text": "healthy"})
        getattr(healthy, method).remote = AsyncMock()
        healthy.pause_generation.remote = AsyncMock()
        pool._workers.append(healthy)
        scheduler.add_worker(healthy)
        try:
            with pytest.raises(RuntimeError, match="cleanup unconfirmed"):
                await mutate(pool, method, strategy)
            for worker in (handle, healthy):
                getattr(worker, method).remote.assert_not_awaited()
                worker.pause_generation.remote.assert_not_awaited()
            assert scheduler._workers[0].quarantined
            assert not scheduler.is_worker_available(0)
            assert scheduler.is_worker_available(1)
            assert not scheduler._paused
            assert not pool._stream_admission_blocked
            assert not pool.sleeping
            assert await pool.wake_up() == {"status": "already_ready"}
            result = await asyncio.wait_for(scheduler.submit("prompt", {}), 1)
            assert result["text"] == "healthy"
            healthy.generate.remote.assert_awaited_once()
            handle.generate.remote.assert_not_awaited()
            follow_up = pool.stream_generate("after-failed-mutation", "prompt")
            await follow_up.aclose()
        finally:
            await scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("method,strategy,phase", [
    ("sleep", None, "abort_streams"),
    ("sleep", None, "drain"),
] + [
    (method, strategy, phase)
    for method, strategy in MUTATIONS[1:]
    for phase in ("abort_streams", "drain")
    if phase == "abort_streams" or strategy == "drain"
])
@pytest.mark.parametrize("initially_paused", [False, True])
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_lifecycle_preparation_failure_restores_previous_state(
    method, strategy, phase, initially_paused, failure,
):
    async def scenario():
        pool, handle = make_pool()
        scheduler = pool._scheduler
        unavailable = MagicMock()
        pool._workers.append(unavailable)
        scheduler.add_worker(unavailable)
        scheduler.mark_worker_unavailable(1)
        if initially_paused:
            scheduler.pause()
        original_phase = getattr(scheduler, phase)
        setattr(scheduler, phase, AsyncMock(side_effect=failure("preparation failed")))
        try:
            with pytest.raises(failure, match="preparation failed"):
                await mutate(pool, method, strategy)
            assert scheduler._paused == initially_paused
            assert scheduler.is_worker_available(0)
            assert not scheduler.is_worker_available(1)
            assert not pool._stream_admission_blocked
            assert not pool.sleeping
            getattr(handle, method).remote.assert_not_awaited()
        finally:
            setattr(scheduler, phase, original_phase)
            await scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("method,strategy", MUTATIONS[1:])
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_weight_sync_preparation_failure_does_not_wake_sleeping_pool(method, strategy, failure):
    async def scenario():
        pool, handle = make_pool()
        scheduler = pool._scheduler
        await pool.sleep()
        original_abort = scheduler.abort_streams
        scheduler.abort_streams = AsyncMock(side_effect=failure("preparation failed"))
        try:
            with pytest.raises(failure, match="preparation failed"):
                await mutate(pool, method, strategy)
            assert pool.sleeping
            assert scheduler.paused
            getattr(handle, method).remote.assert_not_awaited()
            handle.pause_generation.remote.assert_not_awaited()
        finally:
            scheduler.abort_streams = original_abort
            await scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("method,strategy", [
    (method, strategy) for method, strategy in MUTATIONS if strategy != "hotswap"
])
def test_cancellation_after_engine_mutation_starts_does_not_restore_scheduling(method, strategy):
    async def scenario():
        pool, handle = make_pool()
        scheduler = pool._scheduler
        entered = asyncio.Event()
        release = asyncio.Event()

        async def engine_mutation(*args, **kwargs):
            entered.set()
            await release.wait()

        getattr(handle, method).remote.side_effect = engine_mutation
        mutation = asyncio.create_task(mutate(pool, method, strategy))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            mutation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await mutation
            if strategy == "skip":
                assert not scheduler.is_worker_available(0)
            else:
                assert scheduler._paused
            assert not pool._stream_admission_blocked
        finally:
            release.set()
            await asyncio.gather(mutation, return_exceptions=True)
            await scheduler.shutdown()

    asyncio.run(scenario())


def test_completed_but_undelivered_abort_reports_already_terminal():
    async def scenario():
        worker = local_worker()
        pool, handle = make_pool()
        handle.abort_stream.remote = AsyncMock(side_effect=worker.abort_stream)
        scheduler = pool._scheduler
        stream = scheduler.stream_generate("public", "prompt", {"max_tokens": 1})
        stream.worker = scheduler._workers[0]
        stream.worker.active_requests = stream.worker.streaming_requests = 1
        worker.start_stream(stream.attempt_id, "prompt", {"max_tokens": 1}, 20, asdict(StreamLimits()))
        events = worker.stream_events(stream.attempt_id)
        try:
            while True:
                batch = await anext(events)
                if batch[-1]["type"] == "completed":
                    break
                worker.acknowledge_stream(stream.attempt_id, batch[-1]["sequence"])
            assert "public" in scheduler._streams
            assert stream.attempt_id not in worker._engine_streams
            assert (await scheduler.abort("public"))["status"] == "already_terminal"
            assert (await scheduler.abort("unknown"))["status"] == "not_found"
        finally:
            await events.aclose()
            await scheduler.shutdown()

    asyncio.run(scenario())


class _OneEvent:
    """A worker stream that delivers one batch holding one event."""

    def __init__(self, event):
        self.event = event

    async def __anext__(self):
        async def ref():
            return [self.event]
        return ref()


def _stream_with_terminal_error(scheduler, request_id):
    stream = scheduler.stream_generate(request_id, "prompt")
    stream.worker = scheduler._workers[0]
    stream.worker.active_requests = stream.worker.streaming_requests = 1
    stream.remote_stream = _OneEvent({
        "type": "terminal_error", "code": "context_length_exceeded",
        "context_limit_source": "prompt", "sequence": 0, "version": 1,
    })
    return stream


def test_unconfirmed_cleanup_overrides_terminal_error_and_survives_retirement(monkeypatch):
    async def scenario():
        monkeypatch.setattr("ray.cancel", MagicMock())
        pool, handle = make_pool()
        handle.abort_stream.remote.return_value = {"status": "cleanup_unconfirmed"}
        scheduler = pool._scheduler
        stream = _stream_with_terminal_error(scheduler, "ctx")
        try:
            event = await anext(stream)
            assert event["type"] == "terminal_error"
            assert event["code"] == "cleanup_unconfirmed"
            assert "context_limit_source" not in event
            assert "ctx" not in scheduler._streams
            # The retired record must not turn "unconfirmed" into "already_terminal".
            for _ in range(2):
                assert (await scheduler.abort("ctx"))["status"] == "cleanup_unconfirmed"
                assert (await stream.abort())["status"] == "cleanup_unconfirmed"
            scheduler.mark_worker_available(0)
            assert not scheduler.is_worker_available(0)
        finally:
            await scheduler.shutdown()

    asyncio.run(scenario())


def test_confirmed_cleanup_keeps_terminal_error(monkeypatch):
    async def scenario():
        monkeypatch.setattr("ray.cancel", MagicMock())
        pool, _ = make_pool()
        scheduler = pool._scheduler
        stream = _stream_with_terminal_error(scheduler, "ctx")
        try:
            event = await anext(stream)
            assert event["code"] == "context_length_exceeded"
            assert event["context_limit_source"] == "prompt"
            assert (await scheduler.abort("ctx"))["status"] == "already_terminal"
            assert (await stream.abort())["status"] == "already_terminal"
        finally:
            await scheduler.shutdown()

    asyncio.run(scenario())


def test_unconfirmed_retirement_is_pruned_with_its_record():
    async def scenario():
        pool, _ = make_pool()
        scheduler = pool._scheduler
        scheduler._stream_retired.add("old", cleanup_unconfirmed=True)
        try:
            assert (await scheduler.abort("old"))["status"] == "cleanup_unconfirmed"
            scheduler._stream_retired._ended["old"] = (time.monotonic() - 3601, True)
            assert (await scheduler.abort("old"))["status"] == "not_found"
            assert "old" not in scheduler._stream_retired
        finally:
            await scheduler.shutdown()

    asyncio.run(scenario())


def test_unconfirmed_cleanup_drops_a_chat_error_param(monkeypatch):
    # param belongs to chat input errors; cleanup_unconfirmed must not carry one.
    from arctic_platform.inference.server.chat import ChatPrompt

    async def scenario():
        monkeypatch.setattr("ray.cancel", MagicMock())
        pool, handle = make_pool()
        handle.abort_stream.remote.return_value = {"status": "cleanup_unconfirmed"}
        scheduler = pool._scheduler
        stream = scheduler.stream_generate("chat", ChatPrompt([{"role": "user", "content": "hi"}]))
        stream.worker = scheduler._workers[0]
        stream.worker.active_requests = stream.worker.streaming_requests = 1
        stream.remote_stream = _OneEvent({
            "type": "terminal_error", "code": "invalid_message_content",
            "param": "messages[0]", "sequence": 0, "version": 1,
        })
        try:
            event = await anext(stream)
            assert event["code"] == "cleanup_unconfirmed"
            assert "param" not in event
        finally:
            await scheduler.shutdown()

    asyncio.run(scenario())


def test_staged_wake_restores_kv_cache_on_the_second_call():
    """Colocated sync wakes weights, then the KV cache. The first call must not look like a full wake."""

    async def scenario():
        pool, handle = make_pool()
        await pool.sleep()
        assert pool.sleeping
        assert pool._scheduler.paused

        weights = await pool.wake_up(tags=["weights"])
        assert weights["status"] == "weights_ready"
        assert pool.sleeping
        assert pool._scheduler.paused
        handle.wake_up.remote.assert_awaited_with(tags=["weights"])

        kv = await pool.wake_up(tags=["kv_cache"])
        assert kv["status"] == "ready"
        assert not pool.sleeping
        assert not pool._scheduler.paused
        handle.wake_up.remote.assert_awaited_with(tags=["kv_cache"])
        await pool._scheduler.shutdown()

    asyncio.run(scenario())


def test_worker_staged_wake_calls_the_engine_twice():
    async def scenario():
        worker = _staged_worker()

        weights = await worker.wake_up(tags=["weights"])
        assert weights["status"] == "weights_ready"
        assert worker.state == WorkerLifecycleState.WEIGHTS_READY
        worker.llm.collective_rpc.assert_awaited_with(
            "wake_up", kwargs={"tags": ["weights"]},
        )

        kv = await worker.wake_up(tags=["kv_cache"])
        assert kv["status"] == "ready"
        assert worker.state == WorkerLifecycleState.READY
        worker.llm.collective_rpc.assert_awaited_with(
            "wake_up", kwargs={"tags": ["kv_cache"]},
        )

    asyncio.run(scenario())


def _staged_worker(state=WorkerLifecycleState.SLEEPING):
    worker_cls = InferenceWorker
    worker = worker_cls.__new__(worker_cls)
    worker.state = state
    worker.llm = SimpleNamespace(collective_rpc=AsyncMock())
    return worker


@pytest.mark.parametrize("tags", [None, ["weights", "kv_cache"]])
def test_full_wake_from_sleeping_reaches_ready_in_one_call(tags):
    async def scenario():
        worker = _staged_worker()
        assert (await worker.wake_up(tags=tags))["status"] == "ready"
        assert worker.state == WorkerLifecycleState.READY
        expected = {} if tags is None else {"tags": tags}
        worker.llm.collective_rpc.assert_awaited_once_with("wake_up", kwargs=expected)

    asyncio.run(scenario())


def test_untagged_wake_from_weights_ready_restores_only_the_kv_cache():
    # The weights are already mapped; re-remapping them is not what this wake owes the caller.
    async def scenario():
        worker = _staged_worker(WorkerLifecycleState.WEIGHTS_READY)
        assert (await worker.wake_up())["status"] == "ready"
        assert worker.state == WorkerLifecycleState.READY
        worker.llm.collective_rpc.assert_awaited_once_with("wake_up", kwargs={"tags": ["kv_cache"]})

    asyncio.run(scenario())


def test_repeated_weights_wake_is_a_no_op():
    async def scenario():
        worker = _staged_worker(WorkerLifecycleState.WEIGHTS_READY)
        assert (await worker.wake_up(tags=["weights"]))["status"] == "already_weights_ready"
        assert worker.state == WorkerLifecycleState.WEIGHTS_READY
        worker.llm.collective_rpc.assert_not_awaited()

    asyncio.run(scenario())


def test_kv_only_wake_from_sleeping_refuses():
    # Mapping a KV cache for weights that are still unmapped is the original crash.
    async def scenario():
        worker = _staged_worker()
        with pytest.raises(RuntimeError, match="wake weights first"):
            await worker.wake_up(tags=["kv_cache"])
        assert worker.state == WorkerLifecycleState.SLEEPING
        worker.llm.collective_rpc.assert_not_awaited()

    asyncio.run(scenario())


def test_worker_sleeps_from_weights_ready():
    async def scenario():
        worker = _staged_worker(WorkerLifecycleState.WEIGHTS_READY)
        worker._engine_streams = {}
        worker._stream_cleanup_failed = False
        assert (await worker.sleep(level=1))["status"] == "sleeping"
        assert worker.state == WorkerLifecycleState.SLEEPING
        worker.llm.collective_rpc.assert_awaited_with("sleep", kwargs={"level": 1})

    asyncio.run(scenario())


def test_pool_wake_raises_when_a_worker_fails():
    """A swallowed weights-stage failure sends the weight load at an unmapped worker."""

    async def scenario():
        pool, handle = make_pool()
        healthy = MagicMock()
        healthy.wake_up.remote = AsyncMock(return_value={"status": "weights_ready"})
        healthy.sleep.remote = AsyncMock(return_value={"status": "sleeping"})
        pool._workers.append(healthy)
        pool._scheduler.add_worker(healthy)
        await pool.sleep()
        handle.wake_up.remote.side_effect = RuntimeError("cumem remap failed")

        with pytest.raises(RuntimeError, match="cumem remap failed"):
            await pool.wake_up(tags=["weights"])
        assert pool.sleeping
        assert pool._scheduler.paused
        await pool._scheduler.shutdown()

    asyncio.run(scenario())


def test_pool_sleeps_a_half_woken_pool():
    """The weight load failed between the two wakes: the workers still hold mapped weights."""

    async def scenario():
        pool, handle = make_pool()
        await pool.sleep()
        await pool.wake_up(tags=["weights"])
        handle.sleep.remote.reset_mock()

        assert (await pool.sleep())["status"] == "sleeping"
        handle.sleep.remote.assert_awaited_once_with(level=1)
        assert pool.sleeping
        # A plain already-sleeping pool has nothing to free and must stay a no-op.
        handle.sleep.remote.reset_mock()
        assert (await pool.sleep())["status"] == "already_sleeping"
        handle.sleep.remote.assert_not_awaited()
        await pool._scheduler.shutdown()

    asyncio.run(scenario())


def test_pool_refuses_a_media_stream_before_any_worker():
    async def scenario():
        pool, handle = make_pool()
        prompt = {"prompt_token_ids": [1, 2, 3], "multi_modal_data": {"image": b"\x89PNG\r\n\x1a\n"}}
        try:
            with pytest.raises(ValueError, match="media prompts go through generate"):
                pool.stream_generate("media", prompt, {"max_tokens": 1})
            assert pool._scheduler._streams == {}
            handle.start_stream.remote.assert_not_called()
        finally:
            await pool._scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("method", WEIGHT_METHODS)
@pytest.mark.parametrize("strategy, mode", [("drain", "wait"), ("skip", "abort"), ("hotswap", None)])
def test_drain_and_skip_pause_the_engines_around_the_sync(method, strategy, mode):
    """Calls sent straight to a worker skip the scheduler; only the engine can hold them off."""

    async def scenario():
        pool, handle = make_pool()
        try:
            await mutate(pool, method, strategy)
            engine_calls = [
                (name, kwargs.get("mode")) for name, _, kwargs in handle.mock_calls
                if name in ("pause_generation.remote", f"{method}.remote", "resume_generation.remote")
            ]
            sync = (f"{method}.remote", None)
            if mode is None:
                assert engine_calls == [sync]
            else:
                assert engine_calls == [("pause_generation.remote", mode), sync, ("resume_generation.remote", None)]
            assert not pool._scheduler.paused
            assert pool._scheduler.is_worker_available(0)
        finally:
            await pool._scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("strategy", ["drain", "skip"])
def test_a_spec_sync_missing_a_replica_fails_before_pausing_anything(strategy):
    async def scenario():
        pool, handle = make_pool(replicas=2)
        groups = [{"group_id": 0, "master_addr": "127.0.0.1", "master_port": 12345, "replica_ids": [0]}]
        try:
            with pytest.raises(RuntimeError, match="Replica 1 not assigned"):
                await pool.sync_spec_weights(groups=groups, strategy=strategy)
            handle.pause_generation.remote.assert_not_called()
            assert not pool._scheduler.paused
            assert pool._scheduler.is_worker_available(1)
        finally:
            await pool._scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("strategy", ["drain", "skip"])
def test_a_failed_engine_resume_still_restores_scheduling(strategy):
    async def scenario():
        pool, handle = make_pool()
        handle.resume_generation.remote.side_effect = RuntimeError("engine stuck")
        try:
            with pytest.raises(RuntimeError, match="Failed to resume inference workers"):
                await mutate(pool, "sync_weights", strategy)
            assert not pool._scheduler.paused
            assert pool._scheduler.is_worker_available(0)
        finally:
            await pool._scheduler.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("drain", [True, False])
def test_only_a_drained_prefix_reset_preempts_running_requests(drain):
    async def scenario():
        pool, handle = make_pool()
        handle.reset_prefix_cache.remote = AsyncMock(return_value={"status": "ok", "reset_ok": True})
        worker = local_worker()
        worker.llm.reset_prefix_cache = AsyncMock(return_value=True)
        try:
            assert (await pool.reset_prefix_cache(drain=drain, timeout_s=1.0))["reset_ok"]
            handle.reset_prefix_cache.remote.assert_awaited_once_with(1.0, 0.1, reset_running_requests=drain)
            assert (await worker.reset_prefix_cache(reset_running_requests=drain))["reset_ok"]
            worker.llm.reset_prefix_cache.assert_awaited_once_with(reset_running_requests=drain)
        finally:
            await pool._scheduler.shutdown()

    asyncio.run(scenario())


def _watch_abort_streams(pool, fail_on=None):
    """Record which replicas are schedulable each time scale_down aborts a replica's streams."""
    scheduler = pool._scheduler
    original = scheduler.abort_streams
    seen = []

    async def abort_streams(worker_idx=None):
        seen.append((worker_idx, [scheduler.is_worker_available(i) for i in range(len(pool._workers))]))
        if fail_on is not None and worker_idx == fail_on:
            raise RuntimeError("Streaming cleanup unconfirmed")
        return await original(worker_idx=worker_idx)

    scheduler.abort_streams = abort_streams
    return seen


def test_scale_down_takes_every_removed_replica_out_of_scheduling_first(monkeypatch):
    """A caller refetching the schedulable replicas after one is killed must not get another that is going."""

    async def scenario():
        monkeypatch.setattr("ray.kill", MagicMock())
        pool, _ = make_pool(replicas=4)
        seen = _watch_abort_streams(pool)
        try:
            await pool.scale_down(1)
            assert seen[0] == (3, [True, False, False, False])
            assert pool.num_replicas == 1
            assert pool._scheduler.is_worker_available(0)
        finally:
            await pool._scheduler.shutdown()

    asyncio.run(scenario())


def test_a_failed_scale_down_puts_back_the_replicas_it_never_reached(monkeypatch):
    async def scenario():
        monkeypatch.setattr("ray.kill", MagicMock())
        pool, _ = make_pool(replicas=4)
        # Out of scheduling before the scale-down, so it must stay out.
        pool._scheduler.mark_worker_unavailable(1)
        _watch_abort_streams(pool, fail_on=2)
        try:
            with pytest.raises(RuntimeError, match="Streaming cleanup unconfirmed"):
                await pool.scale_down(0)
            # Replicas 3 and 2 are gone (2 is removed even though its cleanup failed).
            assert pool.num_replicas == 2
            assert pool._scheduler.is_worker_available(0)
            assert not pool._scheduler.is_worker_available(1)
        finally:
            await pool._scheduler.shutdown()

    asyncio.run(scenario())
