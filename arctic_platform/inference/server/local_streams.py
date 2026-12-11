"""Chat and prepared-generation streams on an engine built in this process."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from uuid import uuid4

from arctic_platform.inference.server.streaming import (
    MAX_WORKER_STREAMS,
    EngineEvents,
    StreamError,
    StreamingWorkerMixin,
    StreamLimits,
    bounded_cleanup,
    stream_error,
    validate_request,
)


class LocalStreams:
    """``stream_generate`` and ``abort`` for an engine from ``build_engine``, without Ray.

    The sampling zone's workers run each generation as ``EngineEvents`` and a
    ``ClientStream`` reads it over Ray. A server holding its one engine in this
    process runs the same ``EngineEvents`` here and reads them with the same
    version-one event contract, so a reader written for ``ReplicaPool.stream_generate``
    works unchanged.
    """

    # The worker's own helpers, which read only the attributes set in __init__.
    _chat_engine = StreamingWorkerMixin._chat_engine
    _stream_sampling_params = StreamingWorkerMixin._stream_sampling_params
    get_chat_support = StreamingWorkerMixin.get_chat_support

    def __init__(self, built):
        self.llm = built.llm
        self._chat_model = built.chat_model
        self._chat_only_reasoner = built.chat_only_reasoner
        self._checkpoint_lora = built.checkpoint_lora
        self._streams = {}
        # Ended streams by request ID -> (when, whether cleanup went unconfirmed), as
        # the scheduler keeps them, so an abort after the end still answers.
        self._retired = OrderedDict()
        # Set when an engine request may still run after its stream ended; no
        # stream starts after that, as on a worker whose cleanup failed.
        self._stream_cleanup_failed = False
        self.engine_dead = False

    def _active_lora_request(self):
        if self._checkpoint_lora is None:
            return None
        from arctic_platform.inference.server.engine_builder import resident_lora_request

        lora = self._checkpoint_lora
        return resident_lora_request(lora.int_id, lora.name, lora.is_3d)

    def stream_generate(self, request_id, prompt, sampling_params=None, *, limits=None):
        """As ``ReplicaPool.stream_generate``: read the stream, then close it."""
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 128:
            raise ValueError("request_id must contain 1..128 characters")
        self._prune_retired()
        if request_id in self._streams or request_id in self._retired:
            raise ValueError("Duplicate or recently retired request_id")
        prompt, params = validate_request(prompt, sampling_params)
        limits = limits or StreamLimits()
        if not isinstance(limits, StreamLimits):
            raise TypeError("limits must be StreamLimits")
        stream = LocalStream(self, request_id, prompt, params, limits)
        self._streams[request_id] = stream
        return stream

    async def abort(self, request_id):
        """As ``ReplicaPool.abort``: end one stream and say whether its engine request stopped."""
        self._prune_retired()
        stream = self._streams.get(request_id)
        if stream is not None:
            return await stream.abort()
        if request_id in self._retired:
            _, unconfirmed = self._retired[request_id]
            return {"status": "cleanup_unconfirmed" if unconfirmed else "already_terminal"}
        return {"status": "not_found"}

    async def abort_all(self):
        streams = list(self._streams.values())
        results = await asyncio.gather(
            *(stream.abort("worker_lifecycle_change") for stream in streams),
            return_exceptions=True,
        )
        if any(
            isinstance(result, BaseException) or result["status"] == "cleanup_unconfirmed"
            for result in results
        ):
            raise RuntimeError("Streaming engine cleanup unconfirmed")

    def _retire(self, stream):
        self._streams.pop(stream.request_id, None)
        self._retired[stream.request_id] = (time.monotonic(), stream.cleanup_unconfirmed)
        self._retired.move_to_end(stream.request_id)
        self._prune_retired()

    def _prune_retired(self):
        # The scheduler's bounds: an hour, or 100,000 entries.
        cutoff = time.monotonic() - 3600
        while self._retired:
            retired_at, _ = next(iter(self._retired.values()))
            if retired_at > cutoff and len(self._retired) <= 100000:
                break
            self._retired.popitem(last=False)


class LocalStream:
    """One stream on ``LocalStreams``, read as a ``ClientStream`` is.

    The generation starts on the first read. Events carry ``version``,
    ``sequence`` and ``request_id``; a failed generation ends with a
    ``terminal_error`` event. The deadline (``limits.timeout_s``), a reader that
    stops reading for ``limits.stall_timeout_s``, a reader's ``StreamError`` and
    closing end the stream and abort its engine request.
    """

    def __init__(self, host, request_id, prompt, params, limits):
        self.host = host
        self.request_id = request_id
        self.prompt = prompt
        self.params = params
        self.limits = limits
        self.attempt_id = uuid4().hex
        self.expires_at = time.monotonic() + limits.timeout_s
        self.last_read = time.monotonic()
        self.events = None
        self.read_task = None
        self.sequence = 0
        self.reading = False
        self.closed = False
        self.error = None
        self.error_delivered = False
        self.cleanup = None
        self.cleanup_unconfirmed = False
        self.watchdog = asyncio.create_task(self.watch())

    def __aiter__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    async def watch(self):
        try:
            while not self.closed:
                if time.monotonic() >= self.expires_at:
                    await self.abort("deadline_exceeded")
                    return
                if (
                    not self.reading
                    and time.monotonic() - self.last_read >= self.limits.stall_timeout_s
                ):
                    await self.abort("consumer_stalled")
                    return
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass

    async def __anext__(self):
        if self.reading:
            raise RuntimeError("Concurrent stream reads are not supported")
        if self.error_delivered:
            raise StopAsyncIteration
        if self.error:
            raise StreamError(self.error)
        if self.closed:
            raise StopAsyncIteration
        self.reading = True
        self.last_read = time.monotonic()
        try:
            return await asyncio.wait_for(
                self._read(), max(0.001, self.expires_at - time.monotonic())
            )
        except asyncio.TimeoutError:
            await self.abort("deadline_exceeded")
            raise StreamError("deadline_exceeded") from None
        except BaseException as exc:
            if not isinstance(exc, StopAsyncIteration):
                await self.abort(
                    exc.code if isinstance(exc, StreamError) else "stream_interrupted"
                )
            raise
        finally:
            self.reading = False
            self.last_read = time.monotonic()

    async def read_buffered(self, limit):
        """Nothing is ever buffered here: each read takes the engine's next event."""
        return []

    async def _read(self):
        if self.events is None:
            self._start()
        # A task of its own, so abort() can stop the generation while a read waits on it.
        task = self.read_task = asyncio.ensure_future(self.events.__anext__())
        try:
            event = await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled() and self.error is not None and not asyncio.current_task().cancelling():
                raise StreamError(self.error) from None
            raise
        except StopAsyncIteration:
            raise StreamError("incomplete_stream") from None
        except Exception as exc:
            error = stream_error(exc)
            event = {"type": "terminal_error", "code": error.code}
            if error.context_limit_source is not None:
                event["context_limit_source"] = error.context_limit_source
            if error.param is not None:
                event["param"] = error.param
        finally:
            # A read cancelled while the engine runs leaves the task for abort() to stop.
            if self.read_task is task and task.done():
                self.read_task = None
        return await self._accept(event)

    def _start(self):
        if self.host.engine_dead or self.host._stream_cleanup_failed:
            raise StreamError("engine_error")
        running = sum(stream.events is not None for stream in self.host._streams.values())
        if running >= MAX_WORKER_STREAMS:
            raise StreamError("stream_capacity_exceeded")
        self.events = EngineEvents(
            self.host, self.attempt_id, self.prompt, self.params, self.limits.cleanup_timeout_s
        )

    async def _accept(self, event):
        event = {**event, "version": 1, "sequence": self.sequence, "request_id": self.request_id}
        self.sequence += 1
        kind = event["type"]
        if kind == "terminal_error":
            if event["code"] == "engine_dead":
                self.host.engine_dead = True
                event["code"] = "engine_error"
            result = await self.abort(event["code"])
            self.error_delivered = True
            if result["status"] == "cleanup_unconfirmed":
                # The engine may still be running this request, so the caller
                # must not treat it as a clean request error.
                event = {
                    key: value for key, value in event.items()
                    if key not in ("context_limit_source", "param")
                }
                event["code"] = "cleanup_unconfirmed"
        elif kind == "completed":
            if not await self.events.aclose():
                self.cleanup_unconfirmed = True
                self.host._stream_cleanup_failed = True
            self._finish()
        return event

    async def abort(self, code="cancelled"):
        if self.closed:
            return {"status": "cleanup_unconfirmed" if self.cleanup_unconfirmed else "already_terminal"}
        if self.cleanup is None:
            self.error = code
            self.cleanup = asyncio.create_task(self._abort())
        return await asyncio.shield(self.cleanup)

    async def _abort(self):
        status = "not_started"
        if self.events is not None:
            status = "aborted"
            confirmed = True
            task = self.read_task
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=self.limits.cleanup_timeout_s)
            if task is not None and not task.done():
                confirmed = False
            else:
                confirmed = await self.events.aclose()
            try:
                await bounded_cleanup(
                    self.host.llm.abort(self.attempt_id), self.limits.cleanup_timeout_s
                )
            except BaseException:
                confirmed = False
            if not confirmed:
                self.host._stream_cleanup_failed = True
                status = "cleanup_unconfirmed"
        self.cleanup_unconfirmed = status == "cleanup_unconfirmed"
        self._finish()
        return {"status": status}

    def _finish(self):
        if self.closed:
            return
        self.closed = True
        self.host._retire(self)
        if asyncio.current_task() is not self.watchdog:
            self.watchdog.cancel()

    async def aclose(self):
        await self.abort()
