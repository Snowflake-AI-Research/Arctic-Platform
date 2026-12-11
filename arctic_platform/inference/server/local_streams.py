"""Chat and prepared-generation streams on an engine built in this process."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from uuid import uuid4

from arctic_platform.inference.server.streaming import (
    MAX_RETIRED_STREAMS,
    MAX_WORKER_STREAMS,
    RETIRED_STREAM_TTL_S,
    EngineEvents,
    StreamError,
    EngineHost,
    StreamReader,
    StreamLimits,
    bounded_cleanup,
    event_size,
    stream_error,
    validate_request,
)

logger = logging.getLogger(__name__)


class LocalStreams(EngineHost):
    """``stream_generate`` and ``abort`` for an engine from ``build_engine``, without Ray.

    The sampling zone's workers run each generation as ``EngineEvents`` and a
    ``ClientStream`` reads it over Ray. A server holding its one engine in this
    process runs the same ``EngineEvents`` here, and its streams follow
    ``ClientStream``'s reader contract: the same version-one events, terminal
    errors, deadline and stall cut-offs, and abort statuses. The methods take
    ``ReplicaPool``'s arguments without ``model_id``, ``routing_key`` and
    ``strict``, which one engine has no use for.

    Unlike a worker it has no pause, sleep or weight-sync lifecycle, so it
    keeps no lifecycle gate. Once an engine request's cleanup goes unconfirmed,
    or the engine dies, every later stream is refused, as on a worker the pool
    has quarantined; ``streaming_status()`` reports it so the server can leave
    service.
    """

    def __init__(self, built):
        self.llm = built.llm
        self._chat_model = built.chat_model
        self._chat_only_reasoner = built.chat_only_reasoner
        self._checkpoint_lora = built.checkpoint_lora
        self._streams = {}
        # Ended streams by request ID -> (when, whether cleanup went unconfirmed), as
        # the scheduler keeps them, so an abort after the end still answers.
        self._retired = OrderedDict()
        self._stream_cleanup_failed = False
        self.engine_dead = False

    def _active_lora_request(self):
        if self._checkpoint_lora is None:
            return None
        from arctic_platform.inference.server.engine_builder import resident_lora_request

        lora = self._checkpoint_lora
        return resident_lora_request(lora.int_id, lora.name, lora.is_3d)

    def streaming_status(self):
        """Not the worker's shape (it has no buffer): sessions, and the two states that refuse every stream."""
        return {
            "active_sessions": len(self._streams),
            "cleanup_failed": self._stream_cleanup_failed,
            "engine_dead": self.engine_dead,
        }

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
        if self._stream_cleanup_failed or any(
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
        cutoff = time.monotonic() - RETIRED_STREAM_TTL_S
        while self._retired:
            retired_at, _ = next(iter(self._retired.values()))
            if retired_at > cutoff and len(self._retired) <= MAX_RETIRED_STREAMS:
                break
            self._retired.popitem(last=False)


class LocalStream(StreamReader):
    """One stream on ``LocalStreams``, read as a ``ClientStream`` is.

    The generation starts on the first read. Events carry ``version``,
    ``sequence`` and ``request_id``; a failed generation ends with a
    ``terminal_error`` event. The deadline (``limits.timeout_s``), a reader that
    stops reading for ``limits.stall_timeout_s``, an event over
    ``limits.max_event_bytes``, a reader's ``StreamError`` and closing end the
    stream and abort its engine request. Nothing is buffered between reads:
    vLLM holds the request's unread output and merges it into one event, so the
    buffer limits don't apply, and a backlog over ``max_event_bytes`` ends the
    stream where a worker's buffer would have split it across events.

    The deadline, stall and abort-once handling is ``StreamReader``'s, shared
    with ``ClientStream``; reading, stopping the engine request and finishing are
    this engine's.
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
        # Resolved by abort() when it gives up on a generation that won't stop.
        self.abandoned = asyncio.get_running_loop().create_future()
        self.watchdog = asyncio.create_task(self.watch())

    async def read_buffered(self, limit):
        """Nothing is ever buffered here: each read takes the engine's next event."""
        return []

    async def read_event(self):
        if self.events is None:
            self._start()
        # A task of its own, so abort() can stop the generation while a read waits on it. The
        # read also ends when abort() gives up on a generation that won't stop (abandoned).
        task = self.read_task = asyncio.ensure_future(self.events.__anext__())
        try:
            # Like shield(): cancelling the reader leaves the task for abort() to stop.
            await asyncio.wait({task, self.abandoned}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if self.read_task is task and task.done():
                self.read_task = None
        if not task.done():
            raise StreamError(self.error or "cleanup_unconfirmed")
        try:
            event = task.result()
        except asyncio.CancelledError:
            # Cancelled by abort(), which set the error.
            raise StreamError(self.error or "cancelled") from None
        except StopAsyncIteration:
            raise StreamError("incomplete_stream") from None
        except Exception as exc:
            error = stream_error(exc)
            event = {"type": "terminal_error", "code": error.code}
            if error.context_limit_source is not None:
                event["context_limit_source"] = error.context_limit_source
            if error.param is not None:
                event["param"] = error.param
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
        # As ClientStream: an abort that landed while this event was read wins.
        if self.error:
            raise StreamError(self.error)
        if event_size(event) > self.limits.max_event_bytes:
            raise StreamError("event_too_large")
        event = {**event, "version": 1, "sequence": self.sequence, "request_id": self.request_id}
        self.sequence += 1
        kind = event["type"]
        if kind == "terminal_error":
            if event["code"] == "engine_dead":
                self.host.engine_dead = True
                logger.error("The engine died; streams on it are refused from now on")
                event["code"] = "engine_error"
            event = await self._end_with(event)
        elif kind == "completed":
            # The generation closed the engine's output before sending completed.
            await self.events.aclose()
            await self.finish()
        return event

    async def _abort(self):
        # As ClientStream, a stream aborted before any engine request reports aborted.
        status = "aborted"
        if self.events is not None:
            confirmed = True
            task = self.read_task
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=self.limits.cleanup_timeout_s)
            if task is not None and not task.done():
                # The generation won't stop: release the reader waiting on it.
                confirmed = False
                if not self.abandoned.done():
                    self.abandoned.set_result(None)
            else:
                confirmed = await self.events.aclose()
            try:
                await bounded_cleanup(
                    self.host.llm.abort(self.attempt_id), self.limits.cleanup_timeout_s
                )
            except BaseException:
                confirmed = False
            # As a worker's stream: once any cleanup failed (this generation's
            # own final close included), no abort on the engine is confirmed.
            if not confirmed or self.host._stream_cleanup_failed:
                self._unconfirmed()
            status = "cleanup_unconfirmed" if self.cleanup_unconfirmed else "aborted"
        await self.finish()
        return {"status": status}

    def _unconfirmed(self):
        self.cleanup_unconfirmed = True
        self.host._stream_cleanup_failed = True
        logger.error(
            "Engine request %s may still be running after its stream ended; "
            "streams on this engine are refused from now on",
            self.attempt_id,
        )

    async def finish(self):
        if self.closed:
            return
        self.closed = True
        self.host._retire(self)
        if asyncio.current_task() is not self.watchdog:
            self.watchdog.cancel()
