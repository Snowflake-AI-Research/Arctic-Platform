from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import random
import time
from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Hashable, Iterable

import torch
import ray
from arctic_platform.inference.server.chat import ChatPrompt
from arctic_platform.inference.server.streaming import ClientStream, MAX_WORKER_STREAMS, StreamLimits, validate_request
from arctic_platform.inference.server.token_prompts import check_token_tensor, is_token_tensor

from arctic_platform.inference.server.metrics import RequestRecord, _BoundedDeque

logger = logging.getLogger("arctic_platform.inference.server")

_LOG_AFFINITY = os.environ.get("ARCTIC_LOG_AFFINITY", "") == "1"
_MAX_KEYS = 500_000
# Token ids kept across all conversations (int32, 256 MiB); the least recently used conversation goes first.
_MAX_CONVERSATION_TOKENS = 1 << 26
# Requests a worker may hold, as a multiple of capacity, before the rest wait here for whichever worker frees first.
_BACKLOG = 2
# Ray max_concurrency of each worker actor. Every call it serves takes a slot, generate or control alike.
WORKER_MAX_CONCURRENCY = 4096
# Slots the generate backlog leaves free for streams and control calls such as health checks and weight sync.
_CONTROL_SLOTS = 4 * MAX_WORKER_STREAMS
# Seconds a sticky key still counts against its worker after its last request ends, to span a tool call between turns.
_KEY_IDLE_S = 120


@dataclass
class _Request:
    id: int
    prompt: Any  # str, list[int], 1-D integer tensor, or ChatPrompt
    sampling_params: dict[str, Any]
    future: asyncio.Future
    # Affinity key: the routing key, else the prompt's hash under prefix routing.
    key: Hashable | None = None
    # Never spills from its key's worker: set by a routing key or strict.
    sticky: bool = False
    # Routing key under which the completed turn (prompt + sampled ids) is kept, for ``conversation``.
    conversation_key: str | None = None
    worker_idx: int | None = None
    created_at: float = field(default_factory=time.time)
    rerouted: bool = False


@dataclass
class WorkerState:
    handle: ray.actor.ActorHandle
    active_requests: int = 0
    available: bool = True
    streaming_requests: int = 0
    quarantined: bool = False
    death: type[Exception] | None = None
    # Futures of the generate calls running on this worker.
    inflight: set = field(default_factory=set)
    # Sticky requests waiting for this worker to free up.
    waiting: deque = field(default_factory=deque)
    # Requests in flight here per sticky key, and when each other key's last request here ended, oldest first.
    busy_keys: Counter = field(default_factory=Counter)
    idle_keys: OrderedDict = field(default_factory=OrderedDict)

    @property
    def schedulable(self) -> bool:
        return self.available and not self.quarantined

    def record_death(self, error: BaseException) -> bool:
        """Quarantine this worker if ``error`` shows that its actor or engine died."""
        from vllm.v1.engine.exceptions import EngineDeadError

        death = next((cls for cls in (EngineDeadError, ray.exceptions.ActorDiedError) if isinstance(error, cls)), None)
        if death is not None:
            self.quarantine(death)
        return death is not None

    def quarantine(self, death: type[Exception] | None = None) -> None:
        self.death = self.death or death
        self.quarantined = True
        self.available = False

    def live_keys(self) -> int:
        """Sticky keys with a request here, or whose last one here ended under ``_KEY_IDLE_S`` seconds ago."""
        cutoff = time.monotonic() - _KEY_IDLE_S
        while self.idle_keys and next(iter(self.idle_keys.values())) <= cutoff:
            self.idle_keys.popitem(last=False)
        return len(self.busy_keys) + len(self.idle_keys)

    def hold_key(self, req: _Request) -> None:
        """Count ``req``'s sticky key against this worker while ``req`` runs here."""
        if req.sticky:
            self.idle_keys.pop(req.key, None)
            self.busy_keys[req.key] += 1

    def release_key(self, req: _Request) -> None:
        """Stop counting ``req``'s sticky key as busy here; it stays live until ``_KEY_IDLE_S`` passes."""
        if req.sticky:
            self.busy_keys[req.key] -= 1
            if not self.busy_keys[req.key]:
                del self.busy_keys[req.key]
                self.idle_keys[req.key] = time.monotonic()


def _compute_prefix_hash(prompt: Any) -> int:
    """Hash the full prompt for affinity routing.

    A tensor prompt hashes its int32 bytes, so the same tokens route the same
    way whatever integer dtype they arrive in. It hashes differently from the
    same tokens sent as a list.
    """
    if isinstance(prompt, ChatPrompt):
        # Already validated as plain JSON.
        return hash(json.dumps(asdict(prompt), sort_keys=True))
    if isinstance(prompt, str):
        return hash(prompt)
    if is_token_tensor(prompt):
        import torch

        return hash(prompt.to(torch.int32).contiguous().numpy().tobytes())
    return hash(tuple(prompt))


class ConversationNotFound(LookupError):
    """No conversation is kept for the routing key (never started, or evicted): send the full prompt."""


class Scheduler:
    """Routes each request to a worker, letting each engine queue a backlog of its own.

    A request with no key goes to the less loaded of two random workers. A
    keyed one goes to the worker its key was first given, chosen that way then,
    except that a sticky key is first given the worker holding the fewest live
    sticky keys; a prefix-hash key spills while its worker holds ``capacity``
    requests and another has room, and a sticky one never spills. A worker
    takes up to ``_BACKLOG * capacity`` generate requests, never fewer than
    ``capacity``, and short of the worker actor's Ray slots by
    ``_CONTROL_SLOTS``. Past that, or while paused, requests wait here in order
    and go to the first worker that frees up; a sticky one waits on its own
    worker's queue.
    """

    def __init__(
        self,
        workers: list[ray.actor.ActorHandle],
        capacity: int,
        prefix_routing: bool = False,
        max_request_records: int = 100_000,
    ) -> None:
        if not workers:
            raise ValueError("Scheduler requires at least one worker")

        self._workers = [WorkerState(handle=w) for w in workers]
        self._capacity = capacity
        self._backlog = max(capacity, min(_BACKLOG * capacity, WORKER_MAX_CONCURRENCY - _CONTROL_SLOTS))
        self._prefix_routing = prefix_routing
        self._keys: OrderedDict[Hashable, int] = OrderedDict()
        self._conversations: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._conversation_tokens = 0
        self._pending_turns: dict[str, asyncio.Future] = {}
        # Requests no worker could take yet, dispatched in order by `_drain`.
        self._waiting: deque[_Request] = deque()
        self._next_id = 0
        self._streams = {}
        self._stream_retired = OrderedDict()
        # Retired streams whose engine cleanup never confirmed; pruned with _stream_retired.
        self._stream_retired_unconfirmed = set()
        self._paused = False
        self._stopped = False
        self._wake = asyncio.Event()
        # Per-request metric ring (drained by `drain_metrics`).
        self._request_records: _BoundedDeque = _BoundedDeque(max_request_records)
        # Best-effort: tell each worker its index so snapshots are
        # tagged with the right replica_id.
        for idx, w in enumerate(workers):
            try:
                w.set_replica_id.remote(idx)
            except Exception:
                pass

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_wake"] = None
        state["_waiting"] = deque()
        state["_conversations"] = OrderedDict()
        state["_conversation_tokens"] = 0
        state["_pending_turns"] = {}
        state["_workers"] = [replace(ws, inflight=set(), waiting=deque()) for ws in self._workers]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._wake = asyncio.Event()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(
        self,
        prompt: Any,
        sampling_params: dict[str, Any],
        routing_key: str | None = None,
        strict: bool = False,
        conversation: str | None = None,
    ) -> asyncio.Future:
        """Submit a single prompt for generation.

        Args:
            prompt: Text, ``list[int]``, or a 1-D integer CPU tensor of token ids.
            routing_key: Optional opaque string used as the affinity key. The
                first request goes to the worker holding the fewest live sticky
                keys. Later turns reuse that worker's KV cache and router-replay capture.
            strict: Keep a prompt-hash keyed request on its worker under load
                too; a routing key already does.
            conversation: ``"start"`` keeps this token-id prompt plus its sampled ids under ``routing_key`` once
                it completes; ``"append"`` sends only the ids after the kept ones, and keeps the result in turn.
                ``"append"`` raises ``ConversationNotFound`` when nothing is kept for the key.
                Await each turn before submitting another on its key. Send reasoning-prefill ids explicitly
                and use cumulative or final-only output so the scheduler receives every sampled id.
        """
        if conversation is not None:
            return self.submit_turns([(prompt, sampling_params, routing_key)], conversation, strict)[0]
        if self._stopped:
            raise RuntimeError("Scheduler is stopped")
        future = asyncio.get_running_loop().create_future()
        req = self._request(prompt, sampling_params, future, routing_key, strict)
        self._waiting.append(req)
        self._drain()
        return future

    def submit_turns(
        self, rows: Iterable[tuple[Any, dict[str, Any], str | None]], conversation: str, strict: bool,
    ) -> list[asyncio.Future]:
        """Submit ``(prompt, sampling_params, routing_key)`` rows as conversation turns (see ``submit``), all or none."""
        if self._stopped:
            raise RuntimeError("Scheduler is stopped")
        if conversation not in ("start", "append"):
            raise ValueError(f"conversation must be 'start' or 'append', got {conversation!r}")
        append = conversation == "append"
        turns: dict[str, _Request] = {}
        for prompt, params, key in rows:
            if key is None or params.get("n", 1) != 1:
                raise ValueError("a conversation needs a routing_key, a token-id prompt and one sample")
            pending = self._pending_turns.get(key)
            if key in turns or (pending is not None and not pending.done()):
                raise ValueError(f"an unfinished conversation turn already uses routing key {key!r}")
            if params.get("enable_thinking"):
                raise ValueError("include reasoning-prefill ids in the conversation prompt explicitly")
            if "output_kind" in params:
                from vllm.sampling_params import RequestOutputKind

                if RequestOutputKind(params["output_kind"]) is RequestOutputKind.DELTA:
                    raise ValueError("a conversation needs the full sampled output")
            ids = self._conversation_ids(prompt, append)
            if append:
                kept = self._conversations.get(key)
                if kept is None:
                    raise ConversationNotFound(f"no conversation is kept for routing key {key!r}; send the full prompt")
                ids = torch.cat((kept, ids))
            future = asyncio.get_running_loop().create_future()
            req = self._request(ids, params.copy(), future, key, strict)
            req.conversation_key = key
            turns[key] = req

        # A bad row must not dispatch or reserve any earlier row in the batch.
        for key, req in turns.items():
            self._pending_turns[key] = req.future
            req.future.add_done_callback(functools.partial(self._release_turn, key))
            if append:
                self._conversations.move_to_end(key)
        self._waiting.extend(turns.values())
        self._drain()
        return [req.future for req in turns.values()]

    def _release_turn(self, key: str, future: asyncio.Future) -> None:
        if self._pending_turns.get(key) is future:
            del self._pending_turns[key]

    @staticmethod
    def _conversation_ids(prompt: Any, append: bool) -> torch.Tensor:
        if isinstance(prompt, list):
            if (not append and not prompt) or any(type(i) is not int or not 0 <= i < 2**31 for i in prompt):
                raise ValueError("expected a list of nonnegative int32 token ids")
            return torch.tensor(prompt, dtype=torch.int32, device="cpu")
        if not is_token_tensor(prompt):
            raise ValueError("a conversation needs a token-id list or tensor")
        check_token_tensor(prompt, allow_empty=append)
        # A caller can reuse its input buffer as soon as submit returns.
        ids = prompt.to(dtype=torch.int32, copy=not append, memory_format=torch.contiguous_format)
        if (ids < 0).any() or (prompt.element_size() > 4 and not torch.equal(ids.to(prompt.dtype), prompt)):
            raise ValueError("expected nonnegative int32 token ids")
        return ids

    def _keep_conversation(self, key: str, prompt: torch.Tensor, token_ids: list[int]) -> None:
        kept = torch.cat((prompt, prompt.new_tensor(token_ids)))
        previous = self._conversations.pop(key, None)
        self._conversation_tokens += kept.numel() - (0 if previous is None else previous.numel())
        self._conversations[key] = kept
        while self._conversation_tokens > _MAX_CONVERSATION_TOKENS:
            _, evicted = self._conversations.popitem(last=False)
            self._conversation_tokens -= evicted.numel()

    def stream_generate(self, request_id, prompt, sampling_params=None, *, limits=None, routing_key=None, strict=False):
        if self._stopped:
            raise RuntimeError("Scheduler is stopped")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 128:
            raise ValueError("request_id must contain 1..128 characters")
        self._prune_retired_streams()
        if request_id in self._streams or request_id in self._stream_retired:
            raise ValueError("Duplicate or recently retired request_id")
        prompt, params = validate_request(prompt, sampling_params)
        limits = limits or StreamLimits()
        if not isinstance(limits, StreamLimits):
            raise TypeError("limits must be StreamLimits")
        future = asyncio.get_running_loop().create_future()
        request = self._request(prompt, params, future, routing_key, strict)
        stream = ClientStream(self, request_id, request, params, limits)
        self._streams[request_id] = stream
        return stream

    def _prune_retired_streams(self):
        cutoff = time.monotonic() - 3600
        while self._stream_retired:
            oldest = next(iter(self._stream_retired.values()))
            if oldest > cutoff and len(self._stream_retired) <= 100000:
                break
            request_id, _ = self._stream_retired.popitem(last=False)
            self._stream_retired_unconfirmed.discard(request_id)

    def _retire_stream(self, request_id, cleanup_unconfirmed=False):
        self._stream_retired[request_id] = time.monotonic()
        if cleanup_unconfirmed:
            self._stream_retired_unconfirmed.add(request_id)
        self._stream_retired.move_to_end(request_id)
        self._prune_retired_streams()

    async def abort(self, request_id):
        self._prune_retired_streams()
        stream = self._streams.get(request_id)
        if stream is not None:
            return await stream.abort()
        if request_id in self._stream_retired_unconfirmed:
            return {"status": "cleanup_unconfirmed"}
        return {"status": "already_terminal" if request_id in self._stream_retired else "not_found"}

    async def abort_streams(self, worker_idx=None):
        worker = self._workers[worker_idx] if worker_idx is not None else None
        streams = [stream for stream in list(self._streams.values()) if worker_idx is None or stream.worker is worker]
        results = await asyncio.gather(*(stream.abort("lifecycle_change") for stream in streams), return_exceptions=True)
        if any(isinstance(result, BaseException) or result["status"] == "cleanup_unconfirmed" for result in results):
            raise RuntimeError("Streaming cleanup unconfirmed")

    async def submit_batch(
        self,
        prompts: list[str | list[int] | torch.Tensor],
        sampling_params: dict[str, Any] | list[dict[str, Any] | None],
        routing_key: str | list[str | None] | None = None,
        strict: bool = False,
        conversation: str | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(routing_key, list):
            if len(routing_key) != len(prompts):
                raise ValueError(
                    f"routing_key list length ({len(routing_key)}) must match "
                    f"prompts length ({len(prompts)})"
                )
            keys: list[str | None] = list(routing_key)
        else:
            keys = [routing_key] * len(prompts)
        if isinstance(sampling_params, list):
            if len(sampling_params) != len(prompts):
                raise ValueError(
                    f"sampling_params list length ({len(sampling_params)}) must match "
                    f"prompts length ({len(prompts)})"
                )
            params_list = [params or {} for params in sampling_params]
        else:
            params_list = [sampling_params] * len(prompts)
        rows = zip(prompts, params_list, keys)
        if conversation is not None:
            futures = self.submit_turns(rows, conversation, strict)
        else:
            futures = [self.submit(prompt, params, routing_key=key, strict=strict) for prompt, params, key in rows]
        return list(await asyncio.gather(*futures))

    async def drain(self) -> None:
        """Block until all in-flight requests have completed."""
        while any(ws.active_requests > 0 for ws in self._workers):
            await asyncio.sleep(0.1)

    async def drain_worker(self, idx: int, timeout: float = 15) -> None:
        """Block until worker *idx* has zero active requests, or timeout."""
        self._check_idx(idx)
        deadline = time.time() + timeout
        ws = self._workers[idx]
        while ws.active_requests > 0 and time.time() < deadline:
            await asyncio.sleep(0.1)
        if ws.active_requests > 0:
            logger.warning(f"Drain timeout: worker {idx} still has {ws.active_requests} active requests")

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False
        self._notify()

    # ------------------------------------------------------------------
    # Worker management
    # ------------------------------------------------------------------

    def is_worker_available(self, idx: int) -> bool:
        self._check_idx(idx)
        return self._workers[idx].schedulable

    async def wait_for_schedulable_worker(self, timeout: float) -> ray.actor.ActorHandle:
        """A worker that takes requests, waiting up to ``timeout`` seconds for one."""
        deadline = time.monotonic() + timeout
        while not self._stopped:
            for ws in self._workers:
                if ws.schedulable:
                    return ws.handle
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"No schedulable worker within {timeout:g}s")
            try:
                await asyncio.wait_for(self._wake.wait(), remaining)
            except asyncio.TimeoutError:
                pass
        raise RuntimeError("Scheduler stopped")

    def record_worker_error(self, handle: ray.actor.ActorHandle, error: Exception) -> None:
        """Record a control call's failure against the worker still on ``handle``."""
        for ws in self._workers:
            if ws.handle is handle and ws.record_death(error):
                self._notify()

    def mark_worker_unavailable(self, idx: int) -> None:
        self._check_idx(idx)
        self._workers[idx].available = False

    def mark_worker_available(self, idx: int) -> None:
        self._check_idx(idx)
        self._workers[idx].available = not self._workers[idx].quarantined
        self._notify()

    def update_worker_handle(self, idx: int, new_handle: ray.actor.ActorHandle) -> None:
        self._check_idx(idx)
        old = self._workers[idx]
        self._waiting.extendleft(reversed(old.waiting))
        old.waiting.clear()
        # In-flight calls and streams keep their original actor and its counters.
        self._workers[idx] = WorkerState(new_handle, available=old.available)
        try:
            new_handle.set_replica_id.remote(idx)
        except Exception:
            pass
        self._notify()

    def cancel_worker_inflight(self, idx: int) -> int:
        """Cancel all in-flight requests for worker *idx*. Returns count cancelled."""
        self._check_idx(idx)
        return sum(future.cancel() for future in list(self._workers[idx].inflight))

    def add_worker(self, handle: ray.actor.ActorHandle) -> None:
        """Add a new worker to the scheduler."""
        idx = len(self._workers)
        self._workers.append(WorkerState(handle=handle))
        try:
            handle.set_replica_id.remote(idx)
        except Exception:
            pass
        self._notify()

    def remove_last_worker(self) -> None:
        """Remove the last worker. Raises if no workers remain."""
        if not self._workers:
            raise RuntimeError("No workers to remove")
        self.cancel_worker_inflight(len(self._workers) - 1)
        ws = self._workers.pop()
        self._waiting.extendleft(reversed(ws.waiting))
        ws.waiting.clear()
        self._notify()

    async def shutdown(self) -> None:
        self._stopped = True
        for ws in self._workers:
            self._waiting.extend(ws.waiting)
            ws.waiting.clear()
        for req in self._waiting:
            if not req.future.done():
                req.future.set_exception(RuntimeError("Scheduler stopped"))
        self._waiting.clear()
        self._notify()
        await self.abort_streams()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_idx(self, idx: int) -> None:
        if not (0 <= idx < len(self._workers)):
            raise IndexError(f"Worker index {idx} out of range (have {len(self._workers)} workers)")

    def _notify(self) -> None:
        """Retry waiting requests, and wake every stream waiter to try again."""
        for ws in self._workers:
            self._drain_worker(ws)
        self._drain()
        self._wake.set()
        self._wake = asyncio.Event()

    def _drain(self) -> None:
        """Dispatch waiting requests in order, moving a sticky one whose worker is full to that worker's queue.

        Stops at any other request that can't go, since then no worker can
        take more.
        """
        while self._waiting:
            req = self._waiting[0]
            if req.future.done() or self._dispatch(req):
                self._waiting.popleft()
                continue
            idx = self._keys.get(req.key) if req.sticky else None
            if (self._paused or self._stopped or idx is None or idx >= len(self._workers)
                    or not self._workers[idx].schedulable):
                return
            self._workers[idx].waiting.append(self._waiting.popleft())

    def _drain_worker(self, ws: WorkerState) -> None:
        """Dispatch ``ws``'s sticky waiters while it has room, or requeue them all if it can't take any."""
        if not ws.schedulable:
            self._waiting.extendleft(reversed(ws.waiting))
            ws.waiting.clear()
            return
        while ws.waiting:
            req = ws.waiting[0]
            if not req.future.done() and not self._dispatch(req):
                return
            ws.waiting.popleft()

    def _request(self, prompt, sampling_params, future, routing_key, strict) -> _Request:
        if routing_key is not None:
            key: Hashable | None = routing_key
        elif self._prefix_routing:
            key = _compute_prefix_hash(prompt)
        else:
            key = None
        self._next_id += 1
        return _Request(
            id=self._next_id - 1, prompt=prompt, sampling_params=sampling_params, future=future,
            key=key, sticky=routing_key is not None or (strict and key is not None),
        )

    def _take(self, req: _Request, stream: bool = False) -> WorkerState | None:
        """Count ``req`` against its worker, or None while none can take it."""
        if self._paused or self._stopped:
            return None
        idx = self._route(req, stream)
        if idx is None:
            return None
        ws = self._workers[idx]
        ws.active_requests += 1
        ws.hold_key(req)
        if stream:
            ws.streaming_requests += 1
        req.worker_idx = idx
        if _LOG_AFFINITY:
            # Emit at WARNING since the env var is the gate and the default
            # Python logger threshold drops INFO.
            logger.warning(
                "AFFINITY req=%d worker=%d key=%s sticky=%s active=%s",
                req.id, idx, req.key, req.sticky, [w.active_requests for w in self._workers],
            )
        return ws

    def _route(self, req: _Request, stream: bool) -> int | None:
        idx = self._keys.get(req.key) if req.key is not None else None
        if idx is None or idx >= len(self._workers) or not self._workers[idx].schedulable:
            idx = self._fewest_keys(stream) if req.sticky else self._least_loaded(stream)
            if idx is not None and req.key is not None:
                self._keys[req.key] = idx
                if len(self._keys) > _MAX_KEYS:
                    self._keys.popitem(last=False)
            return idx
        self._keys.move_to_end(req.key)
        ws = self._workers[idx]
        room = self._has_room(ws, stream)
        if room and (req.sticky or ws.active_requests < self._capacity):
            return idx
        if req.sticky:
            return None
        alt = self._least_loaded(stream)
        # Spilling only helps when another worker has room; otherwise it just splits the key's cache.
        if alt is not None and self._workers[alt].active_requests < self._capacity:
            return alt
        return idx if room else alt

    def _has_room(self, ws: WorkerState, stream: bool) -> bool:
        if stream:
            return ws.streaming_requests < MAX_WORKER_STREAMS
        return ws.active_requests < self._backlog

    def _fewest_keys(self, stream: bool) -> int | None:
        """The worker holding the fewest live sticky keys that can take a request, the less loaded on a tie.

        A key between turns counts: its context stays cached on that worker and grows there with each turn.
        """
        candidates = (k for k, ws in enumerate(self._workers) if ws.schedulable and self._has_room(ws, stream))
        return min(candidates, key=lambda k: (self._workers[k].live_keys(), self._workers[k].active_requests),
                   default=None)

    def _least_loaded(self, stream: bool) -> int | None:
        """The less loaded of two random workers that can take a request, else the least loaded of all that can."""
        def can_take(ws: WorkerState) -> bool:
            return ws.schedulable and self._has_room(ws, stream)

        n = len(self._workers)
        if not n:
            return None
        i = random.randrange(n)
        j = (i + 1 + random.randrange(n - 1)) % n if n > 1 else i
        a, b = self._workers[i], self._workers[j]
        if can_take(a) and can_take(b):
            return i if a.active_requests <= b.active_requests else j
        candidates = [k for k, ws in enumerate(self._workers) if can_take(ws)]
        return min(candidates, key=lambda k: self._workers[k].active_requests, default=None)

    def _pool_error(self) -> type[Exception] | None:
        """A recorded death when every replica is quarantined and admission is active."""
        if self._paused or any(not w.quarantined for w in self._workers):
            return None
        return next((w.death for w in self._workers if w.death is not None), None)

    def _dispatch(self, req: _Request) -> bool:
        """Send ``req`` to a worker, failing it if the send raises, or False while none can take it."""
        ws = self._take(req)
        if ws is None:
            if (death := self._pool_error()) is not None:
                req.future.set_exception(death())
                return True
            return False
        try:
            future = ws.handle.generate.remote(req.prompt, req.sampling_params).as_future()
        except Exception as exc:
            ws.active_requests -= 1
            ws.release_key(req)
            req.future.set_exception(exc)
            return True
        ws.inflight.add(future)
        future.add_done_callback(functools.partial(self._done, req, ws, time.time()))
        return True

    def _done(self, req: _Request, ws: WorkerState, submitted_time: float, future: asyncio.Future) -> None:
        ws.release_key(req)
        ws.inflight.discard(future)
        ws.active_requests -= 1
        died = False
        if future.cancelled():
            error: BaseException | None = RuntimeError("Request cancelled for weight update")
        elif (error := future.exception()) is not None:
            logger.warning(
                "Worker %d generate failed for request %d: %s: %s",
                req.worker_idx, req.id, type(error).__name__, error, exc_info=error,
            )
            died = not self._stopped and ws.record_death(error)
        # Re-route once: a request that itself kills engines must not walk through every replica.
        if died and not req.rerouted and any(not w.quarantined for w in self._workers):
            req.rerouted = True
            self._waiting.appendleft(req)
        elif error is not None:
            if not req.future.done():
                req.future.set_exception(error)
        else:
            try:
                self._finish(req, submitted_time, future.result())
            except Exception as exc:
                if not req.future.done():
                    req.future.set_exception(exc)
                else:
                    logger.exception("Finishing request %d failed", req.id)
        self._drain_worker(ws)
        self._drain()

    def _finish(self, req: _Request, submitted_time: float, result: Any) -> None:
        if not req.future.done():
            if req.conversation_key is not None and result["finish_reason"] not in ("abort", "error"):
                self._keep_conversation(req.conversation_key, req.prompt, result["token_ids"])
            req.future.set_result(result)
        if isinstance(result, dict):
            completion_time = time.time()
            first, last = result.get("first_token_ts"), result.get("last_token_ts")
            self._request_records.push(RequestRecord(
                request_id=req.id,
                replica_id=req.worker_idx,
                arrival_time=req.created_at,
                submitted_time=submitted_time,
                completion_time=completion_time,
                prompt_len=int(result.get("prompt_len", 0) or 0),
                generation_len=int(result.get("generation_len", 0) or 0),
                prefix_cache_len=int(result.get("prefix_cache_len", 0) or 0),
                # The stamps are on the worker host's clock; only their difference is used here, so the
                # record stays on this host's clock like arrival_time and completion_time.
                first_delta_time=completion_time - (last - first) if first and last else None,
            ))

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    async def drain_metrics(self) -> dict[str, Any]:
        """Drain per-replica snapshots and per-request records.

        Returns a dict with two top-level keys:

          * ``requests``: list of :class:`RequestRecord` dicts (one per
            generation call completed since the last drain).
          * ``replicas``: snapshots, lifetime engine totals, speculative-decoding
            counters, and replay-cache counters.

        Calling this is idempotent and does not block scheduling.
        """
        # Resolve handles to current ones so worker-restart doesn't strand
        # us holding a dead actor.
        handles = [ws.handle for ws in self._workers]
        results = await asyncio.gather(*[h.drain_metrics.remote() for h in handles], return_exceptions=True)
        replicas_payload: list[dict[str, Any]] = []
        for idx, res in enumerate(results):
            if isinstance(res, Exception):
                replicas_payload.append({"replica_id": idx, "snapshots": [], "error": str(res)})
                continue
            res = res if isinstance(res, dict) else {}
            snaps = res.get("snapshots", [])
            for s in snaps:
                s["replica_id"] = idx
            replicas_payload.append({
                "replica_id": idx,
                "snapshots": snaps,
                "engine_totals": res.get("engine_totals", {}),
                "spec_decoding": res.get("spec_decoding", {}),
                "action_mask_replay_cache": res.get("action_mask_replay_cache", {}),
            })

        requests_payload = [r.to_dict() for r in self._request_records.drain()]
        return {
            "requests": requests_payload,
            "replicas": replicas_payload,
        }
