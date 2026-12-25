"""Two-collective NCCL protocol for cross-zone router-replay transfer.

The exchange is many-to-many sparse: each sampling replica holds some
sample_ids; each training rank needs some, possibly from different replicas.
Run as two collectives with no out-of-band coordination:

    A (CPU, all_gather_obj)  ranks publish held/needed sample_ids.
    B (local, pure)          every rank derives the same plan; if any
                             needed sid has no sender, every rank raises
                             RouterReplayMissingError identically and the
                             data collective is skipped -- unless every
                             receiver needing a missing sid set
                             ``allow_missing``, in which case those sids are
                             dropped from the plan on every rank.
    C (GPU, group_start/send|recv/group_end)
                             one fused NCCL op transfers all (sid -> recv),
                             or, when a sender's TX cache lives in host
                             memory, one fused op per round, each round
                             staging at most ``staging_bytes`` per sender
                             onto the GPU. Such a sender copies through two
                             reusable pinned chunks on a side stream, so the
                             copy of round k+1 runs while round k is sent.

TCP/stateless bootstrap mirrors weight_sync's stateless_init_nccl; the only
new ingredient is the manifest-driven plan.

Failure contract, when every rank advertises an exchange token: a rank that
fails in C publishes the reason under a per-exchange key in the group's TCP
store and aborts its communicator; a watchdog on every other rank sees the key
(or the exchange's deadline) and aborts its own, which is what returns a
blocked NCCL call. Every rank still in the exchange then raises
``RouterReplayExchangeError`` with the first reason published, and the next
exchange rebuilds the communicator on every rank. A completion barrier keeps
sender captures when another rank fails before entering it. A staging sender
whose largest round exceeds the device bytes it reported is refused in B,
before any NCCL op. A group with an older rank runs as before.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
import uuid
import weakref
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from arctic_platform.inference.server.router_replay.cache import (
    ROUTER_REPLAY_CACHE_DTYPE,
    ChunkedCapture,
    RouterReplayCacheRX,
    RouterReplayCacheTX,
    RouterReplayDuplicateError,
    RouterReplayMissingError,
    is_exact_replay_id,
)

logger = logging.getLogger(__name__)

# Dtype stored/transferred for routed_experts. Qwen3.6 MoE has 256 experts,
# so ids are in [0, 255] and fit in uint8; models with more experts keep vLLM's
# uint16 capture, and senders advertise each tensor's dtype. NCCL has no 16-bit
# integer type, so tensors travel as raw bytes. Training widens to int64 at the
# model boundary where torch gather/DeepEP dispatch require long indices.
_ROUTED_EXPERTS_DTYPE = ROUTER_REPLAY_CACHE_DTYPE
# Each pinned staging chunk; two are allocated once per group, whatever the cache holds.
_PINNED_CHUNK_BYTES = 64 << 20
# The slowest rate at which the rank moving the most bytes may move them before the exchange is aborted:
# well below NCCL's slowest transport (sockets) and pageable host-to-device staging.
_FLOOR_BYTES_PER_S = 100 * 1000**2
# How often a rank in the data phase looks for an abort published by a peer.
_ABORT_POLL_S = 1.0
# TCPStore control operations may outlive the store's configured timeout.
_STORE_OP_TIMEOUT_S = 5.0
_STORE_UNREACHABLE = "router-replay group's store is unreachable"

Role = Literal["sender", "receiver"]


class RouterReplayExchangeError(RuntimeError):
    """An exchange that could not complete."""


@dataclass
class _PerRankManifest:
    """One rank's Phase-A contribution.

    Senders fill ``held`` + ``shapes`` + ``dtypes``; receivers fill ``needed``.
    ``role`` is in-band so the planner needs no out-of-band role table.
    ``dtypes`` is ``None`` from an older sender, whose cache held uint8 only.
    ``allow_missing`` lets a receiver tolerate needed sids no sender holds.
    ``supports_allow_missing`` is the capability handshake: this code always
    sets it, while a manifest from a rank running an older planner (which
    raises on any missing sid) unpickles with the ``False`` class default.
    ``staging_bytes`` bounds each round's temporary GPU storage for host caches
    and chained GPU captures. ``supports_staged_rounds`` is its handshake.
    ``supports_active_sender_budgets`` negotiates excluding senders absent
    from the transfer plan when selecting the shared staging budget.
    ``token_ranges`` lets a receiver ask for one ``[start, end)`` slice of a
    capture's token axis per sid (a sid it omits arrives whole), and
    ``supports_token_ranges`` is that field's handshake.
    ``free_bytes`` estimates a staging sender's remaining capacity on its NCCL device.
    ``exchange_token`` (random per call) names this exchange's abort key, and
    ``comm_aborted`` says this rank's communicator was aborted by an earlier
    exchange. A manifest from an older rank unpickles with ``None`` / ``False``.
    ``supports_completion_barrier`` negotiates the final NCCL collective.
    """

    role: Role
    rank: int
    held: list[str] = field(default_factory=list)
    needed: list[str] = field(default_factory=list)
    shapes: dict[str, list[int]] = field(default_factory=dict)
    dtypes: dict[str, torch.dtype] | None = None
    discard: bool = True
    allow_missing: bool = False
    supports_allow_missing: bool = False
    staging_bytes: int | None = None
    supports_staged_rounds: bool = False
    token_ranges: dict[str, tuple[int, int]] | None = None
    supports_token_ranges: bool = False
    supports_active_sender_budgets: bool = False
    materialized_ids: list[str] | None = None
    supports_materialized_preflight: bool = False
    free_bytes: int | None = None
    exchange_token: str | None = None
    comm_aborted: bool = False
    supports_completion_barrier: bool = False


@dataclass(frozen=True)
class _TransferOp:
    sender_rank: int
    recv_rank: int
    sample_id: str
    shape: tuple[int, ...]
    discard: bool = True
    dtype: torch.dtype = _ROUTED_EXPERTS_DTYPE
    # The [start, end) of the capture's token axis this op moves; ``None`` moves the whole ``shape``.
    token_range: tuple[int, int] | None = None

    @property
    def transfer_shape(self) -> tuple[int, ...]:
        if self.token_range is None:
            return self.shape
        return (self.token_range[1] - self.token_range[0], *self.shape[1:])

    @property
    def nbytes(self) -> int:
        n = self.dtype.itemsize
        for dim in self.transfer_shape:
            n *= int(dim)
        return n

    @property
    def wire_shape(self) -> tuple[int, ...]:
        """``transfer_shape`` viewed as bytes, as it goes over NCCL."""
        return (*self.transfer_shape[:-1], self.transfer_shape[-1] * self.dtype.itemsize)


def _compute_plan(
    manifests: Sequence[_PerRankManifest],
) -> tuple[list[_TransferOp], set[str]]:
    """Deterministically derive the per-pair transfer plan and missing set.

    Pure function of the manifest list (identical on every rank after
    all_gather_obj), so the plan is computed locally without coordination.
    Exact replay ids must have one owner. Legacy ids retain deterministic
    lowest-rank selection for compatibility, with an explicit warning.
    Token ranges are honoured only when every rank supports them, since a
    sender on an older planner would send whole captures.
    """
    slicing = all(m.supports_token_ranges for m in manifests)
    owner: dict[str, int] = {}
    owners: dict[str, list[int]] = {}
    shape_by_sid: dict[str, tuple[int, ...]] = {}
    dtype_by_sid: dict[str, torch.dtype] = {}
    for m in sorted(manifests, key=lambda x: x.rank):
        if m.role != "sender":
            continue
        for sid in m.held:
            owners.setdefault(sid, []).append(m.rank)
            if sid in owner:
                continue  # earlier (lower-rank) sender already owns it
            owner[sid] = m.rank
            shape_by_sid[sid] = tuple(m.shapes[sid])
            dtype_by_sid[sid] = _ROUTED_EXPERTS_DTYPE if m.dtypes is None else m.dtypes[sid]

    duplicate_exact = sorted(
        sid for sid, sender_ranks in owners.items()
        if len(sender_ranks) > 1 and is_exact_replay_id(sid)
    )
    if duplicate_exact:
        raise RouterReplayDuplicateError(
            duplicate_exact,
            owners={sid: owners[sid] for sid in duplicate_exact},
        )
    duplicate_legacy = sorted(
        sid for sid, sender_ranks in owners.items()
        if len(sender_ranks) > 1 and not is_exact_replay_id(sid)
    )
    if duplicate_legacy:
        logger.warning(
            "router-replay legacy duplicate ids use lowest-rank owner "
            "count=%d ids_head=%s owners_head=%s",
            len(duplicate_legacy),
            duplicate_legacy[:8],
            {sid: owners[sid] for sid in duplicate_legacy[:8]},
        )

    plan: list[_TransferOp] = []
    missing: set[str] = set()
    for m in sorted(manifests, key=lambda x: x.rank):
        if m.role != "receiver":
            continue
        for sid in m.needed:
            sender_rank = owner.get(sid)
            if sender_rank is None:
                missing.add(sid)
                continue
            shape = shape_by_sid[sid]
            token_range = None
            if slicing and m.token_ranges is not None and sid in m.token_ranges:
                start = min(max(int(m.token_ranges[sid][0]), 0), shape[0])
                token_range = (start, min(max(int(m.token_ranges[sid][1]), start), shape[0]))
            plan.append(
                _TransferOp(
                    sender_rank=sender_rank,
                    recv_rank=m.rank,
                    sample_id=sid,
                    shape=shape,
                    discard=m.discard,
                    dtype=dtype_by_sid[sid],
                    token_range=token_range,
                )
            )
    return plan, missing


def _missing_is_tolerated(
    manifests: Sequence[_PerRankManifest],
    missing: set[str],
) -> bool:
    """True iff every receiver needing a missing sid set ``allow_missing``
    and every rank runs a planner that tolerates missing sids.

    Pure function of the gathered manifests, so every rank -- senders
    included -- reaches the same verdict and either all proceed or all raise.
    A rank on an older planner always raises on a missing sid, so its peers
    must raise too or they would block in the data collective without it.
    """
    return all(m.supports_allow_missing for m in manifests) and all(
        m.allow_missing
        for m in manifests
        if m.role == "receiver" and not missing.isdisjoint(m.needed)
    )


def _plan_rounds(
    manifests: Sequence[_PerRankManifest],
    plan: list[_TransferOp],
) -> list[list[_TransferOp]]:
    """Split the plan into the rounds every rank runs, one fused NCCL op each.

    Pure function of the gathered manifests and the plan, so every rank
    derives the same rounds. When a sender advertised ``staging_bytes``, each
    sender's ops fill consecutive rounds of at most the smallest participating
    sender's budget (a capture larger than the budget goes alone), keeping plan order,
    so each sender/receiver pair posts its ops in the same order on both
    sides. With no budget advertised, or a peer whose planner predates rounds
    (it runs one fused op), the plan is a single round. Older peers use all
    advertised budgets, including those of senders absent from the plan.
    """
    active_senders = {op.sender_rank for op in plan}
    active_only = all(getattr(m, "supports_active_sender_budgets", False) for m in manifests)
    budgets = [
        m.staging_bytes
        for m in manifests
        if m.staging_bytes and (not active_only or m.rank in active_senders)
    ]
    if not plan or not budgets or not all(m.supports_staged_rounds for m in manifests):
        return [plan]
    budget = min(budgets)
    rounds: list[list[_TransferOp]] = []
    position: dict[int, tuple[int, int]] = {}
    for op in plan:
        index, used = position.get(op.sender_rank, (0, 0))
        if used > 0 and used + op.nbytes > budget:
            index, used = index + 1, 0
        position[op.sender_rank] = (index, used + op.nbytes)
        while len(rounds) <= index:
            rounds.append([])
        rounds[index].append(op)
    return rounds


def _pinned_host_buffer(nbytes: int) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


def _device_buffer(nbytes: int, device: torch.device, copy_stream: Any, send_stream: Any) -> torch.Tensor:
    with torch.cuda.stream(copy_stream):
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
    # Allocated on the copy stream and read by the send stream, so a free also waits for the send stream's work.
    buf.record_stream(send_stream)
    return buf


class _PinnedStager:
    """Copies host tensors onto the NCCL device through two reusable pinned chunks on a side stream.

    The host fills one chunk while the other's copy to the device runs; a chunk is refilled only once its
    previous copy has finished. ``stage`` lays the sources' bytes back to back in one of two device buffers that
    the rounds of a send reuse, so a send allocates per pipeline slot rather than per round.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self._chunks = [_pinned_host_buffer(_PINNED_CHUNK_BYTES) for _ in range(2)]
        self._slabs: list[torch.Tensor | None] = [None, None]  # device staging per pipeline slot
        self._copied: list[Any] = [None, None]  # event after the last device copy out of each chunk
        self._next = 0

    def stage(self, sources: Sequence[torch.Tensor], send_stream: Any, slot: int) -> tuple[torch.Tensor, Any]:
        """Slot ``slot``'s device buffer holding the flat uint8 ``sources`` back to back, and the event after its
        last copy. The caller stages into a slot only once the round last sent from it is off the wire."""
        nbytes = sum(src.numel() for src in sources)
        if self._slabs[slot] is None or self.capacity(slot) < nbytes:  # an empty first round still needs a buffer
            self.drop(slot)  # the smaller buffer must be gone before the larger one allocates
            self._slabs[slot] = _device_buffer(nbytes, self.device, self.stream, send_stream)
        out = self._slabs[slot][:nbytes]
        at = filled = 0
        for src in sources:
            pos = 0
            while pos < src.numel():
                chunk = self._chunks[self._next]
                if filled == 0 and self._copied[self._next] is not None:
                    self._copied[self._next].synchronize()
                n = min(src.numel() - pos, chunk.numel() - filled)
                chunk[filled : filled + n].copy_(src[pos : pos + n])
                pos, filled = pos + n, filled + n
                if filled == chunk.numel():
                    at, filled = self._flush(filled, out, at), 0
        if filled:
            at = self._flush(filled, out, at)
        ready = torch.cuda.Event()
        ready.record(self.stream)
        return out, ready

    def capacity(self, slot: int) -> int:
        slab = self._slabs[slot]
        return 0 if slab is None else slab.numel()

    def drop(self, slot: int) -> None:
        self._slabs[slot] = None

    def release(self) -> None:
        """Drop both device buffers, so the send's staging memory can go back to the engine."""
        self._slabs = [None, None]

    def _flush(self, n: int, out: torch.Tensor, at: int) -> int:
        with torch.cuda.stream(self.stream):
            out[at : at + n].copy_(self._chunks[self._next][:n], non_blocking=True)
        done = torch.cuda.Event()
        done.record(self.stream)
        self._copied[self._next] = done
        self._next = 1 - self._next
        return at + n
def _unfit_senders(
    manifests: Sequence[_PerRankManifest],
    rounds: list[list[_TransferOp]],
) -> list[str]:
    """Each sender whose largest temporary round exceeds the free bytes it advertised.

    Pure function of the gathered manifests and the rounds, so every rank
    reaches the same verdict before the data transfer. A sender stages a round's
    captures onto its NCCL device at once and frees them after the round.
    """
    precise = all(getattr(m, "supports_materialized_preflight", False) for m in manifests)
    materialized = {
        m.rank: set(m.materialized_ids)
        for m in manifests
        if precise and m.materialized_ids is not None
    }
    peak: Counter[int] = Counter()
    for ops in rounds:
        staged: Counter[int] = Counter()
        for op in ops:
            if op.sender_rank not in materialized or op.sample_id in materialized[op.sender_rank]:
                staged[op.sender_rank] += op.nbytes
        for rank, nbytes in staged.items():
            peak[rank] = max(peak[rank], nbytes)
    return [
        f"rank {m.rank} needs {peak[m.rank]} B on its NCCL device for one round, {m.free_bytes} B free"
        for m in manifests
        if m.free_bytes is not None and peak[m.rank] > m.free_bytes
    ]


def _device_free_bytes(device: torch.device) -> int:
    """Driver-free bytes plus this process's cached, unused bytes at manifest time."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _new_communicator(pg: Any, device: torch.device) -> Any:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    return PyNcclCommunicator(pg, device=device)


class RouterReplayGroup:
    """One persistent NCCL group joining sampling + training workers.

    Lifecycle is per joint-job (bootstrap once after both jobs are RUNNING;
    tear down on destroy). Per-step calls are :meth:`send` / :meth:`recv`;
    every rank must enter exactly once per step to align manifest broadcasts.

    Independent of weight_sync's group (no barrier interaction).
    """

    def __init__(
        self,
        *,
        role: Role,
        rank: int,
        world_size: int,
        pg: Any,
        nccl: Any,
        device: torch.device,
        staging_bytes: int | None = None,
    ) -> None:
        self.role = role
        self.rank = rank
        self.world_size = world_size
        self.pg = pg
        self.nccl = nccl
        self.device = device
        if staging_bytes is None and "ARCTIC_ROUTER_REPLAY_STAGING_BYTES" in os.environ:
            staging_bytes = int(os.environ["ARCTIC_ROUTER_REPLAY_STAGING_BYTES"])
        if staging_bytes is not None and staging_bytes <= 0:
            raise ValueError(f"router-replay staging_bytes must be positive, got {staging_bytes}")
        # None sizes each round from the device memory free when the send starts.
        self.staging_bytes = staging_bytes
        self._stager: _PinnedStager | None = None
        self._closed = False
        # The store timeout bounds each manifest read; it is also the data phase's fixed allowance.
        self._setup_s = pg.store.timeout.total_seconds()
        self._abort_lock = threading.Lock()
        self._abort_reason: str | None = None
        self._abort_started = threading.Event()
        self._committed = threading.Event()
        self._comm_aborted = False
        self._store_failed = threading.Event()
        self._store_requests: queue.Queue[Any] = queue.Queue()
        self._store_worker: threading.Thread | None = None
        self._store_worker_lock = threading.Lock()
        self._store_finalizer: weakref.finalize | None = None
        # Lifetime stats for observability; reset only on close().
        self._n_exchanges = 0
        self._n_rounds = 0
        self._n_tensors_sent = 0
        self._n_tensors_recv = 0
        self._n_missing_raises = 0
        self._n_aborts = 0
        self._n_slow_exchanges = 0
        self._n_comm_rebuilds = 0

    # ------------------------------------------------------------------
    # Per-step entrypoints
    # ------------------------------------------------------------------

    def send(
        self,
        cache_tx: RouterReplayCacheTX,
    ) -> dict[str, Any]:
        """Sender-side per-step call; pairs with :meth:`recv`.

        The evict set is derived from the gathered receiver manifests (the
        sids this rank just sent to receivers that requested discard) and is
        removed *after* a successful exchange, so a missing-data raise does
        not lose entries needed for a retry.
        """
        if self._closed:
            raise RuntimeError("RouterReplayGroup is closed")
        if self.role != "sender":
            raise RuntimeError(f"send() called on role={self.role!r}")
        snapshot = cache_tx.snapshot()
        manifest = self._build_send_manifest(snapshot, cache_device=cache_tx.device)
        stage_from_host = cache_tx.device != self.device
        plan, _, rounds, abort_key, barrier = self._exchange_manifest(manifest)
        n_sent = self._bounded(
            abort_key, plan,
            lambda: self._run_data_exchange_send(
                rounds, snapshot, budget=manifest.staging_bytes, stage_from_host=stage_from_host,
                free_bytes=manifest.free_bytes,
            ),
            barrier=barrier,
        )
        discard_sample_ids = [
            op.sample_id
            for op in plan
            if op.sender_rank == self.rank and op.discard
        ]
        if discard_sample_ids:
            cache_tx.discard(discard_sample_ids, sent_snapshot=snapshot)
        self._n_exchanges += 1
        self._n_tensors_sent += n_sent
        return {"tensors_sent": n_sent}

    def recv(
        self,
        cache_rx: RouterReplayCacheRX,
        *,
        needed_sample_ids: Sequence[str],
        discard: bool = True,
        allow_missing: bool = False,
        token_ranges: Mapping[str, tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Receiver-side per-step call; pairs with :meth:`send`.

        Defensively clears ``cache_rx`` first to drop stale entries from a
        prior step that may have crashed between recv and fwd_bwd.

        ``discard`` is advertised in the Phase-A manifest so the owning
        sender evicts these ``needed_sample_ids`` from its TX cache after a
        successful send (consume-once); pass ``False`` to keep them for
        replay / multi-consumer scenarios.

        ``allow_missing`` is advertised in the same manifest: when every
        receiver needing a sid no sender holds set it, the exchange proceeds
        without those sids and they are returned as ``dropped_sample_ids``
        (this rank's, in ``needed_sample_ids`` order) instead of raising
        :class:`RouterReplayMissingError`.

        ``token_ranges`` asks for only the ``[start, end)`` slice of a sid's
        capture along its token axis (e.g. a sequence-parallel rank's window).
        The result's ``capture_slices`` then maps each sid that arrived as a
        slice to ``(start, whole capture length)``; it is empty when a peer
        predates slicing, and every capture arrives whole.
        """
        if self._closed:
            raise RuntimeError("RouterReplayGroup is closed")
        if self.role != "receiver":
            raise RuntimeError(f"recv() called on role={self.role!r}")
        stale = cache_rx.clear()
        if stale:
            logger.warning(
                "router-replay: cleared %d stale RX entries before exchange "
                "(prior step likely crashed between recv and fwd_bwd)", stale,
            )
        manifest = self._build_recv_manifest(
            needed_sample_ids, discard=discard, allow_missing=allow_missing, token_ranges=token_ranges,
        )
        try:
            plan, missing, rounds, abort_key, barrier = self._exchange_manifest(manifest)
        except RouterReplayMissingError:
            self._n_missing_raises += 1
            raise
        dropped = list(dict.fromkeys(sid for sid in needed_sample_ids if sid in missing))
        if len(dropped) > 0:
            logger.info(
                "router-replay: dropped %d of %d needed sample_id(s) with no "
                "sender (allow_missing) ids_head=%s",
                len(dropped), len(needed_sample_ids), dropped[:8],
            )
        n_recv = self._bounded(abort_key, plan, lambda: self._run_data_exchange_recv(rounds, cache_rx), barrier=barrier)
        self._n_exchanges += 1
        self._n_tensors_recv += n_recv
        result = {"tensors_recv": n_recv, "dropped_sample_ids": dropped}
        if token_ranges is not None:
            result["capture_slices"] = {
                op.sample_id: (op.token_range[0], op.shape[0])
                for op in plan
                if op.recv_rank == self.rank and op.token_range is not None
            }
        return result

    def close(self) -> None:
        """Tear down the NCCL comm + stateless PG. Idempotent.

        The caller must finish the active exchange before releasing its handles.
        """
        if self._closed:
            return
        self._closed = True
        self._stager = None
        if self._store_finalizer is not None:
            self._store_finalizer()
        # Setting to None lets the StatelessProcessGroup drop its TCPStore
        # promptly; NCCLLibrary teardown happens on GC of the comm.
        self.nccl = None
        self.pg = None

    def stats(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "rank": self.rank,
            "world_size": self.world_size,
            "n_exchanges": self._n_exchanges,
            "n_rounds": self._n_rounds,
            "n_tensors_sent": self._n_tensors_sent,
            "n_tensors_recv": self._n_tensors_recv,
            "n_missing_raises": self._n_missing_raises,
            "n_aborts": self._n_aborts,
            "n_slow_exchanges": self._n_slow_exchanges,
            "n_comm_rebuilds": self._n_comm_rebuilds,
            "closed": self._closed,
        }

    # ------------------------------------------------------------------
    # Phase A: manifest exchange
    # ------------------------------------------------------------------

    def _build_send_manifest(
        self,
        snapshot: dict[str, ChunkedCapture],
        *,
        cache_device: torch.device | None = None,
    ) -> _PerRankManifest:
        shapes = {}
        dtypes = {}
        for sid, tensor in snapshot.items():
            shapes[sid] = list(tensor.shape)
            dtypes[sid] = tensor.dtype
        stages = cache_device is not None and torch.device(cache_device) != self.device
        materialized_ids = (
            [sid for sid, capture in snapshot.items() if len(capture.chunks) > 1]
            if not stages and self.device.type == "cuda" else None
        )
        flattens = bool(materialized_ids)
        return _PerRankManifest(
            role="sender",
            rank=self.rank,
            held=list(shapes.keys()),
            shapes=shapes,
            dtypes=dtypes,
            supports_allow_missing=True,
            staging_bytes=self._round_budget() if stages or flattens else None,
            supports_staged_rounds=True,
            supports_token_ranges=True,
            supports_active_sender_budgets=True,
            materialized_ids=materialized_ids,
            supports_materialized_preflight=True,
            free_bytes=_device_free_bytes(self.device) if stages or flattens else None,
            exchange_token=uuid.uuid4().hex,
            comm_aborted=self._comm_aborted,
            supports_completion_barrier=True,
        )

    def _round_budget(self) -> int:
        if self.staging_bytes is not None:
            return self.staging_bytes
        # A staged send holds two rounds on the device at once (one on the wire, one copying in).
        free, _ = torch.cuda.mem_get_info(self.device)
        return max(free // 4, 1)

    def _build_recv_manifest(
        self,
        needed_sample_ids: Sequence[str],
        *,
        discard: bool = True,
        allow_missing: bool = False,
        token_ranges: Mapping[str, tuple[int, int]] | None = None,
    ) -> _PerRankManifest:
        return _PerRankManifest(
            role="receiver",
            rank=self.rank,
            needed=list(needed_sample_ids),
            discard=discard,
            allow_missing=allow_missing,
            supports_allow_missing=True,
            supports_staged_rounds=True,
            token_ranges=None if token_ranges is None else dict(token_ranges),
            supports_token_ranges=True,
            supports_active_sender_budgets=True,
            supports_materialized_preflight=True,
            exchange_token=uuid.uuid4().hex,
            comm_aborted=self._comm_aborted,
            supports_completion_barrier=True,
        )

    def _exchange_manifest(
        self, mine: _PerRankManifest,
    ) -> tuple[list[_TransferOp], set[str], list[list[_TransferOp]], str | None, bool]:
        """Phase A + Phase B: gather manifests, compute plan, raise if missing or unfit.

        Returns the plan, the tolerated missing set (empty unless every
        receiver needing a missing sid set ``allow_missing``), the plan
        split into the rounds Phase C runs, the abort key, and whether all
        ranks support the completion barrier.
        """
        try:
            all_manifests: list[_PerRankManifest] = self._store_call(
                lambda: self.pg.all_gather_obj(mine), timeout=self._setup_s,
            )
        except Exception as exc:
            # A rank that never sent its manifest: each blocking read already waited the store timeout.
            raise RouterReplayExchangeError("router-replay manifest exchange failed") from exc
        tokens = [m.exchange_token for m in all_manifests]
        # A peer without the failure path cannot watch, refuse or rebuild, so such a group runs as before.
        abort_key = f"router_replay/abort/{tokens[0]}" if all(tokens) else None
        plan, missing = _compute_plan(all_manifests)
        if len(missing) > 0 and not _missing_is_tolerated(all_manifests, missing):
            legacy_ranks = sorted(
                m.rank for m in all_manifests if not m.supports_allow_missing
            )
            if mine.allow_missing and len(legacy_ranks) > 0:
                logger.info(
                    "router-replay: allow_missing refused; ranks %s run a "
                    "planner without missing-sid tolerance", legacy_ranks[:16],
                )
            # Every rank raises identically (same input -> same missing set),
            # so the data collective never runs and no rank blocks.
            raise RouterReplayMissingError(sorted(missing))
        rounds = _plan_rounds(all_manifests, plan)
        unfit = _unfit_senders(all_manifests, rounds)
        if abort_key is not None and unfit:
            raise RouterReplayExchangeError("router-replay send refused before any transfer: " + "; ".join(unfit))
        if abort_key is not None and any(m.comm_aborted for m in all_manifests):
            self._rebuild_comm(abort_key)
        barrier = abort_key is not None and all(m.supports_completion_barrier for m in all_manifests)
        return plan, missing, rounds, abort_key, barrier

    # ------------------------------------------------------------------
    # Failure path: abort, watchdog, rebuild
    # ------------------------------------------------------------------

    def _store_call(self, call: Callable[[], Any], *, timeout: float | None = None) -> Any:
        """Bound store I/O; a timed-out group must be reinitialized."""
        result: dict[str, Any] = {}
        finished = threading.Event()
        requests = self._store_requests
        failed = self._store_failed

        def work() -> None:
            while (request := requests.get()) is not None:
                operation, completed, output = request
                try:
                    if failed.is_set():
                        raise RuntimeError(_STORE_UNREACHABLE)
                    output["value"] = operation()
                except Exception as exc:
                    output["error"] = exc
                finally:
                    completed.set()
                    del operation, completed, output, request

        with self._store_worker_lock:
            if self._store_failed.is_set():
                raise RuntimeError(_STORE_UNREACHABLE)
            if self._store_worker is None:
                self._store_worker = threading.Thread(
                    target=work, name=f"router-replay-store-{self.rank}", daemon=True,
                )
                self._store_worker.start()
                self._store_finalizer = weakref.finalize(self, requests.put, None)
            self._store_requests.put((call, finished, result))
        if not finished.wait(min(self._setup_s, _STORE_OP_TIMEOUT_S) if timeout is None else timeout):
            self._store_failed.set()
            raise TimeoutError(_STORE_UNREACHABLE)
        if "error" in result:
            self._store_failed.set()
            raise result["error"]
        return result["value"]

    def _published(self, abort_key: str | None) -> str | None:
        if abort_key is None or not self._store_call(lambda: self.pg.store.check([abort_key])):
            return None
        return self._store_call(lambda: self.pg.store.get(abort_key)).decode()

    def _publish(self, abort_key: str | None, reason: str) -> str:
        """Publish ``reason`` unless a peer published first; return the reason every rank raises with."""
        if abort_key is None:
            return reason
        try:
            return self._store_call(lambda: self.pg.store.compare_set(abort_key, "", reason)).decode()
        except Exception:  # Abort locally if the store is unavailable.
            return _STORE_UNREACHABLE

    def _abort(self, abort_key: str | None, reason: str) -> str:
        """Abort this rank's communicator once per exchange; NCCL's abort returns its blocked calls."""
        with self._abort_lock:
            if self._committed.is_set():
                return reason
            if self._abort_reason is None:
                self._abort_started.set()
                self._abort_reason = self._publish(abort_key, reason)
                self._comm_aborted = True
                self._n_aborts += 1
                logger.error("router-replay: rank %d aborting the exchange: %s", self.rank, self._abort_reason)
                self.nccl.destroy()
            return self._abort_reason

    def _watch(self, done: threading.Event, abort_key: str | None, deadline_s: float, max_bytes: int) -> None:
        start = time.monotonic()
        warned = False
        while not done.wait(_ABORT_POLL_S):
            elapsed = time.monotonic() - start
            if elapsed > deadline_s:
                self._abort(abort_key, (
                    f"rank {self.rank}: the data exchange exceeded its deadline of {deadline_s:.0f} s "
                    f"({self._setup_s:.0f} s + {max_bytes} B at {_FLOOR_BYTES_PER_S} B/s)"
                ))
                return
            try:
                published = self._published(abort_key)
            except Exception:  # Losing the store ends the exchange.
                self._abort(None, _STORE_UNREACHABLE)
                return
            if published is not None:
                self._abort(None, published)
                return
            if not warned and elapsed > deadline_s / 10:
                warned = True
                self._n_slow_exchanges += 1
                logger.warning(
                    "router-replay: rank %d data exchange still running after %.0f s (deadline %.0f s, %d B)",
                    self.rank, elapsed, deadline_s, max_bytes,
                )

    def _wait_for_completion(self) -> None:
        if self._abort_started.is_set() or self._abort_reason is not None:
            raise RouterReplayExchangeError(self._abort_reason or "router-replay exchange is aborting")
        token = torch.zeros(1, dtype=torch.int32, device=self.device)
        if self.nccl.all_reduce(token, out_tensor=token) is None:
            raise RouterReplayExchangeError("router-replay communicator is unavailable")
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        with self._abort_lock:
            if self._abort_reason is not None:
                raise RouterReplayExchangeError(self._abort_reason)
            self._committed.set()

    def _bounded(
        self, abort_key: str | None, plan: list[_TransferOp], run: Callable[[], int], *, barrier: bool = False,
    ) -> int:
        """Run Phase C; on a failure or stall, abort and raise ``RouterReplayExchangeError``.

        The deadline is the store timeout plus the bytes of the rank that
        moves the most at the floor rate; a peer's published failure is seen
        within ``_ABORT_POLL_S``. When all ranks support the completion barrier,
        none returns successfully until every rank has finished its transfers.
        """
        if abort_key is None:
            return run()
        moved: Counter[int] = Counter()
        for op in plan:
            moved[op.sender_rank] += op.nbytes
            moved[op.recv_rank] += op.nbytes
        max_bytes = max(moved.values(), default=0)
        deadline_s = self._setup_s + max_bytes / _FLOOR_BYTES_PER_S
        self._abort_reason = None
        self._abort_started.clear()
        self._committed.clear()
        done = threading.Event()
        watchdog = threading.Thread(
            target=self._watch, args=(done, abort_key, deadline_s, max_bytes),
            name=f"router-replay-watchdog-{self.rank}", daemon=True,
        )
        watchdog.start()
        try:
            n = run()
            if barrier:
                self._wait_for_completion()
        except Exception as exc:
            reason = self._abort(
                None if self._store_failed.is_set() else abort_key,
                f"rank {self.rank} failed: {type(exc).__name__}: {exc}",
            )
            raise RouterReplayExchangeError(reason) from exc
        finally:
            done.set()
            watchdog.join()
        if self._abort_reason is not None:
            raise RouterReplayExchangeError(self._abort_reason)
        return n

    def _rebuild_comm(self, abort_key: str) -> None:
        """Replace this rank's communicator; every rank does so at the exchange after an abort.

        Bounded by the store timeout: NCCL's blocking init cannot be aborted,
        so it runs in a daemon thread that is abandoned if it does not finish,
        and a communicator it builds after that is destroyed.
        """
        from vllm.distributed.utils import StatelessProcessGroup

        if not self._comm_aborted:
            self.nccl.destroy()
            self._comm_aborted = True
        # Its own key space: an abandoned build must not consume the next manifest's broadcast counters.
        pg = StatelessProcessGroup(
            self.rank, self.world_size, torch.distributed.PrefixStore(f"{abort_key}/rebuild", self.pg.store),
        )
        built: dict[str, Any] = {}
        handoff = threading.Lock()
        abandoned = False

        def build() -> None:
            try:
                comm = _new_communicator(pg, self.device)
            except Exception as exc:
                built["error"] = exc
                return
            with handoff:
                if not abandoned:
                    built["comm"] = comm
                    return
            comm.destroy()

        thread = threading.Thread(target=build, name=f"router-replay-rebuild-{self.rank}", daemon=True)
        thread.start()
        thread.join(self._setup_s)
        with handoff:
            abandoned = "comm" not in built
        if "comm" not in built:
            raise RouterReplayExchangeError(self._publish(abort_key, (
                f"rank {self.rank} could not rebuild its communicator within {self._setup_s:.0f} s: "
                f"{built.get('error')!r}"
            )))
        self.nccl = built["comm"]
        self._comm_aborted = False
        self._n_comm_rebuilds += 1
        logger.info("router-replay: rank %d rebuilt its communicator after an aborted exchange", self.rank)

    # ------------------------------------------------------------------
    # Phase C: data exchange
    # ------------------------------------------------------------------

    def _run_data_exchange_send(
        self,
        rounds: list[list[_TransferOp]],
        snapshot: dict[str, ChunkedCapture],
        budget: int | None = None,
        stage_from_host: bool | None = None,
        free_bytes: int | None = None,
    ) -> int:
        my_rounds = [[op for op in ops if op.sender_rank == self.rank] for ops in rounds]
        # Resolve tensors BEFORE opening any fuse so a stale-manifest miss
        # surfaces a clear error without touching NCCL.
        for ops in my_rounds:
            for op in ops:
                if op.sample_id not in snapshot:
                    raise RuntimeError(
                        f"router-replay: cache.get({op.sample_id!r}) failed during send "
                        f"despite manifest claim; snapshot is inconsistent"
                    )
        if stage_from_host is None:
            stage_from_host = budget is not None
        if stage_from_host and budget is not None and any(my_rounds):
            return self._send_staged(my_rounds, snapshot, budget, free_bytes)
        n_sent = 0
        for ops in my_rounds:
            # A TX cache on the NCCL device sends its tensors in place (a host
            # cache takes _send_staged); each round must stay alive until its sync.
            staged = []
            for op in ops:
                t = snapshot[op.sample_id].tensor(*(op.token_range or ()))
                staged.append((op, t.to(self.device).contiguous().view(torch.uint8)))
            # vLLM disables a communicator only after its abort finishes: post no round once an abort began.
            if self._abort_started.is_set() or self._abort_reason is not None:
                raise RouterReplayExchangeError(self._abort_reason or "router-replay exchange is aborting")
            # An empty group_start/group_end keeps every rank in step with the
            # NCCL barrier (PyNccl tolerates empty fuses).
            self.nccl.group_start()
            for op, t in staged:
                # Only negotiated slices may skip NCCL; older peers enqueue empty whole captures.
                if op.token_range is None or t.numel() > 0:
                    self.nccl.send(t, dst=op.recv_rank)
            self.nccl.group_end()
            if staged and self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            n_sent += len(staged)
            if staged:
                del t
            del staged
        self._n_rounds += len(rounds)
        if len(rounds) > 1:
            logger.info(
                "router-replay: sent %d tensor(s) in %d staged round(s) staging_bytes=%s",
                n_sent, len(rounds), self.staging_bytes,
            )
        return n_sent

    def _send_staged(
        self,
        my_rounds: list[list[_TransferOp]],
        snapshot: dict[str, ChunkedCapture],
        budget: int,
        free_bytes: int | None = None,
    ) -> int:
        """Send from a host cache: round k+1 is copied in through pinned chunks while round k is on the wire."""
        start = time.perf_counter()
        if self._stager is None:
            self._stager = _PinnedStager(self.device)
        try:
            nbytes = self._send_pipelined(my_rounds, snapshot, budget, free_bytes)
        finally:
            self._stager.release()  # an aborted send must not keep its staging memory either
        # Every staging buffer is released; give the memory back, as the engine on this GPU can grow
        # past its plan once it resumes.
        torch.cuda.empty_cache()
        n_sent = sum(len(ops) for ops in my_rounds)
        self._n_rounds += len(my_rounds)
        logger.info(
            "router-replay: sent %d tensor(s) in %d staged round(s) staging_bytes=%d bytes=%d seconds=%.3f",
            n_sent, len(my_rounds), budget, nbytes, time.perf_counter() - start,
        )
        return n_sent

    def _send_pipelined(
        self,
        my_rounds: list[list[_TransferOp]],
        snapshot: dict[str, ChunkedCapture],
        budget: int,
        free_bytes: int | None = None,
    ) -> int:
        send_stream = torch.cuda.current_stream(self.device)
        sizes = [sum(op.nbytes for op in ops) for ops in my_rounds]
        previous_sent = None
        for k, ops in enumerate(my_rounds):
            if self._abort_started.is_set() or self._abort_reason is not None:
                raise RouterReplayExchangeError(self._abort_reason or "router-replay exchange is aborting")
            # Each op's chunks are staged back to back, so the op leaves as one contiguous run of bytes.
            sources = [piece.reshape(-1) for op in ops for piece in self._wire_pieces(snapshot, op)]
            # Round k reuses round k-2's slot; the previous iteration waited for round k-2 to leave the wire.
            buf, ready = self._stager.stage(sources, send_stream, slot=k % 2)
            send_stream.wait_event(ready)
            if self._abort_started.is_set() or self._abort_reason is not None:
                raise RouterReplayExchangeError(self._abort_reason or "router-replay exchange is aborting")
            self.nccl.group_start()
            at = 0
            for op in ops:
                end = at + op.nbytes
                if op.token_range is None or end > at:
                    self.nccl.send(buf[at:end].view(op.wire_shape), dst=op.recv_rank, stream=send_stream)
                at = end
            self.nccl.group_end()
            if k + 2 < len(my_rounds) and sizes[k + 2] > self._stager.capacity(k % 2):
                self._stager.drop(k % 2)  # round k+2 outgrows this slot: free it behind round k, as before
            del buf  # Queue the allocator's record_stream event before marking this round complete.
            sent = torch.cuda.Event()
            sent.record(send_stream)
            if previous_sent is not None:
                previous_sent.synchronize()  # round k-1 is off the wire, so the next stage can reuse its memory
            previous_sent = sent
            live_limit = min(2 * budget, free_bytes) if free_bytes is not None else 2 * budget
            held = self._stager.capacity(k % 2)
            needed = max(self._stager.capacity((k + 1) % 2), sizes[k + 1]) if k + 1 < len(my_rounds) else 0
            if held + needed > live_limit:
                sent.synchronize()  # the two slots do not fit the limit together: free round k's first
                self._stager.drop(k % 2)
        previous_sent.synchronize()
        return sum(sizes)

    @staticmethod
    def _wire_pieces(snapshot: dict[str, ChunkedCapture], op: _TransferOp) -> list[torch.Tensor]:
        capture = snapshot[op.sample_id]
        start, end = op.token_range or (0, capture.shape[0])
        return [piece.view(torch.uint8) for piece in capture.rows(start, end)]

    def _run_data_exchange_recv(
        self,
        rounds: list[list[_TransferOp]],
        cache_rx: RouterReplayCacheRX,
    ) -> int:
        n_recv = 0
        for ops in rounds:
            dests = [
                (op, torch.empty(op.transfer_shape, dtype=op.dtype, device=self.device))
                for op in ops
                if op.recv_rank == self.rank
            ]
            if self._abort_started.is_set() or self._abort_reason is not None:
                raise RouterReplayExchangeError(self._abort_reason or "router-replay exchange is aborting")
            self.nccl.group_start()
            for op, dest in dests:
                if op.token_range is None or dest.numel() > 0:
                    self.nccl.recv(dest.view(torch.uint8), src=op.sender_rank)
            self.nccl.group_end()
            if dests:
                # Sync so subsequent cache.put copies observe fully-landed data.
                torch.cuda.current_stream(self.device).synchronize()
            for op, dest in dests:
                cache_rx.put(op.sample_id, dest)
            n_recv += len(dests)
        self._n_rounds += len(rounds)
        return n_recv


def init_router_replay_group(
    *,
    role: Role,
    master_addr: str,
    master_port: int,
    rank: int,
    world_size: int,
    device: torch.device | int | str,
    is_server: bool | None = None,
    staging_bytes: int | None = None,
) -> RouterReplayGroup:
    """Bootstrap a per-joint-job NCCL communicator + stateless PG.

    Mirrors weight_sync's stateless_init_nccl (same TCPStore + PG;
    identical failure modes). Returns once the NCCL handshake completes.

    Gateway-set rank layout: receivers occupy ``0..num_training_workers - 1``
    and senders the rest. ``role`` here is just this rank's local role.
    """
    from arctic_platform.inference.server.weight_sync.utils import stateless_init_nccl

    if isinstance(device, (int, str)):
        device_t = torch.device(device if isinstance(device, str) else f"cuda:{device}")
    else:
        device_t = device

    nccl = stateless_init_nccl(
        master_addr,
        master_port,
        rank,
        world_size,
        device_t,
        is_server=is_server,
    )
    pg = nccl.group  # StatelessProcessGroup stored on the comm by PyNccl init
    if pg is None:
        raise RuntimeError(
            "router-replay: PyNcclCommunicator.group is None — "
            "stateless bootstrap did not attach a process group"
        )
    return RouterReplayGroup(
        role=role,
        rank=rank,
        world_size=world_size,
        pg=pg,
        nccl=nccl,
        device=device_t,
        staging_bytes=staging_bytes,
    )
