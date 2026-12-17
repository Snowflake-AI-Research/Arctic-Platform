# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Router replay: the training rows of a step, matched to the sampler captures they replay.

Every generation of the token route carries a replay id unique to the request
(``dss_router_replay_id``, ``rr1:...``) and the id of its trajectory (``dss_sample_id``). The
sampler captures the MoE routing of the request's prompt and completion under the replay id and
returns its record of the capture (the result's ``router_replay`` marker). A forward-backward
row names the capture it replays (``rr_sample_ids``) with that record (``rr_replay_meta``), and
Cortex admits it only when the row's tokens are exactly the capture's prompt plus completion;
the routing is dropped once used (``rr_discard``) or discarded (``router-replay-discard``).

The turns of one rollout share its session (``X-Session-ID``, one per prime-rl rollout). When a
turn's prompt extends the previous turn's prompt and completion, it continues that turn's
trajectory and names the previous capture as its prefix (``dss_router_replay_prefix_id``): the
sampler forces the prefix's recorded routes while it prefills, and the new capture is the prefix
capture plus the new rows. A row, the prompt and completion of a branch's last turn, then replays
every token with the routing of the turn that sampled it, as prime-rl's own router replay does.
The prefix capture is superseded and discarded. A prompt that does not extend the previous turn
(the rollout branched, e.g. after its context was rewritten) starts a new trajectory and keeps the
previous capture for the earlier branch's row.

A capture no row trained within the horizon (evals, filtered, failed or too off-policy rollouts)
is discarded by age.
"""

import hashlib
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

REPLAY_ID_PREFIX = "rr1:"
TRAJECTORY_ID_PREFIX = "prl-"
REPLAY_MARKER_KEY = "router_replay"
# The marker fields Cortex checks a row's capture against (``rr_replay_meta``).
REPLAY_META_FIELDS = (
    "sample_id",
    "replay_id",
    "trajectory_id",
    "request_id",
    "replica",
    "prompt_len",
    "generation_len",
    "capture_len",
)


def fingerprint(token_ids: Sequence[int] | np.ndarray) -> bytes:
    return hashlib.blake2b(np.asarray(token_ids, dtype=np.int64).tobytes(), digest_size=16).digest()


def replay_meta(result: dict[str, Any], replay_id: str, prompt_len: int, completion_len: int) -> dict[str, Any]:
    """The sampler's record of a generation's capture, as a row sends it back. Raises ValueError when
    the result carries none, or one that does not cover the request's prompt plus completion."""
    marker = result.get(REPLAY_MARKER_KEY)
    if not isinstance(marker, dict):
        raise ValueError(f"the sampler returned no {REPLAY_MARKER_KEY!r} record for {replay_id}")
    if marker.get("replay_id") != replay_id:
        raise ValueError(f"the sampler recorded {marker.get('replay_id')!r} for request {replay_id}")
    expected = (prompt_len, completion_len, prompt_len + completion_len - 1)
    recorded = tuple(marker.get(key) for key in ("prompt_len", "generation_len", "capture_len"))
    if recorded != expected:
        raise ValueError(
            f"the sampler's capture of {replay_id} has (prompt_len, generation_len, capture_len) {recorded}, "
            f"expected {expected}"
        )
    return {key: marker.get(key) for key in REPLAY_META_FIELDS}


@dataclass(frozen=True)
class Turn:
    """The replay ids of one generation request."""

    replay_id: str
    trajectory_id: str
    prefix_id: str | None
    """The capture the request continues, else None (the trajectory's first turn)."""
    session: str | None


@dataclass
class Capture:
    replay_id: str
    fingerprint: bytes
    length: int
    step: int
    meta: dict[str, Any]


@dataclass
class _Chain:
    trajectory_id: str
    last: str
    """The replay id of the trajectory's latest capture."""


class RouterReplayLedger:
    """The sampler captures that rows may still replay, until a row trains or discards them."""

    def __init__(self, horizon: int) -> None:
        self.horizon = horizon
        self.captures: dict[str, Capture] = {}
        self.by_tokens: dict[bytes, deque[str]] = {}
        self.sessions: dict[str, _Chain] = {}
        self.discarded: list[str] = []
        self.prefix_misses = 0
        self.missing_records = 0

    def start(self, prompt_ids: Sequence[int], session: str | None) -> Turn:
        """The ids of a generation of ``prompt_ids`` about to be sent for ``session``."""
        replay_id = f"{REPLAY_ID_PREFIX}{uuid.uuid4().hex}"
        chain = self.sessions.get(session) if session is not None else None
        parent = self.captures.get(chain.last) if chain is not None else None
        if (
            parent is not None
            and parent.length <= len(prompt_ids)
            and fingerprint(prompt_ids[: parent.length]) == parent.fingerprint
        ):
            return Turn(replay_id, chain.trajectory_id, parent.replay_id, session)
        return Turn(replay_id, f"{TRAJECTORY_ID_PREFIX}{uuid.uuid4().hex}", None, session)

    def record(
        self,
        turn: Turn,
        prompt_ids: Sequence[int],
        completion_ids: Sequence[int],
        meta: dict[str, Any],
        *,
        step: int,
        prefix_len: int | None = None,
    ) -> None:
        """The generation of ``turn`` completed under policy v{step}, and the sampler captured it.
        ``prefix_len`` is the length of the prefix capture the sampler reused (0: it did not find it)."""
        tokens = fingerprint([*prompt_ids, *completion_ids])
        self.captures[turn.replay_id] = Capture(
            turn.replay_id, tokens, len(prompt_ids) + len(completion_ids), step, meta
        )
        self.by_tokens.setdefault(tokens, deque()).append(turn.replay_id)
        if turn.prefix_id is not None:
            if prefix_len == 0:
                self.prefix_misses += 1
            if turn.prefix_id in self.captures:
                self._drop(turn.prefix_id)
        if turn.session is not None:
            self.sessions[turn.session] = _Chain(turn.trajectory_id, turn.replay_id)

    def forget(self, turn: Turn) -> None:
        """A generation that failed or was cancelled; the sampler may or may not hold its capture."""
        if turn.replay_id in self.captures:
            self._drop(turn.replay_id)
        else:
            self.discarded.append(turn.replay_id)

    def match(self, rows: Sequence[np.ndarray]) -> list[Capture | None]:
        """The capture each row replays, by its tokens; None for a row no capture covers.
        A matched capture leaves the ledger: Cortex drops its routing once the row trains."""
        matched = []
        for row in rows:
            ids = self.by_tokens.get(fingerprint(row))
            if not ids:
                matched.append(None)
                continue
            replay_id = ids.popleft()
            if not ids:
                del self.by_tokens[self.captures[replay_id].fingerprint]
            matched.append(self.captures.pop(replay_id))
        return matched

    def take_discards(self, step: int | None = None) -> list[str]:
        """The ids to discard: superseded and failed captures, and, once policy v{step} trained,
        captures older than the horizon."""
        if step is not None:
            for replay_id, capture in list(self.captures.items()):
                if capture.step <= step - self.horizon:
                    self._drop(replay_id)
            self.sessions = {session: chain for session, chain in self.sessions.items() if chain.last in self.captures}
        discarded, self.discarded = self.discarded, []
        return discarded

    def take_all(self) -> list[str]:
        """Every id the sampler may still hold routing for: the run is done."""
        for replay_id in list(self.captures):
            self._drop(replay_id)
        self.sessions.clear()
        discarded, self.discarded = self.discarded, []
        return discarded

    def _drop(self, replay_id: str) -> None:
        capture = self.captures.pop(replay_id)
        ids = self.by_tokens.get(capture.fingerprint)
        if ids is not None:
            ids.remove(replay_id)
            if not ids:
                del self.by_tokens[capture.fingerprint]
        self.discarded.append(replay_id)
