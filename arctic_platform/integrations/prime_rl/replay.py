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

"""Router replay: the training rows of a step, matched to the sampler generations they replay.

The Cortex sampler captures the MoE routing of every generation that carries a sample id
(``dss_sample_id``), for its prompt and its completion. A forward-backward row names the
generation it replays (``rr_sample_ids``) and Cortex admits it only when the row's tokens are
exactly that generation's prompt plus completion; the routing is dropped once used
(``rr_discard``) or discarded (``router-replay-discard``).

A training row is one branch of a rollout: the prompt and completion of its last turn. The
worker gives every generation of the token route an id and indexes it by those tokens, so a
row replays the generation of its last turn. Earlier turns of a multi-turn branch are part of
that turn's prompt, so the row replays their tokens with the routing the sampler computed when
it prefilled the last prompt, where prime-rl's own replay keeps each token's routing from the
turn that sampled it. Their own generations train no row: a turn is discarded when the next
turn of its session (``X-Session-ID``) extends it, and any generation no row trained within
the horizon (evals, filtered, failed or off-policy rollouts) is discarded by age.
"""

import hashlib
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SAMPLE_ID_PREFIX = "prl-"


def fingerprint(token_ids: Sequence[int] | np.ndarray) -> bytes:
    return hashlib.blake2b(np.asarray(token_ids, dtype=np.int64).tobytes(), digest_size=16).digest()


@dataclass
class _Generation:
    fingerprint: bytes
    length: int
    step: int


class RouterReplayLedger:
    """The sampler generations whose routing Cortex holds, until a row trains or discards them."""

    def __init__(self, horizon: int) -> None:
        self.horizon = horizon
        self.generations: dict[str, _Generation] = {}
        self.by_tokens: dict[bytes, deque[str]] = {}
        self.last_turn: dict[str, str] = {}
        self.discarded: list[str] = []

    def new_id(self) -> str:
        return f"{SAMPLE_ID_PREFIX}{uuid.uuid4().hex}"

    def record(
        self, sample_id: str, prompt_ids: list[int], completion_ids: list[int], *, step: int, session: str | None
    ) -> None:
        """A generation of policy v{step} completed. When the previous generation of ``session`` is a
        prefix of this prompt, it is an earlier turn of the same branch, and no row replays it."""
        if session is not None:
            previous = self.last_turn.get(session)
            if previous is not None and previous in self.generations:
                earlier = self.generations[previous]
                if (
                    earlier.length <= len(prompt_ids)
                    and fingerprint(prompt_ids[: earlier.length]) == earlier.fingerprint
                ):
                    self._drop(previous)
            self.last_turn[session] = sample_id
        tokens = fingerprint([*prompt_ids, *completion_ids])
        self.generations[sample_id] = _Generation(tokens, len(prompt_ids) + len(completion_ids), step)
        self.by_tokens.setdefault(tokens, deque()).append(sample_id)

    def forget(self, sample_id: str) -> None:
        """A generation that failed, whose id the sampler may or may not hold."""
        if sample_id in self.generations:
            self._drop(sample_id)
        else:
            self.discarded.append(sample_id)

    def match(self, rows: Sequence[np.ndarray]) -> list[str | None]:
        """The generation each row replays, by its tokens; None for a row no generation produced.
        A matched generation leaves the ledger: Cortex drops its routing once the row trains."""
        matched = []
        for row in rows:
            ids = self.by_tokens.get(fingerprint(row))
            if not ids:
                matched.append(None)
                continue
            sample_id = ids.popleft()
            if not ids:
                del self.by_tokens[self.generations[sample_id].fingerprint]
            del self.generations[sample_id]
            matched.append(sample_id)
        return matched

    def take_discards(self, step: int) -> list[str]:
        """The ids to discard once policy v{step} trained: superseded turns, and generations older than the horizon."""
        for sample_id, generation in list(self.generations.items()):
            if generation.step <= step - self.horizon:
                self._drop(sample_id)
        self.last_turn = {session: turn for session, turn in self.last_turn.items() if turn in self.generations}
        discarded, self.discarded = self.discarded, []
        return discarded

    def take_all(self) -> list[str]:
        """Every id the sampler may still hold routing for: the run is done."""
        for sample_id in list(self.generations):
            self._drop(sample_id)
        self.last_turn.clear()
        discarded, self.discarded = self.discarded, []
        return discarded

    def _drop(self, sample_id: str) -> None:
        generation = self.generations.pop(sample_id)
        ids = self.by_tokens.get(generation.fingerprint)
        if ids is not None:
            ids.remove(sample_id)
            if not ids:
                del self.by_tokens[generation.fingerprint]
        self.discarded.append(sample_id)
