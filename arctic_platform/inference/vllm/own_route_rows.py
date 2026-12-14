# Copyright 2026 Snowflake Inc.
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

"""Return, for every position a request computes, the routed experts it computed that position with.

The routed-experts store keeps one payload per prefix-cache block key: the first one written while the key is held.
A request that computes a block another computation already wrote (a hit shorter than the cached prefix, a recompute
after eviction or preemption, an identical prompt prefilled alongside) publishes its rows under the same key and the
store keeps the earlier payload. When the request's output spans earlier steps, or starts below its hit, the worker
connector reads the output back from the store, so the request reported the other computation's experts for blocks
it computed itself.

The buffer stages the request's rows starting at the model runner's ``num_computed_tokens`` for its first step
in an admission: the effective forward start the scheduler admitted it with (its local and external hit, less any
prefix replay, whose positions the forward executes again). The store supplies the positions before that start and
the stage supplies every position the request executes.
"""

from functools import cache

import numpy as np
from vllm.distributed.aux_output_connector.connector import AuxRequestOutput
from vllm.distributed.aux_output_connector.routed_experts import RoutedExpertsBuffer
from vllm.distributed.aux_output_connector import worker as worker_module

from arctic_platform.inference.patching import ArcticPatch

AuxOutputWorkerConnector = getattr(
    worker_module, "InlineAuxOutputWorkerConnector", worker_module.AuxOutputWorkerConnector
)


class _OwnRows:
    """A request's computed rows not yet emitted, contiguous from ``start``."""

    def __init__(self, start: int):
        self.start = start
        self.rows: list[np.ndarray] = []


class RoutedExpertsBufferOwnRowsPatch(ArcticPatch[RoutedExpertsBuffer]):
    _orig_init = RoutedExpertsBuffer.__init__
    _orig_capture = RoutedExpertsBuffer.capture
    _orig_discard = RoutedExpertsBuffer.discard
    _orig_reset = RoutedExpertsBuffer.reset

    def __init__(self, *args, **kwargs):
        self._orig_init(*args, **kwargs)
        self._own: dict = {}

    def capture(self, request_id, token_start, rows):
        # The connector supplies contiguous accepted rows within an admission.
        self._own.setdefault(request_id, _OwnRows(token_start)).rows.append(np.array(rows))
        return self._orig_capture(request_id, token_start, rows)

    def own_output(self, request_id, output: AuxRequestOutput) -> AuxRequestOutput:
        """``output`` with the request's own rows at the positions it computed; those rows leave the stage."""
        # The worker emits through capture_cursor, including the current step.
        own = self._own.pop(request_id)
        if len(own.rows) == 1 and output.token_start >= own.start:
            return output
        parts = [output.rows[: max(own.start - output.token_start, 0)]]
        skip = max(output.token_start - own.start, 0)
        for chunk in own.rows:
            parts.append(chunk[skip:])
            skip = max(skip - len(chunk), 0)
        return AuxRequestOutput(output.token_start, np.concatenate(parts))

    def discard(self, request_id):
        self._own.pop(request_id, None)
        return self._orig_discard(request_id)

    def reset(self):
        self._own.clear()
        return self._orig_reset()


class AuxOutputWorkerOwnRowsPatch(ArcticPatch[AuxOutputWorkerConnector]):
    _orig_commit_output = AuxOutputWorkerConnector._commit_output
    _orig_close = AuxOutputWorkerConnector.close

    def _commit_output(self, pending):
        outputs = self._orig_commit_output(pending)
        return {request_id: self._buffer.own_output(request_id, output) for request_id, output in outputs.items()}

    def close(self):
        try:
            self._orig_close()
        finally:
            if self._buffer is not None:
                self._buffer._own.clear()


@cache
def ensure_own_route_rows() -> None:
    RoutedExpertsBufferOwnRowsPatch.apply_patch()
    AuxOutputWorkerOwnRowsPatch.apply_patch()
