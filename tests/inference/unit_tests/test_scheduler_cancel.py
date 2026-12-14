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

"""A caller that stops waiting on a dispatched generate stops the worker's engine request.

Real Ray, the real Scheduler and the real ``InferenceWorker.generate`` with its router-replay TX cache; only the vLLM
engine is replaced, by one that aborts its request when the awaiting coroutine is cancelled, as ``AsyncLLM.generate``
does.
"""

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import ray
import torch

from arctic_platform.inference.server.router_replay import RouterReplayCacheTX
from arctic_platform.inference.server.scheduler import Scheduler
from arctic_platform.inference.server.worker import InferenceWorker, WorkerLifecycleState

PROMPT = [1, 2, 3]
TOKENS = [7, 8]
REPLAY_ID = "rr1:attempt-1"
PARAMS = {"dss_sample_id": "trajectory-1", "dss_router_replay_id": REPLAY_ID, "max_tokens": len(TOKENS)}


class _Engine:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.aborted = []

    async def generate(self, prompt, params, request_id, **kwargs):
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.aborted.append(request_id)
            raise
        yield SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            num_cached_tokens=0,
            prompt_logprobs=None,
            metrics=None,
            routed_experts=np.ones((len(PROMPT) + len(TOKENS) - 1, 2, 2), dtype=np.uint8),
            outputs=[SimpleNamespace(text="ok", token_ids=TOKENS, finish_reason="stop", logprobs=None)],
        )


class _EngineWorker(InferenceWorker.__ray_metadata__.modified_class):
    def __init__(self):
        super().__init__()
        self.state = WorkerLifecycleState.READY
        self.llm = _Engine()
        self._router_replay_tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    async def wait_started(self):
        await self.llm.started.wait()

    async def release(self):
        self.llm.release.set()

    async def observed(self):
        return {"aborted": len(self.llm.aborted), "held": self._router_replay_tx.held_sample_ids()}


@pytest.fixture(scope="module", autouse=True)
def local_ray():
    assert not ray.is_initialized(), "Run these tests in a separate pytest process"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTHONPATH", str(Path(__file__).parent), prepend=os.pathsep)
        ray.init(
            address="local",
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            _node_ip_address="127.0.0.1",
            object_store_memory=80 * 1024 * 1024,
        )
        try:
            yield
        finally:
            ray.shutdown()


@pytest.fixture
def worker():
    actor = ray.remote(num_cpus=0)(_EngineWorker).remote()
    yield actor
    ray.kill(actor)


async def _settled(worker, done):
    for _ in range(200):
        observed = await worker.observed.remote()
        if done(observed):
            return observed
        await asyncio.sleep(0.05)
    return observed


def _run(scenario):
    asyncio.run(asyncio.wait_for(scenario(), timeout=60))


@pytest.mark.parametrize("skip_weight_update", [False, True], ids=["decoding", "weight-skip"])
def test_cancel_while_running_aborts_the_engine_request_and_stores_no_capture(worker, caplog, skip_weight_update):
    async def scenario():
        scheduler = Scheduler([worker], 8)
        future = scheduler.submit(list(PROMPT), dict(PARAMS))
        await worker.wait_started.remote()
        if skip_weight_update:
            assert scheduler.cancel_worker_inflight(0) == 1
        future.cancel()
        await _settled(worker, lambda observed: observed["aborted"])
        await worker.release.remote()  # an engine request still running would now finish and store its capture
        await asyncio.sleep(0.5)
        assert await worker.observed.remote() == {"aborted": 1, "held": []}
        await scheduler.drain()
        assert "generate failed" not in caplog.text

    _run(scenario)


def test_worker_failure_is_logged_if_caller_cancels_before_done_callback(caplog):
    async def scenario():
        completion = asyncio.get_running_loop().create_future()
        worker = Mock()
        worker.generate.remote.return_value.as_future.return_value = completion
        scheduler = Scheduler([worker], 8)
        caller = scheduler.submit(list(PROMPT), dict(PARAMS))
        completion.set_exception(ValueError("router-replay capture length mismatch"))
        caller.cancel()
        await scheduler.drain()
        assert "generate failed for request 0: ValueError: router-replay capture length mismatch" in caplog.text

    _run(scenario)


def test_cancel_after_the_capture_is_stored_keeps_it(worker):
    async def scenario():
        future = Scheduler([worker], 8).submit(list(PROMPT), dict(PARAMS))
        await worker.wait_started.remote()
        await worker.release.remote()
        await _settled(worker, lambda observed: observed["held"])
        future.cancel()
        await asyncio.sleep(0.5)
        assert await worker.observed.remote() == {"aborted": 0, "held": [REPLAY_ID]}

    _run(scenario)


def test_uncancelled_request_completes_and_stores_its_capture(worker):
    async def scenario():
        future = Scheduler([worker], 8).submit(list(PROMPT), dict(PARAMS))
        await worker.wait_started.remote()
        await worker.release.remote()
        result = await future
        assert result["token_ids"] == TOKENS
        assert result["router_replay"]["replay_id"] == REPLAY_ID
        assert await worker.observed.remote() == {"aborted": 0, "held": [REPLAY_ID]}

    _run(scenario)
