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

"""Opt-in real-engine LocalStreams: one engine from build_engine in this process, no Ray.

ARCTIC_TEST_MODEL_PATH must point at a Qwen3 checkpoint (e.g. Qwen3-0.6B).
"""

import asyncio
import os
from pathlib import Path
from uuid import uuid4

import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get("ARCTIC_RUN_GPU_TESTS") != "1",
        reason="Set ARCTIC_RUN_GPU_TESTS=1 in an authorized GPU environment",
    ),
]

COUNT = "Count from one upwards:"


def model_directory():
    model_path = os.environ.get("ARCTIC_TEST_MODEL_PATH")
    assert model_path, "Set ARCTIC_TEST_MODEL_PATH to pre-downloaded model weights"
    assert Path(model_path).is_absolute() and Path(model_path).is_dir()
    return model_path


async def with_local_streams(check):
    from arctic_platform.inference.server.config import ModelConfig
    from arctic_platform.inference.server.engine_builder import build_engine
    from arctic_platform.inference.server.local_streams import LocalStreams
    import ray
    import torch

    assert torch.cuda.is_available(), "A supported CUDA GPU is required"
    config = ModelConfig(
        model=model_directory(),
        tensor_parallel_size=1,
        max_model_len=2048,
        max_num_seqs=4,
        gpu_memory_utilization=0.5,
        trust_remote_code=False,
    )
    built = await asyncio.wait_for(
        build_engine(config.to_engine_kwargs(), extra_env=dict(config.extra_env)), timeout=300
    )
    try:
        assert not ray.is_initialized()
        await asyncio.wait_for(check(LocalStreams(built), built.llm), timeout=120)
    finally:
        built.llm.shutdown()


async def read_all(stream):
    events = []
    async with stream:
        async for event in stream:
            events.append(event)
            if event["type"] in ("completed", "terminal_error"):
                break
    return events


async def until_idle(llm):
    for _ in range(100):
        if llm.get_num_unfinished_requests() == 0:
            return 0
        await asyncio.sleep(0.1)
    return llm.get_num_unfinished_requests()


def test_a_chat_stream_completes():
    from arctic_platform.inference.server.chat import ChatPrompt

    async def check(local, llm):
        prompt = ChatPrompt([{"role": "user", "content": "Name a colour."}], reasoning_effort="none")
        events = await read_all(local.stream_generate(uuid4().hex, prompt, {"temperature": 0.0, "max_tokens": 64}))
        assert events[-1]["type"] == "completed", events[-1]
        assert [e["sequence"] for e in events] == list(range(len(events)))
        assert local.streaming_status() == {"active_sessions": 0, "cleanup_failed": False, "engine_dead": False}

    asyncio.run(with_local_streams(check))


def test_an_abort_mid_stream_stops_the_engine_request():
    async def check(local, llm):
        request_id = uuid4().hex
        stream = local.stream_generate(request_id, COUNT, {"max_tokens": 1024})
        first = await stream.__anext__()
        assert first["type"] == "delta"
        assert await local.abort(request_id) == {"status": "aborted"}
        assert await until_idle(llm) == 0
        assert not local.streaming_status()["cleanup_failed"]
        followup = await read_all(local.stream_generate(uuid4().hex, "Hello", {"max_tokens": 8}))
        assert followup[-1]["type"] == "completed"

    asyncio.run(with_local_streams(check))


def test_a_slow_reader_gets_the_unread_output_merged():
    async def check(local, llm):
        stream = local.stream_generate(uuid4().hex, COUNT, {"temperature": 0.0, "max_tokens": 256})
        async with stream:
            first = await stream.__anext__()
            assert first["type"] == "delta"
            # Nothing is buffered here: vLLM holds what the engine generates meanwhile.
            await asyncio.sleep(2)
            second = await stream.__anext__()
            assert second["type"] == "delta"
            assert len(second["token_ids"]) > 1
        assert await until_idle(llm) == 0

    asyncio.run(with_local_streams(check))
