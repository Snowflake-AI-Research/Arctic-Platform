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

"""``engine_builder.build_engine``: the three steps, their order, and the retry contract.

These run on CPU: the steps, or the engine-args and engine constructors, are
replaced with fakes, so no vLLM config or GPU is needed. The real build is
covered by ``test_engine_build_snapshots.py`` on a GPU host.
"""

import asyncio
from types import SimpleNamespace

import pytest

from arctic_platform.inference.server import engine_builder


def _record(calls, name, result=None):
    def step(*args, **kwargs):
        calls.append((name, args, kwargs))
        return result

    return step


def test_build_engine_runs_prepare_start_finish_in_order(monkeypatch):
    calls = []

    async def start(prepared, **kwargs):
        calls.append(("start", (prepared,), kwargs))
        return "started"

    async def finish(started):
        calls.append(("finish", (started,), {}))
        return "finished"

    monkeypatch.setattr(engine_builder, "_prepare", _record(calls, "prepare", result="prepared"))
    monkeypatch.setattr(engine_builder, "_start", start)
    monkeypatch.setattr(engine_builder, "_finish", finish)

    result = asyncio.run(engine_builder.build_engine({"model": "m"}))

    assert [name for name, _, _ in calls] == ["prepare", "start", "finish"]
    assert calls[0][1] == ({"model": "m"},)
    assert calls[1][1] == ("prepared",)
    assert calls[2][1] == ("started",)
    assert result == "finished"


def test_build_engine_passes_extra_env_to_prepare(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_builder, "_prepare", _record(calls, "prepare", result="prepared"))

    async def start(prepared, **kwargs):
        return "started"

    async def finish(started):
        return started

    monkeypatch.setattr(engine_builder, "_start", start)
    monkeypatch.setattr(engine_builder, "_finish", finish)

    asyncio.run(engine_builder.build_engine({"model": "m"}, extra_env={"ARCTIC_INFERENCE_ENABLED": "1"}))

    assert calls[0][2] == {"extra_env": {"ARCTIC_INFERENCE_ENABLED": "1"}}


def test_start_retries_only_on_address_in_use(monkeypatch):
    attempts = []

    def create_engine_args(kwargs, **_):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise RuntimeError("EADDRINUSE: address already in use")
        return _FakeEngineArgs()

    monkeypatch.setattr(engine_builder, "_create_async_engine_args", create_engine_args)
    monkeypatch.setattr(engine_builder, "_resolve_chat_mode", lambda *_: (None, False))
    monkeypatch.setenv("ARCTIC_VLLM_ENGINE_STARTUP_RETRY_BASE_S", "0")
    failed = []
    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m"}, arctic_enabled=False)

    started = asyncio.run(engine_builder._start(
        prepared, start=lambda vllm_config: _FakeLLM(), after_failed_attempt=lambda: failed.append(True),
    ))

    assert len(attempts) == 2
    assert failed == [True]
    assert isinstance(started.llm, _FakeLLM)


@pytest.mark.parametrize("error, retry", [
    (RuntimeError("CUDA out of memory"), True),
    (RuntimeError("EADDRINUSE: address already in use"), False),
])
def test_start_raises_the_first_failure_it_does_not_retry(monkeypatch, error, retry):
    attempts = []

    def create_engine_args(kwargs, **_):
        attempts.append(kwargs)
        raise error

    monkeypatch.setattr(engine_builder, "_create_async_engine_args", create_engine_args)
    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m"}, arctic_enabled=False)

    with pytest.raises(RuntimeError, match=str(error)):
        asyncio.run(engine_builder._start(prepared, start=lambda vllm_config: _FakeLLM(), retry=retry))
    assert len(attempts) == 1


def test_start_awaits_an_async_start_and_runs_before_start_first(monkeypatch):
    order = []
    monkeypatch.setattr(engine_builder, "_create_async_engine_args", lambda kwargs, **_: _FakeEngineArgs())
    monkeypatch.setattr(engine_builder, "_resolve_chat_mode", lambda *_: (None, False))

    async def start(vllm_config):
        order.append("start")
        return _FakeLLM()

    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m"}, arctic_enabled=False)
    started = asyncio.run(engine_builder._start(
        prepared, start=start, before_start=lambda kwargs, vllm_config: order.append(("before_start", kwargs)),
    ))

    assert order == [("before_start", {"model": "m"}), "start"]
    assert isinstance(started.llm, _FakeLLM)


def test_finish_loads_checkpoint_lora_only_when_a_path_is_given(monkeypatch):
    loaded = []

    async def load_lora(llm, lora_path):
        loaded.append(lora_path)
        return engine_builder._CheckpointLora(int_id=1, name="default", is_3d=False)

    monkeypatch.setattr(engine_builder, "_load_checkpoint_lora", load_lora)
    started = engine_builder._StartedEngine(
        llm=_FakeLLM(), vllm_config=_FakeVllmConfig(), chat_model=None, chat_only_reasoner=False,
        reasoning_parser_name=None, lora_adapter_path=None,
    )
    assert asyncio.run(engine_builder._finish(started)).checkpoint_lora is None
    assert loaded == []

    started.lora_adapter_path = "/adapters/a"
    built = asyncio.run(engine_builder._finish(started))
    assert loaded == ["/adapters/a"]
    assert built.checkpoint_lora.int_id == 1


class _FakeEngineArgs:
    def create_engine_config(self):
        return _FakeVllmConfig()


class _FakeVllmConfig:
    model_config = SimpleNamespace(skip_tokenizer_init=True, use_mla=False, architecture="Qwen3ForCausalLM")
    structured_outputs_config = SimpleNamespace(reasoning_parser=None, enable_in_reasoning=False)


class _FakeLLM:
    pass
