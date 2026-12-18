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

"""``LocalStreams``: the worker's generation, read in-process with ``ClientStream``'s contract."""

import asyncio
import os
import sys
import time
import types
from types import SimpleNamespace

import pytest

from cpu_support import load_library

if os.environ.get("ARCTIC_RUN_GPU_TESTS") == "1":
    pytest.skip(
        "CPU fake-engine harness must run separately from GPU tests",
        allow_module_level=True,
    )

load_library()
from arctic_platform.inference.server import local_streams, streaming
from arctic_platform.inference.server.engine_builder import CheckpointLora
from arctic_platform.inference.server.local_streams import LocalStreams
from arctic_platform.inference.server.streaming import StreamError, StreamLimits

from test_chat_mode import (
    THINK_THEN_ANSWER,
    TOOL_CALL,
    FakeChatEngine,
    ScriptedEngine,
    chat,
    make_worker,
    run_stream,
)

WIRE_FIELDS = ("version", "sequence", "request_id")


class BlockingEngine(ScriptedEngine):
    """Yields one delta, then waits until aborted or released."""

    def __init__(self):
        super().__init__(["a", "b"], 131072)
        self.release = asyncio.Event()
        self.active = set()
        self.aborted = []

    async def generate(self, prompt, params, request_id, **kwargs):
        self.calls.append((prompt, params, kwargs))
        self.active.add(request_id)
        try:
            yield SimpleNamespace(
                prompt_token_ids=[1, 2],
                outputs=[SimpleNamespace(index=0, text="a", token_ids=[1], finish_reason=None, logprobs=None)],
            )
            await self.release.wait()
            yield SimpleNamespace(
                prompt_token_ids=[1, 2],
                outputs=[SimpleNamespace(index=0, text="b", token_ids=[2], finish_reason="stop", logprobs=None)],
            )
        finally:
            self.active.discard(request_id)

    async def abort(self, request_id):
        self.aborted.append(request_id)


class FailingEngine(ScriptedEngine):
    def __init__(self, exc):
        super().__init__(["a"], 131072)
        self.exc = exc
        self.aborted = []

    async def generate(self, prompt, params, request_id, **kwargs):
        raise self.exc
        yield  # pragma: no cover

    async def abort(self, request_id):
        self.aborted.append(request_id)


def make_host(llm=None, *, script=THINK_THEN_ANSWER, chat_engine=None, checkpoint_lora=None):
    built = SimpleNamespace(
        llm=llm or ScriptedEngine(script, 131072),
        chat_model=None,
        chat_only_reasoner=False,
        checkpoint_lora=checkpoint_lora,
    )
    host = LocalStreams(built)
    host._stream_sampling_params = lambda params: params
    host._stream_chat_engine = chat_engine or FakeChatEngine()
    return host


async def read_all(stream):
    events = []
    async with stream:
        async for event in stream:
            events.append(event)
            if event["type"] in ("completed", "terminal_error"):
                break
    return events


def without_wire(events):
    return [{k: v for k, v in event.items() if k not in WIRE_FIELDS} for event in events]


@pytest.mark.parametrize(
    "script, prompt, params",
    [
        (THINK_THEN_ANSWER, chat("What is 2+2?"), {}),
        (TOOL_CALL, chat("Weather in Paris?"), {}),
        (THINK_THEN_ANSWER, chat("Twice"), {"n": 2}),
        (THINK_THEN_ANSWER, [5, 6, 7], {"max_tokens": 3}),
    ],
)
def test_events_match_the_workers_stream(script, prompt, params):
    async def run():
        worker_events = await run_stream(make_worker(script=script), prompt, params)
        host = make_host(script=script)
        local_events = await read_all(host.stream_generate("req-1", prompt, params))
        return worker_events, local_events

    worker_events, local_events = asyncio.run(run())
    assert without_wire(local_events) == without_wire(worker_events)
    assert [e["sequence"] for e in local_events] == list(range(len(local_events)))
    assert all(e["version"] == 1 and e["request_id"] == "req-1" for e in local_events)


def test_completed_stream_is_retired_and_its_abort_is_confirmed():
    async def run():
        host = make_host()
        events = await read_all(host.stream_generate("req-1", chat("Hi")))
        return host, events, await host.abort("req-1"), await host.abort("other")

    host, events, retired, unknown = asyncio.run(run())
    assert events[-1]["type"] == "completed"
    assert host._streams == {}
    assert retired == {"status": "already_terminal"}
    assert unknown == {"status": "not_found"}


def test_a_retired_request_id_is_refused():
    async def run():
        host = make_host()
        await read_all(host.stream_generate("req-1", chat("Hi")))
        host.stream_generate("req-1", chat("Hi"))

    with pytest.raises(ValueError, match="Duplicate"):
        asyncio.run(run())


def test_engine_failure_ends_with_a_terminal_error_and_aborts_the_engine_request():
    from vllm.exceptions import VLLMValidationError

    async def run():
        llm = FailingEngine(VLLMValidationError("too long", parameter="input_tokens", value=9))
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2])
        events = await read_all(stream)
        return llm, stream, events

    llm, stream, events = asyncio.run(run())
    [event] = events
    assert event["type"] == "terminal_error"
    assert event["code"] == "context_length_exceeded"
    assert event["context_limit_source"] == "prompt"
    assert llm.aborted == [stream.attempt_id]


def test_engine_death_is_reported_as_an_engine_error_and_refuses_later_streams():
    from vllm.v1.engine.exceptions import EngineDeadError

    async def run():
        host = make_host(FailingEngine(EngineDeadError()))
        first = await read_all(host.stream_generate("req-1", [1, 2]))
        with pytest.raises(StreamError) as later:
            await read_all(host.stream_generate("req-2", [1, 2]))
        return host, first, later.value

    host, first, later = asyncio.run(run())
    assert first[0]["code"] == "engine_error"
    assert host.engine_dead
    assert later.code == "engine_error"


def test_closing_mid_stream_aborts_the_engine_request():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2])
        first = await stream.__anext__()
        reader = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0.01)
        status = await host.abort("req-1")
        with pytest.raises(StreamError) as ended:
            await reader
        return llm, stream, first, status, ended.value

    llm, stream, first, status, ended = asyncio.run(run())
    assert first["type"] == "delta"
    assert status == {"status": "aborted"}
    assert ended.code == "cancelled"
    assert llm.aborted == [stream.attempt_id]
    assert llm.active == set()
    assert stream.closed


def test_a_cancelled_read_aborts_the_engine_request():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2])
        await stream.__anext__()
        reader = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0.01)
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
        return llm, stream, await host.abort("req-1")

    llm, stream, status = asyncio.run(run())
    assert stream.error == "stream_interrupted"
    assert llm.aborted == [stream.attempt_id]
    assert llm.active == set()
    assert status == {"status": "already_terminal"}


def test_the_deadline_ends_a_read_and_aborts_the_engine_request():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2], limits=StreamLimits(timeout_s=0.2))
        await stream.__anext__()
        with pytest.raises(StreamError) as ended:
            await stream.__anext__()
        return llm, stream, ended.value

    llm, stream, ended = asyncio.run(run())
    assert ended.code == "deadline_exceeded"
    assert llm.aborted == [stream.attempt_id]


def test_a_reader_that_stops_reading_is_cut_off():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2], limits=StreamLimits(stall_timeout_s=0.2))
        await stream.__anext__()
        await asyncio.sleep(0.5)
        return llm, stream

    llm, stream = asyncio.run(run())
    assert stream.error == "consumer_stalled"
    assert llm.aborted == [stream.attempt_id]


def test_an_unconfirmed_abort_withholds_the_engine_from_later_streams():
    async def run():
        llm = BlockingEngine()

        async def failing_abort(request_id):
            raise RuntimeError("engine abort failed")

        llm.abort = failing_abort
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2])
        await stream.__anext__()
        status = await host.abort("req-1")
        again = await host.abort("req-1")
        with pytest.raises(StreamError) as later:
            await read_all(host.stream_generate("req-2", [1, 2]))
        return status, again, later.value

    status, again, later = asyncio.run(run())
    assert status == {"status": "cleanup_unconfirmed"}
    assert again == {"status": "cleanup_unconfirmed"}
    assert later.code == "engine_error"


def test_streams_past_the_workers_cap_are_refused(monkeypatch):
    monkeypatch.setattr(local_streams, "MAX_WORKER_STREAMS", 1)

    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        first = host.stream_generate("req-1", [1, 2])
        await first.__anext__()
        with pytest.raises(StreamError) as refused:
            await read_all(host.stream_generate("req-2", [1, 2]))
        await host.abort_all()
        return refused.value

    assert asyncio.run(run()).code == "stream_capacity_exceeded"


def test_no_stream_opens_after_abort_all():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        first = host.stream_generate("req-1", [1, 2])
        await first.__anext__()
        await host.abort_all()
        with pytest.raises(RuntimeError, match="stopped"):
            host.stream_generate("req-2", [1, 2])
        return host

    assert asyncio.run(run())._streams == {}


def test_an_abort_before_the_first_read_never_starts_the_engine():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        host.stream_generate("req-1", [1, 2])
        return llm, await host.abort("req-1")

    llm, status = asyncio.run(run())
    assert status == {"status": "aborted"}
    assert llm.calls == []


def test_the_checkpoint_adapter_serves_every_stream(monkeypatch):
    # The CPU harness's vLLM has no LoRA module; the request is only recorded here.
    request_module = types.ModuleType("vllm.lora.request")
    request_module.LoRARequest = lambda **fields: SimpleNamespace(**fields)
    monkeypatch.setitem(sys.modules, "vllm.lora", types.ModuleType("vllm.lora"))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", request_module)

    async def run():
        llm = ScriptedEngine(THINK_THEN_ANSWER, 131072)
        host = make_host(llm, checkpoint_lora=CheckpointLora(int_id=7, name="ckpt", is_3d=True))
        await read_all(host.stream_generate("req-1", chat("Hi")))
        return llm

    [(_, _, kwargs)] = asyncio.run(run()).calls
    adapter = kwargs["lora_request"]
    assert (adapter.lora_name, adapter.lora_int_id, adapter.lora_path) == ("ckpt", 7, "arctic-nccl://ckpt")
    assert adapter.is_3d_lora_weight is True
    assert adapter.load_inplace is False


def test_invalid_requests_are_refused_before_a_stream_exists():
    host = make_host()
    with pytest.raises(ValueError):
        host.stream_generate("", [1, 2])
    with pytest.raises(TypeError):
        host.stream_generate("req-1", [1, 2], limits={"timeout_s": 1})
    assert host._streams == {}


class FailingCloseOutputs:
    """An engine output that streams a full answer, then fails to close."""

    def __init__(self, script):
        self.script = list(script)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.script:
            raise StopAsyncIteration
        text = self.script.pop(0)
        return SimpleNamespace(
            prompt_token_ids=[1, 2],
            outputs=[SimpleNamespace(
                index=0, text=text, token_ids=[1], finish_reason=None if self.script else "stop", logprobs=None,
            )],
        )

    async def aclose(self):
        raise RuntimeError("engine output close failed")


class FailingCloseEngine(ScriptedEngine):
    def __init__(self):
        super().__init__(["a", "b"], 131072)

    def generate(self, prompt, params, request_id, **kwargs):
        self.calls.append((prompt, params, kwargs))
        return FailingCloseOutputs(["a", "b"])


def test_a_finished_generation_whose_close_fails_stays_unconfirmed(caplog):
    async def run():
        host = make_host(FailingCloseEngine())
        with caplog.at_level("ERROR"):
            events = await read_all(host.stream_generate("req-1", [1, 2]))
        return host, events, await host.abort("req-1"), await host.abort("other")

    host, events, retired, unknown = asyncio.run(run())
    # The log names the engine request that may still run.
    assert "may still be running" in caplog.text
    assert [e["type"] for e in events][-1] == "terminal_error"
    assert events[-1]["code"] == "cleanup_unconfirmed"
    # An abort after the end isn't confirmed; one of a stream it never had is not_found, as the scheduler's.
    assert retired == {"status": "cleanup_unconfirmed"}
    assert unknown == {"status": "not_found"}
    assert host.streaming_status()["cleanup_failed"] is True


def test_abort_all_raises_once_any_cleanup_went_unconfirmed():
    async def run():
        host = make_host(FailingCloseEngine())
        await read_all(host.stream_generate("req-1", [1, 2]))
        await host.abort_all()

    with pytest.raises(RuntimeError, match="cleanup unconfirmed"):
        asyncio.run(run())


def test_an_event_over_max_event_bytes_ends_the_stream():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2], limits=StreamLimits(max_event_bytes=16))
        with pytest.raises(StreamError) as ended:
            await stream.__anext__()
        return llm, stream, ended.value

    llm, stream, ended = asyncio.run(run())
    assert ended.code == "event_too_large"
    assert llm.aborted == [stream.attempt_id]


@pytest.mark.parametrize("bound", ["RETIRED_STREAM_TTL_S", "MAX_RETIRED_STREAMS"])
def test_retired_ids_are_forgotten_past_the_schedulers_bounds(monkeypatch, bound):
    monkeypatch.setattr(streaming, bound, 0)

    async def run():
        host = make_host()
        await read_all(host.stream_generate("req-1", chat("Hi")))
        # Forgotten: the ID may be used again, and an abort no longer knows it.
        return await host.abort("req-1"), await read_all(host.stream_generate("req-1", chat("Hi")))

    status, events = asyncio.run(run())
    assert status == {"status": "not_found"}
    assert events[-1]["type"] == "completed"


def test_streaming_status_reports_the_engine_state():
    from vllm.v1.engine.exceptions import EngineDeadError

    async def run():
        host = make_host(FailingEngine(EngineDeadError()))
        before = host.streaming_status()
        await read_all(host.stream_generate("req-1", [1, 2]))
        return before, host.streaming_status()

    before, after = asyncio.run(run())
    assert before == {"active_sessions": 0, "cleanup_failed": False, "engine_dead": False}
    assert after == {"active_sessions": 0, "cleanup_failed": False, "engine_dead": True}


def test_an_event_read_while_the_stream_was_aborted_is_not_delivered():
    async def run():
        llm = BlockingEngine()
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2])
        await stream.__anext__()
        llm.release.set()
        # The abort lands after the engine step finished but before the reader takes its event.
        real_accept = stream._accept

        async def accept_after_abort(event):
            await stream.abort("deadline_exceeded")
            return await real_accept(event)

        stream._accept = accept_after_abort
        with pytest.raises(StreamError) as ended:
            await stream.__anext__()
        return ended.value

    assert asyncio.run(run()).code == "deadline_exceeded"


class BadIndexOutputs(FailingCloseOutputs):
    """One output naming a choice that doesn't exist, then a close that fails."""

    async def __anext__(self):
        return SimpleNamespace(
            prompt_token_ids=[1, 2],
            outputs=[SimpleNamespace(index=5, text="a", token_ids=[1], finish_reason=None, logprobs=None)],
        )


def test_a_worker_whose_engine_output_fails_to_close_after_an_error_is_quarantined():
    async def run():
        worker = make_worker()
        worker.llm.generate = lambda prompt, params, request_id, **kwargs: BadIndexOutputs([])
        events = await run_stream(worker, [1, 2], {"max_tokens": 4})
        return worker, events, await worker.abort_stream("attempt")

    worker, events, status = asyncio.run(run())
    assert events[-1]["type"] == "terminal_error"
    assert worker.streaming_status()["cleanup_failed"] is True
    assert status == {"status": "cleanup_unconfirmed"}


def test_the_engine_helpers_run_on_a_real_local_streams_without_a_chat_model():
    # Nothing stubbed: EngineHost's _chat_engine and get_chat_support on LocalStreams' own attributes.
    built = SimpleNamespace(
        llm=SimpleNamespace(model_config=SimpleNamespace(architecture="UnknownForCausalLM")),
        chat_model=None,
        chat_only_reasoner=False,
        checkpoint_lora=None,
    )
    host = LocalStreams(built)

    assert asyncio.run(host.get_chat_support()) == {"chat_prompt": False, "thinking_optional": False}
    with pytest.raises(StreamError) as refused:
        host._chat_engine()
    assert refused.value.code == "chat_unsupported"


class UnstoppableEngine(BlockingEngine):
    """Yields one delta, then ignores cancellation until released."""

    async def generate(self, prompt, params, request_id, **kwargs):
        self.calls.append((prompt, params, kwargs))
        yield SimpleNamespace(
            prompt_token_ids=[1, 2],
            outputs=[SimpleNamespace(index=0, text="a", token_ids=[1], finish_reason=None, logprobs=None)],
        )
        while not self.release.is_set():
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                continue


def test_an_abort_after_an_earlier_failure_is_unconfirmed_without_blaming_its_request(caplog):
    async def run():
        host = make_host(BlockingEngine())
        stream = host.stream_generate("req-1", [1, 2])
        await stream.__anext__()
        # Another stream's cleanup fails while this one runs.
        host._stream_cleanup_failed = True
        with caplog.at_level("ERROR"):
            return await host.abort("req-1")

    assert asyncio.run(run()) == {"status": "cleanup_unconfirmed"}
    assert "may still be running" not in caplog.text


def test_an_abort_whose_steps_are_each_slow_ends_within_twice_the_cleanup_timeout(monkeypatch):
    # Callers bound an abort by 2 x cleanup_timeout_s, as on a worker's stream.
    timeout = 0.3
    step = 0.9 * timeout

    class SlowToStopEngine(BlockingEngine):
        async def generate(self, prompt, params, request_id, **kwargs):
            self.calls.append((prompt, params, kwargs))
            yield SimpleNamespace(
                prompt_token_ids=[1, 2],
                outputs=[SimpleNamespace(index=0, text="a", token_ids=[1], finish_reason=None, logprobs=None)],
            )
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                await asyncio.sleep(step)
                raise

        async def abort(self, request_id):
            await asyncio.sleep(step)

    real_aclose = streaming.EngineEvents.aclose

    async def slow_aclose(self):
        await asyncio.sleep(step)
        return await real_aclose(self)

    monkeypatch.setattr(streaming.EngineEvents, "aclose", slow_aclose)

    async def run():
        host = make_host(SlowToStopEngine())
        stream = host.stream_generate("req-1", [1, 2], limits=StreamLimits(cleanup_timeout_s=timeout))
        await stream.__anext__()
        reader = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0.05)
        started = time.monotonic()
        status = await host.abort("req-1")
        took = time.monotonic() - started
        with pytest.raises(StreamError):
            await asyncio.wait_for(reader, 2)
        return status, took, host

    status, took, host = asyncio.run(run())
    assert took < 2 * timeout + 0.1
    assert status == {"status": "cleanup_unconfirmed"}
    assert host.streaming_status()["cleanup_failed"] is True


def test_a_reader_waiting_on_a_generation_that_wont_stop_is_released_when_the_abort_gives_up():
    async def run():
        llm = UnstoppableEngine()
        host = make_host(llm)
        stream = host.stream_generate("req-1", [1, 2], limits=StreamLimits(cleanup_timeout_s=0.2))
        await stream.__anext__()
        reader = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0.05)
        status = await host.abort("req-1")
        try:
            # Without the release the reader would wait until the stream's deadline (300 s).
            with pytest.raises(StreamError) as ended:
                await asyncio.wait_for(reader, 2)
        finally:
            llm.release.set()
        return status, ended.value, host

    status, ended, host = asyncio.run(run())
    assert status == {"status": "cleanup_unconfirmed"}
    assert ended.code == "cancelled"
    assert host.streaming_status()["cleanup_failed"] is True
