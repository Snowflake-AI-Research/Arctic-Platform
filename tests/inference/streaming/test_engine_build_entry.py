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

These run on CPU, in CI's streaming suite: the steps, or the engine-args and
engine constructors, are replaced with fakes, so no vLLM or GPU is needed. The
real build is covered by ``unit_tests/test_engine_build_snapshots.py`` on a GPU host.
"""

import asyncio
import os
import sys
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
from arctic_platform.inference.server import engine_builder  # noqa: E402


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


@pytest.mark.parametrize("key", ["semi_p", "semi_p_agents", "enable_return_routed_experts"])
def test_build_engine_refuses_what_only_the_worker_serves(monkeypatch, key):
    monkeypatch.setattr(engine_builder, "_prepare", lambda *a, **k: pytest.fail("prepared a worker-only engine"))

    with pytest.raises(ValueError, match=key):
        asyncio.run(engine_builder.build_engine({"model": "m", key: 1}))


def test_build_engine_refuses_semi_p_matched_collectives(monkeypatch):
    monkeypatch.setattr(engine_builder, "_prepare", lambda *a, **k: pytest.fail("prepared a worker-only engine"))
    monkeypatch.delenv("SEMIP_MATCH_COLLECTIVES", raising=False)

    with pytest.raises(ValueError, match="SEMIP_MATCH_COLLECTIVES"):
        asyncio.run(engine_builder.build_engine({"model": "m"}, extra_env={"SEMIP_MATCH_COLLECTIVES": "1"}))


def test_build_engine_drops_unset_worker_only_keys(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_builder, "_prepare", _record(calls, "prepare", result="prepared"))

    async def start(prepared, **kwargs):
        return "started"

    async def finish(started):
        return started

    monkeypatch.setattr(engine_builder, "_start", start)
    monkeypatch.setattr(engine_builder, "_finish", finish)

    asyncio.run(engine_builder.build_engine({
        "model": "m", "semi_p": False, "enable_return_routed_experts": False, "semi_p_model_dir": "/images",
        "router_replay_cache_device": "cpu",
    }))

    # The sizing key is left for _prepare, which validates and pops it as the worker's build does.
    assert calls[0][1] == ({"model": "m", "router_replay_cache_device": "cpu"},)


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_build_engine_shuts_the_engine_down_when_finish_fails(monkeypatch, shutdown_fails):
    llm = _FakeLLM(shutdown_fails=shutdown_fails)
    monkeypatch.setattr(engine_builder, "_prepare", lambda *a, **k: "prepared")

    async def start(prepared, **kwargs):
        return engine_builder._StartedEngine(
            llm=llm, vllm_config=_FakeVllmConfig(), chat_model=None, chat_only_reasoner=False,
            reasoning_parser_name=None, lora_adapter_path="/adapters/a",
        )

    async def load_lora(llm, lora_path):
        raise RuntimeError("LoRA adapter has 1 module(s) that match no served module")

    monkeypatch.setattr(engine_builder, "_start", start)
    monkeypatch.setattr(engine_builder, "_load_checkpoint_lora", load_lora)

    with pytest.raises(RuntimeError, match="match no served module"):
        asyncio.run(engine_builder.build_engine({"model": "m"}))
    assert llm.shut_down


def _stub_prepare_dependencies(monkeypatch):
    plugins = types.ModuleType("vllm.plugins")
    plugins.load_general_plugins = lambda: None
    monkeypatch.setitem(sys.modules, "vllm.plugins", plugins)
    monkeypatch.setattr(sys.modules["vllm"], "plugins", plugins, raising=False)
    monkeypatch.setattr(engine_builder, "arctic_inference_effective_enabled", lambda: False)
    monkeypatch.setattr(engine_builder, "_ensure_router_replay_vllm_patches", lambda: None)
    monkeypatch.setattr(engine_builder, "ensure_xgrammar_stop_mask_fix", lambda: None)


def test_build_engine_leaves_the_callers_kwargs_alone_when_it_fails(monkeypatch, tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    _stub_prepare_dependencies(monkeypatch)

    async def start(prepared, **kwargs):
        return engine_builder._StartedEngine(
            llm=_FakeLLM(), vllm_config=_FakeVllmConfig(), chat_model=None, chat_only_reasoner=False,
            reasoning_parser_name=None, lora_adapter_path=prepared.lora_adapter_path,
        )

    async def load_lora(llm, lora_path):
        raise RuntimeError("LoRA adapter has 1 module(s) that match no served module")

    monkeypatch.setattr(engine_builder, "_start", start)
    monkeypatch.setattr(engine_builder, "_load_checkpoint_lora", load_lora)
    engine_kwargs = {
        "model": "m", "semi_p": False, "lora_adapter_path": str(tmp_path), "tool_call_parser": "hermes",
        "chat_reasoning_parser": "qwen3", "router_replay_cache_device": "cpu",
    }
    asked_for = dict(engine_kwargs)

    with pytest.raises(RuntimeError, match="match no served module"):
        asyncio.run(engine_builder.build_engine(engine_kwargs))
    # A retry with the same dict asks for the LoRA and parsers again, not a bare engine.
    assert engine_kwargs == asked_for


def test_build_engine_leaves_the_callers_nested_values_alone(monkeypatch):
    monkeypatch.setattr(engine_builder, "_prepare", lambda engine_kwargs, **_: engine_kwargs)

    async def start(prepared, **kwargs):
        # As vLLM's create_speculative_config: it writes its config objects into the dict it was given.
        prepared["speculative_config"]["target_model_config"] = object()
        return "started"

    async def finish(started):
        return started

    monkeypatch.setattr(engine_builder, "_start", start)
    monkeypatch.setattr(engine_builder, "_finish", finish)
    engine_kwargs = {"model": "m", "speculative_config": {"method": "ngram", "num_speculative_tokens": 3}}

    asyncio.run(engine_builder.build_engine(engine_kwargs))

    assert engine_kwargs == {"model": "m", "speculative_config": {"method": "ngram", "num_speculative_tokens": 3}}


def test_prepare_pops_serving_options_and_applies_extra_env(monkeypatch, tmp_path):
    (tmp_path / "adapter_config.json").write_text('{"target_modules": ["q_proj"]}')
    _stub_prepare_dependencies(monkeypatch)
    # Registered with monkeypatch so teardown removes what _prepare sets.
    monkeypatch.setenv("ARCTIC_ENGINE_BUILD_TEST_ENV", "0")
    engine_kwargs = {
        "model": "m", "reasoning_parser": "qwen3", "tool_call_parser": "qwen3_coder", "chat_reasoning_parser": "qwen3",
        "return_reasoning_content": True, "lora_adapter_path": str(tmp_path), "lora_peft_config": {"r": 8},
        "forest_cascade_attn_configs": {}, "router_replay_cache_device": "cpu",
    }

    prepared = engine_builder._prepare(engine_kwargs, extra_env={"ARCTIC_ENGINE_BUILD_TEST_ENV": "1"})

    assert os.environ["ARCTIC_ENGINE_BUILD_TEST_ENV"] == "1"
    assert prepared.engine_kwargs is engine_kwargs
    assert engine_kwargs == {
        "model": "m", "reasoning_parser": "qwen3",
        "worker_extension_cls": "arctic_platform.inference.server.weight_sync.WeightSyncExtension",
    }
    assert (prepared.tool_call_parser, prepared.chat_reasoning_parser) == ("qwen3_coder", "qwen3")
    assert prepared.return_reasoning_content and prepared.reasoning_parser_name == "qwen3"
    assert prepared.checkpoint_peft_config == {"target_modules": ["q_proj"]}
    assert prepared.lora_peft_config == {"r": 8}
    assert prepared.router_replay_engine_kwargs == {"router_replay_cache_device": "cpu"}


def test_start_retries_only_on_address_in_use(monkeypatch):
    attempts = []

    def start(vllm_config):
        attempts.append(vllm_config)
        if len(attempts) == 1:
            raise RuntimeError("EADDRINUSE: address already in use")
        return _FakeLLM()

    monkeypatch.setattr(engine_builder, "_create_async_engine_args", lambda kwargs, **_: _FakeEngineArgs())
    monkeypatch.setattr(engine_builder, "_resolve_chat_mode", lambda *_: (None, False))
    monkeypatch.setenv("ARCTIC_VLLM_ENGINE_STARTUP_RETRY_BASE_S", "0")
    failed = []
    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m"}, arctic_enabled=False)

    started = asyncio.run(engine_builder._start(
        prepared, start=start, after_failed_attempt=lambda: failed.append(True),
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
    failed = []
    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m"}, arctic_enabled=False)

    with pytest.raises(RuntimeError, match=str(error)):
        asyncio.run(engine_builder._start(
            prepared, start=lambda vllm_config: _FakeLLM(), after_failed_attempt=lambda: failed.append(True),
            retry=retry,
        ))
    assert len(attempts) == 1
    assert failed == [True]


def test_start_refuses_muse_spark_batch_sharded_sampling_on_cuda(monkeypatch):
    # main's #726 check, run where the engine config is built, so build_engine applies it too.
    platforms = types.ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(is_cuda=lambda: True)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            skip_tokenizer_init=True, use_mla=False, architecture="MuseSparkForConditionalGeneration",
        ),
        parallel_config=SimpleNamespace(enable_batch_sharded_sampling=True),
        structured_outputs_config=SimpleNamespace(reasoning_parser=None, enable_in_reasoning=False),
    )
    engine_args = SimpleNamespace(create_engine_config=lambda **_: config)
    monkeypatch.setattr(engine_builder, "_create_async_engine_args", lambda kwargs, **_: engine_args)
    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m"}, arctic_enabled=False)

    with pytest.raises(ValueError, match="enable_batch_sharded_sampling"):
        asyncio.run(engine_builder._start(prepared, start=lambda vllm_config: pytest.fail("engine started")))


@pytest.mark.parametrize("retry", [False, True])
def test_start_uses_text_only_for_glm_rust_processor(monkeypatch, retry):
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_USE_RUST_FRONTEND = False
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setattr(sys.modules["vllm"], "envs", envs, raising=False)
    monkeypatch.setattr(engine_builder, "_uses_rust_only_glm_processor", lambda _: True)
    seen = []

    def create_args(kwargs, **_):
        seen.append(dict(kwargs))
        config = _FakeVllmConfig()
        config.model_config = SimpleNamespace(
            skip_tokenizer_init=True, use_mla=False, architecture="Glm5NextForConditionalGeneration",
            language_model_only=kwargs.get("language_model_only", False),
        )
        return SimpleNamespace(create_engine_config=lambda **_: config)

    monkeypatch.setattr(engine_builder, "_create_async_engine_args", create_args)
    monkeypatch.setattr(engine_builder, "_resolve_chat_mode", lambda *_: (None, False))
    monkeypatch.setattr(engine_builder, "_env_float", lambda *_: 0)
    attempts = []
    before = []

    def start(config):
        attempts.append(config.model_config.language_model_only)
        if retry and len(attempts) == 1:
            raise RuntimeError("EADDRINUSE: address already in use")
        return _FakeLLM()

    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "local-or-hf"}, arctic_enabled=False)
    asyncio.run(engine_builder._start(prepared, start=start, before_start=lambda kwargs, _: before.append(dict(kwargs))))

    assert [item.get("language_model_only") for item in seen] == ([None, True, True] if retry else [None, True])
    assert attempts == ([True, True] if retry else [True])
    assert all(item["language_model_only"] is True for item in before)


@pytest.mark.parametrize("override", [
    {"language_model_only": False},
    {"language_model_only": True},
    {"limit_mm_per_prompt": {"image": 1}},
    {"enable_mm_embeds": True},
])
def test_start_respects_explicit_glm_media_options(monkeypatch, override):
    config = _FakeVllmConfig()
    config.model_config = SimpleNamespace(
        skip_tokenizer_init=True, use_mla=False, architecture="Glm5NextForConditionalGeneration",
    )
    seen = []

    def create_args(kwargs, **_):
        seen.append(dict(kwargs))
        return SimpleNamespace(create_engine_config=lambda **_: config)

    monkeypatch.setattr(engine_builder, "_create_async_engine_args", create_args)
    monkeypatch.setattr(engine_builder, "_resolve_chat_mode", lambda *_: (None, False))
    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m", **override}, arctic_enabled=False)
    asyncio.run(engine_builder._start(prepared, start=lambda _: _FakeLLM()))

    assert seen == [{"model": "m", **override}]


def test_rust_frontend_keeps_multimodal_default(monkeypatch):
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_USE_RUST_FRONTEND = True
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setattr(sys.modules["vllm"], "envs", envs, raising=False)
    config = SimpleNamespace(model_config=SimpleNamespace(architecture="Glm5NextForConditionalGeneration"))
    assert not engine_builder._auto_text_only(config, {})


def test_glm_with_a_different_processor_keeps_multimodal_default(monkeypatch):
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_USE_RUST_FRONTEND = False
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setattr(sys.modules["vllm"], "envs", envs, raising=False)
    monkeypatch.setattr(engine_builder, "_uses_rust_only_glm_processor", lambda _: False)
    config = SimpleNamespace(model_config=SimpleNamespace(architecture="Glm5NextForConditionalGeneration"))
    assert not engine_builder._auto_text_only(config, {})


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


@pytest.mark.parametrize("usage_context, config_kwargs", [(None, {}), ("openai-api-server", {"usage_context": "openai-api-server"})])
def test_start_passes_a_given_usage_context_to_the_engine_config(monkeypatch, usage_context, config_kwargs):
    seen = []
    monkeypatch.setattr(engine_builder, "_create_async_engine_args", lambda kwargs, **_: _FakeEngineArgs(seen))
    monkeypatch.setattr(engine_builder, "_resolve_chat_mode", lambda *_: (None, False))
    prepared = engine_builder._PreparedEngine(engine_kwargs={"model": "m"}, arctic_enabled=False)

    asyncio.run(engine_builder._start(prepared, start=lambda vllm_config: _FakeLLM(), usage_context=usage_context))

    # None keeps the worker's call as it was: vLLM's own default context.
    assert seen == [config_kwargs]


def test_build_engine_hands_its_usage_context_to_start(monkeypatch):
    seen = []
    monkeypatch.setattr(engine_builder, "_prepare", lambda *a, **k: "prepared")

    async def start(prepared, **kwargs):
        seen.append(kwargs)
        return "started"

    async def finish(started):
        return started

    monkeypatch.setattr(engine_builder, "_start", start)
    monkeypatch.setattr(engine_builder, "_finish", finish)

    asyncio.run(engine_builder.build_engine({"model": "m"}, usage_context="openai-api-server"))

    assert seen == [{"usage_context": "openai-api-server"}]


def test_finish_loads_checkpoint_lora_only_when_a_path_is_given(monkeypatch):
    loaded = []

    async def load_lora(llm, lora_path):
        loaded.append(lora_path)
        return engine_builder.CheckpointLora(int_id=1, name="default", is_3d=False)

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


@pytest.mark.parametrize(
    ("opt_in", "kwargs", "targets", "expected"),
    [
        ("1", {"enable_lora": True}, ["wq_b", "wq_a", "wkv", "wo_b"], ["wkv", "wo_b", "wq_a", "wq_b"]),
        ("0", {"enable_lora": True}, ["wq_a"], None),
        ("1", {}, ["wq_a"], None),
        ("1", {"enable_lora": True}, ["q_proj", "v_proj"], None),
        ("1", {"enable_lora": True}, ["wq_a", "experts"], None),
        ("1", {"enable_lora": True, "lora_target_modules": ["wkv"]}, ["wq_a"], ["wkv"]),
    ],
)
def test_deepseek_v41_attention_adapters_restrict_the_lora_targets(monkeypatch, opt_in, kwargs, targets, expected):
    monkeypatch.setenv("ARCTIC_DEEPSEEK_V41_BATCH_INVARIANT", opt_in)
    engine_kwargs = dict(kwargs)
    engine_builder._restrict_deepseek_v41_lora_targets(engine_kwargs, {"target_modules": targets})
    assert engine_kwargs.get("lora_target_modules") == expected


class _FakeEngineArgs:
    def __init__(self, seen=None):
        self.seen = seen

    def create_engine_config(self, **kwargs):
        if self.seen is not None:
            self.seen.append(kwargs)
        return _FakeVllmConfig()


class _FakeVllmConfig:
    model_config = SimpleNamespace(skip_tokenizer_init=True, use_mla=False, architecture="Qwen3ForCausalLM")
    structured_outputs_config = SimpleNamespace(reasoning_parser=None, enable_in_reasoning=False)


class _FakeLLM:
    def __init__(self, shutdown_fails=False):
        self.shut_down = False
        self.shutdown_fails = shutdown_fails

    def shutdown(self):
        self.shut_down = True
        if self.shutdown_fails:
            raise RuntimeError("engine core already gone")
