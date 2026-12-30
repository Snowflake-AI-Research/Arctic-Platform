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

"""What ``InferenceWorker.initialize`` and ``build_engine`` build, held to recorded snapshots.

Each case builds its engine kwargs through ``ModelConfig.to_engine_kwargs``, as
callers do, runs the real engine-argument and engine-config code, and stops at
``AsyncLLM.from_vllm_config``, so no weights load. The snapshot records named
engine settings (not the whole config, which changes with the GPU type and with
fields vLLM adds) and the chat, reasoning, grammar and LoRA state kept beside
the engine. Both entry points must match the same snapshot. The snapshots hold
today's behaviour, not a spec: a case can record something worth changing, and
the change then re-records it.

``create_engine_config`` needs a CUDA platform, so this runs on a GPU host; CI
skips ``tests/inference``. Run it before and after changing engine construction.
To re-record (a vLLM upgrade, or an intended behaviour change), set
``ARCTIC_WRITE_ENGINE_BUILD_SNAPSHOTS=1`` on the Arctic code from before your
change, with the vLLM you are moving to, then run your change without it. The
``api_server`` entry (``build_engine`` with ``UsageContext.OPENAI_API_SERVER``,
as a server calls it) has its own ``<case>.api_server.json`` snapshots, recorded
with ``-k api_server`` on code that has it.
"""

import asyncio
import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path
from types import MappingProxyType

import pytest
import torch

from arctic_platform.testing_utils import execute_subprocess_async, require_torch_gpu

SNAPSHOTS = Path(__file__).parent / "testdata" / "engine_build"
WRITE_ENV = "ARCTIC_WRITE_ENGINE_BUILD_SNAPSHOTS"
WRITE = os.environ.get(WRITE_ENV) == "1"
CHILD_ENV = "ARCTIC_ENGINE_BUILD_SNAPSHOT_CHILD"
# Pinned: a new tokenizer or generation_config upstream would change recorded fields with no code change.
QWEN3 = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
NO_THINK_TOKENIZER = ("hf-internal-testing/llama-tokenizer", "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0")
TOKENIZER_FILES = [
    "config.json", "generation_config.json", "tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json",
]


def _download(repo_and_revision, dest):
    from huggingface_hub import snapshot_download

    repo, revision = repo_and_revision
    snapshot_download(repo, revision=revision, local_dir=dest, allow_patterns=TOKENIZER_FILES)
    return dest


def _composite(dest, tokenizer_dir):
    dest.mkdir()
    text_config = dict(
        model_type="qwen3_5_text", vocab_size=151936, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, head_dim=256, layer_types=["full_attention"],
        max_position_embeddings=262144,
        rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25,
                             mrope_section=[11, 11, 10], mrope_interleaved=True),
    )
    config = dict(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"], text_config=text_config)
    (dest / "config.json").write_text(json.dumps(config))
    for name in os.listdir(tokenizer_dir):
        if name.startswith("tokenizer") or name in ("vocab.json", "merges.txt"):
            shutil.copy(tokenizer_dir / name, dest / name)
    return dest


def _no_think(dest, qwen3_dir):
    """Qwen3's config with a tokenizer that has no think tokens."""
    _download(NO_THINK_TOKENIZER, dest)
    shutil.copy(qwen3_dir / "config.json", dest / "config.json")
    return dest


def _adapter(dest):
    from safetensors.torch import save_file

    dest.mkdir()
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    tensors = {f"{prefix}.lora_A.weight": torch.zeros(8, 1024), f"{prefix}.lora_B.weight": torch.zeros(2048, 8)}
    save_file(tensors, dest / "adapter_model.safetensors")
    adapter_config = dict(r=8, lora_alpha=16, target_modules=["q_proj"], peft_type="LORA")
    (dest / "adapter_config.json").write_text(json.dumps(adapter_config))
    return dest


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("engine_build")
    qwen3 = _download(QWEN3, root / "qwen3")
    return dict(
        root=root,
        qwen3=qwen3,
        composite=_composite(root / "composite", qwen3),
        no_think=_no_think(root / "no_think", qwen3),
        adapter=_adapter(root / "adapter"),
    )


def _cases(m):
    """(engine kwargs, extra_env) per case, as callers build them: ModelConfig.to_engine_kwargs and its extra_env."""
    from arctic_platform.inference.server.config import ModelConfig

    qwen3, composite, no_think = str(m["qwen3"]), str(m["composite"]), str(m["no_think"])
    overrides = dict(max_position_embeddings=65536)
    lora = dict(enable_lora=True, max_loras=1, max_lora_rank=8, lora_adapter_path=str(m["adapter"]))
    configs = {
        "qwen3_default": dict(model=qwen3),
        "qwen3_text_config_overrides": dict(model=qwen3, text_config_overrides=overrides),
        "composite_text_config_overrides": dict(model=composite, text_config_overrides=overrides),
        "qwen3_explicit_worker_extension": dict(
            model=qwen3, extra_engine_kwargs=dict(worker_extension_cls="tests.ExampleExtension"),
        ),
        "qwen3_engine_reasoning_parser": dict(model=qwen3, reasoning_parser="qwen3"),
        "qwen3_chat_overrides": dict(
            model=qwen3, tool_call_parser="qwen3_coder", chat_reasoning_parser="qwen3", return_reasoning_content=True,
        ),
        "qwen3_no_trust_remote_code": dict(model=qwen3, trust_remote_code=False),
        # vLLM builds qwen3's parser on a tokenizer without think tokens; deepseek_r1's raises, so initialize drops it.
        "no_think_tokenizer_keeps_qwen3_reasoner": dict(model=no_think, reasoning_parser="qwen3"),
        "no_think_tokenizer_drops_deepseek_r1_reasoner": dict(model=no_think, reasoning_parser="deepseek_r1"),
        "qwen3_checkpoint_lora": dict(model=qwen3, extra_engine_kwargs=lora),
        "qwen3_arctic_inference_enabled": dict(model=qwen3, extra_env=dict(ARCTIC_INFERENCE_ENABLED="1")),
        "qwen3_fp32_lm_head": dict(model=qwen3, fp32_lm_head=True),
        "qwen3_structured_outputs_in_reasoning": dict(
            model=qwen3, reasoning_parser="qwen3", structured_outputs_config=dict(enable_in_reasoning=True),
        ),
    }
    cases = {}
    for case, config in configs.items():
        model_config = ModelConfig(max_model_len=4096, gpu_memory_utilization=0.5, **config)
        cases[case] = (model_config.to_engine_kwargs(), dict(model_config.extra_env))
    return cases


class _FakeLLM:
    """What initialize calls on the engine after from_vllm_config, recorded."""

    def __init__(self, vllm_config, calls):
        from transformers import AutoTokenizer

        self.calls = calls
        self._tokenizer = None
        if not vllm_config.model_config.skip_tokenizer_init:
            self._tokenizer = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer)

    def get_tokenizer(self):
        return self._tokenizer

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        self.calls.append(["collective_rpc", method])
        if method == "served_lora_names":
            # One rank whose served tree drops PEFT's wrapper prefix, as dense models do.
            return [[name.replace("base_model.model.", "") for name in args[0]]]
        if method == "served_expert_lora_support":
            return [{"model": "qwen3", "architecture": "Qwen3ForCausalLM", "experts_without_lora": []}]
        if method == "unbound_lora_modules":
            return [[]]
        raise AssertionError(f"unexpected collective_rpc {method}")

    async def add_lora(self, request):
        served = "remapped copy" if "arctic-checkpoint-lora-" in request.lora_path else request.lora_path
        self.calls.append(["add_lora", request.lora_name, request.lora_int_id, served, request.is_3d_lora_weight])
        return True


def _jsonable(value):
    if isinstance(value, (MappingProxyType, dict)):
        return dict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, tuple):
        return list(value)
    return repr(value)


def _fp32_lm_head_enabled():
    from arctic_platform.inference.vllm.fp32_lm_head import is_fp32_lm_head_enabled

    return is_fp32_lm_head_enabled()


def _arctic_patches_applied():
    from vllm.engine.arg_utils import AsyncEngineArgs

    return "__new__" in getattr(AsyncEngineArgs, "_arctic_patches", {})


def _snapshot(vllm_config, from_kwargs, state, calls, root):
    model, parallel, cache = vllm_config.model_config, vllm_config.parallel_config, vllm_config.cache_config
    structured, lora = vllm_config.structured_outputs_config, vllm_config.lora_config
    chat = state["chat_model"]
    snapshot = dict(
        architecture=model.architecture,
        hf_overrides=model.hf_overrides,
        hf_text_max_position_embeddings=model.hf_text_config.max_position_embeddings,
        trust_remote_code=model.trust_remote_code,
        max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
        max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
        additional_config=vllm_config.additional_config,
        arctic_patches_applied=_arctic_patches_applied(),
        fp32_lm_head_enabled=_fp32_lm_head_enabled(),
        dtype=str(model.dtype),
        quantization=model.quantization,
        enforce_eager=model.enforce_eager,
        seed=model.seed,
        gpu_memory_utilization=cache.gpu_memory_utilization,
        kv_cache_dtype=cache.cache_dtype,
        enable_prefix_caching=cache.enable_prefix_caching,
        enable_chunked_prefill=vllm_config.scheduler_config.enable_chunked_prefill,
        enable_expert_parallel=parallel.enable_expert_parallel,
        speculative_config=None if vllm_config.speculative_config is None else repr(vllm_config.speculative_config),
        max_model_len=model.max_model_len,
        worker_extension_cls=parallel.worker_extension_cls,
        tensor_parallel_size=parallel.tensor_parallel_size,
        distributed_executor_backend=parallel.distributed_executor_backend,
        structured_outputs_reasoning_parser=structured.reasoning_parser,
        structured_outputs_enable_in_reasoning=structured.enable_in_reasoning,
        lora=None if lora is None else dict(max_lora_rank=lora.max_lora_rank, max_loras=lora.max_loras),
        stat_loggers=[
            getattr(logger_cls, "__name__", repr(logger_cls)) for logger_cls in from_kwargs.get("stat_loggers", [])
        ],
        chat_model=None if chat is None else {f.name: getattr(chat, f.name) for f in dataclasses.fields(chat)},
        chat_only_reasoner=state["chat_only_reasoner"],
        reasoning_parser=None if state["reasoning_parser"] is None else type(state["reasoning_parser"]).__name__,
        grammar_stop_token_ids=list(state["grammar_stop_token_ids"]),
        return_reasoning_content=state["return_reasoning_content"],
        structured_outputs_enabled_in_reasoning=state["structured_outputs_enabled_in_reasoning"],
        active_lora=state["active_lora"],
        engine_calls=calls,
    )
    text = json.dumps(snapshot, default=_jsonable, indent=1, sort_keys=True)
    return json.loads(text.replace(str(root), "<ROOT>"))


def _capture_engine_start(monkeypatch):
    import vllm.v1.engine.async_llm as async_llm_module

    captured, calls = {}, []

    def from_vllm_config(cls, vllm_config, **kwargs):
        captured.update(vllm_config=vllm_config, kwargs=kwargs)
        return _FakeLLM(vllm_config, calls)

    # Startup patches need the real class; intercept only the weight-loading boundary.
    monkeypatch.setattr(async_llm_module.AsyncLLM, "from_vllm_config", classmethod(from_vllm_config))
    return captured, calls


def build_with_worker(engine_kwargs, extra_env, monkeypatch):
    """initialize() on a fresh worker; returns (vllm_config, from_vllm_config kwargs, state, engine calls)."""
    from arctic_platform.inference.server.worker import InferenceWorker

    captured, calls = _capture_engine_start(monkeypatch)
    worker = InferenceWorker()
    asyncio.run(worker.initialize(dict(engine_kwargs), extra_env=extra_env))
    state = dict(
        chat_model=worker._chat_model,
        chat_only_reasoner=worker._chat_only_reasoner,
        reasoning_parser=worker._reasoning_parser,
        grammar_stop_token_ids=worker._grammar_stop_token_ids,
        return_reasoning_content=worker._return_reasoning_content,
        structured_outputs_enabled_in_reasoning=worker._structured_outputs_enabled_in_reasoning,
        active_lora=[worker._active_lora_int_id, worker._active_lora_name, worker._active_lora_is_3d],
    )
    return captured["vllm_config"], captured["kwargs"], state, calls


def build_with_build_engine(engine_kwargs, extra_env, monkeypatch, usage_context=None):
    """engine_builder.build_engine(); returns what build_with_worker does."""
    import ray

    from arctic_platform.inference.server.engine_builder import build_engine

    captured, calls = _capture_engine_start(monkeypatch)
    built = asyncio.run(build_engine(dict(engine_kwargs), extra_env=extra_env, usage_context=usage_context))
    assert not ray.is_initialized()
    lora = built.checkpoint_lora
    state = dict(
        chat_model=built.chat_model,
        chat_only_reasoner=built.chat_only_reasoner,
        reasoning_parser=built.reasoning_parser,
        grammar_stop_token_ids=built.grammar_stop_token_ids,
        return_reasoning_content=built.return_reasoning_content,
        structured_outputs_enabled_in_reasoning=built.structured_outputs_enabled_in_reasoning,
        active_lora=[None, None, False] if lora is None else [lora.int_id, lora.name, lora.is_3d],
    )
    return captured["vllm_config"], captured["kwargs"], state, calls


CASES = [
    "qwen3_default",
    "qwen3_text_config_overrides",
    "composite_text_config_overrides",
    "qwen3_explicit_worker_extension",
    "qwen3_engine_reasoning_parser",
    "qwen3_chat_overrides",
    "qwen3_no_trust_remote_code",
    "no_think_tokenizer_keeps_qwen3_reasoner",
    "no_think_tokenizer_drops_deepseek_r1_reasoner",
    "qwen3_checkpoint_lora",
    "qwen3_arctic_inference_enabled",
    "qwen3_fp32_lm_head",
    "qwen3_structured_outputs_in_reasoning",
]
def build_as_a_server(engine_kwargs, extra_env, monkeypatch):
    """build_engine() as a server calls it, with vllm serve's usage context."""
    from vllm.usage.usage_lib import UsageContext

    return build_with_build_engine(engine_kwargs, extra_env, monkeypatch, UsageContext.OPENAI_API_SERVER)


BUILDS = {"initialize": build_with_worker, "build_engine": build_with_build_engine, "api_server": build_as_a_server}
# initialize and build_engine must build the same engine; a server's build has its own snapshots.
SNAPSHOT_SUFFIX = {"initialize": "", "build_engine": "", "api_server": ".api_server"}


@pytest.mark.parametrize("entry, case", [(entry, case) for entry in BUILDS for case in CASES],
                         ids=[f"{entry}-{case}" for entry in BUILDS for case in CASES])
@require_torch_gpu
def test_engine_build_matches_snapshot(entry, case, request, monkeypatch):
    # Each case builds in a fresh process: the Arctic patches, and other tests, change vLLM classes process-wide.
    if os.environ.get(CHILD_ENV) != "1":
        _run_in_child(f"{entry}-{case}")
        return
    if WRITE and entry == "build_engine":
        pytest.skip(f"{WRITE_ENV}=1 records the shared snapshots through initialize, which code before a change has")
    models = request.getfixturevalue("models")
    engine_kwargs, extra_env = _cases(models)[case]
    vllm_config, from_kwargs, state, calls = BUILDS[entry](engine_kwargs, extra_env, monkeypatch)
    snapshot = _snapshot(vllm_config, from_kwargs, state, calls, models["root"])
    path = SNAPSHOTS / f"{case}{SNAPSHOT_SUFFIX[entry]}.json"
    if WRITE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + "\n")
    if not path.exists():
        pytest.fail(f"no snapshot at {path}; record one on an unchanged base with {WRITE_ENV}=1")
    assert snapshot == json.loads(path.read_text())


def _run_in_child(test_param):
    # A case that wants Arctic Inference turns it on through initialize's extra_env, as callers do.
    env = dict(os.environ, **{CHILD_ENV: "1"})
    env.pop("ARCTIC_INFERENCE_ENABLED", None)
    test_id = f"{__file__}::test_engine_build_matches_snapshot[{test_param}]"
    confcutdir = f"--confcutdir={Path(__file__).parents[1]}"
    # Not quiet: a failing child prints its snapshot diff on stdout, which pytest then shows here.
    execute_subprocess_async(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", confcutdir, test_id], env=env, timeout=600,
    )
