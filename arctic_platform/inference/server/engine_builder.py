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

"""How Arctic builds a vLLM engine, without a Ray runtime.

``build_engine`` is the whole build, for a process that serves one engine, such
as an llm-d replica. ``InferenceWorker.initialize`` runs the same three steps,
``_prepare``, ``_start`` and ``_finish``, with its Ray-only work (router replay,
semi-persistence) between them.
"""
from __future__ import annotations

import asyncio
import builtins
import copy
import inspect
import json
import logging
import os
import random
import re
import shutil
import stat
import tempfile
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from arctic_platform.inference.envs import arctic_inference_effective_enabled
from arctic_platform.inference.server.chat import ChatModel, resolve_chat_model
from arctic_platform.inference.utils import require_supported_vllm_version
from arctic_platform.inference.vllm.startup_error import (
    ENV_VAR as _STARTUP_ERROR_DIR_ENV,
    earliest_startup_error,
)
from arctic_platform.inference.vllm.required_patches import log_required_vllm_patches
from arctic_platform.inference.vllm.xgrammar_stop_mask import ensure_xgrammar_stop_mask_fix

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.reasoning import ReasoningParser
    from vllm.v1.engine.async_llm import AsyncLLM

logger = logging.getLogger("arctic_platform.inference.server")

_UNEXPECTED_KWARG_RE = re.compile(r"unexpected keyword argument '([^']+)'")
_ROUTER_REPLAY_MAX_CACHE_BYTES_ENGINE_KEY = "router_replay_max_cache_bytes"
_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY = "router_replay_cache_device"
_ROUTER_REPLAY_CACHE_DEVICES = ("cuda", "cpu")
_ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY = "router_replay_staging_bytes"
ROUTER_REPLAY_SEND_WHILE_GENERATING_ENGINE_KEY = "router_replay_send_while_generating"
_ADDRESS_IN_USE_MARKERS = (
    "eaddrinuse",
    "address already in use",
    "code: -98",
    "errno 98",
)
_BASE_EXCEPTION_GROUP = getattr(builtins, "BaseExceptionGroup", None)


def _grammar_stop_token_ids(vllm_config: Any, tokenizer: Any) -> tuple[int, ...]:
    """The sampler's stop set, as the live xgrammar backend masks it.

    The generation config's ``eos_token_id`` list only reaches the per-request
    SamplingParams clone inside the engine, so replay has to read it from the
    config. The tokenizer eos is included because ``override_stop_tokens``
    replaces xgrammar's stop set rather than extending it.
    """
    eos = vllm_config.model_config.try_get_generation_config().get("eos_token_id")
    return _stop_token_ids(eos, tokenizer)


def _stop_token_ids(eos: Any, tokenizer: Any) -> tuple[int, ...]:
    stop = set()
    if isinstance(eos, int):
        stop.add(eos)
    elif eos is not None:
        stop.update(int(token_id) for token_id in eos)
    tokenizer_eos = getattr(tokenizer, "eos_token_id", None)
    if tokenizer_eos is not None:
        stop.add(int(tokenizer_eos))
    return tuple(sorted(stop))


def _coerce_structured_outputs_config(engine_kwargs: dict[str, Any]) -> None:
    """Normalize programmatic structured-output engine config for vLLM."""
    from vllm.config import StructuredOutputsConfig

    raw_config = engine_kwargs.get("structured_outputs_config")
    if isinstance(raw_config, Mapping):
        engine_kwargs["structured_outputs_config"] = StructuredOutputsConfig(**dict(raw_config))


def _add_chat_reasoner(
    vllm_config: Any, chat_reasoning_parser: str | None, *, explicit: bool
) -> bool:
    """Give the engine a structured-output reasoner for chat, if it has none.

    Chat grammars (tool_choice, JSON answers) must wait for the end of
    reasoning, which vLLM does only with an engine-wide reasoner. Returns True
    when it was added here; other requests then pass ``reasoning_ended=True``,
    which vLLM treats exactly like having no reasoner. An engine that already
    has one keeps it; an ``explicit`` chat_reasoning_parser must then match it.
    """
    if not chat_reasoning_parser:
        return False
    config = vllm_config.structured_outputs_config
    if config.reasoning_parser:
        # One reasoner per engine, from the reasoning_parser kwarg,
        # structured_outputs_config or the model's own default (gpt-oss).
        if explicit and config.reasoning_parser != chat_reasoning_parser:
            raise ValueError(
                f"chat_reasoning_parser={chat_reasoning_parser!r} differs from "
                f"reasoning_parser={config.reasoning_parser!r}"
            )
        return False
    config.reasoning_parser = chat_reasoning_parser
    return True


def _tokenizer_runs_reasoner(vllm_config: Any, reasoning_parser: str) -> bool:
    """Whether ``reasoning_parser`` can run on the model's tokenizer.

    vLLM checks the job's reasoning_parser in create_engine_config, but builds
    a structured-output reasoner added afterwards only on the first request
    with a grammar, so check that one here. A parser that is unknown or fails
    to build is unsupported whatever its error says. Most vLLM parsers raise
    when the think tokens are missing; some build anyway with
    ``start_token_id`` or ``end_token_id`` left None.
    """
    from vllm.reasoning import ReasoningParserManager
    from vllm.tokenizers import cached_tokenizer_from_config

    tokenizer = cached_tokenizer_from_config(model_config=vllm_config.model_config)
    if tokenizer is None:
        # skip_tokenizer_init: no tokenizer to check, and no chat to render.
        return True
    try:
        parser_cls = ReasoningParserManager.get_reasoning_parser(reasoning_parser)
        parser = parser_cls(tokenizer=tokenizer)
    except Exception as exc:
        logger.warning(
            "reasoning_parser=%r cannot run on this tokenizer (%s: %s)",
            reasoning_parser,
            type(exc).__name__,
            exc,
        )
        return False
    missing = [
        name
        for name in ("start_token_id", "end_token_id")
        if hasattr(parser, name) and getattr(parser, name) is None
    ]
    if missing:
        logger.warning(
            "reasoning_parser=%r finds no think tokens in this tokenizer (%s is None)",
            reasoning_parser,
            ", ".join(missing),
        )
        return False
    return True


def _validate_muse_spark_sampling(vllm_config: Any) -> None:
    if (
        vllm_config.model_config.architecture == "MuseSparkForConditionalGeneration"
        and getattr(vllm_config.parallel_config, "enable_batch_sharded_sampling", False)
    ):
        from vllm.platforms import current_platform

        if current_platform.is_cuda():
            # vLLM 0.34 omits the output multiplier and softcap in local logits.
            raise ValueError(
                "Muse Spark does not support enable_batch_sharded_sampling on NVIDIA with vLLM 0.34; "
                "disable it to preserve the sampling distribution"
            )


def _resolve_chat_mode(
    vllm_config: Any, chat_reasoning_parser: str | None, tool_call_parser: str | None
) -> tuple[ChatModel | None, bool]:
    """Chat parsers for this engine, and whether chat's reasoner was added to it.

    May add chat's structured-output reasoner to ``vllm_config`` (see
    ``_add_chat_reasoner``). The chat model is None when chat is unsupported.
    """
    chat_model = resolve_chat_model(
        vllm_config.model_config.architecture,
        reasoning_parser=chat_reasoning_parser,
        tool_call_parser=tool_call_parser,
    )
    if (
        chat_model is not None
        and chat_model.reasoning_parser
        and not vllm_config.structured_outputs_config.reasoning_parser
        and not _tokenizer_runs_reasoner(vllm_config, chat_model.reasoning_parser)
    ):
        if chat_reasoning_parser is not None:
            raise ValueError(
                f"chat_reasoning_parser={chat_reasoning_parser!r} cannot run on "
                "this model's tokenizer (an unknown parser, or the tokenizer lacks its "
                "think tokens)"
            )
        logger.warning(
            "Chat runs without reasoning_parser=%r",
            chat_model.reasoning_parser,
        )
        chat_model = replace(chat_model, reasoning_parser=None)
    chat_only_reasoner = _add_chat_reasoner(
        vllm_config,
        chat_model.reasoning_parser if chat_model is not None else None,
        explicit=chat_reasoning_parser is not None,
    )
    if chat_model is not None:
        # Chat parses with the reasoner the engine gates grammars on,
        # wherever it came from (the table, chat_reasoning_parser,
        # reasoning_parser, structured_outputs_config or the model's
        # default).
        chat_model = replace(
            chat_model,
            reasoning_parser=vllm_config.structured_outputs_config.reasoning_parser
            or None,
        )
    return chat_model, chat_only_reasoner


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; using %d", name, raw, default)
        return default
    if value < minimum:
        logger.warning("%s=%r is below %d; using %d", name, raw, minimum, minimum)
        return minimum
    return value


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a float; using %.3f", name, raw, default)
        return default
    if value < minimum:
        logger.warning("%s=%r is below %.3f; using %.3f", name, raw, minimum, minimum)
        return minimum
    return value


def _console_tail(max_bytes: int = 4096) -> str:
    """Tail this process's stdout/stderr when they are files (a Ray worker's logs).

    vLLM engine-core and TP worker subprocesses inherit them and print the startup root
    cause there; vLLM's own exception only says "See root cause above".
    """
    tails = []
    for fd in (1, 2):
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                continue
            with open(f"/proc/self/fd/{fd}", "rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - max_bytes))
                tails.append(f.read().decode(errors="replace"))
        except OSError:
            continue
    return "\n".join(tails)


def _begin_engine_startup_capture() -> str | None:
    """Point this attempt's engine processes at a fresh directory for their startup failure."""
    try:
        directory = tempfile.mkdtemp(prefix="arctic-engine-startup-")
    except OSError as exc:
        logger.info("Engine startup failures are not recorded for this attempt: %s", exc)
        return None
    os.environ[_STARTUP_ERROR_DIR_ENV] = directory
    return directory


def _end_engine_startup_capture(directory: str | None) -> None:
    os.environ.pop(_STARTUP_ERROR_DIR_ENV, None)
    if directory is not None:
        shutil.rmtree(directory, ignore_errors=True)


def _engine_startup_error(exc: BaseException, directory: str | None) -> RuntimeError | None:
    """vLLM's generic startup error with the earliest engine process's own failure appended.

    The root has to be in the message: Ray drops ``__cause__``, and dss-platform's
    classifier matches on the error's type and ``str()``, which leaves out
    ``__notes__``. Only a plain ``RuntimeError``, the type of vLLM's generic error, is
    replaced, so every other type keeps the type a classifier matches on. Returns
    None, so the original is raised as it is, for any other type, when there is no
    record, or when reading one fails; the last two are logged.
    """
    if directory is None or type(exc) is not RuntimeError:
        return None
    try:
        root_cause = earliest_startup_error(directory)
    except Exception:
        logger.info("Engine startup root cause not appended: reading %s failed", directory, exc_info=True)
        return None
    if root_cause is None:
        logger.info("Engine startup root cause not appended: no engine process recorded a failure in %s", directory)
        return None
    return RuntimeError(f"{exc}\n{root_cause}")


def _is_address_in_use_error(exc: BaseException) -> bool:
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        message = repr(current).lower()
        if any(marker in message for marker in _ADDRESS_IN_USE_MARKERS):
            return True

        cause = getattr(current, "__cause__", None)
        context = getattr(current, "__context__", None)
        if isinstance(cause, BaseException):
            stack.append(cause)
        if isinstance(context, BaseException):
            stack.append(context)
        if _BASE_EXCEPTION_GROUP is not None and isinstance(current, _BASE_EXCEPTION_GROUP):
            stack.extend(current.exceptions)
    return False


def _ensure_arctic_vllm_patches() -> None:
    if os.getenv("ARCTIC_INFERENCE_SKIP_VERSION_CHECK", "0") != "1":
        require_supported_vllm_version("InferenceWorker")

    from vllm.engine.arg_utils import AsyncEngineArgs

    if "__new__" in getattr(AsyncEngineArgs, "_arctic_patches", {}):
        return

    from arctic_platform.inference.vllm.patches import apply_arctic_patches
    from arctic_platform.inference.vllm.required_patches import (
        apply_required_vllm_patches,
    )

    apply_required_vllm_patches()
    try:
        apply_arctic_patches()
    except ValueError as exc:
        if "is already patched by" not in str(exc):
            raise


def _ensure_router_replay_vllm_patches() -> None:
    from arctic_platform.inference.vllm.router_replay import (
        ensure_router_replay_vllm_patches,
    )

    ensure_router_replay_vllm_patches()


def _create_async_engine_args(
    engine_kwargs: dict[str, Any],
    *,
    enable_arctic_patches: bool = True,
):
    if os.getenv("ARCTIC_INFERENCE_SKIP_VERSION_CHECK", "0") != "1":
        require_supported_vllm_version("InferenceWorker")

    if enable_arctic_patches:
        _ensure_arctic_vllm_patches()
        from vllm.engine.arg_utils import AsyncEngineArgs
        engine_args_cls = AsyncEngineArgs
    else:
        from arctic_platform.inference.vllm.fp32_lm_head import (
            Fp32LmHeadAsyncEngineArgs,
            ensure_fp32_lm_head_vllm_patches,
        )
        engine_args_cls = Fp32LmHeadAsyncEngineArgs

    _coerce_structured_outputs_config(engine_kwargs)
    text_config_overrides = engine_kwargs.pop("text_config_overrides", None)
    if text_config_overrides:
        from arctic_platform.common.text_config_overrides import text_config_hf_overrides

        engine_kwargs["hf_overrides"] = text_config_hf_overrides(engine_kwargs["model"], text_config_overrides)

    try:
        engine_args = engine_args_cls(**engine_kwargs)
        if not enable_arctic_patches:
            ensure_fp32_lm_head_vllm_patches(
                enabled=(
                    bool(getattr(engine_args, "fp32_lm_head", False))
                    or os.getenv("ARCTIC_FP32_LM_HEAD", "0") == "1"
                )
            )
        return engine_args
    except TypeError as exc:
        match = _UNEXPECTED_KWARG_RE.search(str(exc))
        if match is None:
            raise

        unsupported = match.group(1)
        if unsupported not in engine_kwargs:
            raise

        if (
            enable_arctic_patches
            and unsupported == "fp32_lm_head"
            and engine_kwargs.get(unsupported)
        ):
            raise TypeError(
                "fp32_lm_head was requested but ArcticInference could not "
                "install the vLLM ArcticArgs patch before AsyncEngineArgs "
                "validation."
            ) from exc

        filtered_kwargs = dict(engine_kwargs)
        filtered_kwargs.pop(unsupported, None)
        logger.warning("Dropping unsupported vLLM engine kwargs: %s", [unsupported])
        return _create_async_engine_args(
            filtered_kwargs,
            enable_arctic_patches=enable_arctic_patches,
        )


def _validate_mla_lora_targets(model_config: Any, peft_config: dict[str, Any] | None) -> None:
    # vLLM's MLA attention calls the unwrapped kv_b_proj it was built with and decodes with weights absorbed from it.
    targets = (peft_config or {}).get("target_modules", [])
    names = [targets] if isinstance(targets, str) else targets
    if any("kv_b_proj" in name or name == "all-linear" for name in names) and model_config.use_mla:
        raise ValueError(
            "LoRA target kv_b_proj is absorbed into MLA attention weights and cannot be served; "
            "remove it from the training and sampling LoRA targets and retrain the adapter."
        )


def _restrict_deepseek_v41_lora_targets(engine_kwargs: dict[str, Any], peft_config: dict[str, Any] | None) -> None:
    """Under the DeepSeek-V4.1 batch-invariance opt-in, serve an attention-only adapter with ``lora_target_modules``
    set to its targets, so vLLM leaves the experts on their batch-invariant kernels, which take no LoRA."""
    from arctic_platform.inference.vllm.deepseek_v41_batch_invariance import (
        ATTENTION_LORA_TARGETS,
        deepseek_v41_batch_invariance_requested,
    )

    targets = (peft_config or {}).get("target_modules")
    if (
        deepseek_v41_batch_invariance_requested()
        and engine_kwargs.get("enable_lora")
        and engine_kwargs.get("lora_target_modules") is None
        and isinstance(targets, list)
        and targets
        and set(targets) <= ATTENTION_LORA_TARGETS
    ):
        engine_kwargs["lora_target_modules"] = sorted(targets)


def _pop_router_replay_engine_kwargs(engine_kwargs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        _ROUTER_REPLAY_MAX_CACHE_BYTES_ENGINE_KEY,
        _ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY,
        _ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY,
        ROUTER_REPLAY_SEND_WHILE_GENERATING_ENGINE_KEY,
    ):
        if key in engine_kwargs:
            out[key] = engine_kwargs.pop(key)
    device = out.get(_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY)
    if device is not None and device not in _ROUTER_REPLAY_CACHE_DEVICES:
        raise ValueError(
            f"{_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY} must be one of "
            f"{list(_ROUTER_REPLAY_CACHE_DEVICES)}, got {device!r}"
        )
    send_while_generating = out.get(ROUTER_REPLAY_SEND_WHILE_GENERATING_ENGINE_KEY, False)
    if not isinstance(send_while_generating, bool) or (send_while_generating and device != "cpu"):
        raise ValueError(
            f"{ROUTER_REPLAY_SEND_WHILE_GENERATING_ENGINE_KEY} must be a bool, and true only with "
            f"{_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY}='cpu'; got {send_while_generating!r} with {device!r}"
        )
    staging_bytes = out.get(_ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY)
    if staging_bytes is not None:
        # JSON transports (Cortex Training among them) can deliver an integer as a whole float.
        if isinstance(staging_bytes, float) and staging_bytes.is_integer():
            staging_bytes = int(staging_bytes)
        if isinstance(staging_bytes, bool) or not isinstance(staging_bytes, int) or staging_bytes <= 0:
            raise ValueError(
                f"{_ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY} must be a positive integer, got {staging_bytes!r}"
            )
        out[_ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY] = staging_bytes
    return out


@dataclass
class _PreparedEngine:
    """Engine kwargs ready for ``AsyncEngineArgs``, and the serving options popped from them."""

    engine_kwargs: dict[str, Any]
    arctic_enabled: bool
    reasoning_parser_name: str | None = None
    tool_call_parser: str | None = None
    chat_reasoning_parser: str | None = None
    return_reasoning_content: bool = False
    lora_adapter_path: str | None = None
    lora_peft_config: dict[str, Any] | None = None
    checkpoint_peft_config: dict[str, Any] | None = None
    router_replay_engine_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class _StartedEngine:
    llm: Any
    vllm_config: Any
    chat_model: ChatModel | None
    chat_only_reasoner: bool
    reasoning_parser_name: str | None
    lora_adapter_path: str | None
    return_reasoning_content: bool = False


@dataclass
class CheckpointLora:
    """The checkpoint's LoRA adapter, as loaded into the engine."""

    int_id: int
    name: str
    is_3d: bool
    # Cleaned up with the engine: vLLM may reload the adapter from here after an LRU eviction.
    served_dir: tempfile.TemporaryDirectory | None = None


def resident_lora_request(int_id: int, name: str, is_3d: bool) -> Any:
    """LoRARequest for an adapter already resident in the engine under ``int_id``.

    ``load_inplace`` stays false so vLLM does not try to load the placeholder
    ``lora_path`` from disk.
    """
    from vllm.lora.request import LoRARequest

    return LoRARequest(
        lora_name=name,
        lora_int_id=int_id,
        lora_path=f"arctic-nccl://{name}",
        load_inplace=False,
        is_3d_lora_weight=is_3d,
    )


@dataclass
class BuiltEngine:
    """A started vLLM engine and the serving state Arctic keeps beside it."""

    llm: AsyncLLM
    vllm_config: VllmConfig
    chat_model: ChatModel | None
    chat_only_reasoner: bool
    reasoning_parser: ReasoningParser | None
    grammar_stop_token_ids: tuple[int, ...]
    return_reasoning_content: bool
    structured_outputs_enabled_in_reasoning: bool
    checkpoint_lora: CheckpointLora | None


async def build_engine(
    engine_kwargs: dict[str, Any],
    *,
    extra_env: Mapping[str, str] | None = None,
    usage_context: Any = None,
) -> BuiltEngine:
    """Build a vLLM engine as the sampling zone's workers do, for a process without a Ray runtime.

    ``engine_kwargs`` and ``extra_env`` are what ``ModelConfig.to_engine_kwargs`` and
    ``ModelConfig.extra_env`` give. ``usage_context`` is passed to
    ``create_engine_config``, which picks vLLM's scheduler defaults by it: a server
    passes ``UsageContext.OPENAI_API_SERVER`` to get the defaults ``vllm serve``
    has. ``engine_kwargs`` is not changed, nested values included (vLLM writes
    into ``speculative_config``), so a retry with the same dict asks for the same
    engine; ``extra_env`` stays in ``os.environ``.
    Router replay, semi-persistence and its matched baseline
    (``SEMIP_MATCH_COLLECTIVES=1``) need ``InferenceWorker``, so asking for any
    of them raises ``ValueError``. The router-replay sizing keys are validated
    and, with replay off, unused, as in the worker.
    """
    from arctic_platform.inference.semi_persistence import matched_baseline

    engine_kwargs = dict(engine_kwargs)
    semi_p, semi_p_agents = _pop_semi_p_options(engine_kwargs)
    worker_only = [name for name, requested in (
        ("semi_p", semi_p),
        ("semi_p_agents", bool(semi_p_agents)),
        ("enable_return_routed_experts", bool(engine_kwargs.get("enable_return_routed_experts"))),
        (matched_baseline.MATCH_ENV, matched_baseline.requested({**os.environ, **(extra_env or {})})),
    ) if requested]
    if worker_only:
        raise ValueError(f"build_engine cannot serve {worker_only}: they need InferenceWorker")
    engine_kwargs.pop("enable_return_routed_experts", None)
    # Deep, after the refusals: vLLM writes its config objects into nested dicts such as speculative_config.
    engine_kwargs = copy.deepcopy(engine_kwargs)
    prepared = _prepare(engine_kwargs, extra_env=extra_env)
    started = await _start(prepared, usage_context=usage_context)
    try:
        return await _finish(started)
    except BaseException:
        try:
            started.llm.shutdown()
        except Exception:
            logger.exception("Engine shutdown after a failed build also failed")
        raise


def _pop_semi_p_options(engine_kwargs: dict[str, Any]) -> tuple[bool, Any]:
    """Pop the semi-persistence options, which AsyncEngineArgs rejects; returns ``(semi_p, semi_p_agents)``."""
    semi_p = bool(engine_kwargs.pop("semi_p", False))
    # Popped unconditionally even though it is no longer a config field: a
    # dss that predates the derived image cache still sends it, and
    # BaseConfig's extra="allow" would carry it into AsyncEngineArgs.
    engine_kwargs.pop("semi_p_model_dir", None)
    # The other node-partitions of an engine whose TP group spans pods. Popped the
    # same way and for the same reason: AsyncEngineArgs rejects what it
    # does not know, and Ray actor handles are certainly that.
    semi_p_agents = engine_kwargs.pop("semi_p_agents", None)
    return semi_p, semi_p_agents


def _prepare(engine_kwargs: dict[str, Any], *, extra_env: Mapping[str, str] | None = None) -> _PreparedEngine:
    """Pop the serving options from ``engine_kwargs``, in place, and patch vLLM for the build."""
    if extra_env:
        os.environ.update(extra_env)
    # `reasoning_parser` is used by vLLM structured outputs to avoid
    # constraining reasoning tokens.
    reasoning_parser_name = engine_kwargs.get("reasoning_parser")
    # Chat-mode overrides of CHAT_MODELS (see ModelConfig), not engine args.
    # chat_reasoning_parser leaves /generate (think prefill, reasoning
    # split, action masks) on the job's own parser.
    tool_call_parser = engine_kwargs.pop("tool_call_parser", None)
    chat_reasoning_parser = engine_kwargs.pop("chat_reasoning_parser", None)
    return_reasoning_content = bool(engine_kwargs.pop("return_reasoning_content", False))
    lora_adapter_path = engine_kwargs.pop("lora_adapter_path", None)
    lora_peft_config = engine_kwargs.pop("lora_peft_config", None)
    checkpoint_peft_config = None
    if lora_adapter_path:
        with open(os.path.join(lora_adapter_path, "adapter_config.json")) as adapter_file:
            checkpoint_peft_config = json.load(adapter_file)
    _restrict_deepseek_v41_lora_targets(engine_kwargs, lora_peft_config or checkpoint_peft_config)

    # Force-load vLLM general_plugins before constructing AsyncEngineArgs.
    # vLLM normally calls load_general_plugins() in
    # AsyncEngineArgs.__post_init__, which runs *after* __init__ has
    # already validated kwargs against the un-patched field set.
    import vllm.plugins
    vllm.plugins.load_general_plugins()

    arctic_enabled = arctic_inference_effective_enabled()
    if arctic_enabled:
        # Some PrimeRL uv envs import arctic_platform.inference from PYTHONPATH
        # without installed entrypoint metadata, so load_general_plugins()
        # cannot discover the Arctic plugin. Apply the same patches
        # directly when ArcticInference is explicitly enabled.
        _ensure_arctic_vllm_patches()
    else:
        engine_kwargs.pop("forest_cascade_attn_configs", None)

    _ensure_router_replay_vllm_patches()
    ensure_xgrammar_stop_mask_fix()

    router_replay_engine_kwargs = _pop_router_replay_engine_kwargs(engine_kwargs)
    engine_kwargs.setdefault(
        "worker_extension_cls",
        "arctic_platform.inference.server.weight_sync.WeightSyncExtension",
    )
    return _PreparedEngine(
        engine_kwargs=engine_kwargs,
        arctic_enabled=arctic_enabled,
        reasoning_parser_name=reasoning_parser_name,
        tool_call_parser=tool_call_parser,
        chat_reasoning_parser=chat_reasoning_parser,
        return_reasoning_content=return_reasoning_content,
        lora_adapter_path=lora_adapter_path,
        lora_peft_config=lora_peft_config,
        checkpoint_peft_config=checkpoint_peft_config,
        router_replay_engine_kwargs=router_replay_engine_kwargs,
    )


def _start_async_llm(vllm_config: Any) -> Any:
    from vllm.v1.engine.async_llm import AsyncLLM

    from arctic_platform.inference.server.metrics import RingStatLogger

    return AsyncLLM.from_vllm_config(vllm_config, stat_loggers=[RingStatLogger])


def _auto_text_only(vllm_config: Any, engine_kwargs: Mapping[str, Any]) -> bool:
    # vLLM 0.35 registers a Rust-only processor for this architecture. Other
    # architectures, and explicit multimodal choices, keep vLLM's defaults.
    if any(key in engine_kwargs for key in ("language_model_only", "limit_mm_per_prompt", "enable_mm_embeds")):
        return False
    model_config = vllm_config.model_config
    if getattr(model_config, "architecture", None) != "Glm5NextForConditionalGeneration":
        return False
    from vllm import envs

    if envs.VLLM_USE_RUST_FRONTEND:
        return False
    return _uses_rust_only_glm_processor(model_config)


def _uses_rust_only_glm_processor(model_config: Any) -> bool:
    from vllm.model_executor.model_loader import get_model_architecture
    from vllm.models.glm5next.common.multimodal import Glm5NextProfilingProcessor

    model_cls, _ = get_model_architecture(model_config)
    processor = getattr(getattr(model_cls, "_processor_factory", None), "processor", None)
    return processor is Glm5NextProfilingProcessor


async def _start(
    prepared: _PreparedEngine,
    *,
    start: Callable[[Any], Any] = _start_async_llm,
    before_start: Callable[[dict[str, Any], Any], None] | None = None,
    after_failed_attempt: Callable[[], None] | None = None,
    retry: bool = True,
    usage_context: Any = None,
) -> _StartedEngine:
    """Create the engine config and start the engine, retrying a startup that hits address-in-use.

    ``start(vllm_config)`` returns the engine, or an awaitable of it.
    ``before_start(attempt_kwargs, vllm_config)`` runs just before it, and
    ``after_failed_attempt()`` after every attempt that raises. With
    ``retry=False`` the first failure is raised. ``usage_context``, when given,
    goes to ``create_engine_config``.
    """
    engine_kwargs = prepared.engine_kwargs
    config_kwargs = {} if usage_context is None else {"usage_context": usage_context}
    max_attempts = _env_int("ARCTIC_VLLM_ENGINE_STARTUP_ATTEMPTS", 5)
    retry_base_s = _env_float("ARCTIC_VLLM_ENGINE_STARTUP_RETRY_BASE_S", 1.0)
    for attempt in range(1, max_attempts + 1):
        startup_error_dir = _begin_engine_startup_capture()
        try:
            attempt_kwargs = dict(engine_kwargs)
            engine_args = _create_async_engine_args(
                attempt_kwargs,
                enable_arctic_patches=prepared.arctic_enabled,
            )
            try:
                vllm_config = engine_args.create_engine_config(**config_kwargs)
            except RuntimeError as exc:
                if "think start/end tokens" not in str(exc):
                    raise
                dropped = attempt_kwargs.pop("reasoning_parser", None)
                engine_kwargs.pop("reasoning_parser", None)
                logger.warning(
                    "Tokenizer lacks think tokens; dropping reasoning_parser=%r",
                    dropped,
                )
                # Recorded on the caller's PreparedEngine too, so a later attempt keeps the reasoner dropped.
                prepared.reasoning_parser_name = None
                engine_args = _create_async_engine_args(
                    attempt_kwargs,
                    enable_arctic_patches=prepared.arctic_enabled,
                )
                vllm_config = engine_args.create_engine_config(**config_kwargs)
            if _auto_text_only(vllm_config, engine_kwargs):
                logger.info(
                    "GLM-5.3 multimodal preprocessing needs the Rust frontend; "
                    "starting this engine in text-only mode"
                )
                if engine_kwargs.get("media_io_kwargs") == {"video": {"backend": "pynvvideocodec"}}:
                    # DSS's default decoder would otherwise reserve GPU memory for unused video.
                    engine_kwargs.pop("media_io_kwargs")
                    attempt_kwargs.pop("media_io_kwargs", None)
                attempt_kwargs["language_model_only"] = True
                engine_kwargs["language_model_only"] = True
                engine_args = _create_async_engine_args(
                    attempt_kwargs,
                    enable_arctic_patches=prepared.arctic_enabled,
                )
                vllm_config = engine_args.create_engine_config(**config_kwargs)
            _validate_muse_spark_sampling(vllm_config)
            _validate_mla_lora_targets(vllm_config.model_config, prepared.lora_peft_config)
            _validate_mla_lora_targets(vllm_config.model_config, prepared.checkpoint_peft_config)
            chat_model, chat_only_reasoner = _resolve_chat_mode(
                vllm_config, prepared.chat_reasoning_parser, prepared.tool_call_parser
            )
            if before_start is not None:
                before_start(attempt_kwargs, vllm_config)
            llm = start(vllm_config)
            if inspect.isawaitable(llm):
                llm = await llm
            break
        except BaseException as exc:
            if after_failed_attempt is not None:
                after_failed_attempt()
            if not retry or attempt >= max_attempts or not _is_address_in_use_error(exc):
                tail = _console_tail()
                startup_exc = _engine_startup_error(exc, startup_error_dir)
                target = startup_exc if startup_exc is not None else exc
                if len(tail) > 0:
                    target.add_note(f"Engine console tail (stdout, stderr):\n{tail}")
                if startup_exc is not None:
                    raise startup_exc from exc
                raise
            delay_s = retry_base_s * attempt + random.uniform(0.0, retry_base_s)
            logger.warning(
                "vLLM engine startup hit address-in-use on attempt %d/%d; "
                "retrying in %.2fs",
                attempt,
                max_attempts,
                delay_s,
                exc_info=True,
            )
            await asyncio.sleep(delay_s)
        finally:
            _end_engine_startup_capture(startup_error_dir)
    return _StartedEngine(
        llm=llm,
        vllm_config=vllm_config,
        chat_model=chat_model,
        chat_only_reasoner=chat_only_reasoner,
        reasoning_parser_name=prepared.reasoning_parser_name,
        lora_adapter_path=prepared.lora_adapter_path,
        return_reasoning_content=prepared.return_reasoning_content,
    )


async def _finish(started: _StartedEngine) -> BuiltEngine:
    """Read the stop set and reasoning parser from the started engine, and load the checkpoint LoRA adapter."""
    vllm_config, llm = started.vllm_config, started.llm
    # The live grammar now always masks the sampler's stop set, so replay
    # mirrors it unconditionally. get_tokenizer() raises under
    # skip_tokenizer_init, and such an engine cannot compile a grammar to
    # replay in the first place.
    grammar_stop_token_ids: tuple[int, ...] = ()
    if not vllm_config.model_config.skip_tokenizer_init:
        grammar_stop_token_ids = _grammar_stop_token_ids(vllm_config, llm.get_tokenizer())
    reasoning_parser = _reasoning_parser(started.reasoning_parser_name, llm)
    checkpoint_lora = None
    if started.lora_adapter_path:
        checkpoint_lora = await _load_checkpoint_lora(llm, started.lora_adapter_path)
    # Once per engine, for the worker and build_engine alike.
    log_required_vllm_patches()
    return BuiltEngine(
        llm=llm,
        vllm_config=vllm_config,
        chat_model=started.chat_model,
        chat_only_reasoner=started.chat_only_reasoner,
        reasoning_parser=reasoning_parser,
        grammar_stop_token_ids=grammar_stop_token_ids,
        return_reasoning_content=started.return_reasoning_content,
        structured_outputs_enabled_in_reasoning=bool(vllm_config.structured_outputs_config.enable_in_reasoning),
        checkpoint_lora=checkpoint_lora,
    )


def _reasoning_parser(reasoning_parser_name: str | None, llm: Any) -> Any:
    if not reasoning_parser_name:
        return None
    from vllm.reasoning import ReasoningParserManager

    parser_cls = ReasoningParserManager.get_reasoning_parser(reasoning_parser_name)
    parser = parser_cls(llm.get_tokenizer())
    logger.info("Reasoning parser enabled in pid %d: %s", os.getpid(), reasoning_parser_name)
    return parser


async def _load_checkpoint_lora(llm: Any, lora_path: str) -> CheckpointLora:
    from safetensors import safe_open
    from vllm.lora.request import LoRARequest

    from arctic_platform.common.peft import expert_lora_refusal
    from arctic_platform.common.peft import predates_served_expert_layout
    from arctic_platform.common.peft import unbound_lora_refusal
    from arctic_platform.inference.server.weight_sync.receiver import is_3d_lora_weight

    served_path, served_dir = await _served_checkpoint_lora_path(llm, lora_path)
    weights_path = os.path.join(served_path, "adapter_model.safetensors")
    cfg_path = os.path.join(lora_path, "adapter_config.json")
    names: list[str] = []
    if os.path.isfile(weights_path):
        with safe_open(weights_path, framework="pt") as handle:
            names = list(handle.keys())
    support_per_rank = await llm.collective_rpc("served_expert_lora_support")
    inkling2 = str(support_per_rank[0].get("architecture") or "").startswith("Inkling2")
    if inkling2:
        stale = predates_served_expert_layout(names)
        if stale:
            raise RuntimeError(
                f"LoRA adapter {lora_path} predates the served Inkling 2 expert layout (tensor {stale} is PEFT's "
                "nested expert name, not experts.w13_weight / experts.w2_weight): re-save it from the trainer "
                "checkpoint with the current save_peft_adapters"
            )
    # Refuse before add_lora: vLLM's own error for experts that take no LoRA only lists the expected modules.
    for rank_support in support_per_rank:
        refusal = expert_lora_refusal(lora_path, names, rank_support)
        if refusal:
            raise RuntimeError(refusal)
    is_3d = False
    if inkling2 and names:
        # The 3D layout is LoRA weight sync's call on the same tensor names, not target_parameters: Inkling 2 serves
        # its experts under its own names (w13_weight / w2_weight), 3D tensors in 2D mode.
        is_3d = is_3d_lora_weight(names)
    elif os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            adapter_cfg = json.load(f)
        is_3d = bool(isinstance(adapter_cfg, dict) and adapter_cfg.get("target_parameters"))
    request = LoRARequest(
        lora_name="default",
        lora_int_id=1,
        lora_path=served_path,
        load_inplace=True,
        is_3d_lora_weight=is_3d,
    )
    added = await llm.add_lora(request)
    if not added:
        raise RuntimeError(f"vLLM failed to load LoRA adapter from {lora_path}")
    # vLLM only checks leaf names on load; a module that matches no served layer is silently dropped.
    unbound_per_rank = await llm.collective_rpc("unbound_lora_modules", args=(1,))
    never_bound = set.intersection(*(set(names) for names in unbound_per_rank)) if unbound_per_rank else set()
    refusal = unbound_lora_refusal(lora_path, never_bound)
    if refusal:
        raise RuntimeError(refusal)
    if served_dir is not None:
        # vLLM may reload the adapter from here after an LRU eviction, so it lives as long as the engine.
        weakref.finalize(llm, served_dir.cleanup)
    logger.info("Loaded checkpoint LoRA adapter from %s (3d=%s)", lora_path, is_3d)
    return CheckpointLora(int_id=1, name="default", is_3d=is_3d, served_dir=served_dir)


async def _served_checkpoint_lora_path(
    llm: Any, lora_path: str
) -> tuple[str, tempfile.TemporaryDirectory | None]:
    """``lora_path``, or a copy whose tensor names use the served module tree (as LoRA weight sync remaps them)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    from arctic_platform.common.peft import INKLING2_EXPERT_LORA_METADATA
    from arctic_platform.common.peft import inkling2_served_lora_tensors
    from arctic_platform.common.peft import reshape_expert_lora

    weights_path = os.path.join(lora_path, "adapter_model.safetensors")
    if not os.path.isfile(weights_path):
        return lora_path, None
    with safe_open(weights_path, framework="pt") as handle:
        names = list(handle.keys())
        metadata = handle.metadata() or {}
        expert_map_json = metadata.pop(INKLING2_EXPERT_LORA_METADATA, None)
        tensors = None
        if expert_map_json is not None:
            expert_map = json.loads(expert_map_json)
            if not isinstance(expert_map, dict) or not set(expert_map).issubset(names):
                raise ValueError(f"Invalid Inkling 2 expert adapter metadata in {lora_path}")
            unpacked = {}
            for name in names:
                tensor = handle.get_tensor(name)
                if name in expert_map:
                    entry = expert_map[name]
                    if (
                        not isinstance(entry, list)
                        or len(entry) != 3
                        or not isinstance(entry[0], str)
                        or entry[1] not in ("A", "B")
                        or type(entry[2]) is not int
                        or entry[2] <= 0
                    ):
                        raise ValueError(f"Invalid Inkling 2 expert adapter mapping for {name}")
                    export_name, kind, rank = entry
                    tensor = reshape_expert_lora(tensor, kind, rank, label=name)
                else:
                    export_name = name
                if export_name in unpacked:
                    raise ValueError(f"Inkling 2 expert adapter names collide: {export_name}")
                unpacked[export_name] = tensor
            tensors = dict(inkling2_served_lora_tensors(unpacked.items()))
            names = list(tensors)
        served = (await llm.collective_rpc("served_lora_names", args=(names,)))[0]
        if served == names and tensors is None:
            return lora_path, None
        if len(served) != len(names) or len(set(served)) != len(served):
            raise ValueError(f"Checkpoint LoRA names collide when remapped for {lora_path}")
        tensors = {
            served_name: tensors[name] if tensors is not None else handle.get_tensor(name)
            for name, served_name in zip(names, served)
        }
    served_dir = tempfile.TemporaryDirectory(prefix="arctic-checkpoint-lora-")
    config_path = os.path.join(lora_path, "adapter_config.json")
    if expert_map_json is None:
        shutil.copy(config_path, served_dir.name)
    else:
        with open(config_path) as f:
            config = json.load(f)
        config["target_modules"] = sorted(
            {name.split(".lora_", 1)[0].rsplit(".", 1)[-1] for name in tensors if ".lora_" in name}
        )
        with open(os.path.join(served_dir.name, "adapter_config.json"), "w") as f:
            json.dump(config, f, indent=2, sort_keys=True)
    save_file(tensors, os.path.join(served_dir.name, "adapter_model.safetensors"), metadata=metadata)
    logger.info("Remapped checkpoint LoRA adapter %s to served module names under %s", lora_path, served_dir.name)
    return served_dir.name, served_dir
