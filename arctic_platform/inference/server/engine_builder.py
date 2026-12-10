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

"""Helpers ``InferenceWorker.initialize`` builds its vLLM engine with.

They start no Ray runtime, so a process without a Ray cluster, such as a single
llm-d serving replica, can reuse them.
"""
from __future__ import annotations

import builtins
import logging
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from arctic_platform.inference.server.chat import ChatModel, resolve_chat_model
from arctic_platform.inference.utils import require_supported_vllm_version
from arctic_platform.inference.vllm.startup_error import (
    ENV_VAR as _STARTUP_ERROR_DIR_ENV,
    earliest_startup_error,
)

logger = logging.getLogger("arctic_platform.inference.server")

_UNEXPECTED_KWARG_RE = re.compile(r"unexpected keyword argument '([^']+)'")
_ROUTER_REPLAY_MAX_CACHE_BYTES_ENGINE_KEY = "router_replay_max_cache_bytes"
_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY = "router_replay_cache_device"
_ROUTER_REPLAY_CACHE_DEVICES = ("cuda", "cpu")
_ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY = "router_replay_staging_bytes"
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


def _pop_router_replay_engine_kwargs(engine_kwargs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        _ROUTER_REPLAY_MAX_CACHE_BYTES_ENGINE_KEY,
        _ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY,
        _ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY,
    ):
        if key in engine_kwargs:
            out[key] = engine_kwargs.pop(key)
    device = out.get(_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY)
    if device is not None and device not in _ROUTER_REPLAY_CACHE_DEVICES:
        raise ValueError(
            f"{_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY} must be one of "
            f"{list(_ROUTER_REPLAY_CACHE_DEVICES)}, got {device!r}"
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
