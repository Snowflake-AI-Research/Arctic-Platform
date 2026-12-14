from __future__ import annotations

import asyncio
import builtins
import contextlib
import logging
import math
import os
import random
import re
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from enum import Enum
from typing import Any
from uuid import uuid4

import ray

from arctic_platform.debug.weight_sync import maybe_collect_broadcast_verification

from arctic_platform.inference.envs import arctic_inference_effective_enabled
from arctic_platform.inference.server.action_mask_replay import parser_content_span
from arctic_platform.inference.server.chat import ChatModel, resolve_chat_model
from arctic_platform.inference.server.metrics import RingStatLogger, get_collector
from arctic_platform.inference.server.streaming import StreamingWorkerMixin, stream_lifecycle_change
from arctic_platform.inference.server.token_prompts import check_token_tensor, is_token_tensor
from arctic_platform.inference.vllm.dense_prompt_logprobs import (
    RESULT_KEY as _DENSE_PROMPT_LOGPROBS_KEY,
    stage_sampling_params as _stage_dense_prompt_logprobs,
    take_dense as _take_dense_prompt_logprobs,
)
from arctic_platform.inference.vllm.dense_sample_logprobs import (
    REQUEST_KEY as _SAMPLED_TOPK_KEY,
    DenseSampleLogprobs,
    stage_sampling_params as _stage_dense_sample_logprobs,
)
from arctic_platform.inference.vllm.required_patches import log_required_vllm_patches
from arctic_platform.inference.vllm.router_replay import FORCED_ROUTES_KEY
from arctic_platform.inference.vllm.prefill_chunk_report import KEY as PREFILL_CHUNKS_KEY
from arctic_platform.inference.vllm.spec_decode_grammar import (
    ensure_spec_decode_grammar_fix,
)
from arctic_platform.inference.vllm.startup_error import (
    ENV_VAR as _STARTUP_ERROR_DIR_ENV,
    earliest_startup_error,
)
from arctic_platform.inference.vllm.xgrammar_stop_mask import (
    ensure_xgrammar_stop_mask_fix,
)
from arctic_platform.inference.utils import require_supported_vllm_version

logger = logging.getLogger("arctic_platform.inference.server")

_UNEXPECTED_KWARG_RE = re.compile(r"unexpected keyword argument '([^']+)'")
_SAMPLE_ID_PARAM_KEY = "dss_sample_id"
_REPLAY_ID_PARAM_KEY = "dss_router_replay_id"
# The same trajectory's previous capture, read from extra_args, which a server without this key leaves unused.
_REPLAY_PREFIX_ID_PARAM_KEY = "dss_router_replay_prefix_id"
_ROUTER_REPLAY_MARKER_KEY = "router_replay"
_ROUTER_REPLAY_RETURN_INFO_PARAM_KEY = "dss_return_back_router_info"
_ROUTER_REPLAY_STOP_TOKEN_SEQUENCES_PARAM_KEY = "dss_stop_token_sequences"
_ROUTER_REPLAY_MAX_CACHE_BYTES_ENGINE_KEY = "router_replay_max_cache_bytes"
_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY = "router_replay_cache_device"
_ROUTER_REPLAY_CACHE_DEVICES = ("cuda", "cpu")
_ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY = "router_replay_staging_bytes"
ROUTER_REPLAY_SEND_WHILE_GENERATING_ENGINE_KEY = "router_replay_send_while_generating"
_ENABLE_THINKING_PARAM_KEY = "enable_thinking"
_RETURN_ACTION_MASKS_PARAM_KEY = "return_action_masks"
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


def _coerce_structured_outputs_params(sampling_params: dict[str, Any]) -> None:
    """Normalize OpenAI-compatible structured-output kwargs for vLLM core."""
    from vllm.sampling_params import StructuredOutputsParams

    guided_json = sampling_params.pop("guided_json", None)
    structured_outputs = sampling_params.get("structured_outputs")

    if isinstance(structured_outputs, Mapping):
        sampling_params["structured_outputs"] = StructuredOutputsParams(**dict(structured_outputs))
        return

    if structured_outputs is not None:
        return

    if isinstance(guided_json, Mapping):
        sampling_params["structured_outputs"] = StructuredOutputsParams(json=dict(guided_json))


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


def _optional_bool(value: Any, *, name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be bool when provided, got {type(value).__name__}")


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


def _ray_blanked_cuda_visible_devices() -> bool:
    """True when Ray set CUDA_VISIBLE_DEVICES to '' (num_gpus=0)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    return cvd is not None and cvd.strip() == ""


def _clear_ray_blanked_cuda_visible_devices() -> bool:
    """Drop Ray's empty CVD before any CUDA init (empty CVD sticks at 0 devices)."""
    if not _ray_blanked_cuda_visible_devices():
        return False
    del os.environ["CUDA_VISIBLE_DEVICES"]
    return True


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


def _with_rank_recv_l2_sq(results: list[Any]) -> dict[str, Any]:
    """Rank 0's weight-load result, plus every TP rank's ``recv_l2_sq``.

    Each TP rank receives the full model on its own, so each rank's received
    checksum must match the trainer's; rank 0's alone does not prove the others.
    """
    if not results:
        return {}
    head = dict(results[0])
    head["rank_recv_l2_sq"] = [
        r.get("recv_l2_sq") if isinstance(r, dict) else None for r in results
    ]
    return head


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
    # Only a host-memory cache sends without freezing the engines; a cache on the GPU keeps the freeze.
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


def _has_string_stop(sampling_params: dict[str, Any]) -> bool:
    stop = sampling_params.get("stop")
    if isinstance(stop, str):
        return bool(stop)
    if isinstance(stop, list):
        return any(isinstance(item, str) and item for item in stop)
    return False


def _normalize_stop_token_sequences(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("dss_stop_token_sequences must be a list")
    out = []
    for item in value:
        if isinstance(item, dict):
            token_ids = item.get("token_ids")
            include = bool(item.get("include_in_output", False))
        else:
            token_ids = item
            include = False
        if not isinstance(token_ids, list) or not all(isinstance(tok, int) for tok in token_ids):
            raise ValueError(f"Invalid dss_stop_token_sequences entry: {item!r}")
        out.append({"token_ids": list(token_ids), "include_in_output": include})
    return out


def _extract_reasoning_content(parser: Any, text: str, *, reasoning_ended: bool | None = None) -> tuple[str | None, str]:
    if parser is None or not text:
        return None, text
    reasoning, content = parser.extract_reasoning(text, None)
    if not content and reasoning_ended is True:
        return None, text
    if content is None and reasoning is None:
        return None, text
    return reasoning, content or ""


def _split_reasoning_content_token_ids(
    parser: Any,
    token_ids: Sequence[int],
    *,
    reasoning_ended: bool | None = None,
) -> tuple[list[int] | None, list[int]]:
    ids = [int(token_id) for token_id in token_ids]
    if not ids:
        return None, []
    if parser is None:
        return None, ids
    if reasoning_ended is True:
        return None, ids

    span = parser_content_span(parser, ids)
    if span is None:
        return None, ids
    start, end = span
    return ids[:start] or None, ids[start:end]


def _serialize_logprobs_position(pos_data: dict | None) -> dict[int, dict] | None:
    """Convert a single position's {token_id: Logprob} to {token_id: dict}.

    Works for both prompt_logprobs and sample_logprobs positions.
    vLLM's Logprob is a dataclass with .logprob and .rank attributes.
    """
    if pos_data is None:
        return None
    out = {}
    for tok_id, lp in pos_data.items():
        if hasattr(lp, "logprob"):
            out[tok_id] = {"logprob": lp.logprob, "rank": lp.rank}
        else:
            out[tok_id] = {"logprob": float(lp), "rank": None}
    return out


def _sampled_logprob(pos_data: dict | None, token_id: int) -> float:
    if not pos_data:
        return 0.0
    entry = pos_data.get(token_id)
    if entry is None:
        entry = pos_data.get(str(token_id))
    if entry is None and pos_data:
        entry = next(iter(pos_data.values()))
    if isinstance(entry, dict):
        return float(entry.get("logprob", 0.0))
    if hasattr(entry, "logprob"):
        return float(entry.logprob)
    return float(entry or 0.0)


def _sampled_logprobs_for_output(choice: Any) -> list[float]:
    token_ids = list(choice.token_ids)
    if choice.logprobs is None:
        return [0.0] * len(token_ids)
    logprobs = [
        _sampled_logprob(pos, int(token_id))
        for pos, token_id in zip(choice.logprobs, token_ids)
    ]
    if len(logprobs) < len(token_ids):
        logprobs.extend([0.0] * (len(token_ids) - len(logprobs)))
    return logprobs


_CGROUP_ROOT = "/sys/fs/cgroup"


def _cgroup_memory(v2_name: str, v1_name: str) -> int | None:
    """Read the v2 or fallback v1 value. Return None for missing files or ``max``."""
    for name in (v2_name, os.path.join("memory", v1_name)):
        try:
            with open(os.path.join(_CGROUP_ROOT, name)) as f:
                text = f.read().strip()
        except FileNotFoundError:
            continue
        return None if text == "max" else int(text)
    return None


def _host_memory() -> dict[str, int]:
    """RSS summed over this worker and its child processes (engine core, local TP workers), the node's available
    memory, and this container's cgroup memory usage and limit when readable (no limit key when unlimited)."""
    try:
        import psutil

        process = psutil.Process()
        rss = process.memory_info().rss
        for child in process.children(recursive=True):
            with contextlib.suppress(psutil.NoSuchProcess):  # exited since it was listed
                rss += child.memory_info().rss
        node = psutil.virtual_memory()
        memory = dict(process_tree_rss_bytes=rss, node_available_bytes=node.available)
        limit = _cgroup_memory("memory.max", "memory.limit_in_bytes")
        if limit is not None and limit <= node.total:  # cgroup v1 writes "unlimited" as a huge number
            memory["container_memory_limit_bytes"] = limit
        usage = _cgroup_memory("memory.current", "memory.usage_in_bytes")
        if usage is not None:
            memory["container_memory_usage_bytes"] = usage
        return memory
    except Exception as exc:  # Optional telemetry must not lose snapshots already drained.
        logger.warning("Host memory read failed: %s: %s", type(exc).__name__, exc)
        return {}


def _result_from_output(
    final_output: Any,
    *,
    return_sampled_logprobs_only: bool,
    cache_tx: Any = None,
    sample_id: str | None = None,
    replay_id: str | None = None,
    prefix_replay_id: str | None = None,
    request_id: str | None = None,
    replica_label: str | None = None,
    return_back_router_info: bool = False,
    admitted_prefix: Any = None,
) -> dict[str, Any]:
    if not final_output or not final_output.outputs:
        return {
            "text": "",
            "token_ids": [],
            "finish_reason": "abort",
            "prompt_len": 0,
            "generation_len": 0,
            "prefix_cache_len": 0,
        }

    choice = final_output.outputs[0]
    prompt_token_ids = getattr(final_output, "prompt_token_ids", None) or []
    num_cached = getattr(final_output, "num_cached_tokens", None)
    finish_reason = choice.finish_reason or "abort"
    result: dict[str, Any] = {
        "text": choice.text,
        "token_ids": list(choice.token_ids),
        "finish_reason": finish_reason,
        # Per-request metric fields. These are read by the scheduler to
        # populate `RequestRecord` and are silently ignored by callers
        # that don't care about metrics.
        "prompt_len": len(prompt_token_ids),
        "generation_len": len(choice.token_ids),
        "prefix_cache_len": int(num_cached) if num_cached is not None else 0,
    }
    stats = getattr(final_output, "metrics", None)
    if stats is not None:
        # Same-host engine timestamps are monotonic; unset phases are 0.0.
        offset = time.time() - time.monotonic()
        for key in ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts"):
            if (value := getattr(stats, key)) > 0:
                result[key] = value + offset

    spec = getattr(choice, "spec_decode_metrics", None)
    if spec is not None:
        result["spec_decode_metrics"] = spec.to_dict()

    chunk_report = (getattr(final_output, "kv_transfer_params", None) or {}).get(PREFILL_CHUNKS_KEY)
    if chunk_report is not None:
        result["prefill_chunks"] = chunk_report

    if final_output.prompt_logprobs is not None:
        # The dense patch leaves tensors here instead of one dict per position;
        # everything else still gets the per-position dicts, unchanged.
        dense = _take_dense_prompt_logprobs(final_output.prompt_logprobs)
        if dense is not None:
            result[_DENSE_PROMPT_LOGPROBS_KEY] = dense
        else:
            result["prompt_logprobs"] = [
                _serialize_logprobs_position(pos)
                for pos in final_output.prompt_logprobs
            ]

    if choice.logprobs is not None:
        if return_sampled_logprobs_only:
            if isinstance(choice.logprobs, DenseSampleLogprobs):
                result.update(choice.logprobs.result_fields())
            else:
                result["logprobs"] = _sampled_logprobs_for_output(choice)
            nonfinite_positions = (i for i, value in enumerate(result["logprobs"]) if not math.isfinite(value))
        else:
            positions = result["logprobs"] = [_serialize_logprobs_position(pos) for pos in choice.logprobs]
            nonfinite_positions = (
                i for i, (token, pos) in enumerate(zip(choice.token_ids, positions))
                if pos and (entry := pos.get(token) or pos.get(str(token))) and not math.isfinite(entry["logprob"])
            )
        if (first := next(nonfinite_positions, None)) is not None:
            count = 1 + sum(1 for _ in nonfinite_positions)
            logger.warning(
                "Non-finite sampled logprob in request %s at position %d (token %d); %d of %d positions non-finite",
                request_id, first, choice.token_ids[first], count, len(choice.token_ids),
            )

    _maybe_cache_routed_experts(
        result,
        final_output=final_output,
        cache_tx=cache_tx,
        sample_id=sample_id,
        replay_id=replay_id,
        prefix_replay_id=prefix_replay_id,
        request_id=request_id,
        replica_label=replica_label,
        return_back_router_info=return_back_router_info,
        admitted_prefix=admitted_prefix,
    )
    return result


def _maybe_cache_routed_experts(
    result: dict[str, Any],
    *,
    final_output: Any,
    cache_tx: Any,
    sample_id: str | None,
    replay_id: str | None,
    prefix_replay_id: str | None,
    request_id: str | None,
    replica_label: str | None,
    return_back_router_info: bool,
    admitted_prefix: Any = None,
) -> None:
    if cache_tx is None or sample_id is None:
        return
    routed = getattr(final_output, "routed_experts", None)
    if routed is None and getattr(final_output, "outputs", None):
        routed = getattr(final_output.outputs[0], "routed_experts", None)
    if routed is None:
        logger.warning("router-replay: routed_experts missing for sample_id=%s", sample_id)
        return
    # The prefix the request was admitted with, else (engines that cannot force routes) the named capture now.
    prefix = admitted_prefix
    if prefix is None and prefix_replay_id is not None:
        try:
            prefix = cache_tx.get(prefix_replay_id)
        except KeyError:  # another replica served the earlier request, or the cache evicted it
            pass
    prefix_len = 0 if prefix is None else int(prefix.shape[0])
    prompt_len = int(result["prompt_len"])
    generation_len = int(result["generation_len"])
    if prefix is not None:
        if prefix_len >= prompt_len or tuple(prefix.shape[1:]) != tuple(routed.shape[1:]):
            raise ValueError(
                "router-replay prefix capture must end inside the prompt, with the same layer/top-k shape "
                f"trajectory_id={sample_id!r} replay_id={replay_id!r} prefix_replay_id={prefix_replay_id!r} "
                f"prefix_shape={list(prefix.shape)} prompt_len={prompt_len} capture_shape={list(routed.shape)}"
            )
    capture_len = int(routed.shape[0]) + (prefix_len if admitted_prefix is not None else 0)
    expected_capture_len = prompt_len + generation_len - 1
    if capture_len != expected_capture_len:
        raise ValueError(
            "router-replay capture length mismatch "
            f"trajectory_id={sample_id!r} replay_id={replay_id!r} request_id={request_id!r} "
            f"prompt_len={prompt_len} generation_len={generation_len} "
            f"capture_len={capture_len} expected_capture_len={expected_capture_len} "
            f"capture_shape={list(routed.shape)}"
        )
    if admitted_prefix is None and prefix is not None:
        routed = routed[prefix_len:]  # the engine captured the whole prompt; the stored prefix replaces its start
    cache_key = replay_id or sample_id
    # The entry holds the prefix's chunks by reference and copies only this request's own rows.
    if replay_id is not None and replay_id.startswith("rr1:"):
        cache_tx.put_new(cache_key, routed, prefix=prefix)
    else:
        cache_tx.put(cache_key, routed, prefix=prefix)
    marker = {
        "sample_id": cache_key,
        "replay_id": cache_key,
        "trajectory_id": sample_id,
        "request_id": request_id,
        "replica": replica_label,
        "prompt_len": prompt_len,
        "generation_len": generation_len,
        "capture_len": capture_len,
        "prefix_len": prefix_len,
    }
    if return_back_router_info:
        import torch

        tensor = torch.as_tensor(routed).cpu()
        if prefix is not None:
            tensor = torch.cat([*(chunk.cpu() for chunk in prefix.chunks), tensor.to(prefix.dtype)])
        marker.update(
            {
                "routed_experts": tensor.tolist(),
                "routed_experts_shape": list(tensor.shape),
                "routed_experts_dtype": str(tensor.dtype).removeprefix("torch."),
            }
        )
    result[_ROUTER_REPLAY_MARKER_KEY] = marker



class WorkerLifecycleState(str, Enum):
    UNINITIALIZED = "uninitialized"
    READY = "ready"
    SLEEPING = "sleeping"
    # Weights remapped; KV cache not allocated yet. Colocated sync wakes in
    # two calls (``["weights"]``, then ``["kv_cache"]``) and generate is only
    # legal after the second one.
    WEIGHTS_READY = "weights_ready"


def _normalize_wake_tags(tags: list[str] | None) -> set[str] | None:
    if tags is None:
        return None
    return set(tags)


def _is_full_wake(tags: list[str] | None) -> bool:
    tag_set = _normalize_wake_tags(tags)
    return tag_set is None or tag_set >= {"weights", "kv_cache"}


def _is_weights_only_wake(tags: list[str] | None) -> bool:
    return _normalize_wake_tags(tags) == {"weights"}


def _is_kv_only_wake(tags: list[str] | None) -> bool:
    return _normalize_wake_tags(tags) == {"kv_cache"}


_ACTOR_LOG_HANDLER_MARK = "_arctic_actor_handler"


def _ensure_actor_logging(level: int = logging.INFO) -> str:
    """Give the ``arctic_platform.inference`` logger somewhere to go inside this actor.

    DSS installs its structured root pipeline in zone and driver processes, but
    ``InferenceWorker`` is a plain ``@ray.remote`` actor and nothing configures
    logging there.  The root logger keeps its default state, so
    ``logging.lastResort`` takes over: WARNING and above, unformatted, and
    everything at INFO discarded.  That is why no ``logger.info`` from
    ``semip_engine`` has ever appeared in a collected log, including the
    materialize timing it has emitted since that feature shipped.

    **The level matters as much as the handler.**  ``arctic_platform.inference`` sits at
    ``NOTSET``, so its effective level is inherited from root's ``WARNING`` and
    INFO records are dropped before any handler is consulted.  Attaching a
    handler alone changes nothing.

    Returns a short description of what it did, for the caller to log.  Never
    raises: losing the log costs evidence, not correctness, and this runs in
    ``__init__`` where an exception would kill actor construction.
    """
    try:
        if logging.getLogger().handlers:
            # Something already configured the root pipeline (DSS's own
            # setup_logging in a driver-hosted actor, or a prior call here), so
            # propagation already reaches a sink.  Only the level may need help.
            pkg = logging.getLogger("arctic_platform.inference")
            if pkg.level == logging.NOTSET:
                pkg.setLevel(level)
            return "root already configured; level ensured"
        pkg = logging.getLogger("arctic_platform.inference")
        for h in pkg.handlers:
            if getattr(h, _ACTOR_LOG_HANDLER_MARK, False):
                return "already attached"
        handler = logging.StreamHandler(sys.stdout)
        setattr(handler, _ACTOR_LOG_HANDLER_MARK, True)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s "
            "%(filename)s:%(lineno)d %(message)s"))
        pkg.addHandler(handler)
        pkg.setLevel(level)
        return "attached stdout handler to arctic_platform.inference"
    except Exception as exc:  # noqa: BLE001
        return f"failed: {exc!r}"


@ray.remote
class InferenceWorker(StreamingWorkerMixin):
    """Ray actor that hosts an in-process vLLM AsyncLLM engine."""

    _force_routes_enabled = False
    # The finished engine step profile's files, held for the next drain_metrics, and the task that takes them.
    _engine_step_profile_files: dict[str, bytes] | None = None
    _engine_step_profile_task: asyncio.Task | None = None

    def __init__(self) -> None:
        # First, so that everything below is loggable.  Reported rather than
        # assumed: a StreamHandler here reaches Ray's worker log, which is not
        # the file most semi-p debugging reads, so this line is how you find out
        # whether the records land anywhere you collect.
        logger.info("InferenceWorker logging: %s", _ensure_actor_logging())
        self.llm = None
        self.state = WorkerLifecycleState.UNINITIALIZED
        self._reasoning_parser: Any = None
        self._chat_only_reasoner = False
        # Chat parsers for this engine's model; None when chat is unsupported.
        self._chat_model: ChatModel | None = None
        self._router_replay_tx: Any = None
        # Base-weight loads so far: the prefix-cache salt under ARCTIC_INFERENCE_SALT_PREFIX_BY_WEIGHTS.
        self._weight_loads = 0
        self._router_replay_tx_on_host = False
        self._router_replay_staging_bytes: int | None = None
        self._router_replay_send_task: asyncio.Task | None = None
        self._router_replay_group: Any = None
        self._replica_label: str | None = None
        self._router_replay_shm_entry: dict[str, Any] | None = None
        self._router_replay_shm_scope: str | None = None
        self._return_reasoning_content = False
        self._structured_outputs_enabled_in_reasoning = False
        self._grammar_stop_token_ids: tuple[int, ...] = ()
        self._active_lora_int_id: int | None = None
        self._active_lora_name: str | None = None
        self._active_lora_is_3d: bool = False
        self._served_checkpoint_lora_dir: tempfile.TemporaryDirectory | None = None

    def _active_lora_request(self) -> Any | None:
        """LoRARequest for the synced adapter, or None (base serving).

        Weight sync already replaced the resident stable id through the adapter
        manager. ``load_inplace`` stays false so vLLM does not try to load the
        placeholder ``lora_path`` from disk.
        """
        if self._active_lora_int_id is None:
            return None
        from vllm.lora.request import LoRARequest

        name = self._active_lora_name or f"policy-{self._active_lora_int_id}"
        return LoRARequest(
            lora_name=name,
            lora_int_id=self._active_lora_int_id,
            lora_path=f"arctic-nccl://{name}",
            load_inplace=False,
            is_3d_lora_weight=self._active_lora_is_3d,
        )

    async def _generate_once(
        self,
        prompt_input: Any,
        params: Any,
        request_id: str,
        reasoning_ended: bool | None = None,
        lora_request: Any | None = None,
    ) -> Any:
        final_output = None
        generate_kwargs: dict[str, Any] = {
            "request_id": request_id,
            # A grammar applies from the first token, as on an engine without chat's reasoner.
            "reasoning_ended": True if self._chat_only_reasoner else reasoning_ended,
        }
        if lora_request is not None:
            generate_kwargs["lora_request"] = lora_request
        try:
            async for output in self.llm.generate(
                prompt_input,
                params,
                **generate_kwargs,
            ):
                final_output = output
        except GeneratorExit:
            raise

        return final_output

    async def initialize(
        self,
        engine_kwargs: dict[str, Any],
        extra_env: dict[str, str] | None = None,
        model_id: str | None = None,
    ) -> None:
        if extra_env:
            os.environ.update(extra_env)
        # vLLM rank k runs on the k-th visible GPU; Ray lists them in any order, which sets NCCL's summation order.
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if "CUDA_VISIBLE_DEVICES" not in (extra_env or {}) and all(d.isdecimal() for d in devices):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(sorted(devices, key=int))

        # Multi-node coordinators use num_gpus=0 (CVD=''). Clear before any CUDA
        # touch so router-replay NCCL can use a local GPU.
        if _clear_ray_blanked_cuda_visible_devices():
            logger.info(
                "Cleared empty CUDA_VISIBLE_DEVICES before vLLM engine init"
            )

        # `reasoning_parser` is used by vLLM structured outputs to avoid
        # constraining reasoning tokens.
        reasoning_parser_name = engine_kwargs.get("reasoning_parser")
        # Chat-mode overrides of CHAT_MODELS (see ModelConfig), not engine args.
        # chat_reasoning_parser leaves /generate (think prefill, reasoning
        # split, action masks) on the job's own parser.
        tool_call_parser = engine_kwargs.pop("tool_call_parser", None)
        chat_reasoning_parser = engine_kwargs.pop("chat_reasoning_parser", None)
        self._return_reasoning_content = bool(engine_kwargs.pop("return_reasoning_content", False))
        lora_adapter_path = engine_kwargs.pop("lora_adapter_path", None)
        lora_peft_config = engine_kwargs.pop("lora_peft_config", None)
        checkpoint_peft_config = None
        if lora_adapter_path:
            import json
            with open(os.path.join(lora_adapter_path, "adapter_config.json")) as adapter_file:
                checkpoint_peft_config = json.load(adapter_file)

        # Semi-persistence: restore a pre-warmed CRIU image instead of a cold
        # vLLM load. Pop the flags before AsyncEngineArgs (which rejects unknown
        # kwargs); if set, the loop below restores where it would build.
        semi_p = bool(engine_kwargs.pop("semi_p", False))
        # Popped unconditionally even though it is no longer a config field: a
        # dss that predates the derived image cache still sends it, and
        # BaseConfig's extra="allow" would carry it into AsyncEngineArgs.
        engine_kwargs.pop("semi_p_model_dir", None)
        # The other node-partitions of an engine whose TP group spans pods. Popped the
        # same way and for the same reason: AsyncEngineArgs rejects what it
        # does not know, and Ray actor handles are certainly that.
        semi_p_agents = engine_kwargs.pop("semi_p_agents", None)
        profile = engine_kwargs.pop("engine_step_profile", None)

        from arctic_platform.inference.semi_persistence import matched_baseline
        if not semi_p and matched_baseline.requested():
            changed = matched_baseline.apply(engine_kwargs)
            logger.info("%s=1: plain engine matched to semi_p's collective setup: %s",
                        matched_baseline.MATCH_ENV, ", ".join(changed) or "nothing to change below TP 2")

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
        ensure_spec_decode_grammar_fix()

        from vllm.v1.engine.async_llm import AsyncLLM

        router_replay_engine_kwargs = _pop_router_replay_engine_kwargs(engine_kwargs)
        engine_kwargs.setdefault(
            "worker_extension_cls",
            "arctic_platform.inference.server.weight_sync.WeightSyncExtension",
        )
        max_attempts = _env_int("ARCTIC_VLLM_ENGINE_STARTUP_ATTEMPTS", 5)
        retry_base_s = _env_float("ARCTIC_VLLM_ENGINE_STARTUP_RETRY_BASE_S", 1.0)
        for attempt in range(1, max_attempts + 1):
            startup_error_dir = _begin_engine_startup_capture()
            try:
                attempt_kwargs = dict(engine_kwargs)
                engine_args = _create_async_engine_args(
                    attempt_kwargs,
                    enable_arctic_patches=arctic_enabled,
                )
                try:
                    vllm_config = engine_args.create_engine_config()
                except RuntimeError as exc:
                    if "think start/end tokens" not in str(exc):
                        raise
                    dropped = attempt_kwargs.pop("reasoning_parser", None)
                    engine_kwargs.pop("reasoning_parser", None)
                    logger.warning(
                        "Tokenizer lacks think tokens; dropping reasoning_parser=%r",
                        dropped,
                    )
                    reasoning_parser_name = None
                    engine_args = _create_async_engine_args(
                        attempt_kwargs,
                        enable_arctic_patches=arctic_enabled,
                    )
                    vllm_config = engine_args.create_engine_config()
                _validate_mla_lora_targets(vllm_config.model_config, lora_peft_config)
                _validate_mla_lora_targets(vllm_config.model_config, checkpoint_peft_config)
                self._chat_model, self._chat_only_reasoner = _resolve_chat_mode(
                    vllm_config, chat_reasoning_parser, tool_call_parser
                )
                self._structured_outputs_enabled_in_reasoning = bool(
                    vllm_config.structured_outputs_config.enable_in_reasoning
                )
                self._register_router_replay_shm(attempt_kwargs, vllm_config, model_id)
                if semi_p:
                    from arctic_platform.inference.server.semip_frontend import restore_and_attach
                    self.llm = await restore_and_attach(engine_kwargs, semi_p_agents, vllm_config)
                else:
                    if profile is not None:
                        from arctic_platform.inference.server import engine_step_profile
                        vllm_config.profiler_config = engine_step_profile.profiler_config(
                            tempfile.mkdtemp(prefix="arctic-engine-step-profile-"))
                    self.llm = AsyncLLM.from_vllm_config(
                        vllm_config,
                        stat_loggers=[RingStatLogger],
                    )
                break
            except BaseException as exc:
                self._cleanup_registered_router_replay_shm()
                # semi_p is not retried here: the restore retries its own
                # ports, so another attempt would only repeat a whole restore.
                if semi_p or attempt >= max_attempts or not _is_address_in_use_error(exc):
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
        self._maybe_init_router_replay_tx(engine_kwargs, router_replay_engine_kwargs)
        if engine_kwargs.get("enable_return_routed_experts"):
            from arctic_platform.inference.vllm.glm5next_indexer_replay import forces_pools

            if forces_pools(vllm_config):
                from vllm.model_executor.layers.fused_moe import routed_experts_capturer

                self._route_layers = routed_experts_capturer._get_routed_experts_shape(vllm_config)[0]
            else:
                # The engine forces only the decoder layers' routing rows, which lead every capture row.
                self._route_layers = vllm_config.model_config.get_total_num_hidden_layers()
            await self._init_forced_routes()
        # The live grammar now always masks the sampler's stop set, so replay
        # mirrors it unconditionally. get_tokenizer() raises under
        # skip_tokenizer_init, and such an engine cannot compile a grammar to
        # replay in the first place.
        if not vllm_config.model_config.skip_tokenizer_init:
            self._grammar_stop_token_ids = _grammar_stop_token_ids(
                vllm_config, self.llm.get_tokenizer())
        self._maybe_init_reasoning_parser(reasoning_parser_name)
        if lora_adapter_path:
            await self._load_checkpoint_lora_adapter(lora_adapter_path)
        if profile is not None:
            started = await self.llm.collective_rpc(
                "start_engine_step_profile", args=(profile["start_step"], profile["num_steps"]))
            if started[0]:
                self._engine_step_profile_task = asyncio.create_task(self._take_engine_step_profile())
        self.state = WorkerLifecycleState.READY
        log_required_vllm_patches()
        logger.info("Worker %d initialized: model=%s", os.getpid(), engine_kwargs.get("model"))

    async def _load_checkpoint_lora_adapter(self, lora_path: str) -> None:
        import json

        from vllm.lora.request import LoRARequest

        cfg_path = os.path.join(lora_path, "adapter_config.json")
        is_3d = False
        if os.path.isfile(cfg_path):
            with open(cfg_path) as f:
                adapter_cfg = json.load(f)
            is_3d = bool(isinstance(adapter_cfg, dict) and adapter_cfg.get("target_parameters"))
        request = LoRARequest(
            lora_name="default",
            lora_int_id=1,
            lora_path=await self._served_checkpoint_lora_path(lora_path),
            load_inplace=True,
            is_3d_lora_weight=is_3d,
        )
        added = await self.llm.add_lora(request)
        if not added:
            raise RuntimeError(f"vLLM failed to load LoRA adapter from {lora_path}")
        # vLLM only checks leaf names on load; a module that matches no served layer is silently dropped.
        unbound_per_rank = await self.llm.collective_rpc("unbound_lora_modules", args=(1,))
        never_bound = set.intersection(*(set(names) for names in unbound_per_rank)) if unbound_per_rank else set()
        if never_bound:
            raise RuntimeError(
                f"LoRA adapter {lora_path} has {len(never_bound)} module(s) that match no served module, "
                f"e.g. {sorted(never_bound)[:3]}"
            )
        self._active_lora_int_id = 1
        self._active_lora_name = "default"
        self._active_lora_is_3d = is_3d
        logger.info("Loaded checkpoint LoRA adapter from %s (3d=%s)", lora_path, is_3d)

    async def _served_checkpoint_lora_path(self, lora_path: str) -> str:
        """``lora_path``, or a copy whose tensor names use the served module tree (as LoRA weight sync remaps them)."""
        from safetensors import safe_open
        from safetensors.torch import save_file

        weights_path = os.path.join(lora_path, "adapter_model.safetensors")
        if not os.path.isfile(weights_path):
            return lora_path
        with safe_open(weights_path, framework="pt") as handle:
            names = list(handle.keys())
            served = (await self.llm.collective_rpc("served_lora_names", args=(names,)))[0]
            if served == names:
                return lora_path
            tensors = {served_name: handle.get_tensor(name) for name, served_name in zip(names, served)}
            metadata = handle.metadata()
        # vLLM may reload the adapter from this path after an LRU eviction, so it lives as long as the worker.
        self._served_checkpoint_lora_dir = tempfile.TemporaryDirectory(prefix="arctic-checkpoint-lora-")
        served_dir = self._served_checkpoint_lora_dir.name
        shutil.copy(os.path.join(lora_path, "adapter_config.json"), served_dir)
        save_file(tensors, os.path.join(served_dir, "adapter_model.safetensors"), metadata=metadata)
        logger.info("Remapped checkpoint LoRA adapter %s to served module names under %s", lora_path, served_dir)
        return served_dir

    def _maybe_init_reasoning_parser(self, reasoning_parser_name: str | None) -> None:
        if not reasoning_parser_name:
            return
        from vllm.reasoning import ReasoningParserManager

        parser_cls = ReasoningParserManager.get_reasoning_parser(reasoning_parser_name)
        self._reasoning_parser = parser_cls(self.llm.get_tokenizer())
        logger.info("Worker %d reasoning parser enabled: %s", os.getpid(), reasoning_parser_name)

    def _is_reasoning_open(self, prompt_ids: Any) -> bool:
        """Whether the last think-start token comes after the last think-end token."""
        parser = self._reasoning_parser
        start_token_id = getattr(parser, "start_token_id", None)
        end_token_id = getattr(parser, "end_token_id", None)
        if start_token_id is None or end_token_id is None:
            return False
        if is_token_tensor(prompt_ids):
            import numpy as np

            ids = prompt_ids.numpy()
            starts = np.flatnonzero(ids == start_token_id)
            if start_token_id == end_token_id:
                return starts.size > 0
            ends = np.flatnonzero(ids == end_token_id)
            return (starts[-1] if starts.size else -1) > (ends[-1] if ends.size else -1)
        last_start = -1
        last_end = -1
        for index, token_id in enumerate(prompt_ids):
            if token_id == start_token_id:
                last_start = index
            elif token_id == end_token_id:
                last_end = index
        return last_start > last_end

    def _prefill_think_for_generation(
        self,
        prompt: Any,
        *,
        enable_thinking: bool | None,
    ) -> tuple[str | list[int], list[int], bool | None]:
        if is_token_tensor(prompt):
            return self._prefill_think_for_token_tensor(prompt, enable_thinking=enable_thinking)
        if isinstance(prompt, list):
            prompt_ids = [int(token_id) for token_id in prompt]
        else:
            prompt_ids = []

        if enable_thinking is None:
            reasoning_ended = self._reasoning_ended_for_prompt(prompt_ids) if prompt_ids else None
            return prompt, prompt_ids, reasoning_ended

        if not enable_thinking:
            return prompt, prompt_ids, True

        parser = self._reasoning_parser
        start_token_id = getattr(parser, "start_token_id", None)
        if start_token_id is None:
            return prompt, prompt_ids, None

        if isinstance(prompt, list):
            if not self._is_reasoning_open(prompt_ids):
                prompt_ids = [*prompt_ids, int(start_token_id)]
            return prompt_ids, prompt_ids, False

        start_token = getattr(parser, "start_token", "<think>")
        prompt_text = str(prompt)
        if start_token not in prompt_text.rsplit("</think>", 1)[-1]:
            prompt_text = f"{prompt_text}{start_token}"
        return prompt_text, [], False

    def _prefill_think_for_token_tensor(
        self,
        prompt: Any,
        *,
        enable_thinking: bool | None,
    ) -> tuple[list[int], list[int], bool | None]:
        """The token-list contract, for a tensor: ``tolist()`` builds the one list vLLM gets."""
        prompt_ids = prompt.tolist()
        if enable_thinking is None:
            return prompt_ids, prompt_ids, self._reasoning_ended_for_prompt(prompt_ids)
        if not enable_thinking:
            return prompt_ids, prompt_ids, True
        start_token_id = getattr(self._reasoning_parser, "start_token_id", None)
        if start_token_id is None:
            return prompt_ids, prompt_ids, None
        if not self._is_reasoning_open(prompt):
            prompt_ids.append(int(start_token_id))
        return prompt_ids, prompt_ids, False

    def _reasoning_ended_for_prompt(self, prompt_ids: list[int]) -> bool | None:
        parser = self._reasoning_parser
        if parser is None or not hasattr(parser, "is_reasoning_end"):
            return None
        return bool(parser.is_reasoning_end(prompt_ids))

    async def _init_forced_routes(self) -> None:
        replies = await self.llm.collective_rpc("forced_route_support")
        reasons = {reason for reason in replies if reason is not None}
        self._force_routes_enabled = not reasons
        if reasons:
            logger.warning(
                "Router replay: re-prefilled prefix positions keep the engine's own routes, as before, because %s",
                "; ".join(sorted(reasons)),
            )

    def _maybe_init_router_replay_tx(
        self,
        engine_kwargs: dict[str, Any],
        router_replay_engine_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not engine_kwargs.get("enable_return_routed_experts"):
            return
        from arctic_platform.inference.server.router_replay import RouterReplayCacheTX
        import torch

        router_replay_engine_kwargs = router_replay_engine_kwargs or {}
        self._router_replay_tx_on_host = (
            router_replay_engine_kwargs.get(_ROUTER_REPLAY_CACHE_DEVICE_ENGINE_KEY, "cuda") == "cpu"
        )
        self._router_replay_staging_bytes = router_replay_engine_kwargs.get(
            _ROUTER_REPLAY_STAGING_BYTES_ENGINE_KEY
        )
        if self._router_replay_tx_on_host:
            tx_device = torch.device("cpu")
        elif _ray_blanked_cuda_visible_devices():
            # Avoid torch.cuda.* while CVD is still ''; keep TX on CPU until NCCL init.
            tx_device = torch.device("cpu")
            logger.warning(
                "router-replay TX cache on CPU (CUDA_VISIBLE_DEVICES=%r)",
                os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        else:
            tx_device = torch.device("cuda:0")
        max_bytes = int(
            router_replay_engine_kwargs.get(
                _ROUTER_REPLAY_MAX_CACHE_BYTES_ENGINE_KEY,
                16 * 1024**3,
            )
        )
        self._router_replay_tx = RouterReplayCacheTX(
            device=tx_device,
            max_bytes=max_bytes,
            send_while_generating=router_replay_engine_kwargs.get(
                ROUTER_REPLAY_SEND_WHILE_GENERATING_ENGINE_KEY, False
            ),
        )
        self._replica_label = f"pid={os.getpid()}"
        logger.info(
            "router-replay TX cache initialized max_bytes=%d device=%s",
            max_bytes,
            "host" if self._router_replay_tx_on_host else tx_device,
        )

    def _register_router_replay_shm(
        self,
        engine_kwargs: dict[str, Any],
        vllm_config: Any,
        model_id: str | None,
    ) -> None:
        if not engine_kwargs.get("enable_return_routed_experts"):
            return
        from arctic_platform.inference.server.router_replay.shm import (
            cleanup_scope,
            current_scope,
            register_expected_buffer,
        )

        scope = current_scope(None)
        cleanup_scope(scope=scope, model_id=model_id, stale_only=True)
        parallel_config = vllm_config.parallel_config
        instance_id = getattr(parallel_config, "data_parallel_rank", 0)
        dp_rank = getattr(parallel_config, "data_parallel_rank", 0)
        self._router_replay_shm_entry = register_expected_buffer(
            scope=scope,
            model_id=model_id,
            instance_id=instance_id,
            dp_rank=dp_rank,
            pid=os.getpid(),
        )
        self._router_replay_shm_scope = scope

    def _cleanup_registered_router_replay_shm(self) -> dict[str, Any] | None:
        if self._router_replay_shm_entry is None:
            return None
        from arctic_platform.inference.server.router_replay.shm import cleanup_entry

        result = cleanup_entry(self._router_replay_shm_entry, stale_only=False)
        logger.info("router-replay shm: cleanup result=%s", result)
        self._router_replay_shm_entry = None
        self._router_replay_shm_scope = None
        return result

    def _replay_action_masks(
        self,
        *,
        final_output: Any,
        result: dict[str, Any],
        sampling_params: Any,
        fallback_prompt_token_ids: Sequence[int],
        reasoning_ended: bool | None,
    ) -> Any | None:
        from arctic_platform.inference.server.action_mask_replay import build_action_masks_for_output

        prompt_token_ids = getattr(final_output, "prompt_token_ids", None)
        if prompt_token_ids is None:
            prompt_token_ids = fallback_prompt_token_ids
        completion_token_ids: Sequence[int] = result.get("token_ids") or []
        if getattr(final_output, "outputs", None):
            completion_token_ids = list(getattr(final_output.outputs[0], "token_ids", None) or completion_token_ids)
        grammar_stop_token_ids = tuple(
            set(self._grammar_stop_token_ids) | sampling_params.all_stop_token_ids)
        return build_action_masks_for_output(
            prompt_token_ids=list(prompt_token_ids or []),
            completion_token_ids=list(completion_token_ids),
            text=str(result.get("text") or ""),
            sampling_params=sampling_params,
            tokenizer=self.llm.get_tokenizer(),
            reasoning_parser=self._reasoning_parser,
            reasoning_ended=reasoning_ended,
            structured_outputs_enabled_in_reasoning=self._structured_outputs_enabled_in_reasoning,
            grammar_stop_token_ids=grammar_stop_token_ids,
        )

    def _supply_route_history(self, prefix_id: str | None, params: Any) -> Any:
        """Attach the named capture for the engine to force where it recomputes those positions; return it for the
        completion splice, or None when it is not here. An empty record still tracks the request's own rows."""
        import numpy as np

        history, prefix = {"layers": self._route_layers}, None
        if prefix_id is not None:
            try:
                prefix = self._router_replay_tx.get(prefix_id)
            except KeyError:  # another replica served the earlier request, or the cache evicted it
                pass
            else:
                # The engine gets the routing rows only; the splice keeps the capture itself (immutable chunks).
                rows = [chunk[:, : self._route_layers].cpu().numpy() for chunk in prefix.chunks]
                history.update(rows=b"".join(np.ascontiguousarray(r) for r in rows), dtype=rows[0].dtype.str)
                params.routed_experts_prompt_start = prefix.shape[0]
        params.extra_args = {**(params.extra_args or {}), FORCED_ROUTES_KEY: history}
        return prefix

    async def generate(self, prompt: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
        """Generate for one prompt: text, ``list[int]``, or a 1-D integer CPU tensor of token ids."""
        if self.state != WorkerLifecycleState.READY:
            raise RuntimeError(f"Worker not ready: state={self.state.value}")
        if getattr(self, "_stream_cleanup_failed", False):
            raise RuntimeError("Worker streaming cleanup unconfirmed")
        # Anything else would be stringified and generated from as text.
        if is_token_tensor(prompt):
            check_token_tensor(prompt)
        elif not isinstance(prompt, (str, list)):
            raise TypeError(
                f"Expected a text prompt, a token-id list or a 1-D token-id tensor, got {type(prompt).__name__}"
            )

        from vllm import SamplingParams

        sampling_params = dict(sampling_params)
        enable_thinking = _optional_bool(
            sampling_params.pop(_ENABLE_THINKING_PARAM_KEY, None),
            name=_ENABLE_THINKING_PARAM_KEY,
        )
        return_sampled_logprobs_only = bool(sampling_params.pop("return_sampled_logprobs_only", False))
        return_action_masks = bool(sampling_params.pop(_RETURN_ACTION_MASKS_PARAM_KEY, False))
        extra_args = dict(sampling_params.get("extra_args", None) or {})
        extra_args.pop(_RETURN_ACTION_MASKS_PARAM_KEY, None)
        extra_args.pop(_SAMPLED_TOPK_KEY, None)  # set only by staging the top-level key
        if FORCED_ROUTES_KEY in extra_args:  # an out-of-range expert id there would fault the engine's gather
            raise ValueError(f"{FORCED_ROUTES_KEY} is set by the server from {_REPLAY_PREFIX_ID_PARAM_KEY}")
        prefix_replay_id = extra_args.pop(_REPLAY_PREFIX_ID_PARAM_KEY, None)
        if extra_args:
            sampling_params["extra_args"] = extra_args
        else:
            sampling_params.pop("extra_args", None)
        sample_id = sampling_params.pop(_SAMPLE_ID_PARAM_KEY, None)
        if sample_id is not None and not isinstance(sample_id, str):
            sample_id = str(sample_id)
        replay_id = sampling_params.pop(_REPLAY_ID_PARAM_KEY, None)
        if replay_id is not None and not isinstance(replay_id, str):
            replay_id = str(replay_id)
        if replay_id is not None and sample_id is None:
            raise ValueError(f"{_REPLAY_ID_PARAM_KEY} requires {_SAMPLE_ID_PARAM_KEY}")
        if prefix_replay_id is not None and replay_id is None:
            raise ValueError(f"{_REPLAY_PREFIX_ID_PARAM_KEY} requires {_REPLAY_ID_PARAM_KEY}")
        return_back_router_info = bool(
            sampling_params.pop(_ROUTER_REPLAY_RETURN_INFO_PARAM_KEY, False)
        )
        stop_token_sequences = _normalize_stop_token_sequences(
            sampling_params.pop(_ROUTER_REPLAY_STOP_TOKEN_SEQUENCES_PARAM_KEY, None)
        )
        router_replay_required = sample_id is not None and self._router_replay_tx is not None
        if router_replay_required and _has_string_stop(sampling_params) and not stop_token_sequences:
            raise ValueError(
                "Router replay generation with string stop requires dss_stop_token_sequences."
            )
        if stop_token_sequences:
            sampling_params.pop("stop", None)
            extra_args = dict(sampling_params.pop("extra_args", None) or {})
            extra_args[_ROUTER_REPLAY_STOP_TOKEN_SEQUENCES_PARAM_KEY] = stop_token_sequences
            sampling_params["extra_args"] = extra_args
        # Park the dense-prompt-logprobs opt-in in extra_args so SamplingParams
        # accepts it and the engine-side patch can read it back off the request.
        _stage_dense_prompt_logprobs(sampling_params)
        _stage_dense_sample_logprobs(
            sampling_params, sampled_logprobs_only=return_sampled_logprobs_only, engine=self.llm
        )
        _coerce_structured_outputs_params(sampling_params)
        params = SamplingParams(**sampling_params)
        if router_replay_required and params.routed_experts_prompt_start:
            raise ValueError("A full router-replay capture requires routed_experts_prompt_start=0")
        admitted_prefix = None
        if router_replay_required and self._force_routes_enabled:
            admitted_prefix = self._supply_route_history(prefix_replay_id, params)
            if admitted_prefix is None:
                prefix_replay_id = None
        request_id = str(uuid4())
        effective_prompt, prompt_token_ids, reasoning_ended = self._prefill_think_for_generation(
            prompt,
            enable_thinking=enable_thinking,
        )

        if isinstance(effective_prompt, list):
            prompt_input: Any = {"prompt_token_ids": effective_prompt}
        else:
            prompt_input = effective_prompt
        from arctic_platform.inference import envs

        salt_mode = envs.ARCTIC_INFERENCE_SALT_PREFIX_BY_WEIGHTS
        if salt_mode not in ("", "0"):
            if isinstance(prompt_input, str):
                prompt_input = {"prompt": prompt_input}
            salt = f"weights-{self._weight_loads}"
            if salt_mode == "trajectory" and sample_id is not None:
                salt = f"{salt}:{sample_id}"
            prompt_input = {**prompt_input, "cache_salt": salt}

        final_output = await self._generate_once(
            prompt_input,
            params,
            request_id,
            reasoning_ended=reasoning_ended,
            lora_request=self._active_lora_request(),
        )
        result = _result_from_output(
            final_output,
            return_sampled_logprobs_only=return_sampled_logprobs_only,
            cache_tx=self._router_replay_tx,
            sample_id=sample_id,
            replay_id=replay_id,
            prefix_replay_id=prefix_replay_id,
            request_id=request_id,
            replica_label=self._replica_label,
            return_back_router_info=return_back_router_info,
            admitted_prefix=admitted_prefix,
        )
        if self._return_reasoning_content:
            self._apply_reasoning_parser(result, reasoning_ended=reasoning_ended)
        if return_action_masks:
            result["action_masks"] = self._replay_action_masks(
                final_output=final_output,
                result=result,
                sampling_params=params,
                fallback_prompt_token_ids=prompt_token_ids,
                reasoning_ended=reasoning_ended,
            )
        return result

    def _apply_reasoning_parser(self, result: dict[str, Any], *, reasoning_ended: bool | None = None) -> None:
        if self._reasoning_parser is None or not result.get("text"):
            return
        # `request` is only used by chat/responses-specific parsers; the
        # think-token parsers (qwen3, deepseek_r1, ...) ignore it, and we have
        # no request object on this raw generate path, so pass None.
        reasoning, content = _extract_reasoning_content(
            self._reasoning_parser,
            result["text"],
            reasoning_ended=reasoning_ended,
        )
        reasoning_token_ids, content_token_ids = _split_reasoning_content_token_ids(
            self._reasoning_parser,
            result.get("token_ids") or [],
            # Text the parser kept whole as content (e.g. a lone </think>) keeps all its ids as content.
            reasoning_ended=reasoning_ended or (reasoning is None and content == result["text"]),
        )
        result["reasoning"] = reasoning
        result["content"] = content
        result["reasoning_token_ids"] = reasoning_token_ids
        result["content_token_ids"] = content_token_ids

    async def _take_engine_step_profile(self) -> None:
        """Wait for rank 0's profiling session to end, then hold its files for the next drain_metrics."""
        from arctic_platform.inference.server import engine_step_profile
        try:
            while (files := (await self.llm.collective_rpc("take_engine_step_profile"))[0]) is None:
                await asyncio.sleep(engine_step_profile.POLL_S)
        except Exception:
            # Generation does not depend on the profile; the engine keeps serving without it.
            logger.warning("engine step profile: could not take the trace from rank 0", exc_info=True)
            return
        if not files:
            logger.warning("engine step profile: the session ended without files (see rank 0's profiler warning)")
            return
        logger.info("engine step profile: %s", {name: len(data) for name, data in files.items()})
        self._engine_step_profile_files = files

    async def is_healthy(self) -> bool:
        if self.llm is not None and self.state == WorkerLifecycleState.READY:
            # Raises EngineDeadError once the engine core has died; the lifecycle state does not change.
            await self.llm.check_health()
        return self.llm is not None and self.state in (
            WorkerLifecycleState.READY,
            WorkerLifecycleState.SLEEPING,
            WorkerLifecycleState.WEIGHTS_READY,
        )

    def get_state(self) -> str:
        return self.state.value

    def drain_metrics(self) -> dict[str, Any]:
        """Drain snapshots and return lifetime counters without resetting them."""
        from arctic_platform.inference.server.action_mask_replay import (
            action_mask_replay_cache_stats,
        )

        payload = {
            "pid": os.getpid(),
            "snapshots": get_collector().drain_snapshots(),
            "engine_totals": get_collector().totals(),
            "spec_decoding": get_collector().spec_decoding_totals(),
            "action_mask_replay_cache": action_mask_replay_cache_stats(),
            "host_memory": _host_memory(),
        }
        if self._engine_step_profile_files is not None:
            payload["engine_step_profile"] = self._engine_step_profile_files
            self._engine_step_profile_files = None
        return payload

    def num_waiting_reqs(self) -> int:
        return get_collector().num_waiting_reqs

    def set_replica_id(self, replica_id: int) -> None:
        """Tell this worker its position in the replica pool so that the
        snapshots it emits carry a stable replica identifier."""
        get_collector().set_replica_id(int(replica_id))

    def pid(self) -> int:
        return os.getpid()

    def get_node_id(self) -> str:
        """The Ray node (pod) this actor runs on, which ReplicaPool numbers slots by."""
        return ray.get_runtime_context().get_node_id()

    async def init_router_replay(
        self,
        master_addr: str,
        master_port: int,
        rank: int,
        world_size: int,
        is_server: bool = False,
    ) -> dict[str, Any]:
        await self._wait_for_router_replay_send()
        if self._router_replay_tx is None:
            raise RuntimeError("router-replay TX cache is not initialized")
        from arctic_platform.inference.server.router_replay import (
            RouterReplayCacheTX,
            init_router_replay_group,
        )
        import torch

        # Re-clear if CVD was blanked again. Prefer runtime device count over
        # is_available() (NVML can lie after an empty-CVD probe).
        if _clear_ray_blanked_cuda_visible_devices():
            logger.info(
                "Cleared empty CUDA_VISIBLE_DEVICES before router-replay NCCL"
            )
        raw_count = int(torch._C._cuda_getDeviceCount())
        if raw_count <= 0:
            raise RuntimeError(
                "router-replay NCCL requires CUDA on InferenceWorker after "
                f"clearing empty CVD (runtime_device_count={raw_count}, "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
                f"is_available={torch.cuda.is_available()})"
            )
        tx_device = torch.device("cuda:0")
        if not self._router_replay_tx_on_host and self._router_replay_tx.device != tx_device:
            max_bytes = self._router_replay_tx.max_bytes
            self._router_replay_tx = RouterReplayCacheTX(
                device=tx_device,
                max_bytes=max_bytes,
            )
            logger.info("Moved router-replay TX cache to %s for NCCL", tx_device)

        if self._router_replay_group is not None:
            self._router_replay_group.close()
        self._router_replay_group = init_router_replay_group(
            role="sender",
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
            device=tx_device,
            is_server=is_server,
            staging_bytes=self._router_replay_staging_bytes,
        )
        return {"status": "ok", "rank": rank, "world_size": world_size}

    async def _wait_for_router_replay_send(self) -> None:
        while self._router_replay_send_task is not None:
            await asyncio.wait((self._router_replay_send_task,))

    async def _send_host_router_replay(self) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(self._router_replay_group.send, self._router_replay_tx)
        finally:
            self._router_replay_send_task = None

    async def send_router_replay(self) -> dict[str, Any]:
        await self._wait_for_router_replay_send()
        if self._router_replay_group is None:
            raise RuntimeError("router-replay sender group is not initialized")
        if self._router_replay_tx is None:
            raise RuntimeError("router-replay TX cache is not initialized")
        if self._router_replay_tx.send_while_generating:
            self._router_replay_send_task = asyncio.create_task(self._send_host_router_replay())
            result = await asyncio.shield(self._router_replay_send_task)
            result["tx_stats"] = self._router_replay_tx.stats()
            return result
        import torch

        group, cache_tx = self._router_replay_group, self._router_replay_tx
        stream = None
        if group.device.type == "cuda":
            from vllm.utils.torch_utils import current_stream

            stream = current_stream()

        def send() -> dict[str, Any]:
            if stream is not None:
                # vLLM's setter: PyNccl and the exchange's sync stay on the stream the cache's copies are queued on.
                torch.cuda.set_stream(stream)
            return group.send(cache_tx)

        # Off the event loop: discards, health checks and metrics are answered while the exchange blocks.
        result = await asyncio.to_thread(send)
        result["tx_stats"] = cache_tx.stats()
        return result

    async def discard_router_replay(self, sample_ids: list[str]) -> dict[str, Any]:
        if self._router_replay_tx is None:
            return {"status": "no_cache", "removed": 0}
        removed = self._router_replay_tx.discard(sample_ids)
        return {"status": "ok", "removed": removed, "tx_stats": self._router_replay_tx.stats()}

    async def close_router_replay(self) -> dict[str, Any]:
        await self._wait_for_router_replay_send()
        if self._router_replay_group is not None:
            self._router_replay_group.close()
            self._router_replay_group = None
        if self._router_replay_tx is not None:
            self._router_replay_tx.clear()
        return {"status": "ok"}

    # ------------------------------------------------------------------
    # Sleep / Wake
    # ------------------------------------------------------------------

    @stream_lifecycle_change
    async def sleep(self, level: int = 1) -> dict[str, Any]:
        """Free GPU memory by offloading weights and/or KV cache.

        Args:
            level: 1 = free KV cache only, 2 = free KV cache + weights.
        """
        if self.state not in (
            WorkerLifecycleState.READY,
            WorkerLifecycleState.WEIGHTS_READY,
        ):
            raise RuntimeError(f"Cannot sleep: worker state is {self.state.value}")
        await self.llm.collective_rpc("sleep", kwargs={"level": level})
        self.state = WorkerLifecycleState.SLEEPING
        logger.info("Worker %d sleeping (level=%d)", os.getpid(), level)
        return {"status": "sleeping", "level": level}

    async def wake_up(self, tags: list[str] | None = None) -> dict[str, Any]:
        """Restore GPU memory (reverse of :meth:`sleep`).

        A colocated sync calls this twice: ``tags=["weights"]`` leaves the
        worker in ``weights_ready`` with the KV cache still discarded, then
        ``tags=["kv_cache"]`` allocates the cache and returns to ``ready``.
        Treating the first call as a full wake drops the second one, and the
        next generate reads the freed KV cache.

        Args:
            tags: What to restore, e.g. ``["weights"]`` or ``["kv_cache"]``.
                ``None`` or both tags restores everything.
        """
        if self.state == WorkerLifecycleState.READY:
            return {"status": "already_ready"}

        if self.state == WorkerLifecycleState.WEIGHTS_READY:
            if _is_weights_only_wake(tags):
                return {"status": "already_weights_ready"}
            if not (_is_kv_only_wake(tags) or _is_full_wake(tags)):
                raise RuntimeError(
                    f"Cannot wake up from weights_ready with tags={tags!r}; "
                    "use tags=['kv_cache'] or a full wake"
                )
            return await self._wake_collective(
                tags=["kv_cache"],
                target_state=WorkerLifecycleState.READY,
            )

        if self.state != WorkerLifecycleState.SLEEPING:
            raise RuntimeError(f"Cannot wake up: worker state is {self.state.value}")

        if _is_kv_only_wake(tags):
            raise RuntimeError(
                "Cannot wake kv_cache only from sleeping; wake weights first "
                "(tags=['weights'])"
            )

        target = (
            WorkerLifecycleState.READY
            if _is_full_wake(tags)
            else WorkerLifecycleState.WEIGHTS_READY
        )
        return await self._wake_collective(tags=tags, target_state=target)

    async def _wake_collective(
        self,
        tags: list[str] | None,
        target_state: WorkerLifecycleState,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if tags is not None:
            kwargs["tags"] = tags
        await self.llm.collective_rpc("wake_up", kwargs=kwargs)
        self.state = target_state
        logger.info(
            "Worker %d awake (tags=%s, state=%s)",
            os.getpid(),
            tags,
            self.state.value,
        )
        status = "ready" if target_state == WorkerLifecycleState.READY else "weights_ready"
        return {"status": status}

    # ------------------------------------------------------------------
    # Weight sync
    # ------------------------------------------------------------------

    @stream_lifecycle_change
    async def pause_generation(
        self,
        mode: str = "keep",
        clear_cache: bool = False,
    ) -> dict[str, Any]:
        if mode not in {"keep", "abort"}:
            raise ValueError(f"Unknown pause_generation mode: {mode!r}. Use: keep, abort")
        if self.state != WorkerLifecycleState.READY or self.llm is None:
            return {"status": "skipped", "reason": f"state={self.state.value}"}
        await self.llm.pause_generation(mode=mode, clear_cache=clear_cache)
        self._stream_engine_paused = True
        logger.info(
            "Worker %d pause_generation(mode=%s, clear_cache=%s)",
            os.getpid(),
            mode,
            clear_cache,
        )
        return {"status": "paused", "mode": mode, "clear_cache": clear_cache}

    async def freeze_generation(self) -> dict[str, Any]:
        """Hold in-flight requests in place; unlike pause_generation, streams stay open
        and new ones queue. An engine that is already paused is left to its pauser."""
        if self.state != WorkerLifecycleState.READY or self.llm is None:
            return {"status": "skipped", "reason": f"state={self.state.value}"}
        if await self.llm.is_paused():
            return {"status": "skipped", "reason": "already paused"}
        await self.llm.pause_generation(mode="keep", clear_cache=False)
        return {"status": "frozen"}

    async def resume_generation(self) -> dict[str, Any]:
        if self.state != WorkerLifecycleState.READY or self.llm is None:
            return {"status": "skipped", "reason": f"state={self.state.value}"}
        await self.llm.collective_rpc("_arl_cuda_sync")
        await self.llm.resume_generation()
        self._stream_engine_paused = False
        logger.info("Worker %d cuda barrier + resume_generation", os.getpid())
        return {"status": "resumed"}

    async def reset_prefix_cache(
        self,
        timeout_s: float = 0.0,
        retry_interval_s: float = 0.1,
    ) -> dict[str, Any]:
        if self.state != WorkerLifecycleState.READY or self.llm is None:
            return {
                "status": "skipped",
                "reset_ok": False,
                "reason": f"state={self.state.value}",
                "attempts": 0,
            }
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        attempts = 0
        while True:
            attempts += 1
            reset_ok = bool(await self.llm.reset_prefix_cache())
            logger.info(
                "Worker %d reset prefix cache: ok=%s attempts=%d",
                os.getpid(),
                reset_ok,
                attempts,
            )
            if reset_ok or time.monotonic() >= deadline:
                return {
                    "status": "ok" if reset_ok else "failed",
                    "reset_ok": reset_ok,
                    "attempts": attempts,
                }
            await asyncio.sleep(max(0.01, float(retry_interval_s)))

    @stream_lifecycle_change
    async def sync_weights(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        direct_mode: bool = False,
        reverse: bool = False,
    ) -> dict[str, Any]:
        """Receive + load weights on all TP workers via a single call."""
        results = await self.llm.collective_rpc(
            "sync_weights",
            args=(master_addr, master_port, rank_offset, world_size,
                  bucket_size, engine_only, direct_mode, reverse),
        )
        self._weight_loads += 1
        return _with_rank_recv_l2_sq(results)

    @stream_lifecycle_change
    async def sync_weights_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        weight_format: str = "vllm",
    ) -> dict[str, Any]:
        """Receive + load weights on all TP workers via NCCL broadcast (rank 0 = trainer).

        A weight load returns each TP rank's ``recv_l2_sq`` in ``rank_recv_l2_sq`` and the
        sum of squares of the parameters it holds afterwards in ``rank_model_l2_sq_after``.
        When ``envs.ARCTIC_INFERENCE_DUMP_PARAM_L2`` is set (opt-in, default off),
        each TP rank's full-model and loaded-destination L2 maps are gathered here.
        Mapping and skip artifacts remain on the rank-0 result for TP1 trace
        validation.
        """
        results = await self.llm.collective_rpc(
            "sync_weights_broadcast",
            args=(master_addr, master_port, rank_offset, world_size,
                  bucket_size, engine_only, weight_format),
        )
        results = maybe_collect_broadcast_verification(results, engine_only=engine_only, llm=self.llm, rank_offset=rank_offset)
        self._weight_loads += 1
        if not results:
            return {}
        if not engine_only:
            # Every rank receives and loads the whole model: rank 0's reply carries each rank's memory figures.
            results[0]["rank_memory"] = [
                {key: value for key, value in r.items() if key.startswith(("mem_", "device_"))} for r in results
            ]
        from arctic_platform.inference import envs
        head = dict(results[0]) if engine_only else _with_rank_recv_l2_sq(results)
        if not engine_only:
            rank_sums = []
            for result in results:
                value = result.get("model_l2_sq_after") if isinstance(result, dict) else None
                rank_sums.append(value if isinstance(value, float) and math.isfinite(value) else None)
            head["rank_model_l2_sq_after"] = rank_sums
        if not envs.ARCTIC_INFERENCE_DUMP_PARAM_L2:
            return head
        # Verification path only: preserve the original full-model trace and
        # gather the loaded-only trace under a distinct field.
        head["all_rank_param_l2"] = [
            (r.get("param_l2") if isinstance(r, dict) else None) for r in results
        ]
        head.pop("param_l2", None)
        if head.get("loaded_destination_trace_collected"):
            head["all_rank_loaded_param_l2"] = [
                (
                    r.get("loaded_param_l2")
                    if isinstance(r, dict)
                    else None
                )
                for r in results
            ]
            head.pop("loaded_param_l2", None)
        return head

    @stream_lifecycle_change
    async def sync_lora_weights_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        lora_int_id: int,
        lora_name: str,
        lora_config: dict[str, Any],
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        staging: str = "cpu",
        evict_first: bool = True,
    ) -> dict[str, Any]:
        """Install a LoRA adapter on all TP workers via NCCL broadcast, then make
        it this replica's active adapter. ``engine_only`` does just the NCCL
        rendezvous.
        """
        results = await self.llm.collective_rpc(
            "sync_lora_weights_broadcast",
            args=(master_addr, master_port, rank_offset, world_size,
                  lora_int_id, lora_name, lora_config, bucket_size,
                  engine_only, staging, evict_first),
        )
        results = maybe_collect_broadcast_verification(results, engine_only=engine_only, llm=self.llm, rank_offset=rank_offset)
        if not engine_only:
            self._active_lora_int_id = lora_int_id
            self._active_lora_name = lora_name
            self._active_lora_is_3d = bool(
                results[0].get("is_3d_lora_weight", False) if results else False
            )
            return _with_rank_recv_l2_sq(results)
        return results[0] if results else {}

    @stream_lifecycle_change
    async def sync_spec_weights(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        reverse: bool = False,
    ) -> dict[str, Any]:
        """Receive + load spec (drafter) model weights on all TP workers."""
        results = await self.llm.collective_rpc(
            "sync_spec_weights",
            args=(master_addr, master_port, rank_offset, world_size,
                  bucket_size, engine_only, reverse),
        )
        return results[0] if results else {}

    async def load_weights_cuda_ipc(self, ipc_payload: dict) -> dict[str, Any]:
        """Load weights from CUDA IPC handles (zero-copy, same GPU)."""
        results = await self.llm.collective_rpc(
            "load_weights_cuda_ipc", args=(ipc_payload,),
        )
        self._weight_loads += 1
        return _with_rank_recv_l2_sq(results)

    async def load_weights_cuda_ipc_chunk(
        self, ipc_payload: dict, validate_names=None,
    ) -> dict[str, Any]:
        """Stream a single CUDA IPC param chunk (low-memory weight sync)."""
        results = await self.llm.collective_rpc(
            "load_weights_cuda_ipc_chunk",
            args=(ipc_payload, validate_names),
        )
        self._weight_loads += 1
        return _with_rank_recv_l2_sq(results)

    async def load_weights_from_shm_path(self, path: str) -> dict[str, Any]:
        """Load weights from a shared-memory file path."""
        results = await self.llm.collective_rpc(
            "load_weights_from_shm_path", args=(path,),
        )
        self._weight_loads += 1
        return _with_rank_recv_l2_sq(results)

    async def compute_weight_norm(self) -> dict[str, Any]:
        """Global L2 norm of the engine's live weights, summed across TP ranks.

        Tensor parallelism and a quantized engine return an error result with
        ``disable`` set, rather than a norm. Adding the ranks up is only a whole
        model when every tensor is sharded, and a tensor each rank keeps whole (an
        ``RMSNorm`` weight, a ``ReplicatedLinear`` weight, a row-parallel bias) would
        land in the total once per rank. A sleeping sampler has those weights unmapped;
        reading them is a CUDA fault that kills the engine, so that state returns an
        error and does not set ``disable`` (sleep is temporary). This is a debug
        check: the weight sync's own ``checksum_match`` shows the sampler received
        the trainer's weights, at any TP size.
        """
        if self.state not in (WorkerLifecycleState.READY, WorkerLifecycleState.WEIGHTS_READY):
            return {
                "error_code": "weight_norm_unavailable",
                "error": f"weight norm is not read while the sampler is {self.state.value}",
            }
        results = await self.llm.collective_rpc("compute_weight_norm")
        for result in results:
            if result.get("error_code"):
                unavailable = {
                    "error_code": "weight_norm_unavailable",
                    "error": result.get("error", result["error_code"]),
                }
                if result.get("disable"):
                    unavailable["disable"] = True
                return unavailable
        tp_size = max((r.get("tp_size", 1) for r in results), default=1)
        if tp_size > 1:
            return {
                "error_code": "weight_norm_unavailable",
                "error": (
                    "compute_weight_norm is exact only at tensor_parallel_size=1, and this "
                    f"engine runs tensor_parallel_size={tp_size}. Replicated tensors would be "
                    "counted once per rank, so the norm would not be comparable to the "
                    "training engine's. The weight sync result's checksum_match verifies "
                    "the sync at any tensor_parallel_size."
                ),
                "disable": True,
            }
        sq_sum = sum(r["sq_sum"] for r in results)
        num_params = sum(r["num_params"] for r in results)
        return {"norm": sq_sum**0.5, "sq_sum": sq_sum, "num_params": num_params}

    async def close_weight_sync(self) -> dict[str, Any]:
        """Destroy persistent NCCLEngine on all TP workers."""
        results = await self.llm.collective_rpc("close_weight_sync")
        return results[0] if results else {}

    def shutdown(self) -> None:
        if self._engine_step_profile_task is not None:
            self._engine_step_profile_task.cancel()
        self._cleanup_registered_router_replay_shm()
        if self.llm is not None:
            # semi_p engine holds an out-of-process Instance; tear it down.
            close = getattr(self.llm, "close", None)
            if callable(close):
                close()
            del self.llm
            self.llm = None
        self.state = WorkerLifecycleState.UNINITIALIZED
