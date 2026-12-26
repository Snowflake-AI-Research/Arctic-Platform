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

"""Shared loss / post-processor registries used by RL and SFT pipelines."""

from __future__ import annotations

import importlib
from typing import Callable
from typing import Dict
from typing import Iterable
from typing import Set

POST_PROCESSORS: Dict[str, Callable] = {}
LOSS_FNS: Dict[str, Callable] = {}
BATCHING_CALLBACK_ATTR = "_arctic_batching_callback"
VALIDATION_CALLBACK_ATTR = "_arctic_validation_callback"
PACKED_LOSS_REDUCTION_ATTR = "_arctic_packed_loss_reduction"
MODEL_CALL_COUNT_CALLBACK_ATTR = "_arctic_model_call_count_callback"
MODEL_FORWARD_CALLBACK_ATTR = "_arctic_model_forward_callback"
METRICS_CALLBACK_ATTR = "_arctic_metrics_callback"
MODEL_CALL_RUNNER_ATTR = "_arctic_model_call_runner"
SUMMED_METRICS_ATTR = "_arctic_summed_metrics"
LOSS_CAPABILITIES_ATTR = "_arctic_loss_capabilities"
# The loss divides by a request-wide token count from meta, so each model call's loss is already its share of the
# request's and the calls' losses add up without a packed reduction, however many calls a token budget cuts. Defined
# here rather than with the other capability names in ``rl.processors.base_loss`` so the SFT losses can declare it
# without importing ``rl.processors``, which imports them.
NORMALIZES_BY_REQUEST_TOKENS = "normalizes_by_request_tokens"
REFUSES_ACTION_MASKS = "refuses_action_masks"

# Metric names a loss fn declared additive via ``register_loss_fn(...,
# summed_metrics=...)``. Flat union rather than per-loss-fn: the reducers in
# ``common.utils.batch`` run on metric dicts that have already been merged
# across microbatches, gradient accumulation, and DP ranks, so no loss-fn
# context survives to the reduction. Names must therefore stay globally unique,
# which the loss-fn prefixes already enforce.
DECLARED_SUMMED_METRICS: Set[str] = set()

# Built-in public names. ``register_*`` may add more; colliding a public name
# with a *different* callable raises. ``_``-prefixed names are test-only and
# may overwrite.
PUBLIC_LOSS_FNS = frozenset(
    {
        "ap_grpo",
        "ap_grpo_echo_v1",
        "ap_grpo_mixed_v1",
        "grpo",
        "grpo_echo_v1",
        "grpo_mixed_v1",
        "sft",
        "sft_ce",
        "verl_grpo",
        "trl_grpo",
        "weighted_logprob_sum",
        "causal_cross_entropy",
        "weighted_cross_entropy",
    }
)
PUBLIC_POST_PROCESSORS = frozenset(
    {
        "identity",
        "compute_entropy_and_logprobs",
        "ap_compute_logprobs",
        "compute_logprobs",
        "compute_entropy",
        "apply_temperature",
    }
)


def _is_public_registry_name(name: str) -> bool:
    return bool(name) and not name.startswith("_")


def _bind_registry(registry: dict, name: str, fn: Callable) -> None:
    """Store *fn* under *name*; refuse a public-name overwrite by another callable."""
    existing = registry.get(name)
    if existing is not None and existing is not fn and _is_public_registry_name(name):
        raise ValueError(f"refusing to overwrite registered {name!r} with a different callable")
    registry[name] = fn


def register_post_processor(name: str):
    """Register a post-forward processor under *name*."""

    def decorator(fn: Callable) -> Callable:
        _bind_registry(POST_PROCESSORS, name, fn)
        return fn

    return decorator


def is_declared_summed_metric(name: str) -> bool:
    """Whether some registered loss fn declared *name* as an additive metric."""
    return name in DECLARED_SUMMED_METRICS


def register_loss_fn(
    name: str,
    *,
    batching_callback: Callable | None = None,
    validation_callback: Callable | None = None,
    packed_loss_reduction: Callable | None = None,
    model_call_count_callback: Callable | None = None,
    model_forward_callback: Callable | None = None,
    metrics_callback: Callable | None = None,
    model_call_runner: Callable | None = None,
    summed_metrics: Iterable[str] = (),
):
    """Register a loss function and its optional execution contracts.

    ``model_call_count_callback`` validates a list of model-call counts before
    execution without exposing objective config to dispatchers. DSS's
    coordinator passes every worker shard's count. The native DeepSpeed worker
    passes ``[gradient_accumulation_steps()]``, the same on every rank, so its
    check agrees across ranks. ``execute_calls`` passes its schedule's length,
    which ``plan_calls`` makes the same on every shard of a request.

    ``model_forward_callback`` is ``BaseLoss.model_forward_callback`` for a
    function loss: it amends the model kwargs and names the extra model outputs
    the loss reads.

    ``metrics_callback`` derives objective-owned response metrics after generic
    worker aggregation.

    ``model_call_runner`` replaces ``run_pipeline`` for each of the loss's planned
    model calls; ``execute_calls`` passes it the same arguments and reads the same
    result (see ``BaseLoss.model_call_runner``). A loss with one runs only as
    planned calls, never in the worker's gradient-accumulation loop.

    ``summed_metrics`` names the metrics this loss fn emits that are additive
    across packed microbatches, gradient accumulation, and DP ranks, so the
    reducers sum them instead of averaging. Declaring a metric here is the
    explicit alternative to relying on the ``loss_term_*`` / ``*_sum`` /
    ``*_count`` naming convention, which stays in force for undeclared keys
    (see ``common.utils.batch.metric_is_summed``).

    """
    declared = frozenset(summed_metrics)

    def decorator(fn: Callable) -> Callable:
        if batching_callback is not None:
            existing = getattr(fn, BATCHING_CALLBACK_ATTR, None)
            if existing is not None and existing is not batching_callback:
                raise ValueError(f"refusing to replace batching_callback on registered {name!r}")
        if validation_callback is not None:
            existing = getattr(fn, VALIDATION_CALLBACK_ATTR, None)
            if existing is not None and existing is not validation_callback:
                raise ValueError(f"refusing to replace validation_callback on registered {name!r}")
        if packed_loss_reduction is not None:
            existing = getattr(fn, PACKED_LOSS_REDUCTION_ATTR, None)
            if existing is not None and existing is not packed_loss_reduction:
                raise ValueError(f"refusing to replace packed_loss_reduction on registered {name!r}")
        if model_call_count_callback is not None:
            existing = getattr(fn, MODEL_CALL_COUNT_CALLBACK_ATTR, None)
            if existing is not None and existing is not model_call_count_callback:
                raise ValueError(f"refusing to replace model_call_count_callback on registered {name!r}")
        if model_forward_callback is not None:
            existing = getattr(fn, MODEL_FORWARD_CALLBACK_ATTR, None)
            if existing is not None and existing is not model_forward_callback:
                raise ValueError(f"refusing to replace model_forward_callback on registered {name!r}")
        if metrics_callback is not None:
            existing = getattr(fn, METRICS_CALLBACK_ATTR, None)
            if existing is not None and existing is not metrics_callback:
                raise ValueError(f"refusing to replace metrics_callback on registered {name!r}")
        if model_call_runner is not None:
            existing = getattr(fn, MODEL_CALL_RUNNER_ATTR, None)
            if existing is not None and existing is not model_call_runner:
                raise ValueError(f"refusing to replace model_call_runner on registered {name!r}")
        # Bind first so a refused public-name overwrite cannot leak
        # ``summed_metrics`` into the process-global union.
        _bind_registry(LOSS_FNS, name, fn)
        if batching_callback is not None:
            setattr(fn, BATCHING_CALLBACK_ATTR, batching_callback)
        if validation_callback is not None:
            setattr(fn, VALIDATION_CALLBACK_ATTR, validation_callback)
        if packed_loss_reduction is not None:
            setattr(fn, PACKED_LOSS_REDUCTION_ATTR, packed_loss_reduction)
        if model_call_count_callback is not None:
            setattr(fn, MODEL_CALL_COUNT_CALLBACK_ATTR, model_call_count_callback)
        if model_forward_callback is not None:
            setattr(fn, MODEL_FORWARD_CALLBACK_ATTR, model_forward_callback)
        if metrics_callback is not None:
            setattr(fn, METRICS_CALLBACK_ATTR, metrics_callback)
        if model_call_runner is not None:
            setattr(fn, MODEL_CALL_RUNNER_ATTR, model_call_runner)
        if declared:
            setattr(fn, SUMMED_METRICS_ATTR, declared | getattr(fn, SUMMED_METRICS_ATTR, frozenset()))
            DECLARED_SUMMED_METRICS.update(declared)
        return fn

    return decorator


def declare_loss_capabilities(*capabilities: str):
    """Attach execution capabilities without changing function registration."""
    declared = frozenset(capabilities)

    def decorator(fn: Callable) -> Callable:
        setattr(
            fn,
            LOSS_CAPABILITIES_ATTR,
            declared | getattr(fn, LOSS_CAPABILITIES_ATTR, frozenset()),
        )
        return fn

    return decorator


def resolve_fn(registry: dict, name: str) -> Callable:
    """Look up *name* in registry; fall back to dotted-path import."""
    if name in registry:
        return registry[name]
    if "." not in name:
        known = sorted(key for key in registry if _is_public_registry_name(key) and "." not in key)
        hint = ""
        if name in {"cortex_grpo", "cortex_grpo_echo_v1"}:
            hint = " (did you mean 'grpo' / 'grpo_echo_v1'? AP variants are 'ap_grpo' / 'ap_grpo_echo_v1')"
        elif name == "cortex_compute_logprobs":
            hint = " (did you mean 'compute_logprobs'? AP variant is 'ap_compute_logprobs')"
        raise ValueError(f"unknown registry name {name!r}{hint}; known: {known}")
    module_path, fn_name = name.rsplit(".", 1)
    fn = getattr(importlib.import_module(module_path), fn_name)
    _bind_registry(registry, name, fn)
    return fn


# Back-compat alias used by older call sites.
_resolve_fn = resolve_fn
