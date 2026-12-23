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
"""Provider-neutral training diagnostic configuration."""

from __future__ import annotations

from typing import Any
from typing import Mapping

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StrictInt


def maybe_truncate_hidden_layers(model_config, debug, logger) -> None:
    """Keep the source layer boundary when constructing a diagnostic model with fewer live layers."""
    if debug.num_layers is None:
        return
    target = getattr(model_config, "text_config", model_config)
    original = target.num_hidden_layers
    layers = min(debug.num_layers, original)
    target._ap_original_num_hidden_layers = getattr(target, "_ap_original_num_hidden_layers", original)
    logger.warning(
        f"Setting the number of layers to {debug.num_layers} in the model config. This means "
        f"{original - layers} layers will not be loaded."
    )
    target.num_hidden_layers = layers
    if getattr(target, "layer_types", None) is not None:
        target.layer_types = target.layer_types[:layers]


class RouterStatsStrides(BaseModel):
    """Validated token/call strides for per-step router health statistics.

    Training-callback config only (``training_config.debug``). Not loader options:
    DSS filters these keys before building ``ModelSpec``.
    """

    model_config = ConfigDict(extra="forbid", validate_default=True)

    router_stats_sample_stride: StrictInt = Field(0, ge=0)
    router_stats_call_stride: StrictInt = Field(1, ge=1)


def training_debug_config(training_config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return ``training_config.debug`` with fallback to the legacy Prime-RL location."""
    debug_config = training_config.get("debug")
    source = "training_config.debug"
    if debug_config is None:
        prime_rl_config = training_config.get("prime_rl") or {}
        if not isinstance(prime_rl_config, Mapping):
            raise TypeError(f"training_config.prime_rl must be a mapping, got {type(prime_rl_config).__name__}")
        debug_config = prime_rl_config.get("debug")
        source = "training_config.prime_rl.debug"

    if debug_config is None:
        return {}
    if not isinstance(debug_config, Mapping):
        raise TypeError(f"{source} must be a mapping, got {type(debug_config).__name__}")
    return debug_config


def router_stats_strides(training_config: Mapping[str, Any]) -> tuple[int, int]:
    """Return the token and call strides of the per-step router health statistics; a token stride of 0 is off.

    Statistics are taken on every ``router_stats_call_stride``-th router call (default 1), and within it router
    entropy and replay agreement on every ``router_stats_sample_stride``-th token. Both values must be JSON
    integers. Forward-only calls are included in the totals reported at the next optimizer step.
    """
    debug = training_debug_config(training_config)
    opts = RouterStatsStrides.model_validate(
        {
            "router_stats_sample_stride": debug.get("router_stats_sample_stride", 0),
            "router_stats_call_stride": debug.get("router_stats_call_stride", 1),
        }
    )
    return opts.router_stats_sample_stride, opts.router_stats_call_stride


def gradient_sample_max_numel(training_config: Mapping[str, Any]) -> int:
    """Return the validated gradient-sampling element limit."""
    max_numel = int(training_debug_config(training_config).get("gradient_sample_max_numel", 0))
    if max_numel < 0:
        raise ValueError(
            f"gradient_sample_max_numel in the training debug config must be non-negative, got {max_numel}"
        )
    return max_numel


def gradient_norms_per_param(training_config: Mapping[str, Any]) -> bool:
    """Return whether ``step`` should report one gradient norm per parameter.

    A single global ``grad_norm`` averages a localized discrepancy away: a gradient that differs only in the
    lm_head, or only in one layer's attention projections, moves it by a hair that reads as precision noise. One
    norm per parameter localizes such a difference to a module in a single run, which is the difference between
    bisecting a model and reading an answer. It gathers every parameter's full gradient, so it is a debugging
    tool, not something to leave on in production.
    """
    value = training_debug_config(training_config).get("gradient_norms_per_param", False)
    if not isinstance(value, bool):
        raise TypeError(
            f"gradient_norms_per_param in the training debug config must be a bool, got {type(value).__name__}"
        )
    return value


def weight_sync_trace_enabled(training_config: Mapping[str, Any]) -> bool:
    """Return whether to collect per-parameter weight-sync diagnostics."""
    value = training_debug_config(training_config).get("weight_sync_trace", False)
    if not isinstance(value, bool):
        raise TypeError(f"weight_sync_trace in the training debug config must be a bool, got {type(value).__name__}")
    return value


def nccl_debug_enabled(training_config: Mapping[str, Any]) -> bool:
    """Resolve the benchmark-only mode from debug or the legacy training field."""
    value = training_debug_config(training_config).get("nccl_debug")
    if value is None:
        value = training_config.get("nccl_debug", False)
    if not isinstance(value, bool):
        raise TypeError("nccl_debug in the training debug config must be a bool")
    return value


def fault_dump_enabled(training_config: Mapping[str, Any], default: bool = False) -> bool:
    value = training_debug_config(training_config).get("fault_dump", default)
    if not isinstance(value, bool):
        raise TypeError("fault_dump in the training debug config must be a bool")
    return value


_TRAINING_DEBUG_OPTION_KEYS = {
    "fault_dump",
    "fp32_precision",
    "full_determinism_must_comply",
    "gradient_norms_per_param",
    "gradient_sample_max_numel",
    "memory_diagnostics",
    "nccl_debug",
    "router_stats_call_stride",
    "router_stats_sample_stride",
    "router_tokens_per_expert",
    "step_peak_memory_log",
    "training_memory_telemetry",
    "weight_sync_trace",
}


def without_training_debug_options(config: dict) -> dict:
    """Drop worker-only debug options before validating model loader options."""
    debug = config.get("debug")
    if not isinstance(debug, dict):
        return config
    debug = {key: value for key, value in debug.items() if key not in _TRAINING_DEBUG_OPTION_KEYS}
    if debug:
        config["debug"] = debug
    else:
        config.pop("debug")
    return config


def router_tokens_per_expert(training_config: Mapping[str, Any]) -> bool:
    """Return whether ``step`` should report how many tokens the router sent to each global expert.

    Gradient norms answer "did this tensor's gradient move"; they cannot answer "did the router send the same
    work here". Those are different questions whenever the expert-parallel degree changes, because a comparison
    of expert gradients across two degrees rests on the assumption that top-k routing is degree-independent, and
    that assumption is checkable only by counting. The count is per MoE layer, indexed by global expert, summed
    over the whole world, so two topologies produce the same-length vector indexed the same way.
    """
    value = training_debug_config(training_config).get("router_tokens_per_expert", False)
    if not isinstance(value, bool):
        raise TypeError(
            f"router_tokens_per_expert in the training debug config must be a bool, got {type(value).__name__}"
        )
    return value
