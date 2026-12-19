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

"""Request-level loss normalization for training coordinators."""

from __future__ import annotations

import numbers
from typing import Any


def effective_request_tensor(batch: dict, key: str) -> tuple[Any, dict]:
    """Choose the value a worker consumes from a flat request and its context."""
    import torch

    flat = batch.get(key)
    context = batch.get("context")
    if isinstance(context, dict):
        from_context = context.get(key)
        if flat is None or (not torch.is_tensor(flat) and torch.is_tensor(from_context)):
            if from_context is not None:
                return from_context, context
    return flat, batch


def reconcile_duplicate_request_keys(batch: dict) -> None:
    """Give callbacks and workers the same value for duplicated request keys."""
    context = batch.get("context")
    if not isinstance(context, dict):
        return
    for key in list(context):
        if key == "context" or batch.get(key) is None:
            continue
        if context[key] is None:
            context[key] = batch[key]
            continue
        value, _ = effective_request_tensor(batch, key)
        batch[key] = value
        context[key] = value


def loss_scale_context_wins(loss_object: Any) -> bool:
    """Whether this loss rejects conflicting request-context and config scales."""
    if loss_object is None:
        return False
    from arctic_platform.rl.processors.base_loss import CONTEXT_WINS_LOSS_SCALE

    return loss_object.has_capability(CONTEXT_WINS_LOSS_SCALE)


def _reject_conflicting_scale(batch: dict, key: str, derived: float | int, source_name: str) -> None:
    import torch

    from arctic_platform.rl.processors.functional import resolve_global_loss_scale

    client = batch.get(key)
    if torch.is_tensor(client) and client.numel() == 1:
        client = client.item()
    if client is None:
        return
    loss_fn = (batch.get("processing") or {}).get("loss_fn")
    if isinstance(client, bool) or not isinstance(client, numbers.Real):
        raise ValueError(f"top-level {key} for loss_fn {loss_fn!r} must be a number or omitted, got {client!r}")
    try:
        resolve_global_loss_scale({key: client}, {key: derived})
    except ValueError:
        raise ValueError(
            f"top-level {key}={client!r} conflicts with the value {source_name} derives from this request"
            f" ({derived!r}); loss_fn {loss_fn!r} lets request context set its loss scale, so omit {key}, send null,"
            " or send the derived value"
        ) from None


def attach_global_loss_counts(
    batch: dict,
    dp_size: int,
    *,
    attach_processing_loss_counts: bool = True,
    preserve_explicit_processing_loss_scale: bool = False,
    reject_conflicting_client_loss_scale: bool = False,
    source_name: str = "the server",
) -> None:
    """Stamp request-wide loss weights, prompt counts and DP size before sharding.

    Request tensors follow worker precedence. Explicit processing config can
    be preserved independently from rejecting conflicting top-level scales.
    """
    import torch

    processing = batch.get("processing")
    if not isinstance(processing, dict):
        return
    config = processing.setdefault("config", {})
    if not isinstance(config, dict):
        return
    loss_mask, _ = effective_request_tensor(batch, "loss_mask")
    prompt_group_ids, ids_home = effective_request_tensor(batch, "prompt_group_ids")
    requires_dp_size = "dp_size" in config
    if attach_processing_loss_counts and torch.is_tensor(loss_mask):
        if torch.is_complex(loss_mask):
            raise ValueError("processing loss_mask must contain real numeric values")
        if not torch.isfinite(loss_mask).all().item():
            raise ValueError("processing loss_mask values must be finite")
        if (loss_mask < 0).any().item():
            raise ValueError("processing loss_mask values must be non-negative")
        loss_weights = loss_mask.to(dtype=torch.float32)
        batch_num_tokens = float(loss_weights.sum().item())
        if reject_conflicting_client_loss_scale:
            _reject_conflicting_scale(batch, "batch_num_tokens", batch_num_tokens, source_name)
        batch["batch_num_tokens"] = batch_num_tokens
        if not preserve_explicit_processing_loss_scale or config.get("batch_num_tokens") is None:
            config["batch_num_tokens"] = batch_num_tokens
        requires_dp_size = True
    if (
        attach_processing_loss_counts
        and config.get("loss_agg_mode") == "prompt-mean"
        and torch.is_tensor(prompt_group_ids)
    ):
        global_batch_size = int(torch.unique(prompt_group_ids).numel())
        if reject_conflicting_client_loss_scale:
            _reject_conflicting_scale(batch, "global_batch_size", global_batch_size, source_name)
        batch["global_batch_size"] = global_batch_size
        if not preserve_explicit_processing_loss_scale or config.get("global_batch_size") is None:
            config["global_batch_size"] = global_batch_size
        requires_dp_size = True
        if torch.is_tensor(loss_mask):
            prompt_token_counts = torch.zeros_like(prompt_group_ids, dtype=torch.float32)
            for prompt_id in torch.unique(prompt_group_ids):
                rows = prompt_group_ids == prompt_id
                prompt_token_counts[rows] = float(loss_weights[rows].sum().item())
            ids_home["prompt_token_counts"] = prompt_token_counts
            if ids_home is not batch and batch.get("prompt_token_counts") is not None:
                batch["prompt_token_counts"] = prompt_token_counts
    if requires_dp_size:
        dp_size = int(dp_size)
        if reject_conflicting_client_loss_scale:
            _reject_conflicting_scale(batch, "dp_size", dp_size, source_name)
        batch["dp_size"] = dp_size
        if not preserve_explicit_processing_loss_scale or config.get("dp_size") is None:
            config["dp_size"] = dp_size
