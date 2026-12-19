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
"""Distributed training gradient diagnostics."""

import math
from typing import Any


def _per_expert_grad_norms(grad: Any) -> Any:
    """Norm of each expert's own slice of a ``[experts, ...]`` gradient, as a 1-D float32 tensor."""
    import torch

    return torch.linalg.vector_norm(grad.detach().float().flatten(1), dim=1)


_GRADIENT_FIGURE_SLICE = 1 << 24


def _largest_and_nonfinite(grad: Any) -> Any:
    """Count non-finites and find the first absolute maximum. Non-finites tie at infinity (JSON null)."""
    import torch

    flat = grad.detach().flatten()
    count = index = flat.new_zeros((), dtype=torch.int64)
    largest = flat.new_full((), -1.0)
    for start in range(0, flat.numel(), _GRADIENT_FIGURE_SLICE):
        magnitude = flat[start : start + _GRADIENT_FIGURE_SLICE].abs()
        magnitude.nan_to_num_(nan=math.inf, posinf=math.inf)
        slice_largest, slice_index = magnitude.max(dim=0)
        count = count + torch.count_nonzero(magnitude == math.inf)
        del magnitude
        index = torch.where(slice_largest > largest, start + slice_index, index)
        largest = torch.maximum(largest, slice_largest)
    return torch.stack((count, largest.double(), index))


def _evenly_spaced_sample_indices(
    numel: int,
    sample_numel: int,
    *,
    device: Any,
):
    """Return endpoint-inclusive sample indices without float32 rounding."""
    import torch

    if numel <= 0:
        raise ValueError(f"numel must be positive, got {numel}")
    if sample_numel <= 0 or sample_numel > numel:
        raise ValueError(f"sample_numel must be in [1, {numel}], got {sample_numel}")
    if sample_numel == 1:
        return torch.zeros(1, dtype=torch.long, device=device)

    intervals = sample_numel - 1
    span = numel - 1
    quotient, remainder = divmod(span, intervals)
    steps = torch.arange(sample_numel, dtype=torch.long, device=device)
    return steps * quotient + torch.div(
        steps * remainder + intervals // 2,
        intervals,
        rounding_mode="floor",
    )


def per_parameter_gradient_norm_metrics(engine: Any, rank: int, enabled: bool) -> dict[str, Any]:
    """Read each reduced gradient once, before the optimizer can clip or clear it.

    The reads and the EP gather are collective, so every rank walks the same parameters in the same order; only
    rank 0 keeps the result.
    """
    if not enabled:
        return {}

    import deepspeed.utils.groups as ds_groups
    import torch
    import torch.distributed as dist
    from deepspeed.utils import safe_get_full_grad

    model = engine.module if hasattr(engine, "module") else engine
    norms: dict[str, float] = {}
    expert_norms: dict[str, list[float]] = {}
    figures: dict[str, list[float]] = {}
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        if not param.requires_grad:
            continue
        grad = safe_get_full_grad(param)
        if grad is None:
            continue
        group_name = getattr(param, "group_name", None)
        if group_name is not None and getattr(param, "allreduce", True) is False and grad.ndim >= 2:
            # ZeRO reconstructs only the local expert shard; EP group rank orders the shards.
            group = ds_groups._get_expert_parallel_group(group_name)
            local = torch.cat((_per_expert_grad_norms(grad).double(), _largest_and_nonfinite(grad)))
            shards = [torch.empty_like(local) for _ in range(dist.get_world_size(group=group))]
            dist.all_gather(shards, local, group=group)
            if rank == 0:
                rows = torch.stack(shards).tolist()
                expert_norms[name] = [norm for row in rows for norm in row[:-3]]
                norms[name] = math.hypot(*expert_norms[name])
                shard, peak = max(enumerate(rows), key=lambda item: item[1][-2])
                figures[name] = [sum(row[-3] for row in rows), peak[-2], shard * grad.numel() + int(peak[-1])]
        elif rank == 0:
            norm = torch.linalg.vector_norm(grad.detach().float())
            if grad.numel():
                values = torch.cat((norm.reshape(1), _largest_and_nonfinite(grad))).tolist()
                norms[name], figures[name] = values[0], values[1:]
            else:
                norms[name] = float(norm)
        del grad

    if rank != 0:
        return {}
    metrics: dict[str, Any] = {
        "gradient_norms_per_param": norms,
        "gradient_nonfinite_count_per_param": {name: int(count) for name, (count, _, _) in figures.items()},
        "gradient_max_abs_per_param": {name: peak for name, (_, peak, _) in figures.items()},
        "gradient_max_abs_index_per_param": {name: int(index) for name, (_, _, index) in figures.items()},
    }
    if expert_norms:
        metrics["gradient_norms_per_expert"] = expert_norms
    return metrics


def gradient_sample_metrics(engine: Any, rank: int, max_numel: int) -> dict[str, Any]:
    if max_numel <= 0:
        return {}

    import torch
    from deepspeed.utils import safe_get_full_grad

    model = engine.module if hasattr(engine, "module") else engine
    named_params = sorted(model.named_parameters(), key=lambda item: item[0])
    target = next(
        ((name, param) for name, param in named_params if name.endswith("lm_head.weight") and param.requires_grad),
        None,
    )
    if target is None:
        raise RuntimeError("gradient sampling requires a trainable lm_head.weight parameter")

    name, param = target
    full_grad = safe_get_full_grad(param)
    if full_grad is None:
        raise RuntimeError(f"gradient sampling found no gradient for {name}")
    if rank != 0:
        return {}

    flat_grad = full_grad.detach().float().flatten()
    sample_numel = min(max_numel, int(flat_grad.numel()))
    if sample_numel == flat_grad.numel():
        sample = flat_grad
    else:
        indices = _evenly_spaced_sample_indices(
            int(flat_grad.numel()),
            sample_numel,
            device=flat_grad.device,
        )
        sample = flat_grad.index_select(0, indices)
    sample_cpu = sample.cpu()
    return {
        "gradient_sample_norm": float(torch.linalg.vector_norm(sample_cpu)),
        "gradient_sample_numel": sample_numel,
        "gradient_sample_param_name": name,
        "gradient_sample_values": sample_cpu.tolist(),
    }
