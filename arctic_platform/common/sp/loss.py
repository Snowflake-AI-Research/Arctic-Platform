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

"""Loss accounting for sequence-sharded batches."""

from __future__ import annotations

import math
from typing import Optional
from typing import Sequence

from arctic_platform.common.packing import IGNORE_INDEX


def canonicalize_sft_loss_mask(batch: dict, *, labels_are_shifted: bool = True):
    """Validate and materialize logit-aligned floating-point SFT token weights."""
    import torch

    labels = batch.get("labels")
    loss_mask = batch.get("loss_mask")
    if not torch.is_tensor(labels):
        if loss_mask is not None:
            raise ValueError("SFT loss_mask requires tensor labels")
        return None
    if labels.ndim != 2:
        raise ValueError(f"SFT labels must have shape [batch, sequence], got {tuple(labels.shape)}")

    valid_targets = labels != IGNORE_INDEX
    if not labels_are_shifted:
        shifted_valid_targets = torch.zeros_like(valid_targets)
        shifted_valid_targets[:, :-1] = valid_targets[:, 1:]
        valid_targets = shifted_valid_targets

    if loss_mask is None:
        weights = valid_targets.to(dtype=torch.float32)
    else:
        if not torch.is_tensor(loss_mask):
            raise ValueError(f"SFT loss_mask must be a tensor, got {type(loss_mask).__name__}")
        if tuple(loss_mask.shape) != tuple(labels.shape):
            raise ValueError(
                "SFT loss_mask must have the same shape as labels, "
                f"got loss_mask={tuple(loss_mask.shape)} labels={tuple(labels.shape)}"
            )
        if torch.is_complex(loss_mask):
            raise ValueError("SFT loss_mask must contain real numeric values")
        if not torch.isfinite(loss_mask).all().item():
            raise ValueError("SFT loss_mask values must be finite")
        if (loss_mask < 0).any().item():
            raise ValueError("SFT loss_mask values must be non-negative")
        weights = loss_mask.to(device=labels.device, dtype=torch.float32)
        weights = weights * valid_targets.to(dtype=weights.dtype)

    batch["loss_mask"] = weights
    return weights


def shift_sft_labels_for_logits(batch: dict) -> None:
    """Convert model-style causal labels into the logit-aligned target convention."""
    import torch

    labels = batch.get("labels")
    if not torch.is_tensor(labels):
        raise ValueError("labels-only SFT requests require tensor labels")
    if labels.ndim != 2:
        raise ValueError(f"SFT labels must have shape [batch, sequence], got {tuple(labels.shape)}")
    shifted_labels = torch.full_like(labels, IGNORE_INDEX)
    shifted_labels[:, :-1] = labels[:, 1:]
    batch["labels"] = shifted_labels


def sft_loss_weight_sum(
    batch: dict,
    *,
    labels_are_shifted: bool = True,
) -> Optional[float]:
    weights = canonicalize_sft_loss_mask(
        batch,
        labels_are_shifted=labels_are_shifted,
    )
    if weights is None:
        return None
    return float(weights.sum(dtype=weights.dtype).item())


def is_binary_loss_mask(loss_mask) -> bool:
    import torch

    if not torch.is_tensor(loss_mask):
        raise ValueError(f"loss_mask must be a tensor, got {type(loss_mask).__name__}")
    if torch.is_complex(loss_mask):
        return False
    values = loss_mask.to(dtype=torch.float32)
    return bool(((values == 0) | (values == 1)).all().item())


def request_token_weight(
    local_loss_weight_sum: float,
    request_loss_weight_sum: float,
    dp_size: int,
) -> float:
    """Scale a rank-local weighted mean into a request-wide weighted mean."""
    if not math.isfinite(local_loss_weight_sum) or not math.isfinite(request_loss_weight_sum):
        raise ValueError(
            f"loss weight sums must be finite, got local={local_loss_weight_sum}, request={request_loss_weight_sum}"
        )
    if local_loss_weight_sum < 0 or request_loss_weight_sum < 0:
        raise ValueError(
            "loss weight sums must be non-negative, "
            f"got local={local_loss_weight_sum}, request={request_loss_weight_sum}"
        )
    if local_loss_weight_sum > request_loss_weight_sum and not math.isclose(
        local_loss_weight_sum,
        request_loss_weight_sum,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ):
        raise ValueError(
            f"local loss weight sum ({local_loss_weight_sum}) exceeds request sum ({request_loss_weight_sum})"
        )
    if dp_size <= 0:
        raise ValueError(f"dp_size must be positive, got {dp_size}")
    if request_loss_weight_sum == 0:
        return 0.0
    return local_loss_weight_sum * dp_size / request_loss_weight_sum


def average_dp_loss(worker_losses: Sequence[float], sp_size: int) -> float:
    """Sum SP contributions, then average across logical DP shards."""
    if not worker_losses:
        raise ValueError("worker_losses must not be empty")
    if sp_size <= 0:
        raise ValueError(f"sp_size must be positive, got {sp_size}")
    if len(worker_losses) % sp_size:
        raise ValueError(f"worker loss count ({len(worker_losses)}) must be divisible by sp_size ({sp_size})")
    return float(sum(worker_losses) / (len(worker_losses) // sp_size))
