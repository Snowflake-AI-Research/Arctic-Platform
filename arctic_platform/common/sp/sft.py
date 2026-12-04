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

"""SFT request metadata and synchronized execution schedules for SP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional
from typing import Sequence

from arctic_platform.common.packing import PackMetadata

from .loss import canonicalize_sft_loss_mask
from .loss import is_binary_loss_mask
from .loss import request_token_weight
from .loss import sft_loss_weight_sum
from .schedule import build_model_call_schedule

SFT_REQUEST_CONFIG_KEY = "dss_sft_request_config"


@dataclass(frozen=True)
class SFTRequestConfig:
    request_loss_weight_sum: float
    has_non_binary_loss_mask: bool
    dp_size: int
    model_call_count: int
    labels_are_shifted: bool = True


@dataclass(frozen=True)
class SFTMicrobatchStep:
    batch: dict
    loss_weight: float
    is_padding: bool
    force_zero_loss: bool
    is_gradient_accumulation_boundary: bool
    row_count: int = 1
    pack_metadata: PackMetadata | None = None


def attach_sft_request_config(
    batch: dict,
    *,
    dp_size: int,
    labels_are_shifted: bool = True,
    request_rows: int | None = None,
    model_call_count: int | None = None,
) -> None:
    """Attach request-wide loss and synchronized model-call metadata."""
    if model_call_count is None:
        if request_rows is None:
            raise ValueError("attach_sft_request_config requires model_call_count or request_rows")
        if request_rows <= 0:
            raise ValueError(f"request_rows must be positive, got {request_rows}")
        model_call_count = (request_rows + dp_size - 1) // dp_size
    if dp_size <= 0:
        raise ValueError(f"dp_size must be positive, got {dp_size}")
    if model_call_count <= 0:
        raise ValueError(f"model_call_count must be positive, got {model_call_count}")
    loss_mask = canonicalize_sft_loss_mask(
        batch,
        labels_are_shifted=labels_are_shifted,
    )
    if loss_mask is not None:
        batch[SFT_REQUEST_CONFIG_KEY] = {
            "request_loss_weight_sum": float(loss_mask.sum().item()),
            "has_non_binary_loss_mask": not is_binary_loss_mask(loss_mask),
            "labels_are_shifted": labels_are_shifted,
            "dp_size": dp_size,
            "model_call_count": int(model_call_count),
        }


def pop_sft_request_config(batch: dict) -> Optional[SFTRequestConfig]:
    config = batch.pop(SFT_REQUEST_CONFIG_KEY, None)
    if config is None:
        return None
    if not isinstance(config, dict):
        raise ValueError(f"{SFT_REQUEST_CONFIG_KEY} must be a dict, got {type(config).__name__}")
    request_loss_weight_sum = config.get("request_loss_weight_sum")
    has_non_binary_loss_mask = config.get("has_non_binary_loss_mask")
    labels_are_shifted = config.get("labels_are_shifted", True)
    dp_size = config.get("dp_size")
    model_call_count = config.get("model_call_count")
    if (
        isinstance(request_loss_weight_sum, bool)
        or not isinstance(request_loss_weight_sum, (int, float))
        or not math.isfinite(request_loss_weight_sum)
        or request_loss_weight_sum < 0
    ):
        raise ValueError(
            f"{SFT_REQUEST_CONFIG_KEY}.request_loss_weight_sum must be a finite non-negative number, "
            f"got {request_loss_weight_sum!r}"
        )
    if not isinstance(has_non_binary_loss_mask, bool):
        raise ValueError(
            f"{SFT_REQUEST_CONFIG_KEY}.has_non_binary_loss_mask must be a bool, got {has_non_binary_loss_mask!r}"
        )
    if not isinstance(labels_are_shifted, bool):
        raise ValueError(f"{SFT_REQUEST_CONFIG_KEY}.labels_are_shifted must be a bool, got {labels_are_shifted!r}")
    if not isinstance(dp_size, int) or dp_size <= 0:
        raise ValueError(f"{SFT_REQUEST_CONFIG_KEY}.dp_size must be a positive integer, got {dp_size!r}")
    if not isinstance(model_call_count, int) or model_call_count <= 0:
        raise ValueError(
            f"{SFT_REQUEST_CONFIG_KEY}.model_call_count must be a positive integer, got {model_call_count!r}"
        )
    return SFTRequestConfig(
        request_loss_weight_sum=float(request_loss_weight_sum),
        has_non_binary_loss_mask=has_non_binary_loss_mask,
        labels_are_shifted=labels_are_shifted,
        dp_size=dp_size,
        model_call_count=model_call_count,
    )


def build_sft_microbatch_steps(
    packed_microbatches: Sequence[dict],
    request_config: Optional[SFTRequestConfig],
    row_counts: Optional[Sequence[int]] = None,
    pack_metadata: Sequence[PackMetadata] | None = None,
) -> list[SFTMicrobatchStep]:
    """Build the world-synchronized SP SFT model-call schedule from pre-packed ``[1, T]`` microbatches.

    Dispatch packs each token-budget row group and hands every SP rank its token window, so a step's batch is
    already the exact model input. Trailing zero-loss steps keep the model-call count identical on every world
    rank when DP shards produce different group counts.
    """
    if request_config is None:
        raise RuntimeError(
            "SP SFT batches require request-wide loss and synchronized model-call metadata from the request dispatcher"
        )
    if not packed_microbatches:
        raise RuntimeError("SP SFT batches require at least one packed microbatch")
    if not request_config.labels_are_shifted:
        raise RuntimeError(
            "SP SFT packing requires logit-aligned labels; dispatch must shift model-style labels before "
            "packing so no per-token shift crosses a packed sequence boundary"
        )
    real_microbatch_count = len(packed_microbatches)
    if real_microbatch_count > request_config.model_call_count:
        raise RuntimeError(
            f"SP SFT shard has {real_microbatch_count} packed model calls but the world-synchronized request "
            f"schedule allows only {request_config.model_call_count}"
        )
    if row_counts is not None and len(row_counts) != real_microbatch_count:
        raise RuntimeError(
            f"SP SFT row counts ({len(row_counts)}) must match packed model calls ({real_microbatch_count})"
        )
    if pack_metadata is not None and len(pack_metadata) != real_microbatch_count:
        raise RuntimeError(
            "SP SFT packing metadata count "
            f"({len(pack_metadata)}) must match packed model calls "
            f"({real_microbatch_count})"
        )

    steps: list[SFTMicrobatchStep] = []
    # A padding step repeats a real call, so its loss is neutralized twice: the outer weight is zero, and the
    # inherited loss mask is zeroed as well so the provider's own token normalization also sees nothing.
    for call in build_model_call_schedule(real_microbatch_count, request_config.model_call_count):
        microbatch = dict(packed_microbatches[call.source_index])
        canonicalize_sft_loss_mask(microbatch, labels_are_shifted=True)
        if call.is_padding:
            microbatch_loss_weight_sum = 0.0
            if "loss_mask" in microbatch:
                microbatch["loss_mask"] = microbatch["loss_mask"].new_zeros(microbatch["loss_mask"].shape)
            loss_weight = 0.0
        else:
            microbatch_loss_weight_sum = sft_loss_weight_sum(microbatch, labels_are_shifted=True)
            if microbatch_loss_weight_sum is None:
                raise RuntimeError("SP SFT token weighting requires tensor labels")
            loss_weight = request_token_weight(
                microbatch_loss_weight_sum,
                request_config.request_loss_weight_sum,
                request_config.dp_size,
            )
        steps.append(
            SFTMicrobatchStep(
                batch=microbatch,
                loss_weight=loss_weight,
                is_padding=call.is_padding,
                force_zero_loss=call.is_padding or microbatch_loss_weight_sum == 0,
                is_gradient_accumulation_boundary=call.is_gradient_accumulation_boundary,
                row_count=1 if row_counts is None else int(row_counts[call.source_index]),
                pack_metadata=(None if pack_metadata is None else pack_metadata[call.source_index]),
            )
        )
    return steps
