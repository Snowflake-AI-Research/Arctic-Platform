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

"""Transport-independent comparison of weight-sync checksums."""

from __future__ import annotations

import math
from collections.abc import Hashable
from collections.abc import Sequence
from typing import Any
from typing import NamedTuple


class WeightSyncParameterError(ValueError):
    """A parameter trace has an invalid source-to-destination disposition."""


class ParameterChecksumComparison(NamedTuple):
    mismatched: list[str]
    max_abs_diff: float
    max_rel_diff: float


def checksums_close(
    left: float,
    right: float,
    *,
    rel_tol: float,
    abs_tol: float,
    require_finite: bool = True,
) -> bool:
    """Compare checksums with explicit tolerances and optional finite-value enforcement."""
    if require_finite and (not math.isfinite(left) or not math.isfinite(right)):
        return False
    return math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)


class ChecksumReceipts:
    """Compare received checksums as they arrive, retaining mismatches and the largest absolute difference."""

    def __init__(self, reference: float, *, rel_tol: float, abs_tol: float, require_finite: bool = True):
        self.reference = reference
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol
        self.require_finite = require_finite
        self.count = 0
        self.max_abs_diff = 0.0
        self.mismatched: dict[Hashable, float] = {}

    def add(self, label: Hashable, value: float) -> None:
        self.count += 1
        self.max_abs_diff = max(self.max_abs_diff, abs(value - self.reference))
        if not checksums_close(
            value, self.reference, rel_tol=self.rel_tol, abs_tol=self.abs_tol, require_finite=self.require_finite
        ):
            self.mismatched[label] = value


def differing_replica_checksums(rows: Sequence[Sequence[float]]) -> dict[int, dict[float, list[int]]]:
    """Group differing installed checksums by rank, value, and replica index.

    Callers validate that each value is a finite, non-negative checksum.
    """
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("replica checksum rows must have the same number of ranks")
    differing: dict[int, dict[float, list[int]]] = {}
    for rank, values in enumerate(zip(*rows)):
        if len(set(values)) > 1:
            for replica, value in enumerate(values):
                differing.setdefault(rank, {}).setdefault(value, []).append(replica)
    return differing


def match_weight_sync_parameter_checksums(
    sender_param_l2: dict[str, Any],
    receiver_param_l2: dict[str, Any],
    source_to_destinations: dict[str, Any],
    skipped_source_names: list[Any],
) -> tuple[dict[str, float], dict[str, float], int, str | None]:
    """Validate source disposition and group source sums of squares by destination.

    A source mapped to multiple destinations has no derivable per-destination checksum; return an unavailability
    reason for that case. Multiple sources mapped to one destination can be summed as a fused group.
    """
    try:
        sender = {str(name): float(value) for name, value in sender_param_l2.items()}
        receiver = {str(name): float(value) for name, value in receiver_param_l2.items()}
    except (TypeError, ValueError) as exc:
        raise WeightSyncParameterError("parameter L2 maps must contain numeric values") from exc

    if not all(isinstance(name, str) and name for name in skipped_source_names):
        raise WeightSyncParameterError("skipped_source_names must contain non-empty strings")
    skipped_sources = set(skipped_source_names)
    if len(skipped_sources) != len(skipped_source_names):
        raise WeightSyncParameterError("skipped_source_names contains duplicate sources")

    destination_sources: dict[str, list[str]] = {}
    mapped_destinations: set[str] = set()
    multi_destination_sources: list[str] = []
    for source_name, raw_destinations in source_to_destinations.items():
        if not isinstance(source_name, str) or not source_name:
            raise WeightSyncParameterError("source_to_destinations keys must be non-empty strings")
        if (
            not isinstance(raw_destinations, list)
            or not raw_destinations
            or not all(isinstance(destination, str) and destination for destination in raw_destinations)
        ):
            raise WeightSyncParameterError(f"source {source_name!r} must map to a non-empty destination list")
        if len(set(raw_destinations)) != len(raw_destinations):
            raise WeightSyncParameterError(f"source {source_name!r} contains duplicate destinations")
        if len(raw_destinations) > 1:
            multi_destination_sources.append(source_name)
        for destination in raw_destinations:
            mapped_destinations.add(destination)
            destination_sources.setdefault(destination, []).append(source_name)

    mapped_sources = set(source_to_destinations)
    disposition_overlap = sorted(mapped_sources & skipped_sources)
    unknown_sources = sorted((mapped_sources | skipped_sources) - set(sender))
    missing_sources = sorted(set(sender) - mapped_sources - skipped_sources)
    missing_destinations = sorted(mapped_destinations - set(receiver))
    unexpected_destinations = sorted(set(receiver) - mapped_destinations)
    if disposition_overlap or unknown_sources or missing_sources or missing_destinations or unexpected_destinations:
        raise WeightSyncParameterError(
            f"mapped_and_skipped={disposition_overlap[:8]}, "
            f"unknown_sources={unknown_sources[:8]}, "
            f"missing_sources={missing_sources[:8]}, "
            f"missing_destinations={missing_destinations[:8]}, "
            f"unexpected_destinations={unexpected_destinations[:8]}"
        )

    fused_groups = sum(len(sources) > 1 for sources in destination_sources.values())
    unavailable_reason = None
    if multi_destination_sources:
        unavailable_reason = (
            "per-destination expected values cannot be derived for sources "
            "mapped to multiple destinations: "
            f"{sorted(multi_destination_sources)[:8]}"
        )

    expected_receiver = {}
    if unavailable_reason is None:
        expected_receiver = {
            destination: math.fsum(sender[source] for source in sources)
            for destination, sources in destination_sources.items()
        }
    return expected_receiver, receiver, fused_groups, unavailable_reason


def compare_parameter_checksums(
    expected: dict[str, float],
    received: dict[str, float],
    *,
    rel_tol: float,
    abs_tol: float,
) -> ParameterChecksumComparison:
    """Compare matched parameter sums of squares using caller-selected tolerances."""
    mismatched = []
    max_abs_diff = max_rel_diff = 0.0
    for name, sender_value in expected.items():
        receiver_value = received[name]
        abs_diff = abs(receiver_value - sender_value)
        rel_diff = abs_diff / max(abs(sender_value), 1e-30)
        max_abs_diff = max(max_abs_diff, abs_diff)
        max_rel_diff = max(max_rel_diff, rel_diff)
        if not math.isfinite(receiver_value) or not checksums_close(
            receiver_value, sender_value, rel_tol=rel_tol, abs_tol=abs_tol, require_finite=False
        ):
            mismatched.append(name)
    return ParameterChecksumComparison(mismatched, max_abs_diff, max_rel_diff)
