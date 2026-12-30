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

import math

import pytest

from arctic_platform.common.weight_sync_validation import ChecksumReceipts
from arctic_platform.common.weight_sync_validation import WeightSyncParameterError
from arctic_platform.common.weight_sync_validation import checksums_close
from arctic_platform.common.weight_sync_validation import compare_parameter_checksums
from arctic_platform.common.weight_sync_validation import differing_replica_checksums
from arctic_platform.common.weight_sync_validation import match_weight_sync_parameter_checksums


def test_fused_and_skipped_sources_are_compared_by_destination():
    expected, received, fused, unavailable = match_weight_sync_parameter_checksums(
        {"q": 1, "k": 2, "v": 3, "other": 4, "skipped": 5},
        {"qkv": 6.0, "other": 4.02},
        {"q": ["qkv"], "k": ["qkv"], "v": ["qkv"], "other": ["other"]},
        ["skipped"],
    )
    assert expected == {"qkv": 6.0, "other": 4.0}
    assert fused == 1 and unavailable is None
    result = compare_parameter_checksums(expected, received, rel_tol=1e-6, abs_tol=0.01)
    assert result.mismatched == ["other"]
    assert result.max_abs_diff == pytest.approx(0.02)
    assert result.max_rel_diff == pytest.approx(0.005)
    assert compare_parameter_checksums(expected, received, rel_tol=1e-6, abs_tol=0.03).mismatched == []


def test_a_source_split_across_destinations_is_unavailable():
    expected, received, fused, reason = match_weight_sync_parameter_checksums(
        {"split": 5}, {"left": 2, "right": 3}, {"split": ["left", "right"]}, []
    )
    assert expected == {} and received == {"left": 2.0, "right": 3.0} and fused == 0
    assert "multiple destinations" in reason


@pytest.mark.parametrize(
    "sender,receiver,mapping,skipped,error",
    [
        ({"s": "bad"}, {"d": 1}, {"s": ["d"]}, [], "numeric values"),
        ({"s": 1}, {"d": 1}, {"s": ["d"]}, ["s", "s"], "duplicate sources"),
        ({"s": 1}, {"d": 1}, {"s": ["d", "d"]}, [], "duplicate destinations"),
        ({"s": 1}, {"d": 1}, {"s": []}, [], "non-empty destination list"),
        ({"s": 1}, {"d": 1}, {"unknown": ["d"]}, [], "unknown_sources=.*unknown"),
        ({"s": 1}, {"d": 1}, {"s": ["d"]}, ["s"], "mapped_and_skipped=.*s"),
        ({"s": 1}, {"extra": 1}, {"s": ["d"]}, [], "missing_destinations=.*d"),
    ],
)
def test_invalid_parameter_dispositions_fail(sender, receiver, mapping, skipped, error):
    with pytest.raises(WeightSyncParameterError, match=error):
        match_weight_sync_parameter_checksums(sender, receiver, mapping, skipped)


def test_checksum_tolerances_and_non_finite_values():
    assert checksums_close(1.0, 1.0005, rel_tol=0.0, abs_tol=0.001)
    assert not checksums_close(1.0, 1.0005, rel_tol=1e-9, abs_tol=0.0)
    assert not checksums_close(math.inf, math.inf, rel_tol=0.0, abs_tol=0.0)
    assert checksums_close(math.inf, math.inf, rel_tol=0.0, abs_tol=0.0, require_finite=False)
    result = compare_parameter_checksums({"bad": 1.0}, {"bad": math.nan}, rel_tol=1e-6, abs_tol=1e-3)
    assert result.mismatched == ["bad"]
    assert result.max_abs_diff == 0.0 and result.max_rel_diff == 0.0


def test_checksum_receipts_report_all_mismatches_and_maximum_difference():
    receipts = ChecksumReceipts(10.0, rel_tol=0.0, abs_tol=0.01)
    receipts.add("first", 10.005)
    receipts.add("second", 9.5)
    receipts.add("third", 12.0)
    assert receipts.count == 3
    assert receipts.max_abs_diff == 2.0
    assert receipts.mismatched == {"second": 9.5, "third": 12.0}

    nonfinite = ChecksumReceipts(10.0, rel_tol=0.0, abs_tol=0.01, require_finite=False)
    nonfinite.add(0, math.nan)
    assert math.isnan(nonfinite.mismatched[0]) and nonfinite.max_abs_diff == 0.0


def test_installed_replica_checksums_compare_corresponding_ranks_exactly():
    near = math.nextafter(1.0, 2.0)
    assert differing_replica_checksums([[5.0, 1.0], [5.0, near], [5.0, 1.0]]) == {1: {1.0: [0, 2], near: [1]}}
    assert differing_replica_checksums([[5.0, 1.0], [5.0, 1.0]]) == {}
    with pytest.raises(ValueError, match="same number of ranks"):
        differing_replica_checksums([[5.0], [5.0, 1.0]])
