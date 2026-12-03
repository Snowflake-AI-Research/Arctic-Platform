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

"""The eval harness classifies a probe as passed, over the cap, or non-finite, and only restarts on a real failure."""

import math

import pytest

from arctic_platform.sft.eval import __main__ as harness


def test_probe_failure_passes_a_finite_in_cap_probe():
    assert harness._probe_failure(None, [1.2, 1.1], {"peak_gpu_mib": 100.0}, 120) is None


def test_probe_failure_keeps_a_step_failure():
    assert harness._probe_failure("gpu_oom", [], None, None) == "gpu_oom"


@pytest.mark.parametrize("losses", [[], [1.0, None], [1.0, math.nan], [math.inf]])
def test_probe_failure_flags_a_non_finite_or_missing_loss(losses):
    assert harness._probe_failure(None, losses, {"peak_gpu_mib": 1.0}, None) == "non_finite_loss"


def test_probe_failure_flags_a_peak_over_the_cap():
    assert harness._probe_failure(None, [1.0], {"peak_gpu_mib": 121 * 1024}, 120) == "over_cap"


def test_probe_failure_ignores_the_cap_without_stats():
    assert harness._probe_failure(None, [1.0], None, 120) is None


def test_all_finite_needs_a_nonempty_list():
    assert harness._all_finite([]) is False
    assert harness._all_finite([0.5, 0.25]) is True
