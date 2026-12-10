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
"""The eval harness reports peak host RSS over a probe, not only RSS sampled after the steps."""

import sys

import pytest

from arctic_platform.sft.eval import __main__ as harness
from arctic_platform.sft.eval.wall import ProbeResult


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="VmHWM is Linux-only")
def test_peak_rss_covers_memory_freed_before_the_sample():
    harness._reset_host_peak_rss()
    before = harness._host_peak_rss_gib()
    block = bytearray(256 << 20)  # touch 256 MiB, then free it before sampling
    for i in range(0, len(block), 4096):
        block[i] = 1
    del block
    assert harness._host_peak_rss_gib() - before >= 0.2


def test_probe_result_peak_rss_defaults_to_none():
    result = ProbeResult(length=1, passed=True, failure=None, step_s=[], peak_gpu_mib=None, host_rss_gib=None)
    assert result.host_peak_rss_gib is None
