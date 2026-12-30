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

import pytest

from arctic_platform.model.debug import weight_sync_trace_enabled
from arctic_platform.model.debug import without_training_debug_options


def test_weight_sync_trace_is_opt_in_and_supports_legacy_debug_location():
    assert not weight_sync_trace_enabled({})
    assert weight_sync_trace_enabled({"debug": {"weight_sync_trace": True}})
    assert weight_sync_trace_enabled({"prime_rl": {"debug": {"weight_sync_trace": True}}})
    assert not weight_sync_trace_enabled(
        {"debug": {"weight_sync_trace": False}, "prime_rl": {"debug": {"weight_sync_trace": True}}}
    )


@pytest.mark.parametrize("value", ["true", 1, None])
def test_weight_sync_trace_requires_a_boolean(value):
    with pytest.raises(TypeError, match="weight_sync_trace.*must be a bool"):
        weight_sync_trace_enabled({"debug": {"weight_sync_trace": value}})


def test_weight_sync_trace_does_not_reach_model_loader_options():
    options = {"debug": {"weight_sync_trace": True, "num_layers": 2}}
    assert without_training_debug_options(options) == {"debug": {"num_layers": 2}}
