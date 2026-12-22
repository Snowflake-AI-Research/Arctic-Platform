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

import torch

from arctic_platform.debug.weight_sync import WeightSyncManifestComparison
from arctic_platform.debug.weight_sync import tensor_manifest


def test_manifest_comparison_finds_equal_norm_corruption_and_missing_tensors():
    original = torch.tensor([1.0, -2.0])
    sign_flipped = -original
    assert original.square().sum().item() == sign_flipped.square().sum().item()
    sent = {"weight": tensor_manifest(original), "removed": tensor_manifest(original)}
    received = {"weight": tensor_manifest(sign_flipped), "added": tensor_manifest(original)}
    comparison = WeightSyncManifestComparison(sent)
    assert comparison.differing(sent) == []
    assert comparison.differing(received) == ["added", "removed", "weight"]
