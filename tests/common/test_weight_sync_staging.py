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

from arctic_platform.common.weight_checksum import stage_weight_and_checksum
from arctic_platform.testing_utils import torch_assert_equal


def test_staging_detaches_and_checksums_the_exact_values():
    tensor = torch.tensor([[1e20, 2.0], [-1e20, 3.0]], requires_grad=True).t()
    staged, checksum = stage_weight_and_checksum(tensor, torch.device("cpu"))
    assert staged.is_contiguous() and not staged.requires_grad
    assert checksum.dtype == torch.float64 and torch.isfinite(checksum)
    torch_assert_equal(staged, tensor.detach())
    torch_assert_equal(checksum, tensor.detach().double().square().sum())
    reused, second = stage_weight_and_checksum(staged, staged.device)
    assert reused.data_ptr() == staged.data_ptr()
    torch_assert_equal(second, checksum)
