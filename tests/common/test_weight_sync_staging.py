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

import weakref

import pytest
import torch

from arctic_platform.common.weight_checksum import WeightSyncChecksum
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


@pytest.mark.parametrize("collect", [False, True])
def test_streaming_checksum_is_lazy_and_releases_staged_weights(collect):
    staged = []
    events = []

    def weights():
        events.append("first")
        yield "a", torch.tensor([[1.0, 2.0], [3.0, 4.0]]).t()
        assert staged[0]() is None
        events.append("second")
        yield "a", torch.tensor([5.0])

    checksum = WeightSyncChecksum(torch.device("cpu"), collect_per_parameter=collect)
    stream = checksum.measure(weights())
    assert events == []
    name, tensor = next(stream)
    assert name == "a" and tensor.is_contiguous()
    torch_assert_equal(tensor, torch.tensor([[1.0, 3.0], [2.0, 4.0]]))
    assert checksum.total.item() == 30.0
    staged.append(weakref.ref(tensor))
    del tensor
    assert [(name, tensor.tolist()) for name, tensor in stream] == [("a", [5.0])]
    assert events == ["first", "second"]
    assert checksum.total.item() == 55.0
    assert checksum.parameter_l2_sq() == ({"a": 25.0} if collect else None)


@pytest.mark.parametrize("collect", [False, True])
def test_streaming_checksum_of_empty_weights(collect):
    checksum = WeightSyncChecksum(torch.device("cpu"), collect_per_parameter=collect)
    assert list(checksum.measure(iter(()))) == []
    assert checksum.total.item() == 0.0
    assert checksum.parameter_l2_sq() == ({} if collect else None)
