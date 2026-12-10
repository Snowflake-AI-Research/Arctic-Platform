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

import pickle

import pytest
import torch

pytest.importorskip("ray")

from arctic_platform.common.packed_rows import is_packed  # noqa: E402
from arctic_platform.common.packed_rows import unpack_shard  # noqa: E402
from arctic_platform.common.ray_server import _packed_shards  # noqa: E402
from arctic_platform.common.utils import ray_split_batch  # noqa: E402

ROWS, WIDTH = 16, 40


def _request() -> dict:
    lengths = torch.randint(4, WIDTH + 1, (ROWS,), generator=torch.Generator().manual_seed(0))
    mask = (torch.arange(WIDTH) < lengths[:, None]).long()
    batch = {
        "input_ids": torch.randint(1, 1000, (ROWS, WIDTH)).masked_fill(mask == 0, 0),
        "attention_mask": mask,
        "position_ids": (mask.cumsum(1) - 1).masked_fill(mask == 0, 0),
        "loss_mask": mask.bool(),
        "advantages": torch.randn(ROWS, WIDTH) * mask,
        "prompt_group_ids": torch.arange(ROWS) // 4,
    }
    return {"batch": batch, "meta": {"balance_batch": False, "temperature": 1.0}, "processing": {"loss_fn": "grpo"}}


def _same(got: dict, want: dict) -> None:
    assert list(got) == list(want)
    for key, value in want.items():
        assert got[key].dtype == value.dtype and torch.equal(got[key], value), key


def test_the_worker_receives_the_shard_the_server_split():
    shards, _ = ray_split_batch(_request(), 4)
    sent = _packed_shards(shards)
    for original, wire in zip(shards, sent):
        assert is_packed(wire["batch"])
        assert wire["meta"] is original["meta"] and wire["processing"] is original["processing"]
        received = unpack_shard(pickle.loads(pickle.dumps(wire)))
        assert set(received) == set(original)
        _same(received["batch"], original["batch"])
        assert len(pickle.dumps(wire)) < len(pickle.dumps(original)) / 2


def test_a_dense_shard_reaches_the_worker_as_it_is():
    shard = ray_split_batch(_request(), 2)[0][0]
    assert unpack_shard(shard) is shard
