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

from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing import pad_packed_microbatch
from arctic_platform.common.packing import token_shard
from arctic_platform.common.training_router_replay import RouterReplayValidationError
from arctic_platform.common.training_router_replay import shard_router_replay_keys
from arctic_platform.common.training_router_replay import validate_router_replay_receive_results
from arctic_platform.common.training_router_replay import validate_router_replay_request


def _request():
    return {
        "input_ids": torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
        "rr_sample_ids": ["rr1:a", "rr1:b"],
        "rr_replay_meta": [
            {
                "replay_id": "rr1:a",
                "trajectory_id": "a",
                "request_id": "a",
                "replica": "r",
                "prompt_len": 2,
                "generation_len": 1,
                "capture_len": 2,
            },
            {
                "replay_id": "rr1:b",
                "trajectory_id": "b",
                "request_id": "b",
                "replica": "r",
                "prompt_len": 3,
                "generation_len": 1,
                "capture_len": 3,
            },
        ],
    }


def test_exact_replay_request_and_structured_preflight_error():
    batch = _request()
    assert validate_router_replay_request(batch, identity_version=1)
    batch["rr_replay_meta"][1]["capture_len"] = 2
    with pytest.raises(RouterReplayValidationError) as error:
        validate_router_replay_request(batch, identity_version=1)
    assert (error.value.stage, error.value.reason) == ("prepare", "tito_mismatch")
    assert error.value.diagnostics["row"] == 1
    assert error.value.diagnostics["expected_row_capture_len"] == 3
    restored = pickle.loads(pickle.dumps(error.value))
    assert (restored.stage, restored.reason, restored.diagnostics) == (
        error.value.stage,
        error.value.reason,
        error.value.diagnostics,
    )


def test_replay_ids_and_token_windows_follow_packed_sp_rows():
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 0], [0, 1, 2, 3, 4]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]),
    }
    packed, meta = pack_microbatch(inputs)
    packed, meta = pad_packed_microbatch(packed, meta, 2)
    windows = [token_shard(packed, meta, 2, rank) for rank in range(2)]
    for window in windows:
        position = window["position_ids"]
        window["position_ids"] = torch.stack([position, position + 10, position + 20, position + 30])
    shards = [{"packed_microbatches": [window], "pack_meta": [meta], "mb_groups": [[0, 1]]} for window in windows]
    batch = {"rr_sample_ids": ("rr1:a", "rr1:b"), "rr_replay_meta": ({"row": 0}, {"row": 1})}

    shard_router_replay_keys(
        batch,
        shards=shards,
        dp_indices=[0, 0],
        rank_map=[(0, 0), (0, 1)],
        dp_assignment=[[0, 1]],
        world_size=2,
        sp_size=2,
    )

    assert [shard["rr_sample_ids"] for shard in shards] == [["rr1:a", "rr1:b"]] * 2
    assert [shard["rr_replay_meta"] for shard in shards] == [[{"row": 0}, {"row": 1}]] * 2
    assert [shard["rr_token_ranges"] for shard in shards] == [[(0, 3), (0, 1)], [(0, 0), (1, 5)]]


def test_receive_validation_reports_mismatched_router_shapes_and_counts_each_id_once():
    shards = [{"rr_sample_ids": ["rr1:a"], "rr_replay_meta": [{}]} for _ in range(2)]
    row = {"replay_id": "rr1:a", "valid": True, "shape": [3, 4, 2], "capture_len": 3, "capture_delta_tokens": 2}
    results = [{"validations": [dict(row)]}, {"validations": [dict(row)]}]
    observed = []
    validate_router_replay_receive_results(results, shards, observe_capture_delta=observed.append)
    assert observed == [2.0]

    results[1]["validations"][0]["shape"] = [3, 5, 2]
    with pytest.raises(RouterReplayValidationError) as error:
        validate_router_replay_receive_results(results, shards)
    assert (error.value.stage, error.value.reason) == ("receive", "router_shape")
    assert error.value.diagnostics["invalid_rows"][0]["expected_layers"] == 4
