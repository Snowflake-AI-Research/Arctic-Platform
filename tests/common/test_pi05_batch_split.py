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
"""The pi0.5 per-sample context keys split with their rows: across data-parallel workers (with balancing), across
gradient accumulation microbatches, and in the token-budget microbatch splitter. CPU only.

Every tensor of a row carries that row's id, so a shard whose tensors disagree on the ids holds mispaired rows.
"""

from __future__ import annotations

import pytest
import torch

from arctic_platform.common.utils.batch import BATCH_DIM_CONTEXT_KEYS
from arctic_platform.common.utils.batch import _split_batch
from arctic_platform.common.utils.batch import split_dict
from arctic_platform.common.utils.batch import unpack_batch
from arctic_platform.rl.processors.microbatch import MicroBatchSpec
from arctic_platform.rl.processors.microbatch import split_padded_tensor_dict_into_mb_list

# The pi0.5 flow-matching loss's per-row keys (its PI05_BATCH_DIM_KEYS): one entry per row, not per token.
PI05_BATCH_DIM_KEYS = frozenset(
    {
        "pi05_observation_images",
        "pi05_observation_image_mask",
        "pi05_actions",
        "pi05_action_is_pad",
        "pi05_noise",
        "pi05_timestep",
    }
)
ROWS = 8
CHUNK = 3
SEQ = 10


def request(rows: int = ROWS) -> dict:
    """A Cortex request whose row ``r`` carries ``r`` in every tensor, with lengths that make balancing reorder."""
    ids = torch.arange(rows)
    attention_mask = torch.zeros(rows, SEQ, dtype=torch.long)
    for row in range(rows):
        attention_mask[row, : 2 + (row * 5) % (SEQ - 1)] = 1
    input_ids = ids[:, None].expand(rows, SEQ).clone()
    action_is_pad = torch.zeros(rows, CHUNK, dtype=torch.bool)
    action_is_pad[ids % 2 == 1, -1] = True  # odd rows end their episode one step early
    context = {
        "pi05_observation_images": ids.float()[:, None, None, None, None].expand(rows, 2, 3, 4, 4).clone(),
        "pi05_observation_image_mask": torch.stack([torch.ones(rows, dtype=torch.bool), ids % 3 != 0], dim=1),
        "pi05_actions": ids.float()[:, None, None].expand(rows, CHUNK, 5).clone(),
        "pi05_action_is_pad": action_is_pad,
        "pi05_noise": -ids.float()[:, None, None].expand(rows, CHUNK, 5).clone(),
        "pi05_timestep": ids.float() / 100,
        "temperature": 1.0,  # a replicated scalar stays on meta
    }
    return {
        "kwargs": {"input_ids": input_ids, "attention_mask": attention_mask},
        "context": context,
        "processing": {"loss_fn": "pi05_flow", "config": {"action_dim": 4}},
    }


def row_ids(shard: dict) -> list[int]:
    """The rows of ``shard``, checking that every pi0.5 tensor and the prompt agree on each row."""
    ids = shard["input_ids"][:, 0].tolist()
    assert shard["input_ids"].shape[0] == len(ids)
    for row, row_id in enumerate(ids):
        assert bool((shard["input_ids"][row] == row_id).all())
        assert bool((shard["pi05_observation_images"][row] == row_id).all())
        assert bool((shard["pi05_actions"][row] == row_id).all())
        assert bool((shard["pi05_noise"][row] == -row_id).all())
        assert float(shard["pi05_timestep"][row]) == pytest.approx(row_id / 100)
        assert shard["pi05_observation_image_mask"][row].tolist() == [True, row_id % 3 != 0]
        assert shard["pi05_action_is_pad"][row].tolist() == [False] * (CHUNK - 1) + [row_id % 2 == 1]
        expected_length = 2 + (row_id * 5) % (SEQ - 1)
        assert int(shard["attention_mask"][row].sum()) == expected_length
    return ids


def test_pi05_keys_are_batch_dim_keys():
    assert PI05_BATCH_DIM_KEYS <= BATCH_DIM_CONTEXT_KEYS


def test_unpack_moves_the_pi05_context_onto_the_batch():
    _, batch, meta, _ = unpack_batch(request())
    assert PI05_BATCH_DIM_KEYS <= set(batch)
    assert not PI05_BATCH_DIM_KEYS & set(meta)
    assert meta["temperature"] == 1.0


def test_data_parallel_workers_get_disjoint_correctly_paired_rows():
    shards, order = _split_batch(request(), num_workers=2)
    assert order is not None and order != list(range(ROWS))  # balancing reordered the rows
    rows = [row_ids(shard["batch"]) for shard in shards]
    assert not set(rows[0]) & set(rows[1])
    assert sorted(rows[0] + rows[1]) == list(range(ROWS))
    assert all(shard["meta"]["dp_size"] == 2 for shard in shards)


def test_gradient_accumulation_microbatches_get_disjoint_correctly_paired_rows():
    shards, _ = _split_batch(request(), num_workers=2)
    for shard in shards:
        microbatches = split_dict(shard["batch"], 2)  # what DeepSpeedWorker._split_for_gradient_accumulation does
        rows = [row_ids(microbatch) for microbatch in microbatches]
        assert len(rows[0]) == len(rows[1]) == ROWS // 4
        assert not set(rows[0]) & set(rows[1])
        assert sorted(rows[0] + rows[1]) == sorted(row_ids(shard["batch"]))


def test_token_budget_splitter_splits_the_pi05_keys_with_their_rows():
    _, batch, meta, _ = unpack_batch(request())
    microbatches = split_padded_tensor_dict_into_mb_list({**meta, **batch}, MicroBatchSpec(n_mbs=2)).mbs
    assert len(microbatches) == 2
    rows = [row_ids(microbatch) for microbatch in microbatches]
    assert not set(rows[0]) & set(rows[1])
    assert sorted(rows[0] + rows[1]) == list(range(ROWS))


def test_a_per_sample_key_outside_the_set_would_be_replicated():
    """The control: what the pi0.5 keys did before they were batch-dim keys."""
    sent = request()
    sent["context"]["unlisted_per_sample"] = torch.arange(ROWS)
    shards, _ = _split_batch(sent, num_workers=2)
    for shard in shards:
        assert "unlisted_per_sample" not in shard["batch"]
        assert shard["meta"]["unlisted_per_sample"].tolist() == list(range(ROWS))
