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
"""CPU tests for the SFT wire/loss additions: per-token loss weights, right-padding trim, rank-uniform LM-head tiles."""

from __future__ import annotations

import pytest
import torch

from arctic_platform.common.utils.batch import split_dict
from arctic_platform.common.utils.tiled_logits import pad_rows_for_shards
from arctic_platform.common.utils.tiled_logits import uniform_tile_shards
from arctic_platform.sft.processor import sft_ce_loss
from arctic_platform.sft.processor import trim_right_padding
from arctic_platform.testing_utils import torch_assert_close


def test_loss_weights_scale_each_target():
    labels = torch.tensor([[-100, 1, 2, 3]])
    logits = torch.zeros(1, 4, 8)  # uniform: every target costs log(8)
    weights = torch.tensor([[9.0, 1.0, 2.0, 3.0]])  # weight of the target at each position (position 0 is never one)
    _, plain = sft_ce_loss({"logits": logits}, {"labels": labels}, {}, {}, "cpu")
    _, weighted = sft_ce_loss({"logits": logits}, {"labels": labels, "loss_weights": weights}, {}, {}, "cpu")
    torch_assert_close(torch.tensor(weighted["loss.sum"]), torch.tensor(plain["loss.sum"] * 2.0), rtol=1e-5, atol=0)
    assert weighted["loss.tokens"] == plain["loss.tokens"] == 3.0


def test_loss_weights_must_match_labels():
    labels = torch.tensor([[-100, 1, 2, 3]])
    with pytest.raises(ValueError, match="loss_weights"):
        sft_ce_loss(
            {"logits": torch.zeros(1, 4, 8)}, {"labels": labels, "loss_weights": torch.ones(1, 3)}, {}, {}, "cpu"
        )


def test_trim_right_padding_drops_only_all_pad_columns():
    ids = torch.arange(12).reshape(2, 6)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]])
    out = trim_right_padding({"input_ids": ids, "attention_mask": mask, "labels": ids, "other": torch.zeros(2, 6)})
    assert out["input_ids"].shape == (2, 3) and out["labels"].shape == (2, 3)
    assert out["other"].shape == (2, 6)  # only sequence keys are trimmed
    assert torch.equal(out["input_ids"], ids[:, :3])


def test_trim_right_padding_leaves_a_full_batch_alone():
    batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long)}
    assert trim_right_padding(batch) is batch


@pytest.mark.parametrize("n_rows", [1, 2, 5, 7, 16, 33])
@pytest.mark.parametrize("shards", [1, 3, 4])
def test_pad_rows_for_shards_gives_exactly_the_agreed_tile_count(n_rows, shards):
    x = torch.randn(n_rows, 3)
    padded = pad_rows_for_shards(x, shards)
    assert len(torch.chunk(padded, chunks=shards, dim=0)) == shards
    torch_assert_close(padded[:n_rows], x)
    assert bool((padded[n_rows:] == 0).all())


def test_uniform_tile_shards_without_a_process_group_is_the_local_count():
    assert uniform_tile_shards(10, 4, "cpu") == 3
    assert uniform_tile_shards(0, 4, "cpu") == 1


def test_split_dict_shards_do_not_share_storage():
    # A tensor_split view pickles its whole parent storage, so each shard sent to a worker would carry the full batch.
    shards = split_dict({"x": torch.zeros(8, 1000)}, 4)
    assert all(s["x"].untyped_storage().nbytes() == s["x"].numel() * 4 for s in shards)
