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

"""Shard training replay IDs and token ranges."""

from __future__ import annotations

from typing import List

from arctic_platform.common import packing


def shard_router_replay_keys(
    batch: dict,
    *,
    shards: List[dict],
    dp_indices: List[int],
    rank_map: List[tuple[int, int]] | None,
    dp_assignment: List[List[int]] | None,
    world_size: int,
    sp_size: int,
    packed_microbatches_key: str = "packed_microbatches",
    pack_meta_key: str = "pack_meta",
) -> None:
    """Give each rank its DP rows' replay IDs and, under SP, its token ranges."""
    sample_ids = batch.get("rr_sample_ids")
    replay_meta = batch.get("rr_replay_meta")
    if isinstance(sample_ids, (str, bytes)) or not isinstance(sample_ids, (list, tuple)):
        return
    sample_ids = list(sample_ids)
    sp_size = max(sp_size, 1)
    dp_size = world_size // sp_size
    assignment = dp_assignment
    if assignment is None:
        import torch

        assignment = [chunk.tolist() for chunk in torch.tensor_split(torch.arange(len(sample_ids)), dp_size)]
    else:
        n_rows = sum(len(indices) for indices in assignment)
        if len(sample_ids) != n_rows:
            raise ValueError(
                f"router-replay rr_sample_ids count ({len(sample_ids)}) does not match batch row count "
                f"({n_rows}); the client must supply one sample id per row"
            )
    for shard, dp_index in zip(shards, dp_indices):
        shard["rr_sample_ids"] = [sample_ids[idx] for idx in assignment[dp_index]]
        if isinstance(replay_meta, (list, tuple)):
            shard["rr_replay_meta"] = [replay_meta[idx] for idx in assignment[dp_index]]
    if sp_size == 1:
        return
    for shard, (_dp_index, sp_rank) in zip(shards, rank_map):
        token_ranges = [(0, 0)] * len(shard["rr_sample_ids"])
        for window, metadata, group in zip(
            shard[packed_microbatches_key], shard[pack_meta_key], shard["mb_groups"], strict=True
        ):
            position_ids = packing.batch_tensor(window, "position_ids", min_dims=2)
            if position_ids is not None and position_ids.ndim == 3:
                position_ids = position_ids[0]
            pieces = packing.window_row_pieces(position_ids, metadata, sp_size, sp_rank)
            for row, positions in zip(group, pieces, strict=True):
                if positions.numel():
                    token_ranges[int(row)] = (int(positions.min()), int(positions.max()) + 1)
        shard["rr_token_ranges"] = token_ranges
