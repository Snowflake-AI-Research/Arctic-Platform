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

"""SP orchestrator data plane: DP-split the global batch, pack each DP shard's token-budget row groups into
one ``[1, T]`` model call apiece, and give each of the ``sp`` ranks in a DP group its contiguous token window
of every call. Each row keeps its own ``0..len-1`` positions inside the packed call, so a window carries the
positions of the tokens it holds and the model's attention all-gather can rebuild the global varlen
boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

import torch

from arctic_platform.common.packing import DROP
from arctic_platform.common.packing import IGNORE_INDEX
from arctic_platform.common.packing import PackMetadata
from arctic_platform.common.packing import batch_input_ids
from arctic_platform.common.packing import batch_num_rows
from arctic_platform.common.packing import batch_position_ids
from arctic_platform.common.packing import batch_seqlen
from arctic_platform.common.packing import batch_tensor
from arctic_platform.common.packing import costliest_first
from arctic_platform.common.packing import map_batch_values
from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing import pad_packed_microbatch
from arctic_platform.common.packing import select_rows
from arctic_platform.common.packing import shard_valid_lengths
from arctic_platform.common.packing import split_groups_to_count
from arctic_platform.common.packing import token_budget_groups
from arctic_platform.common.packing import token_shard
from arctic_platform.common.packing import token_validity_mask
from arctic_platform.model.parallel import topology

from .loss import shift_sft_labels_for_logits
from .sft import SFT_REQUEST_CONFIG_KEY
from .sft import attach_sft_request_config


def ensure_next_token_labels(
    batch: dict,
    *,
    mask_final_target: bool = True,
) -> None:
    """Create next-token labels before SP slicing so shard-boundary targets stay correct."""
    if "labels" in batch:
        return
    input_ids = batch_input_ids(batch)
    if input_ids is not None:
        labels = torch.roll(input_ids, shifts=-1, dims=-1)
        if mask_final_target and labels.shape[-1] > 0:
            labels = labels.clone()
            labels[..., -1] = IGNORE_INDEX
        batch["labels"] = labels


def rank_to_dp_sp_map(
    world_size: int,
    sp_size: int,
    ep_size: int = 0,
    gpus_per_node: int = 0,
    ep_group_layout: str = "auto",
) -> List[Tuple[int, int]]:
    """``(dp_index, sp_rank)`` per world rank -- the single source of truth for which DP sample and
    token window each rank owns. Node-local-EP remaps this when EP stays intra-node and SP spans nodes.
    Host-complete EP keeps the contiguous map: SP groups are ``{0..sp-1}, {sp..2sp-1}, ...``."""
    layout = topology.normalize_ep_group_layout(ep_group_layout)
    node_local = topology.use_node_local_ep(world_size, sp_size, ep_size, gpus_per_node)
    if layout == "packed":
        node_local = (
            topology.resolve_ep_group_topology(world_size, sp_size, ep_size, gpus_per_node, layout) == "node-local"
        )
    if node_local and layout != "mesh":
        return topology.rank_to_dp_sp(world_size, ep_size, gpus_per_node, sp_size=sp_size)
    return [(rank // sp_size, rank % sp_size) for rank in range(world_size)]


def dp_index_per_rank(
    world_size: int,
    sp_size: int,
    ep_size: int = 0,
    gpus_per_node: int = 0,
    ep_group_layout: str = "auto",
) -> List[int]:
    """DP-shard index owned by each world rank. SP siblings share a DP shard, so they must all receive
    the same per-shard payload (e.g. router-replay ids)."""
    return [
        dp_index
        for dp_index, _sp_rank in rank_to_dp_sp_map(world_size, sp_size, ep_size, gpus_per_node, ep_group_layout)
    ]


PACKED_MICROBATCHES_KEY = "packed_microbatches"
PACK_META_KEY = "pack_meta"
MODEL_CALL_COUNT_KEY = "dss_model_call_count"
SHARD_ROWS_KEY = "dss_shard_rows"
SHARD_SEQLEN_KEY = "dss_shard_seqlen"

# Row-aligned payloads the worker projects onto its own window (action masks, router replay) or consumes as
# request metadata. Packing them as model inputs would splat them into the engine forward.
_WORKER_OWNED_KEYS = frozenset(
    {
        "action_masks",
        "routed_experts_list",
        "processing",
        "mb_groups",
        SFT_REQUEST_CONFIG_KEY,
    }
)


def _row_local_position_ids(reference: torch.Tensor) -> torch.Tensor:
    """Per-row positions ``0..S-1`` shaped like ``reference``, for requests that ship no ``position_ids``."""
    rows, sequence_length = (int(size) for size in reference.shape[:2])
    positions = torch.arange(sequence_length, dtype=torch.long, device=reference.device)
    return positions.unsqueeze(0).expand(rows, sequence_length).contiguous()


def worker_payload_of(dp_shard: dict, rows: int, sequence_length: int) -> dict:
    """The part of a DP shard a worker reads outside its packed model calls.

    Token data reaches the worker through the packed windows only. Sending the rows alongside them would put
    every token on the wire twice and copy the duplicate to the device before anything read it. What is left
    is the metadata: the request config, the row-aligned lists a worker projects onto its own window, and the
    shard's ``[rows, sequence_length]`` shape, which callers use for logging and to check row-aligned inputs
    against the shard they belong to.
    """

    def without_token_tensors(_key: str, value):
        if torch.is_tensor(value) and value.ndim >= 2 and int(value.shape[1]) == sequence_length:
            return DROP
        return value

    payload = map_batch_values(dp_shard, without_token_tensors)
    payload[SHARD_ROWS_KEY] = rows
    payload[SHARD_SEQLEN_KEY] = sequence_length
    return payload


def packed_group_shards(
    dp_shard: dict,
    group: Sequence[int],
    sp_size: int,
    token_mask: torch.Tensor,
    n_rows: int,
) -> Tuple[List[dict], PackMetadata]:
    """Pack one token-budget row group into a single ``[1, T]`` model call, then split it across SP ranks.

    Packing happens on the pre-SP rows, so the packed order is the global sequence order and every row keeps
    its own ``0..len-1`` positions. Splitting *that* token axis means concatenating the ranks' windows in
    ``sp_rank`` order reproduces the packed sequence, which is what the provider adapters rely on when they
    all-gather ``position_ids`` to rebuild the global varlen boundaries. Packing per SP shard instead would
    interleave rows rank-major and lose the per-row position origins.
    """
    index = torch.as_tensor([int(row) for row in group], dtype=torch.long)
    group_batch = select_rows(
        {key: value for key, value in dp_shard.items() if key not in _WORKER_OWNED_KEYS},
        index,
        n_rows,
    )
    group_batch["attention_mask"] = token_mask.index_select(0, index.to(token_mask.device))
    if batch_position_ids(group_batch) is None:
        group_batch["position_ids"] = _row_local_position_ids(group_batch["attention_mask"])

    packed, metadata = pack_microbatch(group_batch)
    packed, metadata = pad_packed_microbatch(packed, metadata, sp_size)
    return (
        [token_shard(packed, metadata, sp_size, sp_rank) for sp_rank in range(sp_size)],
        metadata,
    )


def _attach_packed_microbatches(
    shards: List[dict],
    dp_shards: List[dict],
    rank_to_dp_sp: List[Tuple[int, int]],
    dp_mb_groups: List[List[List[int]]],
    sp_size: int,
) -> None:
    """Give every rank its token window of each packed model call of its DP shard."""
    per_dp_packed: List[List[List[dict]]] = []
    per_dp_meta: List[List[PackMetadata]] = []
    for dp_index, groups in enumerate(dp_mb_groups):
        dp_shard = dp_shards[dp_index]
        n_rows = batch_num_rows(dp_shard)
        if n_rows is None:
            raise ValueError("SP packing requires 2D input_ids to infer the DP shard row count")
        token_mask = token_validity_mask(dp_shard)
        packed_per_group: List[List[dict]] = []
        meta_per_group: List[PackMetadata] = []
        for group in groups:
            rank_shards, metadata = packed_group_shards(dp_shard, group, sp_size, token_mask, n_rows)
            packed_per_group.append(rank_shards)
            meta_per_group.append(metadata)
        per_dp_packed.append(packed_per_group)
        per_dp_meta.append(meta_per_group)

    for rank, (dp_index, sp_rank) in enumerate(rank_to_dp_sp):
        shards[rank][PACKED_MICROBATCHES_KEY] = [group_shards[sp_rank] for group_shards in per_dp_packed[dp_index]]
        shards[rank][PACK_META_KEY] = per_dp_meta[dp_index]


def dp_shard_batch(
    batch: dict,
    world_size: int,
    sp_size: int,
    ep_size: int = 0,
    gpus_per_node: int = 0,
    ep_group_layout: str = "auto",
    attach_global_loss_counts: bool = True,
    attach_processing_loss_counts: bool = True,
    preserve_explicit_processing_loss_scale: bool = False,
    reject_conflicting_client_loss_scale: bool = False,
    sft_labels_are_shifted: bool = True,
    max_tokens_per_mb: int = 10240,
    *,
    batch_factory: Callable[[dict, int], Any],
) -> Tuple[Any, List[dict]]:
    """DP-split the global batch into ``world//sp`` shards, pack each shard's token-budget row groups into
    one model call apiece, and give each SP rank its token window of every call. Rank ``k`` -> DP shard
    ``k//sp``, window ``k%sp`` on the default mesh; node-local-EP remaps this via ``topology.rank_to_dp_sp``.

    ``batch_factory(batch, dp_size)`` supplies the caller's balanced sharder, with ``row_groups``, ``shards``,
    ``attach_global_loss_counts`` and ``restore`` methods.

    Returns ``(balanced_batch, shards)``: ``balanced_batch`` is the DP-level sharder (to
    restore/merge outputs), ``shards`` has one entry per world rank. A shard carries its windows and the
    metadata a worker reads beside them, not the rows the windows were packed from.

    Every sibling receives the same token-budget row-group plan. SFT request metadata carries the maximum
    group count per logical DP shard so every SP group executes one world-synchronized model-call schedule,
    including zero-loss padding when group counts differ.

    Labels are prepared before packing for every model provider: processing labels are synthesized, and
    model-style SFT labels are shifted into logit-aligned targets while the rows are still
    separate, so a row's last target is the token that follows it rather than the next row's first.
    """
    if world_size % sp_size != 0:
        raise ValueError(f"world_size ({world_size}) must be divisible by sp_size ({sp_size})")
    dp_size = world_size // sp_size

    global_batch_rows = batch_num_rows(batch)
    if global_batch_rows is not None and global_batch_rows < dp_size:
        raise ValueError(
            f"global batch has {global_batch_rows} row(s) but needs >= dp = world//sp = "
            f"{dp_size} (world_size={world_size}, sp_size={sp_size}) so every "
            f"data-parallel shard gets at least one sample; increase --bs to >= {dp_size}."
        )

    is_sft = attach_global_loss_counts and not isinstance(batch.get("processing"), dict)
    request_labels_are_shifted = sft_labels_are_shifted
    if is_sft:
        if sft_labels_are_shifted:
            ensure_next_token_labels(batch)
        elif "labels" not in batch:
            raise ValueError("labels-only SFT requests require tensor labels")
        else:
            # Every model call is a packed window that can hold several rows, so a model-side internal shift
            # would take the next row's first token as this row's last target. Shift here, before packing,
            # where the rows are still separate and the target after the last one is known to be absent.
            shift_sft_labels_for_logits(batch)
            request_labels_are_shifted = True
    elif isinstance(batch.get("processing"), dict) or sft_labels_are_shifted:
        ensure_next_token_labels(batch, mask_final_target=False)

    # Token-budget grouping has to know which tokens are real. Requests normally ship ``position_ids``
    # (an ``attention_mask`` wide enough for a long batch costs more to move than the positions it encodes).
    # When a request ships neither, nothing marks padding, so every token in the rectangle is real: hand the
    # batch plain ``0..S-1`` rows rather than guessing pad positions from ``input_ids`` values.
    if batch_tensor(batch, "attention_mask", min_dims=2) is None and batch_position_ids(batch) is None:
        input_ids = batch_input_ids(batch)
        if input_ids is None:
            raise ValueError("dispatch requires 2D input_ids to plan token-budget microbatches")
        batch["position_ids"] = _row_local_position_ids(input_ids)

    balanced_batch = batch_factory(batch, dp_size)
    # Group from full (pre-SP) DP shard membership so SP and non-SP share token-budget semantics. The row
    # lengths come from the batch's own validity mask, split by the shard assignment, so planning costs one
    # mask rather than a full materialization of every shard.
    request_valid_lengths = shard_valid_lengths(batch)
    dp_valid_lengths = [[request_valid_lengths[row] for row in rows] for rows in balanced_batch.row_groups()]
    dp_mb_groups = [
        token_budget_groups(valid_lengths, max_tokens_per_mb) if valid_lengths else []
        for valid_lengths in dp_valid_lengths
    ]
    # Token budgets are applied per DP shard, and equal row counts do not imply equal group counts: rows of
    # different lengths fill a budget differently. A rank that runs a call its peers have finished issues
    # collectives with no partner -- ZeRO reduces over the whole world, and expert-parallel groups span DP
    # shards -- so the whole request runs one call count. A shard that needed fewer splits its groups to reach
    # it, which costs nothing because the tokens are the same; only a shard with fewer rows than the count has
    # to pad, and the worker does that by repeating its last call with the loss zeroed.
    request_model_call_count = max((len(groups) for groups in dp_mb_groups), default=1)
    # Each call ends at a collective across DP shards, so call k should cost what the other shards' call k cost.
    # Ordering every shard costliest-first lines those calls up; row order would pair a long call with a short one.
    dp_mb_groups = [
        costliest_first(
            split_groups_to_count(groups, valid_lengths, request_model_call_count),
            valid_lengths,
            max_tokens_per_mb,
        )
        for groups, valid_lengths in zip(dp_mb_groups, dp_valid_lengths)
    ]
    if attach_global_loss_counts and is_sft:
        if global_batch_rows is None:
            raise ValueError("SFT dispatch requires 2D input_ids to infer the model-call count")
        attach_sft_request_config(
            batch,
            dp_size=dp_size,
            labels_are_shifted=request_labels_are_shifted,
            model_call_count=request_model_call_count,
        )
    if attach_global_loss_counts:
        balanced_batch.attach_global_loss_counts(
            attach_processing_loss_counts=attach_processing_loss_counts,
            preserve_explicit_processing_loss_scale=preserve_explicit_processing_loss_scale,
            reject_conflicting_client_loss_scale=reject_conflicting_client_loss_scale,
        )
    dp_shards = balanced_batch.shards()

    rank_to_dp_sp = rank_to_dp_sp_map(world_size, sp_size, ep_size, gpus_per_node, ep_group_layout)

    dp_shard_shapes: List[Tuple[int, int]] = []
    for dp_shard in dp_shards:
        rows, sequence_length = batch_num_rows(dp_shard), batch_seqlen(dp_shard)
        if rows is None or sequence_length is None:
            raise ValueError("SP sharding requires 2D input_ids to infer a shard's row count and width")
        dp_shard_shapes.append((rows, sequence_length))

    shards: List[dict] = []
    for dp_index, _sp_rank in rank_to_dp_sp:
        shard = worker_payload_of(dp_shards[dp_index], *dp_shard_shapes[dp_index])
        shard["mb_groups"] = dp_mb_groups[dp_index]
        shard[MODEL_CALL_COUNT_KEY] = request_model_call_count
        shards.append(shard)
    _attach_packed_microbatches(shards, dp_shards, rank_to_dp_sp, dp_mb_groups, sp_size)
    return balanced_batch, shards


@dataclass(frozen=True)
class BatchDispatch:
    balanced: Any
    shards: List[dict]
    rank_map: Optional[List[Tuple[int, int]]]

    @property
    def dp_indices(self) -> List[int]:
        if self.rank_map is None:
            return list(range(len(self.shards)))
        return [dp_index for dp_index, _sp_rank in self.rank_map]

    def restore(self, outputs: list[dict | None]) -> dict:
        return self.balanced.restore(outputs, rank_to_dp_sp=self.rank_map)


def dispatch_batch(
    batch: dict,
    world_size: int,
    sp_size: int,
    *,
    ep_size: int = 0,
    gpus_per_node: int = 0,
    ep_group_layout: str = "auto",
    attach_global_loss_counts: bool = False,
    attach_processing_loss_counts: bool = True,
    preserve_explicit_processing_loss_scale: bool = False,
    reject_conflicting_client_loss_scale: bool = False,
    sft_labels_are_shifted: bool = True,
    max_tokens_per_mb: int = 10240,
    batch_factory: Callable[[dict, int], Any],
) -> BatchDispatch:
    """Shard one request for worker dispatch and retain its restore map.

    SFT and RL, with and without SP, all take this one route: group the DP shard's rows by token budget, pack
    each group into a single ``[1, T]`` model call, and give every rank its window of that call. ``sp_size == 1``
    is not a special case, it is the case where a rank's window is the whole packed call.
    """
    if sp_size <= 0:
        raise ValueError(f"sp_size must be positive, got {sp_size}")

    balanced, shards = dp_shard_batch(
        batch,
        world_size,
        sp_size,
        ep_size=ep_size,
        gpus_per_node=gpus_per_node,
        ep_group_layout=ep_group_layout,
        attach_global_loss_counts=attach_global_loss_counts,
        attach_processing_loss_counts=attach_processing_loss_counts,
        preserve_explicit_processing_loss_scale=preserve_explicit_processing_loss_scale,
        reject_conflicting_client_loss_scale=reject_conflicting_client_loss_scale,
        sft_labels_are_shifted=sft_labels_are_shifted,
        max_tokens_per_mb=max_tokens_per_mb,
        batch_factory=batch_factory,
    )
    return BatchDispatch(
        balanced,
        shards,
        rank_to_dp_sp_map(world_size, sp_size, ep_size, gpus_per_node, ep_group_layout),
    )
