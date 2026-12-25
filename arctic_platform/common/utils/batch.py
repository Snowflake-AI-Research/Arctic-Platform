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

import os
from collections.abc import Mapping
from typing import Any
from typing import Iterable

# import itertools
import torch

from arctic_platform.common.registry import is_declared_summed_metric
from arctic_platform.common.training_metrics import fold_metric_pairs

from .server_models import resolve_parallelism_degree


def contains_media(batch_data: Any) -> bool:
    """Whether a batch or a list of microbatches contains media leaves."""
    from arctic_platform.common.packing import MEDIA_BYTES_KEYS
    from arctic_platform.common.packing import registered_media_keys

    if isinstance(batch_data, list):
        return any(contains_media(microbatch) for microbatch in batch_data)
    if not isinstance(batch_data, Mapping):
        return False
    keys = registered_media_keys() | set(MEDIA_BYTES_KEYS.values())
    return any(batch_data.get(key) is not None for key in keys)


def dp_sp_world_size(world_size: int, sp_size: int = 1) -> int:
    """DP degree under SP: ``world_size // sp_size`` (each SP group is one DP replica)."""
    sp_size = resolve_parallelism_degree(sp_size, "sp_size")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1; got {world_size!r}")
    if world_size % sp_size != 0:
        raise ValueError(f"world_size ({world_size}) must be divisible by sp_size ({sp_size})")
    return world_size // sp_size


def shard_token_stats(batch_data: dict, meta_data: dict | None = None) -> dict[str, int]:
    """Summarize valid token counts for DP straggler diagnosis."""
    stats: dict[str, int] = {}
    am = batch_data.get("attention_mask")
    if torch.is_tensor(am) and am.ndim == 2:
        lens = am.sum(dim=1).to(torch.int64)
        stats["valid_tokens"] = int(lens.sum().item())
        stats["batch_size"] = int(am.shape[0])
        stats["seq_len_min"] = int(lens.min().item())
        stats["seq_len_max"] = int(lens.max().item())
    cu = batch_data.get("cu_seqlens")
    if torch.is_tensor(cu) and cu.numel() > 0:
        stats["cu_seqlens_packed"] = int(cu[-1].item())
    input_ids = batch_data.get("input_ids")
    if torch.is_tensor(input_ids):
        if input_ids.ndim == 1:
            stats["packed_tokens"] = int(input_ids.numel())
        elif input_ids.ndim == 2 and input_ids.shape[0] == 1:
            stats["packed_tokens"] = int(input_ids.shape[1])
    loss_mask = batch_data.get("loss_mask")
    if torch.is_tensor(loss_mask):
        stats["loss_mask_tokens"] = int(loss_mask.sum().item())
    if meta_data:
        bnt = meta_data.get("batch_num_tokens")
        if bnt is not None:
            stats["meta_batch_num_tokens"] = int(bnt)
    return stats


def log_dp_shard_tokens(rank: int, tag: str, batch_data: dict, meta_data: dict | None = None) -> None:
    """Log per-DP-rank token stats when ARL_LOG_DP_SHARD_TOKENS is set."""
    if not os.environ.get("ARL_LOG_DP_SHARD_TOKENS"):
        return
    stats = shard_token_stats(batch_data, meta_data)
    if not stats:
        return
    parts = " ".join(f"{k}={v}" for k, v in sorted(stats.items()))
    print(f"[{rank}] [DP-shard] {tag}: {parts}", flush=True)


# Cortex ``context`` / AP ``meta`` keys whose dim 0 is the batch. ``_split_batch``
# shards ``batch`` and replicates ``meta``, so these must live in ``batch``.
BATCH_DIM_CONTEXT_KEYS = frozenset(
    {
        "advantages",
        "old_log_probs",
        "old_log_probs_shifted",
        "loss_mask",
        "response_mask",
        "ref_log_prob",
        "ref_log_probs",
        "ref_log_probs_shifted",
        "prox_logp",
        "prox_logp_shifted",
        "labels",
        "sft_mask",
        "echo_observation_mask",
        "echo_observation_token_counts",
        "nll_mask",
        "teacher_log_probs_shifted",
        "sampler_kl_weights",
        "versions",
        "prompt_group_ids",
        "prompt_token_counts",
        "sequence_loss_weights",
        "rollout_is_weights",
        "teacher_token_ids",
        "teacher_log_probs",
        "teacher_tail_log_prob",
        "kd_mask",
        "logprob_weights_shifted",
    }
)

# Forward scalars carried on ``meta`` only. ``meta`` is replicated to every
# data-parallel rank, so these must be one value, never a per-token tensor.
META_FWD_SCALAR_KEYS = frozenset({"temperature", "calculate_entropy"})


def _bag_values_equal(left, right) -> bool:
    """Whether two bag values are the same object contents.

    Tensors compare with ``torch.equal``. A bare ``==`` on ``input_ids`` is a
    tensor, and using it as a boolean raises.
    """
    if torch.is_tensor(left) and torch.is_tensor(right):
        return left.shape == right.shape and left.dtype == right.dtype and bool(torch.equal(left, right))
    if torch.is_tensor(left) or torch.is_tensor(right):
        return False
    if isinstance(left, (dict, list, tuple)) or isinstance(right, (dict, list, tuple)):
        return False
    return left == right


def _assert_disjoint_bags(batch_data: dict, meta_data: dict, where: str) -> None:
    overlap = sorted(set(batch_data) & set(meta_data))
    if overlap:
        raise ValueError(
            f"{where}: keys {overlap!r} are on both batch and meta; send each key on exactly one bag "
            "(batch is sharded across DP ranks, meta is replicated to every rank)"
        )


def _reject_meta_fwd_scalars_on_batch(batch_data: dict, where: str) -> None:
    present = sorted(META_FWD_SCALAR_KEYS & set(batch_data))
    if present:
        raise ValueError(
            f"{where}: {present!r} are forward scalars and must be sent on meta as one value, not on batch"
        )


def _resolve_cortex_overlap(batch_data: dict, meta_data: dict) -> None:
    """Drop a Cortex duplicate that carries the same value on both bags.

    Model inputs stay on ``kwargs`` (sharded). ``temperature`` and
    ``calculate_entropy`` stay on ``context`` (replicated).
    """
    for key in sorted(set(batch_data) & set(meta_data)):
        if not _bag_values_equal(batch_data[key], meta_data[key]):
            raise ValueError(f"kwargs and context disagree on {key!r}; a key sent on both must carry the same value")
        if key in META_FWD_SCALAR_KEYS:
            del batch_data[key]
        else:
            del meta_data[key]


def promote_batch_dim_to_batch(batch_data: dict, meta_data: dict) -> tuple[dict, dict]:
    """Move batch-dim tensors from ``meta``/Cortex ``context`` into ``batch``.

    ``unpack_batch`` rejects a key that is already on both bags. The branch that
    drops a meta tensor when ``batch`` already has the key remains for direct
    callers. Non-tensor values (e.g. SkyRL ``rollout_is_weights: None``) stay
    on ``meta`` so later ``v.shape`` debug loops and DP split do not see a None
    batch field.
    """
    batch_data = dict(batch_data)
    meta_data = dict(meta_data)
    for key in BATCH_DIM_CONTEXT_KEYS:
        if key not in meta_data:
            continue
        value = meta_data[key]
        if not torch.is_tensor(value):
            continue
        if key not in batch_data:
            batch_data[key] = value
        del meta_data[key]
    return batch_data, meta_data


def _promote_list_batch(batch_list: list, meta_data: dict) -> tuple[list, dict]:
    """Promote labels onto each GAS microbatch, or raise."""
    meta_data = dict(meta_data)
    promoted: list[dict] = []
    meta_labels = meta_data.get("labels") if "labels" in meta_data else None
    for index, microbatch in enumerate(batch_list):
        if not isinstance(microbatch, dict):
            raise TypeError(f"gas microbatch must be a dict of tensors, got {type(microbatch).__name__}")
        microbatch = dict(microbatch)
        if "labels" not in microbatch:
            if isinstance(meta_labels, list):
                if index >= len(meta_labels):
                    raise ValueError(
                        f"meta labels list has {len(meta_labels)} entries but batch has {len(batch_list)} microbatches"
                    )
                microbatch["labels"] = meta_labels[index]
            elif "labels" in meta_data:
                raise ValueError(
                    "labels on meta cannot be applied to a list-shaped batch; "
                    "put per-microbatch labels on each element"
                )
        promoted.append(microbatch)
    if "labels" in meta_data:
        if all("labels" in microbatch for microbatch in promoted):
            del meta_data["labels"]
        else:
            raise ValueError("labels remain on meta for a list-shaped batch")
    return promoted, meta_data


def unpack_batch(batch: dict) -> tuple:
    """Return ``(args, batch, meta, processing)``.

    Accepts AP ``{"batch", "meta", "processing"}`` and Cortex
    ``{"kwargs", "context", "processing"}``. Batch-dim keys in ``context`` /
    ``meta`` are moved onto ``batch`` before DP split. ``temperature`` and
    ``calculate_entropy`` stay on ``meta``.
    """
    if "kwargs" in batch:
        batch_data = dict(batch.get("kwargs") or {})
        meta_data = dict(batch.get("context") or {})
        processing = batch.get("processing") or {}
        _resolve_cortex_overlap(batch_data, meta_data)
        _reject_meta_fwd_scalars_on_batch(batch_data, "unpack_batch")
    else:
        batch_data = batch["batch"]
        meta_data = dict(batch["meta"])
        processing = batch["processing"]
        if isinstance(batch_data, dict):
            batch_data = dict(batch_data)
            _reject_meta_fwd_scalars_on_batch(batch_data, "unpack_batch")
            _assert_disjoint_bags(batch_data, meta_data, "unpack_batch")
        elif isinstance(batch_data, list):
            for index, microbatch in enumerate(batch_data):
                if not isinstance(microbatch, dict):
                    continue
                where = f"gas microbatch {index}"
                _reject_meta_fwd_scalars_on_batch(microbatch, where)
                _assert_disjoint_bags(microbatch, meta_data, where)

    if isinstance(batch_data, list):
        batch_data, meta_data = _promote_list_batch(batch_data, meta_data)
    elif isinstance(batch_data, dict):
        batch_data, meta_data = promote_batch_dim_to_batch(batch_data, meta_data)
    return {}, batch_data, meta_data, processing


def _row_bounds(n_rows: int, num_chunks: int) -> list[tuple[int, int]]:
    """Same cuts as ``torch.tensor_split``: the first ``n % k`` chunks are one longer."""
    base, extra = divmod(n_rows, num_chunks)
    bounds = []
    start = 0
    for index in range(num_chunks):
        size = base + (1 if index < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def _split_value(val, num_chunks: int):
    """Split a tensor or list along the batch (first) dimension."""
    if isinstance(val, torch.Tensor):
        if val.ndim == 0:
            return [val] * num_chunks
        if val.shape[0] < num_chunks:
            raise ValueError(
                f"Batch dimension {val.shape[0]} is smaller than num_workers "
                f"{num_chunks}. The client must send at least one sample per "
                "DP worker."
            )
        return list(torch.tensor_split(val, num_chunks, dim=0))
    if isinstance(val, list):
        if len(val) < num_chunks:
            raise ValueError(
                f"Batch size {len(val)} is smaller than num_workers "
                f"{num_chunks}. The client must send at least one sample per "
                "DP worker."
            )
        return [val[start:end] for start, end in _row_bounds(len(val), num_chunks)]
    return [val] * num_chunks


def split_dict(d: dict, num_chunks: int) -> list[dict]:
    """Split every value in a dict across DP ranks."""
    if not d:
        return [{}] * num_chunks
    split_vals = {k: _split_value(v, num_chunks) for k, v in d.items()}
    return [{k: split_vals[k][i] for k in d} for i in range(num_chunks)]


def split_media_batch(d: dict, num_chunks: int, spec, spatial_merge_size: int | None) -> list[dict]:
    """``split_dict`` for a batch whose top-level media leaves follow its rows, by the model's media ``spec``.

    Every other leaf is cut by its first dimension as ``split_dict`` cuts it. The media leaves count patches and
    items, not rows, so each chunk instead gets the images and videos of its own rows, their row ids renumbered to
    the chunk (``select_media_rows``).
    """
    from arctic_platform.common.packing import batch_num_rows
    from arctic_platform.common.packing import select_media_rows
    from arctic_platform.common.packing import split_media

    rest, media = split_media(d, spec=spec)
    chunks = split_dict(rest, num_chunks)
    if not media:
        return chunks
    n_rows = batch_num_rows(rest)
    if n_rows is None:
        raise ValueError("splitting a batch with media needs 2D input_ids to count its rows")
    for chunk, (start, end) in zip(chunks, _row_bounds(n_rows, num_chunks)):
        rows = torch.arange(start, end, dtype=torch.long)
        chunk.update(select_media_rows(media, rows, n_rows, spec=spec, spatial_merge_size=spatial_merge_size))
    return chunks


def _flatten_assignment(assignment: list[list[int]] | None) -> list[int] | None:
    if assignment is None:
        return None
    return [row for rows in assignment for row in rows]


def _reorder_rows(batch_data: dict, indices: list[int]) -> None:
    """Permute row-aligned tensors and lists into assignment order.

    A value whose length is not the row count stays put. Lists use the same
    index order as tensors so a per-row field cannot stay in arrival order
    while its tensors move.
    """
    n_rows = len(indices)
    order = None
    for key, value in list(batch_data.items()):
        if torch.is_tensor(value) and value.ndim >= 1 and int(value.shape[0]) == n_rows:
            if order is None:
                order = torch.tensor(indices, dtype=torch.long)
            batch_data[key] = value.index_select(0, order.to(device=value.device))
        elif isinstance(value, list) and len(value) == n_rows:
            batch_data[key] = [value[row] for row in indices]


def reconstruct_position_ids_(batch_data: dict) -> None:
    """Rebuild canonical 0-based per-sequence position_ids from attention_mask in-place.

    The client may drop ``position_ids`` from the wire payload (they are a derivable
    per-sequence arange) to save serializing/transferring an int64 [B, S] tensor. Here
    we regenerate the exact same values the client would have sent (matching how
    the packed layout derives them): position ``p`` for the p-th valid token in each row,
    and 0 at padded positions. Must run before any consumer (reorg/dedup/model).
    """
    attention_mask = batch_data.get("attention_mask")
    if not torch.is_tensor(attention_mask) or attention_mask.ndim != 2:
        raise ValueError(
            "Cannot reconstruct position_ids: a 2D [B, S] attention_mask is required "
            "(set arctic_rl.drop_position_ids=False for 3D/mrope position_ids)."
        )
    attention_mask_long = attention_mask.to(torch.long)
    batch_data["position_ids"] = (attention_mask_long.cumsum(dim=-1) - 1).clamp_(min=0) * attention_mask_long


def _refuse_media_split(batch_data) -> None:
    """Refuse to cut a batch with media leaves across DP workers.

    The cutter slices every tensor by its first dimension, but media leaves count patches (``pixel_values``) or
    items (grids, row ids) rather than rows, and row ids are global to the batch: a cut would hand each worker
    pixels and grids of other rows. A caller that splits a media batch by its rows first (``select_rows`` and
    ``select_media_rows`` in ``common.packing``, as a service's dispatch does) sends each worker its own batch.
    """
    from arctic_platform.common.packing import MediaBatchError
    from arctic_platform.common.packing import registered_media_keys

    media_keys = registered_media_keys()
    microbatches = batch_data if isinstance(batch_data, list) else [batch_data]
    keys = sorted({key for mb in microbatches if isinstance(mb, dict) for key in mb if key in media_keys})
    if keys:
        raise MediaBatchError(
            f"this server splits a batch across DP workers by its first dimension, which media leaves {keys} do not"
            " share: split a media batch by its rows before sending it (select_rows and select_media_rows), or use"
            " one worker"
        )


def sequence_parallel_worker_groups(worker_info: list[dict] | None, num_workers: int, sp_size: int) -> list[list[int]]:
    """Bind ordered SP rank memberships to worker-list indices, without assuming rank layout."""
    num_workers = resolve_parallelism_degree(num_workers, "num_workers")
    sp_size = resolve_parallelism_degree(sp_size, "sp_size")
    dp_sp_world_size(num_workers, sp_size)
    if worker_info is None:
        if sp_size > 1:
            raise ValueError(
                "sequence-parallel data-plane is not implemented without actual worker SP membership; "
                "supply get_sequence_parallel_info results for logical-DP preparation"
            )
        return [[index] for index in range(num_workers)]
    if not isinstance(worker_info, list) or len(worker_info) != num_workers:
        raise ValueError("SP membership requires one record per worker")
    rank_indices: dict[int, int] = {}
    for index, info in enumerate(worker_info):
        if not isinstance(info, dict):
            raise ValueError("SP membership record must be a dict")
        rank, size, local_rank = info.get("rank"), info.get("sp_size"), info.get("sp_rank")
        ranks = info.get("sp_ranks")
        if (
            type(rank) is not int
            or not 0 <= rank < num_workers
            or rank in rank_indices
            or type(info.get("world_size")) is not int
            or info["world_size"] != num_workers
            or type(size) is not int
            or size != sp_size
            or type(local_rank) is not int
            or not 0 <= local_rank < sp_size
            or not isinstance(ranks, list)
            or len(ranks) != sp_size
            or any(type(peer) is not int or not 0 <= peer < num_workers for peer in ranks)
            or len(set(ranks)) != sp_size
            or ranks[local_rank] != rank
        ):
            raise ValueError("inconsistent worker SP membership")
        rank_indices[rank] = index
    groups: list[list[int]] = []
    covered: set[int] = set()
    for info in worker_info:
        rank, ranks = info["rank"], info["sp_ranks"]
        if rank in covered:
            continue
        if covered.intersection(ranks):
            raise ValueError("worker SP groups overlap")
        indices = [rank_indices[peer] for peer in ranks]
        if any(worker_info[index]["sp_ranks"] != ranks for index in indices):
            raise ValueError("workers disagree on ordered SP group membership")
        groups.append(indices)
        covered.update(ranks)
    return groups


def _split_batch(
    batch: dict, num_workers: int, sp_size: int = 1, call_plan=None, *, worker_sp_info: list[dict] | None = None
) -> tuple[list[dict], list | None]:
    """Split a batch across workers and stamp the DP loss scale.

    Without sequence parallelism (SP), cut one disjoint row shard per worker and
    stamp ``dp_size = num_workers``. With SP, each group is one logical
    data-parallel (DP) replica: split rows across groups, replicate within each
    group, and stamp ``dp_size = num_workers // sp_size``.
    ``zip(workers, shards)`` stays 1:1.

    Supports two wire shapes for ``batch["batch"]``:
      * **dict** of tensors: one concatenated mini-batch. With ``call_plan``
        (the job's :class:`~arctic_platform.common.call_plan.CallPlanSettings`)
        every shard carries its packed model calls under ``CALL_PLAN_KEY``,
        planned for the whole request; without it the worker re-splits the
        shard by ``gradient_accumulation_steps``. A ``prefix_sharing`` plan
        keeps each prompt group on one shard where the cut allows.
      * **list** of microbatch dicts: each entry is one GAS microbatch already,
        for a loss on the worker's gradient-accumulation loop; DP-shard each
        microbatch independently so the worker skips concat→``split_dict`` and
        avoids cross-GAS re-padding. A loss whose batching callback concatenates
        its list arrives here as a dict.

    With actual ``worker_sp_info``, split logical DP rows and replicate each shard
    across its ordered SP group. This is preparation, not native token partition:
    an SP consumer must still partition packed tokens, align causal targets and
    assemble sequence-local results. Unbound native callers continue to reject.
    """
    groups = sequence_parallel_worker_groups(worker_sp_info, num_workers, sp_size)
    dp_size = len(groups)
    _, batch_data, meta_data, processing = unpack_batch(batch)

    reorder_indices = None
    meta_data = dict(meta_data)
    if dp_size > 1:
        _refuse_media_split(batch_data)
    meta_data.update(dp_size=dp_size)
    if call_plan is not None and resolve_parallelism_degree(sp_size, "sp_size") > 1:
        raise ValueError("planned model calls are not supported with sequence parallelism (sp_size > 1)")
    # The server and worker route on ``is True`` while run_pipeline branches on truthiness, so only a bool agrees.
    zorro_train_enable = meta_data.get("zorro_train_enable")
    if zorro_train_enable is not None and not isinstance(zorro_train_enable, bool):
        raise ValueError(f"meta zorro_train_enable must be a bool, got {zorro_train_enable!r}")

    if zorro_train_enable is True and call_plan is not None and call_plan.prefix_sharing:
        raise ValueError("a prefix_sharing job shares prefixes itself; do not send zorro_train_enable")

    if isinstance(batch_data, list):
        if not batch_data:
            raise ValueError("batch microbatch list is empty")
        per_worker: list[list[dict]] = [[] for _ in range(num_workers)]
        for mb in batch_data:
            if not isinstance(mb, dict):
                raise TypeError(f"gas microbatch must be a dict of tensors, got {type(mb).__name__}")
            mb = dict(mb)  # shallow copy before optional in-place reconstruct
            if meta_data.get("drop_position_ids", False) and "position_ids" not in mb:
                reconstruct_position_ids_(mb)
            mb_shards = split_dict(mb, dp_size)
            for group, shard in zip(groups, mb_shards):
                for index in group:
                    per_worker[index].append(dict(shard))
        shards = [dict(batch=per_worker[i], meta=meta_data, processing=processing) for i in range(num_workers)]
        return shards, reorder_indices

    # --- one [B, S] dict ---
    # position_ids may have been dropped on the wire (client-side optimization);
    # reconstruct them from attention_mask before anything consumes them.
    if meta_data.get("drop_position_ids", False) and "position_ids" not in batch_data:
        reconstruct_position_ids_(batch_data)

    from arctic_platform.common.call_plan import CALL_PLAN_KEY
    from arctic_platform.common.call_plan import plan_request_calls
    from arctic_platform.common.call_plan import request_prompt_group_ids
    from arctic_platform.common.utils.balanced_batch import assign_balanced_batch

    if zorro_train_enable is True:
        call_plan = None
    group_ids = batch_data.get("prompt_group_ids")
    if (
        call_plan is not None
        and call_plan.prefix_sharing
        and group_ids is None
        and "prompt_group_ids" not in meta_data
    ):
        group_ids = request_prompt_group_ids(batch_data)
    assignment = assign_balanced_batch(
        dp_size,
        meta_data,
        input_ids=batch_data.get("input_ids"),
        attention_mask=batch_data.get("attention_mask"),
        prompt_group_ids=group_ids,
    )
    reorder_indices = _flatten_assignment(assignment)
    if reorder_indices is not None:
        _reorder_rows(batch_data, reorder_indices)

    batch_data_shards = split_dict(batch_data, dp_size)
    plans = plan_request_calls(batch_data_shards, meta_data, call_plan) if call_plan is not None else None
    shards = [None] * num_workers
    for position, (group, shard) in enumerate(zip(groups, batch_data_shards)):
        for index in group:
            shards[index] = dict(batch=dict(shard), meta=meta_data, processing=processing)
            if plans is not None:
                shards[index][CALL_PLAN_KEY] = plans[position]
    return shards, reorder_indices


ray_split_batch = _split_batch


def dump_dict_payload(payload: dict, tag: str):
    return
    for k, v in payload.items():
        if isinstance(v, torch.Tensor):
            print(f"{tag}: {k=} {v.shape=} {v=}")
        else:
            print(f"{tag}: {k=} {v=}")


def merge_dict_shards(shards_list: list[dict]) -> dict:
    if len(shards_list) <= 1:
        return shards_list[0] if shards_list else {}
    import collections

    combined = collections.defaultdict(list)
    for d in shards_list:
        dump_dict_payload(d, "merge_dict_shards in")
    for d in shards_list:
        for k, v in d.items():
            if isinstance(v, list):
                combined[k].extend(v)
            else:
                combined[k].append(v)

    dump_dict_payload(combined, "merge_dict_shards out")
    for k, v in combined.items():
        if isinstance(v, list) and all(torch.is_tensor(x) for x in v):
            combined[k] = torch.cat(v)

    dump_dict_payload(combined, "merge_dict_shards out after stack")
    return combined


_METRIC_PAIR_SUM_SUFFIX = ".sum"
_METRIC_PAIR_TOKENS_SUFFIX = ".tokens"
_SUMMED_METRIC_PREFIXES = ("loss_term_",)
_SUMMED_METRIC_SUFFIXES = ("_sum", "_count")


def paired_metric_keys(keys: Iterable[str]) -> set[str]:
    """The ``{name}.sum`` / ``{name}.tokens`` keys among ``keys`` that come as a pair, both of each pair."""
    keys = set(keys)
    paired: set[str] = set()
    for key in keys:
        if key.endswith(_METRIC_PAIR_SUM_SUFFIX):
            tokens_key = key[: -len(_METRIC_PAIR_SUM_SUFFIX)] + _METRIC_PAIR_TOKENS_SUFFIX
            if tokens_key in keys:
                paired |= {key, tokens_key}
    return paired


def metric_is_summed(key: str) -> bool:
    """Whether a scalar metric is additive across microbatches and DP ranks.

    A loss fn declares its additive metrics at registration
    (``register_loss_fn(..., summed_metrics=...)``). Undeclared keys fall back
    to the naming convention: objective-term contributions (``loss_term_*``)
    and token/sequence counts (``*_count``, ``*_sum``) are SUMMED. Averaging
    them misreports totals whenever a call splits across packed microbatches,
    GAS, or DP ranks.

    SFT pairing uses ``{name}.sum`` / ``{name}.tokens`` via the combiners below
    and is not this helper.
    """
    if is_declared_summed_metric(key):
        return True
    return key.startswith(_SUMMED_METRIC_PREFIXES) or key.endswith(_SUMMED_METRIC_SUFFIXES)


def combine_metric_shards(shards_list: list[dict]) -> dict:
    """Combine per-shard metric dicts into a single scalar-per-key dict.

    Each shard is expected to contribute either:
      * paired ``{name}.sum`` / ``{name}.tokens`` numeric values (a token-mean
        partial aggregation), in which case the output exposes
        ``output[name] = Σ shards .sum / Σ shards .tokens`` — i.e. a global
        token-weighted mean across all shards; or
      * a plain numeric value, in which case the output exposes the mean of
        that value across the shards (the common-sense default for
        replicated scalars like ``grad_norm`` and ``lr``); or
      * a non-numeric value, which is passed through from the first shard
        that defines the key.

    This is the cross-rank counterpart to the per-microbatch summation done
    inside the per-rank worker (see ``deepspeed_worker._forward_maybe_backward``).
    Together they collapse the per-(rank × microbatch) list shape produced by
    the older ``merge_dict_shards``-everywhere approach into one scalar per
    metric per ``fwd_bwd`` call, which corresponds to one mini-batch.
    """
    if not shards_list:
        return {}

    numeric_totals: dict[str, float] = {}
    numeric_counts: dict[str, int] = {}
    passthrough: dict = {}

    for shard in shards_list:
        if not shard:
            continue
        for k, v in shard.items():
            if isinstance(v, bool):
                # bool is a subclass of int; treat as passthrough so we don't
                # accidentally sum True/False values.
                passthrough.setdefault(k, v)
                continue
            if isinstance(v, (int, float)):
                numeric_totals[k] = numeric_totals.get(k, 0.0) + float(v)
                numeric_counts[k] = numeric_counts.get(k, 0) + 1
            else:
                passthrough.setdefault(k, v)

    out: dict = {}
    # First, fold any paired ``.sum`` / ``.tokens`` keys into their base name
    # as a token-weighted global mean.
    paired_bases = fold_metric_pairs(shards_list, out)

    # Then carry over any non-paired numeric keys as a simple mean across
    # the shards that contributed (matches the common case where a metric
    # is the same on every rank, e.g. ``grad_norm`` or ``lr``).
    for k, total in numeric_totals.items():
        if k.endswith(_METRIC_PAIR_SUM_SUFFIX):
            base = k[: -len(_METRIC_PAIR_SUM_SUFFIX)]
            if base in paired_bases:
                continue
        if k.endswith(_METRIC_PAIR_TOKENS_SUFFIX):
            base = k[: -len(_METRIC_PAIR_TOKENS_SUFFIX)]
            if base in paired_bases:
                continue
        if k in out:
            continue
        if metric_is_summed(k):
            out[k] = total
            continue
        count = numeric_counts.get(k, 1)
        out[k] = total / count if count > 0 else total

    # Finally, expose any non-numeric passthrough values that the public
    # metric name doesn't already cover.
    for k, v in passthrough.items():
        out.setdefault(k, v)

    return out


def finalize_fwd_bwd_metrics(rank_results: list[dict]) -> tuple[dict, float]:
    """Collapse per-rank fwd_bwd results to ``(metrics, avg_loss)``.

    ``avg_loss`` is the global token-mean ``metrics["loss"]`` when paired
    ``loss.sum`` / ``loss.tokens`` were emitted; otherwise the sum of per-rank
    ``avg_loss`` (legacy GRPO / non-paired paths).
    """
    metrics = combine_metric_shards([r.get("metrics") or {} for r in rank_results])
    if "loss" in metrics:
        return metrics, float(metrics["loss"])
    return metrics, float(sum(r.get("avg_loss", 0.0) for r in rank_results))


def combine_metric_microbatches(per_microbatch_metric_dicts: list[dict]) -> dict:
    """Per-rank counterpart to ``combine_metric_shards``.

    Aggregates each rank's per-microbatch metric dicts into a single
    rank-level dict using the same convention as ``combine_metric_shards``:

      * Paired ``{name}.sum`` and ``{name}.tokens`` numerics are summed
        across microbatches (so the partial token-mean accumulator grows
        correctly).
      * Other numerics are averaged across the microbatches that emitted
        them (mirrors how replicated constants like ``kl_coef`` should
        behave so the cross-rank combiner doesn't end up with a value
        inflated by the per-rank microbatch count).
      * Non-numerics are passed through from the first microbatch that
        defines them.

    The returned dict is one rank's contribution to a single mini-batch and
    is meant to be re-aggregated across DP ranks via
    ``combine_metric_shards``.
    """
    if not per_microbatch_metric_dicts:
        return {}

    numeric_totals: dict[str, float] = {}
    numeric_counts: dict[str, int] = {}
    passthrough: dict = {}

    for md in per_microbatch_metric_dicts:
        if not md:
            continue
        for k, v in md.items():
            if isinstance(v, bool):
                passthrough.setdefault(k, v)
                continue
            if isinstance(v, (int, float)):
                numeric_totals[k] = numeric_totals.get(k, 0.0) + float(v)
                numeric_counts[k] = numeric_counts.get(k, 0) + 1
            else:
                passthrough.setdefault(k, v)

    # Paired keys need to be summed so the server-side combiner can do ``Σ sum / Σ tokens``.
    paired_keys = paired_metric_keys(numeric_totals)

    out: dict = {}
    for k, total in numeric_totals.items():
        if k in paired_keys or metric_is_summed(k):
            out[k] = total
        else:
            count = numeric_counts.get(k, 1)
            out[k] = total / count if count > 0 else total

    for k, v in passthrough.items():
        out.setdefault(k, v)
    return out


def get_reverse_idx(idx_map):
    """
    Build the inverse of an index mapping.

    Args:
        idx_map (Sequence[int]): Sequence where idx_map[i] = j.

    Returns:
        List[int]: Inverse mapping list such that output[j] = i for each i.
    """
    # A plain int list copy is sufficient (idx_map holds ints); deepcopy is overkill.
    reverse_idx_map = [0] * len(idx_map)

    for i, idx in enumerate(idx_map):
        reverse_idx_map[int(idx)] = i

    return reverse_idx_map


def restore_batch_order(batch, indices):
    """
    When load balancer changes the order of the batch, in some cases like compute_log_prob it's critical to restore the order when logprob/entropy have been computed and returned to the framework. in the case of update_actor it doesn't matter.

    If `indices` is None return the batch w/o modifications

    """
    if indices is None:
        return batch

    # indices = list(itertools.chain.from_iterable(indices))
    # print(f"{indices=}")
    revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)

    # verl only restores indices for compute_log_prob (and not update_actor)
    for key in batch.keys():
        if torch.is_tensor(batch[key]):
            # protect against lists of None's
            # print(key, batch[key])
            batch[key] = batch[key][revert_indices]

    return batch


def tensorize(val: Any):
    """Recursively convert single/lists/dicts/tuples of Python scalars / lists to tensors preserving the same nested structure if any."""
    # print(f"{val=}")
    if isinstance(val, dict):
        for k in val.keys():
            val[k] = tensorize(val[k])
    elif isinstance(val, list):
        if all(x is None for x in val):
            pass
        elif any(x is None for x in val):
            raise ValueError("got a mixed None and non-None values in the list")
        else:
            val = torch.tensor(val)
    elif val is None:
        pass
    else:
        # expand to support more complex tensors
        val = torch.tensor(val)
    return val


def detensorize(val: Any) -> Any:
    """Recursively convert single/lists/dicts/tuples of tensors to Python scalars / lists preserving the same nested structure if any."""
    if isinstance(val, dict):
        return {k: detensorize(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return type(val)(detensorize(v) for v in val)
    if isinstance(val, torch.Tensor):
        if val.numel() == 1:
            return val.detach().cpu().item()
        return val.detach().cpu().tolist()
    return val
