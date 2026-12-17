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

"""Request validation and row sharding for training-side router replay."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any
from typing import Dict
from typing import List

from arctic_platform.common import packing


class RouterReplayValidationError(RuntimeError):
    """A replay request or receive result was rejected before model execution."""

    def __init__(self, stage: str, reason: str, diagnostics: Dict[str, Any]) -> None:
        self.stage = stage
        self.reason = reason
        self.diagnostics = diagnostics
        super().__init__(stage, reason, diagnostics)

    def __str__(self) -> str:
        return f"router replay {self.stage}: {self.reason}"


def _raise_router_replay_validation(*, stage: str, reason: str, diagnostics: Dict[str, Any]) -> None:
    raise RouterReplayValidationError(stage=stage, reason=reason, diagnostics=diagnostics)


def router_replay_row_geometry(batch: dict) -> tuple[int | None, int | None, List[int] | None]:
    """Return row count, padded width, and valid-token counts for a request."""
    import torch

    context = batch.get("context") if isinstance(batch.get("context"), dict) else {}
    input_ids = batch.get("input_ids")
    if not torch.is_tensor(input_ids):
        input_ids = context.get("input_ids")
    attention_mask = batch.get("attention_mask")
    if not torch.is_tensor(attention_mask):
        attention_mask = context.get("attention_mask")

    row_count = int(input_ids.shape[0]) if torch.is_tensor(input_ids) and input_ids.ndim >= 2 else None
    padded_seq_len = int(input_ids.shape[1]) if torch.is_tensor(input_ids) and input_ids.ndim >= 2 else None
    if torch.is_tensor(attention_mask) and attention_mask.ndim == 2:
        row_count = int(attention_mask.shape[0])
        padded_seq_len = int(attention_mask.shape[1])
        valid_tokens = [int(value) for value in torch.count_nonzero(attention_mask, dim=1).cpu().tolist()]
    elif row_count is not None and padded_seq_len is not None:
        valid_tokens = [padded_seq_len] * row_count
    else:
        valid_tokens = None
    return row_count, padded_seq_len, valid_tokens


def validate_router_replay_request(
    batch: dict,
    *,
    identity_version: int | None,
) -> bool:
    """Validate replay IDs and per-row metadata before dispatch."""
    sample_ids = batch.get("rr_sample_ids")
    replay_meta = batch.get("rr_replay_meta")
    if sample_ids is None:
        if replay_meta is not None:
            _raise_router_replay_validation(
                stage="prepare",
                reason="metadata_without_ids",
                diagnostics={"rr_replay_meta_count": len(replay_meta) if isinstance(replay_meta, list) else None},
            )
        return False
    if isinstance(sample_ids, (str, bytes)) or not isinstance(sample_ids, (list, tuple)):
        _raise_router_replay_validation(
            stage="prepare",
            reason="invalid_ids_type",
            diagnostics={"rr_sample_ids_type": type(sample_ids).__name__},
        )
    sample_ids = [str(sample_id) for sample_id in sample_ids]
    exact_flags = [sample_id.startswith("rr1:") for sample_id in sample_ids]
    if any(exact_flags) and not all(exact_flags):
        _raise_router_replay_validation(
            stage="prepare",
            reason="mixed_identity_versions",
            diagnostics={"rows": len(sample_ids)},
        )
    exact_identity = bool(sample_ids) and all(exact_flags)
    if exact_identity and identity_version != 1:
        _raise_router_replay_validation(
            stage="prepare",
            reason="identity_version",
            diagnostics={"identity_version": identity_version, "rows": len(sample_ids)},
        )
    if exact_identity and len(set(sample_ids)) != len(sample_ids):
        duplicate_ids = sorted(sample_id for sample_id in set(sample_ids) if sample_ids.count(sample_id) > 1)
        _raise_router_replay_validation(
            stage="prepare",
            reason="duplicate_ids",
            diagnostics={
                "duplicate_count": len(duplicate_ids),
                "duplicate_ids": duplicate_ids[:16],
                "rows": len(sample_ids),
            },
        )
    if replay_meta is None:
        if exact_identity:
            _raise_router_replay_validation(
                stage="prepare",
                reason="metadata_missing",
                diagnostics={"rows": len(sample_ids)},
            )
        return True
    if not isinstance(replay_meta, (list, tuple)):
        _raise_router_replay_validation(
            stage="prepare",
            reason="invalid_metadata_type",
            diagnostics={"rr_replay_meta_type": type(replay_meta).__name__},
        )
    replay_meta = list(replay_meta)
    row_count, padded_seq_len, valid_tokens = router_replay_row_geometry(batch)
    counts = {
        "rr_sample_ids": len(sample_ids),
        "rr_replay_meta": len(replay_meta),
        "rows": row_count,
        "padded_seq_len": padded_seq_len,
    }
    if len(replay_meta) != len(sample_ids):
        _raise_router_replay_validation(
            stage="prepare",
            reason="metadata_count",
            diagnostics=counts,
        )
    if row_count is None or valid_tokens is None:
        _raise_router_replay_validation(
            stage="prepare",
            reason="row_count_unavailable",
            diagnostics=counts,
        )
    if len(sample_ids) != row_count:
        _raise_router_replay_validation(
            stage="prepare",
            reason="row_count",
            diagnostics=counts,
        )

    required_text = ("replay_id", "trajectory_id", "request_id", "replica")
    required_int = ("prompt_len", "generation_len", "capture_len")
    for row, (sample_id, meta) in enumerate(zip(sample_ids, replay_meta, strict=True)):
        row_diag = {
            "row": row,
            "replay_id": sample_id,
            "valid_tokens": valid_tokens[row],
            "padded_seq_len": padded_seq_len,
        }
        if not isinstance(meta, dict):
            _raise_router_replay_validation(
                stage="prepare",
                reason="metadata_row_type",
                diagnostics={**row_diag, "metadata_type": type(meta).__name__},
            )
        if meta.get("replay_id") != sample_id:
            _raise_router_replay_validation(
                stage="prepare",
                reason="replay_id_mismatch",
                diagnostics={**row_diag, "metadata_replay_id": meta.get("replay_id")},
            )
        missing_text = [key for key in required_text if not isinstance(meta.get(key), str) or not meta.get(key)]
        if missing_text:
            _raise_router_replay_validation(
                stage="prepare",
                reason="metadata_text_fields",
                diagnostics={**row_diag, "invalid_fields": missing_text},
            )
        invalid_int = [
            key
            for key in required_int
            if (
                isinstance(meta.get(key), bool)
                or not isinstance(meta.get(key), int)
                or meta.get(key) < (1 if key == "capture_len" else 0)
            )
        ]
        if invalid_int:
            _raise_router_replay_validation(
                stage="prepare",
                reason="metadata_numeric_fields",
                diagnostics={**row_diag, "invalid_fields": invalid_int},
            )
        prompt_len = int(meta["prompt_len"])
        generation_len = int(meta["generation_len"])
        capture_len = int(meta["capture_len"])
        expected_capture_len = prompt_len + generation_len - 1
        expected_row_capture_len = valid_tokens[row] - 1
        if capture_len != expected_capture_len or capture_len != expected_row_capture_len:
            _raise_router_replay_validation(
                stage="prepare",
                reason="tito_mismatch",
                diagnostics={
                    **row_diag,
                    "trajectory_id": meta["trajectory_id"],
                    "prompt_len": prompt_len,
                    "generation_len": generation_len,
                    "capture_len": capture_len,
                    "expected_capture_len": expected_capture_len,
                    "expected_row_capture_len": expected_row_capture_len,
                },
            )
    return True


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


def validate_router_replay_receive_results(
    results: List[Any],
    shards: List[dict],
    *,
    observe_capture_delta: Callable[[float], None] | None = None,
) -> None:
    """Validate worker results and optionally observe each capture once."""
    failures: List[Dict[str, Any]] = []
    observed_replay_ids: set[str] = set()
    receiver_errors: List[Dict[str, Any]] = []
    expected_router_shape: tuple[int, int] | None = None
    if len(results) != len(shards):
        receiver_errors.append(
            {
                "reason": "result_count",
                "result_count": len(results),
                "shard_count": len(shards),
            }
        )
    for rank, (result, shard) in enumerate(zip(results, shards)):
        if isinstance(result, BaseException):
            receiver_errors.append(
                {
                    "rank": rank,
                    "error_type": type(result).__name__,
                    "error": str(result),
                }
            )
            continue
        if not isinstance(result, dict):
            receiver_errors.append(
                {
                    "rank": rank,
                    "reason": "result_type",
                    "result_type": type(result).__name__,
                }
            )
            continue
        validations = result.get("validations")
        expected_ids = list(shard.get("rr_sample_ids") or [])
        if "rr_replay_meta" in shard:
            if not isinstance(validations, list):
                receiver_errors.append(
                    {
                        "rank": rank,
                        "reason": "validations_type",
                        "validations_type": type(validations).__name__,
                        "expected_rows": len(expected_ids),
                    }
                )
                continue
            validation_ids = [
                str(validation.get("replay_id")) for validation in validations if isinstance(validation, dict)
            ]
            if validation_ids != expected_ids:
                receiver_errors.append(
                    {
                        "rank": rank,
                        "reason": "validation_ids",
                        "expected_ids": expected_ids[:16],
                        "actual_ids": validation_ids[:16],
                        "expected_rows": len(expected_ids),
                        "actual_rows": len(validation_ids),
                    }
                )
                continue
        for validation in validations or []:
            if not isinstance(validation, dict):
                receiver_errors.append(
                    {
                        "rank": rank,
                        "reason": "validation_row_type",
                        "validation_type": type(validation).__name__,
                    }
                )
                continue
            replay_id = str(validation.get("replay_id"))
            if validation.get("fresh"):
                # Dropped by a best-effort exchange: routed by the trainer's gate, so there is no capture
                # to measure or shape-check.
                continue
            if replay_id not in observed_replay_ids:
                if observe_capture_delta is not None:
                    observe_capture_delta(float(validation.get("capture_delta_tokens", 0)))
                observed_replay_ids.add(replay_id)
            if not validation.get("valid", False):
                failures.append(validation)
                continue

            shape = validation.get("shape")
            if (
                not isinstance(shape, (list, tuple))
                or len(shape) != 3
                or any(
                    isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0
                    for dimension in shape
                )
            ):
                failures.append(
                    {
                        **validation,
                        "valid": False,
                        "reason": "capture_shape",
                    }
                )
                continue

            capture_len = validation.get("capture_len")
            if isinstance(capture_len, bool) or not isinstance(capture_len, int) or capture_len != shape[0]:
                failures.append(
                    {
                        **validation,
                        "valid": False,
                        "reason": "capture_len",
                        "shape_capture_len": shape[0],
                    }
                )
                continue

            router_shape = (shape[1], shape[2])
            if expected_router_shape is None:
                expected_router_shape = router_shape
            elif router_shape != expected_router_shape:
                failures.append(
                    {
                        **validation,
                        "valid": False,
                        "reason": "router_shape",
                        "expected_layers": expected_router_shape[0],
                        "expected_top_k": expected_router_shape[1],
                        "actual_layers": router_shape[0],
                        "actual_top_k": router_shape[1],
                    }
                )
    if receiver_errors:
        _raise_router_replay_validation(
            stage="receive",
            reason="receiver_error",
            diagnostics={
                "model_execution_started": False,
                "receiver_errors": receiver_errors[:16],
                "receiver_error_count": len(receiver_errors),
            },
        )
    if failures:
        reasons = sorted({str(failure.get("reason", "unknown")) for failure in failures})
        _raise_router_replay_validation(
            stage="receive",
            reason="+".join(reasons),
            diagnostics={
                "model_execution_started": False,
                "invalid_rows": failures[:16],
                "invalid_row_count": len(failures),
            },
        )


def enable_fresh_replay_routing(model) -> None:
    """Switch every MoE router to best-effort replay, or reject a model whose routers cannot route a fresh row.

    Best-effort replay marks rows with no capture as ``ROUTER_REPLAY_FRESH`` inside ``routed_experts``; a
    router that ignores ``routed_experts`` (``NemotronHRouter``) or gathers it unconditionally would silently
    drop or crash on those rows, so the job fails at init instead. Strict jobs never call this, so their
    routers keep the gather-only replay path.

    Fresh tokens pick experts by ``topk``, so a whole-block checkpoint recompute could pick different ones
    (``CheckpointError``) unless the self-replay wrapper (``ac_config.router_replay_recompute``) hands it the
    forward's choice; a checkpointed router without the wrapper is rejected too. Selective checkpointing
    never reruns the router, so it needs nothing.
    """
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

    routers = [router for module in model.modules() if (router := getattr(module, "router", None)) is not None]
    unsupported = sorted(
        {
            type(router).__name__
            for router in routers
            if not callable(getattr(router, "enable_fresh_replay_routing", None))
        }
    )
    if not routers:
        raise ValueError(
            "training_config.router_replay.mode='best_effort' requires a model with MoE routers that consume "
            "replayed routing; this model has none. Use router_replay.mode='strict'."
        )
    if unsupported:
        raise ValueError(
            "training_config.router_replay.mode='best_effort' requires MoE routers that route tokens "
            f"without replayed routing by their own gate; unsupported router(s): {unsupported}, or the installed "
            "Arctic Platform predates best-effort replay. Deploy a newer Arctic Platform or use "
            "router_replay.mode='strict'."
        )
    unreplayed = sorted(
        {
            type(router).__name__
            for wrapper in model.modules()
            if isinstance(wrapper, CheckpointWrapper)
            for module in wrapper.modules()
            # Only install_self_router_replay sets the marker, so an unwrapped router has no such attribute.
            if (router := getattr(module, "router", None)) is not None
            and not getattr(router, "_self_replay_wrapped", False)
        }
    )
    if unreplayed:
        raise ValueError(
            "training_config.router_replay.mode='best_effort' with whole-block activation checkpointing requires "
            "ac_config.router_replay_recompute=True, so fresh tokens keep their experts across the recompute; "
            f"checkpointed router(s) without it: {unreplayed}. Enable router_replay_recompute or use "
            "router_replay.mode='strict'."
        )
    for router in routers:
        router.enable_fresh_replay_routing()


def router_replay_capture_validation(
    *,
    sample_id: str,
    row: int,
    rank: int,
    metadata: Any,
    cache_metadata: Any,
    capture_slices: dict,
    dropped: bool,
) -> dict:
    """Describe one received capture, using the full length when only a slice was received."""
    shape = cache_metadata.get("shape") if isinstance(cache_metadata, dict) else None
    if shape is not None and sample_id in capture_slices:
        shape = [capture_slices[sample_id][1], *shape[1:]]
    valid_shape = (
        isinstance(shape, (list, tuple))
        and len(shape) == 3
        and all(
            not isinstance(dimension, bool) and isinstance(dimension, int) and dimension > 0 for dimension in shape
        )
    )
    capture_len = shape[0] if valid_shape else None
    expected_capture_len = (
        int(metadata["capture_len"])
        if isinstance(metadata, dict) and isinstance(metadata.get("capture_len"), int)
        else None
    )
    fresh = cache_metadata is None and dropped
    if cache_metadata is None:
        reason = "cache_missing"
    elif not valid_shape:
        reason = "capture_shape"
    elif expected_capture_len is None:
        reason = "metadata_capture_len"
    elif capture_len != expected_capture_len:
        reason = "capture_len"
    else:
        reason = None
    validation = {
        "valid": reason is None or fresh,
        "reason": reason,
        "rank": rank,
        "row": row,
        "replay_id": sample_id,
        "trajectory_id": metadata.get("trajectory_id") if isinstance(metadata, dict) else None,
        "capture_len": capture_len,
        "expected_capture_len": expected_capture_len,
        "capture_delta_tokens": (
            capture_len - expected_capture_len if capture_len is not None and expected_capture_len is not None else 0
        ),
        "shape": shape,
        "layers": shape[1] if valid_shape else None,
        "top_k": shape[2] if valid_shape else None,
    }
    if fresh:
        validation["fresh"] = True
    return validation


def require_best_effort_router_replay_group(group_cls) -> None:
    """Reject receiver implementations that cannot exchange best-effort captures."""
    if "allow_missing" not in inspect.signature(group_cls.recv).parameters:
        raise RuntimeError(
            "training_config.router_replay.mode='best_effort' requires an Arctic Platform inference runtime whose "
            "RouterReplayGroup.recv accepts allow_missing; the installed one predates it. "
            "Deploy the newer Arctic Platform first, or use router_replay.mode='strict'."
        )


class TrainingRouterReplayReceiver:
    """Receive and consume the captures for one training worker."""

    def __init__(self) -> None:
        self.dropped_sample_ids: frozenset[str] = frozenset()

    def receive(
        self,
        group: Any,
        cache: Any,
        sample_ids: List[str],
        *,
        rank: int,
        best_effort: bool,
        discard: bool = True,
        replay_meta: List[dict] | None = None,
        token_ranges: List[Any] | None = None,
    ) -> dict:
        if group is None or cache is None:
            raise RuntimeError("router-replay receiver is not initialized")
        recv_kwargs = {}
        accepts_ranges = "token_ranges" in inspect.signature(group.recv).parameters
        if token_ranges is not None and accepts_ranges:
            recv_kwargs["token_ranges"] = dict(zip(sample_ids, map(tuple, token_ranges), strict=True))
        if best_effort:
            recv_kwargs["allow_missing"] = True
        result = group.recv(cache, needed_sample_ids=sample_ids, discard=discard, **recv_kwargs)
        self.dropped_sample_ids = frozenset(result["dropped_sample_ids"]) if best_effort else frozenset()
        slices = result.get("capture_slices", {})
        validations = []
        if replay_meta:
            for row, sample_id in enumerate(sample_ids):
                metadata = replay_meta[row] if row < len(replay_meta) else {}
                validations.append(
                    router_replay_capture_validation(
                        sample_id=sample_id,
                        row=row,
                        rank=rank,
                        metadata=metadata,
                        cache_metadata=cache.peek(sample_id),
                        capture_slices=slices,
                        dropped=sample_id in self.dropped_sample_ids,
                    )
                )
        result["validations"] = validations
        result["rx_stats"] = cache.stats()
        return result

    def consume(self, batch: dict, cache: Any) -> None:
        sample_ids = batch.pop("rr_sample_ids", None)
        batch.pop("rr_replay_meta", None)
        batch.pop("rr_discard", None)
        batch.pop("rr_token_ranges", None)
        if not sample_ids:
            return
        if cache is None:
            raise RuntimeError("router-replay RX cache is not initialized")
        dropped, self.dropped_sample_ids = self.dropped_sample_ids, frozenset()
        batch["routed_experts_list"] = [
            None if sample_id in dropped else cache.pop(sample_id) for sample_id in sample_ids
        ]
