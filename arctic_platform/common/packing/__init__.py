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

"""Token-budget packing: group rows into model calls, pack them varlen, split them across sequence ranks.

Every training path that packs rows has to agree on where a row begins and ends, so there is one contract
here. Entry points are pure functions of their arguments -- no process group, no rank lookups, no config
objects -- which is what lets dispatch and a worker call the same code from opposite sides of the wire.

DSS dispatch and the zone worker import this package and keep no copy of their own. Nothing in
``run_pipeline`` calls it. The written contract is ``docs/packing.md``. ``arctic_platform.rl.processors.packing``
(``pack_sequences``) is a different layout: it page-aligns, rewrites ``position_ids``, and does not walk a
nested ``context``. ``arctic_platform.model.implementations.gpu.packing`` re-exports ``IGNORE_INDEX`` and
``cu_seqlens_from_position_ids`` from here so the model stack and this package share one definition.

The contract, in the order the pieces get used:

1. ``token_budget_groups(valid_lengths, max_tokens_per_mb)`` decides which rows share a model call, and
   ``split_groups_to_count`` raises a plan to a required number of calls. Both read only the rows' token counts,
   so every rank derives the same plan from the same shard without communicating.
   ``token_budget_microbatch_groups(batch, max_tokens_per_mb, min_groups)`` applies the pair to a whole batch,
   then ``costliest_first``.
   ``costliest_first`` reorders a plan's calls by estimated cost, so call ``k`` lines up across DP shards.
   ``plan_calls`` plans a whole request with prompt prefixes shared. Without sharing it is that plan, except that a
   row with no valid tokens never gets a call of its own: it rides in another call as ``empty_rows`` and packs
   nothing. With sharing it bills a shared group's unique tokens and copies the root into every call that holds a
   fragment of a split group. Every shard gets the same call count, padded with zero-loss repeats where a shard
   runs out of things to split.
2. ``pack_microbatch(data)`` turns that group's valid tokens into one ``[1, T, ...]`` model call plus a
   ``PackMetadata`` recording where each row lives. Padding is gone: ``T`` is the sum of the rows' real lengths.
3. ``pad_packed_microbatch(packed, metadata, multiple)`` right-pads ``T`` to a multiple, which a token-axis split
   needs in order to hand every shard the same width.
4. ``token_shard(packed, metadata, shard_count, shard_index)`` takes one shard's contiguous token window.
   Concatenating the shards in index order reproduces the packed call exactly, which is what lets attention
   rebuild the global varlen boundaries from gathered ``position_ids``.
5. ``window_row_pieces`` cuts one shard's window at the row boundaries, which is how a worker answers with row
   pieces; ``unpack_output`` is the whole-call inverse, mapping a complete ``[1, T, ...]`` call back to
   ``[B, S, ...]`` rows.

``shard_count == 1`` is the case where one shard owns the whole packed call. Sequence-parallel and plain
data-parallel training share this code.

Invariants: rows are left-aligned; ``labels`` pad with ``IGNORE_INDEX`` and ``temperature`` pads with ``1.0``;
``attention_mask`` is dropped on pack; ``cu_seqlens`` live on ``PackMetadata``, not in the packed dict; a
window has one segment per packed row, empty when the shard misses that row, with tail padding folded into
the last segment.
"""

from .groups import MicrobatchSplit
from .groups import batch_input_ids
from .groups import batch_num_rows
from .groups import batch_position_ids
from .groups import batch_seqlen
from .groups import batch_tensor
from .groups import costliest_first
from .groups import select_rows
from .groups import shard_valid_lengths
from .groups import singleton_microbatch_groups
from .groups import split_groups_to_count
from .groups import split_microbatches
from .groups import token_budget_groups
from .groups import token_budget_microbatch_groups
from .groups import token_validity_mask
from .layout import LOSS_WEIGHT_KEYS
from .layout import PackedLayout
from .layout import active_layout_requires_token_level_importance_sampling
from .layout import active_layout_requires_token_mean
from .layout import is_loss_weight_key
from .layout import pack_with_layout
from .layout import prefix_sharing_alignment
from .layout import require_identical_prefixes
from .layout import require_no_packed_per_sequence_reduction
from .layout import require_no_prefix_sharing
from .layout import require_prefix_continuation
from .layout import require_router_replay_decision
from .layout import shared_prefix_length
from .layout import skip_share_if_router_disagree
from .layout import unshared_groups
from .layout import using_layout
from .media import MediaBatchError
from .media import MediaStraddleError
from .media import check_media
from .media import media_token_spans
from .media import select_media_rows
from .media import split_media
from .media import window_media
from .media_bytes import MEDIA_BYTES_KEYS
from .media_bytes import MediaPreprocessor
from .media_bytes import MediaProcessing
from .media_bytes import media_bytes_present
from .media_spec import IMAGE_MEDIA
from .media_spec import QWEN_VL_MEDIA_SPEC
from .media_spec import VIDEO_MEDIA
from .media_spec import MediaKind
from .media_spec import MediaSpec
from .media_spec import media_spec_for
from .media_spec import merged_item_tokens
from .media_spec import register_media_spec
from .media_spec import registered_media_keys
from .media_spec import registered_media_kinds
from .mrope import IMAGE_TOKEN_TYPE
from .mrope import MROPE_CHANNELS
from .mrope import TEXT_TOKEN_TYPE
from .mrope import VIDEO_TOKEN_TYPE
from .mrope import mrope_position_ids
from .mrope import vision_position_ids
from .pack import IGNORE_INDEX
from .pack import ROW_BROADCAST_KEYS
from .pack import PackMetadata
from .pack import pack_microbatch
from .pack import packed_token_index
from .pack import pad_packed_microbatch
from .pack import sequence_pad_value
from .pack import unpack_output
from .plan import CallGroup
from .plan import PlannedCall
from .plan import plan_calls
from .plan import plan_shard_calls
from .plan import schedule_calls
from .plan import shared_lengths
from .walk import DROP
from .walk import map_batch_values
from .windows import cu_seqlens_from_position_ids
from .windows import row_position_ids
from .windows import token_shard
from .windows import token_window
from .windows import window_cu_seqlens
from .windows import window_row_pieces

__all__ = [
    "CallGroup",
    "DROP",
    "IGNORE_INDEX",
    "LOSS_WEIGHT_KEYS",
    "MicrobatchSplit",
    "PackMetadata",
    "PackedLayout",
    "PlannedCall",
    "IMAGE_MEDIA",
    "IMAGE_TOKEN_TYPE",
    "MEDIA_BYTES_KEYS",
    "MediaBatchError",
    "MediaKind",
    "MediaPreprocessor",
    "MediaProcessing",
    "MediaStraddleError",
    "MediaSpec",
    "MROPE_CHANNELS",
    "QWEN_VL_MEDIA_SPEC",
    "ROW_BROADCAST_KEYS",
    "active_layout_requires_token_level_importance_sampling",
    "active_layout_requires_token_mean",
    "batch_input_ids",
    "batch_num_rows",
    "batch_position_ids",
    "batch_seqlen",
    "batch_tensor",
    "check_media",
    "costliest_first",
    "cu_seqlens_from_position_ids",
    "is_loss_weight_key",
    "map_batch_values",
    "media_spec_for",
    "media_bytes_present",
    "media_token_spans",
    "merged_item_tokens",
    "mrope_position_ids",
    "pack_microbatch",
    "pack_with_layout",
    "packed_token_index",
    "pad_packed_microbatch",
    "plan_calls",
    "plan_shard_calls",
    "prefix_sharing_alignment",
    "require_identical_prefixes",
    "require_no_packed_per_sequence_reduction",
    "require_no_prefix_sharing",
    "require_prefix_continuation",
    "require_router_replay_decision",
    "schedule_calls",
    "select_rows",
    "register_media_spec",
    "registered_media_keys",
    "registered_media_kinds",
    "row_position_ids",
    "select_media_rows",
    "shard_valid_lengths",
    "shared_lengths",
    "split_groups_to_count",
    "split_media",
    "sequence_pad_value",
    "shared_prefix_length",
    "singleton_microbatch_groups",
    "skip_share_if_router_disagree",
    "split_microbatches",
    "TEXT_TOKEN_TYPE",
    "token_budget_groups",
    "token_budget_microbatch_groups",
    "token_shard",
    "token_validity_mask",
    "token_window",
    "unpack_output",
    "unshared_groups",
    "using_layout",
    "VIDEO_MEDIA",
    "VIDEO_TOKEN_TYPE",
    "vision_position_ids",
    "window_cu_seqlens",
    "window_media",
    "window_row_pieces",
]
