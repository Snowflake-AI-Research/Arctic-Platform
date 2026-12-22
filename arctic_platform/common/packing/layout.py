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

"""Prefix-continuation packed layout: shared roots first, then per-row continuations.

Pack/unpack gathers from one source row per packed token so a shared position is not
last-write-wins and is not gradient-counted once per row. ``layout.cu_seqlens`` are
attention segments, not loss rows: a per-sequence loss reduces by row through ``segment_row`` and
``row_values_by_segment``.

Lifetime: :func:`using_layout` is the only way to activate a layout. It must wrap forward,
loss, and backward of one model call. Entering with a sharing layout validates every
sequence mixer (:func:`require_prefix_continuation`) and the router-replay decision for
MoE models, and raises before anything runs. A ``transformers`` model with Arctic-Platform attention must
also be registered with :func:`register_prefix_sharing_model` once it is verified end to end. Calling it per model call is the caller's
job.

Hold the context through backward. Activation checkpointing re-runs forward inside
backward and that recompute reads the same stash. If the context has exited by then,
non-reentrant checkpointing (``use_reentrant=False``) raises ``CheckpointError``, but
reentrant checkpointing (``use_reentrant=True``, which ``transformers<5``
``gradient_checkpointing_enable()`` picks by default) recomputes without the prefix gather
and returns finite, wrong gradients. :meth:`PackedLayout.unpack` hooks backward and raises
if its layout's context is gone, which catches that case only when the loss flows through
``unpack``. Prefer ``use_reentrant=False``.

One thread per process. Contexts nest, but only on the thread that entered the outermost
one; another thread entering while any context is active raises. The active-layout stack
and the Hugging Face registry override are process globals. Reads are not thread-checked:
autograd runs backward, and checkpoint recompute, on its own device threads. So no other
thread may run a model forward while a context is active: code with no module to read
(``cu_seqlens_from_position_ids``) would hand it the active call's segments.

An unshared layout refuses nothing that runs packed today (padded calls, SP shards, SDPA, caches)
except a ``torch.compile``'d model (:func:`require_uncompiled`), and it only supplies the segments it knows
where the call is exactly the layout's tokens: ``cu_seqlens_from_position_ids`` returns them for the layout's
own positions, Arctic-Platform SDPA (:func:`dense_causal_attention`) attends within each segment instead of
across the whole packed call, and the SP=1 GatedDeltaNet adapter resets its state at each segment. Other calls
behave as they do with no layout.

Every model that runs while a sharing context is active needs its own :func:`using_layout` (an
unshared layout is fine), and it must read its boundaries from that stash. Arctic-Platform models that
derive them with ``get_cu_seqlens_from_position_ids`` (Qwen3-MoE, GLM-4-MoE, MiniMax-M2, NemotronH, AFMoE)
do not, so they cannot run inside another call's sharing context: run such calls one after the other.
Arctic-Platform attention (flash or SDPA), the GatedDeltaNet adapters,
and Hugging Face attention that dispatches through ``transformers``' registry (every
implementation but eager) raise with no stash then, because ``cu_seqlens_from_position_ids``
would hand them the sharing call's segments. With nested contexts the loss and position-id guards
fire if any layout in the stack shares, and ``cu_seqlens_from_position_ids`` raises when a sharing
stack holds more than one layout, since it cannot tell which call it is serving.

Attention reads the layout stashed on its own module. Arctic-Platform ``FlashAttention``
gathers K/V itself. Hugging Face flash attention gets the gather from a wrapper that
``using_layout`` puts on ``transformers``' attention registry for the duration of the
context only; the wrapper passes modules with an unshared stash through and refuses
already-gathered K/V and attention dropout, which would draw one mask for a shared root.

Only flash-attn 2 (>= 2.1, the ``flash_attn`` package), FA3 (the ``flash_attn_3`` package)
and FA4 (the ``flash-attn-4`` package, not the copy flash_attn 2.8 bundles, which has no
varlen backward) are accepted. A sharing layout refuses
other ``FlashAttention`` versions and Hugging Face implementations other than
``flash_attention_2`` / ``_3`` / ``_4``, and needs the kernel each mixer calls installed.

Mixers are found by class name and by a direct ``Conv1d`` child. A GatedDeltaNet continues a
shared prefix when its module carries a :data:`PREFIX_CONTINUATION_ATTR` check (the adapter in
``gpu/sp/gated_delta_net.py``, or the custom Qwen3.5-MoE layer): each continuation's conv window
starts with its root's last inputs and its recurrent state starts from the root's final state,
which needs FLA's chunk rule, causal-conv1d's ``seq_idx``, and roots of whole 64-token chunks. Any
other mixer that is not one of the flash attentions above (Mamba / SSM, unadapted GatedDeltaNet,
short convolutions) refuses a sharing layout, because it would restart its state at each
continuation instead of carrying the root's.

Under sequence parallelism the layout describes the whole packed call, identical on every rank,
and mixers apply it after their all-to-all, when they hold every token: DeepSpeed's
``UlyssesSPAttentionHF`` gets the prefix gather by having its inner attention swapped for the
context (its subclasses are refused), and the GatedDeltaNet adapters read it after the head
exchange. Not supported under a sharing layout: padded calls
(``pad_packed_microbatch``), which fail the packed-token-count checks in
``cu_seqlens_from_position_ids`` and :func:`prefix_varlen_args`. Under SP, a backbone that rebuilds
global boundaries passes its own stash to ``cu_seqlens_from_position_ids``, so another model's
context is never read for them. Hugging Face attention under an unshared layout reads its own
``position_ids`` and is not checked.

MoE policy (documentation only; nothing here adjusts token counts): a shared root token goes
through the router and experts once per call, so ``tokens_per_expert``, expert-bias updates,
and load-balance / aux statistics count it once, not once per row. Expert and router weight
gradients still match an unshared run (the root receives the sum of every row's gradient),
but any term that depends on token counts does not; share-on vs share-off is not an
all-parameter match when such terms are active. With router replay, groups whose replayed
ids disagree on the prefix are not shared.
"""

from __future__ import annotations

import functools
import inspect
import math
import re
import sys
import threading
from contextlib import ExitStack
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from functools import cached_property
from typing import Any
from typing import Callable
from typing import Dict
from typing import Iterator
from typing import Sequence
from typing import TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor

from arctic_platform.common.loss_frame import LOSS_FRAMES
from arctic_platform.common.loss_frame import TOKEN_ALIGNED

from .errors import MediaBatchError
from .media_spec import registered_media_keys
from .pack import IGNORE_INDEX
from .pack import ROW_BROADCAST_KEYS
from .walk import DROP
from .walk import map_batch_values

LAYOUT_ATTR = "_arctic_packed_layout"
# Per-token loss masks in the predict-next frame; nonzero marks a logit position the loss reads. ECHO's
# ``sft_mask`` / ``echo_observation_mask`` sit outside ``loss_mask`` but still weight a loss term. Any other
# ``[B, S]`` key ending in ``_mask`` (except ``attention_mask``) counts too (:func:`is_loss_weight_key`).
LOSS_WEIGHT_KEYS = frozenset(
    {
        "loss_mask",
        "response_mask",
        "sft_mask",
        "echo_observation_mask",
        "nll_mask",
        "kd_mask",
        "logprob_weights_shifted",
    }
)
_HF_PREFIX_MARK = "_arctic_prefix_attention"
# Instance attribute: ``check(layout) -> reason | None``. A mixer that continues prefixes itself (the GatedDeltaNet
# adapter) sets it on each module it installs on; a class attribute does not count.
PREFIX_CONTINUATION_ATTR = "_arctic_prefix_continuation"
# Instance attribute: ``(chunk, min_shared)``, the multiple a shared root's length must be and its least length, on a
# mixer that continues only from whole chunks (GatedDeltaNet). A planner reads it through prefix_sharing_alignment.
PREFIX_ALIGNMENT_ATTR = "_arctic_prefix_alignment"
_MISSING = object()
_ModuleType = TypeVar("_ModuleType", bound=type)


def is_loss_weight_key(key: str) -> bool:
    return key in LOSS_WEIGHT_KEYS or (key.endswith("_mask") and key != "attention_mask")


def shared_prefix_length(first_weighted: int, chunk: int | None = None) -> int:
    """Share unweighted predict-next positions, optionally rounded down to a multiple of ``chunk``.

    ``chunk`` is GatedDeltaNet's chunk size: its shared roots must be a multiple of it.
    """
    if first_weighted < 0:
        raise ValueError(f"first_weighted must be >= 0, got {first_weighted}")
    if chunk is None:
        return first_weighted
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    return (first_weighted // chunk) * chunk


_SEGMENTS_FROM_POSITIONS = (
    "it infers segments from position_ids == 0, which splits a continuation from its root; "
    "read the active PackedLayout instead"
)


def require_no_prefix_sharing(what: str, because: str = _SEGMENTS_FROM_POSITIONS) -> None:
    """Raise while a sharing layout is active: ``what`` cannot run under prefix sharing, for ``because``.

    The one refusal for every sharing-unsupported path: a loss mode other than token-mean, a per-sequence reduction
    over the caller's ``cu_seqlens`` (those segments are attention segments under a layout, not loss rows), and a
    helper that infers segments from ``position_ids``.
    """
    if prefix_sharing_active():
        raise ValueError(f"prefix sharing does not support {what}: {because}")


def _valid_prefix(values: Tensor, attention_mask: Tensor, row: int, n: int) -> Tensor:
    cols = attention_mask[row].bool().nonzero(as_tuple=False).flatten()
    if n > int(cols.numel()):
        raise ValueError(f"shared length {n} exceeds row {row}'s {int(cols.numel())} valid tokens")
    return values[row].index_select(0, cols[:n].to(device=values.device))


def require_identical_prefixes(
    input_ids: Tensor,
    groups: Sequence[Sequence[int]],
    shared: Sequence[int],
    attention_mask: Tensor,
    position_ids: Tensor | None = None,
) -> None:
    """``shared[i]`` is a count of valid tokens, not raw columns.

    With ``position_ids`` the shared tokens must also sit at the same positions in every row: the
    root is gathered from one row, so every row's continuation attends to that row's RoPE.
    """
    for rows, n in zip(groups, shared):
        if n <= 0 or len(rows) < 2:
            continue
        first = _valid_prefix(input_ids, attention_mask, rows[0], n)
        for row in rows[1:]:
            if not torch.equal(_valid_prefix(input_ids, attention_mask, row, n), first):
                raise ValueError(f"prompt group {list(rows)} is not token-identical on the first {n} valid tokens")
        if position_ids is None:
            continue
        first = _valid_prefix(position_ids, attention_mask, rows[0], n)
        for row in rows[1:]:
            if not torch.equal(_valid_prefix(position_ids, attention_mask, row, n), first):
                raise ValueError(
                    f"prompt group {list(rows)} has different position_ids on the first {n} valid tokens; "
                    f"the shared root would give row {row} the positions of row {rows[0]}"
                )


def skip_share_if_router_disagree(
    groups: Sequence[Sequence[int]],
    shared: Sequence[int],
    routed_experts: Tensor,
    attention_mask: Tensor,
) -> list[int]:
    """Zero the shared length of any group whose router-replay ids disagree on the valid prefix."""
    out = list(shared)
    for i, (rows, n) in enumerate(zip(groups, shared)):
        if n <= 0 or len(rows) < 2:
            continue
        first = _valid_prefix(routed_experts, attention_mask, rows[0], n)
        if any(not torch.equal(_valid_prefix(routed_experts, attention_mask, row, n), first) for row in rows[1:]):
            out[i] = 0
    return out


@dataclass(frozen=True, eq=False)
class PackedLayout:
    """One packed model call. Segments ``[0, num_roots)`` are roots; later segments continue a parent.

    Construct with :meth:`build`; activate with :func:`using_layout`. Do not infer these
    boundaries from ``position_ids == 0``. All index tensors are built on CPU; move them
    with :meth:`to`. Padded calls cannot use a sharing layout; under sequence parallelism the layout
    describes the whole call (see the module docstring).

    Attributes:
        cu_seqlens: Int32 ``[num_segments + 1]`` exclusive prefix sums of packed query tokens.
            Attention segments, not loss rows. ``cu_seqlens[s]:cu_seqlens[s+1]`` is segment ``s``.
        parent: Int64 ``[num_segments]``. ``parent[s] == -1`` for a root; otherwise the root
            segment index this continuation attends into.
        num_roots: Count of root segments. They occupy ``[0, num_roots)`` in segment order.
        position_ids: Int64 ``[T]`` client RoPE positions for packed tokens (not regenerated
            ``arange``). ``T`` is ``cu_seqlens[-1]``.
        row_index: Int64 ``[B, S]``. Packed token index for each client cell, or ``-1`` if the
            cell is padding. Shared-prefix cells on every row of a group point at the root.
        src_row: Int64 ``[T]``. Client batch row gathered for each packed token (one source
            row per token; the first row of a shared group for the root).
        src_col: Int64 ``[T]``. Client column gathered for each packed token (valid-token
            columns, so left padding is skipped).
        logical_row: Int64 ``[T]``. Client row that owns this packed token; a per-row ``[B]`` value
            (``ROW_BROADCAST_KEYS``) is written on its tokens through it. :meth:`build` sets it equal to
            ``src_row``: every root is gathered from, and attributed to, its group's first row.
        router_replay: ``True`` if :meth:`build` checked router-replay ids, ``False`` if the
            caller declared there is no replay in this job, ``None`` if neither was stated.
            :func:`using_layout` refuses a sharing layout with ``None`` on an MoE model, and
            :func:`pack_with_layout` checks it against the batch's ``routed_experts``.
        segment_row: Int64 ``[num_segments]``. Client row each segment is gathered from; a shared root is
            gathered from, and attributed to, its group's first row. A loss that reduces per sequence reads the
            segments, so per-row ``[B]`` vectors reach it through :meth:`row_values_by_segment`.
        origin: Identity shared by a layout and its :meth:`to` copies, so backward can tell
            whether this layout's context is still active.
    """

    cu_seqlens: Tensor
    parent: Tensor
    num_roots: int
    position_ids: Tensor
    row_index: Tensor
    src_row: Tensor
    src_col: Tensor
    logical_row: Tensor
    segment_row: Tensor
    router_replay: bool | None = None
    origin: object = field(default_factory=object, repr=False)

    @classmethod
    def build(
        cls,
        attention_mask: Tensor,
        groups: Sequence[Sequence[int]],
        shared: Sequence[int],
        position_ids: Tensor | None = None,
        input_ids: Tensor | None = None,
        routed_experts: Tensor | None = None,
        router_replay: bool | None = None,
    ) -> "PackedLayout":
        """Build a layout from a padded ``[B, S]`` micro-batch.

        Inputs may live on any device; they are read on CPU and the layout is returned on CPU.

        Args:
            attention_mask: ``[B, S]`` 1 on valid tokens, 0 on pad. ``shared`` counts valid
                tokens, not raw columns. An all-pad row gets no segment (flash-attn rejects an
                empty one): it packs no tokens and unpacks as pad, and leaves its group's sharing
                to the rows that have tokens.
            groups: Partition of batch rows. Each inner sequence is one prompt group and gets at
                most one root. A singleton is packed as its own root (no sharing).
            shared: One integer per group: how many **valid** tokens to store once as the
                root. ``0`` means no sharing. In a group of several rows it must be ``<`` each
                row's valid length so a continuation remains; a singleton is never shared, and its
                value may not exceed its length. Typical full-attn value is ``prompt_len - 1``.
            position_ids: Optional ``[B, S]`` client positions. Packed positions are gathered
                from these. If omitted, valid tokens in each row get ``0 .. length-1``. In a
                sharing group the first ``shared[i]`` valid positions must be equal in every
                row (e.g. ``cumsum(mask) - 1``, not column indices under uneven left padding),
                because the root's positions come from one row.
            input_ids: ``[B, S]`` token ids. Required when any group shares (``shared > 0``
                and at least two rows). The first ``shared[i]`` valid tokens must match.
            routed_experts: Optional ``[B, S, ...]`` router-replay ids. Groups whose valid
                prefix disagrees are not shared (``shared`` for that group becomes 0). Passing
                them sets ``router_replay=True``.
            router_replay: Pass ``False`` to declare that this job does not replay routes, which
                lets an MoE model share without ``routed_experts``. ``True`` requires
                ``routed_experts``. Leave ``None`` for dense models.

        Returns:
            A layout whose packed width is the sum of root tokens plus continuation tokens.

        Raises:
            ValueError: on a malformed partition, or a sharing group whose valid prefix differs
                across rows in ``input_ids`` or ``position_ids``.
        """
        if attention_mask.ndim != 2:
            raise ValueError(f"attention_mask must be [B, S], got {tuple(attention_mask.shape)}")
        if len(groups) != len(shared):
            raise ValueError(f"groups and shared must have the same length, got {len(groups)} and {len(shared)}")
        if routed_experts is not None:
            if router_replay is False:
                raise ValueError("routed_experts were passed with router_replay=False")
            router_replay = True
        elif router_replay:
            raise ValueError("router_replay=True needs routed_experts")
        attention_mask = attention_mask.cpu()
        batch_size, sequence_length = attention_mask.shape
        empty_groups = [i for i, rows in enumerate(groups) if not len(rows)]
        if empty_groups:
            raise ValueError(f"groups {empty_groups} are empty; every group needs at least one row")
        covered = [row for rows in groups for row in rows]
        if sorted(covered) != list(range(batch_size)):
            raise ValueError(f"groups must partition the batch rows 0..{batch_size - 1}, got rows {sorted(covered)}")
        bool_mask = attention_mask.bool()
        cols = [bool_mask[row].nonzero(as_tuple=False).flatten() for row in range(batch_size)]
        groups = [[row for row in rows if cols[row].numel()] for rows in groups]
        if position_ids is not None:
            if tuple(position_ids.shape) != (batch_size, sequence_length):
                raise ValueError(
                    f"position_ids must be [B, S]={batch_size, sequence_length}, got {tuple(position_ids.shape)}; "
                    "multi-plane (mrope) positions are not packed by any packer yet"
                )
            position_ids = position_ids.cpu()
        if routed_experts is not None:
            if tuple(routed_experts.shape[:2]) != (batch_size, sequence_length):
                raise ValueError(f"routed_experts must be [B, S, ...], got {tuple(routed_experts.shape)}")
            shared = skip_share_if_router_disagree(groups, shared, routed_experts.cpu(), attention_mask)
        sharing = any(n > 0 and len(list(rows)) > 1 for rows, n in zip(groups, shared))
        if sharing:
            if input_ids is None:
                raise ValueError("input_ids are required when sharing a prefix")
            require_identical_prefixes(input_ids.cpu(), groups, shared, attention_mask, position_ids)
        if position_ids is None:
            position_ids = torch.zeros_like(attention_mask, dtype=torch.long)
            for row, col in enumerate(cols):
                position_ids[row, col] = torch.arange(col.numel())

        roots: list[tuple[int, int, int, int]] = []  # src_row, start, end, parent
        conts: list[tuple[int, int, int, int]] = []
        for rows, n in zip(groups, shared):
            rows = list(rows)
            if n < 0:
                raise ValueError(f"shared length must be >= 0, got {n} for group {rows}")
            lengths = [int(cols[row].numel()) for row in rows]
            # A group whose rows were all empty has nothing to share and is checked no further.
            if n > 0 and lengths and n > min(lengths):
                raise ValueError(f"shared length {n} exceeds the valid tokens of group {rows} (lengths {lengths})")
            if n > 0 and len(rows) > 1 and n >= min(lengths):
                raise ValueError(
                    f"shared length {n} must leave at least one continuation token in every row of group {rows} "
                    f"(lengths {lengths})"
                )
            if n == 0 or len(rows) <= 1:
                for row in rows:
                    roots.append((row, 0, int(cols[row].numel()), -1))
                continue
            parent = len(roots)
            roots.append((rows[0], 0, n, -1))
            for row in rows:
                conts.append((row, n, int(cols[row].numel()), parent))
        if not conts:
            # Nothing shares (every group is a singleton or has sharing switched off): rows keep their own order, so
            # an unshared layout packs as pack_microbatch does whatever order the plan listed the groups in.
            roots.sort(key=lambda root: root[0])
        segments = roots + conts
        lengths = torch.tensor([end - start for _, start, end, _ in segments], dtype=torch.int32)
        cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        num_tokens = int(cu[-1])
        row_index = torch.full((batch_size, sequence_length), -1, dtype=torch.long)
        src_row = torch.empty(num_tokens, dtype=torch.long)
        src_col = torch.empty(num_tokens, dtype=torch.long)
        for s, (row, start, end, parent) in enumerate(segments):
            packed_range = torch.arange(int(cu[s]), int(cu[s + 1]))
            token_cols = cols[row][start:end]
            src_row[packed_range] = row
            src_col[packed_range] = token_cols
            row_index[row, token_cols] = packed_range
            if parent >= 0:
                parent_range = torch.arange(int(cu[parent]), int(cu[parent + 1]))
                row_index[row, cols[row][:start]] = parent_range
        return cls(
            cu_seqlens=cu,
            parent=torch.tensor([p for *_, p in segments], dtype=torch.long),
            num_roots=len(roots),
            position_ids=position_ids[src_row, src_col],
            row_index=row_index,
            src_row=src_row,
            src_col=src_col,
            logical_row=src_row.clone(),
            segment_row=torch.tensor([row for row, *_ in segments], dtype=torch.long),
            router_replay=router_replay,
        )

    @property
    def num_segments(self) -> int:
        return int(self.cu_seqlens.numel() - 1)

    @property
    def has_sharing(self) -> bool:
        return self.num_roots < self.num_segments

    @cached_property
    def num_tokens(self) -> int:
        return int(self.cu_seqlens[-1])

    def describes(self, rows: int, tokens: int, position_ids: Tensor | None = None) -> bool:
        """Whether a call of ``rows`` batch rows and ``tokens`` tokens is exactly the call this layout packed.

        The one rule for "this stash describes this call": one row of the layout's ``num_tokens`` tokens, so a padded
        call, a sequence-parallel shard or another model's batch is not it. With ``position_ids`` (flat) the call's
        positions must also be the layout's own.
        """
        if rows != 1 or tokens != self.num_tokens:
            return False
        if position_ids is None:
            return True
        own = self.position_ids.to(device=position_ids.device, dtype=position_ids.dtype)
        return position_ids.numel() == self.num_tokens and torch.equal(own, position_ids.reshape(-1))

    @cached_property
    def segment_bounds(self) -> list[tuple[int, int]]:
        cu = self.cu_seqlens.tolist()
        return list(zip(cu[:-1], cu[1:]))

    @cached_property
    def root_tokens(self) -> int:
        return int(self.cu_seqlens[self.num_roots])

    @cached_property
    def kv_index(self) -> Tensor:
        cu = self.cu_seqlens.tolist()
        spans = []
        for s, parent in enumerate(self.parent.tolist()):
            if parent >= 0:
                spans.append(torch.arange(cu[parent], cu[parent + 1], device=self.cu_seqlens.device))
            spans.append(torch.arange(cu[s], cu[s + 1], device=self.cu_seqlens.device))
        if not spans:
            return self.cu_seqlens.new_zeros((0,), dtype=torch.long)
        return torch.cat(spans)

    @cached_property
    def cu_seqlens_k(self) -> Tensor:
        lengths = self.cu_seqlens.diff()
        extra = torch.zeros_like(lengths)
        has_parent = self.parent >= 0
        extra[has_parent] = lengths[self.parent[has_parent]]
        return F.pad((lengths + extra).cumsum(0, dtype=torch.int32), (1, 0))

    @cached_property
    def max_len_q(self) -> int:
        return int(self.cu_seqlens.diff().max()) if self.num_tokens else 0

    @cached_property
    def max_len_k(self) -> int:
        return int(self.cu_seqlens_k.diff().max()) if self.num_tokens else 0

    def to(self, device: torch.device | str) -> "PackedLayout":
        return replace(
            self,
            cu_seqlens=self.cu_seqlens.to(device),
            parent=self.parent.to(device),
            position_ids=self.position_ids.to(device),
            row_index=self.row_index.to(device),
            src_row=self.src_row.to(device),
            src_col=self.src_col.to(device),
            logical_row=self.logical_row.to(device),
            segment_row=self.segment_row.to(device),
        )

    @cached_property
    def shared_roots(self) -> Tensor:
        """Bool ``[num_segments]``: roots that a continuation attends into. They carry no loss weight."""
        roots = torch.zeros(self.num_segments, dtype=torch.bool, device=self.parent.device)
        roots[self.parent[self.parent >= 0]] = True
        return roots

    def row_values_by_segment(self, values: Tensor, shared_root_fill: float | None = None) -> Tensor:
        """Re-index a per-row ``[B, ...]`` value to ``[num_segments, ...]``, the order a packed loss reduces in.

        A segment takes its row's value. A shared root holds the shared prefix of several rows and no loss weight, so
        it takes ``shared_root_fill``, or, when that is ``None``, the value of the group's first row (right for a value
        every row of a prompt group shares, such as ``prompt_group_ids``).
        """
        if values.ndim < 1 or values.shape[0] != self.row_index.shape[0]:
            raise ValueError(f"expected one value per row ({self.row_index.shape[0]}), got {tuple(values.shape)}")
        out = values[self.segment_row.to(values.device)]
        if shared_root_fill is not None:
            out = out.clone()
            out[self.shared_roots.to(values.device)] = shared_root_fill
        return out

    def pack(self, rows: Tensor) -> Tensor:
        """Gather ``[B, S, ...]`` onto packed tokens from one source cell each."""
        if rows.ndim < 2:
            raise ValueError(f"pack expects [B, S, ...], got {tuple(rows.shape)}")
        return rows[self.src_row.to(rows.device), self.src_col.to(rows.device)]

    def _tokens_first(self, packed: Tensor, batched: bool | None) -> Tensor:
        tokens = self.num_tokens
        reads_batched = packed.ndim >= 2 and packed.shape[0] == 1 and packed.shape[1] == tokens
        reads_tokens = packed.ndim >= 1 and packed.shape[0] == tokens
        if batched is None:
            # With T == 1 a [1, 1, ...] tensor reads both ways; model outputs are [1, T, ...], so that wins.
            batched = reads_batched
        if batched and reads_batched:
            return packed.squeeze(0)
        if not batched and reads_tokens:
            return packed
        expected = "[1, T, ...]" if batched else "[T, ...] or [1, T, ...]"
        raise ValueError(f"expected {expected} with T={tokens}, got {tuple(packed.shape)}")

    def unpack(self, packed: Tensor, pad_value: float = 0.0, batched: bool | None = None) -> Tensor:
        """Scatter packed ``[T, ...]`` (or ``[1, T, ...]``) back to ``[B, S, ...]`` via ``row_index``.

        ``batched=None`` reads a leading ``[1, T]`` as a batch dimension, including ``[1, 1, ...]``
        when ``T == 1``; pass ``batched=False`` for a ``[T, ...]`` tensor whose second dim is ``T``
        or ``1`` by coincidence. With a sharing layout and a tensor that requires grad, backward
        raises if this layout's :func:`using_layout` has exited (see the module docstring).
        """
        packed = self._tokens_first(packed, batched)
        if self.has_sharing and packed.requires_grad and torch.is_grad_enabled():
            packed.register_hook(_require_context_at_backward(self.origin))
        batch_size, sequence_length = self.row_index.shape
        trailing = tuple(packed.shape[1:])
        out = packed.new_full((batch_size, sequence_length, *trailing), pad_value)
        row_index = self.row_index.to(packed.device)
        valid = row_index >= 0
        out[valid] = packed[row_index[valid]]
        return out

    def require_unweighted_shared(self, weights: Tensor, name: str = "loss weight") -> None:
        """Raise if a ``[B, S, ...]`` loss weight is nonzero on a cell that more than one row reads."""
        if tuple(weights.shape[:2]) != tuple(self.row_index.shape):
            raise ValueError(f"{name} must be [B, S, ...]={tuple(self.row_index.shape)}, got {tuple(weights.shape)}")
        row_index = self.row_index.to(weights.device)
        valid = row_index >= 0
        shared_token = torch.bincount(row_index[valid], minlength=self.num_tokens) > 1
        on_shared = torch.zeros_like(valid)
        on_shared[valid] = shared_token[row_index[valid]]
        weighted = on_shared & weights.bool().reshape(*weights.shape[:2], -1).any(-1)
        if weighted.any():
            raise ValueError(f"{name} is nonzero on a shared prefix position ({_first_cell(weighted)})")


def unshared_groups(batch_size: int) -> tuple[list[list[int]], list[int]]:
    return [[row] for row in range(batch_size)], [0] * batch_size


def _batch_keys(batch: Dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for key, value in batch.items():
        keys.add(key)
        if isinstance(value, dict):
            keys |= _batch_keys(value)
    return keys


def pack_with_layout(
    data: Dict[str, Any],
    layout: PackedLayout,
    *,
    label_shift: int | None = None,
    loss: bool = False,
    loss_frame: str | None = None,
) -> Dict[str, Any]:
    """Pack ``[B, S, ...]`` leaves with ``layout``; drop ``attention_mask`` like ``pack_microbatch``.

    ``ROW_BROADCAST_KEYS`` leaves sent as ``[B]`` become ``[1, T]`` by each packed token's
    ``logical_row``, as ``pack_microbatch`` does; a shared root token takes its source row's
    value, which reaches no loss as long as shared positions carry no loss weight. A loss
    computed on packed tokens would count a weighted root once instead of once per row, so under
    sharing every ``[B, S]`` loss weight (:func:`is_loss_weight_key`) and every scored ``labels``
    cell must sit on an unshared logit position (:meth:`PackedLayout.require_unweighted_shared`).
    Loss weights are in the predict-next frame unless ``loss_frame`` is ``"token_aligned"`` (verl, ZoRRo): a weight at
    token ``t`` then reads the logit one valid token earlier, and that logit must be unshared. ``labels[t]`` is scored by the logit at valid
    token ``t - label_shift``: ``1`` for Hugging Face labels (SFT, ``logits[:, :-1]`` against
    ``labels[:, 1:]``), ``0`` for labels already aligned to their logit (RL ``compute_logprobs``).
    A sharing call that scores any label must pass ``label_shift``. With ``loss=True`` a sharing
    call must carry a weight or ``labels``, since nothing else bounds what the loss reads.

    A batch's ``routed_experts`` must agree with ``layout.router_replay`` and, when replayed, with
    the layout's shared cells. A ``[B, S]`` ``attention_mask``, ``position_ids`` or ``input_ids``
    must be the batch the layout was built from: the same valid cells, the layout's positions
    (which replace the batch's, on the device of ``input_ids``, else of ``position_ids``, else of
    the layout; the mask is dropped from the packed batch, so it does not say where the call runs), and,
    when the layout shares, tokens (and ``inputs_embeds``) that agree on every shared cell. A sharing layout also
    refuses ``action_masks``, whose flat positions assume rows packed back to back. ``position_ids`` of any other
    shape (such as multi-axis RoPE positions) are refused, and so is a batch that carries media leaves
    (``media_spec.py``): their leading dimension counts patches or images, and a layout does not renumber
    their row ids.
    """
    sent = sorted(registered_media_keys().intersection(_batch_keys(data)))
    if sent:
        raise MediaBatchError(f"media leaves {sent} cannot be packed with a PackedLayout; use pack_microbatch")
    if layout.has_sharing and "action_masks" in _batch_keys(data):
        raise ValueError(
            "action_masks cannot be packed with a sharing PackedLayout: their positions assume rows packed back "
            "to back, and a layout stores roots first and a shared prefix once; use pack_microbatch"
        )
    if label_shift not in (None, 0, 1):
        raise ValueError(f"label_shift must be 0 or 1, got {label_shift}")
    if loss_frame is not None and loss_frame not in LOSS_FRAMES:
        raise ValueError(f"loss_frame must be one of {LOSS_FRAMES} or None, got {loss_frame!r}")
    batch_size, sequence_length = layout.row_index.shape
    routed: list[Tensor] = []
    weights: list[tuple[str, Tensor]] = []
    labels: list[Tensor] = []
    identity: dict[str, list[Tensor]] = {}

    def packed_value(key: str, value: Any) -> Any:
        if key == "position_ids" and torch.is_tensor(value) and tuple(value.shape) != (batch_size, sequence_length):
            # The layout's 1-D positions replace the batch's, which would silently drop extra (mrope) axes.
            raise ValueError(
                f"position_ids must be [B, S]={batch_size, sequence_length} to pack with a layout, "
                f"got {tuple(value.shape)}"
            )
        if key in ("attention_mask", "position_ids", "input_ids") and torch.is_tensor(value):
            if tuple(value.shape) == (batch_size, sequence_length):
                identity.setdefault(key, []).append(value)
        if (
            key == "inputs_embeds"
            and torch.is_tensor(value)
            and tuple(value.shape[:2]) == (batch_size, sequence_length)
        ):
            identity.setdefault(key, []).append(value)
        if key == "attention_mask":
            return DROP
        if key == "routed_experts" and torch.is_tensor(value):
            routed.append(value)
        if torch.is_tensor(value) and tuple(value.shape[:2]) == (batch_size, sequence_length):
            # A weight with trailing dimensions is packed below too, so it must pass the shared-cell check.
            if is_loss_weight_key(key):
                weights.append((key, value))
            elif key == "labels" and value.ndim == 2:
                labels.append(value != IGNORE_INDEX)
        if key in ROW_BROADCAST_KEYS and torch.is_tensor(value) and tuple(value.shape) == (batch_size,):
            return value[layout.logical_row.to(value.device)].unsqueeze(0)
        if torch.is_tensor(value) and value.ndim >= 2 and tuple(value.shape[:2]) == (batch_size, sequence_length):
            packed = layout.pack(value)
            return packed.unsqueeze(0)
        return value

    packed = map_batch_values(data, packed_value)
    _require_batch_matches_layout(layout, identity)
    _require_routed_experts_match(layout, routed)
    if layout.has_sharing:
        if loss and not (weights or labels):
            raise ValueError(
                "a loss call under prefix sharing needs a [B, S] loss mask or labels to keep shared positions "
                "out of the loss"
            )
        for key, value in weights:
            if loss_frame == TOKEN_ALIGNED:
                cells = value.bool().reshape(batch_size, sequence_length, -1).any(-1)
                value = _scoring_positions(cells, layout.row_index >= 0, 1)
                key = f"the logit scoring {key}"
            layout.require_unweighted_shared(value, key)
        for value in labels:
            if label_shift is None:
                if value.any():
                    raise ValueError(
                        "labels under prefix sharing need label_shift: 1 if logit t - 1 scores labels[t] "
                        "(Hugging Face, SFT), 0 if logit t does"
                    )
                continue
            layout.require_unweighted_shared(
                _scoring_positions(value, layout.row_index >= 0, label_shift), "the logit scoring labels"
            )
    source = next((identity[key][0] for key in ("input_ids", "position_ids") if key in identity), None)
    device = layout.position_ids.device if source is None else source.device
    positions = layout.position_ids.to(device).unsqueeze(0)
    # The layout's positions go wherever the batch keeps them (a ``context`` sub-dict, say), else at the top level.
    if not _replace_position_ids(packed, positions):
        packed["position_ids"] = positions
    return packed


def _replace_position_ids(batch: dict[str, Any], positions: Tensor) -> bool:
    found = False
    for key, value in batch.items():
        if isinstance(value, dict):
            found = _replace_position_ids(value, positions) or found
        elif key == "position_ids":
            batch[key] = positions
            found = True
    return found


def _scoring_positions(scored: Tensor, valid: Tensor, label_shift: int) -> Tensor:
    """Move a ``[B, S]`` scored-label mask onto the valid cells of the logits that score it.

    A row's first ``label_shift`` valid labels have no logit before them and are never scored.
    """
    if label_shift == 0:
        return scored
    valid = valid.to(scored.device)
    # Valid cells first, in column order, so each row's labels line up with the logits one step earlier.
    order = torch.argsort(~valid, dim=1, stable=True)
    compact = scored.gather(1, order)
    shifted = torch.zeros_like(compact)
    shifted[:, :-label_shift] = compact[:, label_shift:]
    shifted &= torch.arange(order.shape[1], device=order.device) < valid.sum(1, keepdim=True) - label_shift
    return torch.zeros_like(scored, dtype=torch.bool).scatter(1, order, shifted)


def _first_cell(mismatch: Tensor) -> str:
    row, col = (int(i) for i in mismatch.nonzero()[0])
    return f"row {row}, column {col}, and {int(mismatch.sum()) - 1} more"


def _require_batch_matches_layout(layout: PackedLayout, identity: Dict[str, list[Tensor]]) -> None:
    row_index = layout.row_index
    valid = row_index >= 0
    for mask in identity.get("attention_mask", []):
        mismatch = mask.bool().cpu() != valid.cpu()
        if mismatch.any():
            raise ValueError(
                f"the batch's attention_mask has different valid cells from the layout's ({_first_cell(mismatch)})"
            )
    for positions in identity.get("position_ids", []):
        valid_here = valid.to(positions.device)
        mismatch = torch.zeros_like(valid_here)
        expected = layout.position_ids.to(positions.device, torch.long)[row_index[valid].to(positions.device)]
        mismatch[valid_here] = expected != positions[valid_here].long()
        if mismatch.any():
            raise ValueError(
                "the batch's position_ids differ from the positions the layout was built with "
                f"({_first_cell(mismatch)})"
            )
    for ids in identity.get("input_ids", []) if layout.has_sharing else []:
        valid_here = valid.to(ids.device)
        mismatch = torch.zeros_like(valid_here)
        mismatch[valid_here] = layout.pack(ids)[row_index[valid].to(ids.device)] != ids[valid_here]
        if mismatch.any():
            raise ValueError(
                f"the batch's input_ids differ across rows on a shared prefix cell ({_first_cell(mismatch)})"
            )
    for embeds in identity.get("inputs_embeds", []) if layout.has_sharing else []:
        valid_here = valid.to(embeds.device)
        mismatch = torch.zeros_like(valid_here)
        mismatch[valid_here] = (
            (layout.pack(embeds)[row_index[valid].to(embeds.device)] != embeds[valid_here]).flatten(1).any(1)
        )
        if mismatch.any():
            raise ValueError(
                f"the batch's inputs_embeds differ across rows on a shared prefix cell ({_first_cell(mismatch)})"
            )


def _require_routed_experts_match(layout: PackedLayout, routed: Sequence[Tensor]) -> None:
    if not routed:
        if layout.router_replay:
            raise ValueError("the layout was built with routed_experts but the batch carries none")
        return
    if layout.router_replay is False:
        raise ValueError("the batch carries routed_experts but the layout was built with router_replay=False")
    if layout.router_replay is None and layout.has_sharing:
        raise ValueError(
            "the batch carries routed_experts but PackedLayout.build was not given them, so groups whose "
            "replayed routes disagree on the prefix were not checked"
        )
    for value in routed:
        if tuple(value.shape[:2]) != tuple(layout.row_index.shape):
            raise ValueError(
                f"routed_experts must be [B, S, ...]={tuple(layout.row_index.shape)}, got {tuple(value.shape)}"
            )
        row_index = layout.row_index.to(value.device)
        valid = row_index >= 0
        if not torch.equal(layout.pack(value)[row_index[valid]], value[valid]):
            raise ValueError(
                "the batch's routed_experts disagree on a shared prefix cell with those the layout was built from"
            )


# Innermost last. Process-global: read from autograd threads, written only by the owning thread.
_ACTIVE_LAYOUTS: list[PackedLayout | None] = []
# One per entry of _ACTIVE_LAYOUTS, telling apart contexts that hold the same layout.
_ACTIVE_TOKENS: list[object] = []
_CONTEXT_LOCK = threading.Lock()
_CONTEXT_OWNER: int | None = None
_CONTEXT_DEPTH = 0


def get_stashed_layout(module: torch.nn.Module) -> PackedLayout | None:
    return getattr(module, LAYOUT_ATTR, None)


def get_sharing_layout(module: torch.nn.Module) -> PackedLayout | None:
    """``module``'s stash if it shares a prefix, else ``None``: an unshared layout leaves code on its no-layout path."""
    layout = get_stashed_layout(module)
    return layout if layout is not None and layout.has_sharing else None


def get_active_packed_layout() -> PackedLayout | None:
    """Layout of the innermost :func:`using_layout`, for code that has no module to read."""
    return _ACTIVE_LAYOUTS[-1] if _ACTIVE_LAYOUTS else None


def prefix_sharing_active() -> bool:
    """``True`` if any active :func:`using_layout`, not just the innermost, shares a prefix."""
    return any(layout is not None and layout.has_sharing for layout in _ACTIVE_LAYOUTS)


def layout_for_own_positions(layout: PackedLayout | None, flat_position_ids: Tensor) -> PackedLayout | None:
    """``layout`` if its segments replace boundaries read from ``flat_position_ids``, else ``None``.

    A sharing layout always does: its continuations do not restart at position 0. An unshared one does only for its
    own positions, so a padded call or an SP shard reads its positions as before.
    """
    if layout is None or layout.has_sharing:
        return layout
    return layout if layout.describes(1, flat_position_ids.numel(), flat_position_ids) else None


def layout_for_position_ids(flat_position_ids: Tensor) -> PackedLayout | None:
    """The layout whose segments replace boundaries read from ``flat_position_ids``, or ``None`` to read them.

    The caller has no module, so it cannot tell which context's model it serves. One call's layout
    (possibly entered more than once, or as its :meth:`PackedLayout.to` copy) is unambiguous; the
    innermost entry is returned, since a copy is the one on the caller's device. Under sharing,
    several calls' layouts raise: any choice can hand one model's segments to another model's mixers,
    and the packed-token-count check only catches that when the widths differ. An unshared layout
    replaces them only when it is the only one active and the positions are its own, so a padded
    call, an SP shard, or another model's batch reads its positions as before.
    """
    if not prefix_sharing_active():
        if not _ACTIVE_LAYOUTS or any(not _same_layout(layout, _ACTIVE_LAYOUTS[0]) for layout in _ACTIVE_LAYOUTS):
            return None
        return layout_for_own_positions(_ACTIVE_LAYOUTS[-1], flat_position_ids)
    if any(not _same_layout(layout, _ACTIVE_LAYOUTS[0]) for layout in _ACTIVE_LAYOUTS):
        raise ValueError(
            "nested using_layout contexts with different layouts are active, so segments cannot be "
            "read from position_ids for an unknown caller; run each model call in its own, non-nested context"
        )
    return _ACTIVE_LAYOUTS[-1]


def _require_context_at_backward(origin: object) -> Callable[[Tensor], None]:
    def check(grad: Tensor) -> None:
        if not any(layout is not None and layout.origin is origin for layout in _ACTIVE_LAYOUTS):
            raise RuntimeError(
                "backward of a prefix-sharing call ran after its using_layout exited; hold the context "
                "through backward (activation-checkpoint recompute would run without the prefix gather)"
            )

    return check


@contextmanager
def _owning_thread() -> Iterator[None]:
    global _CONTEXT_OWNER, _CONTEXT_DEPTH
    me = threading.get_ident()
    with _CONTEXT_LOCK:
        if _CONTEXT_DEPTH and _CONTEXT_OWNER != me:
            raise RuntimeError(
                f"using_layout is already active on thread {_CONTEXT_OWNER}; PackedLayout contexts are "
                "process-global, so only one thread may hold them at a time"
            )
        _CONTEXT_OWNER = me
        _CONTEXT_DEPTH += 1
    try:
        yield
    finally:
        with _CONTEXT_LOCK:
            _CONTEXT_DEPTH -= 1
            if not _CONTEXT_DEPTH:
                _CONTEXT_OWNER = None


def _same_layout(a: PackedLayout | None, b: PackedLayout | None) -> bool:
    """``True`` if ``a`` and ``b`` are one call's layout, such as a layout and its :meth:`PackedLayout.to` copy."""
    if a is None or b is None:
        return a is b
    return a.origin is b.origin


@contextmanager
def using_layout(model: torch.nn.Module, layout: PackedLayout | None) -> Iterator[PackedLayout | None]:
    """Stash ``layout`` on every submodule of ``model`` for one forward + loss + backward.

    With a sharing layout this first raises unless every sequence mixer supports prefix
    continuation, the router-replay decision is explicit for MoE models, and every flash kernel the
    mixers call is installed and aligns causal masks bottom-right (FA4 also needs a varlen backward).
    On exit (including on an exception) each module's previous stash, the active-layout stack, and any
    Hugging Face attention registry entry are restored, so contexts nest on one thread; another thread entering while a
    context is active raises.

    Nested contexts must cover disjoint modules unless they hold the same layout (or its :meth:`PackedLayout.to`
    copy): a module stashed by an active context with another layout (the same model, or a submodule two models
    share) raises, since the outer call's backward or activation-checkpoint recompute inside the inner context
    would read the inner layout. Contexts must exit innermost first; one exiting out of order raises, and the
    stashes it leaves are not restored reliably, so treat that error as fatal for the models involved.

    Keep the context open through backward. With activation checkpointing, recompute after
    exit raises ``CheckpointError`` for ``use_reentrant=False`` and silently drops the prefix
    gather for ``use_reentrant=True`` (``transformers<5`` ``gradient_checkpointing_enable()``
    default); :meth:`PackedLayout.unpack` raises on the latter only if the loss flows through it.
    """
    if layout is not None:
        require_uncompiled(model)
    if layout is not None and layout.has_sharing:
        require_prefix_continuation(model, layout)
        require_router_replay_decision(model, layout)
        require_bottom_right_causal_flash(model)
    with ExitStack() as stack:
        stack.enter_context(_owning_thread())
        previous_stash = [(module, module.__dict__.get(LAYOUT_ATTR, _MISSING)) for module in model.modules()]
        for module, previous in previous_stash:
            if previous is not _MISSING and not _same_layout(previous, layout):
                raise RuntimeError(
                    f"{type(module).__name__} is already stashed with another layout by an active using_layout; "
                    "the outer call's backward or activation-checkpoint recompute would read this context's "
                    "layout. Run the two calls one after the other, or nest only models that share no modules"
                )
        if layout is not None and layout.has_sharing:
            stack.enter_context(_hf_prefix_attention(model))
        token = object()
        pushed = False
        raised = False
        try:
            for module, _ in previous_stash:
                setattr(module, LAYOUT_ATTR, layout)
            _ACTIVE_LAYOUTS.append(layout)
            _ACTIVE_TOKENS.append(token)
            pushed = True
            yield layout
        except BaseException:
            raised = True
            raise
        finally:
            in_order = True
            if pushed:
                in_order = _ACTIVE_TOKENS[-1] is token
                index = next(i for i, held in enumerate(_ACTIVE_TOKENS) if held is token)
                del _ACTIVE_TOKENS[index], _ACTIVE_LAYOUTS[index]
            for module, previous in previous_stash:
                if previous is _MISSING:
                    module.__dict__.pop(LAYOUT_ATTR, None)
                else:
                    setattr(module, LAYOUT_ATTR, previous)
            # An exception already propagating is the cause; replacing it would hide it.
            if not in_order and not raised:
                raise RuntimeError(
                    "a using_layout context exited while a context entered after it was still active; contexts "
                    "must exit innermost first, or the inner one's modules lose their stash"
                )


def _unstashed_error(name: str) -> ValueError:
    return ValueError(
        f"{name} ran with no PackedLayout stashed while a prefix-sharing using_layout context is active in this "
        "process; "
        "the active layout's segments may have reached it through cu_seqlens_from_position_ids. Wrap this "
        "model in its own using_layout (an unshared layout is fine; a model that derives boundaries from "
        "position_ids without its stash cannot run inside the sharing context, so run it after that call)"
    )


def require_stash_inside_context(name: str, layout: PackedLayout | None) -> None:
    """Raise if mixer ``name`` has no stash while a sharing context is active: its boundaries may be another call's."""
    if layout is None and prefix_sharing_active():
        raise _unstashed_error(name)


def require_dense_attention_layout(name: str, layout: PackedLayout | None) -> None:
    """Raise if dense (non-varlen) attention ``name`` would run a prefix-sharing call.

    It masks one causal rectangle per batch row and has no K/V gather, so it cannot continue a shared root. With no
    stash inside a sharing context it may be running another call's batch. An unshared stash changes nothing.
    """
    require_stash_inside_context(name, layout)
    if layout is None:
        return
    if layout.has_sharing:
        raise ValueError(
            f"{name} has no varlen path, so it cannot continue a shared prefix; prefix sharing needs FlashAttention"
        )


def dense_causal_attention(
    name: str,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    layout: PackedLayout | None,
    scale: float | None = None,
    dropout_p: float = 0.0,
) -> Tensor:
    """Causal SDPA over ``[B, H, T, D]`` that keeps a packed call's segments apart.

    One causal rectangle over a packed call lets each segment attend to the ones before it. With an
    unshared stash that describes the call (``[1, H, T, D]`` with the layout's ``T`` tokens), each
    segment attends only to itself. Any other call (no stash, a padded call, an SP shard, ``B > 1``)
    runs one causal rectangle as before. Refuses what :func:`require_dense_attention_layout` refuses.
    """
    require_dense_attention_layout(name, layout)
    tokens = query.shape[2]
    describes_call = (
        layout is not None
        and layout.num_segments > 1
        and layout.describes(query.shape[0], tokens)
        and key.shape[2] == value.shape[2] == tokens
    )
    if not describes_call:
        return F.scaled_dot_product_attention(query, key, value, dropout_p=dropout_p, is_causal=True, scale=scale)
    assert layout is not None
    return torch.cat(
        [
            F.scaled_dot_product_attention(
                query[:, :, start:end],
                key[:, :, start:end],
                value[:, :, start:end],
                dropout_p=dropout_p,
                is_causal=True,
                scale=scale,
            )
            for start, end in layout.segment_bounds
        ],
        dim=2,
    )


def prefix_varlen_args(
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor | None,
    max_seqlen: int | None,
    layout: PackedLayout | None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, int | None, int | None]:
    """Return ``k, v, cu_q, cu_k, max_q, max_k`` for one varlen call over ``[T, H, D]`` K/V.

    ``layout`` is the caller's own stash. Without one, or with an unshared one, this is the caller's own
    ``cu_seqlens``, unless a sharing context is active and there is no stash: then those segments may be another
    call's, so this raises. With a sharing stash, segments come from the layout and each continuation's K/V is its
    parent root followed by itself.
    """
    require_stash_inside_context("attention", layout)
    if layout is None or not layout.has_sharing:
        return k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen
    if k.ndim != 3:
        raise ValueError(f"prefix K/V gather expects [T, H, D], got {tuple(k.shape)}")
    if k.shape[0] != layout.num_tokens or v.shape[0] != layout.num_tokens:
        raise ValueError(
            f"layout expects {layout.num_tokens} packed K/V tokens, got {k.shape[0]} / {v.shape[0]} "
            "(already gathered; a sequence-parallel shard, which must be all-to-all'd to the whole call first; "
            "or a padded call, which using_layout does not support)"
        )
    cu_q = layout.cu_seqlens.to(device=k.device, dtype=torch.int32)
    idx = layout.kv_index.to(device=k.device)
    cu_k = layout.cu_seqlens_k.to(device=k.device, dtype=torch.int32)
    return k.index_select(0, idx), v.index_select(0, idx), cu_q, cu_k, layout.max_len_q, layout.max_len_k


@functools.cache
def installed_version(distribution: str) -> str | None:
    """The installed release of ``distribution``, or ``None`` if it is not installed. Read once per process."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version

    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _installed_version(distribution: str) -> tuple[int, int] | None:
    raw = installed_version(distribution)
    if raw is None:
        return None
    match = re.match(r"(\d+)\.(\d+)", raw)
    if match is None:
        raise ValueError(f"cannot parse the installed {distribution} version {raw!r}")
    return int(match.group(1)), int(match.group(2))


# Flash kernel generation -> (distribution, oldest version that aligns causal masks bottom-right when a
# segment has more keys than queries). flash-attn < 2.1 aligns them top-left; FA3 is bottom-right throughout.
# FA4 is the flash-attn-4 package: the copy bundled with flash_attn 2.8 has no varlen backward.
_FLASH_KERNELS = {2: ("flash_attn", (2, 1)), 3: ("flash_attn_3", (3, 0)), 4: ("flash_attn_4", (4, 0))}
_HF_FLASH_KERNELS = {"flash_attention_2": 2, "flash_attention_3": 3, "flash_attention_4": 4}


def _flash_kernel(module: torch.nn.Module) -> int:
    if type(module) in _NATIVE_PREFIX_ATTENTION:
        return module._flash_attn_version
    return _HF_FLASH_KERNELS[module.config._attn_implementation]


def require_uncompiled(model: torch.nn.Module) -> None:
    """Raise if any submodule of ``model`` is ``torch.compile``'d (``Module.compile`` or ``torch.compile(module)``).

    A compiled module reads the stash and the layout's ``cu_seqlens`` inside the traced region, where they
    are guarded as constants or force graph breaks; a later call with another layout could then replay a graph
    built from the first one's segments. Compiling under a layout is not verified, so it is refused.
    Only compilation inside ``model.modules()`` is visible: pass the compiled wrapper, not the original module
    that ``torch.compile(model)`` wraps.
    """
    compiled = [
        name or type(model).__name__
        for name, module in model.named_modules()
        if type(module).__name__ == "OptimizedModule" or module.__dict__.get("_compiled_call_impl") is not None
    ]
    if compiled:
        raise ValueError(
            f"using_layout does not support torch.compile'd modules ({', '.join(compiled[:3])}"
            f"{', ...' if len(compiled) > 3 else ''}): a compiled graph can replay another call's segments. "
            "Run the layout call on an uncompiled model"
        )


def require_bottom_right_causal_flash(model: torch.nn.Module) -> None:
    """Every flash kernel ``model``'s mixers call must be installed and align the causal mask bottom-right."""
    attention = [module for module in sequence_mixers(model) if _prefix_continuation_check(module) is None]
    for kernel in sorted({_flash_kernel(module) for module in attention}):
        distribution, oldest = _FLASH_KERNELS[kernel]
        installed = _installed_version(distribution)
        if installed is None:
            raise ValueError(
                f"prefix sharing needs the {distribution} package (>= {oldest[0]}.{oldest[1]}); it is not installed"
            )
        if installed < oldest:
            raise ValueError(
                f"prefix sharing needs {distribution} >= {oldest[0]}.{oldest[1]} (bottom-right causal alignment);"
                f" found {installed[0]}.{installed[1]}"
            )
        if kernel == 4 and not _fa4_varlen_backward_available():
            raise ValueError(
                "prefix sharing on FA4 needs flash-attn-4's flash_attn.cute, but the importable one is missing or is"
                " flash_attn 2.8's bundled copy, which has no varlen backward; reinstall flash-attn-4 after flash_attn"
            )


def _fa4_varlen_backward_available() -> bool:
    """flash-attn-4's ``flash_attn_varlen_func`` takes ``max_seqlen_q`` and ``max_seqlen_k``; the copy flash_attn 2.8 bundles does not."""
    try:
        from flash_attn.cute import flash_attn_varlen_func
    # Some flash_attn builds raise AttributeError, not ImportError, while importing ``flash_attn.cute``.
    except (ImportError, AttributeError):
        return False
    return {"max_seqlen_q", "max_seqlen_k"} <= set(inspect.signature(flash_attn_varlen_func).parameters)


def _hf_prefix_attention_fn(orig: Callable, impl: str = "flash_attention_2") -> Callable:
    """Wrap Hugging Face attention function ``impl`` with the prefix K/V gather of the caller's stash.

    Modules with an unshared stash pass through; with no stash they raise while a sharing context
    is active; only a flash ``impl`` runs a sharing call.
    """

    def prefix_attention(module, query, key, value, attention_mask, *args, **kwargs):
        layout = get_stashed_layout(module)
        name = type(module).__name__
        require_stash_inside_context(name, layout)
        if layout is None or not layout.has_sharing:
            return orig(module, query, key, value, attention_mask, *args, **kwargs)
        if impl not in _HF_FLASH_KERNELS:
            raise ValueError(f"{name}: prefix sharing needs a flash attention implementation, got {impl!r}")
        if kwargs.get("dropout"):
            # One mask for a shared root where unshared rows would each draw their own.
            raise ValueError(f"{name}: attention dropout is not supported under prefix sharing")
        if args:
            raise ValueError(f"{name}: prefix sharing expects keyword arguments after attention_mask")
        if attention_mask is not None:
            raise ValueError(f"{name}: prefix sharing requires a packed flash call with attention_mask=None")
        if kwargs.get("sliding_window") is not None:
            raise ValueError(f"{name}: Hugging Face sliding-window attention is not supported under prefix sharing")
        if query.ndim != 4 or query.shape[0] != 1:
            raise ValueError(f"{name}: prefix sharing expects packed [1, H, T, D] queries, got {tuple(query.shape)}")
        if query.shape[2] != layout.num_tokens or key.shape[2] != layout.num_tokens:
            raise ValueError(
                f"{name}: layout expects {layout.num_tokens} packed tokens, got q={query.shape[2]} "
                f"k={key.shape[2]} (already gathered, or padded past the layout)"
            )
        idx = layout.kv_index.to(device=key.device)
        key = key.index_select(2, idx)
        value = value.index_select(2, idx)
        kwargs["cu_seq_lens_q"] = layout.cu_seqlens.to(device=query.device, dtype=torch.int32)
        kwargs["cu_seq_lens_k"] = layout.cu_seqlens_k.to(device=query.device, dtype=torch.int32)
        kwargs["max_length_q"] = layout.max_len_q
        kwargs["max_length_k"] = layout.max_len_k
        return orig(module, query, key, value, None, **kwargs)

    setattr(prefix_attention, _HF_PREFIX_MARK, True)
    return prefix_attention


def _hf_stash_check_fn(orig: Callable) -> Callable:
    """Pass ``orig`` through, raising for a module with no stash while a sharing context is active."""

    def stash_check(module, *args, **kwargs):
        require_stash_inside_context(type(module).__name__, get_stashed_layout(module))
        return orig(module, *args, **kwargs)

    setattr(stash_check, _HF_PREFIX_MARK, True)
    return stash_check


def _ulysses_attention(fn: Callable) -> Any:
    """The DeepSpeed ``UlyssesSPAttentionHF`` behind registry entry ``fn``, or ``None`` if ``fn`` is not one.

    ``register_with_transformers`` replaces the core entry with a ``uattn_wrapper`` closure over the instance,
    whose ``attn`` (the captured core) runs after the all-to-all on the whole packed sequence for local heads.
    That is where the prefix gather has to run; DeepSpeed exposes no other hook.
    """
    try:
        from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPAttentionHF
    except ImportError:
        return None
    found = []
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, UlyssesSPAttentionHF):
            found.append(value)
    if not found:
        return None
    if getattr(fn, "__name__", None) != "uattn_wrapper" or len(found) != 1:
        raise ValueError(
            f"attention registry entry {fn!r} closes over a DeepSpeed UlyssesSPAttentionHF but is not the "
            "uattn_wrapper prefix sharing is verified with"
        )
    if type(found[0]) is not UlyssesSPAttentionHF:
        # DSS's HeterogeneousUlyssesSPAttentionHF re-dispatches large head dims to flex attention, which
        # ignores the prefix segments.
        raise ValueError(
            f"prefix sharing supports DeepSpeed's UlyssesSPAttentionHF, not the subclass {type(found[0]).__name__}"
        )
    return found[0]


@contextmanager
def _hf_prefix_attention(model: torch.nn.Module) -> Iterator[None]:
    """Point every entry of ``transformers``' attention registry at the prefix wrapper, then restore them.

    Every entry, not just the ones ``model`` uses, so another model's Hugging Face attention with no
    stash raises instead of reading the packed batch as one sequence. Eager attention skips the registry.

    Under DeepSpeed Ulysses the registry entry sees this rank's token window, so it only checks the stash and
    the prefix wrapper goes on the Ulysses instance's ``attn``, which sees the whole packed call.
    """
    hf_modules = [module for module in model.modules() if type(module).__name__ in _HF_PREFIX_ATTENTION]
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as registry
    except ImportError as exc:
        raise ValueError("prefix sharing needs transformers' AttentionInterface") from exc
    local = getattr(registry, "_local_mapping", None)
    if not isinstance(local, dict):
        raise ValueError(
            "transformers' AttentionInterface has no per-instance mapping; cannot scope the prefix wrapper"
        )
    for module in hf_modules:
        if getattr(sys.modules.get(type(module).__module__), "ALL_ATTENTION_FUNCTIONS", None) is not registry:
            raise ValueError(f"{type(module).__name__} does not dispatch through transformers.ALL_ATTENTION_FUNCTIONS")
    saved: list[tuple[str, Any]] = []
    swapped: list[tuple[Any, Callable, Callable]] = []
    raised = False
    try:
        for impl in sorted({module.config._attn_implementation for module in hf_modules}):
            if impl not in registry:
                raise ValueError(f"attention implementation {impl!r} is not registered with transformers")
        for impl in sorted(registry.valid_keys()):
            current = registry[impl]
            if getattr(current, _HF_PREFIX_MARK, False):
                continue
            ulysses = _ulysses_attention(current)
            saved.append((impl, local.get(impl, _MISSING)))
            if ulysses is None:
                registry[impl] = _hf_prefix_attention_fn(current, impl)
                continue
            core = ulysses.attn
            ulysses.attn = _hf_prefix_attention_fn(core, impl)
            swapped.append((ulysses, core, ulysses.attn))
            registry[impl] = _hf_stash_check_fn(current)
        yield
    except BaseException:
        raised = True
        raise
    finally:
        replaced = False
        for ulysses, core, wrapper in reversed(swapped):
            replaced = replaced or ulysses.attn is not wrapper
            ulysses.attn = core
        for impl, previous in reversed(saved):
            if previous is _MISSING:
                del registry[impl]
            else:
                registry[impl] = previous
        # An exception already propagating is the cause; replacing it would hide it.
        if replaced and not raised:
            raise RuntimeError("DeepSpeed Ulysses attention was replaced inside a prefix-sharing context")


_HF_PREFIX_ATTENTION: set[str] = set()
_NATIVE_PREFIX_ATTENTION: set[type] = set()
_PREFIX_SHARING_MODELS: set[type] = set()
_SEQUENCE_MIXER_NEEDLES = (
    "Attention",
    "DeltaNet",
    "GatedDelta",
    "LinearAttention",
    "KDA",
    "Mamba",
    "SSM",
    "Mixer",
    "Convolution",
    "ShortConv",
)
_MOE_NAME_NEEDLES = ("MoE", "Moe")
_MOE_CONFIG_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")


def register_native_prefix_attention(cls: _ModuleType) -> _ModuleType:
    """Accept ``cls`` as a mixer that runs :func:`prefix_varlen_args` on its own stash.

    Matched by exact type: a subclass may override the kernel call and must register itself.
    """
    _NATIVE_PREFIX_ATTENTION.add(cls)
    return cls


def register_prefix_sharing_model(cls: _ModuleType) -> _ModuleType:
    """Accept registered native attention inside ``cls``, a model verified end to end with prefix sharing.

    A ``transformers`` model whose mixers include a registered native attention class shares prefixes only if the
    innermost ``PreTrainedModel`` around each such attention is itself a registered type: the attention layer being
    verified does not cover the model's own forward (positions, masks, boundaries), and a sibling or nested model is
    not covered by another's entry. Matched by exact type.
    """
    _PREFIX_SHARING_MODELS.add(cls)
    return cls


def _unverified_native_model(model: torch.nn.Module, mixers: list[torch.nn.Module]) -> str | None:
    from transformers import PreTrainedModel

    native = {id(m) for m in mixers if type(m) in _NATIVE_PREFIX_ATTENTION}
    if not native:
        return None
    # A wrapper (``PeftModel``, an engine) is not a ``PreTrainedModel``. Each Arctic-Platform attention inside one is
    # judged by its innermost ``PreTrainedModel``, which must be a registered type: neither a sibling model nor a
    # draft/MTP model nested in a registered one can ride on another's entry. An attention outside any
    # ``PreTrainedModel`` (a plain harness) is not checked, and ``using_layout`` must be entered on the whole model:
    # on a submodule it sees only the ``PreTrainedModel`` ancestors inside that submodule.
    innermost: dict[int, torch.nn.Module] = {}
    pretrained = [m for m in model.modules() if isinstance(m, PreTrainedModel)]
    for outer in sorted(pretrained, key=lambda m: sum(1 for _ in m.modules()), reverse=True):
        for inner in outer.modules():
            if id(inner) in native:
                innermost[id(inner)] = outer
    for owner in innermost.values():
        if type(owner) not in _PREFIX_SHARING_MODELS:
            return f"{type(owner).__name__} (model not yet verified end to end with prefix sharing)"
    return None


def register_hf_prefix_attention(*class_names: str) -> None:
    """Accept Hugging Face attention classes, by class name, whose flash call takes the prefix wrapper.

    A class qualifies when it calls ``transformers.ALL_ATTENTION_FUNCTIONS[config._attn_implementation]``
    with packed ``[1, H, T, D]`` tensors and ``attention_mask=None``.
    """
    _HF_PREFIX_ATTENTION.update(class_names)


register_hf_prefix_attention(
    "Qwen3Attention", "Qwen3MoeAttention", "Qwen3_5Attention", "Qwen3_5MoeAttention", "Qwen3NextAttention"
)


def _is_sequence_mixer(module: torch.nn.Module) -> bool:
    name = type(module).__name__
    if any(needle in name for needle in _SEQUENCE_MIXER_NEEDLES):
        return True
    # A causal Conv1d over tokens (Mamba, GatedDeltaNet, short-conv mixers) carries state past a segment start,
    # whatever its parent is called.
    return any(isinstance(child, torch.nn.Conv1d) for child in module.children())


def sequence_mixers(model: torch.nn.Module) -> list[torch.nn.Module]:
    return [module for module in model.modules() if _is_sequence_mixer(module)]


def prefix_sharing_alignment(model: torch.nn.Module) -> tuple[int | None, int]:
    """``(chunk, min_shared)`` every shared root of ``model`` must meet: a multiple of ``chunk`` (``None``: any
    length) and at least ``min_shared`` tokens. Planning roots this way keeps the mixers' layout checks from firing.
    """
    chunk, min_shared = None, 1
    for module in sequence_mixers(model):
        alignment = module.__dict__.get(PREFIX_ALIGNMENT_ATTR)
        if alignment is None:
            continue
        module_chunk, module_min = (int(value) for value in alignment)
        chunk = module_chunk if chunk is None else math.lcm(chunk, module_chunk)
        min_shared = max(min_shared, module_min)
    return chunk, min_shared


def _prefix_continuation_check(module: torch.nn.Module) -> Callable[[PackedLayout | None], str | None] | None:
    check = module.__dict__.get(PREFIX_CONTINUATION_ATTR)
    return check if callable(check) else None


def _prefix_continuation_blocker(module: torch.nn.Module, layout: PackedLayout | None = None) -> str | None:
    """Why ``module`` cannot run prefix continuation (on ``layout``, if given), or ``None`` if it can."""
    name = type(module).__name__
    check = _prefix_continuation_check(module)
    if check is not None:
        installed = getattr(check, "installed_forward", None)
        if installed is not None and getattr(module.__dict__.get("forward"), "__func__", None) is not installed:
            return f"{name} (its forward was replaced after the prefix-continuation adapter was installed)"
        reason = check(layout)
        return None if reason is None else f"{name} ({reason})"
    if type(module) in _NATIVE_PREFIX_ATTENTION:
        version = getattr(module, "_flash_attn_version", None)
        if version is None:
            return f"{name} (no _flash_attn_version; a registered attention must say which kernel it calls)"
        if version not in _FLASH_KERNELS:
            return f"{name} (flash-attn {version}; only flash-attn 2, 3 and 4 support prefix continuation)"
        return None
    if name not in _HF_PREFIX_ATTENTION:
        return f"{name} (no prefix-continuation path)"
    impl = getattr(getattr(module, "config", None), "_attn_implementation", None)
    if impl not in _HF_FLASH_KERNELS:
        return (
            f"{name} (attn_implementation={impl!r}, needs flash_attention_2, flash_attention_3 or flash_attention_4)"
        )
    if getattr(module, "sliding_window", None) is not None:
        return f"{name} (Hugging Face sliding window)"
    return None


def require_prefix_continuation(model: torch.nn.Module, layout: PackedLayout | None = None) -> None:
    """Raise unless every sequence mixer of ``model`` can continue a shared prefix (on ``layout``, if given)."""
    mixers = sequence_mixers(model)
    if not mixers:
        raise ValueError("prefix sharing found no sequence mixers to validate")
    unsupported = {reason for module in mixers if (reason := _prefix_continuation_blocker(module, layout))}
    if (reason := _unverified_native_model(model, mixers)) is not None:
        unsupported.add(reason)
    if unsupported:
        raise ValueError(
            f"prefix sharing needs prefix continuation in every sequence mixer; unsupported: {sorted(unsupported)}"
        )


def is_moe_model(model: torch.nn.Module) -> bool:
    for module in model.modules():
        if any(needle in type(module).__name__ for needle in _MOE_NAME_NEEDLES):
            return True
        config = getattr(module, "config", None)
        for key in _MOE_CONFIG_KEYS:
            value = getattr(config, key, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return True
    return False


def require_router_replay_decision(model: torch.nn.Module, layout: PackedLayout) -> None:
    if layout.has_sharing and layout.router_replay is None and is_moe_model(model):
        raise ValueError(
            "prefix sharing on an MoE model needs PackedLayout.build(routed_experts=...) so disagreeing groups "
            "are not shared, or router_replay=False to declare that this job does not replay routes"
        )
