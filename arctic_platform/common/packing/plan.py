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

"""Which rows go into which packed model call, with shared prompt prefixes stored once per call.

A plan is a pure function of the rows' valid lengths, their prompt groups and each group's shared length, so
every rank derives the identical plan from the identical inputs without communicating. Without sharing and with a
token budget it is :func:`~arctic_platform.common.packing.groups.token_budget_microbatch_groups`'s plan (with no
budget it is ``min_calls`` token-balanced calls), except that a row with no
valid tokens never gets a call of its own (see :class:`PlannedCall`): ``token_budget_groups`` gives one to such a
row when every call is already over the budget, a call with nothing to run. ``groups.py`` keeps that row planner
for DSS's sequence-parallel dispatch; apart from that row the two place unshared rows alike.

A shared group is placed whole when it fits the budget, billed for its unique tokens: the root once plus every
row's continuation. A group that does not fit is cut into fragments, and every fragment holds its own copy of the
root, because a continuation whose root sits in another call has no keys and no recurrent state to continue
from. Copies are billed in the call that holds them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
from typing import Optional
from typing import Sequence

from .layout import shared_prefix_length


@dataclass(frozen=True)
class CallGroup:
    """One prompt group, or one fragment of it, inside a call. ``shared == 0`` or a single row means no sharing."""

    rows: tuple[int, ...]
    shared: int

    @property
    def is_shared(self) -> bool:
        return self.shared > 0 and len(self.rows) > 1


@dataclass(frozen=True)
class PlannedCall:
    """One packed model call of a shard.

    ``groups`` are in shard-row terms and hold only rows with valid tokens. :attr:`rows` selects those rows, and
    :meth:`local_groups` gives the groups as indices into it, which is what :meth:`PackedLayout.build` takes for the
    selected rows. ``empty_rows`` are the call's rows with no valid tokens: nothing is packed for them (``build``
    packs nothing for an empty row), so the executor leaves their outputs at the pad value. A padding call (``is_padding``) is a
    repeat of ``source_index``'s call with its loss zeroed, not a token-padded call, and it can share like the call it
    repeats. It lets a shard with less work still enter every collective its peers
    do.
    """

    groups: tuple[CallGroup, ...]
    tokens: int
    source_index: int
    is_padding: bool = False
    is_boundary: bool = False
    empty_rows: tuple[int, ...] = ()

    @property
    def rows(self) -> tuple[int, ...]:
        """The rows to pack, ascending: the rows with valid tokens."""
        return tuple(sorted(row for group in self.groups for row in group.rows))

    @property
    def all_rows(self) -> tuple[int, ...]:
        """Every row the call accounts for, packed or empty, ascending."""
        return tuple(sorted(self.rows + self.empty_rows))

    @property
    def has_sharing(self) -> bool:
        return any(group.is_shared for group in self.groups)

    def local_groups(self) -> tuple[list[list[int]], list[int]]:
        position = {row: index for index, row in enumerate(self.rows)}
        groups = [[position[row] for row in group.rows] for group in self.groups]
        return groups, [group.shared if group.is_shared else 0 for group in self.groups]


def _unit_tokens(unit: CallGroup, lengths: Sequence[int]) -> int:
    if not unit.is_shared:
        return sum(lengths[row] for row in unit.rows)
    return unit.shared + sum(lengths[row] - unit.shared for row in unit.rows)


def _call_tokens(units: Sequence[CallGroup], lengths: Sequence[int]) -> int:
    return sum(_unit_tokens(unit, lengths) for unit in units)


def _attention_cost(units: Sequence[CallGroup], lengths: Sequence[int]) -> int:
    """``sum(len**2)`` over attention segments: a root attends to itself, a continuation to its root and itself."""
    cost = 0
    for unit in units:
        if unit.is_shared:
            cost += unit.shared * unit.shared
            cost += sum((lengths[row] - unit.shared) * lengths[row] for row in unit.rows)
        else:
            cost += sum(lengths[row] * lengths[row] for row in unit.rows)
    return cost


def _single(row: int) -> CallGroup:
    return CallGroup(rows=(row,), shared=0)


def _fragments(rows: Sequence[int], shared: int, lengths: Sequence[int], budget: int) -> List[CallGroup]:
    """Cut one shared group into fragments that each fit ``budget`` with their own copy of the root.

    First-fit-decreasing on continuation length. A row that cannot fit beside a root at all is left unshared, as
    is a fragment that ends up with one row; either is then billed its full length like any unshared row.
    """
    whole = CallGroup(rows=tuple(rows), shared=shared)
    if _unit_tokens(whole, lengths) <= budget:
        return [whole]
    bins: List[List[int]] = []
    loads: List[int] = []
    alone: List[int] = []
    for row in sorted(rows, key=lambda r: lengths[r] - shared, reverse=True):
        continuation = lengths[row] - shared
        if shared + continuation > budget:
            alone.append(row)
            continue
        for index, load in enumerate(loads):
            if load + continuation <= budget:
                bins[index].append(row)
                loads[index] += continuation
                break
        else:
            bins.append([row])
            loads.append(shared + continuation)
    pieces = [CallGroup(rows=tuple(sorted(b)), shared=shared if len(b) > 1 else 0) for b in bins]
    return pieces + [_single(row) for row in alone]


def _even_pieces(rows: Sequence[int], shared: int, lengths: Sequence[int], pieces: int) -> List[CallGroup]:
    """Cut a shared group into ``pieces`` fragments of about equal length, each with its own copy of the root."""
    bins: List[List[int]] = [[] for _ in range(pieces)]
    loads = [0] * pieces
    for row in sorted(rows, key=lambda r: lengths[r], reverse=True):
        side = min(range(pieces), key=lambda i: loads[i])
        bins[side].append(row)
        loads[side] += lengths[row]
    return [CallGroup(rows=tuple(sorted(b)), shared=shared if len(b) > 1 else 0) for b in bins]


def _units(
    lengths: Sequence[int],
    prompt_groups: Optional[Sequence[Sequence[int]]],
    shared: Optional[Sequence[int]],
    budget: int,
) -> List[CallGroup]:
    n_rows = len(lengths)
    if prompt_groups is None:
        if shared is not None:
            raise ValueError("shared lengths need the prompt groups they belong to")
        return [_single(row) for row in range(n_rows)]
    if shared is None or len(shared) != len(prompt_groups):
        raise ValueError(
            f"shared lengths must give one value per prompt group, got {None if shared is None else len(shared)} "
            f"for {len(prompt_groups)} groups"
        )
    covered = sorted(int(row) for rows in prompt_groups for row in rows)
    if covered != list(range(n_rows)):
        raise ValueError(f"prompt groups must partition rows [0, {n_rows}), got {list(map(list, prompt_groups))}")
    units: List[CallGroup] = []
    for rows, n in zip(prompt_groups, shared):
        rows = sorted(int(row) for row in rows)
        n = int(n)
        if n < 0:
            raise ValueError(f"shared length must be >= 0, got {n}")
        # An all-pad row packs nothing, so it has no continuation to share a root with.
        units.extend(_single(row) for row in rows if lengths[row] == 0)
        rows = [row for row in rows if lengths[row] > 0]
        if n == 0 or len(rows) <= 1:
            units.extend(_single(row) for row in rows)
            continue
        if any(n >= lengths[row] for row in rows):
            raise ValueError(f"shared length {n} must leave every row of group {rows} a continuation token")
        units.extend(_fragments(rows, n, lengths, budget))
    # Row order, so budget ties break as ``token_budget_groups`` breaks them whatever order the groups came in.
    return sorted(units, key=lambda unit: unit.rows[0])


def _first_fit_decreasing(units: Sequence[CallGroup], lengths: Sequence[int], budget: int) -> List[List[CallGroup]]:
    """Largest unit first; a unit larger than the budget gets a call of its own. Mirrors ``token_budget_groups``.

    An all-pad row adds no tokens, so where every call is already over the budget it joins the first one rather than
    a call of its own, which would have nothing to run. That is the one place the plan differs from
    ``token_budget_groups``.
    """
    order = sorted(range(len(units)), key=lambda index: _unit_tokens(units[index], lengths), reverse=True)
    calls: List[List[CallGroup]] = []
    loads: List[int] = []
    for index in order:
        unit = units[index]
        tokens = _unit_tokens(unit, lengths)
        for call_index, load in enumerate(loads):
            if load + tokens <= budget:
                calls[call_index].append(unit)
                loads[call_index] += tokens
                break
        else:
            if tokens == 0 and calls:
                calls[0].append(unit)
            else:
                calls.append([unit])
                loads.append(tokens)
    return _sorted_calls(calls)


def _balance_to_count(units: Sequence[CallGroup], lengths: Sequence[int], count: int) -> List[List[CallGroup]]:
    """At most ``count`` calls of about equal tokens: largest unit first, into the lightest call.

    There are fewer calls only when there are fewer units with tokens; all-pad rows join the first call.
    """
    real = [unit for unit in units if _unit_tokens(unit, lengths) > 0]
    empty = [unit for unit in units if _unit_tokens(unit, lengths) == 0]
    calls: List[List[CallGroup]] = [[] for _ in range(min(count, len(real)))]
    loads = [0] * len(calls)
    for unit in sorted(real, key=lambda u: _unit_tokens(u, lengths), reverse=True):
        index = min(range(len(calls)), key=lambda i: loads[i])
        calls[index].append(unit)
        loads[index] += _unit_tokens(unit, lengths)
    calls[0].extend(empty)
    return _sorted_calls(calls)


def _balance_without_widening(units: Sequence[CallGroup], lengths: Sequence[int], count: int) -> List[List[CallGroup]]:
    """:func:`_balance_to_count`, with no call wider than the unshared rows balanced the same way.

    A whole shared group is coarse, so balancing groups can leave one call far wider than balancing rows would.
    While the widest call is wider than that, its largest shared group (else the largest anywhere) is halved, each
    half keeping its own root.
    Halving every group down to single rows gives back the unshared balance, so the loop ends.
    """
    rows = [_single(row) for row in range(len(lengths))]
    widest = max(_call_tokens(call, lengths) for call in _balance_to_count(rows, lengths, count))
    units = list(units)
    whole = {unit.rows: unit for unit in units if unit.is_shared}
    while True:
        calls = _balance_to_count(units, lengths, count)
        call = max(calls, key=lambda c: _call_tokens(c, lengths))
        shared = [unit for unit in units if unit.is_shared]
        if _call_tokens(call, lengths) <= widest or not shared:
            return _rejoined(calls, whole)
        # The widest call's own group first; a call of single rows is widened by groups placed elsewhere.
        shared = [unit for unit in call if unit.is_shared] or shared
        group = max(shared, key=lambda unit: _unit_tokens(unit, lengths))
        units.remove(group)
        units = sorted(units + _even_pieces(group.rows, group.shared, lengths, 2), key=lambda unit: unit.rows[0])


def _rejoined(calls: Sequence[Sequence[CallGroup]], whole: dict) -> List[List[CallGroup]]:
    """Pieces of one group that landed in the same call become one group again, which stores the root once."""
    owner = {row: rows for rows in whole for row in rows}
    result = []
    for call in calls:
        kept: List[CallGroup] = []
        pieces: dict = {}
        for unit in call:
            if unit.rows[0] in owner:
                pieces.setdefault(owner[unit.rows[0]], []).append(unit)
            else:
                kept.append(unit)
        for rows, parts in pieces.items():
            merged = tuple(sorted(row for part in parts for row in part.rows))
            kept.append(parts[0] if len(parts) == 1 else CallGroup(rows=merged, shared=whole[rows].shared))
        result.append(kept)
    return _sorted_calls(result)


def _first_row(units: Sequence[CallGroup]) -> int:
    return min(row for unit in units for row in unit.rows)


def _sorted_calls(calls: Sequence[Sequence[CallGroup]]) -> List[List[CallGroup]]:
    ordered = [sorted(call, key=lambda unit: unit.rows[0]) for call in calls]
    return sorted(ordered, key=_first_row)


def _split_to_count(calls: List[List[CallGroup]], lengths: Sequence[int], target: int) -> List[List[CallGroup]]:
    """Split calls until there are ``target``, as ``split_groups_to_count`` does for rows.

    The call holding the most tokens gives up its largest unit. A call with one unit that holds tokens, a shared
    group, is cut into pieces of about equal length instead, each with its own copy of the root: as many as there
    are calls still owed when no other call can split, else two. A group split again and again so comes out even
    rather than peeling a row at a time; a piece of one row is unshared.
    All-pad rows stay where they are, so no split leaves a call with no tokens to run. Splitting never raises a
    call's token count, so the budget still holds.
    """
    if target < len(calls):
        raise ValueError(f"cannot reduce {len(calls)} call(s) to {target}")

    def real_units(call: Sequence[CallGroup]) -> List[CallGroup]:
        return [unit for unit in call if _unit_tokens(unit, lengths) > 0]

    def can_split(call: Sequence[CallGroup]) -> bool:
        real = real_units(call)
        return len(real) > 1 or (len(real) == 1 and len(real[0].rows) > 1)

    result = [list(call) for call in calls]
    while len(result) < target:
        splittable = [index for index, call in enumerate(result) if can_split(call)]
        if not splittable:
            break
        source = max(splittable, key=lambda index: _call_tokens(result[index], lengths))
        call = result[source]
        real = real_units(call)
        if len(real) > 1:
            unit = max(real, key=lambda u: _unit_tokens(u, lengths))
            call.remove(unit)
            result.append([unit])
            continue
        (group,) = real
        # Alone, the group makes every call still owed at once; beside other splittable calls it makes one.
        pieces = min(len(group.rows), target - len(result) + 1) if len(splittable) == 1 else 2
        fragments = _even_pieces(group.rows, group.shared, lengths, pieces)
        call[call.index(group)] = fragments[0]
        result.extend([fragment] for fragment in fragments[1:])
    return _sorted_calls(result)


def _costliest_first(
    calls: Sequence[Sequence[CallGroup]], lengths: Sequence[int], budget: int
) -> List[List[CallGroup]]:
    """Execution order, as ``costliest_first``: per-token work plus attention, highest first; ties by first row."""

    def scaled_cost(call: Sequence[CallGroup]) -> int:
        return _call_tokens(call, lengths) * budget + _attention_cost(call, lengths)

    return sorted((list(call) for call in calls), key=lambda call: (-scaled_cost(call), _first_row(call)))


def positive_token_count(value, name: str) -> int:
    """``value`` as a positive ``int``; refuses a fractional or non-positive count rather than truncating it."""
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        count = None
    if isinstance(value, bool) or count is None or count != value or count <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return count


def plan_shard_calls(
    valid_lengths: Sequence[int],
    max_tokens_per_mb: Optional[int],
    *,
    prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    shared: Optional[Sequence[int]] = None,
    min_calls: int = 0,
    cost_scale: Optional[int] = None,
) -> List[PlannedCall]:
    """One shard's real calls, in execution order, without padding.

    ``prompt_groups`` partitions the shard's rows; ``shared[i]`` is how many valid tokens group ``i`` stores once
    (see :func:`shared_lengths`). Omit both for an unshared plan. ``min_calls`` raises the call count to a
    request-wide schedule by splitting; a shard with too little to split comes back short and is padded by
    :func:`schedule_calls`. ``max_tokens_per_mb=None`` plans ``min_calls`` calls of about equal tokens instead.
    ``cost_scale`` weighs a call's tokens against its attention when ordering calls: the budget by default, else
    the shard's tokens; :func:`plan_calls` passes one value for every shard so they order calls alike.
    """
    try:
        whole = not isinstance(min_calls, bool) and int(min_calls) == min_calls
    except (TypeError, ValueError, OverflowError):
        whole = False
    if not whole or min_calls < 0:
        raise ValueError(f"min_calls must be an integer >= 0, got {min_calls!r}")
    min_calls = int(min_calls)
    if max_tokens_per_mb is None:
        if min_calls < 1:
            raise ValueError(f"a plan without a token budget needs min_calls >= 1, got {min_calls}")
    else:
        max_tokens_per_mb = positive_token_count(max_tokens_per_mb, "max_tokens_per_mb")
    lengths = [int(length) for length in valid_lengths]
    if not lengths:
        raise ValueError("a shard with no rows has no model call; every shard of a request needs at least one row")
    if any(length < 0 for length in lengths):
        raise ValueError(f"valid lengths must be non-negative, got {lengths}")
    if not any(lengths):
        raise ValueError(f"a shard of only all-pad rows has no tokens for a model call, got lengths {lengths}")
    budget = sum(lengths) if max_tokens_per_mb is None else max_tokens_per_mb
    units = _units(lengths, prompt_groups, shared, budget)
    if max_tokens_per_mb is None:
        calls = _balance_without_widening(units, lengths, min_calls)
    else:
        calls = _first_fit_decreasing(units, lengths, budget)
    if min_calls > len(calls):
        calls = _split_to_count(calls, lengths, min_calls)
    calls = _costliest_first(calls, lengths, budget if cost_scale is None else cost_scale)
    planned = []
    for index, call in enumerate(calls):
        packed = tuple(unit for unit in call if _unit_tokens(unit, lengths) > 0)
        empty = tuple(sorted(row for unit in call if _unit_tokens(unit, lengths) == 0 for row in unit.rows))
        planned.append(
            PlannedCall(groups=packed, tokens=_call_tokens(call, lengths), source_index=index, empty_rows=empty)
        )
    covered = sorted(row for call in planned for row in call.all_rows)
    if covered != list(range(len(lengths))):
        raise ValueError(f"planned calls must partition rows [0, {len(lengths)}), got {[c.all_rows for c in planned]}")
    return planned


def schedule_calls(calls: Sequence[PlannedCall], call_count: Optional[int] = None) -> List[PlannedCall]:
    """Pad ``calls`` to ``call_count`` by repeating the last one with ``is_padding``, and mark the last as boundary.

    Every rank of a request runs the same number of calls: ZeRO reduces over the whole world and expert-parallel
    groups span data-parallel shards, so a rank that stops early leaves its peers in a collective with no partner.
    That is why a ``call_count`` below ``len(calls)``, or no calls to repeat, is refused rather than scheduled.
    """
    if not calls:
        raise ValueError("a schedule needs at least one call to repeat")
    count = len(calls) if call_count is None else positive_token_count(call_count, "call_count")
    if count < len(calls):
        raise ValueError(f"cannot schedule {len(calls)} call(s) into {count}")
    last = len(calls) - 1
    scheduled = []
    for index in range(count):
        source = calls[min(index, last)]
        scheduled.append(
            PlannedCall(
                groups=source.groups,
                tokens=source.tokens,
                source_index=min(index, last),
                is_padding=index > last,
                is_boundary=index == count - 1,
                empty_rows=source.empty_rows,
            )
        )
    return scheduled


def plan_calls(
    shard_lengths: Sequence[Sequence[int]],
    max_tokens_per_mb: Optional[int],
    *,
    shard_prompt_groups: Optional[Sequence[Optional[Sequence[Sequence[int]]]]] = None,
    shard_shared: Optional[Sequence[Optional[Sequence[int]]]] = None,
    min_calls: int = 0,
) -> List[List[PlannedCall]]:
    """Every shard's call schedule for one request: the same call count on every shard, padding where short.

    The count is the largest any shard needs on its own, or ``min_calls`` if that is more; a shard that needs fewer
    splits to reach it and pads only when it runs out of things to split. Splitting unshared rows keeps the tokens
    the same; cutting a shared group bills its root once more per piece, traded for a narrower widest call.
    ``max_tokens_per_mb=None`` gives every shard ``min_calls`` calls of about equal tokens.
    """
    n_shards = len(shard_lengths)
    if n_shards == 0:
        raise ValueError("a request needs at least one shard to plan calls for")
    groups_of = [None] * n_shards if shard_prompt_groups is None else shard_prompt_groups
    shared_of = [None] * n_shards if shard_shared is None else shard_shared
    if len(groups_of) != n_shards or len(shared_of) != n_shards:
        raise ValueError(
            f"shard_prompt_groups and shard_shared need one entry per shard, got {len(groups_of)} and {len(shared_of)}"
            f" for {n_shards} shards"
        )
    scale = (
        None
        if max_tokens_per_mb is not None
        else max((sum(map(int, lengths)) for lengths in shard_lengths), default=None)
    )
    own = [
        plan_shard_calls(
            lengths, max_tokens_per_mb, prompt_groups=groups, shared=shared, min_calls=min_calls, cost_scale=scale
        )
        for lengths, groups, shared in zip(shard_lengths, groups_of, shared_of)
    ]
    count = max([min_calls] + [len(calls) for calls in own])
    plans = []
    for lengths, groups, shared, calls in zip(shard_lengths, groups_of, shared_of, own):
        if len(calls) < count:
            calls = plan_shard_calls(
                lengths, max_tokens_per_mb, prompt_groups=groups, shared=shared, min_calls=count, cost_scale=scale
            )
        plans.append(schedule_calls(calls, count))
    return plans


def shared_lengths(
    first_weighted: Sequence[int],
    prompt_groups: Sequence[Sequence[int]],
    *,
    chunk: Optional[int] = None,
    min_shared: int = 1,
    row_lengths: Optional[Sequence[int]] = None,
) -> List[int]:
    """How many valid tokens each prompt group can store once.

    ``first_weighted[row]`` is the row's first loss-weighted position in valid-token terms (in the predict-next
    frame, ``prompt_len - 1``). A group shares the smallest ``first_weighted`` of its rows, rounded down to ``chunk``
    when the model has a GatedDeltaNet (which continues only from whole chunks), and nothing if that is below
    ``min_shared`` (e.g. a conv kernel's ``k - 1``) or the group has one row.

    A row with no loss-weighted cell reads to its end, so its ``first_weighted`` can equal its length. Pass
    ``row_lengths`` (valid tokens per row) to cap each group one short of its shortest row, as the plan requires;
    without it the caller must already have.
    """
    out = []
    for rows in prompt_groups:
        rows = list(rows)
        if len(rows) < 2:
            out.append(0)
            continue
        if row_lengths is not None:
            # An all-pad row takes no part in sharing (see ``_units``), so it neither caps nor vetoes the group.
            rows = [row for row in rows if int(row_lengths[row]) > 0]
            if len(rows) < 2:
                out.append(0)
                continue
        first = min(int(first_weighted[row]) for row in rows)
        if row_lengths is not None:
            first = min(first, min(int(row_lengths[row]) for row in rows) - 1)
        n = shared_prefix_length(max(first, 0), chunk)
        out.append(n if n >= max(min_shared, 1) else 0)
    return out
