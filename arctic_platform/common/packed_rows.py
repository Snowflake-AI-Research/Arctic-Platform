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
"""A ragged frame for a request's ``[B, S]`` row tensors: real tokens only, shared prompts once.

An RL request is a dense, padded batch, but only the real tokens matter: the padding is a fill value the receiver
can restore, and the rows of one prompt group repeat the same prompt. :func:`pack_rows` stores

* each mask (``attention_mask``, ``loss_mask``, ``response_mask``) as its runs of ones,
* ``input_ids`` as the tokens of each row's valid columns, with the leading columns that every row of a prompt group
  shares stored once (the group's *prefix*; found by comparing the rows, so it is correct for any layout),
* ``position_ids``, ``prompts`` and ``responses`` as nothing at all when they are derived from the above (``prompts``
  also when the rows were left-aligned in ``input_ids`` but not in ``prompts``: it is then padding followed by the
  first ``n`` ``input_ids`` columns, and only the per-row ``n`` is stored),
* every other ``[B, S]`` tensor (``advantages``, ``old_log_probs``, ...) over the columns of the mask that covers it
  most cheaply: one fill value for the cells outside, and the few outside cells that differ from it stored exactly,
* integer tokens as int32 when they fit.

:func:`unpack_rows` returns the dense tensors, bit for bit (the sign of a zero in the padding aside). A tensor whose
padding is mostly not one value, whose mask is not 0/1, or that is not derived as expected falls back to being sent
dense, so the frame is lossless for any input.
Nothing here depends on a backend: a client packs the same way for either, and the on-prem server and the Cortex job
each decode it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any
from typing import Optional

import torch

FORMAT = "packed-rows/1"
KEY = "__packed_rows__"

MASK_ROLES = ("attention_mask", "loss_mask", "response_mask")
# Masks a per-token tensor may be packed over, smallest first.
SUPPORT_ROLES = ("loss_mask", "response_mask", "attention_mask")
IDS_ROLE = "input_ids"
POSITIONS_ROLE = "position_ids"
GROUP_IDS_ROLE = "prompt_group_ids"
# Row tensors that are a column slice of ``input_ids`` when the client built them from it.
SLICE_ROLES = {"prompts": "left", "responses": "right"}

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_HASH_CHUNK_ROWS = 128
_FILL_SAMPLE = 65536


def is_packed(obj: Any) -> bool:
    return isinstance(obj, Mapping) and obj.get(KEY) == FORMAT


def _role(key: str) -> str:
    return key.rsplit(".", 1)[-1]


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"packed rows: unknown dtype {name!r}")
    return dtype


def _constant_outside(t: torch.Tensor, keep: torch.Tensor) -> Optional[torch.Tensor]:
    """The one value ``t`` holds at every column outside ``keep`` (a 1-element tensor), else ``None``.

    Compared by value, so the zeros a float tensor was multiplied into outside its mask (``0.0`` or ``-0.0``) count as
    one fill, restored as ``0.0``; a NaN there is not a fill. Values inside ``keep`` always travel bit for bit."""
    outside = ~keep
    flat = outside.reshape(-1)
    if not bool(flat.any()):
        return torch.zeros(1, dtype=t.dtype)
    first = int(flat.to(torch.uint8).argmax())
    fill = t.reshape(-1)[first : first + 1].clone()
    if t.dtype.is_floating_point and bool((fill == 0).all()):
        fill = torch.zeros(1, dtype=t.dtype)
    return None if bool(((t != fill) & outside).any()) else fill


def _narrow(flat: torch.Tensor) -> torch.Tensor:
    if flat.dtype == torch.int64 and flat.numel():
        if int(flat.min()) >= _INT32_MIN and int(flat.max()) <= _INT32_MAX:
            return flat.to(torch.int32)
    return flat


def _encode_runs(mask: torch.Tensor) -> dict:
    rows, width = mask.shape
    edge = torch.zeros(rows, width + 2, dtype=torch.int8)
    edge[:, 1:-1] = mask
    delta = edge[:, 1:] - edge[:, :-1]  # column j: mask[j] - mask[j - 1]
    start_rows, start_cols = (delta == 1).nonzero(as_tuple=True)
    _, end_cols = (delta == -1).nonzero(as_tuple=True)
    return {
        "rows": start_rows.to(torch.int32),
        "starts": start_cols.to(torch.int32),
        "lens": (end_cols - start_cols).to(torch.int32),
    }


def _decode_runs(spec: Mapping, rows: int, width: int) -> torch.Tensor:
    delta = torch.zeros(rows, width + 1, dtype=torch.int32)
    row = spec["rows"].long()
    start = spec["starts"].long()
    ones = torch.ones(row.shape[0], dtype=torch.int32)
    delta.index_put_((row, start), ones, accumulate=True)
    delta.index_put_((row, start + spec["lens"].long()), -ones, accumulate=True)
    return delta.cumsum(1)[:, :width] > 0


def _row_groups(ids: torch.Tensor, group_ids: Optional[torch.Tensor], prompts: Optional[torch.Tensor]) -> torch.Tensor:
    """A group label (``0..G-1``) per row. Only a hint: a wrong grouping shortens the shared prefix, never corrupts."""
    rows = ids.shape[0]
    if torch.is_tensor(group_ids) and group_ids.ndim == 1 and group_ids.shape[0] == rows:
        hashed = group_ids.long()
    elif torch.is_tensor(prompts) and prompts.ndim == 2 and prompts.shape[0] == rows and prompts.shape[1] > 0:
        weights = torch.randint(1, 2**62, (prompts.shape[1],), generator=torch.Generator().manual_seed(0))
        hashed = torch.cat(
            [(prompts[i : i + _HASH_CHUNK_ROWS].long() * weights).sum(1) for i in range(0, rows, _HASH_CHUNK_ROWS)]
        )
    else:
        hashed = torch.arange(rows)
    return torch.unique(hashed, return_inverse=True)[1]


def _group_rows(group: torch.Tensor) -> list[torch.Tensor]:
    """Each group's rows in ascending order; the first is the group's representative."""
    order = torch.argsort(group, stable=True)
    counts = torch.bincount(group).tolist()
    return list(torch.split(order, counts))


def _encode_ids(
    ids: torch.Tensor, valid: torch.Tensor, group_ids: Optional[torch.Tensor], prompts: Optional[torch.Tensor]
) -> Optional[dict]:
    fill = _constant_outside(ids, valid)
    if fill is None:
        return None
    rows, width = ids.shape
    group = _row_groups(ids, group_ids, prompts)
    members = _group_rows(group)
    prefix_len = torch.zeros(len(members), dtype=torch.int64)
    for label, group_rows in enumerate(members):
        if group_rows.numel() < 2:
            continue
        rep = group_rows[0]
        same = ((ids[group_rows] == ids[rep]) & (valid[group_rows] == valid[rep])).all(0)
        prefix_len[label] = width if bool(same.all()) else int((~same).to(torch.uint8).argmax())
    reps = torch.stack([group_rows[0] for group_rows in members])
    columns = torch.arange(width)
    suffix_mask = valid & (columns[None, :] >= prefix_len[group][:, None])
    prefix_mask = valid[reps] & (columns[None, :] < prefix_len[:, None])
    return {
        "kind": "ids",
        "dtype": _dtype_name(ids.dtype),
        "fill": fill,
        "group": group.to(torch.int32),
        "prefix_len": prefix_len.to(torch.int32),
        "prefix": _narrow(ids[reps][prefix_mask]),
        "suffix": _narrow(ids[suffix_mask]),
    }


def _decode_ids(spec: Mapping, valid: torch.Tensor) -> torch.Tensor:
    rows, width = valid.shape
    dtype = _dtype(spec["dtype"])
    group = spec["group"].long()
    prefix_len = spec["prefix_len"].long()
    members = _group_rows(group)
    reps = torch.stack([group_rows[0] for group_rows in members])
    columns = torch.arange(width)
    out = spec["fill"].to(dtype).expand(rows, width).clone()
    out[valid & (columns[None, :] >= prefix_len[group][:, None])] = spec["suffix"].to(dtype)
    prefix = spec["fill"].to(dtype).expand(len(members), width).clone()
    prefix[valid[reps] & (columns[None, :] < prefix_len[:, None])] = spec["prefix"].to(dtype)
    for label, group_rows in enumerate(members):
        length = int(prefix_len[label])
        if length:
            out[group_rows, :length] = prefix[label, :length]
    return out


def _own(value: Any) -> Any:
    """``value``, copied when it views part of a larger tensor: pickling a view (as Ray does) sends all of its
    storage, so a row shard of a split request would carry the whole request."""
    if torch.is_tensor(value) and value.untyped_storage().nbytes() > value.numel() * value.element_size():
        return value.clone()
    return value


def _first_key(tensors: Mapping[str, torch.Tensor], role: str) -> Optional[str]:
    return next((key for key in tensors if _role(key) == role), None)


def pack_rows(tensors: Mapping[str, Any]) -> dict:
    """The packed frame of a flat dict of request tensors. Keys may be namespaced (``kwargs.input_ids``): the part
    after the last dot says what the tensor is. Needs one ``input_ids`` and one ``attention_mask``, both ``[B, S]``.
    Anything that is not a 2-D tensor is carried as it is."""
    two_d = {key: value for key, value in tensors.items() if torch.is_tensor(value) and value.ndim == 2}
    mask_key = _first_key(two_d, "attention_mask")
    ids_key = _first_key(two_d, IDS_ROLE)
    if mask_key is None or ids_key is None:
        raise ValueError("packed rows need 2-D input_ids and attention_mask")
    ids = two_d[ids_key]
    if ids.shape != two_d[mask_key].shape or ids.numel() == 0:
        raise ValueError(
            f"packed rows need non-empty input_ids and attention_mask of one shape, got {tuple(ids.shape)}"
        )
    rows, width = ids.shape
    valid = two_d[mask_key] != 0
    group_key = _first_key(tensors, GROUP_IDS_ROLE)
    prompts_key = _first_key(two_d, "prompts")
    fields: dict[str, dict] = {}
    carried: dict[str, Any] = {}
    masks: dict[str, torch.Tensor] = {}

    for key, tensor in two_d.items():
        if _role(key) in MASK_ROLES and tensor.shape == (rows, width):
            masks[key] = tensor != 0
            if tensor.dtype == torch.bool or bool(((tensor == 0) | (tensor == 1)).all()):
                fields[key] = {"kind": "mask", "dtype": _dtype_name(tensor.dtype), **_encode_runs(masks[key])}
    supports = [
        key
        for role in SUPPORT_ROLES
        for key in masks
        if _role(key) == role and fields.get(key, {}).get("kind") == "mask"
    ]

    for key, value in tensors.items():
        if key in fields:
            continue
        if not (torch.is_tensor(value) and value.ndim == 2):
            carried[key] = _own(value)
            continue
        role = _role(key)
        spec: Optional[dict] = None
        if role in MASK_ROLES:
            # A mask that is not 0/1 stays as it is; readers use ``!= 0``.
            spec = {"kind": "dense", "data": _own(value)}
        elif value.shape == (rows, width):
            if role == IDS_ROLE and key == ids_key:
                spec = _encode_ids(
                    value,
                    valid,
                    tensors[group_key] if group_key else None,
                    two_d.get(prompts_key) if prompts_key else None,
                )
            elif role == IDS_ROLE and value.dtype == ids.dtype and torch.equal(value, ids):
                spec = {"kind": "alias", "of": ids_key}
            elif role == POSITIONS_ROLE and not value.dtype.is_floating_point and value.dtype != torch.bool:
                spec = _encode_positions(value, valid)
        elif role in SLICE_ROLES and value.shape[0] == rows and 0 < value.shape[1] < width:
            view = ids[:, : value.shape[1]] if SLICE_ROLES[role] == "left" else ids[:, width - value.shape[1] :]
            if value.dtype == ids.dtype and torch.equal(value, view):
                spec = {"kind": "slice", "of": ids_key, "side": SLICE_ROLES[role], "width": int(value.shape[1])}
            elif SLICE_ROLES[role] == "left":
                spec = _encode_tail(value, ids, ids_key)
        if spec is None and value.shape == (rows, width):
            spec = _encode_over_support(value, supports, masks)
        fields[key] = spec if spec is not None else {"kind": "dense", "data": _own(value)}
    return {
        KEY: FORMAT,
        "rows": rows,
        "width": width,
        "mask_key": mask_key,
        "order": list(tensors),
        "fields": fields,
        "carried": carried,
    }


def _common_outside(value: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """The most common value outside ``keep`` (estimated from a sample), as a 1-element fill. Never a NaN, and a
    zero of either sign is ``0.0``, so a fill compares by value."""
    step = max(1, value.numel() // _FILL_SAMPLE)
    sample = value.reshape(-1)[::step][~keep.reshape(-1)[::step]]
    if sample.numel() == 0:  # few cells outside: the strided sample can miss them all
        sample = value[~keep]
    if value.dtype.is_floating_point:
        sample = sample[~sample.isnan()]
    if sample.numel() == 0:
        return torch.zeros(1, dtype=value.dtype)
    candidates, counts = torch.unique(sample, return_counts=True)
    fill = candidates[counts.argmax()].reshape(1).clone()
    if value.dtype.is_floating_point and bool((fill == 0).all()):
        fill = torch.zeros(1, dtype=value.dtype)
    return fill


def _encode_tail(value: torch.Tensor, ids: torch.Tensor, ids_key: str) -> Optional[dict]:
    """``value`` (a ``prompts`` tensor) as one fill and then the first ``lens[r]`` columns of ``ids[r]``, ending at the
    last column: a prompt block whose rows were left-aligned in ``input_ids`` (the Cortex adapter does that) but not in
    ``prompts``, which keeps its padding on the left. ``None`` unless that reproduces ``value`` exactly."""
    rows, width = value.shape
    if value.dtype != ids.dtype or rows == 0:
        return None
    candidates, counts = torch.unique(value[:, 0], return_counts=True)
    fill = candidates[counts.argmax()].reshape(1).clone()
    real = value != fill
    lens = torch.where(real.any(1), width - real.to(torch.uint8).argmax(1), 0)
    offset = torch.arange(width)[None, :] - (width - lens)[:, None]
    keep = offset >= 0
    if not torch.equal(value[keep], ids[:, :width].gather(1, offset.clamp(min=0))[keep]):
        return None
    return {"kind": "tail", "of": ids_key, "width": int(width), "lens": lens.to(torch.int32), "fill": fill}


def _encode_over_support(
    value: torch.Tensor, supports: list[str], masks: Mapping[str, torch.Tensor]
) -> Optional[dict]:
    """``value`` as its cells inside the support mask that costs fewest bytes, one fill for the cells outside it, and
    the outside cells that differ from the fill stored exactly (``exceptions``: producers pad with one value but not
    always everywhere). ``None`` when that is no smaller than the dense tensor."""
    item = value.element_size()
    best: Optional[tuple[int, str, torch.Tensor, torch.Tensor]] = None
    for support in supports:
        keep = masks[support]
        fill = _common_outside(value, keep)
        index = ((value != fill) & ~keep).reshape(-1).nonzero().flatten()
        cost = int(keep.sum()) * item + index.numel() * (4 + item)
        if best is None or cost < best[0]:
            best = (cost, support, fill, index)
        if index.numel() == 0:  # supports go smallest first, so an exact fill is the cheapest that is left
            break
    if best is None or best[0] >= value.numel() * item:
        return None
    _cost, support, fill, index = best
    spec = {
        "kind": "packed",
        "support": support,
        "dtype": _dtype_name(value.dtype),
        "fill": fill,
        "data": _narrow(value[masks[support]]),
    }
    if index.numel():
        spec["exceptions"] = {"index": _narrow(index), "values": value.reshape(-1)[index]}
    return spec


def _encode_positions(positions: torch.Tensor, valid: torch.Tensor) -> Optional[dict]:
    expected = valid.to(torch.int32).cumsum(1, dtype=torch.int32) - 1
    fill = _constant_outside(positions, valid)
    if fill is None or not torch.equal(positions[valid].to(torch.int64), expected[valid].to(torch.int64)):
        return None
    return {"kind": "positions", "dtype": _dtype_name(positions.dtype), "fill": fill}


def unpack_rows(packed: Mapping[str, Any]) -> dict:
    """The dense tensors :func:`pack_rows` was given, in their order, bit for bit."""
    if not is_packed(packed):
        raise ValueError("not a packed-rows frame")
    rows, width = int(packed["rows"]), int(packed["width"])
    fields = packed["fields"]
    out: dict[str, Any] = {}
    masks: dict[str, torch.Tensor] = {}

    def mask_of(key: str) -> torch.Tensor:
        if key not in masks:
            spec = fields[key]
            masks[key] = _decode_runs(spec, rows, width) if spec["kind"] == "mask" else spec["data"] != 0
        return masks[key]

    valid = mask_of(packed["mask_key"])
    # ``input_ids`` first: the alias and slice fields read it.
    for key, spec in fields.items():
        if spec["kind"] == "ids":
            out[key] = _decode_ids(spec, valid)
    for key in packed["order"]:
        if key in out:
            continue
        if key in packed["carried"]:
            out[key] = packed["carried"][key]
            continue
        spec = fields[key]
        kind = spec["kind"]
        if kind == "mask":
            out[key] = mask_of(key).to(_dtype(spec["dtype"]))
        elif kind == "dense":
            out[key] = spec["data"]
        elif kind == "alias":
            out[key] = out[spec["of"]]
        elif kind == "slice":
            ids_of = out[spec["of"]]
            out[key] = (
                ids_of[:, : spec["width"]] if spec["side"] == "left" else ids_of[:, width - spec["width"] :]
            ).clone()
        elif kind == "tail":
            ids_of = out[spec["of"]]
            tail_width = spec["width"]
            tensor = spec["fill"].to(ids_of.dtype).expand(rows, tail_width).clone()
            offset = torch.arange(tail_width)[None, :] - (tail_width - spec["lens"].long())[:, None]
            keep = offset >= 0
            tensor[keep] = ids_of[:, :tail_width].gather(1, offset.clamp(min=0))[keep]
            out[key] = tensor
        elif kind == "positions":
            dtype = _dtype(spec["dtype"])
            tensor = spec["fill"].to(dtype).expand(rows, width).clone()
            expected = valid.to(torch.int32).cumsum(1, dtype=torch.int32) - 1
            tensor[valid] = expected[valid].to(dtype)
            out[key] = tensor
        elif kind == "packed":
            dtype = _dtype(spec["dtype"])
            tensor = spec["fill"].to(dtype).expand(rows, width).clone()
            tensor[mask_of(spec["support"])] = spec["data"].to(dtype)
            exceptions = spec.get("exceptions")
            if exceptions is not None:
                tensor.view(-1)[exceptions["index"].long()] = exceptions["values"].to(dtype)
            out[key] = tensor
        else:
            raise ValueError(f"packed rows: unknown field kind {kind!r} for {key!r}")
    return {key: out[key] for key in packed["order"]}


# ── whole requests ─────────────────────────────────────────────────────────────────────────────────────────────────
# A request body carries its row tensors in one or two sub-dicts: on-prem's ``batch``, Cortex's ``kwargs`` and
# ``context``. They are packed together, so a tensor the two share (Cortex sends ``input_ids`` in both) is stored once.
REQUEST_TENSOR_SECTIONS = ("batch", "kwargs", "context")


def pack_request(body: Mapping[str, Any]) -> dict:
    """``body`` with its row tensors replaced by one packed frame. A body without ``input_ids`` and
    ``attention_mask`` sections to pack comes back unchanged."""
    flat: dict[str, Any] = {}
    sections = [section for section in REQUEST_TENSOR_SECTIONS if isinstance(body.get(section), Mapping)]
    for section in sections:
        flat.update({f"{section}.{name}": value for name, value in body[section].items()})
    try:
        frame = pack_rows(flat)
    except ValueError:
        return dict(body)
    frame["sections"] = sections
    frame["request_order"] = list(body)
    packed = {key: value for key, value in body.items() if key not in sections}
    packed[KEY] = FORMAT
    packed["frame"] = frame
    return packed


def unpack_request(body: Mapping[str, Any]) -> dict:
    """The request :func:`pack_request` was given. A body that is not packed is returned as it is."""
    if body.get(KEY) != FORMAT:
        return dict(body)
    frame = body["frame"]
    request = {key: value for key, value in body.items() if key not in (KEY, "frame")}
    for section in frame["sections"]:
        request[section] = {}
    for name, tensor in unpack_rows(frame).items():
        section, _, key = name.partition(".")
        request[section][key] = tensor
    return {key: request[key] for key in frame["request_order"]}


ENV_REQUESTED = "ARCTIC_PACKED_REQUESTS"


def requested_by_env() -> bool | None:
    """``ARCTIC_PACKED_REQUESTS`` as a switch: True for 1, true, yes or on; False for 0, false, no or off; None when it
    is unset or anything else."""
    value = os.environ.get(ENV_REQUESTED, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return None


def resolve_requested(setting: bool | None, *, default: bool) -> bool:
    """Whether a client sends packed requests: its ``packed_requests`` setting when given, else
    ``ARCTIC_PACKED_REQUESTS``, else ``default`` (the backend's: on for Cortex, off for on-prem)."""
    if setting is not None:
        return setting
    from_env = requested_by_env()
    return default if from_env is None else from_env


ENV_VERIFY = "ARCTIC_PACKED_VERIFY"


def _same_tensor(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    """Equal in dtype, shape and bits; a zero of either sign is one value, as the frame's fill is."""
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return False
    if expected.dtype.is_floating_point:
        bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[expected.element_size()]
        actual = torch.where(actual == 0, torch.zeros_like(actual), actual).contiguous().view(bits)
        expected = torch.where(expected == 0, torch.zeros_like(expected), expected).contiguous().view(bits)
    return torch.equal(actual, expected)


def differences(actual: Any, expected: Any, path: str = "") -> list[str]:
    """Where ``actual`` is not ``expected``: tensors by :func:`_same_tensor`, dicts, lists and tuples by element."""
    if torch.is_tensor(expected):
        return [] if torch.is_tensor(actual) and _same_tensor(actual, expected) else [path or "<root>"]
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or list(actual) != list(expected):
            return [f"{path or '<root>'} (keys)"]
        return [
            d
            for key in expected
            for d in differences(actual[key], expected[key], f"{path}.{key}" if path else str(key))
        ]
    if isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            return [f"{path or '<root>'} (length)"]
        return [d for i, (a, e) in enumerate(zip(actual, expected)) for d in differences(a, e, f"{path}[{i}]")]
    return [] if actual == expected else [path or "<root>"]


def verify_enabled() -> bool:
    return os.environ.get(ENV_VERIFY, "").strip().lower() in {"1", "true", "yes", "on"}


def pack_for_wire(body: Mapping[str, Any]) -> dict:
    """:func:`pack_request`, and with ``ARCTIC_PACKED_VERIFY=1`` a check that what a server decodes is exactly ``body``:
    the packed body goes through the wire encoder and :func:`unpack_request` and must match tensor for tensor. A
    mismatch raises, so a run that would have sent the server different rows stops instead."""
    packed = pack_request(body)
    if verify_enabled() and is_packed(packed):
        from arctic_platform import wire

        problems = differences(unpack_request(wire.loads(wire.dumps(packed))), body)
        if problems:
            raise RuntimeError(f"packed request does not decode to the request it was packed from: {problems[:8]}")
    return packed


def unpack_if_packed(body: Any) -> Any:
    """The dense request ``body`` carries when it is a packed frame, else ``body`` itself: what a server calls on a
    request body so a client may send either."""
    return unpack_request(body) if is_packed(body) else body


# ── server -> worker shards ────────────────────────────────────────────────────────────────────────────────────────
def pack_shard_rows(batch: Any) -> Any:
    """A DP shard's ``batch`` as it should cross to a worker: a dict of row tensors as one packed frame, a list of
    microbatch dicts each packed, and anything without ``input_ids`` and ``attention_mask`` to pack as it is."""
    if isinstance(batch, list):
        return [pack_shard_rows(entry) for entry in batch]
    if isinstance(batch, Mapping) and not is_packed(batch):
        try:
            return pack_rows(batch)
        except ValueError:
            return batch
    return batch


def unpack_shard_rows(batch: Any) -> Any:
    """The ``batch`` :func:`pack_shard_rows` was given; any other value as it is."""
    if isinstance(batch, list):
        return [unpack_shard_rows(entry) for entry in batch]
    return unpack_rows(batch) if is_packed(batch) else batch


def pack_shard(shard: Mapping[str, Any]) -> dict:
    """A ``{"batch", "meta", "processing", ...}`` DP shard with its ``batch`` packed; the rest is shared, not copied."""
    return {**shard, "batch": pack_shard_rows(shard["batch"])}


def unpack_shard(shard: dict) -> dict:
    """The shard :func:`pack_shard` was given; a shard with nothing packed is returned as it is."""
    rows = shard.get("batch")
    unpacked = unpack_shard_rows(rows)
    return shard if unpacked is rows else {**shard, "batch": unpacked}


_FLAT_SHARD_ROWS = "__packed_shard_rows__"
_FLAT_CONTEXT = "context."


def pack_flat_shard(shard: dict) -> dict:
    """A DP shard whose tensors sit at its top level and in its ``context`` dict (the Cortex head's layout) as it should
    cross to a worker: those tensors as one packed frame. A shard without ``[B, S]`` ``input_ids`` and
    ``attention_mask`` is returned as it is."""
    context = shard.get("context") if isinstance(shard.get("context"), dict) else {}
    tensors = {key: value for key, value in shard.items() if torch.is_tensor(value)}
    tensors.update({_FLAT_CONTEXT + key: value for key, value in context.items() if torch.is_tensor(value)})
    try:
        frame = pack_rows(tensors)
    except ValueError:
        return shard
    packed = {key: value for key, value in shard.items() if key not in tensors}
    if context:
        packed["context"] = {key: value for key, value in context.items() if _FLAT_CONTEXT + key not in tensors}
    packed[_FLAT_SHARD_ROWS] = {"frame": frame, "order": list(shard), "context_order": list(context)}
    return packed


def unpack_flat_shard(shard: dict) -> dict:
    """The shard :func:`pack_flat_shard` was given, its keys in their order; any other shard as it is."""
    if _FLAT_SHARD_ROWS not in shard:
        return shard
    shard = dict(shard)
    spec = shard.pop(_FLAT_SHARD_ROWS)
    context = dict(shard.get("context") or {}) if spec["context_order"] else None
    for name, tensor in unpack_rows(spec["frame"]).items():
        if name.startswith(_FLAT_CONTEXT):
            context[name.removeprefix(_FLAT_CONTEXT)] = tensor
        else:
            shard[name] = tensor
    if context is not None:
        shard["context"] = {key: context[key] for key in spec["context_order"]}
    return {key: shard[key] for key in spec["order"]}


def tensor_nbytes(obj: Any) -> int:
    """Bytes of every tensor in a nested dict/list: what a frame costs on the wire, headers aside."""
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, Mapping):
        return sum(tensor_nbytes(value) for value in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_nbytes(value) for value in obj)
    return 0
