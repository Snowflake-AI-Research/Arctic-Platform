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
"""DeepSpeed checkpoints of expert-parallel models that convert to universal checkpoints.

DeepSpeed's MoE checkpoint writes one file per expert that ``ds_to_universal`` cannot convert. This format saves the
dense state through DeepSpeed's non-MoE path, where the rank-0 model states hold only EP rank 0's experts, and each EP
rank's experts as a plain ``{name: tensor}`` file, ``experts_ep_rank_NNN.pt``. ``convert_to_universal(expert_shards=
expert_shard_paths(...))`` lays those out as DeepSpeed's AutoEP saves them, so the checkpoint resizes to another DP size
at the same EP size.

Expert parameters are the ones DeepSpeed shards over an expert-parallel group: ``allreduce=False`` and a
``group_name``. Torch and DeepSpeed are imported lazily.

The checkpoint also records, in ``expert_parallel_layout.json``, the ZeRO DP ranks of each EP rank's
expert-data-parallel group, which hold that EP rank's expert optimizer state. ``ds_to_universal`` assumes DeepSpeed's
own expert-data-parallel layout, so a resize refuses a checkpoint whose recorded layout differs (see
``require_resizable_expert_layout``).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pickle
import re
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Any

from .universal_checkpoint import _gather
from .universal_checkpoint import _saved_model_state
from .universal_checkpoint import _world
from .universal_checkpoint import checkpoint_copy_key
from .universal_checkpoint import expert_parallel_parameter_names
from .universal_checkpoint import is_copy_leader
from .universal_checkpoint import latest_tag
from .universal_checkpoint import universal_load

logger = logging.getLogger(__name__)

EXPERT_SHARD_FMT = "experts_ep_rank_{ep_rank:03d}.pt"
_EXPERT_SHARD_RE = re.compile(r"experts_ep_rank_\d{3,}\.pt")
EXPERT_LAYOUT_FILE = "expert_parallel_layout.json"
_EXPERT_LAYOUT_VERSION = 1


def expert_shard_name(ep_rank: int) -> str:
    return EXPERT_SHARD_FMT.format(ep_rank=ep_rank)


def expert_params_and_ranks(engine) -> tuple[list[tuple[str, Any]], int, int]:
    """Expert params with this rank's ``(ep_rank, expert_data_parallel_rank)``. Raises when the model has none."""
    import deepspeed.utils.groups as ds_groups
    import torch.distributed as dist

    items = [
        (name, p)
        for name, p in engine.module.named_parameters()
        if getattr(p, "allreduce", True) is False and getattr(p, "group_name", None)
    ]
    if not items:
        raise RuntimeError("no EP-tagged expert params (allreduce=False + group_name)")
    group_name = items[0][1].group_name
    ep_rank = dist.get_rank(group=ds_groups._get_expert_parallel_group(group_name))
    edp_rank = dist.get_rank(group=ds_groups._get_expert_data_parallel_group(group_name))
    return items, ep_rank, edp_rank


def expert_data_parallel_ranks(engine) -> tuple[int, list[int]]:
    """The EP size and the sorted global ranks of this rank's expert-data-parallel group.

    A global rank is the rank's ZeRO DP rank: the expert-parallel format converts only without TP or PP.
    """
    import deepspeed.utils.groups as ds_groups
    import torch.distributed as dist

    items, _, _ = expert_params_and_ranks(engine)
    group_name = items[0][1].group_name
    ep_size = dist.get_world_size(group=ds_groups._get_expert_parallel_group(group_name))
    edp_group = ds_groups._get_expert_data_parallel_group(group_name)
    return ep_size, sorted(dist.get_process_group_ranks(edp_group))


def expert_layout(ep_size: int, groups: Sequence[Sequence[int]]) -> dict:
    """The content of ``expert_parallel_layout.json``: ``groups[r]`` holds EP rank ``r``'s ZeRO DP ranks."""
    return {
        "format_version": _EXPERT_LAYOUT_VERSION,
        "ep_size": ep_size,
        "expert_data_parallel_ranks": [sorted(ranks) for ranks in groups],
    }


def _write_expert_layout(tag_dir: str, layout: dict, rank: int) -> None:
    path = os.path.join(tag_dir, EXPERT_LAYOUT_FILE)
    # The writers of every EP rank may share the directory, so each stages its own file.
    partial = f"{path}.{rank}.partial"
    try:
        with open(partial, "w", encoding="utf-8") as f:
            json.dump(layout, f)
        os.replace(partial, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(partial)
        raise


def _layout_groups(layout: Any) -> list[list[int]] | None:
    """The recorded groups of a well-formed layout, else ``None``."""
    if not isinstance(layout, dict) or layout.get("format_version") != _EXPERT_LAYOUT_VERSION:
        return None
    ep_size, groups = layout.get("ep_size"), layout.get("expert_data_parallel_ranks")
    if not isinstance(ep_size, int) or isinstance(ep_size, bool) or ep_size < 1:
        return None
    if not isinstance(groups, list) or len(groups) != ep_size:
        return None
    for ranks in groups:
        if not isinstance(ranks, list) or not ranks:
            return None
        if not all(isinstance(r, int) and not isinstance(r, bool) for r in ranks):
            return None
    return [sorted(ranks) for ranks in groups]


def require_resizable_expert_layout(tag_dir: str, dp_size: int) -> None:
    """Raise unless the layout recorded under ``tag_dir`` is the one ``ds_to_universal`` reads at ``dp_size``.

    The converter takes EP rank ``r``'s expert fragments from the ZeRO DP ranks of DeepSpeed's expert-data-parallel
    layout, chosen by the checkpoint's ``use_data_before_expert_parallelism``. A checkpoint whose expert-data-parallel
    groups are other ranks, as on a mesh that strides expert parallelism over sequence parallelism, would convert
    into scrambled expert masters and moments.
    """
    from deepspeed.checkpoint.autoep_universal import _autoep_zero12_dp_ranks

    path = os.path.join(tag_dir, EXPERT_LAYOUT_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            layout = json.load(f)
    except FileNotFoundError:
        raise RuntimeError(
            f"{tag_dir!r} has no {EXPERT_LAYOUT_FILE}: it was saved before expert-parallel checkpoints recorded "
            "their layout. Save it once with this version to load it at another DP size."
        ) from None
    except (OSError, ValueError) as e:
        raise RuntimeError(f"{path!r} is malformed: {e}") from e
    groups = _layout_groups(layout)
    if groups is None:
        raise RuntimeError(f"{path!r} is malformed: {layout!r}")
    state = _saved_model_state(tag_dir)
    ds_config = state.get("ds_config", {}) if state is not None else None
    data_before_expert = (
        ds_config.get("use_data_before_expert_parallelism", False) if isinstance(ds_config, dict) else None
    )
    if not isinstance(data_before_expert, bool):
        raise RuntimeError(f"{tag_dir!r} records no boolean use_data_before_expert_parallelism in its model states")
    ep_size = len(groups)
    expected = [list(_autoep_zero12_dp_ranks(r, dp_size, ep_size, data_before_expert)) for r in range(ep_size)]
    if groups != expected:
        raise RuntimeError(
            f"{tag_dir!r} was saved with expert-data-parallel groups {groups} (the ZeRO DP ranks of each EP rank), "
            f"but ds_to_universal reads them as {expected} at DP size {dp_size} with "
            f"use_data_before_expert_parallelism={data_before_expert}; this expert-parallel layout is not "
            "resizable yet."
        )


def has_expert_shards(tag_dir: str) -> bool:
    """Whether ``tag_dir`` was saved in this format rather than DeepSpeed's own MoE format."""
    if not os.path.isdir(tag_dir):
        return False
    with os.scandir(tag_dir) as entries:
        return any(_EXPERT_SHARD_RE.fullmatch(entry.name) for entry in entries)


def expert_shard_paths(engine, tag_dir: str) -> list[str]:
    """Each EP rank's expert file under ``tag_dir``, in EP rank order; raises unless the job runs at the saved EP size."""
    import deepspeed.utils.groups as ds_groups
    import torch.distributed as dist

    items, _, _ = expert_params_and_ranks(engine)
    ep_size = dist.get_world_size(group=ds_groups._get_expert_parallel_group(items[0][1].group_name))
    saved = sorted(name for name in os.listdir(tag_dir) if _EXPERT_SHARD_RE.fullmatch(name))
    expected = [expert_shard_name(r) for r in range(len(saved))]
    if saved != expected:
        raise RuntimeError(f"expert shards under {tag_dir!r} are {saved}, expected {expected}")
    if len(saved) != ep_size:
        raise RuntimeError(
            f"checkpoint was saved at ep_size {len(saved)} but this job runs at ep_size {ep_size}; "
            "a universal-checkpoint resize keeps the expert-parallel size"
        )
    return [os.path.join(tag_dir, name) for name in saved]


@contextlib.contextmanager
def non_moe_checkpoint(engine) -> Iterator[None]:
    """Save or load through DeepSpeed's dense path, which leaves the experts to the per-EP-rank files."""
    saved = engine.has_moe_layers
    engine.has_moe_layers = False
    try:
        yield
    finally:
        engine.has_moe_layers = saved


@contextlib.contextmanager
def keep_local_expert_params(engine) -> Iterator[None]:
    """Leave EP-sharded params to the expert files during the dense model-states load.

    The rank-0 model states hold rank 0's shard of each, which another rank's shard need not match in shape (DeepSeek
    V4.1's engram embedding splits its rows unevenly), so each entry is loaded as the rank's own tensor.
    """
    from deepspeed.checkpoint.constants import FROZEN_PARAM_FRAGMENTS

    items, _, _ = expert_params_and_ranks(engine)
    local = {name: p.data for name, p in items}
    # Model-states keys drop wrapper segments (``_checkpoint_wrapped_module.``) that parameter names keep.
    expert_ids = {id(p) for _, p in items}
    local.update((key, t.data) for key, t in engine.module.state_dict(keep_vars=True).items() if id(t) in expert_ids)
    old_load = engine.load_module_state_dict

    def _load_dense_only(checkpoint, *args, **kwargs):
        checkpoint = dict(checkpoint)
        for key in ("module", FROZEN_PARAM_FRAGMENTS):
            saved = checkpoint.get(key)
            if saved is not None:
                checkpoint[key] = {name: local.get(name, t) for name, t in saved.items()}
        return old_load(checkpoint, *args, **kwargs)

    engine.load_module_state_dict = _load_dense_only
    try:
        yield
    finally:
        engine.load_module_state_dict = old_load


def save_expert_shards(engine, tag_dir: str) -> None:
    """Write this EP rank's experts and the expert-parallel layout to ``tag_dir``. Collective.

    Expert-data-parallel replicas match, so each EP rank's file is written once per copy of the checkpoint
    directory: by its lowest rank, or under ``engine.use_node_local_storage()`` by its lowest rank on each node, so
    that every node's copy holds the expert files its ranks load. Every writer also writes
    ``expert_parallel_layout.json``, with the same content.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    items, ep_rank, _ = expert_params_and_ranks(engine)
    ep_size, edp_ranks = expert_data_parallel_ranks(engine)
    rank, _ = _world()
    entries = _gather((ep_rank, edp_ranks, checkpoint_copy_key(engine.use_node_local_storage())))
    if not is_copy_leader([(entry_ep_rank, key) for entry_ep_rank, _, key in entries], rank):
        return
    groups = {entry_ep_rank: ranks for entry_ep_rank, ranks, _ in entries}
    os.makedirs(tag_dir, exist_ok=True)
    path = os.path.join(tag_dir, expert_shard_name(ep_rank))
    partial = path + ".partial"
    # The shard is a plain ``{name: tensor}`` dict with one standalone CPU storage per tensor. Writing it must
    # neither stage every local expert on the host (``.cpu()`` on every parameter) nor write whole ZeRO flat
    # buffers (``torch.save`` of the parameters: each bf16 ``.data`` is a view of a per-group flat buffer, and
    # torch.save copies and writes every backing storage whole). The archive is laid out first from never-written
    # fake CPU tensors without allocating their storage: real empty tensors are filled under deterministic mode
    # and would materialize every local expert on the host. Each parameter is then copied to the host alone at its
    # slot, written there, flushed to disk and dropped from the page cache before the next one, so each rank holds at
    # most one tensor in anonymous memory and one tensor of dirty pages.
    # An exception removes ``.partial``; a kill (an OOM killer's SIGKILL) can leave it behind, but the final name only
    # ever appears, by rename, on a complete shard.
    try:
        with FakeTensorMode():
            layout = {name: torch.empty(p.shape, dtype=p.dtype, device="cpu") for name, p in items}
        with torch.serialization.skip_data(materialize_fake_tensors=True):
            torch.save(layout, partial)
        del layout
        offsets = _shard_slot_offsets(partial)
        fd = os.open(partial, os.O_WRONLY)
        try:
            for name, p in items:
                host = p.data.detach().contiguous().view(-1).view(torch.uint8).cpu()
                data = memoryview(host.numpy())
                offset, size = offsets[name]
                if len(data) != size:
                    raise RuntimeError(f"expert shard slot for {name!r} holds {size} bytes, not {len(data)}")
                written = 0
                while written < len(data):
                    written += os.pwrite(fd, data[written:], offset + written)
                os.fdatasync(fd)
                os.posix_fadvise(fd, offset, len(data), os.POSIX_FADV_DONTNEED)
                del data, host
        finally:
            os.close(fd)
        os.replace(partial, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(partial)
        raise
    _write_expert_layout(tag_dir, expert_layout(ep_size, [groups[r] for r in range(ep_size)]), rank)
    logger.info("saved %d expert params (ep_rank=%d) to %s", len(items), ep_rank, path)


def load_expert_shards(engine, tag_dir: str) -> None:
    """Copy this EP rank's experts from its file under ``tag_dir`` into the module."""
    import struct
    import zipfile

    import torch

    items, ep_rank, _ = expert_params_and_ranks(engine)
    path = os.path.join(tag_dir, expert_shard_name(ep_rank))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing expert shard {path!r} for EP rank {ep_rank}")
    # The shard is a plain ``{name: tensor}`` dict. It may come from storage someone else controls: a full unpickle
    # would run whatever a tampered shard names in every GPU worker on resume, so the archive is opened only by the
    # restricted weights-only unpickler. Never fall back. Any plain dict ``torch.save`` writes loads: standalone
    # storages as save_expert_shards writes them, and tensors that share a storage, stride through it or occupy part of
    # it, as a direct ``torch.save`` of tensors writes them. Every rank of a node resumes at once, so the shard must not
    # be read into host memory whole: the archive is opened mapped for each tensor's dtype, layout and storage record
    # only. Each record that backs a needed expert is then read alone, copied into every parameter it backs and dropped
    # from the page cache before the next one; records that back no needed expert are not read. Each rank holds at most
    # one storage record in anonymous memory (one tensor when storages are standalone) and leaves no shard pages
    # cached. Ranks with the same ep_rank on a node (expert-data-parallel replicas) read one shard file, so after
    # DONTNEED a later reader re-reads its records from disk, a cost only when expert data parallelism is above one. A
    # mapped ``torch.load`` reads only zip archives, which is what ``torch.save`` writes; anything else is refused.
    if not zipfile.is_zipfile(path):
        raise RuntimeError(f"expert shard {path!r} is corrupt or not a plain tensor dict (not a zip archive)")
    try:
        shard = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except pickle.UnpicklingError as e:
        raise RuntimeError(
            f"expert shard {path!r} is corrupt or not a plain tensor dict (refused by the weights-only loader): {e}"
        ) from e
    if not isinstance(shard, dict):
        raise TypeError(f"expert shard {path!r} holds {type(shard).__name__}, expected a dict")
    layout = {}
    for name, _ in items:
        if name not in shard:
            raise KeyError(f"expert param {name!r} absent from {path!r}")
        t = shard[name]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"expert param {name!r} in {path!r} holds {type(t).__name__}, expected a tensor")
        layout[name] = (t.dtype, t.shape, t.stride(), t.storage_offset())
    shard = t = None  # the mapping is released before any record is read
    try:
        records = _shard_slot_offsets(path)
    except (zipfile.BadZipFile, struct.error, KeyError, RuntimeError) as e:
        raise RuntimeError(
            f"expert shard {path!r} is corrupt or not a plain tensor dict "
            f"(its zip directory does not locate its tensor storages): {e}"
        ) from e
    backed: dict[tuple[int, int], list] = {}
    for name, p in items:
        backed.setdefault(records[name], []).append((name, p))
    fd = os.open(path, os.O_RDONLY)
    try:
        with torch.no_grad():
            for (offset, size), params in sorted(backed.items()):
                host = torch.empty(size, dtype=torch.uint8)
                data = memoryview(host.numpy())
                read = 0
                while read < size:
                    n = os.preadv(fd, [data[read:]], offset + read)
                    if n == 0:
                        raise RuntimeError(f"expert shard {path!r} ends inside the storage record of {params[0][0]!r}")
                    read += n
                for name, p in params:
                    dtype, shape, stride, storage_offset = layout[name]
                    try:
                        tensor = host.view(dtype).as_strided(shape, stride, storage_offset)
                    except RuntimeError as e:
                        raise RuntimeError(
                            f"expert shard {path!r} does not hold {name!r} ({dtype}, shape {tuple(shape)}, "
                            f"stride {stride}, storage offset {storage_offset}) inside its {size}-byte storage "
                            f"record: {e}"
                        ) from e
                    p.data.copy_(tensor.to(device=p.data.device, dtype=p.data.dtype))
                    del tensor
                os.posix_fadvise(fd, offset, size, os.POSIX_FADV_DONTNEED)
                del data, host
    finally:
        os.close(fd)
    logger.info("loaded %d expert params (ep_rank=%d) from %s", len(items), ep_rank, path)


def _shard_slot_offsets(path: str) -> dict:
    """File offset and size of the storage record that holds each tensor's bytes in a ``torch.save`` shard.

    The saver locates slots in the layout it writes under ``torch.serialization.skip_data``, where every placeholder
    has its own storage, so each name's record is that tensor's own slot. The loader locates the records of a finished
    shard, whose tensors may share a storage or occupy part of one. A read-only mapped load places each distinct
    storage at the mapping's base plus its record offset; the zip directory gives each record's offset and size.
    Pairing the two by address assumes nothing about how ``torch.save`` names its records. A record that the directory
    declares past the end of the file is refused, so no caller sizes a buffer or a write from it.
    """
    import struct
    import zipfile

    import torch

    slots = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    records = []
    with zipfile.ZipFile(path) as archive, open(path, "rb") as raw:
        file_size = os.fstat(raw.fileno()).st_size
        for info in archive.infolist():
            if re.search(r"/data/\d+$", info.filename):
                raw.seek(info.header_offset + 26)
                name_len, extra_len = struct.unpack("<HH", raw.read(4))
                offset = info.header_offset + 30 + name_len + extra_len
                if offset + info.file_size > file_size:
                    raise RuntimeError(
                        f"expert shard record {info.filename!r} at byte {offset} declares {info.file_size} bytes, "
                        f"past the end of the {file_size}-byte file"
                    )
                records.append((offset, info.file_size))
    records.sort()
    tensors = [(name, t) for name, t in slots.items() if isinstance(t, torch.Tensor)]
    storages = {}
    for name, t in tensors:
        storages.setdefault(t.untyped_storage().data_ptr(), (name, t.untyped_storage()))
    storages = sorted(storages.items(), key=lambda item: item[0])
    if len(storages) != len(records):
        raise RuntimeError(f"expert shard layout has {len(records)} data records for {len(storages)} storages")
    base = storages[0][0] - records[0][0] if storages else 0
    placed = {}
    for (address, (name, storage)), (offset, size) in zip(storages, records):
        if address - offset != base or storage.nbytes() != size:
            raise RuntimeError(f"expert shard layout does not place the storage of {name!r} at a record of its size")
        placed[address] = (offset, size)
    return {name: placed[t.untyped_storage().data_ptr()] for name, t in tensors}


def resolve_tag(load_dir: str, tag: str | None) -> str:
    """``tag``, or the one DeepSpeed's ``latest`` marker under ``load_dir`` names; raises when there is neither."""
    if tag is not None:
        return tag
    latest = os.path.join(load_dir, "latest")
    if not os.path.isfile(latest):
        raise RuntimeError(f"no tag given and no 'latest' marker at {latest!r}")
    with open(latest, encoding="utf-8") as f:
        return f.read().strip()


def save_expert_parallel_checkpoint(engine, save_dir: str, tag: str | None = None, **save_kwargs) -> str:
    """``engine.save_checkpoint`` in this format; returns the tag. Collective.

    ``tag=None`` saves as ``global_step<N>``, as DeepSpeed does.
    """
    tag = tag if tag is not None else f"global_step{engine.global_steps}"
    with non_moe_checkpoint(engine):
        engine.save_checkpoint(save_dir, tag=tag, **save_kwargs)
    save_expert_shards(engine, os.path.join(save_dir, tag))
    return tag


def load_expert_parallel_checkpoint(
    engine,
    load_dir: str,
    tag: str | None = None,
    *,
    universal: bool = False,
    load_module_only: bool = False,
    load_optimizer_states: bool = True,
    load_lr_scheduler_states: bool | None = None,
    custom_load_fn=None,
):
    """``engine.load_checkpoint`` for a checkpoint in this format; returns what it returns. Collective.

    ``universal``: ``load_dir/tag`` is a universal copy converted with ``expert_shard_paths``. It holds every expert's
    fp32 master; DeepSpeed hands each EP rank its contiguous block and rewrites the bf16 experts from it, so no expert
    file is read. Otherwise this rank's experts come from its file, which holds weights, not optimizer state, so it is
    read for a module-only load too. ``load_lr_scheduler_states`` defaults to a full (not module-only) optimizer load.
    A universal load cannot be module-only: it would leave the experts at their initial values. ``custom_load_fn``
    replaces DeepSpeed's module-state load on a non-universal load, as in ``engine.load_checkpoint``.
    """
    if universal and load_module_only:
        raise ValueError(
            "a universal load restores the experts from their fp32 masters, which a module-only load skips; load a "
            "module-only checkpoint without universal=True"
        )
    if universal and custom_load_fn is not None:
        raise ValueError("a universal load reads no module state, so it takes no custom_load_fn")
    if load_lr_scheduler_states is None:
        load_lr_scheduler_states = load_optimizer_states and not load_module_only
    tag = resolve_tag(load_dir, tag)
    if universal:
        with universal_load(engine), non_moe_checkpoint(engine), keep_local_expert_params(engine):
            return engine.load_checkpoint(
                load_dir,
                tag=tag,
                load_optimizer_states=load_optimizer_states,
                load_lr_scheduler_states=load_lr_scheduler_states,
            )
    with non_moe_checkpoint(engine), keep_local_expert_params(engine):
        result = engine.load_checkpoint(
            load_dir,
            tag=tag,
            load_module_only=load_module_only,
            load_optimizer_states=load_optimizer_states,
            load_lr_scheduler_states=load_lr_scheduler_states,
            **({"custom_load_fn": custom_load_fn} if custom_load_fn is not None else {}),
        )
    if result[0] is None:
        return result
    load_expert_shards(engine, os.path.join(load_dir, tag))
    # A module-only load reinitializes the optimizer, and DeepSpeed refreshes its fp32 masters from the module inside
    # load_checkpoint, before the experts above were loaded. Refresh again, or the first step's master-to-bf16 copy
    # would put the experts back to their initial values. A full load restores the masters from the optimizer shards.
    if load_module_only:
        engine.optimizer.refresh_fp32_params()
    return result


def load_deepspeed_checkpoint(
    engine, load_dir: str, tag: str | None = None, *, universal: bool = False, **load_kwargs
):
    """``engine.load_checkpoint`` for a checkpoint in DeepSpeed's own format or in this one. Collective.

    ``universal``: ``load_dir/tag`` is a universal copy, which an expert-parallel engine loads as this format's. Otherwise
    the format is that of the files under the tag. Returns what ``engine.load_checkpoint`` returns.
    """
    if universal:
        if expert_parallel_parameter_names(engine.module):
            return load_expert_parallel_checkpoint(engine, load_dir, tag, universal=True, **load_kwargs)
        with universal_load(engine):
            return engine.load_checkpoint(load_dir, tag, **load_kwargs)
    resolved = tag if tag is not None else latest_tag(load_dir)
    if resolved is not None and has_expert_shards(os.path.join(load_dir, resolved)):
        return load_expert_parallel_checkpoint(engine, load_dir, resolved, **load_kwargs)
    return engine.load_checkpoint(load_dir, tag, **load_kwargs)
