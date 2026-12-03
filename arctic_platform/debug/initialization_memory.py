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


"""Read-only native model and checkpoint-destination metadata; no capacity admission."""

from __future__ import annotations

import math
from typing import Any
from typing import Sequence


def _nonnegative_integer(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def tensor_storage_bytes(shape: Sequence[int], itemsize: int) -> int:
    """Bytes of a complete storage shape, not a view or a checkpoint file."""
    if _nonnegative_integer(itemsize, "itemsize") == 0:
        raise ValueError("itemsize must be positive")
    return math.prod(_nonnegative_integer(dim, "dimension") for dim in shape) * itemsize


def observe_native_model_inventory(
    model, *, retained_objects: list | None = None, checkpoint_destinations: dict | None = None
) -> dict:
    """Read registered metadata without materialization or admission.

    For before/after comparison, keep one ``retained_objects`` list alive through
    both calls and the intervening callback. Its references prevent identity
    reuse; the returned JSON contains only process-local identities and metadata.

    An optional flat ``checkpoint_destinations`` dictionary is observed using
    the same storage ledger. Detached destination objects can share model
    backing storage; this observation does not prove destination completeness.
    """
    import torch
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor import Partial
    from torch.distributed.tensor import Replicate
    from torch.distributed.tensor import Shard

    if not isinstance(model, torch.nn.Module):
        raise ValueError("actual torch module required for native inventory")
    if retained_objects is not None and type(retained_objects) is not list:
        raise ValueError("ordinary retained_objects list required")
    if checkpoint_destinations is not None and type(checkpoint_destinations) is not dict:
        raise ValueError("ordinary checkpoint_destinations dictionary required")
    checkpoint_items = () if checkpoint_destinations is None else tuple(checkpoint_destinations.items())
    if any(type(name) is not str or not name for name, _ in checkpoint_items):
        raise ValueError("named checkpoint destination tensors required")

    retained = [] if retained_objects is None else retained_objects
    retained_ids = {id(value) for value in retained}
    storage_ids = {}
    storages: list[dict] = []
    registrations, modules, empty = [], [], []
    parameters: list[dict] = []
    buffers: list[dict] = []

    def class_identity(value):
        cls = type(value)
        return {"module": cls.__module__, "qualname": cls.__qualname__}

    def object_identity(value, kind):
        key = id(value)
        if key not in retained_ids:
            retained_ids.add(key)
            retained.append(value)
        return f"{kind}:{key:x}"

    def tensor_metadata(tensor):
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter, DTensor):
            raise ValueError("unsupported native tensor subclass")
        if tensor.layout != torch.strided or tensor.is_quantized or tensor.is_nested:
            raise ValueError("unsupported native tensor layout")
        shape, stride = list(tensor.shape), list(tensor.stride())
        if any(type(value) is not int or value < 0 for value in (*shape, *stride)):
            raise ValueError("concrete native tensor shape and stride required")
        row = {
            "object_id": object_identity(tensor, "tensor"),
            "class": class_identity(tensor),
            "dtype": str(tensor.dtype),
            "shape": shape,
            "stride": stride,
            "device": str(tensor.device),
            "requires_grad": tensor.requires_grad,
            "element_size": tensor.element_size(),
            "logical_bytes": tensor_storage_bytes(shape, tensor.element_size()),
            "storage": None,
            "dtensor": None,
        }
        if type(tensor) is DTensor:
            mesh = tensor.device_mesh
            if type(mesh) is not DeviceMesh:
                raise ValueError("actual CPU device-mesh membership metadata required")
            members = mesh.mesh
            if (
                type(members) is not torch.Tensor
                or members.device.type != "cpu"
                or members.dtype not in (torch.int32, torch.int64)
                or members.layout != torch.strided
                or type(mesh.device_type) is not str
                or (
                    mesh.mesh_dim_names is not None
                    and (
                        type(mesh.mesh_dim_names) is not tuple
                        or any(type(name) is not str for name in mesh.mesh_dim_names)
                    )
                )
            ):
                raise ValueError("actual CPU device-mesh membership metadata required")
            placements = []
            for placement in tensor.placements:
                placement_id = object_identity(placement, "placement")
                if type(placement) is Shard:
                    if type(placement.dim) is not int or not -len(shape) <= placement.dim < len(shape):
                        raise ValueError("concrete native DTensor shard dimension required")
                    placements.append({"object_id": placement_id, "kind": "Shard", "dim": placement.dim})
                elif type(placement) is Replicate:
                    placements.append({"object_id": placement_id, "kind": "Replicate"})
                elif type(placement) is Partial and type(placement.reduce_op) is str:
                    placements.append({"object_id": placement_id, "kind": "Partial", "reduce_op": placement.reduce_op})
                else:
                    raise ValueError("unsupported native DTensor placement")
            if len(placements) != members.ndim:
                raise ValueError("native mesh and placements differ")
            local = tensor._local_tensor
            if type(local) not in (torch.Tensor, torch.nn.Parameter):
                raise ValueError("unsupported native DTensor local tensor")
            row["dtensor"] = {
                "spec_id": object_identity(tensor._spec, "spec"),
                "mesh": {
                    "object_id": object_identity(mesh, "mesh"),
                    "device_type": mesh.device_type,
                    "shape": list(members.shape),
                    "members": members.tolist(),
                    "dim_names": None if mesh.mesh_dim_names is None else list(mesh.mesh_dim_names),
                },
                "placements": placements,
                "local": tensor_metadata(local),
            }
        elif not tensor.is_meta:
            storage = tensor.untyped_storage()
            key = (str(storage.device), storage._cdata)
            storage_id = f"storage:{storage._cdata:x}"
            object_identity(storage, "storage_wrapper")
            if key not in storage_ids:
                storage_ids[key] = len(storages)
                storages.append({"storage_id": storage_id, "device": str(storage.device), "nbytes": storage.nbytes()})
            elif storages[storage_ids[key]]["nbytes"] != storage.nbytes():
                raise ValueError("native backing storage changed during inventory")
            offset = tensor.storage_offset()
            row["storage"] = {
                "storage_id": storage_id,
                "offset_elements": offset,
                "offset_bytes": offset * tensor.element_size(),
                "nbytes": storage.nbytes(),
            }
        return row

    # Walk registrations directly so custom enumeration cannot drop aliases or buffers.
    pending: list[tuple[str, Any, frozenset[int]]] = [("", model, frozenset())]
    while pending:
        prefix, module, ancestors = pending.pop()
        if not isinstance(module, torch.nn.Module) or id(module) in ancestors:
            raise ValueError("unsupported or cyclic native module registration")
        state = object.__getattribute__(module, "__dict__")
        tables = tuple(state.get(name) for name in ("_parameters", "_buffers", "_modules"))
        nonpersistent = state.get("_non_persistent_buffers_set")
        if any(type(table) is not dict for table in tables) or type(nonpersistent) is not set:
            raise ValueError("ordinary native registration dictionaries required")
        if not nonpersistent <= tables[1].keys():
            raise ValueError("nonpersistent native buffer registration differs")
        owner_id = object_identity(module, "module")
        modules.append({"name": prefix[:-1], "object_id": owner_id, "class": class_identity(module)})
        for table in (*tables, nonpersistent):
            object_identity(table, "registration")
        captured = tuple(tuple(table.items()) for table in tables)
        registrations.append((module, tables, captured, nonpersistent, frozenset(nonpersistent)))
        for kind, items, destination in (
            ("parameter", captured[0], parameters),
            ("buffer", captured[1], buffers),
        ):
            for name, tensor in items:
                if type(name) is not str or not name or "." in name:
                    raise ValueError("ordinary native registration name required")
                row = {
                    "name": prefix + name,
                    "owner_id": owner_id,
                    "owner_class": class_identity(module),
                    "persistent": None if kind == "parameter" else name not in nonpersistent,
                }
                if tensor is None:
                    empty.append({"kind": kind, **row})
                else:
                    destination.append({**row, "tensor": tensor_metadata(tensor)})
        for name, child in reversed(captured[2]):
            if type(name) is not str or not name or "." in name:
                raise ValueError("ordinary native module registration name required")
            if child is not None:
                pending.append((prefix + name + ".", child, ancestors | {id(module)}))

    destinations = {}
    if checkpoint_destinations is not None:
        object_identity(checkpoint_destinations, "checkpoint_destinations")
        destinations = {name: tensor_metadata(tensor) for name, tensor in checkpoint_items}
        after = tuple(checkpoint_destinations.items())
        if len(after) != len(checkpoint_items) or any(
            name != prior_name or value is not prior_value
            for (name, value), (prior_name, prior_value) in zip(after, checkpoint_items, strict=True)
        ):
            raise ValueError("checkpoint destinations changed during inventory")

    for module, tables, captured, nonpersistent, names in registrations:
        state = object.__getattribute__(module, "__dict__")
        if (
            any(state.get(name) is not table for name, table in zip(("_parameters", "_buffers", "_modules"), tables))
            or state.get("_non_persistent_buffers_set") is not nonpersistent
            or nonpersistent != names
        ):
            raise ValueError("native registrations changed during inventory")
        for table, before in zip(tables, captured, strict=True):
            after = tuple(table.items())
            if len(after) != len(before) or any(
                name != prior_name or value is not prior_value
                for (name, value), (prior_name, prior_value) in zip(after, before, strict=True)
            ):
                raise ValueError("native registrations changed during inventory")
    observed = {
        "model_class": class_identity(model),
        "modules": modules,
        "parameters": parameters,
        "buffers": buffers,
        "storages": storages,
        "empty_registrations": empty,
        "alias_identity_scope": "process-local",
        "snapshot_only": True,
        "capacity_admitted": False,
        "runtime_admitted": False,
    }
    if checkpoint_destinations is not None:
        observed["checkpoint_destinations"] = destinations
    return observed
