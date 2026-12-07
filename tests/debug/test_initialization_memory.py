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


"""Read-only native tensor metadata; no model loading or capacity admission."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def memory():
    from arctic_platform.debug import initialization_memory

    return initialization_memory


def test_library_import_and_arithmetic_need_no_training_dependencies():
    script = """
import importlib.abc
import sys

sys.path.insert(0, sys.argv[1])
blocked = (
    "torch",
    "deepspeed",
    "transformers",
    "arctic_platform.model",
    "arctic_platform.debug.training",
    "arctic_platform.debug.lora",
)

class NoTrainingImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise AssertionError("eager training import: " + fullname)

sys.meta_path.insert(0, NoTrainingImports())
from arctic_platform.debug import initialization_memory as memory

assert memory.tensor_storage_bytes((3, 4), 2) == 24
assert callable(memory.observe_native_model_inventory)
assert not any(
    loaded == name or loaded.startswith(name + ".")
    for name in blocked
    for loaded in sys.modules
)
print(memory.__file__)
"""
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(root)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert Path(result.stdout.strip()) == root / "arctic_platform/debug/initialization_memory.py"
    assert result.stderr == ""


@pytest.mark.parametrize("shape,itemsize,expected", [((), 2, 2), ((0, 16), 2, 0), ((3, 4), 1, 12)])
def test_complete_storage_shape_arithmetic(memory, shape, itemsize, expected):
    assert memory.tensor_storage_bytes(shape, itemsize) == expected


@pytest.mark.parametrize("shape,itemsize", [((True,), 2), ((-1,), 2), ((1.5,), 2), ((2,), 0), ((2,), True)])
def test_invalid_storage_metadata_is_rejected(memory, shape, itemsize):
    with pytest.raises(ValueError):
        memory.tensor_storage_bytes(shape, itemsize)


def test_native_model_inventory_keeps_duplicate_paths_buffers_and_complete_view_storage(memory):
    import torch

    model = torch.nn.Module()
    base = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    model.weight = torch.nn.Parameter(base)
    model.tied = model.weight
    model.view = torch.nn.Parameter(base[1:3, 1::2], requires_grad=False)
    model.register_buffer("running", torch.zeros(3, dtype=torch.float64))
    model.register_buffer("scratch", torch.zeros(2, dtype=torch.int64), persistent=False)
    model.register_buffer("missing", None, persistent=False)
    model.register_parameter("missing_parameter", None)
    child = torch.nn.Module()
    child.shared = model.weight
    model.left = child
    model.right = child
    before = base.clone()

    observed = memory.observe_native_model_inventory(model)
    parameters = {row["name"]: row["tensor"] for row in observed["parameters"]}
    assert set(parameters) == {"weight", "tied", "view", "left.shared", "right.shared"}
    assert all(
        parameters[name]["object_id"] == parameters["weight"]["object_id"]
        for name in ("tied", "left.shared", "right.shared")
    )
    assert parameters["view"]["object_id"] != parameters["weight"]["object_id"]
    assert parameters["view"]["shape"] == [2, 2] and parameters["view"]["stride"] == [5, 2]
    assert parameters["view"]["requires_grad"] is False
    assert parameters["view"]["logical_bytes"] == 16
    assert parameters["view"]["storage"] == {
        "storage_id": parameters["weight"]["storage"]["storage_id"],
        "offset_elements": 6,
        "offset_bytes": 24,
        "nbytes": 80,
    }
    buffers = {row["name"]: row for row in observed["buffers"]}
    assert buffers["running"]["persistent"] is True
    assert buffers["scratch"]["persistent"] is False
    assert buffers["scratch"]["tensor"]["dtype"] == "torch.int64"
    assert buffers["scratch"]["tensor"]["device"] == "cpu"
    assert sorted(row["nbytes"] for row in observed["storages"]) == [16, 24, 80]
    assert {row["name"] for row in observed["empty_registrations"]} == {"missing", "missing_parameter"}
    assert json.loads(json.dumps(observed, allow_nan=False)) == observed
    assert observed["capacity_admitted"] is observed["runtime_admitted"] is False
    assert observed["snapshot_only"] is True
    assert torch.equal(base, before) and model.left is model.right


def test_native_model_inventory_meta_has_only_object_aliases_not_pointer_storage(memory, monkeypatch):
    import torch

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty((8, 4), device="meta", dtype=torch.bfloat16))
    model.tied = model.weight
    model.other = torch.nn.Parameter(torch.empty((8, 4), device="meta", dtype=torch.bfloat16))
    model.register_buffer("scratch", torch.empty((3,), device="meta"), persistent=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("meta storage/pointer/materialization was inspected")

    monkeypatch.setattr(torch.Tensor, "data_ptr", forbidden)
    monkeypatch.setattr(torch.Tensor, "untyped_storage", forbidden)
    monkeypatch.setattr(torch.nn.Module, "to_empty", forbidden)
    observed = memory.observe_native_model_inventory(model)
    rows = {row["name"]: row["tensor"] for row in observed["parameters"]}
    assert rows["weight"]["object_id"] == rows["tied"]["object_id"]
    assert rows["weight"]["object_id"] != rows["other"]["object_id"]
    assert rows["weight"]["logical_bytes"] == 64 and rows["weight"]["device"] == "meta"
    assert all(row["storage"] is None for row in rows.values())
    assert observed["buffers"][0]["tensor"]["storage"] is None
    assert observed["storages"] == []


def test_native_model_inventory_zero_storage_does_not_use_equal_null_data_pointers(memory, monkeypatch):
    import torch

    model = torch.nn.Module()
    model.register_buffer("first", torch.empty(0))
    model.register_buffer("second", torch.empty(0))

    def forbidden(*args, **kwargs):
        raise AssertionError("payload pointer access is not needed")

    monkeypatch.setattr(torch.Tensor, "data_ptr", forbidden)
    observed = memory.observe_native_model_inventory(model)
    rows = [row["tensor"] for row in observed["buffers"]]
    assert rows[0]["storage"]["storage_id"] != rows[1]["storage"]["storage_id"]
    assert [row["nbytes"] for row in observed["storages"]] == [0, 0]


def test_native_model_inventory_scalar_reports_actual_dtype_class_and_stride(memory):
    import torch

    model = torch.nn.Module()
    model.register_buffer("scalar", torch.tensor(1 + 2j, dtype=torch.complex128))
    row = memory.observe_native_model_inventory(model)["buffers"][0]["tensor"]
    assert row["shape"] == row["stride"] == []
    assert row["dtype"] == "torch.complex128" and row["element_size"] == 16
    assert row["class"] == {"module": "torch", "qualname": "Tensor"}
    assert row["storage"]["nbytes"] == row["logical_bytes"] == 16


def test_native_model_inventory_registration_walk_cannot_be_hidden_by_custom_enumerators(memory):
    import torch

    class Hidden(torch.nn.Module):
        def named_parameters(self, *args, **kwargs):
            raise AssertionError("custom enumeration cannot replace actual registrations")

        def named_buffers(self, *args, **kwargs):
            raise AssertionError("custom enumeration cannot replace actual registrations")

    model = Hidden()
    model.weight = torch.nn.Parameter(torch.zeros(1))
    model.register_buffer("scratch", torch.zeros(1), persistent=False)
    observed = memory.observe_native_model_inventory(model)
    assert observed["model_class"]["qualname"].endswith(".Hidden")
    assert observed["parameters"][0]["name"] == "weight"
    assert observed["buffers"][0]["name"] == "scratch" and observed["buffers"][0]["persistent"] is False


@pytest.mark.parametrize("kind", ["subclass", "sparse", "quantized"])
def test_native_model_inventory_rejects_unsupported_tensors_before_reporting(memory, kind):
    import torch

    model = torch.nn.Module()
    if kind == "subclass":

        class Unsupported(torch.Tensor):
            pass

        tensor = torch.Tensor._make_subclass(Unsupported, torch.zeros(2), False)
    elif kind == "sparse":
        tensor = torch.sparse_coo_tensor([[0]], [1.0], (2,))
    else:
        tensor = torch.quantize_per_tensor(torch.zeros(2), scale=1.0, zero_point=0, dtype=torch.qint8)
    model.register_buffer("unsupported", tensor)
    with pytest.raises(ValueError, match="unsupported native tensor"):
        memory.observe_native_model_inventory(model)


@pytest.mark.parametrize("kind", ["not_module", "module_cycle"])
def test_native_model_inventory_rejects_invalid_registration_graph(memory, kind):
    import torch

    model = object() if kind == "not_module" else torch.nn.Module()
    if kind == "module_cycle":
        model.loop = model
    with pytest.raises(ValueError, match="module"):
        memory.observe_native_model_inventory(model)


def _native_inventory_dtensor(torch, placement, *, meta=False):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._dtensor_spec import DTensorSpec
    from torch.distributed.tensor._dtensor_spec import TensorMeta

    # Construct real mesh metadata without creating a process group.
    with patch("torch.distributed.device_mesh.get_rank", return_value=4):
        mesh = DeviceMesh("cpu", [4, 9], mesh_dim_names=("ep",), _init_backend=False)
    local = torch.empty((2, 3), device="meta" if meta else "cpu")
    spec = DTensorSpec(mesh, (placement,), tensor_meta=TensorMeta(torch.Size((4, 3)), (3, 1), torch.float32))
    return DTensor(local, spec, requires_grad=False)


@pytest.mark.parametrize("meta", [False, True])
def test_native_model_inventory_dtensor_preserves_global_local_and_actual_mesh_without_collectives(
    memory, monkeypatch, meta
):
    import torch
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor import Shard

    tensor = _native_inventory_dtensor(torch, Shard(0), meta=meta)
    model = torch.nn.Module()
    model.register_buffer("distributed", tensor, persistent=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("native inventory must not distribute, gather or query global rank")

    for name in ("all_gather", "get_rank", "init_process_group"):
        monkeypatch.setattr(torch.distributed, name, forbidden)
    for name in ("full_tensor", "redistribute", "to_local"):
        monkeypatch.setattr(DTensor, name, forbidden)
    monkeypatch.setattr(torch.Tensor, "data_ptr", forbidden)
    retained = []
    observed = memory.observe_native_model_inventory(model, retained_objects=retained)
    row = observed["buffers"][0]["tensor"]
    assert row["shape"] == [4, 3] and row["stride"] == [3, 1] and row["logical_bytes"] == 48
    assert row["storage"] is None
    actual = row["dtensor"]
    assert actual["mesh"] == {
        "object_id": f"mesh:{id(tensor.device_mesh):x}",
        "device_type": "cpu",
        "shape": [2],
        "members": [4, 9],
        "dim_names": ["ep"],
    }
    assert actual["placements"] == [
        {"object_id": f"placement:{id(tensor.placements[0]):x}", "kind": "Shard", "dim": 0}
    ]
    assert actual["local"]["shape"] == [2, 3] and actual["local"]["logical_bytes"] == 24
    if meta:
        assert actual["local"]["storage"] is None and observed["storages"] == []
    else:
        assert actual["local"]["storage"]["nbytes"] == 24
    assert json.loads(json.dumps(observed, allow_nan=False)) == observed


def test_native_model_inventory_rejects_dtensor_placement_subclasses(memory):
    import torch
    from torch.distributed.tensor import Shard

    class UnsupportedShard(Shard):
        pass

    model = torch.nn.Module()
    model.register_buffer("distributed", _native_inventory_dtensor(torch, UnsupportedShard(0)))
    with pytest.raises(ValueError, match="unsupported native DTensor placement"):
        memory.observe_native_model_inventory(model)


def test_native_model_inventory_dtensor_fresh_membership_views_keep_snapshots_and_retention_stable(
    memory, monkeypatch
):
    import torch
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    tensor = _native_inventory_dtensor(torch, Shard(0))
    mesh = tensor.device_mesh
    members = mesh.mesh
    reads = 0

    def fresh_membership(actual_mesh):
        nonlocal reads
        assert actual_mesh is mesh
        reads += 1
        return members.view(members.shape)

    monkeypatch.setattr(DeviceMesh, "mesh", property(fresh_membership), raising=False)
    model = torch.nn.Module()
    model.register_buffer("distributed", tensor)
    retained = []
    first = memory.observe_native_model_inventory(model, retained_objects=retained)
    count = len(retained)
    second = memory.observe_native_model_inventory(model, retained_objects=retained)
    assert (second, len(retained)) == (first, count)
    assert reads == 2
    assert first["buffers"][0]["tensor"]["dtensor"]["mesh"]["members"] == [4, 9]


def test_native_model_inventory_stable_snapshots_retain_real_module_tensor_and_storage_identities(memory):
    import torch

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(3))
    model.empty = torch.nn.Module()
    retained = []
    first = memory.observe_native_model_inventory(model, retained_objects=retained)
    count = len(retained)
    assert memory.observe_native_model_inventory(model, retained_objects=retained) == first
    assert len(retained) == count
    assert first["modules"] == [
        {"name": "", "object_id": f"module:{id(model):x}", "class": first["model_class"]},
        {"name": "empty", "object_id": f"module:{id(model.empty):x}", "class": first["model_class"]},
    ]
    parameter = first["parameters"][0]
    assert parameter["owner_id"] == f"module:{id(model):x}"
    assert parameter["tensor"]["object_id"] == f"tensor:{id(model.weight):x}"
    assert parameter["tensor"]["storage"]["storage_id"] == f"storage:{model.weight.untyped_storage()._cdata:x}"
    assert json.loads(json.dumps(first, allow_nan=False)) == first


@pytest.mark.parametrize("kind", ["tensor", "backing_storage", "empty_module"])
def test_native_model_inventory_detects_same_metadata_replacements_across_snapshots(memory, kind):
    import torch

    model = torch.nn.Module()
    model.register_buffer("value", torch.zeros(3))
    model.empty = torch.nn.Module()
    retained = []
    first = memory.observe_native_model_inventory(model, retained_objects=retained)
    if kind == "tensor":
        model.value = torch.zeros(3)
    elif kind == "backing_storage":
        model.value.set_(torch.zeros(3))
    else:
        model.empty = torch.nn.Module()
    second = memory.observe_native_model_inventory(model, retained_objects=retained)
    assert first != second
    left, right = (snapshot["buffers"][0]["tensor"] for snapshot in (first, second))
    assert all(left[key] == right[key] for key in ("dtype", "shape", "stride", "device", "logical_bytes"))
    if kind == "tensor":
        assert left["object_id"] != right["object_id"]
    elif kind == "backing_storage":
        assert left["object_id"] == right["object_id"]
        assert left["storage"]["storage_id"] != right["storage"]["storage_id"]
    else:
        assert left == right
        assert first["modules"][1]["object_id"] != second["modules"][1]["object_id"]


def test_native_model_inventory_caller_retention_prevents_deleted_object_identity_reuse(memory):
    import gc
    import weakref

    import torch

    model = torch.nn.Module()
    model.register_buffer("value", torch.zeros(3))
    model.empty = torch.nn.Module()
    old_tensor = weakref.ref(model.value)
    storage = model.value.untyped_storage()
    old_storage = weakref.ref(storage)
    old_module = weakref.ref(model.empty)
    retained = []
    memory.observe_native_model_inventory(model, retained_objects=retained)
    del storage
    model.value = torch.zeros(3)
    model.empty = torch.nn.Module()
    gc.collect()
    assert all(reference() is not None for reference in (old_tensor, old_storage, old_module))
    retained.clear()
    gc.collect()
    assert all(reference() is None for reference in (old_tensor, old_storage, old_module))


def test_native_model_inventory_rejects_non_list_retention_container(memory):
    import torch

    with pytest.raises(ValueError, match="ordinary retained_objects list"):
        memory.observe_native_model_inventory(torch.nn.Module(), retained_objects=())


@pytest.mark.parametrize("kind", ["local_tensor", "mesh"])
def test_native_model_inventory_detects_dtensor_dependency_replacement(memory, kind):
    import torch
    from torch.distributed.tensor import Shard

    tensor = _native_inventory_dtensor(torch, Shard(0))
    model = torch.nn.Module()
    model.register_buffer("distributed", tensor)
    retained = []
    first = memory.observe_native_model_inventory(model, retained_objects=retained)
    if kind == "local_tensor":
        tensor._local_tensor = torch.empty((2, 3))
    else:
        replacement = _native_inventory_dtensor(torch, Shard(0))
        tensor._spec.mesh = replacement.device_mesh
    second = memory.observe_native_model_inventory(model, retained_objects=retained)
    assert first != second
    left, right = (snapshot["buffers"][0]["tensor"] for snapshot in (first, second))
    assert left["object_id"] == right["object_id"]
    assert left["shape"] == right["shape"]
    if kind == "local_tensor":
        assert left["dtensor"]["local"]["object_id"] != right["dtensor"]["local"]["object_id"]
    else:
        assert left["dtensor"]["mesh"]["object_id"] != right["dtensor"]["mesh"]["object_id"]
        assert left["dtensor"]["mesh"]["members"] == right["dtensor"]["mesh"]["members"]


def test_native_inventory_checkpoint_destinations_join_detached_views_to_full_model_storage(memory):
    import torch

    model = torch.nn.Module()
    base = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    model.weight = torch.nn.Parameter(base)
    model.register_buffer("scratch", base[1:3, 1::2], persistent=False)
    selected = {"renamed.weight": model.weight.detach(), "scratch": model.scratch.detach()}
    retained = []
    observed = memory.observe_native_model_inventory(
        model, retained_objects=retained, checkpoint_destinations=selected
    )
    weight = observed["parameters"][0]["tensor"]
    scratch = observed["buffers"][0]["tensor"]
    destinations = observed["checkpoint_destinations"]
    assert destinations["renamed.weight"]["object_id"] != weight["object_id"]
    assert destinations["renamed.weight"]["requires_grad"] is False
    assert destinations["renamed.weight"]["storage"] == weight["storage"]
    assert destinations["scratch"]["object_id"] != scratch["object_id"]
    assert destinations["scratch"]["storage"] == scratch["storage"]
    assert destinations["scratch"]["shape"] == [2, 2]
    assert destinations["scratch"]["stride"] == [5, 2]
    assert destinations["scratch"]["storage"]["offset_elements"] == 6
    assert len(observed["storages"]) == 1 and observed["storages"][0]["nbytes"] == 80
    assert any(value is selected for value in retained)
    assert all(any(value is tensor for value in retained) for tensor in selected.values())
    assert (
        memory.observe_native_model_inventory(model, retained_objects=retained, checkpoint_destinations=selected)
        == observed
    )
    assert json.loads(json.dumps(observed, allow_nan=False)) == observed
    assert torch.equal(base, torch.arange(20, dtype=torch.float32).reshape(4, 5))
    assert observed["capacity_admitted"] is observed["runtime_admitted"] is False


def test_native_inventory_checkpoint_destinations_do_not_join_unrelated_equal_shape_storage(memory):
    import torch

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(3))
    selected = {"weight": torch.zeros(3)}
    observed = memory.observe_native_model_inventory(model, checkpoint_destinations=selected)
    weight = observed["parameters"][0]["tensor"]
    destination = observed["checkpoint_destinations"]["weight"]
    assert weight["shape"] == destination["shape"]
    assert weight["storage"]["storage_id"] != destination["storage"]["storage_id"]
    assert len(observed["storages"]) == 2 and sum(row["nbytes"] for row in observed["storages"]) == 24


def test_native_inventory_checkpoint_destinations_dtensor_detached_local_joins_actual_storage(memory, monkeypatch):
    import torch
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor import Shard

    tensor = _native_inventory_dtensor(torch, Shard(0))
    # A real wrapper over a detached local view, not a native mesh dispatch proof.
    detached = DTensor(tensor._local_tensor.detach(), tensor._spec, requires_grad=False)
    model = torch.nn.Module()
    model.register_buffer("distributed", tensor)

    def forbidden(*args, **kwargs):
        raise AssertionError("checkpoint destination census must not gather or materialize")

    for name in ("full_tensor", "redistribute", "to_local"):
        monkeypatch.setattr(DTensor, name, forbidden)
    for name in ("all_gather", "get_rank", "init_process_group"):
        monkeypatch.setattr(torch.distributed, name, forbidden)
    monkeypatch.setattr(torch.Tensor, "data_ptr", forbidden)
    observed = memory.observe_native_model_inventory(model, checkpoint_destinations={"distributed": detached})
    registered = observed["buffers"][0]["tensor"]
    destination = observed["checkpoint_destinations"]["distributed"]
    assert registered["object_id"] != destination["object_id"]
    assert registered["shape"] == destination["shape"] == [4, 3]
    assert registered["dtensor"]["local"]["storage"] == destination["dtensor"]["local"]["storage"]
    assert registered["dtensor"]["mesh"] == destination["dtensor"]["mesh"]
    assert len(observed["storages"]) == 1 and observed["storages"][0]["nbytes"] == 24


@pytest.mark.parametrize("kind", ["not_dict", "invalid_name", "not_tensor"])
def test_native_inventory_checkpoint_destinations_reject_unsupported_input(memory, kind):
    import torch

    selected = () if kind == "not_dict" else {0: torch.zeros(1)} if kind == "invalid_name" else {"x": None}
    with pytest.raises(ValueError, match="checkpoint_destinations|checkpoint destination|unsupported native tensor"):
        memory.observe_native_model_inventory(torch.nn.Module(), checkpoint_destinations=selected)


def test_native_inventory_checkpoint_destinations_reject_mapping_drift_during_observation(memory, monkeypatch):
    import torch

    model = torch.nn.Module()
    destination = torch.zeros(3)
    selected = {"weight": destination}
    original = torch.Tensor.untyped_storage

    def changed(tensor):
        if tensor is destination:
            selected["weight"] = torch.zeros(3)
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "untyped_storage", changed)
    with pytest.raises(ValueError, match="checkpoint destinations changed during inventory"):
        memory.observe_native_model_inventory(model, checkpoint_destinations=selected)


def test_native_inventory_checkpoint_destinations_absent_and_empty_preserve_original_model_result(memory):
    import torch

    model = torch.nn.Module()
    model.register_buffer("scratch", torch.zeros(1), persistent=False)
    retained = []
    before = memory.observe_native_model_inventory(model, retained_objects=retained)
    assert (
        memory.observe_native_model_inventory(model, retained_objects=retained, checkpoint_destinations=None) == before
    )
    empty = memory.observe_native_model_inventory(model, retained_objects=retained, checkpoint_destinations={})
    assert empty.pop("checkpoint_destinations") == {}
    assert empty == before
