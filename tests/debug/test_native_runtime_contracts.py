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

"""CPU controls for native runtime contracts under enabled debug observation."""

import ast
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch

from arctic_platform.common.weight_checksum import tensor_l2_sq
from arctic_platform.debug import training
from arctic_platform.debug import weight_sync

ROOT = Path(__file__).resolve().parents[2]


def _method(path, owner, name, namespace):
    source = ROOT / path
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("verify", ["0", "1"])
def test_weight_verification_keeps_the_native_replica_pool(monkeypatch, verify):
    monkeypatch.setenv(weight_sync.VERIFY_ENV, verify)
    pool = type("NativeReplicaPool", (), {})
    module = ModuleType("arctic_platform.inference.server.replica_pool")
    module.ReplicaPool = pool
    monkeypatch.setitem(sys.modules, module.__name__, module)
    path = ROOT / "arctic_platform/common/ray_server.py"
    tree = ast.parse(path.read_text())
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_replica_pool_cls"
    )
    namespace = {
        "require_any_dep_group": lambda *args: None,
        "maybe_lora_replica_pool": lambda selected: object(),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    assert namespace["_replica_pool_cls"]() is pool


@pytest.mark.parametrize(
    "path",
    [
        "arctic_platform/common/deepspeed_worker.py",
        "arctic_platform/common/ray_server.py",
        "arctic_platform/model/factory.py",
        "arctic_platform/model/implementations/moe/deepspeed_integration.py",
        "arctic_platform/model/implementations/qwen35/model_builder.py",
        "arctic_platform/model/implementations/glm52/model_builder.py",
    ],
)
def test_native_entry_points_do_not_import_experiment_specific_admission(path):
    tree = ast.parse((ROOT / path).read_text())
    imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert "arctic_platform.debug.lora" not in imports


def test_debug_observers_do_not_depend_on_external_runtimes():
    for path in (ROOT / "arctic_platform/debug").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            assert not any(module.split(".")[0] in {"dss", "arctic_inference"} for module in modules), path


def test_native_loader_has_no_reduced_fixture_dependency():
    for relative in (
        "arctic_platform/model/loaders/qwen3_5_moe.py",
        "arctic_platform/model/implementations/qwen35/config.py",
        "arctic_platform/model/implementations/qwen35/model_builder.py",
    ):
        assert "reduced_fixture_mtp" not in (ROOT / relative).read_text()


@pytest.mark.parametrize("failure", ["sender", "buffers", "group", None])
def test_worker_destroy_keeps_native_cleanup_on_each_failure(monkeypatch, failure):
    events = []
    error = RuntimeError("native cleanup failure")

    def cleanup(phase):
        events.append(phase)
        if failure == phase:
            raise error

    module = SimpleNamespace(release_buffers=lambda: cleanup("buffers"))
    monkeypatch.setitem(sys.modules, "arctic_platform.model.implementations.moe.distributed.deepep_v2", module)
    namespace = {
        "sys": sys,
        "maybe_finish_router_replay_after_destroy": training.maybe_finish_router_replay_after_destroy,
        "maybe_release_lora_worker": lambda worker: None,
        "dist": SimpleNamespace(
            is_initialized=lambda: True,
            destroy_process_group=lambda: cleanup("group"),
        ),
    }
    destroy = _method("arctic_platform/common/deepspeed_worker.py", "DeepSpeedWorker", "destroy", namespace)
    worker = SimpleNamespace(
        _weight_sender=SimpleNamespace(destroy=lambda: cleanup("sender")),
        engine=object(),
        _gpu_mem_preallocation=object(),
    )
    if failure:
        with pytest.raises(RuntimeError) as raised:
            destroy(worker)
        assert raised.value is error
    else:
        assert destroy(worker)
    assert events == ["sender", "buffers", "group"]
    assert worker._weight_sender is worker.engine is worker._gpu_mem_preallocation is None


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("incomplete", [False, True])
def test_fp8_replay_receives_the_live_source_config_and_keeps_native_failure(monkeypatch, verify, incomplete):
    model, source_config = object(), object()
    calls = []
    tensor = torch.tensor([3.0])

    class Updater:
        unplaced = ()
        pending = int(incomplete)

        def __init__(self, selected_model, dtype, device, *, source_config=None):
            assert selected_model is model
            calls.append((dtype, device, source_config))

        def feed(self, name, value):
            assert name == "weight" and value is tensor

    module = ModuleType("arctic_platform.inference.server.weight_sync.utils")
    module._FP8InplaceUpdater = Updater
    module._is_lora_adapter_name = lambda name: False
    monkeypatch.setitem(sys.modules, module.__name__, module)
    verifier = object() if verify else None

    def bind(actual, updater, make_replay):
        assert actual is verifier
        return make_replay() if actual is not None else None

    namespace = {
        "torch": torch,
        "_tensor_l2_sq": tensor_l2_sq,
        "_omitted_tower_matcher": lambda model: None,
        "maybe_current_broadcast_verifier": lambda: verifier,
        "maybe_bind_fp8_updater": bind,
        "maybe_observe_fp8_tensor": lambda *args: __import__("contextlib").nullcontext(),
        "_ExpertKernelLayouts": lambda *args: __import__("contextlib").nullcontext(),
    }
    load = _method(
        "arctic_platform/inference/server/weight_sync/receiver.py", "WeightSyncExtension", "_load_fp8", namespace
    )
    receiver = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=source_config),
    )
    engine = SimpleNamespace(receive_weights=lambda: iter([("weight", tensor)]))
    if incomplete:
        with pytest.raises(RuntimeError, match="incomplete modules"):
            load(receiver, model, engine)
    else:
        assert load(receiver, model, engine) == (1, 9.0)
    assert calls == [(torch.bfloat16, receiver.device, source_config)] * (2 if verify else 1)
