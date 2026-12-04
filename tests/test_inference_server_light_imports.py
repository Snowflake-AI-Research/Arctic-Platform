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

"""``arctic_platform.inference.server`` loads its engine modules only when one of their names is used.

``ModelConfig`` validates an engine config with pydantic alone, so a process that only checks a config must not
need vLLM, torch or Ray. The pytest process may already have imported torch, so the import runs in a fresh
interpreter, where an import hook refuses those packages.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import arctic_platform.inference.server as server
from arctic_platform.inference.server.config import ModelConfig
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import execute_subprocess_async

_SCRIPT = """
import importlib.abc
import sys

HEAVY = ("torch", "vllm", "ray")


class RefuseHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in HEAVY:
            raise ImportError(f"{name} must not be imported")
        return None


sys.meta_path.insert(0, RefuseHeavy())

import arctic_platform.inference.server as server

config_module = server.config  # a submodule, reached as an attribute without importing it first
assert not hasattr(server, "weight_sync.utils")  # answered without importing weight_sync
assert "arctic_platform.inference.server.weight_sync" not in sys.modules
from arctic_platform.inference.server import ModelConfig

assert ModelConfig is config_module.ModelConfig
ModelConfig(model="m", tensor_parallel_size=2)
loaded = sorted(name for name in sys.modules if name.split(".")[0] in HEAVY)
assert loaded == [], loaded
print("inference server light imports passed")
"""


def _defined_names(path: Path, *, is_package: bool) -> set[str]:
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif is_package and isinstance(node, ast.ImportFrom):
            # A package __init__ re-exports from its own modules; any other module merely uses the name.
            names.update(alias.asname or alias.name for alias in node.names)
    return names


class TestInferenceServerLightImports(TestCasePlus):
    def test_model_config_imports_without_engine_dependencies(self):
        result = execute_subprocess_async([sys.executable, "-c", _SCRIPT], env=self.get_env(), echo=False)
        self.assertIn("inference server light imports passed", result.stdout)


def test_exports_match_all():
    assert sorted(server._EXPORTS) == sorted(server.__all__)


def test_type_checking_imports_match_exports():
    # Type checkers see the exports only through these imports, since __getattr__ is hidden from them.
    tree = ast.parse(Path(server.__file__).read_text())
    block = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "TYPE_CHECKING")
    imported = {
        alias.asname or alias.name: node.module.removeprefix(f"{server.__name__}.")
        for node in block.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert imported == server._EXPORTS


def test_lazy_hooks_are_hidden_from_type_checkers():
    # A visible module __getattr__ makes type checkers accept any attribute of the package.
    tree = ast.parse(Path(server.__file__).read_text())
    hidden = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "not TYPE_CHECKING")
    top_level = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {n.name for n in hidden.body if isinstance(n, ast.FunctionDef)} == {"__getattr__", "__dir__"}
    assert not top_level & {"__getattr__", "__dir__"}


def test_dir_lists_exports_and_submodules_before_they_load():
    assert set(server.__all__) | set(server._SUBMODULES) <= set(dir(server))


def test_each_listed_submodule_exists():
    for submodule in server._SUBMODULES:
        assert importlib.util.find_spec(f"{server.__name__}.{submodule}") is not None, submodule


def test_each_export_is_defined_in_its_submodule():
    # Checked without importing: the engine submodules import vLLM, which this suite doesn't install.
    for name, submodule in server._EXPORTS.items():
        spec = importlib.util.find_spec(f"{server.__name__}.{submodule}")
        assert spec is not None and spec.origin is not None, submodule
        defined = _defined_names(Path(spec.origin), is_package=spec.submodule_search_locations is not None)
        assert name in defined, f"{submodule} does not define {name}"


def test_package_level_name_is_the_submodule_object():
    assert server.ModelConfig is ModelConfig


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError):
        server.NoSuchExport  # noqa: B018


def _from_import(name):
    namespace = {}
    exec(f"from {server.__name__} import {name} as found", namespace)
    return namespace["found"]


def test_from_import_returns_a_stand_in_from_sys_modules(monkeypatch):
    # tests/inference/streaming/cpu_support.py stubs server.api this way; a swapped stand-in must stay current.
    name = f"{server.__name__}.stand_in_for_test"
    first, second = types.ModuleType(name), types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, first)
    assert _from_import("stand_in_for_test") is first
    monkeypatch.setitem(sys.modules, name, second)
    assert _from_import("stand_in_for_test") is second


def test_unlisted_names_are_absent_without_importing_anything():
    # worker is a real submodule, but not one of _SUBMODULES: hasattr must not import it (it needs vLLM).
    for name in ("worker", "a.b", "", "__pycache__"):
        assert not hasattr(server, name), name
    assert f"{server.__name__}.worker" not in sys.modules


def test_attribute_error_while_importing_a_submodule_keeps_its_cause(monkeypatch):
    # Escaping __getattr__ as an AttributeError, it would turn into a bare "cannot import name".
    def failing_import(name):
        raise AttributeError("module 'torch' has no attribute 'float8_e4m3fn'")

    # Replace only the server module's binding: importlib itself stays intact for everything else.
    monkeypatch.setattr(server, "importlib", SimpleNamespace(import_module=failing_import))
    with pytest.raises(ImportError) as excinfo:
        server.__getattr__("NCCLEngine")
    assert isinstance(excinfo.value.__cause__, AttributeError)
    assert "float8_e4m3fn" in str(excinfo.value)
