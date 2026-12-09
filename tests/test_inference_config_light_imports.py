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

"""``arctic_platform.inference.config`` imports with pydantic alone, and ``server.config`` re-exports it.

A process that only checks an engine config must not need vLLM, torch or Ray. The pytest process may already have
imported torch, so the import runs in a fresh interpreter, where an import hook refuses those packages.

Importing ``server.config`` the ordinary way runs the ``server`` package's ``__init__``, which needs vLLM. This
suite doesn't install vLLM, so the re-export is imported under a stand-in ``server`` package, and only the check
through the real package skips without it.
"""

from __future__ import annotations

import ast
import importlib
import pickle
import sys
import types
from pathlib import Path

import pytest

import arctic_platform.inference.config as config
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import execute_subprocess_async

_SERVER = "arctic_platform.inference.server"
_SERVER_CONFIG = Path(config.__file__).parent / "server" / "config.py"

_SCRIPT = """
import importlib.abc
import pickle
import sys

HEAVY = ("torch", "vllm", "ray")


class RefuseHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in HEAVY:
            raise ImportError(f"{name} must not be imported")
        return None


sys.meta_path.insert(0, RefuseHeavy())

from arctic_platform.inference.config import MODEL_CONFIGS, GPUType, ModelConfig, normalize_model_name

config = ModelConfig(model="m", tensor_parallel_size=2)
assert pickle.loads(pickle.dumps(config)) == config
assert normalize_model_name("org/Model-FP8") == "Model"
assert GPUType("H200") is GPUType.H200
assert isinstance(MODEL_CONFIGS, dict)
assert "arctic_platform.inference.server" not in sys.modules
loaded = sorted(name for name in sys.modules if name.split(".")[0] in HEAVY)
assert loaded == [], loaded
print("inference config light imports passed")
"""


@pytest.fixture
def server_config(monkeypatch):
    # A package with the real __path__ but no __init__ code, so its config submodule imports under its own name.
    package = types.ModuleType(_SERVER)
    package.__path__ = [str(_SERVER_CONFIG.parent)]
    monkeypatch.setitem(sys.modules, _SERVER, package)
    monkeypatch.delitem(sys.modules, f"{_SERVER}.config", raising=False)
    yield importlib.import_module(f"{_SERVER}.config")
    sys.modules.pop(f"{_SERVER}.config", None)


def _public_names(path: Path) -> set[str]:
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return {name for name in names if not name.startswith("_")}


class TestInferenceConfigLightImports(TestCasePlus):
    def test_config_imports_without_engine_dependencies(self):
        result = execute_subprocess_async([sys.executable, "-c", _SCRIPT], env=self.get_env(), echo=False)
        self.assertIn("inference config light imports passed", result.stdout)


def test_server_config_re_exports_every_public_name(server_config):
    # Callers of the old path must keep finding every public name defined there.
    assert set(server_config.__all__) == _public_names(Path(config.__file__))


def test_server_config_re_exports_the_same_objects(server_config):
    for name in server_config.__all__:
        assert getattr(server_config, name) is getattr(config, name), name


def test_server_config_defines_nothing_of_its_own():
    # A copy left behind would drift from the moved class.
    assert _public_names(_SERVER_CONFIG) == set()


def test_a_pickle_naming_the_old_module_still_loads(server_config):
    # Pickles made before the move name the class by its old path. Protocol 0 spells the path out as text.
    data = pickle.dumps(config.ModelConfig(model="m"), protocol=0)
    old = data.replace(config.__name__.encode(), server_config.__name__.encode())
    assert old != data
    assert pickle.loads(old) == config.ModelConfig(model="m")


def test_real_server_package_exports_the_moved_class():
    server = pytest.importorskip(_SERVER, reason="the server package's __init__ needs vLLM, torch and Ray")
    import arctic_platform.inference.server.config as server_config

    assert server.ModelConfig is server_config.ModelConfig is config.ModelConfig
