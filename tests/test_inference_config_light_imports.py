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

Importing ``server.config`` the ordinary way runs the ``server`` package's ``__init__``, which needs vLLM; this
suite doesn't install it, so the re-export is checked by loading ``server/config.py`` from its file, and the checks
through the real package skip without vLLM.
"""

from __future__ import annotations

import ast
import importlib.util
import pickle
import sys
from pathlib import Path

import pytest

import arctic_platform.inference.config as config
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import execute_subprocess_async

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

from arctic_platform.inference.config import GPUType, ModelConfig, normalize_model_name

config = ModelConfig(model="m", tensor_parallel_size=2)
assert pickle.loads(pickle.dumps(config)) == config
assert normalize_model_name("org/Model-FP8") == "Model"
assert GPUType("H200") is GPUType.H200
assert "arctic_platform.inference.server" not in sys.modules
loaded = sorted(name for name in sys.modules if name.split(".")[0] in HEAVY)
assert loaded == [], loaded
print("inference config light imports passed")
"""


def _load_server_config():
    spec = importlib.util.spec_from_file_location("_test_server_config_reexport", _SERVER_CONFIG)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _public_names(path: Path) -> set[str]:
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return {name for name in names if not name.startswith("_")}


class TestInferenceConfigLightImports(TestCasePlus):
    def test_config_imports_without_engine_dependencies(self):
        result = execute_subprocess_async([sys.executable, "-c", _SCRIPT], env=self.get_env(), echo=False)
        self.assertIn("inference config light imports passed", result.stdout)


def test_server_config_re_exports_every_public_name():
    # Callers of the old path must keep finding every public name defined there.
    assert set(_load_server_config().__all__) == _public_names(Path(config.__file__))


def test_server_config_re_exports_the_same_objects():
    server_config = _load_server_config()
    for name in server_config.__all__:
        assert getattr(server_config, name) is getattr(config, name), name


def test_server_config_defines_nothing_of_its_own():
    # A copy left behind would drift from the moved class.
    assert _public_names(_SERVER_CONFIG) == set()


def test_real_server_package_exports_the_moved_class():
    pytest.importorskip("vllm")
    import arctic_platform.inference.server as server
    import arctic_platform.inference.server.config as server_config

    assert server.ModelConfig is server_config.ModelConfig is config.ModelConfig


def test_a_pickle_naming_the_old_module_still_loads():
    # Pickles made before the move name the class by its old path. Protocol 0 spells the path out as text.
    pytest.importorskip("vllm")
    data = pickle.dumps(config.ModelConfig(model="m"), protocol=0)
    old = data.replace(b"arctic_platform.inference.config", b"arctic_platform.inference.server.config")
    assert old != data
    assert pickle.loads(old) == config.ModelConfig(model="m")
