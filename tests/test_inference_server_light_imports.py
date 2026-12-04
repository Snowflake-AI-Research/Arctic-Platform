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
from pathlib import Path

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

from arctic_platform.inference.server import ModelConfig
from arctic_platform.inference.server.config import ModelConfig as ConfigModuleModelConfig

assert ModelConfig is ConfigModuleModelConfig
ModelConfig(model="m", tensor_parallel_size=2)
loaded = sorted(name for name in sys.modules if name.split(".")[0] in HEAVY)
assert loaded == [], loaded
print("inference server light imports passed")
"""


def _top_level_names(path: Path) -> set[str]:
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return names


class TestInferenceServerLightImports(TestCasePlus):
    def test_model_config_imports_without_engine_dependencies(self):
        result = execute_subprocess_async([sys.executable, "-c", _SCRIPT], env=self.get_env(), echo=False)
        self.assertIn("inference server light imports passed", result.stdout)


def test_exports_match_all():
    assert sorted(server._EXPORTS) == sorted(server.__all__)


def test_each_export_is_defined_in_its_submodule():
    # Checked without importing: the engine submodules import vLLM, which this suite doesn't install.
    for name, submodule in server._EXPORTS.items():
        spec = importlib.util.find_spec(f"{server.__name__}.{submodule}")
        assert spec is not None and spec.origin is not None, submodule
        assert name in _top_level_names(Path(spec.origin)), f"{submodule} does not define {name}"


def test_package_level_name_is_the_submodule_object():
    assert server.ModelConfig is ModelConfig


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError):
        server.NoSuchExport  # noqa: B018
