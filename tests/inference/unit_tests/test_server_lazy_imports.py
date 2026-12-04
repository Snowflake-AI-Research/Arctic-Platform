"""``arctic_platform.inference.server`` loads its engine modules only on demand.

A process that only validates a ``ModelConfig`` (a CPU-only driver) must not
need vLLM, torch or Ray. Each check runs in a fresh interpreter because other
tests in the session may already have imported those packages.
"""

import subprocess
import sys

import pytest


def _run(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_model_config_loads_no_engine_dependency():
    _run(
        "import sys\n"
        "from arctic_platform.inference.server.config import ModelConfig\n"
        "ModelConfig(model='m')\n"
        "loaded = [m for m in ('vllm', 'torch', 'ray') if m in sys.modules]\n"
        "assert loaded == [], loaded\n"
    )


def test_package_level_model_config_loads_no_engine_dependency():
    _run(
        "import sys\n"
        "from arctic_platform.inference.server import ModelConfig\n"
        "loaded = [m for m in ('vllm', 'torch', 'ray') if m in sys.modules]\n"
        "assert loaded == [], loaded\n"
    )


def test_package_level_model_config_is_the_config_module_class():
    import arctic_platform.inference.server as server
    from arctic_platform.inference.server.config import ModelConfig

    assert server.ModelConfig is ModelConfig


def test_exports_match_all():
    import arctic_platform.inference.server as server

    assert sorted(server._EXPORTS) == sorted(server.__all__)


def test_every_export_resolves_to_its_submodule():
    # The engine modules import vLLM, so this runs only where it is installed.
    pytest.importorskip("vllm")
    import importlib

    server = importlib.import_module("arctic_platform.inference.server")
    for name, submodule in server._EXPORTS.items():
        module = importlib.import_module(f"arctic_platform.inference.server.{submodule}")
        assert getattr(server, name) is getattr(module, name)


def test_unknown_attribute_raises_attribute_error():
    import arctic_platform.inference.server as server

    with pytest.raises(AttributeError):
        server.NoSuchExport  # noqa: B018
