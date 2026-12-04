import importlib
import importlib.util
import sys
from typing import TYPE_CHECKING

# Loaded on first access, so importing a light submodule such as ``server.config``
# does not pull in vLLM, torch and Ray through the engine modules.
_EXPORTS = dict(
    ModelConfig="config",
    Pipeline="pipeline",
    ReplicaPool="replica_pool",
    ensure_ray="replica_pool",
    NCCLEngine="weight_sync",
    WeightInfo="weight_sync",
    build_weights_info="weight_sync",
)

__all__ = [
    "ModelConfig",
    "Pipeline",
    "ReplicaPool",
    "ensure_ray",
    "NCCLEngine",
    "WeightInfo",
    "build_weights_info",
]

if TYPE_CHECKING:
    from arctic_platform.inference.server.config import ModelConfig
    from arctic_platform.inference.server.pipeline import Pipeline
    from arctic_platform.inference.server.replica_pool import ReplicaPool
    from arctic_platform.inference.server.replica_pool import ensure_ray
    from arctic_platform.inference.server.weight_sync import NCCLEngine
    from arctic_platform.inference.server.weight_sync import WeightInfo
    from arctic_platform.inference.server.weight_sync import build_weights_info


def _import_submodule(submodule):
    try:
        return importlib.import_module(f"{__name__}.{submodule}")
    except AttributeError as e:
        # Escaping __getattr__, an AttributeError would read as "no such name" and hide this cause.
        raise ImportError(f"importing {__name__}.{submodule} failed: {e}") from e


def _is_submodule(name):
    full_name = f"{__name__}.{name}"
    if full_name in sys.modules:
        # Includes spec-less stand-ins that tests put in sys.modules, which find_spec rejects.
        return True
    try:
        return importlib.util.find_spec(full_name) is not None
    except (ImportError, ValueError):
        # A dotted name such as "a.b", or a broken parent: not a submodule of this package.
        return False


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(_import_submodule(_EXPORTS[name]), name)
    elif _is_submodule(name):
        # A submodule, such as server.replica_pool: the eager imports used to make these attributes too.
        value = _import_submodule(name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
