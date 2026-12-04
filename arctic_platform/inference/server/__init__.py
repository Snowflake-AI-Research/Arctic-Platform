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
    if "." in name or name.startswith("_"):
        # find_spec would import the parent of "weight_sync.utils" just to answer, and would find
        # directories such as __pycache__; no submodule here is named with a leading underscore.
        return False
    full_name = f"{__name__}.{name}"
    if full_name in sys.modules:
        # Includes spec-less stand-ins that tests put in sys.modules, which find_spec rejects;
        # a None entry blocks the import.
        return sys.modules[full_name] is not None
    return importlib.util.find_spec(full_name) is not None


# Not visible to type checkers, which take the names from the TYPE_CHECKING imports and keep flagging unknown ones.
if not TYPE_CHECKING:

    def __getattr__(name):
        if name in _EXPORTS:
            value = getattr(_import_submodule(_EXPORTS[name]), name)
            globals()[name] = value
            return value
        if _is_submodule(name):
            # Submodules are attributes of the package, as after an explicit import. Not cached: the import
            # system already sets the attribute, and a stand-in swapped into sys.modules must stay current.
            return _import_submodule(name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __dir__():
        return sorted(set(globals()) | set(__all__))
