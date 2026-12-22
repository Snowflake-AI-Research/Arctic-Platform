"""vLLM's per-group caches must not carry torn-down groups into a multi-node image.

vLLM 0.35 classifies a group's symmetric-memory topology with
``nvlink_fabric.get_symmetric_memory_topology``, a ``functools.cache`` keyed on
the Gloo CPU group, and ``cp_common._symm_mem_spans_group`` caches on the
GroupCoordinator. Either entry keeps the group and its TCPStore sockets alive
after ``_destroy_nccl``, and the dump's socket census then refuses the image
(``N inet socket(s) would go into a multi-node image``). The same shape failed
B300 TP16 on vLLM 0.34 with 152 sockets while Arctic's own guard held a strong
cache.

``vllm_child.py`` imports torch at module scope, so the helper is compiled in
isolation and the call site is asserted by AST.
"""
from __future__ import annotations

import ast
import functools
import gc
import os
import sys
import types
import weakref

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_CHILD = os.path.join(os.path.dirname(_HERE), "vllm_child.py")
_TREE = ast.parse(open(_CHILD).read())

_FABRIC = "vllm.distributed.device_communicators.nvlink_fabric"
_CP_COMMON = "vllm.v1.attention.ops.cp_common"


def _load():
    """The helper, its table, and the module-level import that binds ``sys``."""
    nodes = [n for n in _TREE.body
             if (isinstance(n, ast.FunctionDef) and n.name == "_clear_vllm_group_caches")
             or (isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "_VLLM_GROUP_CACHES" for t in n.targets))
             or (isinstance(n, ast.Import) and any(a.name == "sys" for a in n.names))]
    assert len(nodes) == 3, "vllm_child.py must define _VLLM_GROUP_CACHES and _clear_vllm_group_caches"
    ns = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), _CHILD, "exec"), ns)
    return ns


class _ProcessGroup:
    """Hashed by identity, as torch's ProcessGroup is."""


class _Coordinator:
    def __init__(self, cpu_group):
        self.cpu_group = cpu_group


@pytest.fixture
def stand_in_vllm(monkeypatch):
    """vLLM 0.35's two caches, with the same keys and the same call chain."""
    fabric = types.ModuleType(_FABRIC)
    cp_common = types.ModuleType(_CP_COMMON)

    @functools.cache
    def get_symmetric_memory_topology(group):
        return "CROSS_NODE_NVLINK"

    @functools.cache
    def _symm_mem_spans_group(group):
        return get_symmetric_memory_topology(group.cpu_group) != "UNSUPPORTED"

    fabric.get_symmetric_memory_topology = get_symmetric_memory_topology
    cp_common.get_symmetric_memory_topology = get_symmetric_memory_topology
    cp_common._symm_mem_spans_group = _symm_mem_spans_group
    monkeypatch.setitem(sys.modules, _FABRIC, fabric)
    monkeypatch.setitem(sys.modules, _CP_COMMON, cp_common)
    return cp_common


def test_clearing_frees_every_group_the_caches_held(stand_in_vllm):
    clear = _load()["_clear_vllm_group_caches"]
    coordinator = _Coordinator(_ProcessGroup())
    stand_in_vllm._symm_mem_spans_group(coordinator)
    alive = [weakref.ref(coordinator), weakref.ref(coordinator.cpu_group)]
    del coordinator
    gc.collect()
    assert all(ref() is not None for ref in alive), "the stand-in caches must hold the groups"

    assert clear() == ["get_symmetric_memory_topology", "_symm_mem_spans_group"]
    gc.collect()

    assert [ref() for ref in alive] == [None, None]


def test_a_vllm_without_the_caches_is_a_no_op(monkeypatch):
    clear = _load()["_clear_vllm_group_caches"]
    monkeypatch.setitem(sys.modules, _FABRIC, types.ModuleType(_FABRIC))
    monkeypatch.delitem(sys.modules, _CP_COMMON, raising=False)

    assert clear() == []
    assert _CP_COMMON not in sys.modules, "an unimported module must not be imported into the image"


def _calls(func_name):
    func = next(n for n in _TREE.body if isinstance(n, ast.FunctionDef) and n.name == func_name)
    calls = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            calls.setdefault(name, node.lineno)
    return calls


def test_destroy_nccl_clears_the_caches_between_the_teardown_and_the_census():
    calls = _calls("_destroy_nccl")
    assert "_clear_vllm_group_caches" in calls, "_destroy_nccl must clear vLLM's per-group caches"
    clear = calls["_clear_vllm_group_caches"]
    assert calls["destroy_distributed_environment"] < clear, "clear after the groups are destroyed"
    assert clear < calls["collect"] < calls["_own_store_connections"], (
        "clear before the gc.collect that lets the groups' sockets close")


@pytest.mark.parametrize("module, name", _load()["_VLLM_GROUP_CACHES"])
def test_the_installed_vllm_has_the_caches_named(module, name):
    pytest.importorskip("vllm")
    __import__(module)
    assert callable(getattr(getattr(sys.modules[module], name), "cache_clear", None)), (
        f"{module}.{name} is no longer a functools cache; check what vLLM keys on the group now")
