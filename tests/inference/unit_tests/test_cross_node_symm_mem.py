import gc
import importlib.util
import weakref

import pytest
import torch
import torch.distributed as dist
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import custom_all_reduce
from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator
from vllm.v1.attention.ops import cp_common

from arctic_platform.inference.vllm import cross_node_symm_mem


@pytest.fixture
def restore_vllm(monkeypatch):
    monkeypatch.setattr(custom_all_reduce, "_group_can_attempt_mnnvl", custom_all_reduce._group_can_attempt_mnnvl)
    monkeypatch.setattr(SymmMemCommunicator, "__init__", SymmMemCommunicator.__init__)
    monkeypatch.setattr(cp_common, "_symm_mem_spans_group", cp_common._symm_mem_spans_group)


@pytest.fixture
def unguarded(monkeypatch, restore_vllm):
    """The unguarded SymmMemCommunicator.__init__ and direct-CP probe only record their calls."""
    calls = []

    def init(self, group, device, *args, **kwargs):
        calls.append(("symm_mem", group))
        self.disabled = False

    def probe(group):
        calls.append(("direct_cp", group.cpu_group))
        return True

    monkeypatch.setattr(SymmMemCommunicator, "__init__", init)
    monkeypatch.setattr(cp_common, "_symm_mem_spans_group", probe)
    monkeypatch.setattr(cross_node_symm_mem, "_vllm_has_upstream_fix", lambda: False)
    return calls


def _place(monkeypatch, world_size, same_node):
    monkeypatch.setattr(dist, "get_world_size", lambda group: world_size)
    monkeypatch.setattr(parallel_state, "in_the_same_node_as", lambda group, source_rank=0: same_node)


class _Coordinator:
    """Hashed by identity, as GroupCoordinator is."""

    def __init__(self, cpu_group):
        self.cpu_group = cpu_group


CROSS_NODE = (16, [True] * 8 + [False] * 8)
SINGLE_NODE = [(8, [True] * 8), (1, [False])]


def test_cross_node_custom_allreduce_never_attempts_mnnvl(unguarded):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()

    # No process group: the answer must not depend on a collective.
    assert custom_all_reduce._group_can_attempt_mnnvl(None, torch.device("cuda:0")) is False


def test_cross_node_group_skips_symmetric_memory(monkeypatch, unguarded):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    _place(monkeypatch, *CROSS_NODE)

    comm = SymmMemCommunicator("tp", torch.device("cuda:0"))

    assert comm.disabled
    assert cp_common._symm_mem_spans_group(_Coordinator(cpu_group="tp")) is False
    assert unguarded == []


@pytest.mark.parametrize("world_size, same_node", SINGLE_NODE)
def test_single_node_group_keeps_symmetric_memory(monkeypatch, unguarded, world_size, same_node):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    _place(monkeypatch, world_size, same_node)

    comm = SymmMemCommunicator("tp", torch.device("cuda:0"))

    assert not comm.disabled
    assert cp_common._symm_mem_spans_group(_Coordinator(cpu_group="tp")) is True
    assert unguarded == [("symm_mem", "tp"), ("direct_cp", "tp")]


@pytest.mark.parametrize("world_size, same_node", [CROSS_NODE, SINGLE_NODE[0]])
def test_direct_cp_placement_checked_once_per_group(monkeypatch, unguarded, world_size, same_node):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    _place(monkeypatch, world_size, same_node)
    checks = []
    monkeypatch.setattr(
        parallel_state, "in_the_same_node_as", lambda group, source_rank=0: checks.append(group) or same_node
    )
    group = _Coordinator(cpu_group="tp")

    first = cp_common._symm_mem_spans_group(group)

    assert cp_common._symm_mem_spans_group(group) is first
    assert checks == ["tp"]


@pytest.mark.parametrize("world_size, same_node", [CROSS_NODE, SINGLE_NODE[0]])
def test_direct_cp_probe_does_not_keep_group_alive(monkeypatch, unguarded, world_size, same_node):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    _place(monkeypatch, world_size, same_node)
    group = _Coordinator(cpu_group="tp")
    cp_common._symm_mem_spans_group(group)
    alive = weakref.ref(group)

    del group
    gc.collect()

    assert alive() is None


def test_guard_installs_once(monkeypatch, unguarded):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    patched = custom_all_reduce._group_can_attempt_mnnvl, SymmMemCommunicator.__init__, cp_common._symm_mem_spans_group
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()

    assert (
        custom_all_reduce._group_can_attempt_mnnvl,
        SymmMemCommunicator.__init__,
        cp_common._symm_mem_spans_group,
    ) == patched


def test_vllm_with_upstream_fix_is_left_alone(monkeypatch, restore_vllm):
    unpatched = (
        custom_all_reduce._group_can_attempt_mnnvl,
        SymmMemCommunicator.__init__,
        cp_common._symm_mem_spans_group,
    )
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: object() if name == cross_node_symm_mem._UPSTREAM_FIX_MODULE else find_spec(name, *args),
    )

    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()

    assert (
        custom_all_reduce._group_can_attempt_mnnvl,
        SymmMemCommunicator.__init__,
        cp_common._symm_mem_spans_group,
    ) == unpatched
