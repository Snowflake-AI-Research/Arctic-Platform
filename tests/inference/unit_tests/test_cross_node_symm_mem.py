import importlib.util

import pytest
import torch
import torch.distributed as dist
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import custom_all_reduce
from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator

from arctic_platform.inference.vllm import cross_node_symm_mem


@pytest.fixture
def restore_vllm(monkeypatch):
    monkeypatch.setattr(custom_all_reduce, "_group_can_attempt_mnnvl", custom_all_reduce._group_can_attempt_mnnvl)
    monkeypatch.setattr(SymmMemCommunicator, "__init__", SymmMemCommunicator.__init__)


@pytest.fixture
def symm_mem_init(monkeypatch, restore_vllm):
    """The unguarded SymmMemCommunicator.__init__ only records its call."""
    calls = []

    def init(self, group, device, *args, **kwargs):
        calls.append(group)
        self.disabled = False

    monkeypatch.setattr(SymmMemCommunicator, "__init__", init)
    monkeypatch.setattr(cross_node_symm_mem, "_vllm_has_upstream_fix", lambda: False)
    return calls


def _place(monkeypatch, world_size, same_node):
    monkeypatch.setattr(dist, "get_world_size", lambda group: world_size)
    monkeypatch.setattr(parallel_state, "in_the_same_node_as", lambda group, source_rank=0: same_node)


def test_cross_node_custom_allreduce_never_attempts_mnnvl(symm_mem_init):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()

    # No process group: the answer must not depend on a collective.
    assert custom_all_reduce._group_can_attempt_mnnvl(None, torch.device("cuda:0")) is False


def test_cross_node_group_skips_symmetric_memory(monkeypatch, symm_mem_init):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    _place(monkeypatch, 16, [True] * 8 + [False] * 8)

    comm = SymmMemCommunicator("tp", torch.device("cuda:0"))

    assert comm.disabled
    assert symm_mem_init == []


@pytest.mark.parametrize("world_size, same_node", [(8, [True] * 8), (1, [False])])
def test_single_node_group_builds_symmetric_memory(monkeypatch, symm_mem_init, world_size, same_node):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    _place(monkeypatch, world_size, same_node)

    comm = SymmMemCommunicator("tp", torch.device("cuda:0"))

    assert not comm.disabled
    assert symm_mem_init == ["tp"]


def test_guard_installs_once(monkeypatch, symm_mem_init):
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()
    gate, init = custom_all_reduce._group_can_attempt_mnnvl, SymmMemCommunicator.__init__
    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()

    assert custom_all_reduce._group_can_attempt_mnnvl is gate
    assert SymmMemCommunicator.__init__ is init


def test_vllm_with_upstream_fix_is_left_alone(monkeypatch, restore_vllm):
    gate, init = custom_all_reduce._group_can_attempt_mnnvl, SymmMemCommunicator.__init__
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: object() if name == cross_node_symm_mem._UPSTREAM_FIX_MODULE else find_spec(name, *args),
    )

    cross_node_symm_mem.ensure_cross_node_symm_mem_guard()

    assert custom_all_reduce._group_can_attempt_mnnvl is gate
    assert SymmMemCommunicator.__init__ is init
