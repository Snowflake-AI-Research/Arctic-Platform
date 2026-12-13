"""Keep TP groups that span nodes out of symmetric-memory setup.

A tensor-parallel group spanning nodes that share no multi-node NVLink (MNNVL)
fabric hangs vLLM 0.34 while it builds its communicators
(https://github.com/vllm-project/vllm/issues/59185):

- ``CustomAllreduce``: ``_group_can_attempt_mnnvl`` checks compute capability
  and local multicast support, not a shared fabric, so on Blackwell every rank
  passes it and enters ``_init_mnnvl_buffer``. Its symmetric-memory rendezvous
  fails, or returns no multicast address, on some ranks, which go on, while
  the rest wait in ``dist.barrier`` for them.
- ``SymmMemCommunicator``: enters the same rendezvous for any group of a world
  size it supports (2, 4, 6, 8), wherever its ranks are.

Hopper ranks all fail that capability check, so their cross-node groups use
NCCL. This makes every cross-node group do the same: ``_group_can_attempt_mnnvl``
answers False on every rank, so ``CustomAllreduce`` disables itself before any
rendezvous, and ``SymmMemCommunicator`` stays disabled for a group that is not
on one node. Single-node groups are untouched, and so is the engine config.
On nodes that do share an MNNVL fabric it gives up the cross-node custom
collectives.

Remove once the vLLM pin includes https://github.com/vllm-project/vllm/pull/59208
(first released in v0.35.0), which gates both on a shared NVLink fabric. Until
then, a vLLM that has it (it adds ``nvlink_fabric``) is left alone.
"""

from __future__ import annotations

import importlib.util
import logging

logger = logging.getLogger(__name__)

_UPSTREAM_FIX_MODULE = "vllm.distributed.device_communicators.nvlink_fabric"
_MARKER = "_arctic_cross_node_symm_mem_guard"


def _vllm_has_upstream_fix() -> bool:
    return importlib.util.find_spec(_UPSTREAM_FIX_MODULE) is not None


def ensure_cross_node_symm_mem_guard() -> None:
    if _vllm_has_upstream_fix():
        return

    import torch.distributed as dist
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators import custom_all_reduce
    from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator

    if not getattr(custom_all_reduce._group_can_attempt_mnnvl, _MARKER, False):

        # vLLM asks only for a group that spans nodes. The answer is the same
        # on every rank, so they all take the same early return.
        def _group_can_attempt_mnnvl(group, device) -> bool:
            logger.info("Cross-node TP group: custom all-reduce disabled, using NCCL")
            return False

        setattr(_group_can_attempt_mnnvl, _MARKER, True)
        custom_all_reduce._group_can_attempt_mnnvl = _group_can_attempt_mnnvl

    if not getattr(SymmMemCommunicator.__init__, _MARKER, False):
        original_init = SymmMemCommunicator.__init__

        def __init__(self, group, device, *args, **kwargs):
            # in_the_same_node_as is a collective; every rank of the group
            # builds its communicator together, so every rank reaches it.
            if dist.get_world_size(group) > 1 and not all(parallel_state.in_the_same_node_as(group, source_rank=0)):
                self.disabled = True
                logger.info("Cross-node TP group: symmetric-memory all-reduce disabled, using NCCL")
                return
            original_init(self, group, device, *args, **kwargs)

        setattr(__init__, _MARKER, True)
        SymmMemCommunicator.__init__ = __init__
