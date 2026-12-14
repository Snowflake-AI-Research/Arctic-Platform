"""Keep TP groups that span nodes out of symmetric-memory setup.

A tensor-parallel group spanning nodes that share no multi-node NVLink (MNNVL)
fabric hangs vLLM 0.34 while it builds its communicators and model
(https://github.com/vllm-project/vllm/issues/59185). Each of these checks only
local GPU capabilities, then makes a symmetric-memory rendezvous across the
whole group; it fails, or returns no multicast address, on some ranks, which go
on, while the rest wait for them:

- ``CustomAllreduce``: ``_group_can_attempt_mnnvl`` passes on every Blackwell
  rank, which then enters ``_init_mnnvl_buffer``.
- ``SymmMemCommunicator``: for any group of a world size it supports (2, 4, 6,
  8), wherever its ranks are.
- Direct context parallelism (``cp_common._symm_mem_spans_group``): probes any
  group that is not on one node, e.g. for sparse-MLA ``shard_q`` buffers.

Hopper ranks all fail those capability checks, so their cross-node groups use
NCCL. This makes every cross-node group do the same: ``_group_can_attempt_mnnvl``
answers False on every rank, so ``CustomAllreduce`` disables itself before any
rendezvous; ``SymmMemCommunicator`` stays disabled; and the direct-CP probe
answers False, so those exchanges use NCCL. Single-node groups are untouched,
and so is the engine config. On nodes that do share an MNNVL fabric it gives up
these cross-node symmetric-memory paths.

Not covered, as they are model-specific kernels: the GEMM-RS/AR workspaces
(Kimi K3, DeepSeek V4.1, Muse Spark) and Kimi K3's latent-MoE tail fusion, which
the upstream fix also guards, and other models' own symmetric-memory kernels.

Remove once the vLLM pin includes https://github.com/vllm-project/vllm/pull/59208
(first released in v0.35.0), which gates these on a shared NVLink fabric. Until
then, a vLLM that has it (it adds ``nvlink_fabric``) is left alone.
"""

from __future__ import annotations

import importlib.util
import logging
import weakref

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
    from vllm.v1.attention.ops import cp_common

    # in_the_same_node_as is a collective. Each caller below is reached by
    # every rank of the group together, so every rank reaches it.
    def spans_nodes(group) -> bool:
        return dist.get_world_size(group) > 1 and not all(parallel_state.in_the_same_node_as(group, source_rank=0))

    if not getattr(custom_all_reduce._group_can_attempt_mnnvl, _MARKER, False):

        # vLLM asks only for a group that spans nodes. The answer is the same
        # on every rank, so they all take the same early return.
        def _group_can_attempt_mnnvl(group, device) -> bool:
            return False

        setattr(_group_can_attempt_mnnvl, _MARKER, True)
        custom_all_reduce._group_can_attempt_mnnvl = _group_can_attempt_mnnvl

    if not getattr(SymmMemCommunicator.__init__, _MARKER, False):
        original_init = SymmMemCommunicator.__init__

        def __init__(self, group, device, *args, **kwargs):
            if spans_nodes(group):
                self.disabled = True
                logger.warning("Cross-node TP group: symmetric-memory all-reduce disabled, using NCCL")
                return
            original_init(self, group, device, *args, **kwargs)

        setattr(__init__, _MARKER, True)
        SymmMemCommunicator.__init__ = __init__

    if not getattr(cp_common._symm_mem_spans_group, _MARKER, False):
        original_probe = cp_common._symm_mem_spans_group
        # Cached per group, as the original is, but weakly: a cached group would
        # keep its Gloo group and store sockets open after vLLM destroys it,
        # which semi-persistence must not dump.
        cross_node_groups = weakref.WeakSet()
        single_node_groups = weakref.WeakSet()

        def _symm_mem_spans_group(group) -> bool:
            if group in cross_node_groups:
                return False
            if group not in single_node_groups:
                if spans_nodes(group.cpu_group):
                    logger.warning("Cross-node TP group: direct context-parallel exchanges use NCCL")
                    cross_node_groups.add(group)
                    return False
                single_node_groups.add(group)
            return original_probe(group)

        setattr(_symm_mem_spans_group, _MARKER, True)
        cp_common._symm_mem_spans_group = _symm_mem_spans_group
