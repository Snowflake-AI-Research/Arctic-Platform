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

"""Expert layers: how a plugin's mixture-of-experts block is sharded across an expert-parallel group.

A MoE module exposes ``experts_core(tokens, selected, weights, *, shard)``: given tokens, their chosen expert ids
and gate weights, it returns the summed contribution of the experts ``shard`` holds. The platform wraps that core
so it sees every token of the expert-parallel group, and sums the ranks' contributions back. Model code never
moves tokens itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol
from typing import cast
from typing import runtime_checkable

import torch
import torch.nn.functional as F
from torch import nn

from arctic_platform.model_plugin.marks import MARKS_ATTR
from arctic_platform.model_plugin.parallel import combine_tokens
from arctic_platform.model_plugin.parallel import gather_tokens
from arctic_platform.model_plugin.parallel import group_rank
from arctic_platform.model_plugin.parallel import group_size

if TYPE_CHECKING:
    from arctic_platform.model_plugin.interfaces import StackedMoEModule

# Must equal ROUTER_REPLAY_FRESH in arctic_platform.model.implementations.moe.layers.moe, which the platform's own
# MoE layer reads: a replayed token with this id is routed by the trainer's own gate.
ROUTER_REPLAY_FRESH = -1

EXPERT_PARALLEL_SIZE_ATTR = "_ap_expert_parallel_size"


@dataclass(frozen=True)
class ExpertShard:
    """The routed experts one rank holds: a contiguous block of ``num_experts / size``, the ``rank``-th."""

    rank: int
    size: int
    num_experts: int

    def __post_init__(self):
        if self.num_experts % self.size != 0:
            raise ValueError(f"{self.num_experts} experts cannot be split across {self.size} ranks")

    @classmethod
    def full(cls, num_experts: int) -> ExpertShard:
        return cls(0, 1, num_experts)

    @property
    def per_rank(self) -> int:
        return self.num_experts // self.size

    @property
    def start(self) -> int:
        """Global id of the first expert held; local expert ``i`` is global expert ``start + i``."""
        return self.rank * self.per_rank


@runtime_checkable
class ExpertLayer(Protocol):
    """A plugin's mixture-of-experts integration: which tensors are experts, and how they are sharded.

    The modules it claims MUST be :class:`~arctic_platform.model_plugin.interfaces.RoutedModule`. Expert weights are
    stacked with the expert index as dim 0. :class:`StackedExpertLayer` implements this for
    modules that follow the ``experts_core`` contract; write your own only for a different dispatch policy.
    """

    def is_instance(self, module: nn.Module) -> bool: ...

    def num_experts(self, module: nn.Module) -> int: ...

    def expert_parameters(self, module: nn.Module) -> dict[str, nn.Parameter]: ...

    def apply_expert_parallel(self, module: nn.Module, group) -> None: ...


def shard_experts(module: nn.Module, names: list[str], group) -> None:
    """Replace each stacked expert parameter ``module.<name>`` (dotted names allowed) with this rank's block."""
    size, rank = group_size(group), group_rank(group)
    for name in names:
        owner_path, _, attribute = name.rpartition(".")
        owner = module.get_submodule(owner_path) if owner_path else module
        full = getattr(owner, attribute)
        if full.shape[0] % size != 0:
            raise ValueError(f"{name}: {full.shape[0]} experts cannot be split across {size} ranks")
        per_rank = full.shape[0] // size
        local = nn.Parameter(full.detach()[rank * per_rank : (rank + 1) * per_rank].clone())
        local.requires_grad_(full.requires_grad)
        if hasattr(full, MARKS_ATTR):
            setattr(local, MARKS_ATTR, getattr(full, MARKS_ATTR))
        setattr(owner, attribute, local)


EPDispatchBackend = Literal["all_gather", "nccl", "deepep", "uccl"]


def expert_parallel(
    module: StackedMoEModule,
    group,
    names: list[str],
    num_experts: int,
    *,
    dispatch: EPDispatchBackend = "all_gather",
) -> None:
    """Shard ``module``'s stacked experts and run its ``experts_core`` expert-parallel across ``group``.

    ``dispatch="all_gather"`` (default) all-gathers tokens across the EP group and reduce-scatters partial outputs —
    works on CPU Gloo and CUDA NCCL with zero extra dependencies.
    ``dispatch="nccl" | "deepep" | "uccl"`` routes only the tokens assigned to each rank's local experts using the
    platform's differentiable all-to-all / DeepEP / UCCL communicators (``O(T * k / EP)`` traffic instead of
    ``O(T * EP)``) while preserving exact ``experts_core`` semantics and backward gradients.
    """
    if dispatch not in ("all_gather", "nccl", "deepep", "uccl"):
        raise ValueError(
            f"unsupported EP dispatch backend {dispatch!r}; expected 'all_gather', 'nccl', 'deepep', or 'uccl'"
        )
    shard = ExpertShard(group_rank(group), group_size(group), num_experts)
    shard_experts(cast(nn.Module, module), names, group)
    core = module.experts_core

    if dispatch == "all_gather":

        def experts_core(
            tokens: torch.Tensor,
            selected: torch.Tensor,
            weights: torch.Tensor,
            *,
            shard: ExpertShard = shard,
        ) -> torch.Tensor:
            partial = core(
                gather_tokens(group, tokens),
                gather_tokens(group, selected),
                gather_tokens(group, weights),
                shard=shard,
            )
            return combine_tokens(group, partial)

    else:
        from arctic_platform.model.implementations.moe.distributed.ep_backend import get_ep_comm_module

        comm = get_ep_comm_module(dispatch)

        def experts_core(
            tokens: torch.Tensor,
            selected: torch.Tensor,
            weights: torch.Tensor,
            *,
            shard: ExpertShard = shard,
        ) -> torch.Tensor:
            pending = comm.dispatch_tokens_async(
                tokens,
                selected,
                weights,
                num_experts,
                group,
                score_before_experts=False,
            )
            dispatched, counts, state = comm.finalize_dispatch_tokens(pending)
            if dispatched.shape[0] > 0:
                local_ids = torch.repeat_interleave(
                    torch.arange(
                        shard.start,
                        shard.start + shard.per_rank,
                        device=dispatched.device,
                        dtype=selected.dtype,
                    ),
                    counts.to(dtype=torch.long),
                ).unsqueeze(1)
                unit_weights = torch.ones(
                    (dispatched.shape[0], 1),
                    device=dispatched.device,
                    dtype=weights.dtype,
                )
                local_out = core(dispatched, local_ids, unit_weights, shard=shard)
            else:
                local_out = dispatched
            return comm.combine_tokens(local_out, state)

    setattr(module, "experts_core", experts_core)  # on the instance: this module's experts, this group


def grouped_swiglu_experts(
    tokens: torch.Tensor,
    selected: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    *,
    shard: ExpertShard,
) -> torch.Tensor:
    """Fast SwiGLU routed-expert core over stacked weights ``w1/w3 [E_local, I, D]`` and ``w2 [E_local, D, I]``.

    On CUDA BF16/FP16, packs tokens assigned to local experts ``[shard.start, shard.start + shard.per_rank)`` and
    executes three fused ``torch._grouped_mm`` calls instead of a Python per-expert loop. Falls back cleanly to
    per-expert ``F.linear`` on CPU or fp32.
    """
    out = torch.zeros_like(tokens)
    per_rank = shard.per_rank
    if tokens.shape[0] == 0 or per_rank == 0:
        return out

    flat_ids = selected.reshape(-1)
    local_mask = (flat_ids >= shard.start) & (flat_ids < shard.start + per_rank)
    if not bool(local_mask.any().item()):
        return out

    top_k = selected.shape[1]
    hit_positions = local_mask.nonzero(as_tuple=False).squeeze(-1)
    token_idx = hit_positions // top_k
    local_expert = flat_ids[hit_positions] - shard.start
    hit_weights = weights.reshape(-1)[hit_positions]

    order = torch.argsort(local_expert, stable=True)
    sorted_experts = local_expert[order]
    sorted_tokens = token_idx[order]
    sorted_weights = hit_weights[order]
    counts = torch.bincount(sorted_experts, minlength=per_rank)

    x_packed = tokens[sorted_tokens]
    use_grouped_mm = (
        x_packed.is_cuda
        and x_packed.dtype in (torch.bfloat16, torch.float16)
        and w1.dtype == x_packed.dtype
        and hasattr(torch, "_grouped_mm")
    )
    if use_grouped_mm:
        offsets = counts.cumsum(dim=0, dtype=torch.int32)
        gate = torch._grouped_mm(x_packed, w1.transpose(-2, -1), offs=offsets)
        up = torch._grouped_mm(x_packed, w3.transpose(-2, -1), offs=offsets)
        y_packed = torch._grouped_mm(F.silu(gate) * up, w2.transpose(-2, -1), offs=offsets)
    else:
        chunks = x_packed.split(counts.tolist(), dim=0)
        parts = []
        for idx, chunk in enumerate(chunks):
            if chunk.shape[0] == 0:
                continue
            parts.append(F.linear(F.silu(F.linear(chunk, w1[idx])) * F.linear(chunk, w3[idx]), w2[idx]))
        y_packed = torch.cat(parts, dim=0)

    weighted = (y_packed.float() * sorted_weights.float().unsqueeze(-1)).to(out.dtype)
    out.index_add_(0, sorted_tokens, weighted)
    return out


class StackedExpertLayer:
    """An expert layer for :class:`~arctic_platform.model_plugin.interfaces.StackedMoEModule` modules: a
    ``num_experts`` attribute, experts stacked on dim 0, and an ``experts_core``.

    ``expert_names`` are the stacked expert tensors relative to the module, for example ``("experts.w1", ...)``.
    """

    module_class: type[nn.Module] = nn.Module
    expert_names: tuple[str, ...] = ()
    dispatch: EPDispatchBackend = "all_gather"

    def __init__(
        self,
        module_class: type[nn.Module] | None = None,
        expert_names: tuple[str, ...] | None = None,
        *,
        dispatch: EPDispatchBackend | None = None,
    ):
        if module_class is not None:
            self.module_class = module_class
        if expert_names is not None:
            self.expert_names = expert_names
        if dispatch is not None:
            self.dispatch = dispatch
        if len(self.expert_names) == 0:
            raise ValueError("a stacked expert layer needs at least one expert tensor name")

    def is_instance(self, module: nn.Module) -> bool:
        return isinstance(module, self.module_class)

    def num_experts(self, module: nn.Module) -> int:
        return int(cast("StackedMoEModule", module).num_experts)

    def expert_parameters(self, module: nn.Module) -> dict[str, nn.Parameter]:
        return {name: module.get_parameter(name) for name in self.expert_names}

    def apply_expert_parallel(self, module: nn.Module, group) -> None:
        expert_parallel(
            cast("StackedMoEModule", module),
            group,
            list(self.expert_names),
            self.num_experts(module),
            dispatch=self.dispatch,
        )
