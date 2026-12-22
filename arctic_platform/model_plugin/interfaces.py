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

"""The methods and attributes a contract model's own modules implement: one protocol per role a module plays.

The platform calls these hooks on the modules a model builds; model code never calls ``torch.distributed``. Each
protocol is the single statement of its hook's signature and obligations (``docs/model-plugins/spec.md`` §7 refers
here).

Declare the roles a module plays by listing the protocols as bases after ``nn.Module``::

    class AcmeMoE(nn.Module, StackedMoEModule): ...

========================  ===============================================  ==========================
Role                      Protocol                                         Required
========================  ===============================================  ==========================
Trainer model             :class:`CausalLM`                                always
Output transform          :class:`ComputesLogits`                          optional
Linear logit transform    :class:`LinearLogitTransform`                    optional (enables vocab tiling)
Vision encoder            :class:`VisionEncoder`                           optional (Day-1 VLM training)
Non-checkpointed buffers  :class:`InitializesBuffers`                      if the module has them
Sequence mixing           :class:`SequenceMixingModule`                    every layer and sub-layer
                                                                           with a mixer
MoE routing               :class:`RoutedModule`                            every expert layer
Stacked experts           :class:`StackedMoEModule`                        with ``StackedExpertLayer``
========================  ===============================================  ==========================
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol
from typing import runtime_checkable

import torch
from torch import nn

if TYPE_CHECKING:
    from arctic_platform.model_plugin.experts import ExpertShard


@runtime_checkable
class CausalLM(Protocol):
    """The trainer model ``build_model(config, options)`` returns (spec §7.2).

    Decoder layer ``i``'s parameters and buffers live under ``model.layers.<i>.``; embeddings, the final norm and
    ``lm_head`` live outside. Layer count and kinds come from ``config``, so one implementation serves every size.
    """

    config: Any
    """The model's config, kept as given to ``build_model``."""

    lm_head: nn.Module
    """Hidden states ``[..., D]`` to logits ``[..., V]``, used unless the model is also :class:`ComputesLogits`."""

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        """The final hidden states ``[1, T_local, D]`` (after the final norm, before ``lm_head``).

        Models that support multimodal embedding injection may additionally accept an optional keyword
        ``inputs_embeds: torch.Tensor | None = None``.
        """
        ...


@runtime_checkable
class ComputesLogits(Protocol):
    """A trainer model with an output transform, such as muP output scaling or logit softcapping."""

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Logits ``[..., V]`` of hidden states ``[..., D]``, used instead of ``lm_head(hidden)``.

        MUST be token-wise: the platform calls it on chunks of tokens and recomputes each chunk in backward.
        """
        ...


@runtime_checkable
class LinearLogitTransform(Protocol):
    """Declarative ``cap * tanh(lm_head(hidden) * scale / cap)`` transform that composes with vocab-tiled CE.

    When a model exposes ``ap_logit_scale`` and ``ap_logit_softcap`` (and uses a standard bias-free linear
    ``lm_head``), ``token_logprobs`` on CUDA automatically dispatches to vocab-tiled streaming log-sum-exp
    (``chunked_lm_head_logprobs``) so not even a ``[token_chunk, vocab_size]`` logits tensor is materialized.
    """

    ap_logit_scale: float
    ap_logit_softcap: float | None


@runtime_checkable
class VisionEncoder(Protocol):
    """Optional multimodal encoder hook for Day-1 VLM training beyond Day-0 pass-through vision towers."""

    image_token_id: int
    video_token_id: int | None

    def encode_media(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Encode packed visual patches into ``[N_visual_tokens, D_text]`` embeddings to scatter into text slots."""
        ...


@runtime_checkable
class InitializesBuffers(Protocol):
    """A module with buffers that are computed rather than checkpointed (a rotary ``inv_freq``, counters)."""

    def ap_init_buffers(self) -> None:
        """Recompute this module's non-checkpointed buffers in place, on their current device."""
        ...


@runtime_checkable
class SequenceMixingModule(Protocol):
    """A module whose core mixes information across tokens: a layer or sub-layer bound to a mixer (spec §7.3)."""

    ap_layer_type: str
    """This module's entry in the config's ``layer_types``, or its manifest ``[sublayer_types]`` entry."""

    mix: Callable[..., Any]
    """``mix(*tensors, cu_seqlens, shard, **state) -> output | (output, *extras)``: the sequence-mixing core."""


@runtime_checkable
class RoutedModule(Protocol):
    """A mixture-of-experts module whose routing the platform owns (spec §7.6, §7.7)."""

    route: Callable[..., tuple[torch.Tensor, ...]]
    """``route(tokens [N, D], routed: Tensor | None = None, ...) -> (selected [N, top_k], ...)``."""


@runtime_checkable
class StackedMoEModule(RoutedModule, Protocol):
    """A :class:`RoutedModule` with routed experts stacked on dim 0."""

    num_experts: int
    """Routed experts in the full, unsharded layer."""

    def experts_core(
        self,
        tokens: torch.Tensor,
        selected: torch.Tensor,
        weights: torch.Tensor,
        *,
        shard: ExpertShard,
    ) -> torch.Tensor:
        """The summed contribution ``[N, D]`` of the experts ``shard`` holds."""
        ...
