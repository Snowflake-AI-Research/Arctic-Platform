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
"""Auxiliary-loss-free expert load balancing (https://arxiv.org/abs/2408.15664), opt in per training job.

``training_config.moe_expert_bias_update_rate`` = ``u`` > 0 turns it on; absent, None or 0 installs nothing.

- ``ExpertLoadCallback`` counts, per forward-backward request and per ``MoE`` layer that owns an ``expert_bias``, the
  experts its router used for each token: under router replay the replayed experts, otherwise the router's own top-k.
  It follows ``RouterStatsCallback``'s counting rules: scheduled padding microbatches, activation-checkpoint reruns
  and replay pad rows (zero-filled, so ``top_k`` picks of expert 0) are not counted. Each request starts from zero
  and, once it returns on this rank, logs ``moe_expert_load`` with ``Reduce.SUM``; a forward-only request logs
  zeros, so every request reports the same keys and a caller can sum a step's requests whatever their kinds. The
  caller sums a request's reports over the ranks only once it succeeded on all of them.
- ``update_expert_bias`` applies, once per optimizer step that was applied, given the step's load ``c`` summed over
  every rank: ``expert_bias += d - mean(d)`` with ``d = u * sign(mean(c) - c)``. Every rank gets the same ``c``, so
  every rank computes the same bias; no collective runs. The bias only selects experts, never weights them. The
  caller must deliver the new bias to inference engines: a LoRA weight sync sends adapters only, and among the
  full-weight vLLM packers only those that map ``mlp.expert_bias`` to ``mlp.gate.e_score_correction_bias`` (GLM-5.3,
  MiniMax-M2, Nemotron-H) send it; ``pack_routed_experts_to_vllm`` alone drops it.
"""

from __future__ import annotations

import math
from typing import Any
from typing import Mapping

import numpy as np
import torch
from torch import nn

from arctic_platform.common.callbacks import MetricsCallback
from arctic_platform.common.callbacks import Reduce
from arctic_platform.common.callbacks import Trainer
from arctic_platform.model.implementations.moe.layers.moe import MoE
from arctic_platform.model.recompute import in_recompute
from arctic_platform.model.recompute import install_recompute_detector

RATE_KEY = "moe_expert_bias_update_rate"


def expert_bias_update_rate(training_config: Mapping[str, Any]) -> float:
    """``training_config.moe_expert_bias_update_rate``; absent or None is 0.0, which is off."""
    rate = float(training_config.get(RATE_KEY) or 0.0)
    if not (math.isfinite(rate) and rate >= 0.0):
        raise ValueError(f"{RATE_KEY} must be a finite number >= 0, got {rate}")
    return rate


def biased_moe_layers(model: nn.Module) -> list[tuple[str, MoE]]:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, MoE) and m.expert_bias is not None]


class ExpertLoadCallback(MetricsCallback):
    """Observational: counts routed tokens per expert. ``update_expert_bias`` is the step that uses them."""

    def __init__(self, training_config: Mapping[str, Any]) -> None:
        super().__init__(training_config)
        self._counting = False
        self._layers: list[tuple[str, torch.Tensor]] = []

    @classmethod
    def enabled(cls, training_config: Mapping[str, Any]) -> bool:
        return expert_bias_update_rate(training_config) > 0.0

    def post_init(self, trainer: Trainer) -> None:
        for name, moe in biased_moe_layers(trainer.model):
            if moe.router.top_k < 2:
                raise ValueError(f"{RATE_KEY} cannot count {name}: a top-1 replay pad row looks like expert 0")
            if moe.expert_bias.dtype != torch.float32:
                raise NotImplementedError(f"{RATE_KEY} needs an fp32 expert_bias, {name} has {moe.expert_bias.dtype}")
            counts = torch.zeros(moe.router.num_experts, dtype=torch.int64, device=moe.expert_bias.device)
            moe.router.register_forward_hook(self._hook(counts))
            self._layers.append((name, counts))
        if not self._layers:
            raise ValueError(f"{RATE_KEY} > 0 but the model has no MoE layer with an expert_bias")
        install_recompute_detector()

    def pre_fwd_bwd(self, trainer: Trainer) -> None:
        self._start()

    def pre_fwd_only(self, trainer: Trainer) -> None:
        self._start()

    def pre_fwd_bwd_microbatch(self, trainer: Trainer, is_padding: bool) -> None:
        self._counting = not is_padding

    def post_fwd_bwd_microbatch(self, trainer: Trainer, is_padding: bool) -> None:
        self._counting = False

    def post_fwd_bwd(self, trainer: Trainer, result: dict) -> None:
        self._report()

    def post_fwd_only(self, trainer: Trainer, result: dict) -> None:
        self._report()  # zeros: forward-only calls are never counted

    def _start(self) -> None:
        """Start from zero, whatever a request that failed on this rank left behind."""
        self._counting = False
        for _, counts in self._layers:
            counts.zero_()

    def _report(self) -> None:
        load = {name: counts.to("cpu", copy=True).numpy() for name, counts in self._layers}
        self.log("moe_expert_load", load, Reduce.SUM)

    def _hook(self, counts: torch.Tensor):
        @torch.compiler.disable
        def accumulate(router, args, output) -> None:
            if not self._counting or in_recompute():
                return
            selected, histogram = output[1], output[2]
            with torch.no_grad():
                # RouterStatsCallback's pad-row rule (a real top-k never repeats an expert), without a host sync.
                pad_rows = (selected[:, 0] == selected[:, 1]).sum()
                counts.add_(histogram.to(torch.int64))
                counts[0].sub_(pad_rows * router.top_k)

        return accumulate


@torch.no_grad()
def update_expert_bias(model: nn.Module, load: Mapping[str, Any], rate: float) -> dict[str, np.ndarray]:
    """Apply one step's update to every biased MoE layer from ``load`` (its counts summed over every rank).

    Returns each layer's new bias. Computed in float64 on the host, so every rank adds the same fp32 step.
    """
    updated = {}
    for name, moe in biased_moe_layers(model):
        counts = torch.as_tensor(np.asarray(load[name]), dtype=torch.float64)
        step = rate * torch.sign(counts.mean() - counts)
        step -= step.mean()
        moe.expert_bias.add_(step.to(device=moe.expert_bias.device, dtype=moe.expert_bias.dtype))
        updated[name] = moe.expert_bias.to("cpu", copy=True).numpy()
    return updated
