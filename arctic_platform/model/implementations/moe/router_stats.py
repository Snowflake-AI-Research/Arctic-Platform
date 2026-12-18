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
"""Per-step router health statistics as a trainer ``MetricsCallback``.

Hooks every ``TokenChoiceTopKRouter`` when ``router_stats_sample_stride`` > 0. The load-balancing buffer
``tokens_per_expert`` accumulates for the life of the model and counts router-replay pad rows, which replay
zero-fills, as ``top_k`` tokens on expert 0. These statistics keep their own per-request accumulator instead:

- ``tokens_per_expert``: the router's own histogram, less the pad rows' ``top_k`` on expert 0. A real top-k never
  repeats an expert, so a row of zeros is a pad row.
- ``entropy_sum`` / ``sampled_tokens``: entropy (nats) of the router's normalized scores, on every
  ``stride``-th token from an offset that advances each observed call.
- ``replay_agreement_sum`` / ``replayed_tokens``: on the same sample, for tokens whose ``routed_experts`` are
  true replays (not ``ROUTER_REPLAY_FRESH``), the fraction of those experts the router's own top-k also picks.
  Fresh-replay rows are excluded: the router already replaced them with its own choice, so agreement would be
  1.0 by construction.
- ``margin_histogram``: on the same sample (alignment padding included, as below), how many tokens have each top-k
  margin, the router's ``top_k``-th
  minus its next score as routing ranks them (with the expert bias). Bin 0 counts margins below
  ``MARGIN_EDGES[0]``, bin ``i`` margins in ``[MARGIN_EDGES[i - 1], MARGIN_EDGES[i])`` and the last bin margins of
  ``MARGIN_EDGES[-1]`` or more; the bins sum to ``sampled_tokens``.

Totals are taken on every ``call_stride``-th router call only. Scheduled padding calls and activation-checkpoint
reruns are not counted; sequence-parallel alignment padding the router does route is. Forward-only calls,
including reference logprobs, are included. A request that fails still advances the call and token offsets.

Each forward-backward or forward-only request starts from zero and, once it returns on this rank, logs this rank's
totals with ``Reduce.SUM``; a non-finite total raises instead of reporting. The caller sums a request's reports over
the ranks only once it succeeded on all of them, and a step's over its requests, so a failed request adds nothing; no
collective runs, so nothing here can fail or delay an optimizer step.

After each optimizer step, rank 0 also logs ``router_gate_drift`` with ``Reduce.RANK0``: per router, the gate
weight's Frobenius distance from the copy rank 0 took at ``post_init`` relative to that copy's norm, and the minimum
and 5th percentile (linear interpolation) over experts of the cosine between each expert's row and its copy. The
copy lives in host memory in the weight's dtype; a trainer that restores a checkpoint after ``post_init`` measures
from the weights it built the model with. ``steps_since_reference`` counts the ``post_step`` calls since the copy.
An unchanged zero row has cosine 1; a zero reference gate has relative distance 0 if unchanged and ``None`` otherwise.
"""

from __future__ import annotations

from typing import Any
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F

from arctic_platform.common.callbacks import MetricsCallback
from arctic_platform.common.callbacks import Reduce
from arctic_platform.common.callbacks import Trainer
from arctic_platform.model.implementations.debug.config import router_stats_strides
from arctic_platform.model.implementations.moe.layers.moe import ROUTER_REPLAY_FRESH
from arctic_platform.model.implementations.moe.layers.moe import TokenChoiceTopKRouter
from arctic_platform.model.recompute import in_recompute
from arctic_platform.model.recompute import install_recompute_detector

_TOTALS = ("sampled_tokens", "entropy_sum", "replayed_tokens", "replay_agreement_sum")
_DRIFT = ("relative_distance", "row_cosine_min", "row_cosine_p05")
# Four bins per decade from 1e-6 to 1, so the counts of margins below 1e-4, 1e-3 and 1e-2 are sums of whole bins.
MARGIN_EDGES = tuple(10.0 ** (exponent / 4) for exponent in range(-24, 1))


class RouterStatsCallback(MetricsCallback):
    """Every EP/SP rank hooks the same routers, which see disjoint tokens before expert dispatch."""

    def __init__(self, training_config: Mapping[str, Any]) -> None:
        super().__init__(training_config)
        self._stride, self._call_stride = router_stats_strides(training_config)
        self._counting = True
        self._layers: list[tuple[str, torch.Tensor]] = []
        self._calls: list[int] = []
        self._gates: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        self._steps = 0

    @classmethod
    def enabled(cls, training_config: Mapping[str, Any]) -> bool:
        return bool(router_stats_strides(training_config)[0])

    def post_init(self, trainer: Trainer) -> None:
        for name, router in trainer.model.named_modules():
            if self._stride == 0 or not isinstance(router, TokenChoiceTopKRouter):
                continue
            if router.top_k < 2:
                raise ValueError(f"router_stats cannot read {name}: a top-1 replay pad row looks like expert 0")
            if router.top_k >= router.num_experts:
                raise ValueError(f"router_stats cannot read {name}: it routes to every expert, so it has no margin")
            # An adapter's update would be missing from the drift, and ZeRO-3 leaves each rank a partition.
            if not isinstance(router.gate, torch.nn.Linear) or router.gate.weight.shape != (
                router.num_experts,
                router.gate.in_features,
            ):
                raise NotImplementedError(f"router_stats needs {name}'s gate as a whole nn.Linear on each rank")
            weight = router.gate.weight
            totals = torch.zeros(
                router.num_experts + len(_TOTALS) + len(MARGIN_EDGES) + 1, dtype=torch.float32, device=weight.device
            )
            edges = torch.tensor(MARGIN_EDGES, dtype=torch.float64, device=weight.device)
            router.register_forward_hook(self._hook(len(self._layers), totals, edges), with_kwargs=True)
            self._layers.append((name, totals))
            self._calls.append(0)
            if trainer.rank == 0:
                self._gates.append((name, weight, weight.detach().to("cpu", copy=True)))
        if self._stride > 0 and not self._layers:
            raise ValueError(
                "router_stats_sample_stride > 0 but the model has no TokenChoiceTopKRouter; "
                "disable the stride or use a MoE model that exposes that router"
            )
        install_recompute_detector()

    def pre_fwd_bwd(self, trainer: Trainer) -> None:
        self._drop()

    def pre_fwd_only(self, trainer: Trainer) -> None:
        self._drop()

    def post_fwd_bwd(self, trainer: Trainer, result: dict) -> None:
        self._report()

    def post_fwd_only(self, trainer: Trainer, result: dict) -> None:
        self._report()

    def post_step(self, trainer: Trainer) -> None:
        self._steps += 1
        if not self._gates:
            return
        drift = []
        with torch.no_grad():
            for _, weight, initial in self._gates:
                current, reference = weight.float(), initial.to(weight.device).float()
                cosine = F.cosine_similarity(current, reference, dim=1)
                cosine = cosine.masked_fill((current == 0).all(dim=1) & (reference == 0).all(dim=1), 1.0)
                reference_norm = torch.linalg.vector_norm(reference)
                change_norm = torch.linalg.vector_norm(current - reference)
                zero_reference = reference_norm == 0
                distance = change_norm / torch.where(zero_reference, torch.ones_like(reference_norm), reference_norm)
                undefined = zero_reference & (change_norm != 0)
                drift.append(torch.stack([distance, cosine.min(), torch.quantile(cosine, 0.05), undefined.float()]))
        rows = torch.stack(drift).cpu().tolist()
        names = [name for name, _, _ in self._gates]
        routers = {
            name: dict(zip(_DRIFT, [None if row[3] else row[0], *row[1:3]], strict=True))
            for name, row in zip(names, rows, strict=True)
        }
        self.log("router_gate_drift", {"steps_since_reference": self._steps, "routers": routers})

    def pre_fwd_bwd_microbatch(self, trainer: Trainer, is_padding: bool) -> None:
        self._counting = not is_padding

    def pre_fwd_only_microbatch(self, trainer: Trainer, is_padding: bool) -> None:
        self._counting = not is_padding

    def post_fwd_bwd_microbatch(self, trainer: Trainer, is_padding: bool) -> None:
        self._counting = True

    def post_fwd_only_microbatch(self, trainer: Trainer, is_padding: bool) -> None:
        self._counting = True

    def _drop(self) -> None:
        """Start from zero, whatever a request that failed on this rank left behind."""
        self._counting = True
        for _, totals in self._layers:
            totals.zero_()

    def _report(self) -> None:
        rows = torch.cat([totals for _, totals in self._layers]).cpu().numpy()
        if not np.isfinite(rows).all():
            # JSON carries a NaN as null, which a caller's sum or ratio cannot take.
            raise FloatingPointError("non-finite router statistics")
        offset, width = 0, len(_TOTALS) + len(MARGIN_EDGES) + 1
        report = {}
        for name, totals in self._layers:
            row = rows[offset : offset + totals.numel()]
            experts = totals.numel() - width
            report[name] = {
                "tokens_per_expert": row[:experts],
                **dict(zip(_TOTALS, map(float, row[experts : experts + len(_TOTALS)]), strict=True)),
                "margin_histogram": row[experts + len(_TOTALS) :],
            }
            offset += totals.numel()
        self.log("router_stats", report, reduce=Reduce.SUM)

    def _hook(self, layer: int, totals: torch.Tensor, edges: torch.Tensor):
        @torch.compiler.disable
        def accumulate(router: TokenChoiceTopKRouter, args, kwargs, output) -> None:
            if not self._counting or in_recompute():
                return
            call, self._calls[layer] = self._calls[layer], self._calls[layer] + 1
            if call % self._call_stride:
                return
            offset = call // self._call_stride % self._stride
            x = args[0]
            expert_bias = args[1] if len(args) > 1 else kwargs.get("expert_bias")
            selected, histogram = output[1], output[2]
            experts, top_k = router.num_experts, router.top_k
            with torch.no_grad():
                real = selected[:, 0] != selected[:, 1]
                totals[:experts].add_(histogram)
                totals[0].add_(real.sum(), alpha=top_k).sub_(top_k * len(x))

                picks = torch.arange(min(offset, len(x)), len(x), self._stride, device=x.device)
                sampled = real.index_select(0, picks).to(totals.dtype)
                logits = router.gate_logits(x.index_select(0, picks)).to(torch.float32)
                log_scores = F.logsigmoid(logits) if router.score_func == "sigmoid" else logits
                log_probs = log_scores.log_softmax(-1)
                entropy = -(log_probs.exp() * log_probs).sum(-1)
                scores = router.route_scores(logits)
                ranked = scores if expert_bias is None else scores + expert_bias
                kept, dropped = torch.topk(ranked, top_k + 1, dim=-1).values[:, -2:].unbind(-1)
                bins = torch.bucketize((kept - dropped).double(), edges, right=True)
                totals[experts + len(_TOTALS) :].index_add_(0, bins, sampled)
                sampled_tokens = sampled.sum()
                sums = [sampled_tokens, sampled @ entropy]
                routed_experts = kwargs.get("routed_experts")
                if routed_experts is not None:
                    # Compare against the caller's routed_experts, not output[1]: with fresh_replay_routing,
                    # FRESH rows are already replaced by the router's own top-k in ``selected``.
                    own = torch.topk(ranked, top_k, dim=-1).indices
                    routed = routed_experts.index_select(0, picks)
                    replayed = sampled * (routed[:, 0] != ROUTER_REPLAY_FRESH).to(totals.dtype)
                    hits = (own.unsqueeze(-1) == routed.unsqueeze(-2)).any(-1)
                    sums += [replayed.sum(), replayed @ hits.to(totals.dtype).mean(-1)]
                totals[experts : experts + len(sums)].add_(torch.stack(sums))

        return accumulate
