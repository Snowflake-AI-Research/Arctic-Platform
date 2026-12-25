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

"""vLLM-aligned logprobs supplied by the sampler instead of reproduced on the trainer.

The batch-invariant sampler rescores a sequence under its current weights (:mod:`arctic_platform.inference.vllm.
forced_tokens`): each given token gets, bitwise, the logprob the sampler computes for it. The training forward takes
those values in the :data:`VALUES_KWARG` keyword, laid out like its ``labels``, and returns its stock logprobs with
their values replaced by them at the trained positions: ``stock + (values - stock).detach()``. The logprobs are then
the sampler's and the gradient is the stock forward's at the trainer's weights (the values must come from the same
weights: rescored after the latest weight sync, or the sampler's own logprobs for a step at the weights it sampled
with).
"""

from __future__ import annotations

import functools
from typing import Any

import torch

VALUES_KWARG = "vllm_aligned_logprobs"


def straight_through(logprobs: torch.Tensor, values: torch.Tensor, trained: torch.Tensor) -> torch.Tensor:
    """``logprobs`` with the value of ``values`` at the ``trained`` positions and the gradient of ``logprobs``."""
    if values.shape != logprobs.shape or trained.shape != logprobs.shape:
        raise ValueError(f"{VALUES_KWARG} {tuple(values.shape)} and the trained mask {tuple(trained.shape)} must have the"
                         f" logprobs' shape {tuple(logprobs.shape)}")  # fmt: skip
    values = values.to(device=logprobs.device, dtype=logprobs.dtype)
    trained = trained.to(device=logprobs.device, dtype=torch.bool)
    if not torch.isfinite(values[trained]).all():
        raise ValueError(f"{VALUES_KWARG} has a non-finite value at a trained position")
    delta = torch.where(trained, values - logprobs.detach(), torch.zeros_like(logprobs))
    return logprobs + delta


def apply_vllm_aligned_rescored(model: Any) -> None:
    """Make ``model``'s forward take :data:`VALUES_KWARG` and return its logprobs with those values.

    The forward must return a mapping with ``"logprobs"`` laid out like the ``labels`` it is given (-100 at the
    positions it does not train); a call without ``labels`` (no logprobs) passes through.
    """
    if getattr(model, "_vllm_aligned_rescored", False):
        return
    stock = model.forward

    @functools.wraps(stock)
    def forward(*args: Any, **kwargs: Any) -> Any:
        values = kwargs.pop(VALUES_KWARG, None)
        out = stock(*args, **kwargs)
        labels = kwargs.get("labels")
        logprobs = out.get("logprobs") if isinstance(out, dict) else None
        if labels is None or logprobs is None:
            return out
        if values is None:
            raise ValueError(f"vllm_aligned (rescored) needs {VALUES_KWARG}: the sampler's logprobs for the labels")
        return {**out, "logprobs": straight_through(logprobs, values, labels != -100)}

    model.forward = forward
    model._vllm_aligned_rescored = True
