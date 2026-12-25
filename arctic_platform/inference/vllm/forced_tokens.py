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

"""Rescoring on the vLLM-aligned sampler: a request generates output tokens it is given.

A request whose ``SamplingParams.extra_args`` holds :data:`FORCED_TOKENS_KEY` lists its output tokens; the logits
processor :class:`ForcedTokens` keeps only the given token on the row that samples each, so the engine generates
exactly those tokens. The engine reports logprobs from the logits before any processor (vLLM's default
``logprobs_mode``, ``raw_logprobs``), so each given token gets the logprob the model assigns it at temperature 1. On
the batch-invariant sampler that is, bitwise, the logprob the token got when the sampler generated it under the same
weights, whatever else the step held: a trainer can rescore its sequences on the sampler after a weight sync instead
of reproducing the sampler's forward.

Import-light: vLLM loads logits processor classes in the frontend process too.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

from arctic_platform.common.vllm_aligned_sampler import FORCED_TOKENS_KEY
from arctic_platform.common.vllm_aligned_sampler import FORCED_TOKENS_PROCESSOR as PROCESSOR

__all__ = ["FORCED_TOKENS_KEY", "PROCESSOR", "ForcedTokens", "rescoring_sampling_params"]


def rescoring_sampling_params(output_tokens: Sequence[int], **overrides: Any) -> dict[str, Any]:
    """Sampling parameters that make a request generate ``output_tokens`` and return each one's logprob."""
    tokens = [int(t) for t in output_tokens]
    if not tokens:
        raise ValueError("rescoring needs at least one output token")
    # No min_tokens: it masks the stop tokens before the processor runs, so a given final EOS could not be kept.
    params: dict[str, Any] = {
        "max_tokens": len(tokens),
        "ignore_eos": True,
        "temperature": 1.0,
        "logprobs": 0,
        "extra_args": {FORCED_TOKENS_KEY: tokens},
    }
    params.update(overrides)
    return params


class ForcedTokens(LogitsProcessor):
    """Keeps only a request's given token on each of its rows (see the module docstring)."""

    def __init__(self, vllm_config: Any, req_states: Any) -> None:
        import torch

        self.prompt_len = req_states.prompt_len
        self.max_len = vllm_config.model_config.max_model_len
        self.forced = torch.full((req_states.max_num_reqs, self.max_len), -1, dtype=torch.int32,
                                 device=req_states.device)  # fmt: skip
        self.active = torch.zeros(req_states.max_num_reqs, dtype=torch.bool, device=req_states.device)

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        tokens = (sampling_params.extra_args or {}).get(FORCED_TOKENS_KEY)
        if tokens is None:
            return
        if not tokens or any(not isinstance(t, int) or t < 0 for t in tokens):
            raise ValueError(f"{FORCED_TOKENS_KEY} must be a non-empty list of token ids")
        if sampling_params.max_tokens is not None and sampling_params.max_tokens > len(tokens):
            raise ValueError(f"{FORCED_TOKENS_KEY} gives {len(tokens)} tokens for max_tokens={sampling_params.max_tokens}")

    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        import torch

        tokens = (sampling_params.extra_args or {}).get(FORCED_TOKENS_KEY)
        self.forced[req_idx].fill_(-1)
        self.active[req_idx] = tokens is not None
        if tokens is None:
            return False
        if len(tokens) > self.max_len:
            raise ValueError(f"{FORCED_TOKENS_KEY} gives {len(tokens)} tokens, more than max_model_len {self.max_len}")
        self.forced[req_idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32, device=self.forced.device)
        return True

    def apply(self, logits: Any, ctx: Any) -> Any:
        import torch

        slots = ctx.expanded_idx_mapping.long()
        # The row at position p samples output token p + 1 - prompt_len.
        index = (ctx.pos.long() + 1 - self.prompt_len.gpu[slots].long()).clamp(0, self.max_len - 1)
        token = self.forced[slots, index].long()
        rows = self.active[slots] & (token >= 0)
        keep = torch.arange(logits.shape[1], device=logits.device)[None, :] == token[:, None]
        logits.masked_fill_(rows[:, None] & ~keep, float("-inf"))
        return logits
