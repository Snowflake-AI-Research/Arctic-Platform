# Copyright 2026 Snowflake Inc.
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

"""Opt-in dense top-k log-probs for generated tokens.

A generate request with ``return_sampled_topk_logprobs = true``, beside
``return_sampled_logprobs_only = true`` and ``logprobs = k``, gets two more
result vectors, n = ``len(token_ids)``:

- ``topk_token_ids``  int32 ``[n * k]``, row-major ``[n, k]``: per generated
  token, the k ids the sampler rated most likely, most likely first;
- ``topk_logprobs``  float32 ``[n * k]``: their log-probs, from the same row the
  sampled token's ``logprobs`` entry comes from.

A slot the sampler could not fill (fewer than k finite log-probs, as under a
grammar mask) carries id -1 and log-prob -inf. ``logprobs`` keeps its values;
where the sampled token is in the head, its head entry has the same float32
bits (vLLM scores column 0 and the top-k in one pass over the row).
The engine's rows are copied into arrays as they arrive: no ``Logprob``
objects, no per-position dicts, no detokenized candidates. A request without
the key runs vLLM's own path.

The key is refused unless the engine's draw is known to follow the returned
row: the engine's ``logprobs_mode`` is ``raw_logprobs``, and with speculative
decoding the drafter is DFlash2 (whose acceptance test reads the scores its
draft was drawn from), verified with ``rejection_sample_method = "standard"``
and adaptive verification off; a request with structured outputs needs the
engine's async scheduling (without it vLLM drops a grammar-refused draft
before verification), and ``thinking_token_budget`` is refused (its forcing
can lift a masked logit after the grammar).

vLLM coupling (the same in 0.33.0 and 0.34.0):

- ``LogprobsProcessor.from_new_request`` is the only place the request's
  ``extra_args`` is in scope; the patch gives an opted-in request a
  :class:`DenseSampleLogprobs` as its ``logprobs`` container there, and
  ``CompletionOutput.logprobs`` is that container (cumulative and final-only
  output; delta output slices it and is not supported).
- ``LogprobsProcessor._update_sample_logprobs`` receives one engine step's
  ``LogprobsLists``: ``logprob_token_ids`` and ``logprobs`` ``[m, W]``, one row
  per token emitted that step (m > 1 when speculative decoding accepts drafts),
  column 0 the emitted token and columns 1.. the batch's widest top-k, sorted.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import torch

from arctic_platform.inference.utils import require_supported_vllm_version

#: Top-level request key; the worker moves it into ``SamplingParams.extra_args``.
REQUEST_KEY = "return_sampled_topk_logprobs"

_PATCH_ATTR = "_dss_dense_sample_logprobs_patch"
_INITIAL_ROWS = 256


def stage_sampling_params(sampling_params: dict, *, sampled_logprobs_only: bool, engine: Any) -> None:
    """Move :data:`REQUEST_KEY`, if set, into ``extra_args`` in place.

    Raises:
        ValueError: the key is anything but true, or comes without
            ``return_sampled_logprobs_only = true`` and ``logprobs >= 1``, or with
            ``logprob_token_ids`` (vLLM then returns those ids in place of the top-k);
            or ``engine`` (the ``AsyncLLM``) is configured so that its draw may not
            follow the returned row (see the module docstring).
    """
    if REQUEST_KEY not in sampling_params:
        return
    value = sampling_params.pop(REQUEST_KEY)
    num_logprobs = sampling_params.get("logprobs")
    token_ids = sampling_params.get("logprob_token_ids")
    if value is not True or not sampled_logprobs_only or num_logprobs is None or num_logprobs < 1 or token_ids:
        raise ValueError(
            f"{REQUEST_KEY} must be true, with return_sampled_logprobs_only=true, logprobs >= 1 and no "
            f"logprob_token_ids; got {REQUEST_KEY}={value!r}, return_sampled_logprobs_only={sampled_logprobs_only!r}, "
            f"logprobs={num_logprobs!r}, logprob_token_ids={token_ids!r}"
        )
    mode = engine.vllm_config.model_config.logprobs_mode
    if mode != "raw_logprobs":
        raise ValueError(f"{REQUEST_KEY} needs the engine's logprobs_mode='raw_logprobs'; got {mode!r}")
    spec = engine.vllm_config.speculative_config
    if spec is not None:
        if not _builds_dflash2(spec):
            raise ValueError(
                f"{REQUEST_KEY} with speculative decoding needs the DFlash2 drafter; got speculative_config "
                f"method={spec.method!r}, model={spec.model!r}"
            )
        if spec.rejection_sample_method != "standard" or spec.enable_adaptive_verification:
            raise ValueError(
                f"{REQUEST_KEY} with speculative decoding needs rejection_sample_method='standard' and "
                f"enable_adaptive_verification off; got {spec.rejection_sample_method!r}, "
                f"{spec.enable_adaptive_verification!r}"
            )
        grammar = any(sampling_params.get(key) is not None for key in ("structured_outputs", "guided_json"))
        if grammar and not engine.vllm_config.scheduler_config.async_scheduling:
            raise ValueError(
                f"{REQUEST_KEY} with speculative decoding and structured_outputs or guided_json needs the engine's "
                "async_scheduling on"
            )
        if sampling_params.get("thinking_token_budget") is not None:
            raise ValueError(f"{REQUEST_KEY} with speculative decoding refuses thinking_token_budget")
    sampling_params["extra_args"] = {**(sampling_params.get("extra_args") or {}), REQUEST_KEY: True}


def _builds_dflash2(spec: Any) -> bool:
    # The choice and order of vllm/v1/worker/gpu/spec_decode/__init__.py::init_speculator.
    from vllm.config.speculative import XPRESS_ARCHITECTURES

    if spec.method != "dflash":
        return False
    architectures = spec.draft_model_config.architectures
    if any(arch in XPRESS_ARCHITECTURES for arch in architectures) or "LiLiCorrDraftModel" in architectures:
        return False
    return bool({"DFlash2DraftModel", "DFlash2BeamDraftModel"}.intersection(architectures))


class DenseSampleLogprobs:
    """One request's sampled-token and top-k log-probs, a row per generated token."""

    def __init__(self, num_logprobs: int):
        self.num_tokens = 0
        self._topk_ids = np.empty((_INITIAL_ROWS, num_logprobs), dtype=np.int32)
        # Column 0 is the emitted token's log-prob, columns 1.. the top-k's.
        self._logprobs = np.empty((_INITIAL_ROWS, num_logprobs + 1), dtype=np.float32)

    def append(self, token_ids: np.ndarray, logprobs: np.ndarray) -> None:
        """Copy one engine step's ``[m, W]`` rows, W >= k + 1."""
        end = self.num_tokens + len(logprobs)
        if end > len(self._logprobs):
            rows = max(end, 2 * len(self._logprobs))
            # np.resize keeps the leading rows (it repeats the data to fill).
            self._topk_ids = np.resize(self._topk_ids, (rows, self._topk_ids.shape[1]))
            self._logprobs = np.resize(self._logprobs, (rows, self._logprobs.shape[1]))
        width = self._logprobs.shape[1]
        self._topk_ids[self.num_tokens : end] = token_ids[:, 1:width]
        self._logprobs[self.num_tokens : end] = logprobs[:, :width]
        self.num_tokens = end

    def result_fields(self) -> dict[str, Any]:
        """``logprobs`` as the sampled-only path returns it, and the two dense vectors."""
        logprobs = self._logprobs[: self.num_tokens]
        topk_logprobs = np.ascontiguousarray(logprobs[:, 1:])
        topk_ids = np.where(np.isneginf(topk_logprobs), np.int32(-1), self._topk_ids[: self.num_tokens])
        return {
            "logprobs": logprobs[:, 0].tolist(),
            "topk_token_ids": torch.from_numpy(topk_ids.reshape(-1)),
            "topk_logprobs": torch.from_numpy(topk_logprobs.reshape(-1)),
        }


def ensure_dense_sample_logprobs_patch() -> None:
    """Keep an opted-in request's sample log-probs as arrays. Idempotent."""
    require_supported_vllm_version("dense sample logprobs")

    from vllm.v1.engine.logprobs import LogprobsProcessor

    if getattr(LogprobsProcessor._update_sample_logprobs, _PATCH_ATTR, False):
        return

    original_from_new_request = LogprobsProcessor.from_new_request.__func__
    original_update = LogprobsProcessor._update_sample_logprobs

    # wraps copies the wrapped function's tags, so an earlier patch of this method still finds its own.
    @functools.wraps(original_from_new_request)
    def from_new_request(cls, tokenizer, request):
        processor = original_from_new_request(cls, tokenizer, request)
        if REQUEST_KEY in (request.sampling_params.extra_args or {}):
            processor.logprobs = DenseSampleLogprobs(processor.num_logprobs)
        return processor

    def _update_sample_logprobs(self, logprobs_lists):
        if not isinstance(self.logprobs, DenseSampleLogprobs):
            original_update(self, logprobs_lists)
            return
        self.logprobs.append(logprobs_lists.logprob_token_ids, logprobs_lists.logprobs)
        # vLLM adds each token's log-prob to the float64 total in turn, within a speculative step too.
        running = np.append(self.cumulative_logprob, logprobs_lists.logprobs[:, 0])
        self.cumulative_logprob = np.cumsum(running)[-1].item()

    setattr(_update_sample_logprobs, _PATCH_ATTR, True)
    LogprobsProcessor.from_new_request = classmethod(from_new_request)
    LogprobsProcessor._update_sample_logprobs = _update_sample_logprobs
