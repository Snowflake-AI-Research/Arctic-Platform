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

"""Reject speculative drafts whose grammar rows were not built for them.

vLLM 0.32.0 fills a structured-output bitmask row from the live grammar only
until it sees a placeholder draft id (-1). Later rows, including the bonus
row, are left unconstrained. Under async scheduling the rejection sampler does
not verify that placeholder list. It verifies the drafter's own token ids,
which can be real tokens in those unconstrained rows. Both model runners do
this: V1 verifies ``spec_decode_metadata.draft_token_ids`` and V2 verifies the
ids it wrote into ``input_ids``. vLLM builds V2 for DFlash2 drafts, which V1
refuses.

That happens on the first decode step after a weight sync resumes generation
with ``pause_mode="keep"``: the pause drains the in-flight step, so the
scheduler's spec-token list is still the -1 placeholders while the runner
still holds the drafts proposed before the pause.

The scheduler records the ids each request's rows were filled for. Sampling
then rejects every draft from the first -1, so the step emits one token from
the row that was actually constrained. Drafts that were validated before the
bitmask was built are left alone.

Apply this whether or not ``ARCTIC_INFERENCE_ENABLED`` is set. DFlash on DSS
runs on the vanilla vLLM path. Remove the patch once the pinned vLLM rejects
these drafts itself.

See https://github.com/Snowflake-AI-Research/DSS-Issue-Tracker/blob/main/issues/2026-10-02-dflash-speculative-decoding-samples-tokens-outside-the-struc-c850e84c7f7d42918b0a98471d69fad8/ISSUE.md
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import torch

_APPLIED = False
_NO_OVERRIDE = object()
_OVERRIDE_ATTR = "_arctic_grammar_sample_metadata"


def attach_spec_token_ids(grammar_output: Any, scheduler_output: Any) -> Any:
    """Record the draft ids ``grammar_bitmask`` just filled rows for.

    The copy is the list as of bitmask construction. A later in-place edit of
    the scheduler output must not change which drafts sampling treats as
    validated.
    """
    if grammar_output is None:
        return None
    spec_tokens = scheduler_output.scheduled_spec_decode_tokens
    recorded = {
        req_id: list(spec_tokens[req_id])
        for req_id in grammar_output.structured_output_request_ids
        if req_id in spec_tokens
    }
    object.__setattr__(grammar_output, "spec_token_ids", recorded)
    # Requests whose -1s replace drafts the grammar refused this step
    # (``update_draft_token_ids_in_output``), as opposed to placeholders.
    refused = getattr(scheduler_output, "num_invalid_spec_tokens", None) or {}
    object.__setattr__(
        grammar_output,
        "grammar_refused",
        frozenset(req_id for req_id in recorded if refused.get(req_id)),
    )
    return grammar_output


def reject_unvalidated_drafts(
    grammar_output: Any,
    req_ids: list[str],
    metadata: Any,
) -> Any:
    """Reject each draft from the first one whose grammar row was not filled.

    ``-1`` is the rejection sampler's placeholder: a draft id of -1 is always
    rejected, and the recovered token is drawn from that position's target
    row. The row at the first -1 was filled before padding was noticed, so it
    still carries the grammar. Rows after it do not.
    """
    scheduled_by_req = getattr(grammar_output, "spec_token_ids", None) or {}
    draft_token_ids = metadata.draft_token_ids
    reject = np.zeros(draft_token_ids.shape[0], dtype=bool)
    start = 0
    for req_id, num_drafts in zip(req_ids, metadata.num_draft_tokens):
        num_drafts = int(num_drafts)
        scheduled = list(scheduled_by_req.get(req_id, ()))[:num_drafts]
        if -1 in scheduled:
            first_invalid = scheduled.index(-1)
            reject[start + first_invalid : start + num_drafts] = True
        start += num_drafts
    if not reject.any():
        return metadata
    mask = torch.from_numpy(reject).to(draft_token_ids.device, non_blocking=True)
    return replace(
        metadata,
        draft_token_ids=draft_token_ids.masked_fill(mask, -1),
    )


def refused_drafts_v2(grammar_output: Any, input_batch: Any) -> dict[str, int]:
    """Model Runner V2: per request, the index of a draft its grammar refused.

    The scheduler replaces drafts with -1 from the first one the grammar
    refuses. Drawing that position from the target row, as for a placeholder,
    makes the choice between the ratio test and the target row depend on the
    drawn id, so the emitted token stops following the target row whenever
    the proposal has mass on refused ids. The row at that index carries the
    grammar and gives the refused id probability 0, so verifying the draft
    there always rejects it and the token comes from the rejection residual,
    as speculative sampling requires. Kept only where that row excludes the
    drafter's id.
    """
    refused = getattr(grammar_output, "grammar_refused", ())
    if not refused or grammar_output.num_acceptable_drafts is None:
        return {}
    row_of = {r: i for i, r in enumerate(grammar_output.structured_output_request_ids)}
    bitmask = grammar_output.grammar_bitmask
    stride = bitmask.shape[0] // len(row_of)
    keep = {}
    for i, req_id in enumerate(input_batch.req_ids):
        num_drafts = int(input_batch.num_draft_tokens_per_req[i])
        scheduled = list(grammar_output.spec_token_ids.get(req_id, ()))[:num_drafts]
        if req_id not in refused or -1 not in scheduled:
            continue
        k = scheduled.index(-1)
        index = input_batch.logits_indices[int(input_batch.cu_num_logits_np[i]) + 1 + k]
        token = int(input_batch.input_ids[index])
        word = int(bitmask[row_of[req_id] * stride + k, token >> 5])
        if token >= 0 and not (word >> (token & 31)) & 1:
            keep[req_id] = k
    return keep


def mask_unvalidated_drafts_v2(
    grammar_output: Any, input_batch: Any, refused: dict[str, int] | None = None
) -> Any:
    """Model Runner V2: the batch to verify, with -1 from each first unchecked draft.

    V2 verifies ``input_ids[logits_indices]``: request ``i`` owns logits rows
    ``cu_num_logits_np[i]`` up to the next entry, and its draft ``k`` sits at
    ``logits_indices[cu_num_logits_np[i] + 1 + k]`` (adaptive verification off,
    the default). Only the copy handed to sampling changes; the drafter keeps
    the real ids. A draft in ``refused`` (``refused_drafts_v2``) keeps its id.
    """
    refused = refused or {}
    rows = []
    for i, req_id in enumerate(input_batch.req_ids):
        num_drafts = int(input_batch.num_draft_tokens_per_req[i])
        scheduled = list(grammar_output.spec_token_ids.get(req_id, ()))[:num_drafts]
        if -1 in scheduled:
            first = int(input_batch.cu_num_logits_np[i]) + 1
            start = scheduled.index(-1) + (req_id in refused)
            rows.extend(range(first + start, first + num_drafts))
    if not rows:
        return input_batch
    input_ids = input_batch.input_ids.clone()
    positions = input_batch.logits_indices[torch.tensor(rows, device=input_ids.device)]
    input_ids[positions] = -1
    return replace(input_batch, input_ids=input_ids)


def stage_sample_metadata(runner: Any, grammar_output: Any) -> None:
    """Choose the spec-decode metadata ``_sample`` should verify.

    The original ``sample_tokens`` also passes this metadata into draft
    proposal. Only verification should see the rejected ids, so the override
    is consumed by the ``_sample`` wrapper rather than written back onto
    ``execute_model_state``.
    """
    override: Any = _NO_OVERRIDE
    state = getattr(runner, "execute_model_state", None)
    if (
        grammar_output is not None
        and state is not None
        and state.spec_decode_metadata is not None
    ):
        override = reject_unvalidated_drafts(
            grammar_output,
            runner.input_batch.req_ids,
            state.spec_decode_metadata,
        )
    setattr(runner, _OVERRIDE_ATTR, override)


def metadata_for_sample(runner: Any, spec_decode_metadata: Any) -> Any:
    override = getattr(runner, _OVERRIDE_ATTR, _NO_OVERRIDE)
    if override is _NO_OVERRIDE:
        return spec_decode_metadata
    return override


def clear_sample_metadata(runner: Any) -> None:
    setattr(runner, _OVERRIDE_ATTR, _NO_OVERRIDE)


def ensure_spec_decode_grammar_fix() -> None:
    """Patch vLLM so sampling cannot accept a draft the grammar did not check."""
    global _APPLIED
    if _APPLIED:
        return

    from arctic_platform.inference.utils import require_supported_vllm_version

    require_supported_vllm_version("speculative decoding grammar mask")

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if not getattr(Scheduler.get_grammar_bitmask, "_arctic_spec_grammar", False):
        original_get_grammar_bitmask = Scheduler.get_grammar_bitmask

        def get_grammar_bitmask(self, scheduler_output):
            grammar_output = original_get_grammar_bitmask(self, scheduler_output)
            return attach_spec_token_ids(grammar_output, scheduler_output)

        get_grammar_bitmask._arctic_spec_grammar = True
        get_grammar_bitmask._orig = original_get_grammar_bitmask
        Scheduler.get_grammar_bitmask = get_grammar_bitmask

    if not getattr(GPUModelRunner.sample_tokens, "_arctic_spec_grammar", False):
        original_sample_tokens = GPUModelRunner.sample_tokens

        def sample_tokens(self, grammar_output):
            stage_sample_metadata(self, grammar_output)
            try:
                return original_sample_tokens(self, grammar_output)
            finally:
                clear_sample_metadata(self)

        sample_tokens._arctic_spec_grammar = True
        sample_tokens._orig = original_sample_tokens
        GPUModelRunner.sample_tokens = sample_tokens

    if not getattr(GPUModelRunner._sample, "_arctic_spec_grammar", False):
        original_sample = GPUModelRunner._sample

        def _sample(self, logits, spec_decode_metadata):
            return original_sample(
                self,
                logits,
                metadata_for_sample(self, spec_decode_metadata),
            )

        _sample._arctic_spec_grammar = True
        _sample._orig = original_sample
        GPUModelRunner._sample = _sample

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2

    if not getattr(GPUModelRunnerV2.sample, "_arctic_spec_grammar", False):
        original_sample_v2 = GPUModelRunnerV2.sample

        def sample_v2(self, hidden_states, input_batch, grammar_output):
            if grammar_output is not None and input_batch.num_draft_tokens:
                refused = refused_drafts_v2(grammar_output, input_batch)
                input_batch = mask_unvalidated_drafts_v2(
                    grammar_output, input_batch, refused
                )
                if refused:
                    grammar_output = replace(
                        grammar_output,
                        num_acceptable_drafts=[
                            refused[req_id] + 1 if req_id in refused else n
                            for req_id, n in zip(
                                grammar_output.structured_output_request_ids,
                                grammar_output.num_acceptable_drafts,
                            )
                        ],
                    )
            return original_sample_v2(self, hidden_states, input_batch, grammar_output)

        sample_v2._arctic_spec_grammar = True
        sample_v2._orig = original_sample_v2
        GPUModelRunnerV2.sample = sample_v2

    _APPLIED = True
