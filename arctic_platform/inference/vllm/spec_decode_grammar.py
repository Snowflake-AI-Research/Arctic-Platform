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

"""Reject drafts whose structured-output mask rows were not validated."""

from copy import copy
from dataclasses import fields

import torch

try:
    from vllm.v1.core.sched.output import GrammarOutput
except ImportError:  # Arctic installs without vLLM for its CPU tests
    GrammarOutput = None

if GrammarOutput is not None:

    class GrammarOutputWithDrafts(GrammarOutput):
        """A GrammarOutput carrying each structured request's scheduled drafts.

        vLLM 0.35's GrammarOutput is slotted and pickles only its fields, so the drafts
        travel in a subclass that pickles them too (the executor pickles it to workers).
        """

        def __init__(self, grammar_output, spec_token_ids):
            super().__init__(*(getattr(grammar_output, f.name) for f in fields(GrammarOutput)))
            self.spec_token_ids = spec_token_ids

        def __reduce__(self):
            base = GrammarOutput(*(getattr(self, f.name) for f in fields(GrammarOutput)))
            return type(self), (base, self.spec_token_ids)


def attach_spec_token_ids(grammar_output, scheduler_output):
    if grammar_output is not None:
        scheduled = scheduler_output.scheduled_spec_decode_tokens
        spec_token_ids = {
            req_id: list(scheduled[req_id])
            for req_id in grammar_output.structured_output_request_ids
            if req_id in scheduled
        }
        try:
            grammar_output.spec_token_ids = spec_token_ids
        except AttributeError:
            grammar_output = GrammarOutputWithDrafts(grammar_output, spec_token_ids)
    return grammar_output


def mask_unvalidated_drafts_v2(grammar_output, input_batch):
    scheduled_by_req = getattr(grammar_output, "spec_token_ids", None)
    thresholds = []
    for req_id in input_batch.req_ids:
        scheduled = (scheduled_by_req.get(req_id, ()) if scheduled_by_req is not None
                     else [-1] if req_id in grammar_output.structured_output_request_ids else ())
        thresholds.append(scheduled.index(-1) + 1 if -1 in scheduled else -1)
    if all(value < 0 for value in thresholds):
        return input_batch
    device = input_batch.input_ids.device
    by_slot = torch.full((int(input_batch.idx_mapping_np.max()) + 1,), -1,
                         dtype=torch.int32, device=device)
    by_slot[input_batch.idx_mapping.long()] = torch.tensor(thresholds, dtype=torch.int32, device=device)
    threshold = by_slot[input_batch.expanded_idx_mapping.long()]
    mask = (threshold >= 0) & (input_batch.expanded_local_pos >= threshold)
    batch = copy(input_batch)
    batch.input_ids = input_batch.input_ids.clone()
    positions = input_batch.logits_indices
    batch.input_ids[positions] = batch.input_ids[positions].masked_fill(mask, -1)
    return batch


def ensure_spec_decode_grammar_fix():
    from arctic_platform.inference.utils import require_supported_vllm_version

    require_supported_vllm_version("speculative decoding grammar mask")
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if not getattr(Scheduler.get_grammar_bitmask, "_arctic_spec_grammar", False):
        original = Scheduler.get_grammar_bitmask

        def get_grammar_bitmask(self, scheduler_output):
            return attach_spec_token_ids(original(self, scheduler_output), scheduler_output)

        get_grammar_bitmask._arctic_spec_grammar = True
        Scheduler.get_grammar_bitmask = get_grammar_bitmask

    if not getattr(GPUModelRunner.sample, "_arctic_spec_grammar", False):
        original_sample = GPUModelRunner.sample

        def sample(self, hidden_states, input_batch, grammar_output):
            if grammar_output is not None and input_batch.num_draft_tokens:
                input_batch = mask_unvalidated_drafts_v2(grammar_output, input_batch)
            return original_sample(self, hidden_states, input_batch, grammar_output)

        sample._arctic_spec_grammar = True
        GPUModelRunner.sample = sample
