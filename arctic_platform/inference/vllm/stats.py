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

import numpy as np
from vllm.v1.spec_decode.metrics import SpecDecodingStats, SpecDecodingLogging
from vllm.logger import init_logger

from arctic_platform.inference.patching import ArcticPatch

logger = init_logger(__name__)


class SpecDecodingStatsPatch(ArcticPatch[SpecDecodingStats]):
    """Patch for SpecDecodingStats to handle additional metrics."""

    _orig_observe_draft = SpecDecodingStats.observe_draft_stats_per_req

    def observe_draft_stats_per_req(self, num_draft_tokens: int, num_accepted_tokens: int,
                                    num_verified_tokens: int):
        # Arctic's speculators can draft past num_spec_tokens: grow the per-position lists
        # (vLLM 0.35 renamed observe_draft and added the verified counts).
        width = max(num_draft_tokens, num_accepted_tokens, num_verified_tokens)
        if width > self.num_spec_tokens:
            for per_pos in (self.num_accepted_tokens_per_pos, self.num_draft_tokens_per_pos,
                            self.num_verified_tokens_per_pos):
                per_pos.extend([0] * (width - len(per_pos)))
            self.num_spec_tokens = width
        self._orig_observe_draft(num_draft_tokens, num_accepted_tokens, num_verified_tokens)


class SpecDecodingLoggingPatch(ArcticPatch[SpecDecodingLogging]):
    """Patch for SpecDecodingLogging to handle additional logging."""

    _orig_log = SpecDecodingLogging.log

    def log(self, log_fn=logger.info):
        if not self.num_drafts:
            return

        max_length = max(
            len(lst) for lst in self.accepted_tokens_per_pos_lists)

        for i in range(len(self.accepted_tokens_per_pos_lists)):
            self.accepted_tokens_per_pos_lists[i].extend(
                [0] *
                (max_length - len(self.accepted_tokens_per_pos_lists[i])))

        self._orig_log(log_fn)
