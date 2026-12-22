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

import torch

from arctic_platform.model.action_masks import action_mask_entries
from arctic_platform.model.action_masks import action_masks_from_entries
from arctic_platform.model.action_masks import action_masks_to_lm_head
from arctic_platform.model.action_masks import apply_lm_head_action_masks_
from arctic_platform.model.action_masks import pack_window_row_action_masks


def test_public_packer_projects_rows_for_the_lm_head():
    row = action_masks_from_entries(seq_len=6, vocab_size=8, entries=[(2, True, (3, 4)), (4, False, (1,))])
    packed = pack_window_row_action_masks([None, row], [torch.arange(3), torch.arange(2, 5)])
    assert action_mask_entries(packed) == [(5, False, (1,))]

    masks = action_masks_to_lm_head(packed, device=torch.device("cpu"))
    logits = torch.zeros(6, 8)
    apply_lm_head_action_masks_(logits, masks, token_start=0, vocab_start=0, vocab_end=8)
    assert torch.isneginf(logits[4, 1])
    assert torch.isfinite(logits).sum().item() == 47
