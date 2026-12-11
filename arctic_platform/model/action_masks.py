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

"""Action-mask packing and application for training workers."""

from arctic_platform.model.implementations.gpu.action_masks import ActionMaskEntry
from arctic_platform.model.implementations.gpu.action_masks import ActionMasks
from arctic_platform.model.implementations.gpu.action_masks import LmHeadActionMasks
from arctic_platform.model.implementations.gpu.action_masks import action_mask_entries
from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries
from arctic_platform.model.implementations.gpu.action_masks import action_masks_to_lm_head
from arctic_platform.model.implementations.gpu.action_masks import apply_lm_head_action_masks_
from arctic_platform.model.implementations.gpu.action_masks import normalize_action_masks
from arctic_platform.model.implementations.gpu.action_masks import pack_row_action_masks
from arctic_platform.model.implementations.gpu.action_masks import pack_sp_row_action_masks
from arctic_platform.model.implementations.gpu.action_masks import pack_window_row_action_masks
from arctic_platform.model.implementations.gpu.action_masks import slice_lm_head_action_masks

__all__ = [
    "ActionMaskEntry",
    "ActionMasks",
    "LmHeadActionMasks",
    "action_mask_entries",
    "action_masks_from_entries",
    "action_masks_to_lm_head",
    "apply_lm_head_action_masks_",
    "normalize_action_masks",
    "pack_row_action_masks",
    "pack_sp_row_action_masks",
    "pack_window_row_action_masks",
    "slice_lm_head_action_masks",
]
