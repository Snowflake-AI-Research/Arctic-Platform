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


"""``loss_frame``: the frame a request declares, and the move onto the logit that scores each token."""

import pytest
import torch

from arctic_platform.common.loss_frame import LOSS_FRAME_KEY
from arctic_platform.common.loss_frame import loss_frame
from arctic_platform.common.loss_frame import token_aligned_to_predict_next


def test_a_declared_frame_is_read_and_anything_else_is_refused():
    assert loss_frame(None) is None
    assert loss_frame({}) is None
    assert loss_frame({LOSS_FRAME_KEY: "predict_next"}) == "predict_next"
    assert loss_frame({LOSS_FRAME_KEY: "token_aligned"}) == "token_aligned"
    with pytest.raises(ValueError, match="loss_frame must be one of"):
        loss_frame({LOSS_FRAME_KEY: "shifted"})


def test_token_aligned_moves_each_value_onto_the_logit_that_scores_its_token():
    # verl row: two prompt pads, prompt 3 tokens, response 2 tokens, one response pad.
    mask = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 0]])
    moved = token_aligned_to_predict_next(mask)
    # The first response token (column 5) is scored by the last prompt token's logit (column 4).
    assert moved.tolist() == [[0, 0, 0, 0, 1, 1, 0, 0]]
    values = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    moved = token_aligned_to_predict_next(values)
    assert torch.equal(moved[:, :-1], values[:, 1:]) and not moved[:, -1].any()
    assert moved.dtype == values.dtype


def test_trailing_dimensions_move_with_their_column():
    values = torch.arange(24).reshape(2, 4, 3)
    assert torch.equal(token_aligned_to_predict_next(values)[:, :-1], values[:, 1:])
