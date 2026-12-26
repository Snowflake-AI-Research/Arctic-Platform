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

"""What ``run_pipeline`` hands an ``inkling2`` model for images: whole images per call and 1-D positions.

The model is a stub that records its first forward's kwargs and stops: this tests the pipeline's media path for a
``1d`` spec, not Inkling's modeling.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from arctic_platform.common.packing import plan_calls
from arctic_platform.common.packing.media_spec import INKLING2_PIXEL_ROW_WIDTH
from arctic_platform.common.packing.media_spec import inkling2_image_ids
from arctic_platform.rl.processors.execute import execute_calls
from arctic_platform.rl.processors.pipeline import run_pipeline

IMAGE_TOKEN_ID = 200054
PAD_TOKEN_ID = 0
PROCESSING = {"post": ["compute_logprobs"], "loss_fn": None}


class _Stop(Exception):
    pass


class _Inkling2Stub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="inkling2", image_token_id=IMAGE_TOKEN_ID)
        self.calls = []
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        raise _Stop


def _row(text_before: int, grids: list, text_after: int) -> dict:
    tokens = [5] * text_before
    for grid in grids:
        # The training layout: <|content_image|> (200005), then one pad per tile.
        tokens += inkling2_image_ids(grid[0] * grid[1] * grid[2], IMAGE_TOKEN_ID) + [6]
    tokens += [7] * text_after
    return {"tokens": tokens, "grids": grids}


def _batch(rows) -> dict:
    seqlen = max(len(row["tokens"]) for row in rows)
    input_ids = torch.full((len(rows), seqlen), PAD_TOKEN_ID)
    attention_mask = torch.zeros(len(rows), seqlen, dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row["tokens"])] = torch.tensor(row["tokens"])
        attention_mask[index, : len(row["tokens"])] = 1
    grids = [grid for row in rows for grid in row["grids"]]
    tokens = sum(g[0] * g[1] * g[2] for g in grids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": (input_ids == IMAGE_TOKEN_ID).long(),
        "pixel_values": torch.arange(tokens, dtype=torch.float).unsqueeze(1).expand(tokens, INKLING2_PIXEL_ROW_WIDTH),
        "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        "image_row_ids": torch.tensor([index for index, row in enumerate(rows) for _ in row["grids"]]),
    }


def _first_call(batch, *, pack: bool) -> dict:
    model = _Inkling2Stub()
    meta = {"pad_token_id": PAD_TOKEN_ID}
    with pytest.raises(_Stop):
        if pack:
            (calls,) = plan_calls([batch["attention_mask"].sum(-1).tolist()], 10240)
            execute_calls(model, batch, meta, PROCESSING, calls, backward=False, device="cpu", return_tensors=True)
        else:
            run_pipeline(model, (), batch, meta, PROCESSING, "cpu", backward=False, return_tensors=True)
    return model.calls[0]


ROWS = [_row(0, [[1, 2, 2]], 3), _row(2, [[1, 1, 1], [1, 1, 3]], 0)]


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_inkling2_call_gets_its_images_and_1d_positions(pack):
    call = _first_call(_batch(ROWS), pack=pack)
    lengths = [len(row["tokens"]) for row in ROWS]
    expected = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    assert torch.equal(call["position_ids"].cpu(), expected)
    assert call["image_grid_thw"].tolist() == [[1, 2, 2], [1, 1, 1], [1, 1, 3]]
    assert tuple(call["pixel_values"].shape) == (8, INKLING2_PIXEL_ROW_WIDTH)
    assert call["pixel_values"][:, 0].tolist() == list(range(8))


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_inkling2_video_is_refused_by_name(pack):
    batch = _batch(ROWS[:1])
    batch["pixel_values_videos"] = torch.zeros(4, 1176)
    batch["video_grid_thw"] = torch.tensor([[1, 2, 2]])
    with pytest.raises(ValueError, match=r"model_type 'inkling2' takes \['pixel_values'\] media.*no video"):
        _first_call(batch, pack=pack)


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_inkling2_placeholder_count_off_the_grid_is_refused_by_name(pack):
    batch = _batch(ROWS[:1])
    batch["image_grid_thw"] = torch.tensor([[1, 1, 3]])
    batch["pixel_values"] = batch["pixel_values"][:3]
    with pytest.raises(Exception, match=r"4 image tokens but image_grid_thw expands to 3 .*\(inkling2\)"):
        _first_call(batch, pack=pack)
