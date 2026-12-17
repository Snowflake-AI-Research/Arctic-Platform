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

"""Inkling 2 images that cross sequence-parallel windows: rows and gradients equal the unsharded call's.

Inkling 2's media spec lets an image's pads cross a window boundary (``items_may_cross_windows``): every window
holding some of its pads gets the whole image and ``image_window_token_offset``, runs the tower on it and keeps its
own rows. On CPU with gloo, at SP 2 and 4, each rank's rows at the first decoder layer equal the unsharded call's at
the same positions, and after one backward the ranks' tower, projector and embedding gradients, summed as the SP
gradient reduction sums them, equal the single-rank gradients: a split image's gradient is counted once, not once
per rank. With the tower frozen, by hand or by Inkling 2's LoRA adapters (``apply_peft``), the tower gets no
gradient and no rank waits.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing import pad_packed_microbatch
from arctic_platform.common.packing import token_shard
from arctic_platform.model.patches.peft import apply_peft
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_close
from tests.common.test_media_spec_inkling2 import packing_batch
from tests.model.test_inkling2_media_pipeline import SPEC
from tests.model.test_inkling2_media_pipeline import pipeline_model
from tests.model.test_inkling2_training import LORA
from tests.model.test_inkling2_vision import first_layer_input

# One row of 24 tokens each. Windows meet at 12 (SP 2) or at 6, 12 and 18 (SP 4).
LAYOUTS = {
    # Image 0 at [2, 8) is cut in its middle at 6; image 1 at [11, 13) at 12, between its first and last pad;
    # image 2 at [14, 18) shares a window with image 1's last pad; the last SP 4 window holds no image.
    "several": (
        [("text", 2), ("image", [1, 2, 3]), ("text", 3), ("image", [1, 1, 2]), ("text", 1)]
        + [("image", [1, 2, 2]), ("text", 6)]
    ),
    # One image at [5, 19): at SP 4 the first and last windows hold one pad each, the middle two six each.
    "long": [("text", 5), ("image", [1, 2, 7]), ("text", 5)],
}
# Which windows hold some pads, and the offset each gets, per layout and shard count.
OFFSETS = {
    ("several", 2): [0, 1],
    ("several", 4): [0, 4, 1, 0],
    ("long", 2): [0, 7],
    ("long", 4): [0, 1, 7, 13],
}


def straddle_call(layout, shard_count):
    call, metadata = pack_microbatch(packing_batch([LAYOUTS[layout]]), spec=SPEC, spatial_merge_size=1)
    call, metadata = pad_packed_microbatch(call, metadata, shard_count, spec=SPEC)
    assert metadata.padded_tokens == 24
    generator = torch.Generator().manual_seed(11)
    call["pixel_values"] = torch.rand(call["pixel_values"].shape, generator=generator)
    call["input_ids"] = call["input_ids"] % 50
    return call, metadata


def model_inputs(call):
    keys = ("input_ids", "position_ids", "pixel_values", "image_grid_thw", "mm_token_type_ids")
    inputs = {key: call[key] for key in keys}
    if "image_window_token_offset" in call:
        inputs["image_window_token_offset"] = call["image_window_token_offset"]
    return inputs


def _train_mode_model(frozen_tower):
    model = pipeline_model().train()
    if frozen_tower:
        model.model.visual.requires_grad_(False)
    return model


def _loss(rows, weights):
    return (rows * weights).sum()


def _grads(model):
    return {name: p.grad for name, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def _parity(rank, size, layout, frozen_tower):
    call, metadata = straddle_call(layout, size)
    window_tokens = metadata.padded_tokens // size
    span = slice(rank * window_tokens, (rank + 1) * window_tokens)

    reference = _train_mode_model(frozen_tower)
    whole = first_layer_input(reference, detach=False, **model_inputs(call))
    weights = torch.randn(whole.shape, generator=torch.Generator().manual_seed(5))
    _loss(whole, weights).backward()
    expected = _grads(reference)

    model = _train_mode_model(frozen_tower)
    window = token_shard(call, metadata, size, rank, spec=SPEC, spatial_merge_size=1)
    assert window["image_window_token_offset"].tolist() == [OFFSETS[layout, size][rank]]
    rows = first_layer_input(model, detach=False, **model_inputs(window))
    torch_assert_close(rows.detach(), whole.detach()[:, span], atol=1e-6, rtol=0)
    _loss(rows, weights[:, span]).backward()
    actual = _grads(model)

    assert actual.keys() <= expected.keys()
    tower = [name for name in expected if name.startswith("model.visual.")]
    if frozen_tower:
        assert not tower and all(p.grad is None for p in model.model.visual.parameters())
    else:
        assert tower
    # A window with no image runs no tower here, so its tower gradients are zero.
    for name in sorted(expected):
        grad = actual[name].clone() if name in actual else torch.zeros_like(expected[name])
        dist.all_reduce(grad)
        # Float32 gradients reduced over windows in another order than the unsharded call's; norm weights' gradients
        # sum over every token and reach ~70, where a few ulps exceed 1e-5 (seen: 2.3e-5 absolute, at most 7e-7
        # relative). rtol=1e-5 is that reorder noise.
        torch_assert_close(grad, expected[name], atol=1e-5, rtol=1e-5, msg=name)


def _lora_parity(rank, size, layout):
    """A LoRA model (Inkling 2's recipe adapters, tower and embeddings frozen) takes the window's offset through its
    PEFT wrapper: each rank's rows equal the unsharded call's, and after a backward through the frozen tower the
    tower has no gradient, while the ranks' pixel gradients, summed, equal the unsharded call's.

    The forward stops at the first decoder layer (CPU has no compiled FlexAttention backward), before the adapters,
    so the pixels are the leaf that carries the backward through the tower."""
    call, metadata = straddle_call(layout, size)
    window_tokens = metadata.padded_tokens // size
    span = slice(rank * window_tokens, (rank + 1) * window_tokens)
    model = apply_peft(pipeline_model().train(), LORA)
    text_model = model.base_model.model.model
    assert any("lora_" in name for name, p in model.named_parameters() if p.requires_grad)
    assert not any(p.requires_grad for p in text_model.visual.parameters())

    inputs = model_inputs(call)
    inputs["pixel_values"] = inputs["pixel_values"].clone().requires_grad_(True)
    whole = first_layer_input(model, text_model, detach=False, **inputs)
    weights = torch.randn(whole.shape, generator=torch.Generator().manual_seed(5))
    _loss(whole, weights).backward()
    expected = inputs["pixel_values"].grad
    assert expected is not None and bool(expected.abs().sum() > 0)
    assert all(p.grad is None for p in text_model.visual.parameters())

    window = token_shard(call, metadata, size, rank, spec=SPEC, spatial_merge_size=1)
    inputs = model_inputs(window)
    inputs["pixel_values"] = inputs["pixel_values"].clone().requires_grad_(True)
    rows = first_layer_input(model, text_model, detach=False, **inputs)
    torch_assert_close(rows.detach(), whole.detach()[:, span], atol=1e-6, rtol=0)
    grad = torch.zeros_like(expected)
    if inputs["pixel_values"].shape[0]:
        _loss(rows, weights[:, span]).backward()
        # The window's pixel rows are whole images of the call's; each row's values are its own (random).
        matches = (window["pixel_values"][:, None, :] == call["pixel_values"][None, :, :]).all(-1)
        assert bool((matches.sum(-1) == 1).all())
        grad.index_add_(0, matches.to(torch.long).argmax(-1), inputs["pixel_values"].grad)
    assert all(p.grad is None for p in text_model.visual.parameters())
    dist.all_reduce(grad)
    # Float32 pixel gradients summed across windows: reorder noise only.
    torch_assert_close(grad, expected, atol=1e-5, rtol=0)


def _worker(rank, size, port):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size, timeout=timedelta(seconds=120)
    )
    try:
        for layout in LAYOUTS:
            for frozen_tower in (False, True):
                _parity(rank, size, layout, frozen_tower)
                dist.barrier()
            _lora_parity(rank, size, layout)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(600)
@pytest.mark.parametrize("size", (2, 4))
def test_images_across_windows_match_the_unsharded_call(size):
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    torch.multiprocessing.spawn(_worker, args=(size, port), nprocs=size, join=True)


@pytest.mark.parametrize("layout,size", sorted(OFFSETS))
def test_every_window_with_pads_gets_the_whole_image(layout, size):
    call, metadata = straddle_call(layout, size)
    for rank in range(size):
        window = token_shard(call, metadata, size, rank, spec=SPEC, spatial_merge_size=1)
        pads = int((window["mm_token_type_ids"] == 1).sum())
        tiles = int(window["image_grid_thw"].prod(-1).sum()) if window["image_grid_thw"].numel() else 0
        assert window["pixel_values"].shape[0] == tiles
        assert window["image_window_token_offset"].tolist() == [OFFSETS[layout, size][rank]]
        assert (pads == 0) == (tiles == 0)
        assert OFFSETS[layout, size][rank] + pads <= tiles
