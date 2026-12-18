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

"""The Inkling 2 vision tower in full-weight training: it trains, and its gradients reduce right under SP and DP.

Under sequence parallelism each window runs the tower on its own images only (as ``token_shard`` hands them out), and
a window with none runs the dummy forward of a media job. The engine's ZeRO2 reducer sums gradients over the
sequence-parallel ranks and averages over the logical data-parallel replicas; here that reduce is an all-reduce sum
over the world divided by the DP size, on CPU process groups (gloo). The loss is a fixed weighting of the first
decoder layer's input (CPU has no compiled FlexAttention backward), which is everything the tower's gradient sees.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from arctic_platform.model.implementations.inkling2.deepspeed_integration import apply_sequence_parallelism
from arctic_platform.model.implementations.moe.vlm import set_media_job
from arctic_platform.testing_utils import torch_assert_close
from tests.model.test_inkling2_vision import IMAGE_TOKEN
from tests.model.test_inkling2_vision import MARKER
from tests.model.test_inkling2_vision import first_layer_input
from tests.model.test_inkling2_vision import random_tiles
from tests.model.test_inkling2_vision import vision_model

# One row of 16 tokens: text [0, 3), image 0's marker at 3 and pads [4, 8), text [8, 11), image 1's marker at 11 and
# pad 12, text [13, 16). Two windows meet at 8; four at 4, 8 and 12 (windows 0 and 2 hold no image).
LENGTH = 16
ROW_GRIDS = torch.tensor([[1, 2, 2], [1, 1, 1]])
PADS = {0: range(4, 8), 1: range(12, 13)}
MARKERS = (3, 11)
TEXT_HIDDEN = 64


def tower_model():
    torch.manual_seed(0)
    model = vision_model(swa_num_attention_heads=4).train()
    set_media_job(model, True)
    return model


def row(seed):
    """The row's ids, tiles and grids; ``seed`` picks the text and pixels (one per data-parallel replica)."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, MARKER, (1, LENGTH), generator=generator)
    ids[0, list(MARKERS)] = MARKER
    for pads in PADS.values():
        ids[0, list(pads)] = IMAGE_TOKEN
    return ids, random_tiles(ROW_GRIDS, seed=seed).flatten(1), ROW_GRIDS


def loss_weights(seed):
    return torch.randn(1, LENGTH, TEXT_HIDDEN, generator=torch.Generator().manual_seed(100 + seed))


def window(ids, tiles, grids, sp_size, sp_rank):
    """The window's ids and its images, whole: zero tiles when it holds none (as ``token_shard`` gives it)."""
    width = LENGTH // sp_size
    span = range(sp_rank * width, (sp_rank + 1) * width)
    held = [image for image, pads in PADS.items() if pads[0] in span]
    assert all(PADS[image][-1] in span for image in held), "an image straddles a window"
    starts = torch.cat((torch.zeros(1, dtype=torch.long), grids.prod(-1).cumsum(0)))
    rows = [tiles[starts[image] : starts[image + 1]] for image in held]
    window_tiles = torch.cat(rows) if rows else tiles[:0]
    window_grids = grids[held] if held else grids[:0]
    return slice(span.start, span.stop), ids[:, span.start : span.stop], window_tiles, window_grids


def weighted_loss(model, ids, tiles, grids, weights):
    hidden = first_layer_input(model, detach=False, input_ids=ids, pixel_values=tiles, image_grid_thw=grids)
    return (hidden * weights).sum()


def tower_grads(model):
    return {name: parameter.grad for name, parameter in model.model.visual.named_parameters()}


def reference(dp_size):
    """The single-rank gradients of the replicas' mean loss, and the tower after one AdamW step on them."""
    model = tower_model()
    loss = sum(weighted_loss(model, *row(seed), loss_weights(seed)) for seed in range(dp_size)) / dp_size
    loss.backward()
    grads = {name: grad.clone() for name, grad in tower_grads(model).items()}
    torch.optim.AdamW(model.parameters(), lr=1e-2).step()
    weights = {name: parameter.detach().clone() for name, parameter in model.model.visual.named_parameters()}
    return grads, weights


def _worker(rank, world, sp_size, directory):
    dist.init_process_group(
        "gloo", init_method=f"file://{directory}/store", rank=rank, world_size=world, timeout=timedelta(seconds=120)
    )
    try:
        dp_size = world // sp_size
        dp_rank, sp_rank = divmod(rank, sp_size)
        groups = [dist.new_group(list(range(d * sp_size, (d + 1) * sp_size))) for d in range(dp_size)]
        model = tower_model()
        apply_sequence_parallelism(model, sp_size, groups[dp_rank])
        ids, tiles, grids = row(dp_rank)
        span, window_ids, window_tiles, window_grids = window(ids, tiles, grids, sp_size, sp_rank)
        loss = weighted_loss(model, window_ids, window_tiles, window_grids, loss_weights(dp_rank)[:, span])
        loss.backward()
        grads = tower_grads(model)
        # Every rank has every tower gradient, images or not: the reduce and the optimizer see the same parameters.
        local = {
            "has_image": window_tiles.shape[0] > 0,
            "missing": sorted(name for name, grad in grads.items() if grad is None),
            "zero": all(grad is not None and not grad.any() for grad in grads.values()),
        }
        if not local["missing"]:
            # The engine's reduce: sum over the sequence-parallel ranks, average over the logical DP replicas.
            for parameter in model.parameters():
                if parameter.grad is not None:
                    dist.all_reduce(parameter.grad)
                    parameter.grad /= dp_size
            local["grads"] = {name: grad.clone() for name, grad in grads.items()}
            torch.optim.AdamW(model.parameters(), lr=1e-2).step()
            flat = torch.cat([parameter.detach().flatten() for parameter in model.model.visual.parameters()])
            gathered = [torch.empty_like(flat) for _ in range(world)]
            dist.all_gather(gathered, flat)
            local["replicas_equal"] = all(torch.equal(other, gathered[0]) for other in gathered)
            local["weights"] = {
                name: parameter.detach().clone() for name, parameter in model.model.visual.named_parameters()
            }
        torch.save(local, f"{directory}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def run(world, sp_size, directory):
    torch.multiprocessing.spawn(_worker, args=(world, sp_size, str(directory)), nprocs=world, join=True)
    return [torch.load(directory / f"rank{rank}.pt") for rank in range(world)]


@pytest.mark.timeout(300)
@pytest.mark.parametrize(("world", "sp_size"), [(2, 2), (4, 4), (4, 2)], ids=["sp2", "sp4", "sp2-dp2"])
def test_tower_gradients_reduce_to_the_single_rank_ones(world, sp_size, tmp_path):
    results = run(world, sp_size, tmp_path)
    expected_grads, expected_weights = reference(world // sp_size)
    assert all(not result["missing"] for result in results), [result["missing"] for result in results]
    # Windows with images and windows without in the same step; those without give zeros, not missing grads.
    assert {result["has_image"] for result in results} == ({True} if sp_size == 2 else {True, False})
    assert all(result["zero"] for result in results if not result["has_image"])
    assert not any(result["zero"] for result in results if result["has_image"])
    assert any(name.startswith("proj_") for name in expected_grads)
    for rank, result in enumerate(results):
        for name, grad in result["grads"].items():
            # Float32 gradients summed over a different order of tokens and ranks; a norm weight's gradient sums over
            # every token and reaches ~70, where a few ulps are already over 1e-5 (seen: 1.1e-5 absolute, at most
            # 2.4e-6 relative). rtol=1e-5 is that few-ulp reorder noise, not a looser claim.
            torch_assert_close(grad, expected_grads[name], rtol=1e-5, atol=1e-5, msg=f"rank {rank} {name}")
        # Replicas stay equal after the optimizer step, and equal the single-rank step.
        assert result["replicas_equal"]
        for name, weight in result["weights"].items():
            # Weights of order 1 after one step: float32 rounding only, so no relative tolerance.
            torch_assert_close(weight, expected_weights[name], rtol=0, atol=1e-5, msg=f"rank {rank} {name}")


def test_full_weight_training_trains_the_tower():
    """Without LoRA every tower and projector parameter trains: it has a nonzero gradient and the step moves it."""
    model = tower_model()
    visual = model.model.visual
    assert all(parameter.requires_grad for parameter in visual.parameters())
    before = {name: parameter.detach().clone() for name, parameter in visual.named_parameters()}
    weighted_loss(model, *row(0), loss_weights(0)).backward()
    assert all(grad is not None and grad.any() for grad in tower_grads(model).values())
    torch.optim.AdamW(model.parameters(), lr=1e-2).step()
    assert all(not torch.equal(parameter, before[name]) for name, parameter in visual.named_parameters())


def test_a_window_without_images_gives_zero_tower_grads():
    """A media job's window with no image (zero tiles) gives every tower parameter a zero gradient."""
    model = tower_model()
    ids, tiles, grids = row(0)
    span, window_ids, window_tiles, window_grids = window(ids, tiles, grids, 4, 0)
    assert window_tiles.shape[0] == 0
    weighted_loss(model, window_ids, window_tiles, window_grids, loss_weights(0)[:, span]).backward()
    grads = tower_grads(model)
    assert grads and all(grad is not None and not grad.any() for grad in grads.values())
