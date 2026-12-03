# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""A packed micro-batch is prepared before forward: its boundaries carry the plans layers read, with no agreement."""

import pytest
import torch

from arctic_platform.model.patches import packed_seq_tiled_remat as patch
from deepspeed.runtime.activation_checkpointing import tiled_rematerialization as runtime


@pytest.fixture(autouse=True)
def fresh_state():
    runtime._packed_plan_cache.clear()
    runtime.enable_precomputed_packed_plans(False)
    yield
    runtime._packed_plan_cache.clear()
    runtime.enable_precomputed_packed_plans(False)


class _Model(torch.nn.Module):
    pass


def _batch():
    return {
        "input_ids": torch.zeros(1, 8, dtype=torch.long),
        "position_ids": torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]]),
    }


def test_prepare_attaches_the_boundaries_a_layer_will_look_up():
    model = _Model()
    model._tiled_remat_plan_options = [dict(token_budget=4, tile_forward=False, tile_kwargs_fn=None)]
    kwargs = patch.prepare_packed_batch(model, _batch())
    assert kwargs["cu_seq_lens_q"].tolist() == [0, 4, 8]
    assert kwargs["max_length_q"] == 4
    assert kwargs["seq_idx"].shape == (1, 8)
    runtime.enable_precomputed_packed_plans(True)
    # The layer gets the same tensor object and finds its plan without any agreement.
    plan = runtime.get_packed_tile_plan(kwargs["cu_seq_lens_q"], torch.device("cpu"), token_budget=4)
    assert plan.tiles == [(0, 1, 0, 4), (1, 2, 4, 8)]


def test_a_model_without_tiled_remat_is_unchanged():
    batch = _batch()
    assert patch.prepare_packed_batch(_Model(), batch) is batch


def test_missing_packed_position_ids_is_rejected():
    model = _Model()
    model._tiled_remat_plan_options = [dict(token_budget=4, tile_forward=False, tile_kwargs_fn=None)]
    with pytest.raises(RuntimeError, match="position_ids"):
        patch.prepare_packed_batch(model, {"input_ids": torch.zeros(1, 8, dtype=torch.long)})


def test_a_batch_that_already_carries_boundaries_is_rejected():
    model = _Model()
    model._tiled_remat_plan_options = [dict(token_budget=4, tile_forward=False, tile_kwargs_fn=None)]
    batch = dict(_batch(), cu_seq_lens_q=torch.tensor([0, 8]))
    with pytest.raises(RuntimeError, match="already carries"):
        patch.prepare_packed_batch(model, batch)


def test_plan_options_are_one_per_distinct_key():
    class _Mixer(torch.nn.Module):
        pass

    options = patch._plan_options([_Mixer(), _Mixer()], token_budget=8192, tile_forward=True)
    assert options == [dict(token_budget=8192, tile_forward=True, tile_kwargs_fn=None)]
