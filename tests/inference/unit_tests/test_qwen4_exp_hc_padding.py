"""Qwen3.8-Flash-Next's hyper-connection pad, filled and recorded so vLLM 0.34's shard check passes."""

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import MergedColumnParallelLinear

from arctic_platform.inference.vllm.qwen4_exp_hc_padding import fill_hyper_connection_pads

HIDDEN, LOWRANK, COUNT = 32, 8, 4
PAD = (-(LOWRANK + COUNT)) % 16


class _GatedResidual(nn.Module):
    """The two attributes of vLLM's GatedResidual that the fill reads."""

    def __init__(self, pad_size=PAD, output_sizes=(LOWRANK, COUNT, PAD)):
        super().__init__()
        self.pad_size = pad_size
        self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
            HIDDEN, list(output_sizes), bias=False, params_dtype=torch.float32, disable_tp=True, return_bias=False
        )


def _load_down_and_inject(block):
    """Load shards 0 and 1 as a checkpoint does, over a weight that starts as NaN."""
    weight = block.input_mix_weight_down_block_inject.weight
    weight.data.fill_(float("nan"))
    weight.weight_loader(weight, torch.ones(LOWRANK, HIDDEN), 0)
    weight.weight_loader(weight, torch.ones(COUNT, HIDDEN), 1)


def test_without_the_fill_vllm_reports_the_pad_missing():
    block = _GatedResidual()
    _load_down_and_inject(block)

    assert block.input_mix_weight_down_block_inject.pop_missing_shards() == ["weight.2"]


def test_a_loaded_projection_has_its_pad_zeroed_and_recorded():
    model = nn.Sequential(_GatedResidual(), _GatedResidual())
    for block in model:
        _load_down_and_inject(block)

    assert fill_hyper_connection_pads(model) == 2

    for block in model:
        projection = block.input_mix_weight_down_block_inject
        assert projection.pop_missing_shards() == []
        assert torch.equal(projection.weight[: LOWRANK + COUNT], torch.ones(LOWRANK + COUNT, HIDDEN))
        assert torch.equal(projection.weight[LOWRANK + COUNT :], torch.zeros(PAD, HIDDEN))


def test_a_projection_the_checkpoint_never_reached_is_left_to_vllms_check():
    block = _GatedResidual()

    assert fill_hyper_connection_pads(block) == 1

    assert block.input_mix_weight_down_block_inject.loaded_shard_ids == {}


def test_an_unpadded_projection_is_left_alone():
    assert fill_hyper_connection_pads(_GatedResidual(pad_size=0, output_sizes=(LOWRANK, 16 - LOWRANK))) == 0


def test_a_padded_projection_without_a_pad_shard_is_refused():
    with pytest.raises(ValueError, match="not laid out as down, inject, pad"):
        fill_hyper_connection_pads(_GatedResidual(output_sizes=(LOWRANK, COUNT)))
