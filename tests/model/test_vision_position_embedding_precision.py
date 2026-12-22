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
"""A Qwen-VL vision tower resamples its position table in the table's dtype, as vLLM's sampler does.

``vllm_pos_embed_interpolate`` follows ``pos_embed_interpolate_native`` in vLLM 0.34.0
(``vllm/model_executor/models/qwen3_vl.py``, Apache-2.0), the reference its Triton kernel is written to match.
CPU only, on the tiny ``qwen4_exp`` vision config with a 48x48 table and spatial merge 2, in bf16.
"""

from __future__ import annotations

import pytest
import torch

from arctic_platform.model.implementations.moe.vlm import interpolate_position_embeddings_in_table_dtype
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import tiny_qwen4_exp_config

# Images and a two-frame video, square and not, smaller and larger than the 48x48 table.
GRID_THW = torch.tensor([[1, 34, 46], [2, 20, 12], [1, 48, 48], [1, 96, 64]])
MERGE = 2


def vllm_pos_embed_interpolate(embed_weight, t, h, w, num_grid_per_side, m_size, dtype):
    hidden_dim = embed_weight.shape[1]
    h_idxs = torch.linspace(0, num_grid_per_side - 1, h, dtype=torch.float32)
    w_idxs = torch.linspace(0, num_grid_per_side - 1, w, dtype=torch.float32)
    h_floor = h_idxs.to(torch.long)
    w_floor = w_idxs.to(torch.long)
    h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
    w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)
    dh = h_idxs - h_floor
    dw = w_idxs - w_floor
    dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
    h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
    h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")
    w11 = dh_grid * dw_grid
    w10 = dh_grid - w11
    w01 = dw_grid - w11
    w00 = 1 - dh_grid - w01
    h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
    w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
    indices = (h_grid * num_grid_per_side + w_grid).reshape(4, -1)
    weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1).to(dtype=dtype)
    embeds = embed_weight[indices]
    embeds *= weights
    combined = embeds.sum(dim=0)
    combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
    combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
    return combined.expand(t, -1, -1).reshape(-1, hidden_dim).to(dtype=dtype)


def _tower():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

    config = tiny_qwen4_exp_config().vision_config
    config.num_position_embeddings = 48 * 48
    config.spatial_merge_size = MERGE
    config._attn_implementation = "sdpa"
    set_seed(0)
    tower = Qwen4ExpVisionModel(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        tower.pos_embed.weight.normal_(generator=torch.Generator().manual_seed(0))
    return tower


def _position_embeddings(tower, grid_thw, **kwargs):
    """The position embeddings the tower's forward adds to its patches: patches are zeroed, the sum is read after."""
    seen = {}

    def read_hidden_states(_module, args):
        seen["pos"] = args[0].clone()

    rotary = getattr(tower, "rotary_pos_emb", None) or tower.rotary_emb
    zero_patches = tower.patch_embed.register_forward_hook(lambda _m, _a, out: torch.zeros_like(out))
    read = rotary.register_forward_pre_hook(read_hidden_states)
    config = tower.config
    patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
    patches = int(grid_thw.prod(dim=1).sum())
    try:
        with torch.no_grad():
            tower(torch.zeros(patches, patch_dim, dtype=torch.bfloat16), grid_thw=grid_thw, **kwargs)
    finally:
        zero_patches.remove()
        read.remove()
    return seen["pos"]


def _vllm_position_embeddings(tower, grid_thw):
    side = tower.num_grid_per_side
    weight = tower.pos_embed.weight.detach()
    return torch.cat(
        [vllm_pos_embed_interpolate(weight, *thw, side, MERGE, weight.dtype) for thw in grid_thw.tolist()]
    )


def _matching_fraction(a, b) -> float:
    return (a == b).float().mean().item()


def test_stock_tower_resamples_in_fp32_and_disagrees_with_vllm():
    tower = _tower()
    stock = _position_embeddings(tower, GRID_THW)
    vllm = _vllm_position_embeddings(tower, GRID_THW)
    assert _matching_fraction(stock, vllm) < 0.9
    assert (stock.float() - vllm.float()).abs().max() > 2**-8 * tower.pos_embed.weight.float().abs().max()


def test_position_embeddings_match_vllm_up_to_the_weights_rounding():
    tower = _tower()
    interpolate_position_embeddings_in_table_dtype(tower)
    ours = _position_embeddings(tower, GRID_THW)
    vllm = _vllm_position_embeddings(tower, GRID_THW)
    # Transformers and vLLM derive the same fp32 weights by different arithmetic; the rare weight that rounds to a
    # neighbouring bf16 value (one step, at most 2**-8 below 1) moves its patches by that step times a table entry.
    assert _matching_fraction(ours, vllm) > 0.999
    weight_step = 2**-8 * tower.pos_embed.weight.float().abs().max()
    assert (ours.float() - vllm.float()).abs().max() <= weight_step


def test_position_embeddings_are_the_table_dtype_weighted_sum():
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights

    tower = _tower()
    interpolate_position_embeddings_in_table_dtype(tower)
    indices, weights = get_vision_interpolation_indices_and_weights(
        GRID_THW,
        num_grid_per_side=tower.num_grid_per_side,
        mode=tower.interpolation_mode,
        align_corners=tower.interpolation_align_corners,
        spatial_merge_size=MERGE,
    )
    expected = (tower.pos_embed.weight[indices] * weights.to(torch.bfloat16)[:, :, None]).sum(1)
    assert torch.equal(_position_embeddings(tower, GRID_THW), expected)


def test_caller_supplied_interpolation_is_used_as_given():
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights

    tower = _tower()
    stock = _position_embeddings(tower, GRID_THW)
    interpolate_position_embeddings_in_table_dtype(tower)
    indices, weights = get_vision_interpolation_indices_and_weights(
        GRID_THW,
        num_grid_per_side=tower.num_grid_per_side,
        mode=tower.interpolation_mode,
        align_corners=tower.interpolation_align_corners,
        spatial_merge_size=MERGE,
    )
    given = _position_embeddings(tower, GRID_THW, interp_indices=indices, interp_weights=weights)
    assert torch.equal(given, stock)


def test_tower_without_the_interpolation_helper_is_left_alone():
    tower = torch.nn.Module()
    tower.pos_embed = torch.nn.Embedding(4, 2)
    interpolate_position_embeddings_in_table_dtype(tower)
    assert not tower._forward_pre_hooks


def test_towers_outside_the_qwen_vl_family_are_left_alone():
    from transformers.models.paddleocr_vl import modeling_paddleocr_vl

    assert hasattr(modeling_paddleocr_vl, "get_vision_interpolation_indices_and_weights")
    tower = type("PaddleOCRVisionEmbeddings", (torch.nn.Module,), {"__module__": modeling_paddleocr_vl.__name__})()
    tower.pos_embed = torch.nn.Embedding(4, 2)
    interpolate_position_embeddings_in_table_dtype(tower)
    assert not tower._forward_pre_hooks


@pytest.mark.parametrize("build", ["huggingface_loader", "arctic_qwen4_exp", "arctic_qwen3_5_moe"])
def test_loaded_towers_resample_in_the_table_dtype(build):
    if build == "arctic_qwen3_5_moe":
        from tests.model.test_qwen35_moe_multimodal import _tiny_config

        config = _tiny_config()
    else:
        config = tiny_qwen4_exp_config()
    config.vision_config.num_position_embeddings = 48 * 48
    config.vision_config.spatial_merge_size = MERGE
    for sub_config in (config, config.text_config, config.vision_config):
        sub_config._attn_implementation = "sdpa"
    set_seed(0)
    if build == "arctic_qwen3_5_moe":
        from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeForCausalLM,
        )

        model = Qwen3_5MoeForCausalLM(config)
    elif build == "huggingface_loader":
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

        from arctic_platform.model.loaders.huggingface import _attach_vlm_media_support

        model = Qwen4ExpForConditionalGeneration(config)
        _attach_vlm_media_support(model)
    else:
        from arctic_platform.model.implementations.qwen38.modeling_qwen4_exp import (
            Qwen4ExpForConditionalGenerationPrimeRL,
        )

        model = Qwen4ExpForConditionalGenerationPrimeRL(config)
    tower = model.model.visual.to(torch.bfloat16).eval()
    with torch.no_grad():
        tower.pos_embed.weight.normal_()
    assert (
        _matching_fraction(_position_embeddings(tower, GRID_THW), _vllm_position_embeddings(tower, GRID_THW)) > 0.999
    )
