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

import copy
import json

import pytest
import torch
import torch.nn.functional as F

from arctic_platform.model import ModelSpec
from arctic_platform.model import ParallelismConfig
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import tiny_qwen4_exp_config
from arctic_platform.testing_utils import torch_assert_close


def test_qwen4_moe_loader_and_expert_parallelism(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    spec = ModelSpec(model_path_or_name=str(tmp_path), parallelism=ParallelismConfig(expert_parallel=8))
    assert spec.loader == "qwen4_moe"
    assert spec.attn_implementation == "qsa_flex"
    with pytest.raises(ValueError, match="256 experts"):
        ModelSpec(model_path_or_name=str(tmp_path), parallelism=ParallelismConfig(expert_parallel=512))


def _tiny_config():
    from packaging.version import Version
    from transformers import __version__ as transformers_version

    if Version(transformers_version) < Version("5.25.0"):
        pytest.skip("Qwen4 requires Transformers 5.25 or newer")
    from arctic_platform.model.implementations.qwen38.configuration_qwen4_moe import Qwen4MoeConfig

    config = tiny_qwen4_exp_config().to_dict()
    config["model_type"] = "qwen4_moe"
    config["text_config"]["model_type"] = "qwen4_moe_text"
    config["vision_config"]["model_type"] = "qwen4_moe_vision"
    config = Qwen4MoeConfig.from_dict(config)
    config.use_grouped_mm = False
    config.fp32_parity = False
    config._attn_implementation = "eager"
    return config


def test_qwen4_moe_model_build_and_qsa_patch(tmp_path):
    from arctic_platform.model.implementations.qwen35.config import ModelConfig
    from arctic_platform.model.implementations.qwen35.model_builder import get_model
    from arctic_platform.model.implementations.qwen38.qsa_flex import apply_qsa_flex

    config = _tiny_config()
    config.save_pretrained(tmp_path)
    model = get_model(
        ModelConfig(name=str(tmp_path), impl="custom", attn="eager", moe_use_grouped_mm=False),
        device=torch.device("meta"),
        dtype=torch.float32,
    )
    assert type(model).__name__ == "Qwen4MoeForConditionalGenerationPrimeRL"
    assert model.model.language_model.layers[0].mlp.experts.w1.device.type == "meta"
    apply_qsa_flex(model)
    assert hasattr(model.model.language_model.layers[1].self_attn, "_qsa_fp32_parity")


def test_qwen4_moe_vision_with_qsa_matches_sdpa():
    from arctic_platform.model.implementations.qwen38.modeling_qwen4_moe import Qwen4MoeForConditionalGenerationPrimeRL
    from arctic_platform.model.implementations.qwen38.qsa_flex import apply_qsa_flex
    from arctic_platform.model.implementations.qwen38.qsa_flex import register_qsa_flex_backend

    config = _tiny_config()
    register_qsa_flex_backend()
    config._attn_implementation = "qsa_flex"
    config.text_config._attn_implementation = "qsa_flex"
    set_seed(42)
    model = Qwen4MoeForConditionalGenerationPrimeRL(config)
    reference = copy.deepcopy(model.model.visual)
    reference.config._attn_implementation = "sdpa"
    apply_qsa_flex(model)

    vision = config.vision_config
    patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    pixels = torch.randn(4, patch_dim, requires_grad=True)
    reference_pixels = pixels.detach().clone().requires_grad_()
    grid = torch.tensor([[1, 2, 2]])
    expected = reference(reference_pixels, grid_thw=grid).pooler_output
    actual = model.model.visual(pixels, grid_thw=grid).pooler_output
    torch_assert_close(actual, expected, rtol=0, atol=0)
    expected.sum().backward()
    actual.sum().backward()
    torch_assert_close(pixels.grad, reference_pixels.grad, rtol=0, atol=0)


@require_torch_gpu
def test_qwen4_moe_matches_transformers():
    config = _tiny_config()
    from arctic_platform.model.implementations.qwen38.configuration_qwen4_moe import HAS_NATIVE_QWEN4_MOE
    from arctic_platform.model.implementations.qwen38.modeling_qwen4_moe import Qwen4MoeForConditionalGenerationPrimeRL

    if HAS_NATIVE_QWEN4_MOE:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration as Reference
    else:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration as Reference
    set_seed(42)
    reference = Reference(config).cuda().train()
    model = Qwen4MoeForConditionalGenerationPrimeRL(config).cuda().train()
    for layer in model.model.language_model.layers:
        layer.mlp.ep_comm_backend = "local"
        layer.mlp.experts.forward = layer.mlp.experts._forward_deepep
    model.load_state_dict(model.convert_to_prime(dict(reference.state_dict())), strict=True)
    ids = torch.tensor([[4, 5, 6, 7, 8]], device="cuda")
    expected = reference(input_ids=ids, use_cache=False).logits
    actual = model(input_ids=ids, use_cache=False).logits
    torch_assert_close(actual, expected, rtol=0, atol=1e-5)
    expected.sum().backward()
    actual.sum().backward()
    reference_grad = reference.model.language_model.layers[0].mlp.experts.gate_up_proj.grad
    experts = model.model.language_model.layers[0].mlp.experts
    torch_assert_close(torch.cat((experts.w1.grad, experts.w3.grad), dim=1), reference_grad, rtol=0, atol=1e-5)


@require_torch_gpu
@pytest.mark.parametrize("layout", ["text", "image", "image_3d", "image_4d"])
def test_qwen4_moe_qsa_forward_backward(layout):
    config = _tiny_config()
    from arctic_platform.model.implementations.qwen38.configuration_qwen4_moe import HAS_NATIVE_QWEN4_MOE
    from arctic_platform.model.implementations.qwen38.modeling_qwen4_moe import Qwen4MoeForConditionalGenerationPrimeRL
    from arctic_platform.model.implementations.qwen38.qsa_flex import apply_qsa_flex
    from arctic_platform.model.implementations.qwen38.qsa_flex import register_qsa_flex_backend

    if HAS_NATIVE_QWEN4_MOE:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration as Reference
    else:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration as Reference
    set_seed(42)
    config.text_config.head_dim = 16
    config.text_config.indexer_head_dim = 8
    config.use_cache = False
    config.text_config.use_cache = False
    config.fp32_parity = False
    reference = Reference(copy.deepcopy(config)).bfloat16().cuda().train()
    # QSA is text-only; compare both vision towers with the SDPA backend.
    reference.model.visual.config._attn_implementation = "sdpa"
    register_qsa_flex_backend()
    config._attn_implementation = "qsa_flex"
    config.text_config._attn_implementation = "qsa_flex"
    model = Qwen4MoeForConditionalGenerationPrimeRL(config)
    model.load_state_dict(model.convert_to_prime(dict(reference.state_dict())), strict=True)
    apply_qsa_flex(model, fp32_parity=False)
    for layer in model.model.language_model.layers:
        layer.mlp.ep_comm_backend = "local"
        layer.mlp.experts.forward = layer.mlp.experts._forward_deepep
    model.bfloat16().cuda().train()
    with_image = layout != "text"
    if with_image:
        ids = torch.tensor([[2, 27, 29, 29, 29, 29, 28, 3]], device="cuda")
        vision = config.vision_config
        patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        pixels = torch.randn(4, patch_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ref_pixels = pixels.detach().clone().requires_grad_()
        media = {"image_grid_thw": torch.tensor([[1, 2, 2]], device="cuda"), "mm_token_type_ids": (ids == 29).int()}
        if layout in ("image_3d", "image_4d"):
            positions, _ = reference.model.get_rope_index(input_ids=ids, attention_mask=torch.ones_like(ids), **media)
            if layout == "image_4d":
                positions = torch.cat((torch.arange(ids.shape[1], device=ids.device)[None, None], positions), dim=0)
            media["position_ids"] = positions
    else:
        ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [2, 3, 4, 5, 6, 0, 0, 0]], device="cuda")
        media = {}
    attention_mask = (ids != 0).long()
    expected = reference(
        input_ids=ids,
        attention_mask=attention_mask,
        use_cache=False,
        **({**media, "pixel_values": ref_pixels} if with_image else media),
    ).logits
    actual = model(
        input_ids=ids,
        attention_mask=attention_mask,
        use_cache=False,
        **({**media, "pixel_values": pixels} if with_image else media),
    ).logits
    targets = ids[:, 1:].reshape(-1)
    expected_loss = F.cross_entropy(expected[:, :-1].float().reshape(-1, expected.shape[-1]), targets, ignore_index=0)
    actual_loss = F.cross_entropy(actual[:, :-1].float().reshape(-1, actual.shape[-1]), targets, ignore_index=0)
    # BF16 attention kernels round their reductions differently.
    torch_assert_close(
        actual[attention_mask.bool()].float(), expected[attention_mask.bool()].float(), rtol=0, atol=1e-3
    )
    # The image path accumulates the BF16 vision and text kernel rounding in the loss.
    torch_assert_close(actual_loss, expected_loss, rtol=0, atol=2e-4 if with_image else 1e-4)
    expected_loss.backward()
    actual_loss.backward()
    expected_grads = []
    actual_grads = []
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        expected_grad = getattr(reference.model.language_model.layers[1].self_attn, name).weight.grad.float()
        actual_grad = getattr(model.model.language_model.layers[1].self_attn, name).weight.grad.float()
        # Vision plus text BF16 rounding compounds in the attention backward.
        torch_assert_close(actual_grad, expected_grad, rtol=0, atol=6e-4 if with_image else 2e-4)
        expected_grads.append(expected_grad.flatten())
        actual_grads.append(actual_grad.flatten())
    torch_assert_close(
        torch.cat(actual_grads).norm(), torch.cat(expected_grads).norm(), rtol=0, atol=8e-4 if with_image else 2e-4
    )
    if with_image:
        torch_assert_close(pixels.grad.float(), ref_pixels.grad.float(), rtol=0, atol=2e-4)
