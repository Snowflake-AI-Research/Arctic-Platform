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
"""Multimodal (image + video + interleaved M-RoPE) tests for Arctic's ``qwen3_5_moe`` implementation.

CPU only, on a tiny random-weight composite ``Qwen3_5MoeConfig`` with both ``linear_attention`` (GatedDeltaNet) and
``full_attention`` layers and ``spatial_merge_size=2``. The DSS MoE router counts tokens with ``torch.histc`` on
integer ids, which has no CPU kernel, so decoder MoE blocks are swapped for a dense projection in forward tests while
the vision tower, GatedDeltaNet, gated SDPA attention, interleaved M-RoPE, and LM head run as built.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
import transformers

from arctic_platform.common.packing import mrope_position_ids
from arctic_platform.common.packing import plan_calls
from arctic_platform.model.implementations.moe.layers.lm_head import inject_prime_lm_head
from arctic_platform.model.implementations.moe.vlm import set_media_job
from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe import modeling_qwen3_5_moe
from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
from arctic_platform.rl.processors.execute import execute_calls
from arctic_platform.rl.processors.pipeline import run_pipeline
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

PAD_TOKEN_ID = 0
VISION_START_TOKEN_ID = 27
VISION_END_TOKEN_ID = 28
IMAGE_TOKEN_ID = 29
VIDEO_TOKEN_ID = 30
SPATIAL_MERGE_SIZE = 2
# Grids before 2x2 spatial merge: [1, 4, 4] -> 4 tokens, [1, 2, 4] -> 2 tokens; video [2, 2, 4] -> 2 frames x 2 tokens.
IMAGE_GRID_THW = torch.tensor([[1, 4, 4], [1, 2, 4]])
VIDEO_GRID_THW = torch.tensor([[2, 2, 4]])
TEXT_ONLY_INPUT_IDS = torch.tensor([[2, 3, 4, 5, 6, 7]])


class _DenseMLP(torch.nn.Module):
    """CPU stand-in for the decoder's MoE: one projection, so gradients still reach the layers below."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states, routed_experts=None):
        return self.proj(hidden_states)


def _tiny_config(*, fp32_parity: bool = False):
    config = transformers.Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            layer_types=["linear_attention", "full_attention"],
            linear_conv_kernel_dim=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            spatial_merge_size=SPATIAL_MERGE_SIZE,
            temporal_patch_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_TOKEN_ID,
        vision_end_token_id=VISION_END_TOKEN_ID,
    )
    config.text_config.fp32_parity = fp32_parity
    for sub in (config, config.text_config, config.vision_config):
        sub._attn_implementation = "sdpa"
    return config


def _model(*, dense_mlp: bool = True, fp32_parity: bool = False) -> Qwen3_5MoeForCausalLM:
    set_seed(0)
    config = _tiny_config(fp32_parity=fp32_parity)
    model = Qwen3_5MoeForCausalLM(config)
    inject_prime_lm_head(model, chunk_size=None)
    if dense_mlp:
        for layer in model.model.language_model.layers:
            layer.mlp = _DenseMLP(config.text_config.hidden_size)
    return model


@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("fp32_parity", [False, True])
@pytest.mark.parametrize("kernel", ["convolution", "recurrence", "normalization"])
@pytest.mark.parametrize("value_heads", [2, 4], ids=["equal-heads", "grouped-heads"])
def test_cpu_gated_delta_net_bypasses_cuda_kernels(monkeypatch, packed, fp32_parity, kernel, value_heads):
    def cuda_only_kernel(*args, **kwargs):
        raise AssertionError("CUDA-only kernel must not receive CPU tensors")

    # FLA groups value heads internally; the substituted torch rule requires expanded query/key heads.
    cuda_only_kernel.__module__ = "fla.ops.gated_delta_rule"

    class CudaOnlyNorm(torch.nn.Module):
        def __init__(self, hidden_size, eps):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden_size))

        forward = cuda_only_kernel

    monkeypatch.setattr(
        modeling_qwen3_5_moe, "causal_conv1d_fn", cuda_only_kernel if kernel == "convolution" else None
    )
    monkeypatch.setattr(
        modeling_qwen3_5_moe, "chunk_gated_delta_rule", cuda_only_kernel if kernel == "recurrence" else None
    )
    monkeypatch.setattr(modeling_qwen3_5_moe, "FusedRMSNormGated", CudaOnlyNorm if kernel == "normalization" else None)
    set_seed(0)
    config = _tiny_config(fp32_parity=fp32_parity).text_config
    config.linear_num_value_heads = value_heads
    actual = modeling_qwen3_5_moe.Qwen3_5MoeGatedDeltaNet(config)
    reference = copy.deepcopy(actual)
    reference._causal_conv1d_fn = None
    reference._chunk_gated_delta_rule = modeling_qwen3_5_moe.torch_chunk_gated_delta_rule
    reference.norm = modeling_qwen3_5_moe.Qwen3_5MoeRMSNormGated(config.linear_value_head_dim, config.rms_norm_eps)
    reference.norm.load_state_dict(actual.norm.state_dict())
    hidden = torch.randn(1, 9, config.hidden_size, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_(True)
    cu_seqlens = torch.tensor([0, 4, 9], dtype=torch.int32) if packed else None

    output = actual(hidden, cu_seqlens=cu_seqlens)
    expected = reference(reference_hidden, cu_seqlens=cu_seqlens)
    torch_assert_equal(output, expected)
    output.square().sum().backward()
    expected.square().sum().backward()
    # The normalization fallback's analytical backward changes FP32 reduction order (observed ~3e-6 noise).
    atol = 1e-5 if kernel == "normalization" else 0
    torch_assert_close(hidden.grad, reference_hidden.grad, rtol=0, atol=atol)
    for name, parameter in actual.named_parameters():
        torch_assert_close(parameter.grad, reference.get_parameter(name).grad, rtol=0, atol=atol)


def _merged_tokens(grid: torch.Tensor) -> int:
    return int(grid.prod()) // (SPATIAL_MERGE_SIZE**2)


def _image_tokens(grid: torch.Tensor) -> list[int]:
    return [VISION_START_TOKEN_ID] + [IMAGE_TOKEN_ID] * _merged_tokens(grid) + [VISION_END_TOKEN_ID]


def _video_tokens(grid: torch.Tensor) -> list[int]:
    t, h, w = grid.tolist()
    per_frame = (h // SPATIAL_MERGE_SIZE) * (w // SPATIAL_MERGE_SIZE)
    tokens: list[int] = []
    for frame in range(t):
        if frame:
            tokens.append(4)
        tokens += [VISION_START_TOKEN_ID] + [VIDEO_TOKEN_ID] * per_frame + [VISION_END_TOKEN_ID]
    return tokens


def _image_row():
    tokens = [2, 3]
    for grid in IMAGE_GRID_THW:
        tokens += _image_tokens(grid) + [4]
    tokens += [5, 6, 7]
    input_ids = torch.tensor([tokens])
    mm_token_type_ids = (input_ids == IMAGE_TOKEN_ID).int()
    return input_ids, mm_token_type_ids


def _video_row():
    tokens = [2, 3] + _video_tokens(VIDEO_GRID_THW[0]) + [5, 6]
    input_ids = torch.tensor([tokens])
    mm_token_type_ids = (input_ids == VIDEO_TOKEN_ID).int() * 2
    return input_ids, mm_token_type_ids


def _pixels_for(model, grid_thw: torch.Tensor, *, seed: int = 1) -> torch.Tensor:
    vision = model.config.vision_config
    patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(int(grid_thw.prod(-1).sum()), patch_dim, generator=generator)


def _capture_language_model_inputs(model):
    captured = {}

    def hook(_module, _args, kwargs):
        captured.update(kwargs)

    handle = model.model.language_model.register_forward_pre_hook(hook, with_kwargs=True)
    return captured, handle


def _count_vision_forwards(model):
    calls = []
    handle = model.model.visual.register_forward_hook(lambda *_: calls.append(None))
    return calls, handle


def test_image_features_fill_placeholders_in_grid_order():
    model = _model().eval()
    input_ids, mm_token_type_ids = _image_row()
    pixel_values = _pixels_for(model, IMAGE_GRID_THW)
    captured, _ = _capture_language_model_inputs(model)

    with torch.no_grad():
        model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=IMAGE_GRID_THW,
            mm_token_type_ids=mm_token_type_ids,
        )
        expected_features = model.model.visual(
            pixel_values.type(model.model.visual.dtype), grid_thw=IMAGE_GRID_THW, return_dict=True
        ).pooler_output
        token_embeddings = model.model.get_input_embeddings()(input_ids)

    inputs_embeds = captured["inputs_embeds"]
    image_positions = input_ids[0] == IMAGE_TOKEN_ID
    torch_assert_equal(inputs_embeds[0, image_positions], expected_features)
    torch_assert_equal(inputs_embeds[0, ~image_positions], token_embeddings[0, ~image_positions])


def test_video_and_combined_media_features_fill_placeholders():
    model = _model().eval()
    tokens = [2] + _image_tokens(IMAGE_GRID_THW[0]) + [3] + _video_tokens(VIDEO_GRID_THW[0]) + [5]
    input_ids = torch.tensor([tokens])
    mm_token_type_ids = (input_ids == IMAGE_TOKEN_ID).int() + (input_ids == VIDEO_TOKEN_ID).int() * 2
    img_pixels = _pixels_for(model, IMAGE_GRID_THW[:1], seed=1)
    vid_pixels = _pixels_for(model, VIDEO_GRID_THW, seed=2)
    captured, _ = _capture_language_model_inputs(model)

    with torch.no_grad():
        model(
            input_ids=input_ids,
            pixel_values=img_pixels,
            image_grid_thw=IMAGE_GRID_THW[:1],
            pixel_values_videos=vid_pixels,
            video_grid_thw=VIDEO_GRID_THW,
            mm_token_type_ids=mm_token_type_ids,
        )
        expected_img = model.model.visual(img_pixels, grid_thw=IMAGE_GRID_THW[:1], return_dict=True).pooler_output
        expected_vid = model.model.visual(vid_pixels, grid_thw=VIDEO_GRID_THW, return_dict=True).pooler_output

    inputs_embeds = captured["inputs_embeds"]
    torch_assert_equal(inputs_embeds[0, input_ids[0] == IMAGE_TOKEN_ID], expected_img)
    torch_assert_equal(inputs_embeds[0, input_ids[0] == VIDEO_TOKEN_ID], expected_vid)


def test_placeholder_count_mismatch_raises_for_image_and_video():
    model = _model().eval()
    input_ids, mm_token_type_ids = _image_row()
    first_img = int((input_ids[0] == IMAGE_TOKEN_ID).nonzero()[0])
    input_ids[0, first_img] = 4
    mm_token_type_ids[0, first_img] = 0

    with pytest.raises(ValueError, match="Image features and image tokens do not match"):
        model(
            input_ids=input_ids,
            pixel_values=_pixels_for(model, IMAGE_GRID_THW),
            image_grid_thw=IMAGE_GRID_THW,
            mm_token_type_ids=mm_token_type_ids,
        )

    vid_ids, vid_types = _video_row()
    first_vid = int((vid_ids[0] == VIDEO_TOKEN_ID).nonzero()[0])
    vid_ids[0, first_vid] = 4
    vid_types[0, first_vid] = 0

    with pytest.raises(ValueError, match="Video features and video tokens do not match"):
        model(
            input_ids=vid_ids,
            pixel_values_videos=_pixels_for(model, VIDEO_GRID_THW),
            video_grid_thw=VIDEO_GRID_THW,
            mm_token_type_ids=vid_types,
        )


def test_interleaved_mrope_rotary_embedding_matches_hf():
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding

    model = _model().eval()
    hf_rope = Qwen3_5MoeTextRotaryEmbedding(model.config.text_config)
    ap_rope = model.model.language_model.rotary_emb

    input_ids, mm_token_type_ids = _image_row()
    cu_seqlens = torch.tensor([0, input_ids.shape[-1]], dtype=torch.int32)
    packed_positions = mrope_position_ids(
        mm_token_type_ids,
        cu_seqlens,
        spatial_merge_size=SPATIAL_MERGE_SIZE,
        image_grid_thw=IMAGE_GRID_THW,
    )
    rotary_positions = packed_positions[1:]  # [3, 1, S]
    assert not torch.equal(rotary_positions[0], rotary_positions[1])
    assert not torch.equal(rotary_positions[1], rotary_positions[2])

    x = torch.randn(1, input_ids.shape[-1], model.config.text_config.hidden_size)
    with torch.no_grad():
        ap_cos, ap_sin = ap_rope(x, rotary_positions)
        hf_cos, hf_sin = hf_rope(x, rotary_positions)

    torch_assert_close(ap_cos, hf_cos, rtol=0, atol=1e-6)
    torch_assert_close(ap_sin, hf_sin, rtol=0, atol=1e-6)


def test_multimodal_forward_matches_hf_for_packed_4ch_and_3ch_positions():
    """Full AP multimodal forward (vision + GDN + gated attention + interleaved M-RoPE) matches HF."""
    ap_model = _model(fp32_parity=False).eval()
    hf_model = transformers.Qwen3_5MoeForConditionalGeneration(ap_model.config).eval()

    # Replace both models' MoE blocks with identical dense MLPs (histc has no CPU kernel).
    for layer_idx, (ap_layer, hf_layer) in enumerate(
        zip(ap_model.model.language_model.layers, hf_model.model.language_model.layers, strict=True)
    ):
        dense = _DenseMLP(ap_model.config.text_config.hidden_size)
        ap_layer.mlp = dense
        # Copy the exact same projection + shared expert into a tiny HF-compatible MLP wrapper.
        shared_expert = ap_layer.shared_expert
        shared_gate = ap_layer.shared_expert_gate

        class _MatchedHFMLP(torch.nn.Module):
            def __init__(self, routed, shared, gate):
                super().__init__()
                self.routed = routed
                self.shared = shared
                self.gate = gate

            def forward(self, hidden_states):
                flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                shared_out = torch.sigmoid(self.gate(flat)) * self.shared(flat)
                return self.routed(hidden_states) + shared_out.view_as(hidden_states)

        hf_layer.mlp = _MatchedHFMLP(dense, shared_expert, shared_gate)

    # Copy all weights except the language-model MoE MLP blocks (already shared above) from AP into HF.
    ap_state = ap_model.state_dict()
    hf_state = hf_model.state_dict()
    for name in hf_state:
        if ".language_model.layers." in name and ".mlp." in name:
            continue
        assert name in ap_state, f"missing {name} in AP state_dict"
        hf_state[name].copy_(ap_state[name])

    tokens = [2, 3] + _image_tokens(IMAGE_GRID_THW[0]) + [4] + _video_tokens(VIDEO_GRID_THW[0]) + [5, 6]
    input_ids = torch.tensor([tokens])
    mm_token_type_ids = (input_ids == IMAGE_TOKEN_ID).int() + (input_ids == VIDEO_TOKEN_ID).int() * 2
    img_pixels = _pixels_for(ap_model, IMAGE_GRID_THW[:1], seed=11)
    vid_pixels = _pixels_for(ap_model, VIDEO_GRID_THW, seed=12)
    packed_positions = mrope_position_ids(
        mm_token_type_ids,
        torch.tensor([0, len(tokens)], dtype=torch.int32),
        spatial_merge_size=SPATIAL_MERGE_SIZE,
        image_grid_thw=IMAGE_GRID_THW[:1],
        video_grid_thw=VIDEO_GRID_THW,
    )

    common = dict(
        input_ids=input_ids,
        pixel_values=img_pixels,
        image_grid_thw=IMAGE_GRID_THW[:1],
        pixel_values_videos=vid_pixels,
        video_grid_thw=VIDEO_GRID_THW,
    )
    with torch.no_grad():
        hf_logits = hf_model(**common, mm_token_type_ids=mm_token_type_ids, use_cache=False).logits
        ap_packed = ap_model(**common, position_ids=packed_positions, use_cache=False)["logits"]
        ap_3ch = ap_model(**common, position_ids=packed_positions[1:], use_cache=False)["logits"]
        ap_auto = ap_model(**common, mm_token_type_ids=mm_token_type_ids, use_cache=False)["logits"]

    torch_assert_close(ap_packed, hf_logits, rtol=1e-4, atol=1e-5)
    torch_assert_equal(ap_3ch, ap_packed)
    torch_assert_equal(ap_auto, ap_packed)


def test_packed_rows_are_isolated_across_gdn_and_sdpa():
    model = _model().eval()
    row0 = [2, 3] + _image_tokens(IMAGE_GRID_THW[0]) + [4, 5]
    row1 = [6] + _video_tokens(VIDEO_GRID_THW[0]) + [7, 8]
    row2 = [9, 10, 11, 12]
    img_pixels = _pixels_for(model, IMAGE_GRID_THW[:1], seed=3)
    vid_pixels = _pixels_for(model, VIDEO_GRID_THW, seed=4)

    packed_ids = torch.tensor([row0 + row1 + row2])
    packed_types = (packed_ids == IMAGE_TOKEN_ID).int() + (packed_ids == VIDEO_TOKEN_ID).int() * 2
    cu_seqlens = torch.tensor(
        [0, len(row0), len(row0) + len(row1), len(row0) + len(row1) + len(row2)], dtype=torch.int32
    )
    packed_pos = mrope_position_ids(
        packed_types,
        cu_seqlens,
        spatial_merge_size=SPATIAL_MERGE_SIZE,
        image_grid_thw=IMAGE_GRID_THW[:1],
        video_grid_thw=VIDEO_GRID_THW,
    )

    with torch.no_grad():
        packed_logits = model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            pixel_values=img_pixels,
            image_grid_thw=IMAGE_GRID_THW[:1],
            pixel_values_videos=vid_pixels,
            video_grid_thw=VIDEO_GRID_THW,
            use_cache=False,
        )["logits"]

        r0_ids = torch.tensor([row0])
        r0_logits = model(
            input_ids=r0_ids,
            pixel_values=img_pixels,
            image_grid_thw=IMAGE_GRID_THW[:1],
            mm_token_type_ids=(r0_ids == IMAGE_TOKEN_ID).int(),
        )["logits"]

        r1_ids = torch.tensor([row1])
        r1_logits = model(
            input_ids=r1_ids,
            pixel_values_videos=vid_pixels,
            video_grid_thw=VIDEO_GRID_THW,
            mm_token_type_ids=(r1_ids == VIDEO_TOKEN_ID).int() * 2,
        )["logits"]

        r2_logits = model(input_ids=torch.tensor([row2]))["logits"]

    s0, s1, s2, s3 = cu_seqlens.tolist()
    torch_assert_close(packed_logits[:, s0:s1], r0_logits, rtol=1e-5, atol=1e-5)
    torch_assert_close(packed_logits[:, s1:s2], r1_logits, rtol=1e-5, atol=1e-5)
    torch_assert_close(packed_logits[:, s2:s3], r2_logits, rtol=1e-5, atol=1e-5)


def test_frozen_vision_trains_language_model_only():
    model = _model().train()
    model.model.visual.requires_grad_(False)
    input_ids, mm_token_type_ids = _image_row()

    logits = model(
        input_ids=input_ids,
        pixel_values=_pixels_for(model, IMAGE_GRID_THW),
        image_grid_thw=IMAGE_GRID_THW,
        mm_token_type_ids=mm_token_type_ids,
    )["logits"]
    logits.float().square().mean().backward()

    assert all(p.grad is None for p in model.model.visual.parameters())
    assert model.model.language_model.embed_tokens.weight.grad is not None
    assert model.model.language_model.layers[1].self_attn.q_proj.weight.grad is not None


def test_vision_weights_survive_checkpoint_conversion():
    model = _model(dense_mlp=False)
    prime_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    vision_state = {name: tensor for name, tensor in prime_state.items() if name.startswith("model.visual.")}
    assert any(".merger." in name for name in vision_state)
    assert any(".pos_embed." in name for name in vision_state)

    state = dict(prime_state)
    Qwen3_5MoeForCausalLM.convert_to_hf(state)
    assert Qwen3_5MoeForCausalLM.is_hf_state_dict(state)
    for name, tensor in vision_state.items():
        torch_assert_equal(state[name], tensor)

    Qwen3_5MoeForCausalLM.convert_to_prime(state)
    assert {name for name in state if name.startswith("model.visual.")} == set(vision_state)
    for name, tensor in vision_state.items():
        torch_assert_equal(state[name], tensor)


def test_meta_init_restores_text_and_vision_rotary_frequencies():
    ref = _model(dense_mlp=False)
    expected_lm = ref.model.language_model.rotary_emb.inv_freq
    ref_vis_rope = getattr(ref.model.visual, "rotary_pos_emb", None) or getattr(ref.model.visual, "rotary_emb")
    expected_vis = ref_vis_rope.inv_freq

    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(_tiny_config())
    model.to_empty(device="cpu")
    model.init_buffers_post_meta()

    vis_rope = getattr(model.model.visual, "rotary_pos_emb", None) or getattr(model.model.visual, "rotary_emb")
    torch_assert_close(model.model.language_model.rotary_emb.inv_freq, expected_lm, rtol=0, atol=0)
    torch_assert_close(vis_rope.inv_freq, expected_vis, rtol=0, atol=0)


def test_vlm_registry_and_lora_leave_vision_tower_frozen():
    pytest.importorskip("peft")
    from arctic_platform.model import get_vision_encoder
    from arctic_platform.model.implementations.moe.vlm import get_language_model
    from arctic_platform.model.patches.peft import apply_peft

    base = _model()
    assert get_vision_encoder(base) is base.model.visual
    assert get_language_model(base) is base.model.language_model

    for target_modules in (["q_proj", "k_proj", "v_proj", "o_proj"], "all-linear"):
        wrapped = apply_peft(
            _model(), {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": target_modules}
        )
        vision = get_vision_encoder(wrapped)
        assert any("lora_" in name for name, _ in wrapped.named_parameters())
        assert [name for name, _ in wrapped.named_parameters() if "lora_" in name and ".visual." in name] == []
        assert not any(p.requires_grad for p in vision.parameters())


def test_dummy_vision_forward_and_gradient_order_for_media_jobs():
    model = _model().train()
    set_media_job(model, True)
    reference = _model().train()
    reference.model.visual.requires_grad_(False)
    calls, _ = _count_vision_forwards(model)

    logits = model(input_ids=TEXT_ONLY_INPUT_IDS)["logits"]
    logits.float().square().mean().backward()
    ref_logits = reference(input_ids=TEXT_ONLY_INPUT_IDS)["logits"]
    ref_logits.float().square().mean().backward()

    assert len(calls) == 1
    torch_assert_equal(logits, ref_logits)
    for name, param in model.model.visual.named_parameters():
        assert param.grad is not None, name
        torch_assert_equal(param.grad, torch.zeros_like(param))

    # Gradient completion order on text-only and image microbatches must match for ZeRO bucket alignment.
    def _grad_order(inputs) -> list[str]:
        model.zero_grad(set_to_none=True)
        ready = []
        handles = [
            p.register_post_accumulate_grad_hook(lambda _p, name=n: ready.append(name))
            for n, p in model.named_parameters()
            if p.requires_grad
        ]
        try:
            model(**inputs)["logits"].float().square().mean().backward()
        finally:
            for handle in handles:
                handle.remove()
        return ready

    input_ids, mm_token_type_ids = _image_row()
    image_order = _grad_order(
        dict(
            input_ids=input_ids,
            pixel_values=_pixels_for(model, IMAGE_GRID_THW),
            image_grid_thw=IMAGE_GRID_THW,
            mm_token_type_ids=mm_token_type_ids,
        )
    )
    text_order = _grad_order(dict(input_ids=TEXT_ONLY_INPUT_IDS))
    assert image_order.index("model.language_model.embed_tokens.weight") > image_order.index(
        "model.visual.patch_embed.proj.weight"
    )
    assert text_order == image_order


def test_dummy_vision_forward_skips_when_not_media_job_or_frozen_or_eval():
    model = _model().train()
    calls, _ = _count_vision_forwards(model)
    model(input_ids=TEXT_ONLY_INPUT_IDS)["logits"].float().square().mean().backward()
    assert calls == []
    assert all(p.grad is None for p in model.model.visual.parameters())

    set_media_job(model, True)
    with torch.no_grad():
        model(input_ids=TEXT_ONLY_INPUT_IDS)
    model.eval()
    model(input_ids=TEXT_ONLY_INPUT_IDS)
    assert calls == []

    model.train()
    model.model.visual.requires_grad_(False)
    model(input_ids=TEXT_ONLY_INPUT_IDS)["logits"].float().square().mean().backward()
    assert calls == []


def test_text_varlen_kwargs_are_stripped_from_vision_encoder():
    model = _model().eval()
    img_pixels = _pixels_for(model, IMAGE_GRID_THW[:1], seed=7)
    with torch.no_grad():
        expected = model.model.visual(img_pixels, grid_thw=IMAGE_GRID_THW[:1], return_dict=True).pooler_output
        actual = model.model.visual(
            img_pixels,
            grid_thw=IMAGE_GRID_THW[:1],
            return_dict=True,
            cu_seq_lens_q=torch.tensor([0, 4, 8], dtype=torch.int32),
            cu_seq_lens_k=torch.tensor([0, 4, 8], dtype=torch.int32),
            max_length_q=4,
            max_length_k=4,
            seq_idx=torch.zeros((1, 8), dtype=torch.int32),
        ).pooler_output
    torch_assert_equal(actual, expected)


def _direct_logprobs(model, row: dict) -> torch.Tensor:
    input_ids = torch.tensor([row["tokens"]])
    kwargs: dict = dict(input_ids=input_ids, use_cache=False)
    if "pixel_values" in row:
        kwargs.update(pixel_values=row["pixel_values"], image_grid_thw=row["image_grid"])
    if "pixel_values_videos" in row:
        kwargs.update(pixel_values_videos=row["pixel_values_videos"], video_grid_thw=row["video_grid"])
    if "image_grid" in row or "video_grid" in row:
        kwargs["mm_token_type_ids"] = torch.tensor([row["types"]], dtype=torch.int32)
    with torch.no_grad():
        logits = model(**kwargs)["logits"]
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    return F.log_softmax(shift_logits, dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1).squeeze(0)


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_run_pipeline_media_rows_match_direct_forward(pack):
    model = _model().eval()
    rows = [
        dict(
            tokens=[2, 3] + _image_tokens(IMAGE_GRID_THW[0]) + [4, 5],
            image_grid=IMAGE_GRID_THW[:1],
            pixel_values=_pixels_for(model, IMAGE_GRID_THW[:1], seed=21),
        ),
        dict(
            tokens=[6] + _video_tokens(VIDEO_GRID_THW[0]) + [7, 8],
            video_grid=VIDEO_GRID_THW,
            pixel_values_videos=_pixels_for(model, VIDEO_GRID_THW, seed=22),
        ),
        dict(tokens=[9, 10, 11, 12, 13, 14]),
    ]
    for row in rows:
        row["types"] = [1 if t == IMAGE_TOKEN_ID else (2 if t == VIDEO_TOKEN_ID else 0) for t in row["tokens"]]

    width = max(len(r["tokens"]) for r in rows)
    input_ids = torch.full((len(rows), width), PAD_TOKEN_ID, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    mm_types = torch.zeros((len(rows), width), dtype=torch.int32)
    for i, row in enumerate(rows):
        n = len(row["tokens"])
        input_ids[i, :n] = torch.tensor(row["tokens"])
        attention_mask[i, :n] = 1
        mm_types[i, :n] = torch.tensor(row["types"], dtype=torch.int32)

    batch = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        mm_token_type_ids=mm_types,
        pixel_values=rows[0]["pixel_values"],
        image_grid_thw=rows[0]["image_grid"],
        image_row_ids=torch.tensor([0]),
        pixel_values_videos=rows[1]["pixel_values_videos"],
        video_grid_thw=rows[1]["video_grid"],
        video_row_ids=torch.tensor([1]),
    )
    meta = {"pad_token_id": PAD_TOKEN_ID}
    processing = {"post": ["compute_logprobs"], "loss_fn": None}
    if pack:
        (calls,) = plan_calls([attention_mask.sum(-1).tolist()], 10240)
        result = execute_calls(
            model, batch, meta, processing, calls, backward=False, device="cpu", return_tensors=True
        )
    else:
        result = run_pipeline(model, (), batch, meta, processing, "cpu", backward=False, return_tensors=True)
    out = torch.as_tensor(result["batch"]["logprobs"])

    for i, row in enumerate(rows):
        n = len(row["tokens"])
        torch_assert_close(out[i, : n - 1].float(), _direct_logprobs(model, row), rtol=1e-5, atol=1e-5)


def test_run_pipeline_prepacked_media_matches_direct_forward():
    model = _model().eval()
    row0 = dict(
        tokens=[2, 3] + _image_tokens(IMAGE_GRID_THW[0]) + [4, 5],
        image_grid=IMAGE_GRID_THW[:1],
        pixel_values=_pixels_for(model, IMAGE_GRID_THW[:1], seed=31),
    )
    row1 = dict(
        tokens=[6] + _video_tokens(VIDEO_GRID_THW[0]) + [7, 8],
        video_grid=VIDEO_GRID_THW,
        pixel_values_videos=_pixels_for(model, VIDEO_GRID_THW, seed=32),
    )
    for row in (row0, row1):
        row["types"] = [1 if t == IMAGE_TOKEN_ID else (2 if t == VIDEO_TOKEN_ID else 0) for t in row["tokens"]]

    packed_tokens = row0["tokens"] + row1["tokens"]
    packed_types = torch.tensor([row0["types"] + row1["types"]], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, len(row0["tokens"]), len(packed_tokens)], dtype=torch.int32)
    position_ids = mrope_position_ids(
        packed_types,
        cu_seqlens,
        spatial_merge_size=SPATIAL_MERGE_SIZE,
        image_grid_thw=row0["image_grid"],
        video_grid_thw=row1["video_grid"],
    )
    batch = dict(
        input_ids=torch.tensor([packed_tokens]),
        position_ids=position_ids,
        pixel_values=row0["pixel_values"],
        image_grid_thw=row0["image_grid"],
        image_row_ids=torch.tensor([0]),
        pixel_values_videos=row1["pixel_values_videos"],
        video_grid_thw=row1["video_grid"],
        video_row_ids=torch.tensor([1]),
    )
    result = run_pipeline(
        model,
        (),
        batch,
        {"pad_token_id": PAD_TOKEN_ID, "cu_seqlens": cu_seqlens},
        {"post": ["compute_logprobs"], "loss_fn": None},
        "cpu",
        backward=False,
        return_tensors=True,
    )
    packed_logprobs = torch.as_tensor(result["batch"]["logprobs"]).squeeze(0).float()
    s0, s1, s2 = cu_seqlens.tolist()
    torch_assert_close(packed_logprobs[s0 : s1 - 1], _direct_logprobs(model, row0), rtol=1e-5, atol=1e-5)
    torch_assert_close(packed_logprobs[s1 : s2 - 1], _direct_logprobs(model, row1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("attn_impl", ["flash_attention_2", "flash_attention_3", "flash_attention_4"])
def test_varlen_flash_attention_refuses_3ch_position_ids(attn_impl):
    model = _model().eval()
    language_model = model.model.language_model
    language_model.config._attn_implementation = attn_impl

    input_ids = torch.tensor([[2, 3, 4, 5]], dtype=torch.long)
    three_ch_positions = torch.arange(4, dtype=torch.long).view(1, 1, 4).expand(3, 1, 4)

    with pytest.raises(ValueError, match="4-channel M-RoPE"):
        language_model(input_ids=input_ids, position_ids=three_ch_positions)
