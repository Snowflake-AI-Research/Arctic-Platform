"""``fp32_vision`` for the huggingface loader's Qwen-VL models (e.g. Qwen3.8-27B).

CPU only, on a tiny ``qwen3_5`` vision-language model in bf16 with Arctic's media hooks attached, as
``load_huggingface`` attaches them.
"""

import copy

import pytest
import torch
import torch.nn as nn

from arctic_platform.model.implementations.moe.vlm import run_frozen_vision_in_fp32
from arctic_platform.model.loaders.huggingface import HuggingfaceOptions
from arctic_platform.model.loaders.huggingface import _attach_vlm_media_support

PATCH_DIM = 3 * 2 * 4 * 4  # channels x temporal patch x patch x patch


def _tiny_qwen3_5_vlm():
    from transformers import Qwen3_5Config
    from transformers import Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["full_attention", "full_attention"],
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=16,
            patch_size=4,
            spatial_merge_size=2,
            temporal_patch_size=2,
        ),
        image_token_id=100,
        video_token_id=101,
        vision_start_token_id=102,
        vision_end_token_id=103,
    )
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).eval()
    _attach_vlm_media_support(model)
    model.model.visual.requires_grad_(False)
    return model


def _media():
    torch.manual_seed(1)
    return torch.randn(16, PATCH_DIM), torch.tensor([[1, 4, 4]])


def test_the_option_is_off_by_default():
    assert HuggingfaceOptions().fp32_vision is False
    assert HuggingfaceOptions.model_validate({"fp32_vision": True}).fp32_vision is True


def test_without_fp32_vision_the_tower_keeps_its_dtype():
    model = _tiny_qwen3_5_vlm()
    pixels, grid = _media()
    out = model.model.get_image_features(pixels, grid)
    assert next(model.model.visual.parameters()).dtype == torch.bfloat16
    assert out.pooler_output[0].dtype == torch.bfloat16


def test_fp32_vision_runs_the_frozen_tower_in_fp32_and_leaves_the_language_model_alone():
    model = _tiny_qwen3_5_vlm()
    reference = copy.deepcopy(model.model.visual).float()
    run_frozen_vision_in_fp32(model)
    pixels, grid = _media()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model.model.get_image_features(pixels, grid)
    assert all(p.dtype == torch.float32 for p in model.model.visual.parameters())
    assert all(p.dtype == torch.bfloat16 for p in model.model.language_model.parameters())
    expected = reference(pixels, grid_thw=grid).pooler_output
    assert out.pooler_output[0].dtype == torch.float32
    assert torch.equal(out.pooler_output[0], expected)


def test_fp32_vision_covers_videos_through_get_image_features():
    model = _tiny_qwen3_5_vlm()
    run_frozen_vision_in_fp32(model)
    pixels, grid = _media()
    out = model.model.get_video_features(pixels, grid)
    assert out.pooler_output[0].dtype == torch.float32


def test_a_media_forward_scatters_the_fp32_embeddings_in_the_language_model_dtype():
    model = _tiny_qwen3_5_vlm()
    run_frozen_vision_in_fp32(model)
    pixels, grid = _media()
    ids = torch.tensor([[1, 102] + [100] * 4 + [103, 2]])
    types = (ids == 100).to(torch.int32)  # the processor's mm_token_type_ids: 1 on image placeholders
    logits = model(input_ids=ids, pixel_values=pixels, image_grid_thw=grid, mm_token_type_ids=types).logits
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


def test_fp32_vision_runs_the_tower_with_tf32_off_and_restores_the_job_settings(monkeypatch):
    """A training job leaves cuDNN TF32 on (PyTorch's default); the fp32 tower's conv and matmuls must not run TF32,
    and the job's settings come back after the vision forward."""
    from arctic_platform.model.implementations.moe import vlm

    model = _tiny_qwen3_5_vlm()
    run_frozen_vision_in_fp32(model)
    seen = []
    model.model.visual.register_forward_pre_hook(
        lambda *_: seen.append((torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()))
    )
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        model.model.get_image_features(*_media())
        assert seen == [(False, "highest")]
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
        with pytest.raises(RuntimeError, match="inside"):
            with vlm.fp32_vision_precision("cpu"):
                raise RuntimeError("inside")
        assert torch.backends.cudnn.allow_tf32 is True and torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_fp32_vision_refuses_a_tower_the_sampler_switch_does_not_cover(monkeypatch):
    """ARCTIC_FP32_VISION patches only vLLM's Qwen3_VisionTransformer: another tower (Qwen2-VL, Qwen2.5-VL, ...) in
    fp32 on the trainer alone is refused by name."""
    from arctic_platform.model.implementations.moe import vlm

    monkeypatch.setattr(vlm, "FP32_VISION_TOWERS", frozenset({"Qwen3VLVisionModel"}))
    with pytest.raises(ValueError, match="Qwen3_5VisionModel"):
        run_frozen_vision_in_fp32(_tiny_qwen3_5_vlm())


def test_fp32_vision_refuses_a_trainable_tower():
    model = _tiny_qwen3_5_vlm()
    model.model.visual.requires_grad_(True)
    run_frozen_vision_in_fp32(model)
    pixels, grid = _media()
    with pytest.raises(ValueError, match="frozen vision tower"):
        model.model.get_image_features(pixels, grid)
    assert next(model.model.visual.parameters()).dtype == torch.bfloat16


def test_fp32_vision_refuses_a_model_without_a_vision_tower():
    with pytest.raises(ValueError, match="no vision tower"):
        run_frozen_vision_in_fp32(nn.Linear(2, 2))


@pytest.mark.parametrize("fp32_vision", [False, True], ids=["off", "on"])
def test_fp32_vision_loads_the_vision_tower_with_sdpa_under_flash_attention(monkeypatch, fp32_vision):
    """Flash attention takes no fp32 inputs: under fp32_vision the vision config loads with sdpa, the text keeps
    the requested flash implementation; without the option the request passes through unchanged."""
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model import ModelSpec
    from arctic_platform.model.loaders import huggingface

    model = _tiny_qwen3_5_vlm()
    seen = {}

    def from_pretrained(*args, **kwargs):
        seen.update(kwargs)
        return model

    monkeypatch.setattr(huggingface, "_hf_model_type_for_load", lambda ctx, config=None: "qwen3_5")
    monkeypatch.setattr(huggingface.AutoModelForImageTextToText, "from_pretrained", from_pretrained)
    spec = ModelSpec(
        model_path_or_name="tiny",
        loader="huggingface",
        attn_implementation="flash_attention_2",
        loader_options={"fp32_vision": fp32_vision},
    )

    huggingface.load_huggingface(LoaderContext(spec=spec))

    if fp32_vision:
        assert seen["attn_implementation"] == {
            "": "sdpa",
            "text_config": "flash_attention_2",
            "vision_config": "sdpa",
        }
    else:
        assert seen["attn_implementation"] == "flash_attention_2"


def test_fp32_vision_refuses_a_tower_already_in_fp32_that_trains_or_zero3_partitions():
    """The refusals run before the early return for a tower already in fp32."""
    from arctic_platform.model.implementations.moe.vlm import cast_frozen_vision_to_fp32

    tower = nn.Linear(2, 2)  # fp32, trainable
    with pytest.raises(ValueError, match="frozen vision tower"):
        cast_frozen_vision_to_fp32(tower)
    tower.requires_grad_(False)
    tower.weight.ds_id = 7
    with pytest.raises(ValueError, match="ZeRO-3"):
        cast_frozen_vision_to_fp32(tower)


class _FakeFp8Method:
    """Stands in for a quantized linear's method."""


def test_fp32_vision_refuses_a_quantized_tower_before_casting():
    from arctic_platform.model.implementations.moe.vlm import cast_frozen_vision_to_fp32

    model = _tiny_qwen3_5_vlm()
    visual = model.model.visual
    linear = next(m for m in visual.modules() if isinstance(m, nn.Linear))
    linear.quant_method = _FakeFp8Method()
    run_frozen_vision_in_fp32(model)
    pixels, grid = _media()
    with pytest.raises(ValueError, match="quantized vision tower in fp32: .* uses _FakeFp8Method"):
        model.model.get_image_features(pixels, grid)
    assert {p.dtype for p in visual.parameters()} == {torch.bfloat16}
    del linear.quant_method
    linear.weight_scale = nn.Parameter(torch.ones(1).to(torch.float8_e4m3fn), requires_grad=False)
    with pytest.raises(ValueError, match="weight_scale is torch.float8_e4m3fn"):
        cast_frozen_vision_to_fp32(visual)
    assert linear.weight.dtype == torch.bfloat16
