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

"""Inkling2 vision tower: parity with Hugging Face's eager tower, checkpoint names, the embedding merge and LoRA."""

import pytest
import torch
import torch.nn.functional as F

from arctic_platform.model.implementations.inkling2.vision_inkling2 import Inkling2VisionConfig
from arctic_platform.model.implementations.inkling2.vision_inkling2 import Inkling2VisionTower
from arctic_platform.testing_utils import torch_assert_close

VISION = dict(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    mlp_ratio=2.0,
    native_patch_size=4,
    adapter_merge_size=2,
    posemb_grid_size=4,
    projection_hidden_dim=48,
    projector_bias=False,
    layer_norm_eps=1e-5,
)
TEXT_HIDDEN = 64
# One token per tile of (merge * patch)^2 pixels: 2x3, 1x1 and 3x2 tiles (patch grids 4x6, 2x2, 6x4).
GRIDS = torch.tensor([[1, 2, 3], [1, 1, 1], [1, 3, 2]])

# Hugging Face name of each checkpoint-native tower parameter (``conversion_mapping``'s ``inkling2`` entry).
HF_RENAMES = (
    ("backbone.embeddings.position_embedding", "embeddings.position_embedding.weight"),
    ("backbone.embeddings.", "embeddings."),
    ("backbone.ln_pre.", "pre_layernorm."),
    ("backbone.layers.", "layers."),
    (".ln_1.", ".layernorm_before."),
    (".ln_2.", ".layernorm_after."),
    (".mlp.c_fc.", ".mlp.fc1."),
    (".mlp.c_proj.", ".mlp.fc2."),
    (".ls_1.gamma", ".lambda_1"),
    (".ls_2.gamma", ".lambda_2"),
    ("proj_in.", "merger.linear_1."),
    ("proj_out.", "merger.linear_2."),
)


def hf_name(name):
    for old, new in HF_RENAMES:
        name = name.replace(old, new)
    return name


def random_tower(seed=0):
    torch.manual_seed(seed)
    tower = Inkling2VisionTower(Inkling2VisionConfig.from_dict(VISION, TEXT_HIDDEN))
    with torch.no_grad():
        for parameter in tower.parameters():
            parameter.normal_(std=0.3)
    return tower


def random_tiles(grids=GRIDS, seed=1):
    generator = torch.Generator().manual_seed(seed)
    side = VISION["adapter_merge_size"] * VISION["native_patch_size"]
    return torch.rand(int(grids.prod(-1).sum()), side, side, 3, generator=generator) * 2 - 1


def hf_tower(tower):
    """Hugging Face's eager ``Inkling2VisionModel`` holding ``tower``'s weights, where transformers has it."""
    try:
        from transformers.models.inkling2 import configuration_inkling2
        from transformers.models.inkling2 import modeling_inkling2
    except ImportError:
        return None
    config = configuration_inkling2.Inkling2VisionConfig(**VISION, text_hidden_size=TEXT_HIDDEN)
    config._attn_implementation = "eager"
    reference = modeling_inkling2.Inkling2VisionModel(config).eval()
    state = {hf_name(name): value for name, value in tower.state_dict().items()}
    missing, unexpected = reference.load_state_dict(state, strict=False)
    assert not unexpected and all("inv_freq" in name for name in missing), (missing, unexpected)
    return reference


def eager_reference(tower, tiles, grids):
    """Hugging Face's eager ``Inkling2VisionModel`` (transformers 5cae489) step by step, in float64, on ``tower``'s
    weights: raster-order patches, ``F.interpolate`` position embeddings, eager softmax attention per image."""
    weights = {name: value.double() for name, value in tower.state_dict().items()}
    config = tower.config
    merge, patch, heads = config.adapter_merge_size, config.native_patch_size, config.num_attention_heads
    hidden_size, side = config.hidden_size, config.posemb_grid_size
    embeddings = "backbone.embeddings."
    table = weights[embeddings + "position_embedding"].T.reshape(1, hidden_size, side, side)
    head_dim = hidden_size // heads
    spatial = head_dim // 2
    inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, spatial, 2, dtype=torch.float64) / spatial))
    outputs, start = [], 0
    for _, h, w in grids.tolist():
        image = tiles[start : start + h * w].double().reshape(h, w, merge, patch, merge, patch, 3)
        start += h * w
        rows, cols = h * merge, w * merge
        # [rows, cols, patch, patch, 3] in raster order.
        grid = image.permute(0, 2, 1, 4, 3, 5, 6).reshape(rows, cols, patch * patch * 3)
        x = grid.reshape(rows * cols, -1) @ weights[embeddings + "patch_embedding.weight"].T
        resized = F.interpolate(table, size=(rows, cols), mode="bilinear", align_corners=False)
        x = x + resized[0].permute(1, 2, 0).reshape(rows * cols, hidden_size)
        cls = weights[embeddings + "class_embedding"] + weights[embeddings + "cls_position_embedding"]
        x = torch.cat((cls[None], x))
        x = F.layer_norm(x, (hidden_size,), weights["backbone.ln_pre.weight"], weights["backbone.ln_pre.bias"])
        r, c = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        positions = torch.cat((torch.zeros(1, 2), torch.stack((r.flatten(), c.flatten()), -1) + 1)).double()
        freqs = positions[..., None] * inv_freq
        angles = torch.cat((freqs[:, 1], freqs[:, 0]), -1).repeat_interleave(2, -1)

        def rope(t):
            pairs = t.reshape(*t.shape[:-1], -1, 2)
            rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).flatten(-2)
            return t * angles.cos()[:, None] + rotated * angles.sin()[:, None]

        for index in range(config.num_hidden_layers):
            layer = f"backbone.layers.{index}."

            def linear(name, t, layer=layer):
                return t @ weights[layer + name + ".weight"].T + weights[layer + name + ".bias"]

            def norm(name, t, layer=layer):
                weight, bias = weights[layer + name + ".weight"], weights[layer + name + ".bias"]
                return F.layer_norm(t, (hidden_size,), weight, bias)

            y = norm("ln_1", x)
            q, k, v = (linear(f"self_attn.{name}_proj", y).view(-1, heads, head_dim) for name in "qkv")
            q, k = rope(q).transpose(0, 1), rope(k).transpose(0, 1)
            scores = (q @ k.transpose(1, 2)) * head_dim**-0.5
            attended = (scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1).reshape(-1, hidden_size)
            x = x + weights[layer + "ls_1.gamma"] * linear("self_attn.out_proj", attended)
            y = linear("mlp.c_proj", F.gelu(linear("mlp.c_fc", norm("ln_2", x))))
            x = x + weights[layer + "ls_2.gamma"] * y
        # Each token pools its merge x merge block of patches, row-major within the block.
        patches = x[1:].reshape(h, merge, w, merge, hidden_size).permute(0, 2, 1, 3, 4).reshape(h * w, -1)
        projected = F.gelu(patches @ weights["proj_in.weight"].T) @ weights["proj_out.weight"].T
        outputs.append(projected)
    return torch.cat(outputs)


def test_tower_matches_hugging_face_eager():
    """Float32 tower outputs match a float64 transcription of Hugging Face's eager tower, and the eager tower itself
    where the installed transformers has Inkling2."""
    tower = random_tower()
    tiles = random_tiles()
    with torch.no_grad():
        actual = tower(tiles.flatten(1), GRIDS)
        expected = eager_reference(tower, tiles, GRIDS)
        reference = hf_tower(tower)
        hugging_face = None if reference is None else reference(pixel_values=tiles, image_grid_thw=GRIDS).pooler_output
    assert actual.shape == (int(GRIDS.prod(-1).sum()), TEXT_HIDDEN)
    # The tower runs in float32 against a float64 (or another kernel's float32) reference: float32 rounding over the
    # tower's layers, outputs of order 1.
    torch_assert_close(actual.double(), expected, rtol=0, atol=1e-5)
    if hugging_face is not None:
        torch_assert_close(actual, hugging_face, rtol=0, atol=1e-5)


def test_tower_runs_images_alone():
    """Each image attends only to itself: one image's output is the same alone and in a batch."""
    tower = random_tower()
    tiles = random_tiles()
    with torch.no_grad():
        together = tower(tiles, GRIDS)
        first = int(GRIDS[0].prod())
        alone = tower(tiles[:first], GRIDS[:1])
    # Float32 matmuls over a different number of rows may block their sums differently: rounding only.
    torch_assert_close(together[:first], alone, rtol=0, atol=1e-5)


# Checkpoint rev 14f2cb2's vision tensors other than the per-layer ones, with their shapes.
CHECKPOINT_VISION_SHAPES = {
    "model.visual.backbone.embeddings.class_embedding": (1024,),
    "model.visual.backbone.embeddings.cls_position_embedding": (1024,),
    "model.visual.backbone.embeddings.patch_embedding.weight": (1024, 1200),
    "model.visual.backbone.embeddings.position_embedding": (1024, 1024),
    "model.visual.backbone.ln_pre.weight": (1024,),
    "model.visual.backbone.ln_pre.bias": (1024,),
    "model.visual.proj_in.weight": (4096, 4096),
    "model.visual.proj_out.weight": (4608, 4096),
}
CHECKPOINT_LAYER_TENSORS = (
    "ln_1.bias",
    "ln_1.weight",
    "ln_2.bias",
    "ln_2.weight",
    "ls_1.gamma",
    "ls_2.gamma",
    "mlp.c_fc.bias",
    "mlp.c_fc.weight",
    "mlp.c_proj.bias",
    "mlp.c_proj.weight",
    *(f"self_attn.{p}_proj.{kind}" for p in ("q", "k", "v", "out") for kind in ("bias", "weight")),
)
CHECKPOINT_VISION_CONFIG = {
    "temporal_patch_size": 2,
    "native_patch_size": 20,
    "adapter_merge_size": 2,
    "projection_hidden_dim": 4096,
    "projector_bias": False,
    "hidden_size": 1024,
    "num_hidden_layers": 23,
    "num_attention_heads": 16,
    "mlp_ratio": 4.0,
    "posemb_grid_size": 32,
    "layer_norm_eps": 1e-05,
}


def test_checkpoint_vision_weights_fill_the_tower():
    from arctic_platform.model.implementations.inkling2.weights import weight_targets

    names = set(CHECKPOINT_VISION_SHAPES) | {
        f"model.visual.backbone.layers.{index}.{tensor}" for index in range(23) for tensor in CHECKPOINT_LAYER_TENSORS
    }
    assert len(names) == 422
    with torch.device("meta"):
        tower = Inkling2VisionTower(Inkling2VisionConfig.from_dict(CHECKPOINT_VISION_CONFIG, 4608))
    parameters = {f"model.visual.{name}": tensor.shape for name, tensor in tower.state_dict().items()}
    assert {target for name in names for target, _ in weight_targets(name)} == set(parameters)
    assert all(weight_targets(name) == [(name, None)] for name in names)
    for name, shape in CHECKPOINT_VISION_SHAPES.items():
        assert tuple(parameters[name]) == shape, name
    assert tuple(parameters["model.visual.backbone.layers.22.mlp.c_fc.weight"]) == (4096, 1024)
    # Text weights map as before.
    assert weight_targets("model.llm.embed.weight") == [("model.embed_tokens.weight", None)]
    assert weight_targets("model.llm.unembed.weight") == [("lm_head.weight", None)]


IMAGE_TOKEN = 60
MARKER = 59


def vision_model(**overrides):
    from tests.model.test_inkling2_training import tiny_model

    model = tiny_model(vision_config=VISION, image_token_id=IMAGE_TOKEN, **overrides)
    with torch.no_grad():
        for parameter in model.model.visual.parameters():
            parameter.normal_(std=0.3)
    return model.eval()


def image_batch(grids=GRIDS[:2], text=5):
    """One row: text, then per image its marker and one pad per token, then text."""
    generator = torch.Generator().manual_seed(2)
    ids = [torch.randint(0, MARKER, (text,), generator=generator)]
    for grid in grids:
        ids += [torch.tensor([MARKER]), torch.full((int(grid.prod()),), IMAGE_TOKEN)]
        ids.append(torch.randint(0, MARKER, (2,), generator=generator))
    ids = torch.cat(ids)[None]
    return ids, random_tiles(grids).flatten(1), grids


class _Captured(Exception):
    pass


def first_layer_input(model, text_model=None, detach=True, **inputs):
    """The first decoder layer's input; the forward stops there (CPU has no compiled FlexAttention backward)."""
    captured = {}

    def capture(_module, args):
        captured["partial"] = args[1].detach().clone() if detach else args[1]
        raise _Captured

    text_model = model.model if text_model is None else text_model
    handle = text_model.layers[0].register_forward_pre_hook(capture)
    try:
        with pytest.raises(_Captured):
            model(**inputs)
    finally:
        handle.remove()
    return captured["partial"]


def test_tower_outputs_replace_the_normalized_embeddings_at_image_pads():
    model = vision_model()
    ids, pixels, grids = image_batch()
    with torch.no_grad():
        hidden = first_layer_input(model, input_ids=ids, pixel_values=pixels, image_grid_thw=grids)
        features = model.model.visual(pixels, grids).to(hidden.dtype)
        text = model.model.embed_norm(model.model.embed_tokens(ids))
    pads = ids == IMAGE_TOKEN
    torch_assert_close(hidden[pads], features, rtol=0, atol=0)
    torch_assert_close(hidden[~pads], text[~pads], rtol=0, atol=0)
    # The token types place the images alike.
    with torch.no_grad():
        typed = first_layer_input(
            model, input_ids=ids, pixel_values=pixels, image_grid_thw=grids, mm_token_type_ids=pads.long()
        )
    assert torch.equal(typed, hidden)


def test_image_pad_count_must_match_the_tower():
    model = vision_model()
    ids, pixels, grids = image_batch()
    with pytest.raises(ValueError, match="image pad tokens"):
        with torch.no_grad():
            model(input_ids=ids[:, :-4], pixel_values=pixels, image_grid_thw=grids)


def test_text_only_batch_is_unchanged_by_the_tower():
    from tests.model.test_inkling2_training import tiny_model

    model = vision_model()
    text_model = tiny_model().eval()
    missing, unexpected = text_model.load_state_dict(model.state_dict(), strict=False)
    assert not missing and all(name.startswith("model.visual.") for name in unexpected)
    ids = torch.randint(0, MARKER, (2, 12), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        assert torch.equal(first_layer_input(model, input_ids=ids), first_layer_input(text_model, input_ids=ids))


def test_lora_leaves_the_tower_frozen():
    from arctic_platform.model.implementations.moe.vlm import get_vision_encoder
    from arctic_platform.model.patches.peft import apply_peft
    from tests.model.test_inkling2_training import LORA

    model = vision_model()
    assert get_vision_encoder(model) is model.model.visual
    model = apply_peft(model.train(), {**LORA, "target_modules": ["wq_du", "wv_dv", "q_proj", "v_proj"]})
    names = [name for name, _ in model.named_parameters()]
    assert any("lora_" in name for name in names)
    assert not any("lora_" in name and ".visual." in name for name in names)
    text_model = model.get_base_model().model
    visual = text_model.visual
    assert not any(parameter.requires_grad for parameter in visual.parameters())
    ids, pixels, grids = image_batch()
    with torch.enable_grad():
        hidden = first_layer_input(
            model, text_model, detach=False, input_ids=ids, pixel_values=pixels, image_grid_thw=grids
        )
        if hidden.requires_grad:
            hidden.sum().backward()
    assert all(parameter.grad is None for parameter in visual.parameters())


def test_text_only_batch_of_a_media_job_reaches_the_tower():
    """In a job that takes media, a text-only training batch still gives the tower (zero) gradients."""
    from arctic_platform.model.implementations.moe.vlm import set_media_job

    model = vision_model().train()
    ids = torch.randint(0, MARKER, (1, 8), generator=torch.Generator().manual_seed(4))
    baseline = first_layer_input(model, input_ids=ids)
    set_media_job(model, True)
    hidden = first_layer_input(model, input_ids=ids)
    assert torch.equal(hidden, baseline)
    with torch.enable_grad():
        first_layer_input(model, detach=False, input_ids=ids).sum().backward()
    grads = [parameter.grad for parameter in model.model.visual.parameters()]
    assert all(grad is not None and not grad.any() for grad in grads)


def test_attention_gives_sdpa_a_batch_dim(monkeypatch):
    """Every attention call passes (1, heads, tokens, dim), the layout the flash and memory-efficient kernels need,
    and gets what the 3-D call gives."""
    from arctic_platform.model.implementations.inkling2 import vision_inkling2

    sdpa = F.scaled_dot_product_attention
    shapes = []

    def spy(q, k, v, *args, **kwargs):
        shapes.append(tuple(t.shape for t in (q, k, v)))
        output = sdpa(q, k, v, *args, **kwargs)
        torch_assert_close(output[0], sdpa(q[0], k[0], v[0]), rtol=0, atol=0)
        return output

    monkeypatch.setattr(vision_inkling2.F, "scaled_dot_product_attention", spy)
    tower = random_tower()
    with torch.no_grad():
        tower(random_tiles(), GRIDS)
    heads, head_dim = VISION["num_attention_heads"], VISION["hidden_size"] // VISION["num_attention_heads"]
    # One call per layer and image, over the image's patches and its class token.
    lengths = [4 * int(grid.prod()) + 1 for grid in GRIDS]
    layers = range(VISION["num_hidden_layers"])
    assert shapes == [((1, heads, length, head_dim),) * 3 for _ in layers for length in lengths]


def no_tiles():
    side = VISION["adapter_merge_size"] * VISION["native_patch_size"]
    return torch.zeros(0, side * side * 3), torch.zeros(0, 3, dtype=torch.long)


def test_zero_tiles_are_a_text_only_batch():
    """An empty ``pixel_values`` (zero tiles, flat or not) is no images: the forward is the text-only one."""
    model = vision_model()
    ids = torch.randint(0, MARKER, (2, 12), generator=torch.Generator().manual_seed(5))
    pixels, grids = no_tiles()
    with torch.no_grad():
        text_only = first_layer_input(model, input_ids=ids)
        flat = first_layer_input(model, input_ids=ids, pixel_values=pixels, image_grid_thw=grids)
        tiles = first_layer_input(model, input_ids=ids, pixel_values=pixels.reshape(0, 8, 8, 3), image_grid_thw=None)
        assert torch.equal(flat, text_only) and torch.equal(tiles, text_only)
        typed = torch.zeros_like(ids)
        hidden = first_layer_input(
            model, input_ids=ids, pixel_values=pixels, image_grid_thw=grids, mm_token_type_ids=typed
        )
        assert torch.equal(hidden, text_only)


def test_zero_tiles_refuse_image_pads_and_grids():
    model = vision_model()
    ids, _, grids = image_batch()
    pixels, _ = no_tiles()
    with torch.no_grad():
        with pytest.raises(ValueError, match="image pad tokens for 0 image tokens"):
            model(input_ids=ids, pixel_values=pixels, image_grid_thw=None)
        with pytest.raises(ValueError, match="no pixel_values for image_grid_thw"):
            model(input_ids=ids, pixel_values=pixels, image_grid_thw=grids)


def test_zero_tiles_in_a_media_job_take_the_dummy_forward():
    """In a job that takes media, zero tiles give the tower its zero gradients, as a batch without pixel_values."""
    from arctic_platform.model.implementations.moe.vlm import set_media_job

    model = vision_model().train()
    set_media_job(model, True)
    ids = torch.randint(0, MARKER, (1, 8), generator=torch.Generator().manual_seed(6))
    pixels, grids = no_tiles()
    baseline = first_layer_input(model, input_ids=ids)
    with torch.enable_grad():
        hidden = first_layer_input(model, detach=False, input_ids=ids, pixel_values=pixels, image_grid_thw=grids)
        assert torch.equal(hidden.detach(), baseline)
        hidden.sum().backward()
    grads = [parameter.grad for parameter in model.model.visual.parameters()]
    assert all(grad is not None and not grad.any() for grad in grads)
