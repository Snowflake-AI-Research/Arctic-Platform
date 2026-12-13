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
"""The generation tower's training step: noise levels, noising, the two-tower forward and the flow-matching loss.

CPU only, on the tiny random checkpoint in the published Cosmos3 Omni layout (``cosmos3_checkpoint``). The noising
and the loss are checked against a separate, direct statement of the rectified-flow recipe; the forward against a
dense single-matrix statement of both towers and against the reasoner's own Hugging Face forward.
"""

from __future__ import annotations

import math
import sys

import pytest
import torch

from arctic_platform.common.registry import DRIVER_LOSS_FNS
from arctic_platform.common.registry import LOSS_FNS
from arctic_platform.common.registry import PUBLIC_LOSS_FNS
from arctic_platform.generation import FlowMatchingConfig
from arctic_platform.generation import GenerationForwardConfig
from arctic_platform.generation import flow_matching_step
from arctic_platform.generation import generation_forward
from arctic_platform.generation import generation_parameters
from arctic_platform.generation import train_noise_level
from arctic_platform.generation import train_shift
from arctic_platform.generation.flow import generation_text_suffix
from arctic_platform.generation.forward import patchify
from arctic_platform.generation.forward import timestep_embedding
from arctic_platform.generation.forward import unpatchify
from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import execute_subprocess_async
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal
from tests.model import cosmos3_checkpoint as ckpt

LOADER = "cosmos3_generator"
C = ckpt.LATENT_CHANNEL
LORA = {
    "peft_type": "LORA",
    "r": 2,
    "lora_alpha": 4,
    "target_modules": ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"],
}


@pytest.fixture(autouse=True)
def _seeded():
    # The items and noise use their own generators; this covers the global draws (a malformed item's latents).
    set_seed(0)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return ckpt.write_cosmos3_checkpoint(tmp_path_factory.mktemp("cosmos3") / "nano")


def _build(path, dtype="float32", **kwargs):
    spec = ModelSpec(model_path_or_name=str(path), dtype=dtype, attn_implementation="sdpa", loader=LOADER, **kwargs)
    return build_model(spec, parallel_groups={"sp_group": None}).model


@pytest.fixture(scope="module")
def generator(checkpoint):
    return _build(checkpoint)


def _item(seed: int, *, frames: int, cond: int, height: int = 4, width: int = 4, text: int = 5) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(3, 80, (text,), generator=g),
        "latents": torch.randn(C, frames, height, width, generator=g),
        "num_cond_frames": cond,
        "resolution": "256",
    }


def _noise(items, seed: int = 100) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(item["latents"].shape, generator=g) for item in items]


def _video_batch() -> list[dict]:
    """Text-to-video, image-to-video and video-to-video items packed with text-to-image items."""
    return [
        _item(1, frames=3, cond=0, text=6),  # text-to-video
        _item(2, frames=1, cond=0, text=4),  # text-to-image
        _item(3, frames=3, cond=1, height=5, width=6, text=7),  # image-to-video, padded to the patch grid
        _item(4, frames=4, cond=2, text=3),  # video-to-video
        _item(5, frames=1, cond=0, height=6, width=4, text=5),  # text-to-image
    ]


SIGMAS = torch.tensor([0.83, 0.41, 0.97, 0.66, 0.12])


# ---- training noise levels ---------------------------------------------------------------------------------------


def test_the_shift_follows_the_resolution():
    for modality in ("image", "video"):
        assert [train_shift(modality, r) for r in ("256", "480", "720")] == [3, 5, 10]


@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize("resolution", ["256", "480", "720"])
def test_noise_levels_are_the_shifted_draws_of_the_modality(modality, resolution):
    timesteps, sigmas = train_noise_level(64, modality=modality, resolution=resolution, generator=_gen(7))
    g = _gen(7)
    if modality == "image":
        t = torch.sigmoid(torch.randn((64,), generator=g))
    else:
        u = torch.rand((64,), generator=g)
        t = 1.0 - u - 1.29 * (torch.cos(torch.pi / 2.0 * u) ** 2 - 1 + u)
    s = float(train_shift(modality, resolution))
    expected = s * t / (1 + (s - 1) * t)
    assert sigmas.dtype == timesteps.dtype == torch.float32
    assert sigmas.shape == timesteps.shape == (64,)
    torch_assert_equal(sigmas, expected)
    torch_assert_equal(timesteps, sigmas * 1000)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _shift(t: float, s: float) -> float:
    return s * t / (1 + (s - 1) * t)


@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize("resolution", ["256", "480"])
def test_noise_level_quantiles_follow_the_distribution(modality, resolution):
    n = 200_000
    _, sigmas = train_noise_level(n, modality=modality, resolution=resolution, generator=_gen(11))
    s = float(train_shift(modality, resolution))
    normal = torch.distributions.Normal(0.0, 1.0)
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        if modality == "image":
            t = float(torch.sigmoid(normal.icdf(torch.tensor(q))))
        else:
            # The waver map is decreasing in u, so its q-quantile is the map at u = 1 - q.
            u = 1.0 - q
            t = 1.0 - u - 1.29 * (math.cos(math.pi / 2 * u) ** 2 - 1 + u)
        # The empirical CDF at the analytic q-quantile is q (its sampling error is ~5e-4 at this n).
        assert float((sigmas <= _shift(t, s)).float().mean()) == pytest.approx(q, abs=3e-3), q
    assert float(sigmas.min()) >= 0.0 and float(sigmas.max()) <= 1.0


def test_noise_levels_are_repeatable_from_the_generator():
    first = train_noise_level(8, modality="video", resolution="480", generator=_gen(3))
    second = train_noise_level(8, modality="video", resolution="480", generator=_gen(3))
    torch_assert_equal(first[0], second[0])
    torch_assert_equal(first[1], second[1])


@pytest.mark.parametrize("modality,resolution", [("audio", "256"), ("image", "512"), ("video", 256)])
def test_an_unknown_schedule_is_refused(modality, resolution):
    with pytest.raises(ValueError):
        train_noise_level(2, modality=modality, resolution=resolution, generator=_gen(0))
    with pytest.raises(ValueError):
        train_shift(modality, resolution)


# ---- the recipe's noising and loss, stated directly ------------------------------------------------------------


def _reference_terms(items, noise, sigmas, velocity, dtype):
    """x_t, target and per-item loss as the rectified-flow recipe states them, item by item."""
    x_t, target, per_item = [], [], []
    for item, eps, sigma, pred in zip(items, noise, sigmas, velocity):
        x0 = item["latents"].float()
        frames = x0.shape[1]
        cond = (torch.arange(frames) < item["num_cond_frames"]).float().view(frames, 1, 1)  # [T,1,1]
        sigma_t = sigma.view(1, 1, 1) * (1.0 - cond)
        x_t.append((eps * sigma_t + x0 * (1 - sigma_t)).to(dtype))
        target.append(eps - x0)
        error = (pred - (eps - x0)) ** 2 * (1.0 - cond)
        per_item.append(error.sum() / error.numel())
    per_item = torch.stack(per_item)
    return x_t, target, per_item, per_item.mean()


def test_flow_terms_follow_the_recipe(generator):
    items = _video_batch()
    noise = _noise(items)
    out = flow_matching_step(generator, items, sigmas=SIGMAS, noise=noise)
    x_t, target, per_item, loss = _reference_terms(items, noise, SIGMAS, out["velocity"], torch.float32)
    for i, item in enumerate(items):
        cond = item["num_cond_frames"]
        frames = item["latents"].shape[1]
        torch_assert_equal(out["velocity_mask"][i], torch.arange(frames) >= cond)
        assert out["velocity_mask"][i].dtype == torch.bool
        torch_assert_equal(out["x_t"][i][:, :cond], item["latents"][:, :cond])
        # fp32 noising: one rounding of eps * sigma + x0 * (1 - sigma), computed in a different association.
        torch_assert_close(out["x_t"][i], x_t[i], rtol=0, atol=1e-6)
        torch_assert_close(out["target"][i], target[i], rtol=0, atol=0)
        assert out["velocity"][i].shape == item["latents"].shape
        assert torch.count_nonzero(out["velocity"][i][:, :cond]) == 0
        assert torch.count_nonzero(out["velocity"][i][:, cond:]) > 0
    # fp32: the step and the reference sum the same terms in a different order (reduction-order noise only).
    torch_assert_close(out["per_item_loss"], per_item, rtol=0, atol=1e-6)
    torch_assert_close(out["loss"], loss, rtol=0, atol=1e-6)
    assert out["loss"].ndim == 0


def test_the_loss_counts_every_element_in_the_denominator(generator):
    items = [_item(3, frames=3, cond=1)]
    noise = _noise(items)
    out = flow_matching_step(generator, items, sigmas=SIGMAS[:1], noise=noise)
    error = (out["velocity"][0] - out["target"][0]) ** 2
    # fp32: the step and the reference sum the same terms in a different order (reduction-order noise only).
    torch_assert_close(out["per_item_loss"][0], error[:, 1:].sum() / error.numel(), rtol=0, atol=1e-6)
    active = flow_matching_step(generator, items, sigmas=SIGMAS[:1], noise=noise, config={"normalize_by_active": True})
    torch_assert_close(active["per_item_loss"][0], error[:, 1:].sum() / error[:, 1:].numel(), rtol=0, atol=1e-6)


def test_the_loss_scales_apply(generator):
    items = [_item(1, frames=3, cond=0), _item(2, frames=1, cond=0)]
    noise = _noise(items)
    base = flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=noise)
    scaled = flow_matching_step(
        generator, items, sigmas=SIGMAS[:2], noise=noise, config={"loss_scale": 2.0, "image_loss_scale": 0.5}
    )
    per_item = base["per_item_loss"]
    # Each item takes one scale: the image scale for an image, the loss scale otherwise; then the mean.
    # fp32: the scaled mean is computed in a different order from the same per-item losses.
    torch_assert_close(scaled["loss"], (2.0 * per_item[0] + 0.5 * per_item[1]) / 2, rtol=0, atol=1e-6)
    torch_assert_equal(scaled["per_item_loss"], per_item)


def test_the_loss_scale_alone_scales_every_item_of_a_mixed_batch(generator):
    items = [_item(1, frames=3, cond=0), _item(2, frames=1, cond=0), _item(3, frames=3, cond=1)]
    noise = _noise(items)
    base = flow_matching_step(generator, items, sigmas=SIGMAS[:3], noise=noise)
    scaled = flow_matching_step(generator, items, sigmas=SIGMAS[:3], noise=noise, config={"loss_scale": 2.0})
    per_item = base["per_item_loss"]
    # The image keeps image_loss_scale (1.0); the videos take loss_scale; the scales never multiply.
    # fp32: the scaled mean is computed in a different order from the same per-item losses.
    torch_assert_close(
        scaled["loss"], (2.0 * per_item[0] + 1.0 * per_item[1] + 2.0 * per_item[2]) / 3, rtol=0, atol=1e-6
    )
    unset = flow_matching_step(
        generator, items, sigmas=SIGMAS[:3], noise=noise, config={"loss_scale": 2.0, "image_loss_scale": None}
    )
    torch_assert_close(unset["loss"], 2.0 * per_item.mean(), rtol=0, atol=1e-6)


def test_the_item_image_flag_picks_the_scale(generator):
    items = [_item(1, frames=1, cond=0), _item(2, frames=1, cond=0)]
    items[0]["is_image"] = False  # a one-latent-frame video
    noise = _noise(items)
    config = {"loss_scale": 2.0, "image_loss_scale": 0.5}
    out = flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=noise, config=config)
    per_item = out["per_item_loss"]
    # fp32: the scaled mean is computed in a different order from the same per-item losses.
    torch_assert_close(out["loss"], (2.0 * per_item[0] + 0.5 * per_item[1]) / 2, rtol=0, atol=1e-6)
    items[0]["is_image"] = "no"
    with pytest.raises(ValueError):
        flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=noise, config=config)


def test_the_loss_is_differentiable_into_the_generation_tower(checkpoint):
    model = _build(checkpoint)
    items = _video_batch()
    out = flow_matching_step(model, items, sigmas=SIGMAS, noise=_noise(items))
    out["loss"].backward()
    tower = generation_parameters(model)
    for name, parameter in tower.items():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    # The caption tokens feed the generation queries through the reasoner's keys and values.
    assert model.model.language_model.layers[0].self_attn.k_proj.weight.grad.abs().sum() > 0


def test_a_bfloat16_model_takes_bfloat16_inputs_and_a_float32_target(checkpoint):
    model = _build(checkpoint, dtype="bfloat16")
    items = _video_batch()
    noise = _noise(items)
    out = flow_matching_step(model, items, sigmas=SIGMAS, noise=noise)
    x_t, target, per_item, loss = _reference_terms(items, noise, SIGMAS, out["velocity"], torch.bfloat16)
    for i in range(len(items)):
        assert out["x_t"][i].dtype == out["velocity"][i].dtype == torch.bfloat16
        assert out["target"][i].dtype == torch.float32
        torch_assert_equal(out["x_t"][i], x_t[i])
    assert out["loss"].dtype == torch.float32
    # The loss is fp32 over bf16 velocities on both sides; only the fp32 reduction order differs.
    torch_assert_close(out["per_item_loss"], per_item, rtol=0, atol=1e-5)
    torch_assert_close(out["loss"], loss, rtol=0, atol=1e-5)


# ---- each caption is packed as NVIDIA's packer packs it ----------------------------------------------------------

# The tiny checkpoint's ids for <|im_end|> (the text config's eos_token_id) and <|vision_start|>.
SUFFIX = [ckpt.TEXT_CONFIG["eos_token_id"], ckpt.VISION_START_TOKEN_ID]


def _kinds_batch() -> list[dict]:
    """A video-first pack of each item kind: text-to-video, image-to-video, video-to-video, text-to-image."""
    return [
        _item(31, frames=3, cond=0, text=6),  # text-to-video
        _item(32, frames=3, cond=1, height=5, width=6, text=4),  # image-to-video
        _item(33, frames=4, cond=2, text=7),  # video-to-video
        _item(34, frames=1, cond=0, text=3),  # text-to-image
    ]


class _Recorder:
    """Records the ids the reasoner's embedding looks up and the rotary positions of one forward."""

    def __init__(self, model):
        lm = model.model.language_model
        self.ids, self.positions = [], []
        self._hooks = [
            lm.embed_tokens.register_forward_hook(lambda m, args, out: self.ids.append(args[0].detach().clone())),
            lm.rotary_emb.register_forward_hook(lambda m, args, out: self.positions.append(args[1].detach().clone())),
        ]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for hook in self._hooks:
            hook.remove()


def _text_spans(ids: torch.Tensor, items, extra: int) -> list[torch.Tensor]:
    lengths = [item["input_ids"].numel() + extra for item in items]
    if sum(lengths) != ids.numel():
        raise AssertionError(f"the embedding looked up {ids.numel()} ids, the spans need {sum(lengths)}")
    return list(torch.split(ids, lengths))


def _assert_packed_as_nvidia(ids: torch.Tensor, items, suffix) -> None:
    """Each item's text span is its caption then ``suffix`` (<|im_end|> <|vision_start|>)."""
    for item, span in zip(items, _text_spans(ids, items, len(suffix))):
        expected = torch.cat([item["input_ids"], torch.tensor(suffix, dtype=item["input_ids"].dtype)])
        if not torch.equal(span.to(expected.dtype), expected):
            raise AssertionError(f"text span {span.tolist()} is not caption + {list(suffix)}: {expected.tolist()}")


class _ConfigHolder(torch.nn.Module):
    """A stand-in generator whose config is a plain namespace, to state configs the strict HF config would refuse."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.generation_tower_config = object()


def test_the_suffix_ids_come_from_the_model_config(generator):
    assert generation_text_suffix(generator) == tuple(SUFFIX)
    config = generator.config
    text_config = config.get_text_config()
    eos, start = text_config.eos_token_id, config.vision_start_token_id
    try:
        text_config.eos_token_id, config.vision_start_token_id = 151645, 151652  # Cosmos3-Nano's
        assert generation_text_suffix(generator) == (151645, 151652)
        text_config.eos_token_id = [151645]
        assert generation_text_suffix(generator) == (151645, 151652)
    finally:
        text_config.eos_token_id, config.vision_start_token_id = eos, start


def test_the_nano_config_names_im_end_and_vision_start(checkpoint):
    """The published Nano ids: eos_token_id 151645 (<|im_end|>) and vision_start_token_id 151652."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(checkpoint))
    config.get_text_config().eos_token_id = 151645
    config.vision_start_token_id = 151652

    assert generation_text_suffix(_ConfigHolder(config)) == (151645, 151652)


@pytest.mark.parametrize(
    "root, text",
    [
        ({}, {"eos_token_id": 2}),  # no vision_start_token_id
        ({"vision_start_token_id": None}, {"eos_token_id": 2}),
        ({"vision_start_token_id": 92}, {}),  # no eos_token_id
        ({"vision_start_token_id": 92}, {"eos_token_id": [2, 3]}),  # not one id
        ({"vision_start_token_id": True}, {"eos_token_id": 2}),
    ],
)
def test_a_config_without_the_suffix_ids_is_refused(root, text):
    from types import SimpleNamespace

    text_config = SimpleNamespace(**text)
    config = SimpleNamespace(**root, get_text_config=lambda: text_config)
    with pytest.raises(ValueError, match="token_id"):
        generation_text_suffix(_ConfigHolder(config))


def test_the_step_refuses_a_config_without_one_eos_id(generator):
    text_config = generator.config.get_text_config()
    eos = text_config.eos_token_id
    items = _gen_used_items()
    try:
        text_config.eos_token_id = [2, 3]
        with pytest.raises(ValueError, match="eos_token_id"):
            flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=_noise(items))
    finally:
        text_config.eos_token_id = eos


def test_each_text_span_is_the_caption_then_im_end_and_vision_start(generator):
    items = _kinds_batch()
    captions = [item["input_ids"].clone() for item in items]
    with torch.no_grad(), _Recorder(generator) as record:
        flow_matching_step(generator, items, sigmas=SIGMAS[:4], noise=_noise(items))
    assert len(record.ids) == 1
    _assert_packed_as_nvidia(record.ids[0], items, SUFFIX)
    for item, caption in zip(items, captions):
        assert torch.equal(item["input_ids"], caption)  # the caller's items are left as they were


def test_a_pack_without_the_suffix_fails_the_span_check(generator):
    items = _kinds_batch()
    with torch.no_grad(), _Recorder(generator) as record:
        generation_forward(generator, items, [i["latents"] for i in items], SIGMAS[:4])  # caption ids only
    with pytest.raises(AssertionError):
        _assert_packed_as_nvidia(record.ids[0], items, SUFFIX)
    # Ids of the right count but the wrong tokens fail too.
    wrong = [{**item, "input_ids": torch.cat([item["input_ids"], torch.tensor([5, 6])])} for item in items]
    with torch.no_grad(), _Recorder(generator) as record:
        generation_forward(generator, wrong, [i["latents"] for i in items], SIGMAS[:4])
    with pytest.raises(AssertionError):
        _assert_packed_as_nvidia(record.ids[0], items, SUFFIX)


def test_the_vision_positions_start_after_the_suffix(generator):
    items = _kinds_batch()
    with torch.no_grad(), _Recorder(generator) as record:
        flow_matching_step(generator, items, sigmas=SIGMAS[:4], noise=_noise(items))
    positions = record.positions[0][:, 0]  # [3, L]
    start = 0
    for item in items:
        span = item["input_ids"].numel() + 2
        _, frames, height, width = item["latents"].shape
        m = frames * -(-height // 2) * -(-width // 2)
        text = positions[:, start : start + span]
        torch_assert_equal(text, torch.arange(span, dtype=text.dtype).expand(3, -1))
        vision = positions[:, start + span : start + span + m]
        assert float(vision[0, 0]) == span + 15000
        start += span + m
    assert start == positions.shape[1]


def test_the_step_runs_the_forward_on_the_suffixed_spans(generator):
    items = _kinds_batch()
    noise = _noise(items)
    with torch.no_grad():
        out = flow_matching_step(generator, items, sigmas=SIGMAS[:4], noise=noise)
        suffixed = [{**item, "input_ids": torch.cat([item["input_ids"], torch.tensor(SUFFIX)])} for item in items]
        expected = generation_forward(generator, suffixed, out["x_t"], SIGMAS[:4]).velocity
        caption_only = generation_forward(generator, items, out["x_t"], SIGMAS[:4]).velocity
    for actual, e, c in zip(out["velocity"], expected, caption_only):
        torch_assert_equal(actual, e)
        assert not torch.equal(actual, c)


# ---- the forward ---------------------------------------------------------------------------------------------------


def test_patchify_round_trips_and_orders_patches_row_column_channel():
    latent = torch.randn(C, 2, 5, 6)
    tokens = patchify(latent, 2)
    assert tokens.shape == (2 * 3 * 3, 4 * C)
    torch_assert_equal(unpatchify(tokens, channels=C, frames=2, height=5, width=6, p=2), latent)
    # token (frame 1, row 0, column 2) entry (p_row 1, p_col 0, channel 3)
    assert tokens[1 * 9 + 0 * 3 + 2, (1 * 2 + 0) * C + 3] == latent[3, 1, 1, 4]


def test_the_timestep_embedding_is_cos_then_sin():
    t = torch.tensor([0.0, 0.25, 1.0])
    embedding = timestep_embedding(t, 6)
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(3) / 3)
    # fp32 cos/sin of the same angles, the frequencies computed by a different expression.
    torch_assert_close(
        embedding,
        torch.cat([torch.cos(t[:, None] * frequencies), torch.sin(t[:, None] * frequencies)], 1),
        rtol=0,
        atol=1e-6,
    )


def test_the_reasoner_tokens_compute_as_the_reasoner_alone(generator):
    items = _video_batch()
    out = generation_forward(generator, items, [i["latents"] for i in items], SIGMAS)
    with torch.no_grad():
        for item, hidden in zip(items, out.reasoner_hidden):
            expected = generator.model.language_model(input_ids=item["input_ids"][None]).last_hidden_state[0]
            # fp32: the packed two-tower attention and the reasoner's own sdpa reduce in a different order.
            torch_assert_close(hidden, expected, rtol=0, atol=1e-5)


def test_packing_does_not_mix_samples(generator):
    items = _video_batch()
    latents = [i["latents"] for i in items]
    with torch.no_grad():
        packed = generation_forward(generator, items, latents, SIGMAS).velocity
        for i, item in enumerate(items):
            alone = generation_forward(generator, [item], [latents[i]], SIGMAS[i : i + 1]).velocity[0]
            # fp32: packing changes only the matmul and softmax reduction shapes, not the math.
            torch_assert_close(packed[i], alone, rtol=0, atol=1e-5)


def _rms(x, weight, eps):
    return weight * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos[:, None] + rotated * sin[:, None]


def _dense_reference(model, items, latents, sigmas):
    """Both towers over one sample at a time, with one dense masked softmax per layer."""
    lm = model.model.language_model
    eps = lm.config.rms_norm_eps
    heads, head_dim = ckpt.NUM_HEADS, ckpt.HEAD_DIM
    velocities = []
    for item, latent, sigma in zip(items, latents, sigmas):
        n = item["input_ids"].numel()
        _, frames, height, width = latent.shape
        rows, columns = -(-height // 2), -(-width // 2)
        m = frames * rows * columns
        cond = item["num_cond_frames"]
        und = lm.embed_tokens(item["input_ids"])
        gen = model.vae2llm(patchify(latent, 2))
        noisy = torch.arange(frames).repeat_interleave(rows * columns) >= cond
        half = ckpt.TIME_FREQUENCY_DIM // 2
        angle = float(sigma) * 1000 * 0.001 * torch.exp(-math.log(10000.0) * torch.arange(half) / half)
        gen = gen + noisy[:, None] * model.time_embedder.mlp(torch.cat([torch.cos(angle), torch.sin(angle)]))[None]
        t = torch.arange(frames).repeat_interleave(rows * columns) + n + 15000
        hh = torch.arange(rows).repeat_interleave(columns).repeat(frames)
        ww = torch.arange(columns).repeat(frames * rows)
        positions = torch.cat([torch.arange(n).expand(3, n), torch.stack([t, hh, ww])], 1).float()
        cos, sin = lm.rotary_emb(und, positions[:, None])
        cos, sin = cos[0], sin[0]
        # mask[q, k]: reasoner q reads reasoner k <= q; generation q reads every token.
        mask = torch.zeros(n + m, n + m, dtype=torch.bool)
        mask[:n, :n] = torch.tril(torch.ones(n, n, dtype=torch.bool))
        mask[n:, :] = True
        for layer in lm.layers:
            a = layer.self_attn
            xu = _rms(und, layer.input_layernorm.weight, eps)
            xg = _rms(gen, layer.input_layernorm_moe_gen.weight, eps)
            q = torch.cat([a.q_proj(xu), a.q_proj_moe_gen(xg)]).view(-1, heads, head_dim)
            k_und = a.k_proj(xu).view(n, -1, head_dim)
            k = torch.cat([k_und, a.k_proj_moe_gen(xg).view(m, -1, head_dim)])
            v = torch.cat([a.v_proj(xu), a.v_proj_moe_gen(xg)]).view(n + m, -1, head_dim)
            q = torch.cat([_rms(q[:n], a.q_norm.weight, eps), _rms(q[n:], a.q_norm_moe_gen.weight, eps)])
            k = torch.cat([_rms(k_und, a.k_norm.weight, eps), _rms(k[n:], a.k_norm_moe_gen.weight, eps)])
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            rep = heads // k.shape[1]
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(head_dim)
            weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
            out = torch.einsum("hqk,khd->qhd", weights, v).reshape(n + m, heads * head_dim)
            und = und + a.o_proj(out[:n])
            gen = gen + a.o_proj_moe_gen(out[n:])
            und = und + layer.mlp(_rms(und, layer.post_attention_layernorm.weight, eps))
            gen = gen + layer.mlp_moe_gen(_rms(gen, layer.post_attention_layernorm_moe_gen.weight, eps))
        gen = _rms(gen, lm.norm_moe_gen.weight, eps)
        prediction = model.llm2vae(gen[noisy])
        velocity = torch.zeros(C, frames, height, width)
        if cond < frames:
            velocity[:, cond:] = unpatchify(
                prediction, channels=C, frames=frames - cond, height=height, width=width, p=2
            )
        velocities.append(velocity)
    return velocities


def test_the_velocity_equals_a_dense_statement_of_both_towers(generator):
    items = _video_batch()
    latents = [i["latents"] for i in items]
    with torch.no_grad():
        actual = generation_forward(generator, items, latents, SIGMAS).velocity
        expected = _dense_reference(generator, items, latents, SIGMAS)
    for a, e in zip(actual, expected):
        # fp32 through every layer of both towers: the forward and the dense reference accumulate reduction-order
        # noise per layer; a wrong mask or projection moves the velocity by orders of magnitude more.
        torch_assert_close(a, e, rtol=0, atol=1e-4)


# ---- the generation weights drive the generation path ------------------------------------------------------------


def _gen_used_items():
    return [_item(21, frames=1, cond=0), _item(22, frames=3, cond=1)]  # text-to-image, image-to-video


FAMILIES = [
    "self_attn.q_proj_moe_gen",
    "self_attn.k_proj_moe_gen",
    "self_attn.v_proj_moe_gen",
    "self_attn.o_proj_moe_gen",
    "self_attn.q_norm_moe_gen",
    "self_attn.k_norm_moe_gen",
    "input_layernorm_moe_gen",
    "post_attention_layernorm_moe_gen",
    "mlp_moe_gen",
    "norm_moe_gen",
    "vae2llm",
    "llm2vae",
    "time_embedder",
]


def _family_parameters(model, family):
    return [
        p for name, p in generation_parameters(model).items() if f"{family}." in f"{name}" or name.startswith(family)
    ]


def test_the_velocity_is_repeatable_bit_for_bit(generator):
    items = _gen_used_items()
    noise = _noise(items)
    first = flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=noise)
    second = flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=noise)
    for a, b in zip(first["velocity"], second["velocity"]):
        torch_assert_equal(a, b)
    torch_assert_equal(first["loss"], second["loss"])


@pytest.mark.parametrize("family", FAMILIES)
def test_every_generation_weight_family_moves_the_velocity(checkpoint, family):
    model = _build(checkpoint)
    items = _gen_used_items()
    noise = _noise(items)
    text = torch.tensor([[3, 17, 42, 8, 64, 5, 29]])
    with torch.no_grad():
        logits = model(input_ids=text).logits
        before = flow_matching_step(model, items, sigmas=SIGMAS[:2], noise=noise)["velocity"]
        parameters = _family_parameters(model, family)
        assert parameters, family
        for parameter in parameters:
            parameter.mul_(1.5).add_(0.01)
        after = flow_matching_step(model, items, sigmas=SIGMAS[:2], noise=noise)["velocity"]
        torch_assert_equal(model(input_ids=text).logits, logits)
    for b, a in zip(before, after):
        assert not torch.equal(b, a), family


def test_the_step_leaves_the_reasoner_logits_unchanged(checkpoint):
    model = _build(checkpoint)
    text = torch.tensor([[3, 17, 42, 8, 64, 5, 29]])
    items = _gen_used_items()
    with torch.no_grad():
        logits = model(input_ids=text).logits
    flow_matching_step(model, items, sigmas=SIGMAS[:2], noise=_noise(items))["loss"].backward()
    with torch.no_grad():
        torch_assert_equal(model(input_ids=text).logits, logits)


def test_a_lora_wrapped_generator_trains_its_adapters(checkpoint):
    model = _build(checkpoint, patches={"peft": LORA})
    items = _gen_used_items()
    out = flow_matching_step(model, items, sigmas=SIGMAS[:2], noise=_noise(items))
    out["loss"].backward()
    lora = [(n, p) for n, p in model.named_parameters() if ".lora_A." in n or ".lora_B." in n]
    assert lora
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in lora)


# ---- the registered loss -----------------------------------------------------------------------------------------


def test_the_loss_is_registered_for_a_driver_and_is_not_public():
    import arctic_platform.rl.processors  # noqa: F401  (registers every loss)

    assert "flow_matching" in LOSS_FNS
    assert "flow_matching" in DRIVER_LOSS_FNS
    assert "flow_matching" not in PUBLIC_LOSS_FNS


class _CountingForward:
    """Counts the model forwards of a module (a hook), to check a refusal comes before any."""

    def __init__(self, model):
        self.calls = 0
        self._hook = model.register_forward_hook(lambda *args: setattr(self, "calls", self.calls + 1))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._hook.remove()


@pytest.mark.parametrize("pack", [True, False])
def test_a_pipeline_request_for_the_loss_is_refused_before_the_model_forward(generator, pack):
    from arctic_platform.generation.flow import PIPELINE_REFUSAL
    from arctic_platform.rl.processors import run_pipeline

    batch = {"input_ids": torch.tensor([[3, 17, 42, 8], [5, 29, 11, 0]]), "attention_mask": torch.ones(2, 4).long()}
    batch["attention_mask"][1, 3] = 0
    with _CountingForward(generator) as forwards, pytest.raises(ValueError) as refused:
        run_pipeline(
            generator,
            (),
            batch,
            {"pad_token_id": 0},
            {"loss_fn": "flow_matching", "post": [], "config": {}},
            "cpu",
            pack=pack,
        )
    assert str(refused.value) == PIPELINE_REFUSAL
    assert "needs a driver that runs flow_matching_step" in PIPELINE_REFUSAL
    assert forwards.calls == 0


def test_the_coordinator_refuses_a_request_for_the_loss():
    from arctic_platform.generation.flow import PIPELINE_REFUSAL
    from arctic_platform.rl.processors import prepare_request_loss

    request = {"input_ids": torch.ones(1, 3).long(), "processing": {"loss_fn": "flow_matching", "config": {}}}
    with pytest.raises(ValueError, match="needs a driver that runs flow_matching_step") as refused:
        prepare_request_loss(request)
    assert str(refused.value) == PIPELINE_REFUSAL


def test_the_loss_without_a_velocity_names_the_driver_it_needs():
    import arctic_platform.rl.processors  # noqa: F401

    with pytest.raises(
        ValueError, match="requires model_outputs\\['velocity'\\]: .* needs a driver that runs flow_matching"
    ):
        LOSS_FNS["flow_matching"]({"logits": torch.zeros(1, 2, 3)}, {}, {}, {}, "cpu")


def test_the_registered_loss_reduces_like_the_step(generator):
    import arctic_platform.rl.processors  # noqa: F401

    items = _video_batch()
    out = flow_matching_step(generator, items, sigmas=SIGMAS, noise=_noise(items))
    loss, metrics = LOSS_FNS["flow_matching"](
        {"velocity": out["velocity"]}, {"target": out["target"], "velocity_mask": out["velocity_mask"]}, {}, {}, "cpu"
    )
    torch_assert_equal(loss, out["loss"])
    assert metrics["flow_matching_loss"] == pytest.approx(float(out["loss"].detach()))
    with pytest.raises(ValueError):
        LOSS_FNS["flow_matching"]({}, {"target": out["target"], "velocity_mask": out["velocity_mask"]}, {}, {}, "cpu")
    with pytest.raises(ValueError):
        LOSS_FNS["flow_matching"](
            {"velocity": out["velocity"]},
            {"target": out["target"], "velocity_mask": out["velocity_mask"]},
            {},
            {"shift": 3},
            "cpu",
        )


# ---- refusals ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "edit",
    [
        lambda item: item.update(num_cond_frames=3),  # no noisy frame left
        lambda item: item.update(num_cond_frames=-1),
        lambda item: item.update(latents=torch.randn(C, 3, 4)),
        lambda item: item.update(input_ids=torch.tensor([], dtype=torch.long)),
        lambda item: item.update(fps=0),
        lambda item: item.update(fps=-24.0),
        lambda item: item.update(fps=float("nan")),
        lambda item: item.update(fps=True),
        lambda item: item.update(fps="24"),
    ],
)
def test_a_malformed_item_is_refused(generator, edit):
    item = _item(1, frames=3, cond=0)
    noise = _noise([item])
    edit(item)
    with pytest.raises(ValueError):
        flow_matching_step(generator, [item], sigmas=SIGMAS[:1], noise=noise)


def test_an_item_needs_no_resolution(generator):
    """The step takes the caller's noise levels, so an item's resolution (which picks the schedule) is not read."""
    item = _item(1, frames=3, cond=0)
    noise = _noise([item])
    with_resolution = flow_matching_step(generator, [item], sigmas=SIGMAS[:1], noise=noise)
    item.pop("resolution")
    without = flow_matching_step(generator, [item], sigmas=SIGMAS[:1], noise=noise)
    torch_assert_equal(without["loss"], with_resolution["loss"])


@pytest.mark.parametrize("fps", [24, 12.5])
def test_a_positive_fps_is_accepted(generator, fps):
    item = _item(1, frames=3, cond=0)
    item["fps"] = fps
    out = flow_matching_step(generator, [item], sigmas=SIGMAS[:1], noise=_noise([item]))
    assert torch.isfinite(out["loss"])


def test_mismatched_sigmas_or_noise_are_refused(generator):
    items = _gen_used_items()
    with pytest.raises(ValueError):
        flow_matching_step(generator, items, sigmas=SIGMAS[:1], noise=_noise(items))
    with pytest.raises(ValueError):
        flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=_noise(items)[::-1])
    with pytest.raises(ValueError):
        flow_matching_step(generator, items, sigmas=torch.tensor([0.5, 1.5]), noise=_noise(items))
    with pytest.raises(ValueError):
        flow_matching_step(generator, items, sigmas=SIGMAS[:2], noise=_noise(items), config={"shift": 3})


def test_a_model_without_a_generation_tower_is_refused(checkpoint):
    from transformers import AutoModelForImageTextToText

    reasoner = AutoModelForImageTextToText.from_pretrained(str(checkpoint), dtype=torch.float32)
    items = _gen_used_items()
    with pytest.raises(ValueError, match="generation tower"):
        flow_matching_step(reasoner, items, sigmas=SIGMAS[:2], noise=_noise(items))


def test_flow_matching_config_defaults_are_the_sft_recipe(generator):
    config = FlowMatchingConfig()
    assert (config.loss_scale, config.image_loss_scale, config.normalize_by_active) == (1.0, 1.0, False)
    # The forward's checkpoint numbers default to the checkpoint's: Cosmos3-Nano's for the tiny checkpoint.
    assert config.forward.timestep_scale is None and config.forward.temporal_modality_margin is None
    forward = config.forward.resolve(generator.generation_tower_config)
    assert forward.timestep_scale == 0.001 and forward.temporal_modality_margin == 15000
    assert (forward.reset_spatial_ids, forward.fps_modulation, forward.base_fps) == (True, True, 24.0)


# ---- the forward's numbers are the checkpoint's -------------------------------------------------------------------

# A checkpoint whose transformer/config.json differs from Cosmos3-Nano's in every number the forward reads from it.
CHANGED_TRANSFORMER_CONFIG = {
    "timestep_scale": 0.002,
    "unified_3d_mrope_temporal_modality_margin": 7,
    "unified_3d_mrope_reset_spatial_ids": False,
    "base_fps": 12,
    "enable_fps_modulation": False,
}
CHANGED_FORWARD = {
    "timestep_scale": 0.002,
    "temporal_modality_margin": 7,
    "reset_spatial_ids": False,
    "base_fps": 12.0,
    "fps_modulation": False,
}
NANO_FORWARD = {
    "timestep_scale": 0.001,
    "temporal_modality_margin": 15000,
    "reset_spatial_ids": True,
    "base_fps": 24.0,
    "fps_modulation": True,
}


@pytest.fixture(scope="module")
def changed_generator(tmp_path_factory):
    import json

    path = ckpt.write_cosmos3_checkpoint(tmp_path_factory.mktemp("cosmos3") / "changed")
    config_path = path / "transformer" / "config.json"
    config_path.write_text(json.dumps({**json.loads(config_path.read_text()), **CHANGED_TRANSFORMER_CONFIG}))
    return _build(path)


def _fps_batch() -> list[dict]:
    """Videos with a frame rate (so fps modulation matters) and an image."""
    items = [_item(1, frames=3, cond=0, text=6), _item(2, frames=1, cond=0, text=4), _item(4, frames=4, cond=1)]
    items[0]["fps"], items[2]["fps"] = 30.0, 16.0
    return items


def _velocity(model, items, config=None) -> list[torch.Tensor]:
    with torch.no_grad():
        return flow_matching_step(model, items, sigmas=SIGMAS[:3], noise=_noise(items), config=config)["velocity"]


def test_a_checkpoint_with_other_forward_numbers_is_run_with_them(generator, changed_generator):
    assert {
        name: getattr(changed_generator.generation_tower_config, name) for name in CHANGED_FORWARD
    } == CHANGED_FORWARD
    items = _fps_batch()
    changed = _velocity(changed_generator, items)
    # The same tensors run with the changed numbers set by hand: the forward used the checkpoint's numbers.
    for got, expected in zip(changed, _velocity(generator, items, config=CHANGED_FORWARD)):
        torch_assert_equal(got, expected)
    # And they matter: Cosmos3-Nano's numbers give another velocity.
    assert any(not torch.equal(a, b) for a, b in zip(changed, _velocity(generator, items)))


@pytest.mark.parametrize("name", sorted(CHANGED_FORWARD))
def test_each_checkpoint_number_reaches_the_forward(generator, changed_generator, name):
    items = _fps_batch()
    # Every other number overridden with Nano's, this one left to the changed checkpoint: as Nano's checkpoint with
    # this one number set by hand.
    others = {key: value for key, value in NANO_FORWARD.items() if key != name}
    for got, expected in zip(
        _velocity(changed_generator, items, config=others),
        _velocity(generator, items, config={**NANO_FORWARD, name: CHANGED_FORWARD[name]}),
    ):
        torch_assert_equal(got, expected)
    # And this number changes the velocity (the base frame rate only with fps modulation on).
    context = {"fps_modulation": True} if name == "base_fps" else {}
    other = {**context, name: NANO_FORWARD[name]}
    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            _velocity(changed_generator, items, config=other), _velocity(changed_generator, items, config=context)
        )
    )


def test_an_explicit_forward_number_overrides_the_checkpoints(generator, changed_generator):
    items = _fps_batch()
    for got, expected in zip(_velocity(changed_generator, items, config=NANO_FORWARD), _velocity(generator, items)):
        torch_assert_equal(got, expected)
    explicit = FlowMatchingConfig(forward=GenerationForwardConfig(**NANO_FORWARD))
    for got, expected in zip(_velocity(changed_generator, items, config=explicit), _velocity(generator, items)):
        torch_assert_equal(got, expected)


def test_the_checkpoints_margin_and_spatial_reset_place_the_vision_tokens(changed_generator):
    items = [_item(1, frames=2, cond=0, text=5)]
    with torch.no_grad(), _Recorder(changed_generator) as record:
        flow_matching_step(changed_generator, items, sigmas=SIGMAS[:1], noise=_noise(items))
    positions = record.positions[0][:, 0]  # [3, L]
    span = 5 + 2
    vision = positions[:, span:]
    offset = span + 7
    # No fps modulation: integer frames; no spatial reset: rows and columns start at the temporal offset.
    torch_assert_equal(vision[0], torch.tensor([offset] * 4 + [offset + 1] * 4, dtype=vision.dtype))
    torch_assert_equal(vision[1], torch.tensor([offset, offset, offset + 1, offset + 1] * 2, dtype=vision.dtype))
    torch_assert_equal(vision[2], torch.tensor([offset, offset + 1] * 4, dtype=vision.dtype))


def test_an_unresolved_forward_config_is_refused_by_the_position_helper():
    from arctic_platform.generation.forward import vision_positions

    with pytest.raises(ValueError, match="resolve it against the tower"):
        vision_positions(1, 1, 1, temporal_offset=3, fps=None, config=GenerationForwardConfig())


# ---- light imports ---------------------------------------------------------------------------------------------------

_LIGHT_IMPORTS_SCRIPT = """
import importlib.abc
import os
import sys

GENERATION = os.sep + os.path.join("arctic_platform", "generation") + os.sep
FLASH = ("flash_attn", "flash_attn_interface")
attempts = []


class RecordFlashImports(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in FLASH:
            frame = sys._getframe(1)
            while frame is not None and frame.f_code.co_filename.startswith("<frozen"):
                frame = frame.f_back
            if frame is not None and GENERATION in frame.f_code.co_filename:
                attempts.append((name, frame.f_code.co_filename))
        return None


sys.meta_path.insert(0, RecordFlashImports())

import arctic_platform.rl.processors as processors
from arctic_platform.common.registry import LOSS_FNS

assert "flow_matching" in LOSS_FNS
assert attempts == [], attempts
heavy = ("export", "model_dir", "sampler_sync", "sync")
loaded = sorted(n for n in sys.modules if n in {"arctic_platform.generation." + m for m in heavy})
assert loaded == [], loaded
print("generation light imports passed")
"""


class TestGenerationLightImports(TestCasePlus):
    def test_the_loss_registry_does_not_load_the_kernels_the_export_or_the_sync(self):
        # A fresh interpreter: the pytest process has already imported these modules. The platform itself may try
        # flash_attn elsewhere (its own fused kernels); only imports made from the generation package count.
        result = execute_subprocess_async(
            [sys.executable, "-c", _LIGHT_IMPORTS_SCRIPT], env=self.get_env(), echo=False
        )
        self.assertIn("generation light imports passed", result.stdout)
