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
"""Wan and Qwen-Image training through the generation adapters (``diffusers_generator`` loader). CPU only.

The reference for each adapter is the Diffusers pipeline itself: the velocity it gets from its transformer while it
samples, on a tiny checkpoint it wrote.
"""

from __future__ import annotations

import json
import math
import os

import pytest
import torch

pytest.importorskip("diffusers")

from arctic_platform.generation import flow_matching_step  # noqa: E402
from arctic_platform.generation import resolve_family  # noqa: E402
from arctic_platform.generation.adapters import ADAPTER_ATTRIBUTE  # noqa: E402
from arctic_platform.generation.adapters import adapter_for  # noqa: E402
from arctic_platform.generation.adapters import pack_latents  # noqa: E402
from arctic_platform.generation.adapters import unpack_latents  # noqa: E402
from arctic_platform.generation.schedule import raw_train_time  # noqa: E402
from arctic_platform.generation.schedule import shift_time  # noqa: E402
from arctic_platform.generation.schedule import train_noise_level  # noqa: E402
from tests.model.diffusers_checkpoint import LATENT_SHAPES  # noqa: E402
from tests.model.diffusers_checkpoint import LORA_TARGETS  # noqa: E402
from tests.model.diffusers_checkpoint import WRITERS  # noqa: E402
from tests.model.diffusers_checkpoint import build  # noqa: E402
from tests.model.diffusers_checkpoint import item  # noqa: E402
from tests.model.diffusers_checkpoint import spec  # noqa: E402

KINDS = list(WRITERS)
PROMPT = "a red cat &amp;  a  dog"


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("diffusers")
    return {kind: write(root / kind) for kind, write in WRITERS.items()}


def pipeline_calls(path, kind, steps=2):
    """The pipeline's text-to-video or text-to-image run: each transformer call's latent, sigma and prediction, as
    ``[C, T, H, W]``."""
    from diffusers import DiffusionPipeline

    pipeline = DiffusionPipeline.from_pretrained(path, torch_dtype=torch.float32)
    pipeline.set_progress_bar_config(disable=True)
    forward = pipeline.transformer.forward
    calls = []

    def record(*args, **kwargs):
        out = forward(*args, **kwargs)
        calls.append((kwargs["hidden_states"].clone(), kwargs["timestep"].clone(), out[0].clone()))
        return out

    pipeline.transformer.forward = record
    _, frames, height, width = LATENT_SHAPES[kind]
    generator = torch.Generator().manual_seed(3)
    common = dict(num_inference_steps=steps, output_type="latent", generator=generator)
    if kind == "qwen_image":
        scale = pipeline.vae_scale_factor
        pipeline(PROMPT, height=height * scale, width=width * scale, true_cfg_scale=1.0, **common)
        return [
            (unpack_latents(x, height, width)[0], float(t[0]), unpack_latents(v, height, width)[0])
            for x, t, v in calls
        ]
    scale = pipeline.vae_scale_factor_spatial
    pipeline(
        PROMPT,
        height=height * scale,
        width=width * scale,
        num_frames=(frames - 1) * 4 + 1,
        guidance_scale=1.0,
        max_sequence_length=512,
        **common,
    )
    return [(x[0], float(t.reshape(-1)[0]) / 1000, v[0]) for x, t, v in calls]


@pytest.mark.parametrize("kind", KINDS)
def test_the_velocity_is_the_pipelines(checkpoints, kind):
    path = checkpoints[kind]
    model = build(path)
    adapter = adapter_for(model)
    calls = pipeline_calls(path, kind)
    assert len(calls) == 2
    example = item(path, kind, PROMPT)
    for x_t, sigma, expected in calls:
        assert tuple(x_t.shape) == LATENT_SHAPES[kind]
        with torch.no_grad():
            (velocity,) = adapter.velocity(model, [example], [x_t], torch.tensor([sigma]))
        assert expected.abs().max() > 1e-3
        torch.testing.assert_close(velocity, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_a_batch_of_mixed_shapes_and_captions_equals_its_items(checkpoints, kind):
    path = checkpoints[kind]
    model = build(path)
    c, t, h, w = LATENT_SHAPES[kind]
    items = [
        item(path, kind, "a cat", 0),
        item(path, kind, "a much longer caption", 1, shape=(c, t, h + 2, w)),
        item(path, kind, "a dog", 2),
        item(path, kind, "a much longer caption", 3),
    ]
    x_t = [entry["latents"] for entry in items]
    sigmas = torch.tensor([0.1, 0.4, 0.7, 0.95])
    adapter = adapter_for(model)
    with torch.no_grad():
        together = adapter.velocity(model, items, x_t, sigmas)
        alone = [adapter.velocity(model, [i], [x], s[None])[0] for i, x, s in zip(items, x_t, sigmas)]
    for a, b in zip(together, alone):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_ti2v_conditioning_frames_are_at_timestep_zero(checkpoints):
    """As ``WanImageToVideoPipeline`` runs Wan2.2 TI2V: ``mask * t`` per token, the first frame's tokens at 0."""
    path = checkpoints["wan_ti2v"]
    model = build(path)
    example = item(path, "wan_ti2v", "a cat", cond=1)
    x_t = torch.randn_like(example["latents"])
    x_t[:, 0] = example["latents"][:, 0]
    adapter = adapter_for(model)
    with torch.no_grad():
        (velocity,) = adapter.velocity(model, [example], [x_t], torch.tensor([0.6]))
        _, frames, height, width = x_t.shape
        mask = torch.ones(frames, height, width)
        mask[0] = 0
        timestep = (mask[:, ::2, ::2] * 600.0).flatten()[None]
        states = adapter.text_encoder(adapter.text_ids(example), torch.device("cpu"))
        padded = torch.zeros(1, 512, states.shape[1])
        padded[0, : len(states)] = states
        expected = model(hidden_states=x_t[None], timestep=timestep, encoder_hidden_states=padded, return_dict=False)[
            0
        ][0]
    assert torch.count_nonzero(velocity[:, 0]) == 0
    torch.testing.assert_close(velocity[:, 1:], expected[:, 1:], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_flow_matching_overfits_one_item_and_the_scheduler_samples_it(checkpoints, kind):
    """Training on one item lowers the loss on held-out noise, and Diffusers' own flow-matching scheduler, stepping
    from new noise with the trained velocity, lands near the item: the target has the sampler's sign and scale."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    path = checkpoints[kind]
    model = build(path)
    example = item(path, kind, "a cat")
    generator = torch.Generator().manual_seed(1)

    def draw(n):
        return torch.rand(n, generator=generator), [
            torch.randn(example["latents"].shape, generator=generator) for _ in range(n)
        ]

    held_sigmas, held_noise = draw(16)

    def held_out():
        with torch.no_grad():
            return float(flow_matching_step(model, [example] * 16, sigmas=held_sigmas, noise=held_noise)["loss"])

    before = held_out()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(240):
        sigmas, noise = draw(8)
        optimizer.zero_grad()
        flow_matching_step(model, [example] * 8, sigmas=sigmas, noise=noise)["loss"].backward()
        optimizer.step()
    assert held_out() < 0.6 * before

    adapter = adapter_for(model)
    scheduler = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(12)
    clean = example["latents"]
    start = x = torch.randn(clean.shape, generator=generator)
    with torch.no_grad():
        for sigma, t in zip(scheduler.sigmas, scheduler.timesteps):
            (velocity,) = adapter.velocity(model, [example], [x], sigma[None])
            x = scheduler.step(velocity, t, x, return_dict=False)[0]
    assert (x - clean).norm() < 0.6 * (start - clean).norm()


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_lora_trains_only_its_adapters(checkpoints, kind, checkpointing):
    model = build(checkpoints[kind], lora=LORA_TARGETS[kind], gradient_checkpointing=checkpointing)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    example = item(checkpoints[kind], kind, "a cat")
    step = flow_matching_step(
        model, [example], sigmas=torch.tensor([0.5]), noise=[torch.randn_like(example["latents"])]
    )
    step["loss"].backward()
    grads = {name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None}
    assert grads and set(grads) <= set(trainable)
    assert any(float(grad.abs().sum()) > 0 for grad in grads.values())


@pytest.mark.parametrize("kind", KINDS)
def test_gradient_checkpointing_changes_no_gradient(checkpoints, kind):
    example = item(checkpoints[kind], kind, "a cat")
    noise = torch.randn(example["latents"].shape, generator=torch.Generator().manual_seed(5))
    grads = []
    for checkpointing in (False, True):
        model = build(checkpoints[kind], gradient_checkpointing=checkpointing)
        flow_matching_step(model, [example], sigmas=torch.tensor([0.5]), noise=[noise])["loss"].backward()
        grads.append({name: p.grad for name, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name, grad in grads[0].items():
        torch.testing.assert_close(grads[1][name], grad, msg=name)


@pytest.mark.parametrize("kind", KINDS)
def test_the_text_encoder_is_not_part_of_the_model(checkpoints, kind):
    from diffusers import DiffusionPipeline

    path = checkpoints[kind]
    model = build(path, dtype="bfloat16")
    adapter = vars(model)[ADAPTER_ATTRIBUTE]
    encoder = {id(parameter) for parameter in adapter.text_encoder.encoder.parameters()}
    assert encoder and not encoder & {id(parameter) for parameter in model.parameters()}
    assert not any(parameter.requires_grad for parameter in adapter.text_encoder.encoder.parameters())
    transformer = DiffusionPipeline.from_pretrained(path, torch_dtype=torch.float32).transformer
    assert set(model.state_dict()) == set(transformer.state_dict())
    example = item(path, kind, "a cat")
    step = flow_matching_step(
        model, [example], sigmas=torch.tensor([0.5]), noise=[torch.randn_like(example["latents"])]
    )
    assert torch.isfinite(step["loss"]) and step["velocity"][0].dtype == torch.bfloat16


def test_the_text_encoder_loads_without_hub_kernels(checkpoints, monkeypatch):
    from transformers import UMT5EncoderModel

    monkeypatch.setenv("USE_HUB_KERNELS", "")  # so that monkeypatch restores what the loader sets
    monkeypatch.delenv("USE_HUB_KERNELS")
    seen = []
    load = UMT5EncoderModel.from_pretrained

    def record(*args, **kwargs):
        seen.append(os.environ.get("USE_HUB_KERNELS"))
        return load(*args, **kwargs)

    monkeypatch.setattr(UMT5EncoderModel, "from_pretrained", record)
    build(checkpoints["wan"])
    assert seen == ["NO"]


def test_pack_latents_is_the_pipelines():
    from diffusers import QwenImagePipeline

    latents = torch.randn(2, 4, 1, 6, 8)
    tokens = pack_latents(latents)
    assert torch.equal(tokens, QwenImagePipeline._pack_latents(latents, 2, 4, 6, 8))
    assert torch.equal(unpack_latents(tokens, 6, 8), latents)
    assert torch.equal(QwenImagePipeline._unpack_latents(tokens, 48, 64, 8), latents)


# ---- the family: schedule, sizes and refusals ----------------------------------------------------------------------


def _draws(family, latent_shape=None, modality="image", resolution="480"):
    generator = torch.Generator().manual_seed(7)
    return family.train_noise_level(
        5, modality=modality, resolution=resolution, latent_shape=latent_shape, generator=generator
    )


def test_wan_shifts_by_the_checkpoints_flow_shift(checkpoints):
    family = resolve_family(str(checkpoints["wan"]))
    raw = raw_train_time(5, modality="image", generator=torch.Generator().manual_seed(7))
    timesteps, sigmas = _draws(family, modality="video")
    assert torch.equal(sigmas, shift_time(raw, 5.0))
    assert torch.equal(timesteps, sigmas * 1000)


def test_qwen_image_shifts_as_its_scheduler_does(checkpoints):
    """The shift is the one ``FlowMatchEulerDiscreteScheduler`` applies for the pipeline's ``calculate_shift``."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift

    path = checkpoints["qwen_image"]
    family = resolve_family(str(path))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(path, subfolder="scheduler")
    raw = raw_train_time(5, modality="image", generator=torch.Generator().manual_seed(7))
    for height, width in ((32, 32), (166, 166)):
        mu = calculate_shift((height // 2) * (width // 2), 256, 8192, 0.5, 0.9)
        _, sigmas = _draws(family, latent_shape=(4, 1, height, width))
        torch.testing.assert_close(sigmas, scheduler.time_shift(mu, 1.0, raw))
        assert math.isclose(family.shift("image", "480", (4, 1, height, width)), math.exp(mu))


def test_cosmos3_draws_are_unchanged():
    from arctic_platform.generation.families import COSMOS3_FAMILY

    for modality in ("image", "video"):
        expected = train_noise_level(
            5, modality=modality, resolution="720", generator=torch.Generator().manual_seed(7)
        )
        got = _draws(COSMOS3_FAMILY, modality=modality, resolution="720")
        assert all(torch.equal(a, b) for a, b in zip(got, expected))


def test_sizes_are_whole_tokens(checkpoints):
    for kind in KINDS:
        family = resolve_family(str(checkpoints[kind]))
        step = family.spatial_compression * family.patch_size
        for resolution in family.resolutions:
            assert all(w % step == 0 and h % step == 0 for w, h in family.sizes(resolution).values())
    assert resolve_family(str(checkpoints["qwen_image"])).sizes("1328")["1,1"] == (1328, 1328)


def _edit(path, tmp_path, file, **changes):
    import shutil

    out = tmp_path / "edited"
    shutil.copytree(path, out)
    config = json.loads((out / file).read_text())
    config.update(changes)
    (out / file).write_text(json.dumps(config))
    return str(out)


@pytest.mark.parametrize(
    ("kind", "file", "changes", "message"),
    [
        ("wan", "model_index.json", {"boundary_ratio": 0.875}, "two transformers"),
        ("wan", "transformer/config.json", {"in_channels": 36}, "image-to-video"),
        ("wan", "model_index.json", {"_class_name": "FluxPipeline"}, "FluxPipeline"),
        ("qwen_image", "transformer/config.json", {"zero_cond_t": True}, "zero_cond_t"),
    ],
)
def test_other_models_are_refused(checkpoints, tmp_path, kind, file, changes, message):
    with pytest.raises(ValueError, match=message):
        resolve_family(_edit(checkpoints[kind], tmp_path, file, **changes))


@pytest.mark.parametrize(
    ("kind", "change", "message"),
    [
        ("wan", {"num_cond_frames": 1}, "takes no conditioning frames"),
        ("wan", {"input_ids": torch.full((600,), 5)}, "at most 512"),
        ("wan", {"latents": torch.zeros(4, 3, 5, 6)}, "divisible by 2"),
        ("wan", {"latents": torch.zeros(16, 3, 4, 6)}, "4 channels"),
        ("qwen_image", {"latents": torch.zeros(4, 3, 4, 6)}, "one frame"),
        ("qwen_image", {"input_ids": torch.tensor([5, 6, 7])}, "prompt template"),
    ],
)
def test_items_the_model_cannot_take_are_refused(checkpoints, kind, change, message):
    model = build(checkpoints[kind])
    example = {**item(checkpoints[kind], kind, "a cat"), **change}
    with pytest.raises(ValueError, match=message):
        flow_matching_step(model, [example], sigmas=torch.tensor([0.5]), noise=[torch.zeros_like(example["latents"])])


def test_the_loader_refuses_what_it_cannot_apply(checkpoints):
    with pytest.raises(ValueError, match="float16"):
        spec(checkpoints["wan"], dtype="float16")
    with pytest.raises(ValueError, match="patches.liger"):
        spec(checkpoints["wan"], liger=True)
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        spec(checkpoints["wan"], gradient_checkpointing=2)
    with pytest.raises(ValueError, match="attn_implementation"):
        spec(checkpoints["wan"], attn_implementation="eager")


def test_attn_implementation_picks_the_diffusers_backend(checkpoints):
    model = build(checkpoints["qwen_image"], attn_implementation="sdpa")
    backends = {
        str(module.processor._attention_backend.value)
        for module in model.modules()
        if getattr(getattr(module, "processor", None), "_attention_backend", None) is not None
    }
    assert backends == {"native"}


def test_a_jobs_causal_lm_peft_config_wraps_the_transformer(checkpoints):
    """The peft_config a job sends names ``task_type`` CAUSAL_LM, the only one the weight-sync contract takes."""
    from arctic_platform.common.peft import normalize_lora_peft_config
    from arctic_platform.model import build_model

    peft = normalize_lora_peft_config({"peft_type": "Lora", "r": 2, "lora_alpha": 4, "target_modules": ["to_q"]})
    base = spec(checkpoints["wan"])
    job = base.model_copy(update={"patches": base.patches.model_copy(update={"peft": peft})})
    model = build_model(job).model
    assert any("lora_A" in name for name, _ in model.named_parameters())


def test_every_attention_backend_is_one_diffusers_has_with_a_backward():
    """``_flash_3`` is a custom op with no autograd formula: it loads, and fails on the first training step."""
    from diffusers.models.attention_dispatch import AttentionBackendName

    from arctic_platform.model.loaders.diffusers_generator import ATTENTION_BACKENDS

    assert {AttentionBackendName(name) for name in ATTENTION_BACKENDS.values()}
    assert "_flash_3" not in ATTENTION_BACKENDS.values()
