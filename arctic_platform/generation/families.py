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
"""What generation training needs to know about a diffusion model before it is built: its *family*.

A job's head checks requests, draws their noise and picks their training sizes without a model in memory, so these
facts are read from the checkpoint's small JSON files only. Three families are known:

- ``cosmos3``: a Cosmos3 Omni checkpoint (root ``config.json`` with ``model_type`` ``cosmos3_omni``);
- ``wan``: a Diffusers ``WanPipeline`` checkpoint with one text-to-video transformer (Wan2.1 T2V 1.3B and 14B, and
  Wan2.2 TI2V 5B, which also takes a clean first frame);
- ``qwen_image``: a Diffusers ``QwenImagePipeline`` checkpoint (text to image).

A checkpoint of another pipeline, or a variant whose training this package does not implement, is refused by name:
Wan's image-to-video transformers (extra input channels or CLIP image embeddings), Wan2.2 A14B's pair of transformers
(each trained on its own noise range) and Qwen-Image's editing and layered variants.

Every family is a rectified flow with ``x_t = sigma * eps + (1 - sigma) * x0`` and velocity ``eps - x0``, so the
losses are shared. What differs is here (noise schedule, sizes, VAE, compression) and in
:mod:`arctic_platform.generation.adapters` (how the model is called).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import torch

from arctic_platform.generation import schedule

COSMOS3 = "cosmos3"
WAN = "wan"
QWEN_IMAGE = "qwen_image"

COSMOS3_MODEL_TYPE = "cosmos3_omni"
MODEL_INDEX = "model_index.json"
# The Diffusers pipeline class of a trainable checkpoint -> its family.
PIPELINE_FAMILIES = {"WanPipeline": WAN, "QwenImagePipeline": QWEN_IMAGE}

IMAGE = "image"
VIDEO = "video"

# (W, H) per aspect bucket "W,H" at each resolution, before a family rounds them to the multiple its latents need.
_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "256": {"1,1": (256, 256), "4,3": (320, 256), "3,4": (256, 320), "16,9": (320, 192), "9,16": (192, 320)},
    "480": {"1,1": (640, 640), "4,3": (736, 544), "3,4": (544, 736), "16,9": (832, 480), "9,16": (480, 832)},
    "720": {"1,1": (960, 960), "4,3": (1104, 832), "3,4": (832, 1104), "16,9": (1280, 720), "9,16": (720, 1280)},
    # Qwen-Image's own sizes.
    "1328": {
        "1,1": (1328, 1328),
        "4,3": (1472, 1104),
        "3,4": (1104, 1472),
        "16,9": (1664, 928),
        "9,16": (928, 1664),
    },
}
_RESOLUTIONS = {
    COSMOS3: ("256", "480", "720"),
    WAN: ("256", "480", "720"),
    QWEN_IMAGE: ("256", "480", "720", "1328"),
}
_WAN_DEFAULT_FLOW_SHIFT = 3.0


@dataclass(frozen=True)
class GenerationFamily:
    """A checkpoint's family and the facts of that checkpoint its training needs."""

    name: str
    modalities: tuple[str, ...] = (IMAGE, VIDEO)
    vae_class: str = "AutoencoderKLWan"
    latent_channels: int | None = None
    spatial_compression: int = 16
    temporal_compression: int = 4
    # Latent rows and columns per transformer token.
    patch_size: int = 2
    # Whether the transformer takes a noise level per token, so an item may hold clean conditioning frames.
    takes_conditioning_frames: bool = True
    scheduler: Mapping[str, Any] = field(default_factory=dict)

    @property
    def resolutions(self) -> tuple[str, ...]:
        return _RESOLUTIONS[self.name]

    def check_resolution(self, resolution: Any) -> str:
        if not isinstance(resolution, str) or resolution not in self.resolutions:
            raise ValueError(f"resolution must be one of {list(self.resolutions)} for {self.name}, got {resolution!r}")
        return resolution

    def sizes(self, resolution: str) -> dict[str, tuple[int, int]]:
        """``(W, H)`` of each aspect bucket at ``resolution``. Except on Cosmos3, whose published sizes these are,
        each side is rounded down to a whole number of transformer tokens (1280x720 is 1280x704 on Wan2.2 TI2V)."""
        table = _SIZES[self.check_resolution(resolution)]
        if self.name == COSMOS3:
            return dict(table)
        step = self.spatial_compression * self.patch_size
        return {bucket: (w // step * step, h // step * step) for bucket, (w, h) in table.items()}

    def check_latent(self, shape: Sequence[int], num_cond_frames: int = 0) -> None:
        """Refuse a latent ``[C, T, H, W]`` (or its conditioning frames) this family's transformer cannot take."""
        channels, frames, height, width = (int(size) for size in shape)
        if self.latent_channels is not None and channels != self.latent_channels:
            raise ValueError(f"{self.name} latents have {self.latent_channels} channels, got {channels}")
        if VIDEO not in self.modalities and frames != 1:
            raise ValueError(f"{self.name} generates images: latents must have one frame, got {frames}")
        if self.name != COSMOS3 and (height % self.patch_size or width % self.patch_size):
            raise ValueError(
                f"{self.name} latents need a height and width divisible by {self.patch_size}, got {height}x{width}"
            )
        if num_cond_frames and not self.takes_conditioning_frames:
            raise ValueError(
                f"this {self.name} checkpoint has one noise level per item, so it takes no conditioning frames: "
                f"num_cond_frames must be 0, got {num_cond_frames}"
            )

    def shift(self, modality: str, resolution: str, latent_shape: Sequence[int] | None = None) -> float:
        """The noise-level shift of an item, as :func:`schedule.shift_time` applies it.

        Cosmos3's is its recipe's per resolution. Wan's is the checkpoint scheduler's ``flow_shift``. Qwen-Image's
        grows with the image's token count, by the checkpoint scheduler's dynamic shift: ``exp(mu)``, ``mu`` linear
        in the tokens.
        """
        if modality not in self.modalities:
            raise ValueError(f"{self.name} trains {' and '.join(self.modalities)} items, got {modality!r}")
        self.check_resolution(resolution)
        if self.name == COSMOS3:
            return schedule.train_shift(modality, resolution)
        if self.name == WAN:
            return float(self.scheduler.get("flow_shift") or _WAN_DEFAULT_FLOW_SHIFT)
        if latent_shape is None:
            raise ValueError(f"{self.name}'s noise schedule depends on the latent's size: pass latent_shape")
        tokens = (int(latent_shape[-2]) // self.patch_size) * (int(latent_shape[-1]) // self.patch_size)
        config = self.scheduler
        low, high = config.get("base_image_seq_len", 256), config.get("max_image_seq_len", 4096)
        base, top = config.get("base_shift", 0.5), config.get("max_shift", 1.15)
        slope = (top - base) / (high - low)
        return math.exp(tokens * slope + base - slope * low)

    def train_noise_level(
        self,
        n: int,
        *,
        modality: str,
        resolution: str,
        latent_shape: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(timesteps, sigmas)`` of ``n`` items of one modality, resolution and latent shape.

        On Cosmos3 exactly :func:`schedule.train_noise_level`. Wan and Qwen-Image draw a logit-normal time for images
        and videos alike and apply :meth:`shift`. One ``torch.randn`` call of shape ``[n]`` on the caller's
        generator, in float32 on the CPU.
        """
        if self.name == COSMOS3:
            return schedule.train_noise_level(n, modality=modality, resolution=resolution, generator=generator)
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        shift = self.shift(modality, resolution, latent_shape)
        raw = schedule.raw_train_time(n, modality=IMAGE, generator=generator)
        sigmas = schedule.shift_time(raw, shift)
        return sigmas * schedule.NUM_TRAIN_TIMESTEPS, sigmas


COSMOS3_FAMILY = GenerationFamily(name=COSMOS3)


def read_checkpoint_json(model_path_or_name: str, file_name: str) -> dict[str, Any] | None:
    """A JSON object of the checkpoint (a local directory, or a hub name whose file is fetched), or None without it."""
    root = Path(model_path_or_name)
    if root.is_dir():
        path = root / file_name
        if not path.is_file():
            return None
    else:
        from transformers.utils import cached_file

        subfolder, _, name = file_name.rpartition("/")
        found = cached_file(model_path_or_name, name, subfolder=subfolder, _raise_exceptions_for_missing_entries=False)
        if found is None:
            return None
        path = Path(found)
    try:
        value = json.loads(path.read_text())
    except ValueError as exc:
        raise ValueError(f"{file_name} of {model_path_or_name!r} is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{file_name} of {model_path_or_name!r} is not a JSON object")
    return value


def pipeline_family_name(model_path_or_name: str) -> str | None:
    """The family a checkpoint's ``model_index.json`` names, or None when it names none of ours."""
    index = read_checkpoint_json(model_path_or_name, MODEL_INDEX)
    return None if index is None else PIPELINE_FAMILIES.get(str(index.get("_class_name")))


def resolve_family(model_path_or_name: str) -> GenerationFamily:
    """The family of the checkpoint at ``model_path_or_name``; ``ValueError`` for one this package cannot train."""
    path = str(model_path_or_name)
    config = read_checkpoint_json(path, "config.json")
    if config is not None and config.get("model_type") == COSMOS3_MODEL_TYPE:
        return COSMOS3_FAMILY
    index = read_checkpoint_json(path, MODEL_INDEX)
    if index is None:
        raise ValueError(
            f"{path!r} is not a generation checkpoint: it has neither a {COSMOS3_MODEL_TYPE} config.json nor a "
            f"Diffusers {MODEL_INDEX}"
        )
    class_name = index.get("_class_name")
    name = PIPELINE_FAMILIES.get(str(class_name))
    if name is None:
        raise ValueError(
            f"{path!r} is a {class_name!r} checkpoint; generation training supports Cosmos3 and the Diffusers "
            f"pipelines {sorted(PIPELINE_FAMILIES)}"
        )
    transformer = read_checkpoint_json(path, "transformer/config.json")
    vae = read_checkpoint_json(path, "vae/config.json")
    if transformer is None or vae is None:
        raise ValueError(f"{path!r} has no transformer/config.json or no vae/config.json")
    scheduler = read_checkpoint_json(path, "scheduler/scheduler_config.json") or {}
    return (_wan if name == WAN else _qwen_image)(path, index, transformer, vae, scheduler)


def _is_component(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(part is not None for part in value)


def _wan(path: str, index: dict, transformer: dict, vae: dict, scheduler: dict) -> GenerationFamily:
    if _is_component(index.get("transformer_2")) or index.get("boundary_ratio") is not None:
        raise ValueError(
            f"{path!r} has two transformers, each trained on its own noise range (Wan2.2 A14B); only Wan checkpoints "
            "with one transformer are supported"
        )
    channels = int(vae.get("z_dim", 16))
    in_channels = int(transformer.get("in_channels", 16))
    if in_channels != channels or transformer.get("image_dim") is not None:
        raise ValueError(
            f"{path!r} is an image-to-video Wan transformer ({in_channels} input channels for {channels} latent "
            f"channels, image_dim {transformer.get('image_dim')}); only text-to-video transformers are supported"
        )
    patch = tuple(transformer.get("patch_size", (1, 2, 2)))
    if len(patch) != 3 or patch[0] != 1 or patch[1] != patch[2]:
        raise ValueError(f"{path!r} has patch_size {patch}; expected (1, p, p)")
    return GenerationFamily(
        name=WAN,
        latent_channels=channels,
        spatial_compression=int(vae.get("scale_factor_spatial", 8)),
        temporal_compression=int(vae.get("scale_factor_temporal", 4)),
        patch_size=int(patch[1]),
        takes_conditioning_frames=index.get("expand_timesteps") is True,
        scheduler=scheduler,
    )


def _qwen_image(path: str, index: dict, transformer: dict, vae: dict, scheduler: dict) -> GenerationFamily:
    variants = ("guidance_embeds", "zero_cond_t", "use_additional_t_cond", "use_layer3d_rope")
    used = [option for option in variants if transformer.get(option)]
    if used:
        raise ValueError(
            f"{path!r} is a Qwen-Image variant with {', '.join(used)} set; only the text-to-image transformer is "
            "supported"
        )
    channels = int(vae.get("z_dim", 16))
    # The pipeline packs 2x2 latent pixels into one token; the transformer itself then has no patching left.
    if int(transformer.get("in_channels", 64)) != channels * 4:
        raise ValueError(
            f"{path!r}: the transformer takes {transformer.get('in_channels')} channels per token, not 2x2 patches of "
            f"{channels}-channel latents"
        )
    return GenerationFamily(
        name=QWEN_IMAGE,
        modalities=(IMAGE,),
        vae_class="AutoencoderKLQwenImage",
        latent_channels=channels,
        spatial_compression=2 ** len(vae.get("temperal_downsample", (False, True, True))),
        temporal_compression=4,
        patch_size=2,
        takes_conditioning_frames=False,
        scheduler=scheduler,
    )
