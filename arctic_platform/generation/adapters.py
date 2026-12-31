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
"""How a training step calls each diffusion model: one adapter per model family.

A generation loss (``flow_matching_step``, or a driver's own, as DiffusionNFT) needs a single thing from the model: the
velocity ``eps - x0`` it predicts for each item's noised latent. :func:`adapter_for` finds the adapter of a built model
(PEFT- or data-parallel-wrapped or not) and :meth:`GenerationAdapter.velocity` returns it. Items are the same for every
family: ``input_ids`` ``[N]`` (the caption), ``latents`` ``[C, T, H, W]`` in the VAE's normalized space and
``num_cond_frames``, plus what a family may read (``fps``).

- **Cosmos3** packs all items into its two-tower forward (:mod:`arctic_platform.generation.forward`), unchanged.
- **Wan** (``WanTransformer3DModel``) reads umT5 states of the caption, zero-padded to 512 tokens, and the timestep
  ``1000 * sigma``: one per item, or one per token on Wan2.2 TI2V, where conditioning frames are at 0.
- **Qwen-Image** (``QwenImageTransformer2DModel``) reads the latent packed 2x2 into tokens, ``sigma`` itself, and
  Qwen2.5-VL's last hidden states of the caption in the pipeline's prompt template, without the template's 34 tokens.

``input_ids`` are the ids the pipeline's own tokenizer gives the caption (:func:`caption_ids` makes them): for Wan the
caption's umT5 ids (the closing end-of-text id is added when absent), for Qwen-Image the caption in its template. The
text encoder is frozen and is held outside the trained module, so no optimizer, checkpoint or weight sync sees it;
its states are kept per caption, since a DiffusionNFT step reads the same caption three times.

Each call of the transformer takes the items of one shape together, as the pipeline batches them, so no item is padded
by another.
"""

from __future__ import annotations

import html
from abc import ABC
from abc import abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from arctic_platform.generation.families import COSMOS3_FAMILY
from arctic_platform.generation.families import QWEN_IMAGE
from arctic_platform.generation.families import WAN
from arctic_platform.generation.families import GenerationFamily
from arctic_platform.generation.forward import GenerationForwardConfig
from arctic_platform.generation.forward import generation_forward
from arctic_platform.generation.forward import unwrap_generator
from arctic_platform.generation.schedule import NUM_TRAIN_TIMESTEPS

# Where the diffusers_generator loader keeps a model's adapter: an ordinary attribute, not a submodule.
ADAPTER_ATTRIBUTE = "_arctic_generation_adapter"

WAN_MAX_TEXT_TOKENS = 512
QWEN_IMAGE_MAX_TEXT_TOKENS = 1024
# QwenImagePipeline.prompt_template_encode and prompt_template_encode_start_idx.
QWEN_IMAGE_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
    "relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
QWEN_IMAGE_TEMPLATE_TOKENS = 34

_TEXT_CACHE_ENTRIES = 256


class GenerationAdapter(ABC):
    """The calls a generation loss makes on one model family."""

    family: GenerationFamily

    @abstractmethod
    def reference_parameter(self, model: nn.Module) -> torch.Tensor:
        """A weight whose dtype and device are the model's compute dtype and device."""

    @abstractmethod
    def velocity(
        self,
        model: nn.Module,
        items: Sequence[Mapping[str, Any]],
        x_t: Sequence[torch.Tensor],
        sigmas: torch.Tensor,
        *,
        config: GenerationForwardConfig | None = None,
    ) -> list[torch.Tensor]:
        """The predicted velocity of each item, shaped like its ``x_t`` ``[C, T, H, W]``; zero on its first
        ``num_cond_frames`` frames. ``sigmas`` ``[B]`` are the items' noise levels."""

    def check_items(self, items: Sequence[Mapping[str, Any]]) -> None:
        """Refuse an item this model cannot take, before anything is computed."""


class Cosmos3Adapter(GenerationAdapter):
    """The Cosmos3 generation tower: ``generation_forward`` on the captions closed by the model's two tokens."""

    family = COSMOS3_FAMILY

    def reference_parameter(self, model: nn.Module) -> torch.Tensor:
        return unwrap_generator(model).model.language_model.norm.weight

    def velocity(self, model, items, x_t, sigmas, *, config=None) -> list[torch.Tensor]:
        from arctic_platform.generation.flow import generation_text_suffix
        from arctic_platform.generation.flow import pack_text_span

        suffix = generation_text_suffix(model)
        packed = [{**item, "input_ids": pack_text_span(item["input_ids"], suffix)} for item in items]
        dtype = self.reference_parameter(model).dtype
        noisy = [x.to(dtype) for x in x_t]
        return generation_forward(model, packed, noisy, sigmas.to(torch.float32), config=config).velocity


class FrozenTextEncoder:
    """A frozen text encoder and the states of the captions it last encoded.

    Not an ``nn.Module``, so a model that holds one does not own its weights. The encoder moves to the caller's device
    on first use, one caption a call (no padding).
    """

    def __init__(
        self,
        encoder: nn.Module,
        encode: Callable[[nn.Module, torch.Tensor], torch.Tensor],
        max_entries: int = _TEXT_CACHE_ENTRIES,
    ) -> None:
        self.encoder = encoder.eval().requires_grad_(False)
        self._encode = encode
        self._max_entries = max_entries
        self._states: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        self._device: torch.device | None = None

    @torch.no_grad()
    def __call__(self, ids: Sequence[int], device: torch.device) -> torch.Tensor:
        """The caption's states ``[L, D]`` on ``device``."""
        if self._device != device:
            self.encoder.to(device)
            self._device = device
            self._states.clear()
        key = tuple(ids)
        states = self._states.get(key)
        if states is None:
            states = self._encode(self.encoder, torch.tensor([key], dtype=torch.long, device=device))[0]
            self._states[key] = states
            while len(self._states) > self._max_entries:
                self._states.popitem(last=False)
        else:
            self._states.move_to_end(key)
        return states


def _token_list(item: Mapping[str, Any]) -> list[int]:
    return [int(token) for token in item["input_ids"].reshape(-1).tolist()]


def _groups(keys: Sequence[Any]) -> list[list[int]]:
    """The indices of equal keys, in order of first appearance."""
    groups: dict[Any, list[int]] = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)
    return list(groups.values())


class DiffusersAdapter(GenerationAdapter):
    """A Diffusers transformer trained as itself, with its pipeline's frozen text encoder beside it."""

    max_text_tokens: int

    def __init__(self, family: GenerationFamily, text_encoder: FrozenTextEncoder) -> None:
        self.family = family
        self.text_encoder = text_encoder

    def text_ids(self, item: Mapping[str, Any]) -> list[int]:
        """The ids of the item's caption as the text encoder reads them, or ``ValueError``."""
        raise NotImplementedError

    def check_items(self, items) -> None:
        for index, item in enumerate(items):
            try:
                self.family.check_latent(item["latents"].shape, item["num_cond_frames"])
                self.text_ids(item)
            except ValueError as exc:
                raise ValueError(f"item {index}: {exc}") from None

    def velocity(self, model, items, x_t, sigmas, *, config=None) -> list[torch.Tensor]:
        if config is not None and config != GenerationForwardConfig():
            raise ValueError(f"the forward options {config} are Cosmos3's; {self.family.name} takes none")
        self.check_items(items)
        reference = self.reference_parameter(model)
        device, dtype = reference.device, reference.dtype
        text = [self.text_encoder(self.text_ids(item), device).to(dtype) for item in items]
        sigmas = sigmas.to(device=device, dtype=torch.float32)
        keys = [(tuple(x.shape), self._text_key(states)) for x, states in zip(x_t, text)]
        velocity: list[Any] = [None] * len(items)
        for rows in _groups(keys):
            latents = torch.stack([x_t[row].to(device=device, dtype=dtype) for row in rows])
            cond = torch.tensor([items[row]["num_cond_frames"] for row in rows], device=device)
            # [B, T]: whether a frame is noised.
            noisy = torch.arange(latents.shape[2], device=device)[None] >= cond[:, None]
            out = self._forward(model, latents, sigmas[rows], noisy, [text[row] for row in rows])
            out = out * noisy[:, None, :, None, None].to(out.dtype)
            for row, value in zip(rows, out.unbind(0)):
                velocity[row] = value
        return velocity

    def _text_key(self, states: torch.Tensor) -> Any:
        """What two items' texts must share to be one call."""
        return None

    @abstractmethod
    def _forward(
        self,
        model: nn.Module,
        latents: torch.Tensor,
        sigmas: torch.Tensor,
        noisy: torch.Tensor,
        text: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """The velocity ``[B, C, T, H, W]`` of latents of one shape."""


class WanAdapter(DiffusersAdapter):
    max_text_tokens = WAN_MAX_TEXT_TOKENS

    def __init__(self, family: GenerationFamily, text_encoder: FrozenTextEncoder, *, end_token_id: int) -> None:
        super().__init__(family, text_encoder)
        self.end_token_id = end_token_id

    def reference_parameter(self, model: nn.Module) -> torch.Tensor:
        return unwrap_diffusers(model).patch_embedding.weight

    def text_ids(self, item):
        ids = _token_list(item)
        if ids[-1] != self.end_token_id:
            ids = [*ids, self.end_token_id]
        if len(ids) > self.max_text_tokens:
            raise ValueError(f"the caption has {len(ids)} tokens; Wan reads at most {self.max_text_tokens}")
        return ids

    def _forward(self, model, latents, sigmas, noisy, text):
        padded = latents.new_zeros((len(text), self.max_text_tokens, text[0].shape[-1]))
        for row, states in enumerate(text):
            padded[row, : states.shape[0]] = states
        timestep = sigmas * NUM_TRAIN_TIMESTEPS
        if self.family.takes_conditioning_frames:
            p = self.family.patch_size
            tokens = (latents.shape[3] // p) * (latents.shape[4] // p)
            timestep = (timestep[:, None] * noisy).repeat_interleave(tokens, dim=1)
        return model(hidden_states=latents, timestep=timestep, encoder_hidden_states=padded, return_dict=False)[0]


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """``[B, C, 1, H, W]`` as ``[B, H/2 * W/2, 4C]``: each token a 2x2 patch (``QwenImagePipeline._pack_latents``)."""
    batch, channels, _, height, width = latents.shape
    x = latents.reshape(batch, channels, height // 2, 2, width // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(batch, (height // 2) * (width // 2), channels * 4)


def unpack_latents(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """The inverse of :func:`pack_latents` for a latent of ``height`` x ``width``."""
    batch, _, channels = tokens.shape
    x = tokens.reshape(batch, height // 2, width // 2, channels // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(batch, channels // 4, 1, height, width)


class QwenImageAdapter(DiffusersAdapter):
    max_text_tokens = QWEN_IMAGE_MAX_TEXT_TOKENS

    def __init__(self, family: GenerationFamily, text_encoder: FrozenTextEncoder, *, template_ids: Sequence[int]):
        super().__init__(family, text_encoder)
        if len(template_ids) != QWEN_IMAGE_TEMPLATE_TOKENS:
            raise ValueError(
                f"Qwen-Image's prompt template opens with {QWEN_IMAGE_TEMPLATE_TOKENS} tokens, got {len(template_ids)}"
            )
        self.template_ids = list(template_ids)

    def reference_parameter(self, model: nn.Module) -> torch.Tensor:
        return unwrap_diffusers(model).img_in.weight

    def text_ids(self, item):
        ids = _token_list(item)
        if ids[:QWEN_IMAGE_TEMPLATE_TOKENS] != self.template_ids or len(ids) == QWEN_IMAGE_TEMPLATE_TOKENS:
            raise ValueError(
                "input_ids must be the caption in Qwen-Image's prompt template (its first "
                f"{QWEN_IMAGE_TEMPLATE_TOKENS} tokens are dropped after encoding); make them with "
                "arctic_platform.generation.adapters.caption_ids"
            )
        if len(ids) - QWEN_IMAGE_TEMPLATE_TOKENS > self.max_text_tokens:
            raise ValueError(
                f"the caption has {len(ids) - QWEN_IMAGE_TEMPLATE_TOKENS} tokens; Qwen-Image reads at most "
                f"{self.max_text_tokens}"
            )
        return ids

    def _text_key(self, states):
        # One length a call, so the joint attention needs no padding mask.
        return states.shape[0]

    def _forward(self, model, latents, sigmas, noisy, text):
        height, width = latents.shape[-2:]
        out = model(
            hidden_states=pack_latents(latents),
            timestep=sigmas,
            encoder_hidden_states=torch.stack(list(text)),
            encoder_hidden_states_mask=None,
            img_shapes=[[(1, height // 2, width // 2)]] * latents.shape[0],
            return_dict=False,
        )[0]
        return unpack_latents(out, height, width)


def encode_umt5(encoder: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    return encoder(ids, torch.ones_like(ids)).last_hidden_state


def encode_qwen_image(encoder: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    out = encoder(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
    return out.hidden_states[-1][:, QWEN_IMAGE_TEMPLATE_TOKENS:]


def _clean_prompt(text: str) -> str:
    """``WanPipeline``'s ``prompt_clean``: mojibake repaired when ftfy is installed, HTML entities undone, runs of
    whitespace made one space."""
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except ImportError:
        pass
    return " ".join(html.unescape(html.unescape(text)).split())


def caption_ids(family: GenerationFamily | str, tokenizer: Any, caption: str) -> list[int]:
    """The ``input_ids`` of ``caption`` for a Wan or Qwen-Image job, by the checkpoint's own ``tokenizer/``."""
    name = family if isinstance(family, str) else family.name
    if name == WAN:
        return list(tokenizer(_clean_prompt(caption), add_special_tokens=True).input_ids)
    if name == QWEN_IMAGE:
        return list(tokenizer(QWEN_IMAGE_TEMPLATE.format(caption)).input_ids)
    raise ValueError(f"caption_ids takes a Wan or Qwen-Image family, got {name!r}")


def _unwrapped(model: nn.Module, attribute: str) -> nn.Module | None:
    """The module inside PEFT and data-parallel wrappers that itself holds ``attribute``."""
    for _ in range(8):
        if attribute in vars(model):
            return model
        if hasattr(model, "get_base_model"):
            model = model.get_base_model()
        elif isinstance(getattr(model, "module", None), nn.Module):
            model = model.module
        else:
            break
    return None


def unwrap_diffusers(model: nn.Module) -> nn.Module:
    base = _unwrapped(model, ADAPTER_ATTRIBUTE)
    if base is None:
        raise ValueError(f"{type(model).__name__} was not built by the diffusers_generator loader")
    return base


def adapter_for(model: nn.Module) -> GenerationAdapter:
    """The adapter of a model built by the ``cosmos3_generator`` or ``diffusers_generator`` loader."""
    base = _unwrapped(model, ADAPTER_ATTRIBUTE)
    if base is not None:
        return vars(base)[ADAPTER_ATTRIBUTE]
    unwrap_generator(model)
    return Cosmos3Adapter()
