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
"""The forward of a Cosmos3 generator over one packed sequence: both towers, and the velocity at the noisy frames.

Each item of a batch is one sample: its caption tokens (read by the reasoner tower, on the reasoner's weights) followed
by its vision tokens (read by the generation tower, on the tower's ``*_moe_gen`` weights). The samples are packed one
after the other into a single sequence and every decoder layer runs both towers over it:

- per tower, the input norm and the query, key and value projections (interleaved, reasoner then generation per
  projection), the per-head query/key norms and the rotary embedding;
- one two-tower attention over the packed sequence (``two_tower_attention``): a reasoner query reads its own
  sample's earlier reasoner keys, a generation query reads all of its own sample's keys, both towers;
- per tower, the output projection, the residual, the post-attention norm, the MLP and the residual.

Both towers' keys are normed, so every query reads the same keys. A checkpoint with a ``k_norm_und_for_gen`` module
(a separately normalized reasoner-key copy for the generation queries) is refused by the loader, so the forward never
sees one.

Vision tokens are the latent cut into ``p x p`` patches (``p`` the tower's latent patch size), padded to a multiple of
``p``, in ``(frame, row, column)`` order, each patch flattened ``(p_row, p_col, channel)``, then projected by
``vae2llm``. A noisy frame's tokens get the timestep embedding added (``time_embedder`` on the sinusoidal embedding
of ``sigma * 1000 * timestep_scale``); a conditioning (clean) frame's tokens get none.

Positions are the unified 3D rotary positions: a caption of ``N`` tokens sits at ``0 .. N-1`` on all three axes; its
vision tokens follow at temporal position ``N + margin + frame`` (``frame`` rescaled by ``fps`` to the base frame rate
when fps modulation is on and the item has more than one latent frame) and at their patch row and column, counted
from 0 (from ``N + margin`` when the checkpoint does not reset the spatial positions).

``timestep_scale``, the margin, the spatial reset, the base frame rate and the fps modulation are the checkpoint's
(``transformer/config.json``, carried on the tower's ``GenerationTowerConfig``) unless the caller's
``GenerationForwardConfig`` sets them.

The velocity is ``llm2vae`` on the final generation norm at the tokens of the noisy frames, folded back to the latent
layout; conditioning frames are zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from typing import Sequence

import torch
from torch import nn

from arctic_platform.generation.attention import two_tower_attention

# The forward's numbers the checkpoint's transformer/config.json carries (``GenerationTowerConfig`` fields).
CHECKPOINT_FIELDS = ("timestep_scale", "temporal_modality_margin", "reset_spatial_ids", "fps_modulation", "base_fps")


@dataclass(frozen=True)
class GenerationForwardConfig:
    """The numbers of the generation forward.

    ``timestep_scale``, ``temporal_modality_margin``, ``reset_spatial_ids``, ``fps_modulation`` and ``base_fps``
    default to ``None``: the checkpoint's own values (``transformer/config.json``, as the loader put them on the
    tower's ``GenerationTowerConfig``). A value set here overrides the checkpoint's. The other numbers are fixed (the
    Cosmos3-Nano training values).
    """

    timestep_scale: float | None = None
    num_train_timesteps: int = 1000
    temporal_modality_margin: int | None = None
    reset_spatial_ids: bool | None = None
    fps_modulation: bool | None = None
    base_fps: float | None = None
    temporal_compression: int = 4
    max_period: float = 10000.0

    def resolve(self, tower_config: Any) -> GenerationForwardConfig:
        """This config with every unset checkpoint number taken from ``tower_config`` (a ``GenerationTowerConfig``)."""
        unset = {name: getattr(tower_config, name) for name in CHECKPOINT_FIELDS if getattr(self, name) is None}
        return replace(self, **unset) if unset else self

    def _require_resolved(self) -> None:
        unset = [name for name in CHECKPOINT_FIELDS if getattr(self, name) is None]
        if unset:
            raise ValueError(
                f"the generation forward config leaves {unset} to the checkpoint; resolve it against the tower's "
                "GenerationTowerConfig first (GenerationForwardConfig.resolve)"
            )


@dataclass
class GenerationForwardOutput:
    """``velocity``: per item ``[C, T, H, W]`` (model dtype, zeros at conditioning frames);
    ``reasoner_hidden``: per item, the reasoner tower's last hidden states after its final norm, ``[N, hidden]``."""

    velocity: list[torch.Tensor]
    reasoner_hidden: list[torch.Tensor]


def unwrap_generator(model: nn.Module) -> nn.Module:
    """The Hugging Face Cosmos3 model inside a PEFT or data-parallel wrapper, with its generation tower attached.

    The tower's config is an attribute of that model itself (a PEFT wrapper only forwards it), so unwrapping stops at
    the model that holds it.
    """
    for _ in range(8):
        if "generation_tower_config" in vars(model):
            return model
        if hasattr(model, "get_base_model"):
            model = model.get_base_model()
        elif isinstance(getattr(model, "module", None), nn.Module):
            model = model.module
        else:
            break
    raise ValueError(
        f"{type(model).__name__} has no generation tower; build the model with the cosmos3_generator loader"
    )


def latent_patch_size(model: nn.Module, latent_channels: int) -> int:
    """The tower's patch size ``p``: its patch width is ``p * p * latent_channels``."""
    patch_dim = unwrap_generator(model).generation_tower_config.patch_latent_dim
    p = math.isqrt(patch_dim // latent_channels) if patch_dim % latent_channels == 0 else 0
    if p < 1 or p * p * latent_channels != patch_dim:
        raise ValueError(
            f"latents with {latent_channels} channels do not fit the tower's patch width {patch_dim} "
            "(it must be p * p * channels)"
        )
    return p


def patchify(latent: torch.Tensor, p: int) -> torch.Tensor:
    """``[C, T, H, W]`` -> ``[T * ceil(H/p) * ceil(W/p), p * p * C]``, zero-padded, in (frame, row, column) order."""
    channels, frames, height, width = latent.shape
    padded_h, padded_w = -(-height // p) * p, -(-width // p) * p
    if (padded_h, padded_w) != (height, width):
        padded = latent.new_zeros((channels, frames, padded_h, padded_w))
        padded[:, :, :height, :width] = latent
        latent = padded
    patches = latent.reshape(channels, frames, padded_h // p, p, padded_w // p, p)
    return patches.permute(1, 2, 4, 3, 5, 0).reshape(-1, p * p * channels)


def unpatchify(tokens: torch.Tensor, *, channels: int, frames: int, height: int, width: int, p: int) -> torch.Tensor:
    """The inverse of ``patchify`` for ``frames`` frames: ``[frames * hp * wp, p * p * C]`` -> ``[C, frames, H, W]``."""
    hp, wp = -(-height // p), -(-width // p)
    patches = tokens.reshape(frames, hp, wp, p, p, channels)
    latent = patches.permute(5, 0, 1, 3, 2, 4).reshape(channels, frames, hp * p, wp * p)
    return latent[:, :, :height, :width]


def timestep_embedding(timesteps: torch.Tensor, dim: int, *, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding ``[n, dim]`` (float32): ``cos`` then ``sin`` of ``t * max_period^(-k / (dim // 2))``."""
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    angles = timesteps.float()[:, None] * torch.exp(exponent)[None, :]
    embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    if dim % 2:
        embedding = torch.nn.functional.pad(embedding, (0, 1))
    return embedding


def text_positions(num_tokens: int) -> torch.Tensor:
    """``[3, N]`` float32 positions of a caption: ``0 .. N-1`` on every axis."""
    return torch.arange(num_tokens, dtype=torch.float32).expand(3, -1).clone()


def vision_positions(
    frames: int,
    rows: int,
    columns: int,
    *,
    temporal_offset: float,
    fps: float | None,
    config: GenerationForwardConfig,
) -> torch.Tensor:
    """``[3, frames * rows * columns]`` float32 positions of one item's vision tokens (``config`` resolved)."""
    config._require_resolved()
    frame = torch.arange(frames, dtype=torch.float32)
    if config.fps_modulation and fps is not None and frames > 1:
        frame = frame / (fps / config.temporal_compression) * (config.base_fps / config.temporal_compression)  # type: ignore[operator]
    t = (frame + temporal_offset).view(-1, 1, 1).expand(frames, rows, columns)
    h = torch.arange(rows, dtype=torch.float32).view(1, -1, 1).expand(frames, rows, columns)
    w = torch.arange(columns, dtype=torch.float32).view(1, 1, -1).expand(frames, rows, columns)
    if not config.reset_spatial_ids:
        h = h + int(temporal_offset)
        w = w + int(temporal_offset)
    return torch.stack([t.reshape(-1), h.reshape(-1), w.reshape(-1)])


@dataclass
class _Packed:
    """Index bookkeeping of one packed sequence."""

    sample_ids: torch.Tensor  # [L] long
    is_gen: torch.Tensor  # [L] bool
    reasoner_index: torch.Tensor  # [L_und] positions of the reasoner tokens
    generation_index: torch.Tensor  # [L_gen] positions of the generation tokens
    positions: torch.Tensor  # [3, L] float32
    text_lengths: list[int]
    vision_lengths: list[int]
    grids: list[tuple[int, int, int]]  # (frames, rows, columns) per item


def _pack(items: Sequence[dict[str, Any]], p: int, config: GenerationForwardConfig) -> _Packed:
    sample_ids, is_gen, positions = [], [], []
    text_lengths, vision_lengths, grids = [], [], []
    for index, item in enumerate(items):
        n = int(item["input_ids"].numel())
        _, frames, height, width = item["latents"].shape
        rows, columns = -(-height // p), -(-width // p)
        m = frames * rows * columns
        sample_ids.append(torch.full((n + m,), index, dtype=torch.long))
        is_gen.append(torch.cat([torch.zeros(n, dtype=torch.bool), torch.ones(m, dtype=torch.bool)]))
        fps = item.get("fps")
        positions.append(text_positions(n))
        positions.append(
            vision_positions(
                frames,
                rows,
                columns,
                temporal_offset=n + config.temporal_modality_margin,  # type: ignore[operator]
                fps=None if fps is None else float(fps),
                config=config,
            )
        )
        text_lengths.append(n)
        vision_lengths.append(m)
        grids.append((frames, rows, columns))
    gen = torch.cat(is_gen)
    return _Packed(
        sample_ids=torch.cat(sample_ids),
        is_gen=gen,
        reasoner_index=torch.nonzero(~gen).squeeze(1),
        generation_index=torch.nonzero(gen).squeeze(1),
        positions=torch.cat(positions, dim=1),
        text_lengths=text_lengths,
        vision_lengths=vision_lengths,
        grids=grids,
    )


def _noisy_token_mask(packed: _Packed, num_cond_frames: Sequence[int]) -> torch.Tensor:
    """``[L_gen]`` bool: which generation tokens belong to a noisy (not conditioning) frame."""
    masks = []
    for (frames, rows, columns), cond in zip(packed.grids, num_cond_frames):
        frame = torch.arange(frames).repeat_interleave(rows * columns)
        masks.append(frame >= cond)
    return torch.cat(masks)


def _scatter(rows: int, und: torch.Tensor, gen: torch.Tensor, packed: _Packed) -> torch.Tensor:
    out = und.new_empty((rows,) + tuple(und.shape[1:]))
    out[packed.reasoner_index] = und
    out[packed.generation_index] = gen.to(und.dtype)
    return out


def _layer(layer: nn.Module, und: torch.Tensor, gen: torch.Tensor, rope, packed: _Packed) -> tuple:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    attention = layer.self_attn
    cos_und, sin_und, cos_gen, sin_gen = rope
    head_dim = attention.head_dim
    tower = attention.q_proj_moe_gen.out_features // head_dim
    heads = attention.q_proj.out_features // head_dim
    if heads != tower:
        raise ValueError(f"the reasoner has {heads} attention heads, the generation tower {tower}")

    und_in = layer.input_layernorm(und)
    gen_in = layer.input_layernorm_moe_gen(gen)
    # Interleaved projection order (reasoner then generation per projection), as the training network runs it.
    q_und = attention.q_proj(und_in).view(-1, heads, head_dim)
    q_gen = attention.q_proj_moe_gen(gen_in).view(-1, heads, head_dim)
    k_und = attention.k_proj(und_in).view(-1, attention.k_proj.out_features // head_dim, head_dim)
    k_gen = attention.k_proj_moe_gen(gen_in).view(-1, attention.k_proj_moe_gen.out_features // head_dim, head_dim)
    v_und = attention.v_proj(und_in).view(-1, attention.v_proj.out_features // head_dim, head_dim)
    v_gen = attention.v_proj_moe_gen(gen_in).view(-1, attention.v_proj_moe_gen.out_features // head_dim, head_dim)

    q_und = attention.q_norm(q_und)
    k_und = attention.k_norm(k_und)
    q_gen = attention.q_norm_moe_gen(q_gen)
    k_gen = attention.k_norm_moe_gen(k_gen)

    q_und_r, k_und_r = apply_rotary_pos_emb(q_und, k_und, cos_und, sin_und, unsqueeze_dim=1)
    q_gen_r, k_gen_r = apply_rotary_pos_emb(q_gen, k_gen, cos_gen, sin_gen, unsqueeze_dim=1)

    def repeat(x: torch.Tensor) -> torch.Tensor:
        if heads % x.shape[1]:
            raise ValueError(f"{x.shape[1]} key/value heads do not divide {heads} attention heads")
        return x.repeat_interleave(heads // x.shape[1], dim=1)

    rows = packed.sample_ids.numel()
    q = _scatter(rows, q_und_r, q_gen_r, packed)
    k = _scatter(rows, repeat(k_und_r), repeat(k_gen_r), packed)
    v = _scatter(rows, repeat(v_und), repeat(v_gen), packed)
    out = two_tower_attention(q, k, v, sample_ids=packed.sample_ids, is_gen=packed.is_gen)

    und = und + attention.o_proj(out[packed.reasoner_index].reshape(-1, heads * head_dim))
    gen = gen + attention.o_proj_moe_gen(out[packed.generation_index].reshape(-1, heads * head_dim).to(gen.dtype))
    und = und + layer.mlp(layer.post_attention_layernorm(und))
    gen = gen + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen))
    return und, gen


def generation_forward(
    model: nn.Module,
    items: Sequence[dict[str, Any]],
    noisy_latents: Sequence[torch.Tensor],
    sigmas: torch.Tensor,
    *,
    config: GenerationForwardConfig | None = None,
) -> GenerationForwardOutput:
    """Run both towers over the packed items and return the velocity at each item's noisy frames.

    ``items[i]`` holds ``input_ids`` ``[N]`` and ``num_cond_frames`` (the first frames are clean conditioning) and
    optionally ``fps``; ``noisy_latents[i]`` is its ``[C, T, H, W]`` model input; ``sigmas[i]`` its noise level.
    ``config``'s unset numbers are the checkpoint's (``GenerationForwardConfig.resolve``).
    """
    base = unwrap_generator(model)
    config = (config or GenerationForwardConfig()).resolve(base.generation_tower_config)
    language_model = base.model.language_model
    dtype = language_model.norm.weight.dtype
    device = language_model.norm.weight.device
    channels = int(noisy_latents[0].shape[0])
    p = latent_patch_size(base, channels)
    packed = _pack(items, p, config)
    num_cond = [int(item["num_cond_frames"]) for item in items]

    ids = torch.cat([item["input_ids"].reshape(-1).to(device=device, dtype=torch.long) for item in items])
    und = language_model.embed_tokens(ids)

    tokens = torch.cat([patchify(x.to(device=device, dtype=dtype), p) for x in noisy_latents])
    gen = base.vae2llm(tokens)
    noisy = _noisy_token_mask(packed, num_cond).to(device)
    token_sigmas = torch.cat(
        [sigmas[i].reshape(1).to(torch.float32).expand(m) for i, m in enumerate(packed.vision_lengths)]
    ).to(device)
    timesteps = token_sigmas[noisy] * config.num_train_timesteps * config.timestep_scale
    embedder = base.time_embedder
    embedder_dtype = next(embedder.parameters()).dtype
    frequencies = timestep_embedding(timesteps, embedder.frequency_embedding_size, max_period=config.max_period)
    time_embeds = embedder.mlp(frequencies.to(embedder_dtype)).to(gen.dtype)
    gen = gen.index_add(0, torch.nonzero(noisy).squeeze(1), time_embeds)

    positions = packed.positions.to(device)
    cos, sin = language_model.rotary_emb(und, positions[:, None, :])
    cos, sin = cos[0], sin[0]
    reasoner_index = packed.reasoner_index.to(device)
    generation_index = packed.generation_index.to(device)
    packed.reasoner_index, packed.generation_index = reasoner_index, generation_index
    packed.sample_ids, packed.is_gen = packed.sample_ids.to(device), packed.is_gen.to(device)
    rope = (cos[reasoner_index], sin[reasoner_index], cos[generation_index], sin[generation_index])

    for layer in language_model.layers:
        und, gen = _layer(layer, und, gen, rope, packed)

    und = language_model.norm(und)
    gen = language_model.norm_moe_gen(gen)
    predictions = base.llm2vae(gen[noisy])

    velocity, reasoner_hidden = [], []
    start_token = start_text = 0
    for item_index, (frames, rows, columns) in enumerate(packed.grids):
        _, _, height, width = noisy_latents[item_index].shape
        cond = num_cond[item_index]
        noisy_tokens = (frames - cond) * rows * columns
        out = predictions.new_zeros((channels, frames, height, width))
        if noisy_tokens:
            out[:, cond:] = unpatchify(
                predictions[start_token : start_token + noisy_tokens],
                channels=channels,
                frames=frames - cond,
                height=height,
                width=width,
                p=p,
            )
        start_token += noisy_tokens
        velocity.append(out)
        n = packed.text_lengths[item_index]
        reasoner_hidden.append(und[start_text : start_text + n])
        start_text += n
    return GenerationForwardOutput(velocity=velocity, reasoner_hidden=reasoner_hidden)
