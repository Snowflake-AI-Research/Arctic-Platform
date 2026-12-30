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

"""Inkling2 vision tower: a ViT over 20x20 patches with a class token per image, 2-D interleaved RoPE and position
embeddings resized to each image's grid, then a 2x2 merge projected to the text width.

Module and parameter names follow the official checkpoint under ``model.visual.``. Each language-model image token
is one 40x40 tile, i.e. one 2x2 block of patches, so ``image_grid_thw`` counts tokens and the tower's patch grid is
``[t, 2h, 2w]``. Attention runs per image with plain SDPA: it never leaves this rank under sequence parallelism.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Inkling2VisionConfig:
    """The checkpoint's ``vision_config``, with Hugging Face's defaults for what it leaves out."""

    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    mlp_ratio: float = 4.0
    num_channels: int = 3
    native_patch_size: int = 20
    adapter_merge_size: int = 2
    posemb_grid_size: int = 32
    projection_hidden_dim: int = 4096
    projector_bias: bool = False
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    text_hidden_size: int = 4608

    @classmethod
    def from_dict(cls, values: dict, text_hidden_size: int) -> "Inkling2VisionConfig":
        values = dict(values)
        values.pop("temporal_patch_size", None)
        rope = values.pop("rope_parameters", None) or {}
        if rope.get("rope_type", "axial") != "axial":
            raise ValueError(f"Inkling2 vision supports only axial RoPE, got {rope}")
        if "rope_theta" in rope:
            values["rope_theta"] = rope["rope_theta"]
        if values.get("hidden_act", "gelu") != "gelu":
            raise ValueError(f"Inkling2 vision supports only gelu, got {values['hidden_act']}")
        values.pop("hidden_act", None)
        aliases = {"patch_size": "native_patch_size", "spatial_merge_size": "adapter_merge_size"}
        for alias, name in aliases.items():
            if alias in values:
                values[name] = values.pop(alias)
        names = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"Unsupported Inkling2 vision_config keys: {unknown}")
        return cls(**{**values, "text_hidden_size": text_hidden_size})

    @property
    def intermediate_size(self) -> int:
        return int(self.hidden_size * self.mlp_ratio)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


def interpolation_taps(index, size, side):
    """Bilinear (``align_corners=False``, border-clamped) taps into a ``side``-long table for ``index`` of ``size``."""
    src = (index.float() + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    weights = (1 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0)
    return taps, weights


def patch_rows_cols(patch_grid_thw, merge):
    """Each patch's ``(row, col)`` in its image, patches ordered by ``merge x merge`` block then within the block."""
    rows, cols = [], []
    for t, h, w in patch_grid_thw.tolist():
        within = torch.arange(h * w).repeat(t)
        in_col = within % merge
        in_row = (within // merge) % merge
        block_col = (within // (merge * merge)) % (w // merge)
        block_row = within // (merge * merge * (w // merge))
        rows.append(block_row * merge + in_row)
        cols.append(block_col * merge + in_col)
    return torch.cat(rows), torch.cat(cols), patch_grid_thw[:, 1], patch_grid_thw[:, 2]


class Inkling2VisionEmbeddings(nn.Module):
    def __init__(self, config: Inkling2VisionConfig):
        super().__init__()
        patch = config.num_channels * config.native_patch_size**2
        self.patch_embedding = nn.Linear(patch, config.hidden_size, bias=False)
        self.position_embedding = nn.Parameter(torch.empty(config.posemb_grid_size**2, config.hidden_size))
        self.class_embedding = nn.Parameter(torch.empty(config.hidden_size))
        self.cls_position_embedding = nn.Parameter(torch.empty(config.hidden_size))


class Inkling2VisionAttention(nn.Module):
    def __init__(self, config: Inkling2VisionConfig):
        super().__init__()
        hidden = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, hidden)

    def forward(self, x, cos, sin, lengths):
        length = x.shape[0]
        projections = (self.q_proj, self.k_proj, self.v_proj)
        q, k, v = (proj(x).view(length, self.num_heads, self.head_dim) for proj in projections)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        outputs = []
        for q_i, k_i, v_i in zip(*(t.transpose(0, 1).split(lengths, dim=1) for t in (q, k, v))):
            # A batch dim of one: the flash and memory-efficient kernels take only (batch, heads, tokens, dim), and
            # the math fallback keeps every heads x L x L attention matrix for backward.
            outputs.append(F.scaled_dot_product_attention(q_i[None], k_i[None], v_i[None])[0])
        return self.out_proj(torch.cat(outputs, dim=1).transpose(0, 1).reshape(length, -1))


class Inkling2VisionMLP(nn.Module):
    def __init__(self, config: Inkling2VisionConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.hidden_size, config.intermediate_size)
        self.c_proj = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class Inkling2LayerScale(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(hidden_size))

    def forward(self, x):
        return x * self.gamma


class Inkling2VisionLayer(nn.Module):
    def __init__(self, config: Inkling2VisionConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = Inkling2VisionAttention(config)
        self.ls_1 = Inkling2LayerScale(config.hidden_size)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = Inkling2VisionMLP(config)
        self.ls_2 = Inkling2LayerScale(config.hidden_size)

    def forward(self, x, cos, sin, lengths):
        x = x + self.ls_1(self.self_attn(self.ln_1(x), cos, sin, lengths))
        return x + self.ls_2(self.mlp(self.ln_2(x)))


def rotate_pairwise(x):
    """Each interleaved channel pair ``(x1, x2)`` becomes ``(-x2, x1)``."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary(x, cos, sin):
    dtype = x.dtype
    x = x.float()
    return (x * cos[:, None] + rotate_pairwise(x) * sin[:, None]).to(dtype)


class Inkling2VisionBackbone(nn.Module):
    def __init__(self, config: Inkling2VisionConfig):
        super().__init__()
        self.embeddings = Inkling2VisionEmbeddings(config)
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(Inkling2VisionLayer(config) for _ in range(config.num_hidden_layers))


class Inkling2VisionTower(nn.Module):
    """``pixel_values`` (one ``40 x 40 x 3`` tile per image token, flat or not) and ``image_grid_thw`` (tokens) to
    one text-width embedding per image token, in order."""

    def __init__(self, config: Inkling2VisionConfig):
        super().__init__()
        self.config = config
        self.backbone = Inkling2VisionBackbone(config)
        projection = config.adapter_merge_size**2 * config.hidden_size
        self.proj_in = nn.Linear(projection, config.projection_hidden_dim, bias=config.projector_bias)
        self.proj_out = nn.Linear(config.projection_hidden_dim, config.text_hidden_size, bias=config.projector_bias)
        spatial = config.head_dim // 2
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def init_buffers_post_meta(self):
        spatial = self.config.head_dim // 2
        arange = torch.arange(0, spatial, 2, dtype=torch.float, device=self.inv_freq.device)
        self.inv_freq.copy_(1.0 / (self.config.rope_theta ** (arange / spatial)))

    def _positions(self, image_grid_thw, device):
        """Patch index in the sequence (class token first per image), patch (row, col), pos-embed taps/weights."""
        config = self.config
        merge = config.adapter_merge_size
        patch_grid = image_grid_thw.cpu().long() * torch.tensor([1, merge, merge])
        per_image = patch_grid.prod(-1)
        rows, cols, heights, widths = patch_rows_cols(patch_grid, merge)
        heights, widths = heights.repeat_interleave(per_image), widths.repeat_interleave(per_image)
        side = config.posemb_grid_size
        h_taps, h_weights = interpolation_taps(rows, heights, side)
        w_taps, w_weights = interpolation_taps(cols, widths, side)
        taps = (h_taps[:, :, None] * side + w_taps[:, None, :]).flatten(1)
        weights = (h_weights[:, :, None] * w_weights[:, None, :]).flatten(1)
        patch_index = torch.arange(int(per_image.sum())) + torch.arange(1, len(per_image) + 1).repeat_interleave(
            per_image
        )
        lengths = (per_image + 1).tolist()
        return (
            patch_index.to(device),
            torch.stack((rows, cols), -1).to(device),
            taps.to(device),
            weights.to(device),
            lengths,
        )

    def forward(self, pixel_values, image_grid_thw, **kwargs):
        config = self.config
        merge, patch, channels = config.adapter_merge_size, config.native_patch_size, config.num_channels
        embeddings = self.backbone.embeddings
        device = embeddings.patch_embedding.weight.device
        dtype = embeddings.patch_embedding.weight.dtype
        patch_index, positions, taps, weights, lengths = self._positions(image_grid_thw, device)
        tiles = pixel_values.to(device=device, dtype=dtype).reshape(-1, merge, patch, merge, patch, channels)
        patches = tiles.transpose(2, 3).reshape(-1, channels * patch**2)
        if patches.shape[0] != patch_index.shape[0]:
            raise ValueError(
                f"Inkling2 vision: {patches.shape[0]} patches for grids of {patch_index.shape[0]} patches"
            )
        patch_embeds = embeddings.patch_embedding(patches)
        position_embeds = (embeddings.position_embedding[taps] * weights[:, :, None]).sum(1)
        patch_embeds = patch_embeds + position_embeds.to(patch_embeds.dtype)
        cls = (embeddings.class_embedding + embeddings.cls_position_embedding).to(patch_embeds.dtype)
        hidden = cls.expand(sum(lengths), -1).index_copy(0, patch_index, patch_embeds)
        hidden = self.backbone.ln_pre(hidden)

        # Patches take 1-based (row, col) positions; each class token sits at (0, 0).
        rope_positions = positions.new_zeros(hidden.shape[0], 2).index_copy(0, patch_index, positions + 1)
        freqs = rope_positions[..., None].float() * self.inv_freq.float()
        # Width then height frequencies, each repeated over its interleaved channel pair.
        freqs = torch.cat((freqs[:, 1], freqs[:, 0]), dim=-1).repeat_interleave(2, dim=-1)
        cos, sin = freqs.cos(), freqs.sin()
        for layer in self.backbone.layers:
            hidden = layer(hidden, cos, sin, lengths)
        merged = hidden[patch_index].reshape(-1, merge**2 * hidden.shape[-1])
        return self.proj_out(F.gelu(self.proj_in(merged)))
