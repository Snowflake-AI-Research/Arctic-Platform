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

"""Muse Glimmer trainer model written directly against the shared model contract.

Matches Hugging Face ``MuseGlimmerForConditionalGeneration`` and vLLM's built-in ``MuseGlimmerForCausalLM``:

- weightless fp32 RMSNorm over token embeddings;
- four Gemma-style centered sandwich RMSNorms per decoder layer (``1 + weight``) with distinct pre/post eps;
- hybrid ``sliding_attention`` (RoPE, window 2048) + ``full_attention`` (NoPE, ``layer_rope_theta == 0``) on the
  platform's ``AttentionModule`` core (FlashAttention-3 varlen on CUDA BF16 + Ulysses SP with KV-head replication);
- weightless fp32 per-head QK-norm + query pre-scale ``qk_scale_factor`` before RoPE;
- per-head sigmoid attention output gate (``self_attn.gate_proj``) reading the pre-attention normalized hidden state;
- SwiGLU MLP with ``mark(..., lora_target=True)`` for first-class PEFT/LoRA support;
- ``ComputesLogits`` + ``LinearLogitTransform`` (``output_multiplier`` + ``final_logit_softcapping``), automatically
  composing with vocab-tiled ``chunked_lm_head_logprobs`` on CUDA;
- optional ``inputs_embeds`` and ``VisionEncoder`` hook for Day-1 multimodal VLM training.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import MuseGlimmerConfig
from transformers import MuseGlimmerTextConfig
from transformers.activations import ACT2FN

from arctic_platform.model_plugin import AttentionModule
from arctic_platform.model_plugin import CausalLM
from arctic_platform.model_plugin import ComputesLogits
from arctic_platform.model_plugin import InitializesBuffers
from arctic_platform.model_plugin import LinearLogitTransform
from arctic_platform.model_plugin import VisionEncoder
from arctic_platform.model_plugin import mark

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"


def text_config_of(
    config: MuseGlimmerConfig | MuseGlimmerTextConfig,
) -> MuseGlimmerTextConfig:
    """Unwrap ``text_config`` from a composite ``MuseGlimmerConfig``, or return a standalone text config."""
    if isinstance(config, MuseGlimmerTextConfig):
        return config
    assert isinstance(config.text_config, MuseGlimmerTextConfig)
    return config.text_config


def head_dim_of(config: MuseGlimmerTextConfig) -> int:
    return getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads


class MuseGlimmerRMSNorm(nn.Module):
    """RMSNorm in fp32 with optional learned scale (weight initialized to ones, no +1 offset)."""

    def __init__(
        self,
        hidden_size: int | None = None,
        eps: float = 1e-6,
        *,
        with_scale: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            assert hidden_size is not None
            self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        mean_squared = x32.pow(2).mean(-1, keepdim=True) + self.eps
        out = x32 * torch.pow(mean_squared, -0.5)
        if self.with_scale:
            out = out * self.weight.float()
        return out.type_as(x)


class MuseGlimmerCenteredRMSNorm(nn.Module):
    """Gemma-style centered RMSNorm in fp32: ``norm(x) * (1 + weight)``."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class MuseGlimmerRotaryEmbedding(nn.Module, InitializesBuffers):
    """NEOX half-split rotary embedding; ``inv_freq`` is computed in fp32 and recomputed after meta-device build."""

    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float):
        super().__init__()
        self.dim = dim
        self.theta = float(theta)
        self.register_buffer("inv_freq", self._inv_freq(None), persistent=False)
        mark(self, dtype="fp32")

    def _inv_freq(self, device) -> torch.Tensor:
        return 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))

    def ap_init_buffers(self) -> None:
        self.inv_freq = self._inv_freq(self.inv_freq.device)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary embeddings to ``q``, ``k`` shaped ``[1, T, H, D]``."""
        freqs = position_ids[0].float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=q.dtype)[None, :, None, :]
        sin = emb.sin().to(dtype=q.dtype)[None, :, None, :]
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x * cos) + (rotated * sin)


class MuseGlimmerNormedEmbedding(nn.Embedding):
    """Token embedding followed by weightless fp32 RMSNorm (matches HF ``MuseGlimmerTextNormedEmbedding``)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None,
        eps: float,
    ):
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embed_norm = MuseGlimmerRMSNorm(eps=eps, with_scale=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(super().forward(input_ids))


class MuseGlimmerAttention(AttentionModule):
    """Gated GQA attention with weightless QK-norm, per-layer RoPE/NoPE, and sliding/full windows on platform core."""

    def __init__(self, config: MuseGlimmerTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        assert config.layer_types is not None
        self.ap_layer_type = config.layer_types[layer_idx]
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = head_dim_of(config)
        self.sliding_window = config.sliding_window if self.ap_layer_type == SLIDING_ATTENTION else None
        self.qk_scale_factor = float(config.qk_scale_factor)

        self.q_proj = mark(
            nn.Linear(
                config.hidden_size,
                self.num_heads * self.head_dim,
                bias=config.attention_bias,
            ),
            lora_target=True,
        )
        self.k_proj = mark(
            nn.Linear(
                config.hidden_size,
                self.num_kv_heads * self.head_dim,
                bias=config.attention_bias,
            ),
            lora_target=True,
        )
        self.v_proj = mark(
            nn.Linear(
                config.hidden_size,
                self.num_kv_heads * self.head_dim,
                bias=config.attention_bias,
            ),
            lora_target=True,
        )
        self.o_proj = mark(
            nn.Linear(
                self.num_heads * self.head_dim,
                config.hidden_size,
                bias=config.attention_bias,
            ),
            lora_target=True,
        )
        self.gate_proj = mark(
            nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False),
            lora_target=True,
        )
        self.qk_norm = MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)

        assert config.layer_rope_theta is not None
        layer_theta = config.layer_rope_theta[layer_idx]
        self.rotary = MuseGlimmerRotaryEmbedding(self.head_dim, layer_theta) if layer_theta else None

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        q = self.q_proj(x).view(1, length, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(1, length, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(1, length, self.num_kv_heads, self.head_dim)

        q = self.qk_norm(q) * self.qk_scale_factor
        k = self.qk_norm(k)
        if self.rotary is not None:
            q, k = self.rotary(q, k, position_ids)

        attn_out = self.mix(q, k, v, cu_seqlens=cu_seqlens).flatten(-2)
        attn_out = attn_out * torch.sigmoid(self.gate_proj(x))
        return self.o_proj(attn_out)


class MuseGlimmerMLP(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig):
        super().__init__()
        self.gate_proj = mark(
            nn.Linear(config.hidden_size, config.intermediate_size, bias=False),
            lora_target=True,
        )
        self.up_proj = mark(
            nn.Linear(config.hidden_size, config.intermediate_size, bias=False),
            lora_target=True,
        )
        self.down_proj = mark(
            nn.Linear(config.intermediate_size, config.hidden_size, bias=False),
            lora_target=True,
        )
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = MuseGlimmerAttention(config, layer_idx)
        self.mlp = MuseGlimmerMLP(config)
        self.input_layernorm = MuseGlimmerCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MuseGlimmerCenteredRMSNorm(config.hidden_size, eps=config.post_norm_eps)
        self.pre_feedforward_layernorm = MuseGlimmerCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = MuseGlimmerCenteredRMSNorm(config.hidden_size, eps=config.post_norm_eps)

    def forward(self, h: torch.Tensor, position_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        h = h + self.post_attention_layernorm(self.self_attn(self.input_layernorm(h), position_ids, cu_seqlens))
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))


class MuseGlimmerModel(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig):
        super().__init__()
        self.embed_tokens = MuseGlimmerNormedEmbedding(
            config.vocab_size,
            config.hidden_size,
            config.pad_token_id,
            config.rms_norm_eps,
        )
        self.layers = nn.ModuleList(MuseGlimmerDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps, with_scale=True)


class MuseGlimmerForConditionalGeneration(nn.Module, CausalLM, ComputesLogits, LinearLogitTransform):
    """Muse Glimmer trainer model on the shared contract: returns hidden states, exposes declarative logit scaling &
    softcapping for vocab-tiled CE, supports LoRA targets, and accepts optional ``inputs_embeds`` for VLM training.
    """

    def __init__(
        self,
        config: MuseGlimmerConfig | MuseGlimmerTextConfig,
        options: None = None,
        *,
        vision_encoder: VisionEncoder | None = None,
    ):
        super().__init__()
        self.config = config
        self.text_config = text_config_of(config)
        self.ap_logit_scale = float(self.text_config.output_multiplier)
        self.ap_logit_softcap = (
            float(self.text_config.final_logit_softcapping)
            if self.text_config.final_logit_softcapping is not None
            else None
        )
        self.model = MuseGlimmerModel(self.text_config)
        self.lm_head = nn.Linear(self.text_config.hidden_size, self.text_config.vocab_size, bias=False)
        if self.text_config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.vision_encoder = vision_encoder

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            h = inputs_embeds
        else:
            h = self.model.embed_tokens(input_ids)
        if pixel_values is not None and image_grid_thw is not None and self.vision_encoder is not None:
            vis = self.vision_encoder.encode_media(pixel_values, image_grid_thw).to(device=h.device, dtype=h.dtype)
            img_mask = (input_ids == self.vision_encoder.image_token_id).unsqueeze(-1)
            h = h.masked_scatter(img_mask, vis)
        for layer in self.model.layers:
            h = layer(h, position_ids, cu_seqlens)
        return self.model.norm(h)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden)
        logits = logits * self.ap_logit_scale
        if self.ap_logit_softcap is not None:
            logits = torch.tanh(logits / self.ap_logit_softcap) * self.ap_logit_softcap
        return logits
