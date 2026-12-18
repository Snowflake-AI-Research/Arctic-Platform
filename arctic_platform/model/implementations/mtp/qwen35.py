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
"""The native multi-token-prediction (MTP) module of Qwen3.5-family checkpoints.

A Qwen3.5 checkpoint ships one extra decoder layer under ``mtp.*``. At step ``t`` it reads the target's final
(post-norm) hidden state ``h[t]`` and the embedding of the next token ``x[t+1]``, and predicts ``x[t+2]``:

    fc(cat[norm_e(embed(x[t+1])), norm_h(h[t])]) -> one full-attention decoder layer -> norm -> target lm_head

The two input norms and the final norm are zero-centred RMSNorms (``x * (1 + w)``), as in the target. The decoder
layer is the Hugging Face one, built as a one-layer ``Qwen3_5TextModel`` the way SGLang builds it, so its parameters
are ``backbone.layers.0.*`` and ``backbone.norm.weight`` and map one-to-one onto the checkpoint's ``mtp.layers.0.*``
and ``mtp.norm.weight``. The token embedding and the LM head belong to the target and are not part of the head.
"""

from __future__ import annotations

import copy
from typing import Iterable

import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

NATIVE_PREFIX = "mtp."
SUPPORTED_TEXT_MODEL_TYPES = ("qwen3_5_text",)


def to_native_name(name: str) -> str:
    """``backbone.layers.0.mlp.up_proj.weight`` -> ``mtp.layers.0.mlp.up_proj.weight``; ``fc.weight`` -> ``mtp.fc.weight``."""
    return NATIVE_PREFIX + (name[len("backbone.") :] if name.startswith("backbone.") else name)


def from_native_name(name: str) -> str:
    """Inverse of :func:`to_native_name`."""
    if not name.startswith(NATIVE_PREFIX):
        raise ValueError(f"{name!r} is not a native MTP tensor name (expected the {NATIVE_PREFIX!r} prefix)")
    rest = name[len(NATIVE_PREFIX) :]
    return rest if rest.startswith(("fc.", "pre_fc_norm_embedding.", "pre_fc_norm_hidden.")) else "backbone." + rest


class Qwen35MTPHead(nn.Module):
    """``fc`` + the input norms + a one-layer Qwen3.5 text model; ``forward`` returns the pre-LM-head hidden state."""

    def __init__(self, text_config, *, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        if getattr(text_config, "model_type", None) not in SUPPORTED_TEXT_MODEL_TYPES:
            raise ValueError(
                f"the Qwen3.5 MTP head needs a text config of model_type in {SUPPORTED_TEXT_MODEL_TYPES}, "
                f"got {getattr(text_config, 'model_type', None)!r}"
            )
        hidden = text_config.hidden_size
        self.fc = nn.Linear(2 * hidden, hidden, bias=False)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, eps=text_config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, eps=text_config.rms_norm_eps)

        config = copy.deepcopy(text_config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        if hasattr(config, "full_attention_interval"):
            config.full_attention_interval = 1
        # The embedding table belongs to the target; keep the throwaway one this constructor builds tiny.
        config.vocab_size = 1
        config.pad_token_id = None
        config._attn_implementation = attn_implementation
        self.backbone = Qwen3_5TextModel(config)
        self.backbone.embed_tokens = None

    def forward(self, embeds: torch.Tensor, hidden: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """``embeds``/``hidden`` are ``[B, T, H]`` (token ``x[t+1]`` beside state ``h[t]``); ``position_ids`` is ``[B, T]``."""
        fused = self.fc(torch.cat([self.pre_fc_norm_embedding(embeds), self.pre_fc_norm_hidden(hidden)], dim=-1))
        return self.backbone(inputs_embeds=fused, position_ids=position_ids, use_cache=False).last_hidden_state

    def native_state_dict(self, state_dict: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """The head's tensors under the checkpoint's ``mtp.*`` names (non-persistent buffers excluded)."""
        source = self.state_dict() if state_dict is None else state_dict
        return {to_native_name(name): tensor for name, tensor in source.items() if "rotary_emb" not in name}

    def load_native(self, tensors: dict[str, torch.Tensor]) -> None:
        """Load ``mtp.*`` tensors exactly: every head parameter must be present and nothing else may be."""
        expected = {to_native_name(name) for name in self.state_dict() if "rotary_emb" not in name}
        missing = sorted(expected - set(tensors))
        unexpected = sorted(set(tensors) - expected)
        if missing or unexpected:
            raise ValueError(
                f"native MTP tensors do not match the head: missing {missing[:5]} ({len(missing)} total), "
                f"unexpected {unexpected[:5]} ({len(unexpected)} total)"
            )
        own = self.state_dict()
        for name, tensor in tensors.items():
            target = own[from_native_name(name)]
            if tuple(tensor.shape) != tuple(target.shape):
                raise ValueError(
                    f"native MTP tensor {name!r} has shape {tuple(tensor.shape)}, expected {tuple(target.shape)}"
                )
        with torch.no_grad():
            for name, tensor in tensors.items():
                own[from_native_name(name)].copy_(tensor)

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        return (p for p in self.parameters() if p.requires_grad)
