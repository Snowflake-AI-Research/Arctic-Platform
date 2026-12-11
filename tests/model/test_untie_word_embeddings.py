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

"""Load-time untying of tied word embeddings in the Hugging Face loader. CPU only, no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from transformers import AutoModelForImageTextToText
from transformers import Qwen3_5Config
from transformers import Qwen3_5ForConditionalGeneration
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM

from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model.loaders.huggingface import untie_word_embeddings


def _save_tiny_qwen3(path: Path, *, tie_word_embeddings: bool) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen3ForCausalLM(config)
    if not tie_word_embeddings:
        with torch.no_grad():
            model.lm_head.weight.copy_(model.get_input_embeddings().weight + 0.5)
    model.save_pretrained(path, safe_serialization=True)
    return model


def _save_tiny_qwen3_5_vlm(path: Path, *, tie_word_embeddings: bool) -> Qwen3_5ForConditionalGeneration:
    torch.manual_seed(0)
    config = Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["full_attention"],
            "tie_word_embeddings": tie_word_embeddings,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 0],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
        },
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen3_5ForConditionalGeneration(config)
    model.save_pretrained(path, safe_serialization=True)
    return model


def test_load_huggingface_unties_tied_causal_lm_and_persists_through_save_reload(tmp_path):
    src_dir = tmp_path / "tied_causal"
    _save_tiny_qwen3(src_dir, tie_word_embeddings=True)

    loaded = build_model(
        ModelSpec(
            model_path_or_name=str(src_dir),
            loader="huggingface",
            dtype="float32",
            attn_implementation="eager",
            loader_options={"untie_word_embeddings": True, "fp32_parity": False},
        )
    )
    model = loaded.model
    in_w = model.get_input_embeddings().weight
    out_w = model.get_output_embeddings().weight

    assert out_w is not in_w
    assert out_w.data_ptr() != in_w.data_ptr()
    assert torch.equal(out_w, in_w)
    assert model.config.tie_word_embeddings is False

    # Re-calling tie_weights must leave the untied embeddings separate.
    model.tie_weights()
    assert model.get_output_embeddings().weight is not model.get_input_embeddings().weight

    # Backward pass produces independent gradients and updating lm_head does not mutate embed_tokens.
    input_ids = torch.tensor([[1, 2, 3, 4]])
    out = model(input_ids=input_ids, labels=input_ids)
    out.loss.backward()
    assert in_w.grad is not None
    assert out_w.grad is not None
    assert not torch.equal(in_w.grad, out_w.grad)

    with torch.no_grad():
        out_w.add_(1.25)
    assert not torch.equal(out_w, in_w)
    expected_in = in_w.detach().clone()
    expected_out = out_w.detach().clone()

    saved_dir = tmp_path / "saved_causal"
    model.save_pretrained(saved_dir, safe_serialization=True)

    saved_cfg = json.loads((saved_dir / "config.json").read_text())
    assert saved_cfg["tie_word_embeddings"] is False
    with safe_open(saved_dir / "model.safetensors", framework="pt") as f:
        keys = set(f.keys())
    assert "lm_head.weight" in keys
    assert "model.embed_tokens.weight" in keys

    reloaded_hf = AutoModelForCausalLM.from_pretrained(saved_dir, dtype=torch.float32)
    assert reloaded_hf.config.tie_word_embeddings is False
    assert reloaded_hf.get_output_embeddings().weight is not reloaded_hf.get_input_embeddings().weight
    assert torch.equal(reloaded_hf.get_input_embeddings().weight, expected_in)
    assert torch.equal(reloaded_hf.get_output_embeddings().weight, expected_out)

    # Resuming with untie_word_embeddings=True again must preserve the trained distinct lm_head.weight.
    resumed = build_model(
        ModelSpec(
            model_path_or_name=str(saved_dir),
            loader="huggingface",
            dtype="float32",
            attn_implementation="eager",
            loader_options={"untie_word_embeddings": True, "fp32_parity": False},
        )
    ).model
    assert torch.equal(resumed.get_input_embeddings().weight, expected_in)
    assert torch.equal(resumed.get_output_embeddings().weight, expected_out)


def test_load_huggingface_unties_tied_vlm_and_updates_nested_text_config(tmp_path):
    src_dir = tmp_path / "tied_vlm"
    _save_tiny_qwen3_5_vlm(src_dir, tie_word_embeddings=True)

    loaded = build_model(
        ModelSpec(
            model_path_or_name=str(src_dir),
            loader="huggingface",
            dtype="float32",
            attn_implementation="eager",
            loader_options={"untie_word_embeddings": True, "fp32_parity": False},
        )
    )
    model = loaded.model
    in_w = model.get_input_embeddings().weight
    out_w = model.get_output_embeddings().weight

    assert out_w is not in_w
    assert out_w.data_ptr() != in_w.data_ptr()
    assert torch.equal(out_w, in_w)
    assert model.config.tie_word_embeddings is False
    assert model.config.text_config.tie_word_embeddings is False

    model.tie_weights()
    assert model.get_output_embeddings().weight is not model.get_input_embeddings().weight

    with torch.no_grad():
        out_w.add_(0.75)
    expected_in = in_w.detach().clone()
    expected_out = out_w.detach().clone()

    saved_dir = tmp_path / "saved_vlm"
    model.save_pretrained(saved_dir, safe_serialization=True)

    saved_cfg = json.loads((saved_dir / "config.json").read_text())
    assert saved_cfg["tie_word_embeddings"] is False
    assert saved_cfg["text_config"]["tie_word_embeddings"] is False
    with safe_open(saved_dir / "model.safetensors", framework="pt") as f:
        keys = set(f.keys())
    assert "lm_head.weight" in keys
    assert "model.language_model.embed_tokens.weight" in keys

    reloaded = AutoModelForImageTextToText.from_pretrained(saved_dir, dtype=torch.float32)
    assert reloaded.config.tie_word_embeddings is False
    assert reloaded.config.text_config.tie_word_embeddings is False
    assert reloaded.get_output_embeddings().weight is not reloaded.get_input_embeddings().weight
    assert torch.equal(reloaded.get_input_embeddings().weight, expected_in)
    assert torch.equal(reloaded.get_output_embeddings().weight, expected_out)


def test_untie_word_embeddings_is_idempotent_on_already_untied_checkpoint(tmp_path):
    src_dir = tmp_path / "untied_causal"
    original = _save_tiny_qwen3(src_dir, tie_word_embeddings=False)
    expected_in = original.get_input_embeddings().weight.detach().clone()
    expected_out = original.get_output_embeddings().weight.detach().clone()
    assert not torch.equal(expected_in, expected_out)

    model = build_model(
        ModelSpec(
            model_path_or_name=str(src_dir),
            loader="huggingface",
            dtype="float32",
            attn_implementation="eager",
            loader_options={"untie_word_embeddings": True, "fp32_parity": False},
        )
    ).model

    assert model.get_output_embeddings().weight is not model.get_input_embeddings().weight
    assert torch.equal(model.get_input_embeddings().weight, expected_in)
    assert torch.equal(model.get_output_embeddings().weight, expected_out)
    assert untie_word_embeddings(model) is False


def test_default_loader_keeps_tied_embeddings_tied(tmp_path):
    src_dir = tmp_path / "tied_default"
    _save_tiny_qwen3(src_dir, tie_word_embeddings=True)

    model = build_model(
        ModelSpec(
            model_path_or_name=str(src_dir),
            loader="huggingface",
            dtype="float32",
            attn_implementation="eager",
            loader_options={"fp32_parity": False},
        )
    ).model

    assert model.config.tie_word_embeddings is True
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight


def test_untie_word_embeddings_rejects_text_config_override_conflict(tmp_path):
    src_dir = tmp_path / "tied_conflict"
    _save_tiny_qwen3(src_dir, tie_word_embeddings=True)

    with pytest.raises(ValueError, match="cannot be combined with text_config_overrides"):
        build_model(
            ModelSpec(
                model_path_or_name=str(src_dir),
                loader="huggingface",
                dtype="float32",
                attn_implementation="eager",
                loader_options={"untie_word_embeddings": True, "fp32_parity": False},
                text_config_overrides={"tie_word_embeddings": False},
            )
        )


def test_untie_word_embeddings_rejects_model_without_embedding_weights():
    with pytest.raises(ValueError, match="input and output embedding weights"):
        untie_word_embeddings(nn.Linear(4, 4))
