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
"""A tiny random checkpoint in the published Cosmos3 Omni layout, for CPU tests.

The layout is the one the public Cosmos3 checkpoints use: a root ``config.json`` (``cosmos3_omni``), a root
``model.safetensors.index.json`` that maps every tensor name to its file in a subfolder, the diffusers transformer
shards under ``transformer/`` (reasoner, generation tower, sound and action weights, under the diffusers names),
the vision encoder under ``vision_encoder/``, and tokenizer files. Every key family of the public checkpoint is
present.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

HIDDEN = 32
HEAD_DIM = 8
NUM_HEADS = 4
NUM_KV_HEADS = 2
INTERMEDIATE = 48
NUM_LAYERS = 2
VOCAB = 96
LATENT_CHANNEL = 4
LATENT_PATCH = 2
PATCH_LATENT_DIM = LATENT_CHANNEL * LATENT_PATCH**2
TIME_FREQUENCY_DIM = 16
ACTION_DIM = 6
SOUND_DIM = 5
NUM_DOMAINS = 3

IMAGE_TOKEN_ID = 90
VIDEO_TOKEN_ID = 91
VISION_START_TOKEN_ID = 92
VISION_END_TOKEN_ID = 93

TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "dtype": "bfloat16",
    "head_dim": HEAD_DIM,
    "hidden_act": "silu",
    "hidden_size": HIDDEN,
    "initializer_range": 0.02,
    "intermediate_size": INTERMEDIATE,
    "max_position_embeddings": 4096,
    "model_type": "qwen3_vl_text",
    "num_attention_heads": NUM_HEADS,
    "num_hidden_layers": NUM_LAYERS,
    "num_key_value_heads": NUM_KV_HEADS,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
    "rope_theta": 5000000,
    "use_cache": True,
    "vocab_size": VOCAB,
}

VISION_CONFIG = {
    "deepstack_visual_indexes": [0],
    "depth": 2,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 16,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 24,
    "model_type": "qwen3_vl",
    "num_heads": 2,
    "num_position_embeddings": 16,
    "out_hidden_size": HIDDEN,
    "patch_size": 4,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}

ROOT_CONFIG = {
    "architectures": ["Cosmos3ForConditionalGeneration"],
    "image_token_id": IMAGE_TOKEN_ID,
    "model_type": "cosmos3_omni",
    "text_config": TEXT_CONFIG,
    "tie_word_embeddings": False,
    "transformers_version": "4.57.0.dev0",
    "video_token_id": VIDEO_TOKEN_ID,
    "vision_config": VISION_CONFIG,
    "vision_end_token_id": VISION_END_TOKEN_ID,
    "vision_start_token_id": VISION_START_TOKEN_ID,
}

TRANSFORMER_CONFIG = {
    "_class_name": "Cosmos3OmniTransformer",
    "_diffusers_version": "0.37.1",
    "action_dim": ACTION_DIM,
    "action_gen": True,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "base_fps": 24,
    "dtype": "bfloat16",
    "enable_fps_modulation": True,
    "freeze_und": False,
    "head_dim": HEAD_DIM,
    "hidden_act": "silu",
    "hidden_size": HIDDEN,
    "initializer_range": 0.02,
    "intermediate_size": INTERMEDIATE,
    "joint_attn_implementation": "two_way",
    "latent_channel": LATENT_CHANNEL,
    "latent_patch_size": LATENT_PATCH,
    "max_action_dim": ACTION_DIM,
    "max_position_embeddings": 4096,
    "model_type": "qwen3_vl_text",
    "num_attention_heads": NUM_HEADS,
    "num_embodiment_domains": NUM_DOMAINS,
    "num_hidden_layers": NUM_LAYERS,
    "num_key_value_heads": NUM_KV_HEADS,
    "patch_latent_dim": PATCH_LATENT_DIM,
    "position_embedding_type": "unified_3d_mrope",
    "qk_norm": False,
    "qk_norm_for_diffusion": True,
    "qk_norm_for_text": True,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
    "rope_theta": 5000000,
    "sound_dim": SOUND_DIM,
    "sound_gen": True,
    "sound_latent_fps": 25,
    "temporal_compression_factor_sound": 1,
    "timestep_scale": 0.001,
    "unified_3d_mrope_reset_spatial_ids": True,
    "unified_3d_mrope_temporal_modality_margin": 15000,
    "use_cache": True,
    "use_moe": True,
    "video_temporal_causal": False,
    "vocab_size": VOCAB,
}

# Per-layer tensors under their checkpoint (diffusers transformer) names: the reasoner's, then the generation tower's.
REASONER_LAYER_SHAPES = {
    "input_layernorm.weight": (HIDDEN,),
    "post_attention_layernorm.weight": (HIDDEN,),
    "mlp.gate_proj.weight": (INTERMEDIATE, HIDDEN),
    "mlp.up_proj.weight": (INTERMEDIATE, HIDDEN),
    "mlp.down_proj.weight": (HIDDEN, INTERMEDIATE),
    "self_attn.to_q.weight": (NUM_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.to_k.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.to_v.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.to_out.weight": (HIDDEN, NUM_HEADS * HEAD_DIM),
    "self_attn.norm_q.weight": (HEAD_DIM,),
    "self_attn.norm_k.weight": (HEAD_DIM,),
}
GENERATION_LAYER_SHAPES = {
    "input_layernorm_moe_gen.weight": (HIDDEN,),
    "post_attention_layernorm_moe_gen.weight": (HIDDEN,),
    "mlp_moe_gen.gate_proj.weight": (INTERMEDIATE, HIDDEN),
    "mlp_moe_gen.up_proj.weight": (INTERMEDIATE, HIDDEN),
    "mlp_moe_gen.down_proj.weight": (HIDDEN, INTERMEDIATE),
    "self_attn.add_q_proj.weight": (NUM_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.add_k_proj.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.add_v_proj.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.to_add_out.weight": (HIDDEN, NUM_HEADS * HEAD_DIM),
    "self_attn.norm_added_q.weight": (HEAD_DIM,),
    "self_attn.norm_added_k.weight": (HEAD_DIM,),
}
GENERATION_TOP_SHAPES = {
    "norm_moe_gen.weight": (HIDDEN,),
    "proj_in.weight": (HIDDEN, PATCH_LATENT_DIM),
    "proj_in.bias": (HIDDEN,),
    "proj_out.weight": (PATCH_LATENT_DIM, HIDDEN),
    "proj_out.bias": (PATCH_LATENT_DIM,),
    "time_embedder.linear_1.weight": (HIDDEN, TIME_FREQUENCY_DIM),
    "time_embedder.linear_1.bias": (HIDDEN,),
    "time_embedder.linear_2.weight": (HIDDEN, HIDDEN),
    "time_embedder.linear_2.bias": (HIDDEN,),
}
REASONER_TOP_SHAPES = {
    "embed_tokens.weight": (VOCAB, HIDDEN),
    "norm.weight": (HIDDEN,),
    "lm_head.weight": (VOCAB, HIDDEN),
}
SOUND_AND_ACTION_SHAPES = {
    "action_modality_embed": (HIDDEN,),
    "action_proj_in.bias.weight": (NUM_DOMAINS, HIDDEN),
    "action_proj_in.fc.weight": (HIDDEN, ACTION_DIM),
    "action_proj_out.bias.weight": (NUM_DOMAINS, ACTION_DIM),
    "action_proj_out.fc.weight": (ACTION_DIM, HIDDEN),
    "audio_modality_embed": (HIDDEN,),
    "audio_proj_in.bias": (HIDDEN,),
    "audio_proj_in.weight": (HIDDEN, SOUND_DIM),
    "audio_proj_out.bias": (SOUND_DIM,),
    "audio_proj_out.weight": (SOUND_DIM, HIDDEN),
}

_TOKENIZER_SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def _random(shape: tuple[int, ...], generator: torch.Generator, *, norm: bool) -> torch.Tensor:
    if norm:
        return (1.0 + 0.1 * torch.randn(shape, generator=generator)).to(torch.bfloat16)
    return (0.2 * torch.randn(shape, generator=generator)).to(torch.bfloat16)


def generation_tensor_names() -> list[str]:
    """The generation-tower tensor names of the tiny checkpoint, under their checkpoint names."""
    names = [f"layers.{layer}.{name}" for layer in range(NUM_LAYERS) for name in GENERATION_LAYER_SHAPES]
    return names + list(GENERATION_TOP_SHAPES)


def sound_and_action_tensor_names() -> list[str]:
    return list(SOUND_AND_ACTION_SHAPES)


def transformer_tensors(seed: int = 0) -> dict[str, torch.Tensor]:
    """Every tensor of the tiny diffusers transformer, under its checkpoint name."""
    generator = torch.Generator().manual_seed(seed)
    shapes: dict[str, tuple[int, ...]] = {}
    shapes.update(REASONER_TOP_SHAPES)
    for layer in range(NUM_LAYERS):
        for name, shape in {**REASONER_LAYER_SHAPES, **GENERATION_LAYER_SHAPES}.items():
            shapes[f"layers.{layer}.{name}"] = shape
    shapes.update(GENERATION_TOP_SHAPES)
    shapes.update(SOUND_AND_ACTION_SHAPES)
    return {
        name: _random(shape, generator, norm=len(shape) == 1 and "norm" in name)
        for name, shape in sorted(shapes.items())
    }


def vision_tensors(seed: int = 1) -> dict[str, torch.Tensor]:
    """The tiny vision encoder's tensors under the checkpoint's flat names (``blocks.*``, ``merger.*``, ...)."""
    from transformers import AutoConfig
    from transformers import AutoModel

    torch.manual_seed(seed)
    config = AutoConfig.for_model(**{**VISION_CONFIG, "model_type": "qwen3_vl_vision"})
    vision = AutoModel.from_config(config)
    generator = torch.Generator().manual_seed(seed)
    return {
        name: _random(tuple(tensor.shape), generator, norm=False) + tensor.detach().to(torch.bfloat16)
        for name, tensor in sorted(vision.state_dict().items())
    }


def _write_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers import models
    from tokenizers import pre_tokenizers

    vocab = {token: index for index, token in enumerate(_TOKENIZER_SPECIALS)}
    for index in range(len(vocab), VOCAB):
        vocab[f"t{index}"] = index
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
            }
        )
    )
    (path / "vocab.json").write_text(json.dumps(vocab))
    (path / "merges.txt").write_text("#version: 0.2\n")


def write_cosmos3_checkpoint(path: str | Path, *, seed: int = 0, transformer_shards: int = 2) -> Path:
    """Write the tiny checkpoint to ``path`` and return it."""
    from safetensors.torch import save_file

    root = Path(path)
    (root / "transformer").mkdir(parents=True, exist_ok=True)
    (root / "vision_encoder").mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(ROOT_CONFIG, indent=2))
    (root / "transformer" / "config.json").write_text(json.dumps(TRANSFORMER_CONFIG, indent=2))
    (root / "vision_encoder" / "config.json").write_text(json.dumps(VISION_CONFIG, indent=2))

    weight_map: dict[str, str] = {}
    transformer = transformer_tensors(seed)
    names = sorted(transformer)
    transformer_map: dict[str, str] = {}
    for shard in range(transformer_shards):
        file_name = f"diffusion_pytorch_model-{shard + 1:05d}-of-{transformer_shards:05d}.safetensors"
        part = {name: transformer[name].contiguous() for name in names[shard::transformer_shards]}
        save_file(part, str(root / "transformer" / file_name), metadata={"format": "pt"})
        for name in part:
            transformer_map[name] = file_name
            weight_map[name] = f"transformer/{file_name}"
    total = sum(tensor.numel() * tensor.element_size() for tensor in transformer.values())
    (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": transformer_map}, indent=2)
    )

    vision = vision_tensors(seed + 1)
    save_file(
        {name: tensor.contiguous() for name, tensor in vision.items()},
        str(root / "vision_encoder" / "model.safetensors"),
        metadata={"format": "pt"},
    )
    for name in vision:
        weight_map[name] = "vision_encoder/model.safetensors"
    total += sum(tensor.numel() * tensor.element_size() for tensor in vision.values())

    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2)
    )
    _write_tokenizer(root)
    return root


def write_loader_lora_adapter(
    path: str | Path, src: str | Path, *, target_modules: list[str], rank: int = 2, alpha: float = 6, seed: int = 3
) -> Path:
    """Build the model the ``cosmos3_generator`` loader builds from ``src`` with a PEFT LoRA on ``target_modules``, give
    every ``lora_B`` seeded non-zero values (so each merged weight moves), and save the adapter to ``path`` with
    ``PeftModel.save_pretrained``: a loader-trained adapter, its modules named as the training model names them."""
    from arctic_platform.model import ModelSpec
    from arctic_platform.model import build_model

    lora = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "target_modules": list(target_modules)}
    spec = ModelSpec(
        model_path_or_name=str(src),
        dtype="bfloat16",
        attn_implementation="sdpa",
        loader="cosmos3_generator",
        patches={"peft": lora},
    )
    model = build_model(spec, parallel_groups={"sp_group": None}).model
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(str(path))
    return Path(path)


# The Diffusers pipeline of the published checkpoint: model_index.json and its components. Not written by
# write_cosmos3_checkpoint (whose layout the loader tests pin); write_pipeline_components adds it.
MODEL_INDEX = {
    "_class_name": "Cosmos3OmniPipeline",
    "_diffusers_version": "0.37.1",
    "scheduler": ["diffusers", "UniPCMultistepScheduler"],
    "sound_tokenizer": [None, None],
    "text_tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "transformer": ["diffusers", "Cosmos3OmniTransformer"],
    "vae": ["diffusers", "AutoencoderKLWan"],
}


def write_pipeline_components(path: str | Path, *, seed: int = 7) -> Path:
    """Add ``model_index.json`` and its non-transformer components (``scheduler/``, ``text_tokenizer/``, ``vae/``)
    to the checkpoint at ``path`` and return it. The ``vae/`` weights are random."""
    from safetensors.torch import save_file

    root = Path(path)
    (root / "model_index.json").write_text(json.dumps(MODEL_INDEX, indent=2) + "\n")
    (root / "scheduler").mkdir(exist_ok=True)
    (root / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"_class_name": "UniPCMultistepScheduler", "num_train_timesteps": 1000, "shift": 1.0}, indent=2)
    )
    (root / "text_tokenizer").mkdir(exist_ok=True)
    _write_tokenizer(root / "text_tokenizer")
    (root / "text_tokenizer" / "chat_template.jinja").write_text("{{ messages }}\n")
    (root / "vae").mkdir(exist_ok=True)
    (root / "vae" / "config.json").write_text(
        json.dumps({"_class_name": "AutoencoderKLWan", "z_dim": LATENT_CHANNEL, "scale_factor_temporal": 4}, indent=2)
    )
    generator = torch.Generator().manual_seed(seed)
    save_file(
        {"decoder.conv_in.weight": torch.randn(8, LATENT_CHANNEL, 3, 3, 3, generator=generator)},
        str(root / "vae" / "diffusion_pytorch_model.safetensors"),
        metadata={"format": "pt"},
    )
    return root
