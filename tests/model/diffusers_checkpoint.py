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
"""Tiny random Wan and Qwen-Image checkpoints in the published Diffusers layout, for CPU tests.

Each is written by the real Diffusers pipeline's ``save_pretrained``, so its folders, ``model_index.json`` and tensor
names are the published ones; only the sizes are small.
"""

from __future__ import annotations

from pathlib import Path

import torch

LATENT_CHANNELS = 4


def _tokenizer(end_token: str | None, special: list[str]):
    """A character tokenizer: ``<pad>`` 0, ``</s>`` 1, then the special tokens and the printable ASCII characters."""
    from tokenizers import Regex
    from tokenizers import Tokenizer
    from tokenizers import models
    from tokenizers import pre_tokenizers
    from tokenizers import processors
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "</s>", "<unk>", *special, "\n", *(chr(code) for code in range(32, 127))]
    vocab = {word: index for index, word in enumerate(words)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    if end_token is not None:
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"$A {end_token}", special_tokens=[(end_token, vocab[end_token])]
        )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="</s>", unk_token="<unk>", padding_side="right"
    )
    if special:
        fast.add_special_tokens({"additional_special_tokens": special})
    return fast, len(words)


def write_wan(path: Path, *, ti2v: bool = False, layers: int = 2, dtype: torch.dtype = torch.float32) -> Path:
    """A tiny Wan2.1 T2V checkpoint, or with ``ti2v`` one that takes a timestep per token, as Wan2.2 TI2V 5B."""
    from diffusers import AutoencoderKLWan
    from diffusers import UniPCMultistepScheduler
    from diffusers import WanPipeline
    from diffusers import WanTransformer3DModel
    from transformers import UMT5Config
    from transformers import UMT5EncoderModel

    torch.manual_seed(0)
    tokenizer, vocab = _tokenizer("</s>", [])
    encoder = UMT5EncoderModel(
        UMT5Config(vocab_size=vocab, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, eos_token_id=1)
    )
    transformer = WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=LATENT_CHANNELS,
        out_channels=LATENT_CHANNELS,
        text_dim=16,
        freq_dim=32,
        ffn_dim=48,
        num_layers=layers,
    )
    vae = AutoencoderKLWan(
        base_dim=8,
        z_dim=LATENT_CHANNELS,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        latents_mean=[0.1, -0.2, 0.3, 0.0],
        latents_std=[1.5, 0.5, 2.0, 1.0],
    )
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0)
    pipeline = WanPipeline(
        tokenizer=tokenizer,
        text_encoder=encoder,
        vae=vae,
        scheduler=scheduler,
        transformer=transformer,
        expand_timesteps=ti2v,
    )
    pipeline.to(dtype=dtype).save_pretrained(path)
    return path


def write_qwen_image(path: Path, *, layers: int = 2, dtype: torch.dtype = torch.float32) -> Path:
    """A tiny Qwen-Image checkpoint."""
    from diffusers import AutoencoderKLQwenImage
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers import QwenImagePipeline
    from diffusers import QwenImageTransformer2DModel
    from transformers import Qwen2_5_VLConfig
    from transformers import Qwen2_5_VLForConditionalGeneration

    torch.manual_seed(0)
    tokenizer, vocab = _tokenizer(None, ["<|im_start|>", "<|im_end|>"])
    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=vocab,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            rope_parameters=dict(rope_type="default", mrope_section=[1, 1, 2], rope_theta=10000.0),
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=16,
            fullatt_block_indexes=[0],
        ),
    )
    encoder = Qwen2_5_VLForConditionalGeneration(config)
    transformer = QwenImageTransformer2DModel(
        in_channels=LATENT_CHANNELS * 4,
        out_channels=LATENT_CHANNELS,
        num_layers=layers,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(4, 6, 6),
    )
    vae = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=LATENT_CHANNELS,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        latents_mean=[0.1, -0.2, 0.3, 0.0],
        latents_std=[1.5, 0.5, 2.0, 1.0],
    )
    scheduler = FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True,
        base_shift=0.5,
        max_shift=0.9,
        base_image_seq_len=256,
        max_image_seq_len=8192,
        shift_terminal=0.02,
        time_shift_type="exponential",
    )
    pipeline = QwenImagePipeline(
        tokenizer=tokenizer, text_encoder=encoder, vae=vae, scheduler=scheduler, transformer=transformer
    )
    pipeline.to(dtype=dtype).save_pretrained(path)
    return path


WRITERS = {
    "wan": write_wan,
    "wan_ti2v": lambda path, **kwargs: write_wan(path, ti2v=True, **kwargs),
    "qwen_image": write_qwen_image,
}
# A latent each family takes, [C, T, H, W].
LATENT_SHAPES = {
    "wan": (LATENT_CHANNELS, 3, 4, 6),
    "wan_ti2v": (LATENT_CHANNELS, 3, 4, 6),
    "qwen_image": (LATENT_CHANNELS, 1, 4, 6),
}
# PEFT targets of each family's attention, as the published LoRA recipes name them.
LORA_TARGETS = {
    "wan": ["to_q", "to_k", "to_v", "to_out.0"],
    "wan_ti2v": ["to_q", "to_k", "to_v", "to_out.0"],
    "qwen_image": ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj"],
}


def spec(path: Path, *, dtype: str = "float32", lora: list[str] | None = None, attn_implementation=None, **patches):
    from arctic_platform.model import ModelSpec

    if lora is not None:
        patches["peft"] = dict(peft_type="LORA", r=2, lora_alpha=4, target_modules=lora)
    return ModelSpec(
        model_path_or_name=str(path),
        loader="diffusers_generator",
        dtype=dtype,
        attn_implementation=attn_implementation,
        patches=patches,
    )


def build(path: Path, **kwargs):
    from arctic_platform.model import build_model

    return build_model(spec(path, **kwargs)).model


def item(path: Path, kind: str, caption: str, seed: int = 0, *, cond: int = 0, shape=None) -> dict:
    """A training item with a random latent, its caption tokenized as the pipeline does."""
    from transformers import AutoTokenizer

    from arctic_platform.generation import caption_ids

    tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer")
    family = "qwen_image" if kind == "qwen_image" else "wan"
    latents = torch.randn(shape or LATENT_SHAPES[kind], generator=torch.Generator().manual_seed(seed))
    ids = torch.tensor(caption_ids(family, tokenizer, caption))
    return {"input_ids": ids, "latents": latents, "num_cond_frames": cond}
