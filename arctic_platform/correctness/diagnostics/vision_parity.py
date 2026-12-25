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

# !/usr/bin/env python3
"""Where the trainer's and the sampler's vision paths part, stage by stage.

Stage 0 compares what each side feeds its vision tower and language model: pixel values, ``image_grid_thw``,
placeholder ids, prompt ids, M-RoPE position ids and ``rope_deltas``. Stage 1 runs the same pixel tensor through
both towers and through the trainer's tower in fp32 (TF32 off) and compares every stage's output.

The trainer side is Arctic's own path: the Transformers tower with Arctic's vision hooks, Arctic's
``mrope_position_ids``. The sampler side is vLLM's own code (``Qwen3_VisionTransformer``, its M-RoPE positions).
When vLLM cannot run here the JSON says so under ``"sampler"`` and every sampler number is ``null``: the trainer's
numbers are never put in their place. Diagnostic results are not canonical verdicts.

Stage 2 (``vision_swap``) swaps encoders and LMs: encoder {trainer, sampler} x LM {trainer, sampler} on the same
fixed continuation tokens.

Usage: ``python -m arctic_platform.correctness.diagnostics.vision_parity --stage 0|1|2 --model tiny|<hf-id>
--images <dir> [--prompt-turns N] [--packed] [--rungs a,b,c,d,e,f,g] [--text-prompts <jsonl>]
[--continuation-tokens N] [--seed S] [--device cpu|cuda] --json <out.json>``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

import torch

from arctic_platform.common.packing.mrope import mrope_position_ids as _ORIGINAL_MROPE
from arctic_platform.correctness.diagnostics.vision_metrics import compare
from arctic_platform.correctness.diagnostics.vision_metrics import is_nonfinite
from arctic_platform.correctness.diagnostics.vision_metrics import max_ulp

RUNGS = ("a", "b", "c", "d", "e", "f", "g")
DEFAULT_RUNGS = ("a",)
# Rung e's sampler ViT attention backend: the ``mm_encoder_attn_backend`` an ARCTIC_FP32_VISION user must set (vLLM's
# CUDA default, FLASH_ATTN, has no fp32 path and the switch refuses it). TORCH_SDPA is the default: it is true fp32,
# as the trainer's fp32 tower (Transformers' sdpa) is, so both towers' attention precision is fp32. TRITON_ATTN runs
# its fp32 tl.dot in TF32 on CUDA (Triton's default); measure it with --sampler-vit-backend TRITON_ATTN.
SAMPLER_VIT_BACKENDS = ("TORCH_SDPA", "TRITON_ATTN")
DEFAULT_SAMPLER_VIT_BACKEND = "TORCH_SDPA"


def sampler_vit_backend(args) -> Optional[str]:
    """The ``mm_encoder_attn_backend`` every sampler tower of the probe is built with: under rung e the configured
    fp32 one (``--sampler-vit-backend``), else None (the platform's default, as the shipped bf16 sampler)."""
    if "e" not in (getattr(args, "rungs", None) or ()):
        return None
    return getattr(args, "sampler_vit_backend", None) or DEFAULT_SAMPLER_VIT_BACKEND


# The ladder's rungs. a (table-dtype position interpolation) is on by default, as in Arctic's loader, and
# means the loader's table-dtype hook in every stage; f is the vLLM-exact position-embedding form (opt-in, stages 1 and 2; it replaces
# the loader's table-dtype hook on the trainer); b, c and e are opt-in trainer-side switches the probe applies (c: the trainer's
# attention runs vLLM's ViT op; e: fp32 tower; the fp32 reference is never pinned); d is the sampler-side switch
# to vLLM's batch-invariant kernels (stage 1 with vLLM's tower only; refused where that tower cannot run).
RUNG_NAMES = {
    "a": "position-table interpolation in the table dtype (the loader's table-dtype hook)",
    "b": "normalisation match",
    "c": "pinned attention backend (the trainer's attention runs vLLM's ViT kernel for the sampler's backend)",
    "d": "batch-invariant kernels on the sampler (vLLM's VLLM_BATCH_INVARIANT mode)",
    "e": (
        "fp32 vision tower as shipped (trainer: fp32_vision; sampler: built in bf16 like the engine with the fp32 "
        "mm_encoder_attn_backend a user sets (config.sampler_vit_backend), then the ARCTIC_FP32_VISION cast; no "
        "attention pin, Triton's fp32 dot default: see attn_precision_*)"
    ),
    "f": (
        "vLLM's position-embedding form (fast_pos_embed_interpolate: on CUDA with Triton the trainer runs a port of "
        "vLLM's _bilinear_pos_embed_kernel, else vLLM's native torch form)"
    ),
    "g": (
        "rotary as vLLM: the trainer's vision rotary uses vLLM's fp32 inv_freq and cos/sin table cast to the tower "
        "dtype, and vLLM's rotation op (CUDA: vllm_flash_attn's fused Triton rotary, refused by name if absent; "
        "CPU: ApplyRotaryEmb.forward_static); see config.rotary"
    ),
}
# What each rung does in each stage, written into the JSON so a cell says what its rungs changed.
RUNG_EFFECT = {
    0: {
        "b": "the trainer's pixels are vLLM's raw patches normalised with FusedMMInputNorm's fp32 affine form",
        "d": "none: no stage-0 field (pixels, grids, ids, positions) runs a sampler kernel",
        "e": "none: the tower dtype does not enter stage 0",
        "f": "none: the position embeddings do not enter stage 0",
        "g": "none: the rotary does not enter stage 0",
    },
    1: {
        "b": (
            "none: rung b is a stage-0 switch; in stage 1 both towers and the fp32 reference get the same pixel "
            "tensor (the trainer's, rounded to bf16), so rung b cannot change a stage-1 number"
        ),
        "d": "vLLM's batch-invariant kernels on for the sampler tower (turned on after the trainer side ran)",
        "a": "the loader's table-dtype position interpolation hook on the trainer, as Arctic's loader applies it",
        "f": (
            "the trainer's position embeddings are vLLM's fast_pos_embed_interpolate in the form named by "
            "config.pos_embed (native without Triton / CUDA; on CUDA triton_port, the port of vLLM 0.35.0's "
            "_bilinear_pos_embed_kernel, refused by name if it cannot run); replaces the loader's table-dtype hook"
        ),
        "c": "every trainer attention module runs vLLM's ViT op for the backend vLLM's tower picks (config.attn_pin)",
        "g": (
            "the trainer's rotary cos/sin are vLLM's table (fp32 inv_freq, 8192-position cache cast to the tower "
            "dtype) at the trainer's positions, and its q/k rotation is vLLM's op (config.rotary); the fp32 "
            "reference keeps Transformers' rotary"
        ),
        "e": (
            "the trainer and vLLM's tower in fp32 as the shipped options run them: the trainer's tower cast by "
            "fp32_vision (its own attention, not pinned), vLLM's tower built in bf16 as the engine builds it and then "
            "cast by the shipped ARCTIC_FP32_VISION function (rotary cache rebuilt in fp32), with the fp32 ViT "
            "backend a user sets as mm_encoder_attn_backend (config.sampler_vit_backend, default TORCH_SDPA: true "
            "fp32; TRITON_ATTN runs its fp32 tl.dot in Triton's default, TF32 on CUDA); the precision each side ran "
            "is config.attn_precision_*"
        ),
    },
    2: {
        "b": (
            "the trainer's pixels are vLLM's raw patches normalised as vLLM's engine normalises them on this device "
            "(stage 0's rung b) for the TRAINER tower only; the sampler encodes the images itself (its own processor and "
            "normalisation), so rung b changes enc_trainer, not enc_sampler"
        ),
        "d": "refused: batch-invariant sampler kernels are not wired into stage 2 (its rungs change the trainer only)",
        "a": "the loader's table-dtype position interpolation hook on the trainer tower, as Arctic's loader applies it",
        "c": (
            "the trainer tower's attention runs vLLM's ViT op for the backend vLLM picks for its dtype "
            "(config.attn_pin, stage 1's apply_attention_pin); the sampler is unchanged"
        ),
        "e": (
            "both vision towers in fp32, the LMs bf16, as stage 1's rung e and the shipped options: the trainer "
            "tower through fp32_vision (attention not pinned), the sampler's through ARCTIC_FP32_VISION=1 (its "
            "engine's tower; the rebuilt tower is built in bf16 and cast by the same function, as stage 1's), both "
            "with the configured mm_encoder_attn_backend (config.sampler_vit_backend); no TRITON_F32_DEFAULT "
            "(config.sampler_env, config.dtype_*_tower, config.attn_precision_sampler)"
        ),
        "f": (
            "the trainer tower's position embeddings are vLLM's fast_pos_embed_interpolate (stage 1's apply_rung_f, "
            "config.pos_embed); replaces the loader's table-dtype hook"
        ),
        "g": (
            "the trainer tower's rotary is vLLM's (stage 1's vision_rotary.apply_rung_g, config.rotary); the sampler "
            "is unchanged"
        ),
    },
}
# Model names of the tiny random config. "tiny-deepstack" names the same config (it has a deepstack merger after
# block 1), so cells that say which tiny variant they mean load what the "tiny" cells load.
TINY_MODELS = ("tiny", "tiny-deepstack")


def is_tiny(model: str) -> bool:
    return model in TINY_MODELS


VLLM_VERSION = "0.35.0"
TINY_SEED = 0
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# Token ids of the tiny model's synthetic prompts (its vocabulary has no tokenizer).
TINY_VOCAB = 512
TINY_IMAGE_TOKEN = 500
TINY_VIDEO_TOKEN = 501
TINY_VISION_START = 502
TINY_VISION_END = 503


def tensor_metrics(candidate: torch.Tensor, reference: torch.Tensor) -> Dict[str, Optional[float]]:
    """The metric set M: ``{"rel_l2", "cos_min", "cos_p1", "bits_diff_frac", "max_abs"}`` (see ``vision_metrics``)."""
    return compare(candidate, reference)


def dtype_name(dtype: torch.dtype) -> str:
    """``"bfloat16"``, ``"float32"``: the dtype's name without the ``torch.`` prefix."""
    return str(dtype).replace("torch.", "")


def _vllm_config_context(device: str = "cpu"):
    """vLLM's own modules (its CustomOps) are built inside a default ``VllmConfig`` when vllm is importable."""
    import contextlib

    try:
        from vllm.config import DeviceConfig
        from vllm.config import VllmConfig
        from vllm.config import set_current_vllm_config
    except ImportError:
        return contextlib.nullcontext()
    # The normalisation module is built on the CPU (or on CUDA for forward_cuda); without a device vLLM cannot infer
    # one on a CPU host.
    return set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device=device)))


class ProbeRefusal(RuntimeError):
    """A cell the probe does not measure, named so the JSON and the exit code say which."""


# --------------------------------------------------------------------------------------------- configuration


def tiny_config():
    """A tiny random Qwen3-VL config: vision head_dim 72 (hidden 144, 2 heads), deepstack after block 1."""
    from transformers import Qwen3VLConfig

    vision = {
        "depth": 3,
        "hidden_size": 144,
        "num_heads": 2,
        "intermediate_size": 288,
        "hidden_act": "gelu_pytorch_tanh",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "out_hidden_size": 64,
        "num_position_embeddings": 64,
        "deepstack_visual_indexes": [1],
    }
    text = {
        "vocab_size": TINY_VOCAB,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        # The default head_dim keeps the config's default mrope_section consistent; the text model never runs.
        "head_dim": 128,
        "max_position_embeddings": 4096,
    }
    config = Qwen3VLConfig(
        vision_config=vision,
        text_config=text,
        image_token_id=TINY_IMAGE_TOKEN,
        video_token_id=TINY_VIDEO_TOKEN,
        vision_start_token_id=TINY_VISION_START,
        vision_end_token_id=TINY_VISION_END,
    )
    for sub in (config, config.vision_config, config.text_config):
        sub._attn_implementation = "sdpa"
    return config


def model_config(model: str):
    if is_tiny(model):
        return tiny_config()
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(model)
    except (OSError, ValueError) as error:
        raise ProbeRefusal(f"could not load the config of {model!r} ({type(error).__name__})") from None
    if getattr(config, "vision_config", None) is None:
        raise ProbeRefusal(f"{model!r} ({config.model_type}) has no vision tower")
    return config


# ----------------------------------------------------------------------------------------------------- inputs


def load_images(directory: str) -> List[Any]:
    from PIL import Image

    path = Path(directory)
    if not path.is_dir():
        raise ProbeRefusal(f"--images {directory} is not a directory")
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ProbeRefusal(f"--images {directory} holds no image ({', '.join(IMAGE_SUFFIXES)})")
    images = []
    for p in files:
        image = Image.open(p).convert("RGB")
        image._probe_bytes = p.read_bytes()  # the trainer side takes the encoded bytes, as Arctic's batches do
        images.append(image)
    return images


def _image_processor(config):
    """Transformers' Qwen2-VL image processor with the model's patch geometry (rescale + normalise in fp32)."""
    import transformers

    vision = config.vision_config
    for name in ("Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast"):
        try:
            cls = getattr(transformers, name, None)
        except ImportError:
            continue
        if cls is None:
            continue
        try:
            return cls(
                patch_size=vision.patch_size,
                temporal_patch_size=vision.temporal_patch_size,
                merge_size=vision.spatial_merge_size,
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5],
            )
        except ImportError:
            continue
    raise ProbeRefusal("no Qwen2-VL image processor importable from transformers")


def raw_patches(config, images: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """``(raw 0-255 patches fp32, image_grid_thw, processor)``: resized and patchified, rescale and normalise off.

    This is what vLLM's processor hands its tower under ``mm_device_do_normalize`` (normalisation then runs in the
    tower's ``input_norm``).
    """
    processor = _image_processor(config)
    out = processor(images=list(images), return_tensors="pt", do_rescale=False, do_normalize=False)
    return (out["pixel_values"].to(torch.float32), out["image_grid_thw"].to(torch.long), processor)


# The two arithmetic forms of vLLM's fp32 normalisation ``x * w + b``. ``FusedMMInputNorm.forward_native`` (CPU, the
# module's semantic reference) rounds the product and then the sum; ``forward_cuda`` is a Triton kernel, and Triton
# contracts ``x * w + b`` into one FMA by default, so it rounds once. They differ in the last bit on some pixels.
NORM_FORMS = {
    "two_rounding": "fp32 round(round(x * w) + b) (FusedMMInputNorm.forward_native)",
    "fma": "fp32 round(x * w + b), one rounding (FusedMMInputNorm.forward_cuda, Triton's contracted FMA)",
}


def sampler_norm_form(device: str) -> str:
    """The form vLLM's engine runs on *device*: the Triton kernel (FMA) on CUDA, ``forward_native`` elsewhere."""
    return "fma" if device == "cuda" else "two_rounding"


def fma_fp32(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """fp32 ``x * w + b`` rounded once (an FMA), exactly, on any device.

    The fp32 product is exact in fp64 (24 + 24 bits). The fp64 sum is made round-to-odd (TwoSum gives its exact
    error; an inexact sum with an even last bit steps one ulp toward the error), and a round-to-odd fp64 value
    (53 >= 24 + 2 bits) rounds to fp32 as the exact value would: one correctly rounded result.
    """
    p = x.to(torch.float64) * w.to(torch.float64)
    q = b.to(torch.float64).expand_as(p)
    s = p + q
    bb = s - p
    err = (p - (s - bb)) + (q - bb)
    even = (s.view(torch.int64) & 1) == 0
    toward = torch.where(err > 0, torch.full_like(s, float("inf")), torch.full_like(s, float("-inf")))
    s = torch.where((err != 0) & even, torch.nextafter(s, toward), s)
    return s.to(torch.float32)


def affine_normalise(
    raw: torch.Tensor, processor, channels: int, dtype: torch.dtype, form: str = "two_rounding"
) -> torch.Tensor:
    """Rung b on the trainer: vLLM's per-channel fp32 ``x * (rescale / std) + (-mean / std)``, then the cast.

    fp32 weight and bias built the way ``FusedMMInputNorm``'s constructor builds them, applied to the
    ``(patches, C, L)`` view, in *form* (``NORM_FORMS``): ``forward_native``'s two roundings, or the single rounding
    of the CUDA kernel's FMA.
    """
    mean = torch.tensor([float(v) for v in processor.image_mean], dtype=torch.float32)
    std = torch.tensor([float(v) for v in processor.image_std], dtype=torch.float32)
    weight = float(processor.rescale_factor) / std
    bias = -mean / std
    x3 = raw.to(torch.float32).reshape(raw.shape[0], channels, -1)
    w, b = weight.view(1, channels, 1).to(x3.device), bias.view(1, channels, 1).to(x3.device)
    if form == "fma":
        out = fma_fp32(x3, w, b)
    elif form == "two_rounding":
        out = x3 * w + b
    else:
        raise ProbeRefusal(f"unknown normalisation form {form!r} (forms are {', '.join(NORM_FORMS)})")
    return out.reshape(raw.shape).to(dtype)


def trainer_media(
    model: str, config, images: Sequence[Any], rungs: Sequence[str] = DEFAULT_RUNGS, device: str = "cpu"
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """``(pixel_values fp32, image_grid_thw, how)`` the trainer's tower takes.

    For a checkpoint Arctic preprocesses with vLLM's processor (``MediaBytesProcessor``); the tiny model has no
    checkpoint, so it uses Transformers' processor with the same rescale and normalisation on the CPU. With rung b the
    trainer instead normalises the raw patches with vLLM's affine form, in the arithmetic vLLM's engine runs on
    *device* (``sampler_norm_form``).
    """
    form = sampler_norm_form(device)
    if not is_tiny(model):
        return checkpoint_trainer_media(model, config, images, rungs, form=form)
    import dataclasses
    import io

    from PIL import Image

    from arctic_platform.common.packing import media_bytes
    from arctic_platform.common.packing import media_spec

    processor = _image_processor(config)
    channels = int(config.vision_config.in_channels)

    def tiny_bytes_processor(_model_path, _kind, data: bytes, _index: int):
        """One encoded image's ``(values, grid)``, as a checkpoint's processor would give them to Arctic."""
        image = Image.open(io.BytesIO(data)).convert("RGB")
        if "b" in rungs:
            out = processor(images=[image], return_tensors="pt", do_rescale=False, do_normalize=False)
            values = affine_normalise(out["pixel_values"].to(torch.float32), processor, channels, torch.float32, form)
        else:
            out = processor(images=[image], return_tensors="pt")
            values = out["pixel_values"].to(torch.float32)
        return values, out["image_grid_thw"][0]

    # Arctic's Qwen-VL layout (the spec its Qwen-VL model types register); qwen3_vl itself is not registered.
    base = media_spec.media_spec_for(config.model_type) or media_spec.QWEN_VL_MEDIA_SPEC
    spec = dataclasses.replace(base, bytes_processor=tiny_bytes_processor, bytes_processing_check=None)
    # Arctic's own media_bytes path (MediaPreprocessor), looked up at call time, with the tiny bytes processor.
    preprocess = media_bytes.MediaPreprocessor("tiny", spec, dtype=torch.float32)
    out = preprocess({media_bytes.MEDIA_BYTES_KEYS["image"]: [_encoded(image) for image in images]})
    how = f"MediaPreprocessor + {type(processor).__name__}" + (
        f" (rung b affine normalisation, {form})" if "b" in rungs else ""
    )
    return (out["pixel_values"].to(torch.float32), out["image_grid_thw"].to(torch.long), how)


def _checkpoint_spec(config):
    from arctic_platform.common.packing import media_spec

    spec = media_spec.media_spec_for(config.model_type)
    if spec is None:
        raise ProbeRefusal(f"Arctic registers no media spec for model_type {config.model_type!r}")
    return spec


def checkpoint_trainer_media(
    model: str, config, images: Sequence[Any], rungs: Sequence[str], form: str = "two_rounding"
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """A checkpoint's trainer preprocessing: Arctic's own ``MediaPreprocessor`` with the model type's registered spec.

    That is the production path: it builds vLLM's processor for the checkpoint with ``mm_device_do_normalize=False``
    (normalised pixels on the CPU), exactly as a training job's media batches are made.
    """
    if "b" in rungs:
        return checkpoint_trainer_media_rung_b(model, config, images, form)
    from arctic_platform.common.packing import media_bytes

    preprocess = media_bytes.MediaPreprocessor(model, _checkpoint_spec(config), dtype=torch.float32)
    try:
        out = preprocess({media_bytes.MEDIA_BYTES_KEYS["image"]: [_encoded(image) for image in images]})
    except ImportError as error:
        raise ProbeRefusal(f"trainer preprocessing of {model!r} builds vLLM's processor, not importable ({error})")
    except OSError as error:
        # vLLM's processor reads the checkpoint's processor and tokenizer files; the type names what is missing.
        raise ProbeRefusal(
            f"vLLM's processor for {model!r} could not load its processor files ({type(error).__name__})"
        ) from None
    except Exception as error:  # noqa: BLE001 - any other failure of vLLM's config or processor is a reason
        raise ProbeRefusal(
            f"trainer preprocessing of {model!r}: vLLM's processor failed ({type(error).__name__}: {error})"
        ) from None
    how = f"MediaPreprocessor({model}) with the {config.model_type} media spec (vLLM's processor, CPU normalise)"
    return (out["pixel_values"].to(torch.float32), out["image_grid_thw"].to(torch.long), how)


def checkpoint_trainer_media_rung_b(
    model: str, config, images: Sequence[Any], form: str = "two_rounding"
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Rung b on a checkpoint: the trainer takes the raw patches vLLM's engine takes and normalises them as vLLM does.

    Arctic's ``MediaPreprocessor`` builds vLLM's processor with ``mm_device_do_normalize`` on (so it returns the
    resized raw 0-255 patches, as the sampler's engine gets them), then ``affine_normalise`` applies
    ``FusedMMInputNorm``'s fp32 ``x * (rescale / std) + (-mean / std)`` with the checkpoint's own image processor
    constants. Same arithmetic, same inputs: the trainer's normalised pixels are vLLM's bitwise, for any model whose
    processor vLLM builds.
    """
    try:
        raw, grids, processor = checkpoint_sampler_raw_patches(model, config, images)
    except ImportError as error:
        raise ProbeRefusal(f"rung b on {model!r} builds vLLM's processor, not importable ({error})") from None
    except OSError as error:
        raise ProbeRefusal(
            f"vLLM's processor for {model!r} could not load its processor files ({type(error).__name__})"
        ) from None
    except Exception as error:  # noqa: BLE001 - any failure of vLLM's config or processor is a reason
        raise ProbeRefusal(f"rung b on {model!r}: vLLM's processor failed ({type(error).__name__}: {error})") from None
    channels = int(config.vision_config.in_channels)
    values = affine_normalise(raw, processor, channels, torch.float32, form)
    how = (
        f"MediaPreprocessor({model}) with the {config.model_type} media spec, mm_device_do_normalize on (raw patches),"
        f" rung b affine normalisation ({form}) with {type(processor).__name__}'s mean, std and rescale factor"
    )
    return values, grids, how


def checkpoint_sampler_raw_patches(
    model: str, config, images: Sequence[Any]
) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """``(raw 0-255 patches fp32, image_grid_thw, image processor)`` from vLLM's own processor for the checkpoint.

    As the sampler's engine builds it: ``mm_device_do_normalize`` on (vLLM's default for the Qwen-VL family), so the
    processor returns raw patches and the tower's ``FusedMMInputNorm`` normalises them on the device. The engine's
    config differs from Arctic's ``MediaPreprocessor`` only in that flag.
    """
    from arctic_platform.common.packing import media_bytes

    class SamplerPreprocessor(media_bytes.MediaPreprocessor):
        def _built_processor(self):
            if self._processor is None:
                # Arctic's own build (its config hooks, mm_device_do_normalize off), then the engine's flag: resolved
                # by the config's own resolver (as ModelConfig(mm_device_do_normalize=True) resolves it) and the
                # processor built again from that config. No vLLM name is replaced, so nothing vLLM imports during
                # the build ever sees a stand-in for ModelConfig.
                super()._built_processor()
                from vllm.multimodal import MULTIMODAL_REGISTRY

                model_config = self._model_config
                flag = model_config._resolve_mm_device_do_normalize(True)
                model_config.multimodal_config.mm_device_do_normalize = flag
                if not model_config.multimodal_config.mm_device_do_normalize:
                    raise ProbeRefusal(
                        f"vLLM does not normalise {self.model_path!r}'s pixels on the device "
                        "(mm_device_do_normalize resolves off): no raw patches to normalise"
                    )
                self._processor = MULTIMODAL_REGISTRY.create_processor(model_config)
            return self._processor

    preprocess = SamplerPreprocessor(model, _checkpoint_spec(config), dtype=torch.float32)
    values, grids = [], []
    for index, image in enumerate(images):
        item = preprocess.process_item("image", _encoded(image), index)
        values.append(item["pixel_values"].to(torch.float32))
        grids.append(item["image_grid_thw"].reshape(-1, 3).to(torch.long))
    hf_processor = preprocess._built_processor().info.get_hf_processor()
    return torch.cat(values), torch.cat(grids), hf_processor.image_processor


def _encoded(image) -> bytes:
    """An image's original file bytes (``load_images`` keeps them), else a lossless PNG of it."""
    import io

    data = getattr(image, "_probe_bytes", None)
    if data is not None:
        return data
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def sampler_pixels(config, images: Sequence[Any], norm_class, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(pixel_values in dtype, image_grid_thw)`` as vLLM's sampler normalises them on the device.

    With ``mm_device_do_normalize`` vLLM's processor returns the resized, patchified raw 0-255 pixels; here the same
    image processor runs with rescale and normalise off, then vLLM's ``FusedMMInputNorm`` (with the processor's own
    mean, std and rescale factor, as vLLM's ``_load_norm_params`` reads them) normalises in fp32 and casts.
    """
    raw, grids, processor = raw_patches(config, images)
    return sampler_normalise(raw, processor, config, norm_class, dtype), grids


def sampler_normalise(
    raw: torch.Tensor, processor, config, norm_class, dtype: torch.dtype, device: str = "cpu"
) -> torch.Tensor:
    """vLLM's ``FusedMMInputNorm`` on the raw patches, through the path vLLM's engine runs on *device*.

    On CUDA that is ``forward_cuda`` (the Triton kernel, one FMA rounding) on the GPU; elsewhere ``forward_native``
    (two roundings). ``sampler_norm_form(device)`` names which.
    """
    with _vllm_config_context(device):
        norm = norm_class(
            image_mean=[float(v) for v in processor.image_mean],
            image_std=[float(v) for v in processor.image_std],
            rescale_factor=float(processor.rescale_factor),
            channel=int(config.vision_config.in_channels),
        )
    if sampler_norm_form(device) == "fma":
        norm = norm.to("cuda")
        with _vllm_config_context(device):
            return norm.forward_cuda(raw.to("cuda"), dtype).cpu()
    return norm.forward_native(raw, dtype)


def image_tokens(config) -> Tuple[int, int, int]:
    """``(image, vision_start, vision_end)`` token ids of the model (the tiny config carries the TINY_* ids)."""
    ids = []
    for name in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
        value = getattr(config, name, None)
        if value is None:
            raise ProbeRefusal(f"the model's config has no {name}")
        ids.append(int(value))
    return ids[0], ids[1], ids[2]


_TINY_TOKENS = (TINY_IMAGE_TOKEN, TINY_VISION_START, TINY_VISION_END)


def build_prompt(
    grids: torch.Tensor, merge_size: int, prompt_turns: int, tokens: Tuple[int, int, int] = _TINY_TOKENS
) -> List[int]:
    """Synthetic chat ids: ``prompt_turns`` user turns, images spread so later turns carry images too.

    With one turn every image is in it. With ``N`` turns the first turn is text only and the images are split, in
    order, over turns ``2..N``, so images sit in later turns and prompt order stays ``image_grid_thw`` order. Each
    image is ``grid.prod() / merge**2`` image tokens, the trainer's expansion.
    """
    pads = [[tokens[0]] * (g[0] * (g[1] // merge_size) * (g[2] // merge_size)) for g in grids.tolist()]
    return _chat(pads, prompt_turns, tokens)


def _chat(images: List[List[int]], prompt_turns: int, tokens: Tuple[int, int, int] = _TINY_TOKENS) -> List[int]:
    """The chat around each image's own tokens (``<vision_start> tokens <vision_end>``)."""
    if prompt_turns < 1:
        raise ProbeRefusal(f"--prompt-turns {prompt_turns} must be at least 1")
    turns: List[List[int]] = [[] for _ in range(prompt_turns)]
    count = len(images)
    for index, image in enumerate(images):
        turn = 0 if prompt_turns == 1 else 1 + index * (prompt_turns - 1) // count
        turns[turn].extend([tokens[1]] + list(image) + [tokens[2]])
    ids: List[int] = []
    for number, turn in enumerate(turns):
        ids.extend([10 + number, 11, 12])  # role header
        ids.extend(turn)
        ids.extend([20 + number, 21])  # text, end of turn
    ids.extend([30, 31])  # assistant header
    return ids


# ------------------------------------------------------------------------------------------- sampler status


def vllm_status(device: str, *, needs_tower: bool) -> Dict[str, Any]:
    """Whether vLLM's own code can run here, and why not."""
    try:
        import vllm
    except Exception as error:  # noqa: BLE001 - any import failure means the sampler cannot run
        return {"available": False, "reason": f"vllm is not importable ({type(error).__name__}: {error})"}
    version = getattr(vllm, "__version__", None)
    if version != VLLM_VERSION:
        return {"available": False, "reason": f"vllm {version} is installed, the probe pins {VLLM_VERSION}"}
    if needs_tower and (device != "cuda" or not torch.cuda.is_available()):
        return {
            "available": False,
            "reason": (
                "vLLM's Qwen3_VisionTransformer runs its Triton input-norm and position kernels on CUDA only; "
                f"--device {device} measures the trainer side"
            ),
        }
    return {"available": True, "reason": None}


def versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"torch": torch.__version__}
    for name in ("transformers", "vllm", "arctic_platform"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


# -------------------------------------------------------------------------------------------------- stage 0


def _arctic_mrope_position_ids():
    """Arctic's ``mrope_position_ids``, looked up at call time in the package and in its module.

    Whichever of the two names no longer holds the function this probe imported is the one in use, so a replaced
    function (a fault injected for a test) is what the trainer side runs.
    """
    from arctic_platform.common import packing
    from arctic_platform.common.packing import mrope

    for candidate in (packing.mrope_position_ids, mrope.mrope_position_ids):
        if candidate is not _ORIGINAL_MROPE:
            return candidate
    return _ORIGINAL_MROPE


def trainer_positions(
    ids: List[int], grids: torch.Tensor, merge_size: int, image_token: int = TINY_IMAGE_TOKEN
) -> Tuple[torch.Tensor, int]:
    """Arctic's ``[3, T]`` M-RoPE positions (channels 1-3 of ``mrope_position_ids``) and its rope delta."""
    from arctic_platform.common.packing.mrope import IMAGE_TOKEN_TYPE

    mrope_position_ids = _arctic_mrope_position_ids()

    types = torch.tensor([[IMAGE_TOKEN_TYPE if t == image_token else 0 for t in ids]], dtype=torch.int32)
    positions = mrope_position_ids(
        types, torch.tensor([0, len(ids)]), spatial_merge_size=merge_size, image_grid_thw=grids
    )[1:, 0, :]
    return positions, int(positions.max().item()) + 1 - len(ids)


# A vLLM source tree (its top directory, holding ``vllm/``) whose M-RoPE functions the probe runs when the vllm
# package itself is not importable. The functions are pure numpy; they are taken verbatim from the file.
VLLM_SOURCE_ENV = "ARCTIC_VLLM_SOURCE"
_QWEN3_VL = Path("vllm") / "model_executor" / "models" / "qwen3_vl.py"
_MROPE_FUNCTIONS = ("_iter_mm_grid_hw", "_get_mrope_input_positions")


def _source_class(path: Path, class_name: str, methods: Sequence[str], *, base: str = "", header: str = "", top=()):
    """A class holding only *methods* of *class_name* (and the top-level *top* names), verbatim from *path*."""
    import ast
    import textwrap

    if not path.is_file():
        raise ProbeRefusal(f"{VLLM_SOURCE_ENV} has no {path}")
    text = path.read_text()
    lines = text.splitlines()
    tree = ast.parse(text)

    def source_of(node) -> str:
        first = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
        return textwrap.dedent("\n".join(lines[first - 1 : node.end_lineno]))

    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    if cls is None:
        raise ProbeRefusal(f"{path} defines no {class_name}")
    found = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods}
    missing = [name for name in methods if name not in found]
    if missing:
        raise ProbeRefusal(f"{path} has no {class_name}.{', '.join(missing)}")
    toplevel = []
    for name in top:
        node = next(
            (
                n
                for n in tree.body
                if (isinstance(n, ast.FunctionDef) and n.name == name)
                or (isinstance(n, (ast.Assign, ast.AnnAssign)) and name in ast.unparse(n).split("=")[0])
            ),
            None,
        )
        if node is None:
            raise ProbeRefusal(f"{path} has no top-level {name}")
        toplevel.append(source_of(node))
    body = [textwrap.indent(source_of(found[name]), "    ") for name in methods]
    code = (
        "from __future__ import annotations\n"
        + header
        + "\n".join(toplevel)
        + f"\nclass {class_name}({base}):\n"
        + "\n\n".join(body)
        + "\n"
    )
    namespace: Dict[str, Any] = {}
    exec(compile(code, str(path), "exec"), namespace)  # noqa: S102 - vLLM's own source, read from the pinned tree
    return namespace[class_name]


def vllm_source_mrope(source: str):
    """``Qwen3VLForConditionalGeneration`` holding only vLLM's own two M-RoPE staticmethods, read from *source*."""
    return _source_class(
        Path(source) / _QWEN3_VL,
        "Qwen3VLForConditionalGeneration",
        _MROPE_FUNCTIONS,
        header="import numpy as np\nimport torch\n",
    )


_MM_INPUT_NORM = Path("vllm") / "model_executor" / "layers" / "fusion" / "mm_input_norm.py"
_INPUT_NORM_METHODS = ("__init__", "_unpack_2d", "_patch_size", "_unpack", "forward_native")


def vllm_source_input_norm(source: str):
    """vLLM's ``FusedMMInputNorm`` with only its constructor and ``forward_native``, read from *source*.

    ``forward_native`` is the module's declared semantic reference (fp32 ``x * weight[c] + bias[c]``, then the cast
    to the tower dtype). On CUDA vLLM runs a Triton kernel with the same fp32 formula; whether that kernel contracts
    the multiply-add into an FMA is not visible here.
    """
    return _source_class(
        Path(source) / _MM_INPUT_NORM,
        "FusedMMInputNorm",
        _INPUT_NORM_METHODS,
        base="nn.Module",
        header="import math\nfrom typing import Literal, get_args\nimport torch\nfrom torch import nn\n",
        top=("InputLayout", "_INPUT_LAYOUTS", "_validate_layout"),
    )


_PROMPT_UPDATE_HEADER = (
    "from typing import Any, Mapping, Sequence\nimport torch\n"
    "class PromptReplacement:\n"
    "    def __init__(self, modality, target, replacement):\n"
    "        self.modality, self.target, self.replacement = modality, target, replacement\n"
    "MultiModalDataItems = MultiModalKwargsItems = PromptUpdate = Any\n"
)


def vllm_source_prompt_updates(source: str):
    """vLLM's ``Qwen3VLMultiModalProcessor._get_prompt_updates``, read from *source* (its image branch is pure)."""
    return _source_class(
        Path(source) / _QWEN3_VL, "Qwen3VLMultiModalProcessor", ("_get_prompt_updates",), header=_PROMPT_UPDATE_HEADER
    )


def sampler_prompt_class():
    """``(class, where)``: vLLM's Qwen3-VL multimodal processor from the package, else from ``$ARCTIC_VLLM_SOURCE``."""
    import os

    try:
        from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

        return Qwen3VLMultiModalProcessor, "vllm package"
    except Exception:  # noqa: BLE001 - any failure of the package import falls back to the source tree
        source = os.environ.get(VLLM_SOURCE_ENV)
        if not source:
            return None, None
        return (vllm_source_prompt_updates(source), f"vllm source {Path(source) / _QWEN3_VL}")


def sampler_prompt(processor_class, config, grids: torch.Tensor, prompt_turns: int) -> List[int]:
    """The chat with each image's single image token replaced as vLLM's own prompt update replaces it.

    vLLM's ``_get_prompt_updates`` runs on stand-ins for what it reads: the image token id, the image processor's
    ``merge_size``, the config and each item's ``image_grid_thw``. Tokenizer and HF processor are not used by its
    image branch.
    """
    merge = int(config.vision_config.spatial_merge_size)
    tokens = image_tokens(config)
    info = SimpleNamespace(
        get_hf_processor=lambda **_: SimpleNamespace(image_token_id=tokens[0]),
        get_image_processor=lambda **_: SimpleNamespace(merge_size=merge),
        get_tokenizer=lambda: None,
        get_hf_config=lambda: config,
    )
    stand_in = SimpleNamespace(info=info, _expands_only_video_token=True)
    items = {"image": [{"image_grid_thw": SimpleNamespace(data=grid.clone())} for grid in grids]}
    updates = processor_class._get_prompt_updates(stand_in, None, {}, items)
    (image,) = [u for u in updates if u.modality == "image"]
    if list(image.target) != [tokens[0]]:
        raise ProbeRefusal(f"vLLM's image prompt update targets {image.target}, not the image token")
    return _chat([list(image.replacement(index)) for index in range(len(grids))], prompt_turns, tokens)


def sampler_input_norm_class():
    """``(class, where)``: vLLM's ``FusedMMInputNorm`` from the package, else from ``$ARCTIC_VLLM_SOURCE``."""
    import os

    try:
        from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

        return FusedMMInputNorm, "vllm package"
    except Exception:  # noqa: BLE001 - any failure of the package import falls back to the source tree
        source = os.environ.get(VLLM_SOURCE_ENV)
        if not source:
            return None, None
        return (vllm_source_input_norm(source), f"vllm source {Path(source) / _MM_INPUT_NORM}")


def sampler_mrope_class():
    """``(class, where)``: vLLM's Qwen3-VL model class from the package, else from ``$ARCTIC_VLLM_SOURCE``."""
    import os

    try:
        from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration, "vllm package"
    except Exception:  # noqa: BLE001 - any failure of the package import falls back to the source tree
        source = os.environ.get(VLLM_SOURCE_ENV)
        if not source:
            return None, None
        return vllm_source_mrope(source), f"vllm source {Path(source) / _QWEN3_VL}"


def sampler_positions(ids: List[int], grids: torch.Tensor, config, model_class=None) -> Tuple[torch.Tensor, int]:
    """vLLM's own ``Qwen3VLForConditionalGeneration._get_mrope_input_positions`` for the same prompt."""
    if model_class is None:
        model_class, _where = sampler_mrope_class()
    if model_class is None:
        raise ProbeRefusal("vLLM's M-RoPE positions need the vllm package or " + VLLM_SOURCE_ENV)
    features = []
    token = image_tokens(config)[0]
    starts = [i for i, t in enumerate(ids) if t == token and (i == 0 or ids[i - 1] != token)]
    for start, grid in zip(starts, grids):
        features.append(
            SimpleNamespace(
                modality="image",
                mm_position=SimpleNamespace(offset=start),
                data={"image_grid_thw": SimpleNamespace(data=grid.clone())},
            )
        )
    positions, delta = model_class._get_mrope_input_positions(
        input_tokens=list(ids), mm_features=features, config=config
    )
    return positions.to(torch.long), int(delta)


def first_diff(a: torch.Tensor, b: torch.Tensor) -> Optional[List[int]]:
    if a.shape != b.shape:
        return [-1, -1]
    where = (a != b).nonzero()
    return None if where.numel() == 0 else [int(v) for v in where[0].tolist()]


def _positions_diff(a: torch.Tensor, b: torch.Tensor) -> Optional[List[int]]:
    """First ``[channel, token]`` where two ``[3, T]`` position tensors differ (over the common length), else None."""
    n = min(a.shape[1], b.shape[1])
    head = first_diff(a[:, :n], b[:, :n])
    if head is not None:
        return head
    return None if a.shape == b.shape else [0, n]


def _nonfinite_count(values: torch.Tensor) -> int:
    """How many elements are NaN or infinite (a pixel tensor must have none)."""
    return int((~torch.isfinite(values)).sum().item())


def _rung_effects(stage: int, rungs: Sequence[str]) -> Dict[str, str]:
    """``rung -> what it does in this stage`` for the cell's rungs (``RUNG_NAMES`` where the stage adds nothing)."""
    return {r: RUNG_EFFECT[stage].get(r, RUNG_NAMES[r]) for r in rungs}


def stage0(args, config) -> Dict[str, Any]:
    images = load_images(args.images)
    merge = config.vision_config.spatial_merge_size
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ProbeRefusal("--device cuda but torch sees no CUDA device")
    pixels, grids, how = trainer_media(args.model, config, images, args.rungs, args.device)
    trainer_pixels = pixels.to(torch.bfloat16)
    form = sampler_norm_form(args.device)
    trainer_form = form if "b" in args.rungs else "processor"
    tokens = image_tokens(config)
    ids = build_prompt(grids, merge, args.prompt_turns, tokens)
    t_pos, t_delta = trainer_positions(ids, grids, merge, tokens[0])
    t_placeholders = [i for i, t in enumerate(ids) if t == tokens[0]]

    sampler = vllm_status(args.device, needs_tower=False)
    fields: Dict[str, Any] = {
        "pixel_values": {
            "equal_bf16": None,
            "max_ulp_fp32": None,
            "dtype_trainer": dtype_name(trainer_pixels.dtype),
            "dtype_sampler": None,
            "nonfinite_trainer": _nonfinite_count(pixels),
            "nonfinite_sampler": None,
            "norm_form_trainer": trainer_form,
            "norm_form_sampler": None,
            # Summary field names: strings, the form each side's code path takes on this device (the sampler's
            # is vLLM's FusedMMInputNorm path here: forward_cuda -> "fma", forward_native -> "two_rounding").
            "form_trainer": trainer_form,
            "form_sampler": sampler_norm_form(args.device),
        },
        "image_grid_thw": {"equal": None},
        "placeholder_ids": {
            "equal": None,
            "count_trainer": len(t_placeholders),
            "count_sampler": None,
            "positions_equal": None,
        },
        "prompt_ids": {"equal": None},
        "mrope_position_ids": {"equal": None, "first_diff": None},
        "rope_deltas": {"equal": None},
    }
    trainer = {
        "preprocessing": how,
        "image_grid_thw": grids.tolist(),
        "rope_delta": t_delta,
        "tokens": len(ids),
        "rungs": _rung_effects(0, args.rungs),
    }
    components: Dict[str, Optional[str]] = {
        "image_grid_thw": None,
        "pixel_values": None,
        "prompt_ids": None,
        "mrope_position_ids": None,
    }
    found = {}
    for name, lookup in (
        ("norm", sampler_input_norm_class),
        ("prompt", sampler_prompt_class),
        ("mrope", sampler_mrope_class),
    ):
        try:
            found[name] = lookup()
        except Exception as error:  # noqa: BLE001 - a failed vLLM lookup is a reason, as in vllm_status
            found[name] = (None, None)
            reason = str(error) if isinstance(error, ProbeRefusal) else f"{type(error).__name__}: {error}"
            sampler[f"{name}_reason"] = reason
    raw = None
    if any(cls is not None for cls, _ in found.values()):
        # The sampler side runs on its own: its own processing of the images, its own prompt, its own positions.
        if is_tiny(args.model):
            raw, s_grids, processor = raw_patches(config, images)
        else:
            try:
                raw, s_grids, processor = checkpoint_sampler_raw_patches(args.model, config, images)
            except ProbeRefusal:
                raise
            except Exception as error:  # noqa: BLE001 - any failure of vLLM's config or processor is a reason
                # No sampler field can be measured without vLLM's own patches: they stay null, the reason says why.
                sampler["processor_reason"] = (
                    f"vLLM's processor for {args.model!r} could not be built or run ({type(error).__name__}: {error})"
                )
    if raw is not None:
        fields["image_grid_thw"] = {"equal": bool(s_grids.shape == grids.shape and torch.equal(s_grids, grids))}
        components["image_grid_thw"] = f"{type(processor).__name__} with rescale and normalise off (raw patches)"
        sampler["image_grid_thw"] = s_grids.tolist()

        norm_class, norm_where = found["norm"]
        if norm_class is not None:
            s_fp32 = sampler_normalise(raw, processor, config, norm_class, torch.float32, args.device)
            s_bf16 = sampler_normalise(raw, processor, config, norm_class, torch.bfloat16, args.device)
            same_shape = s_bf16.shape == trainer_pixels.shape
            fields["pixel_values"] = {
                "equal_bf16": bool(same_shape and torch.equal(s_bf16, trainer_pixels)),
                "max_ulp_fp32": max_ulp(pixels, s_fp32) if same_shape else None,
                "dtype_trainer": dtype_name(trainer_pixels.dtype),
                "dtype_sampler": dtype_name(s_bf16.dtype),
                "nonfinite_trainer": _nonfinite_count(pixels),
                "nonfinite_sampler": _nonfinite_count(s_fp32),
                "norm_form_trainer": trainer_form,
                "norm_form_sampler": form,
                "form_trainer": trainer_form,
                "form_sampler": form,
            }
            if same_shape:
                sampler["pixel_values_bf16_mismatches"] = int(
                    (s_bf16.view(torch.int16) != trainer_pixels.view(torch.int16)).sum()
                )
                sampler["pixel_values_fp32_mismatches"] = int((s_fp32 != pixels).sum())
            sampler["pixel_values_elements"] = int(s_bf16.numel())
            method = "forward_cuda" if form == "fma" else "forward_native"
            components["pixel_values"] = f"FusedMMInputNorm.{method} ({norm_where}) on the raw patches"
        sampler["norm_forms"] = dict(NORM_FORMS, processor="the image processor's own fp32 (x * rescale - mean) / std")

        prompt_class, prompt_where = found["prompt"]
        s_ids: Optional[List[int]] = None
        if prompt_class is not None:
            s_ids = sampler_prompt(prompt_class, config, s_grids, args.prompt_turns)
            s_placeholders = [i for i, t in enumerate(s_ids) if t == tokens[0]]
            fields["prompt_ids"] = {"equal": s_ids == ids}
            fields["placeholder_ids"] = {
                "equal": [ids[i] for i in t_placeholders] == [s_ids[i] for i in s_placeholders],
                "count_trainer": len(t_placeholders),
                "count_sampler": len(s_placeholders),
                "positions_equal": s_placeholders == t_placeholders,
            }
            components["prompt_ids"] = f"Qwen3VLMultiModalProcessor._get_prompt_updates ({prompt_where})"

        mrope_class, mrope_where = found["mrope"]
        if mrope_class is not None and s_ids is not None:
            s_pos, s_delta = sampler_positions(s_ids, s_grids, config, mrope_class)
            diff = _positions_diff(t_pos, s_pos)
            fields["mrope_position_ids"] = {"equal": diff is None, "first_diff": diff}
            fields["rope_deltas"] = {"equal": t_delta == s_delta}
            sampler["rope_delta"] = s_delta
            components["mrope_position_ids"] = (
                f"Qwen3VLForConditionalGeneration._get_mrope_input_positions ({mrope_where})"
            )
        sampler["components"] = components
        if is_tiny(args.model):
            note = (
                "tiny model: no checkpoint, so the image processor is Transformers' (as vLLM wraps it) and the chat "
                "around each image is the probe's synthetic one; the image-token expansion and positions are vLLM's"
            )
            sampler["note"] = note
    # Say what ran: "available" is whether any of vLLM's code produced a sampler field (from the installed package
    # or from ARCTIC_VLLM_SOURCE), "ran" names those fields, "vllm_package" is whether the package itself imports.
    package = {"available": sampler.pop("available"), "reason": sampler.pop("reason")}
    ran = [name for name, where in components.items() if where is not None]
    reasons = [
        sampler[f"{name}_reason"] for name in ("processor", "norm", "prompt", "mrope") if f"{name}_reason" in sampler
    ]
    sampler = {
        "available": bool(ran),
        "reason": None if ran else (package["reason"] or "; ".join(reasons) or "no vLLM component ran"),
        "ran": ran,
        "vllm_package": package,
        **sampler,
        "components": components,
    }
    forms = {k: fields["pixel_values"][k] for k in ("form_trainer", "form_sampler")}
    return {"stage": 0, **forms, "fields": fields, "trainer": trainer, "sampler": sampler}


# -------------------------------------------------------------------------------------------------- stage 1


def trainer_tower_dtype(visual, dtype: torch.dtype):
    """The trainer tower (bf16 weights) in *dtype*; rung e (fp32) is the trainer option ``fp32_vision``'s own cast.

    Under e the frozen tower goes through ``moe.vlm.cast_frozen_vision_to_fp32``, the cast ``fp32_vision`` runs at a
    training job's first media forward (the probe holds the tower alone, so it casts it here, before any rung
    reads the tower's dtype). A trainer tower is frozen in these jobs, so its parameters are frozen first.
    """
    if dtype != torch.float32:
        return visual.to(dtype)
    from arctic_platform.model.implementations.moe.vlm import cast_frozen_vision_to_fp32

    visual.requires_grad_(False)
    try:
        cast_frozen_vision_to_fp32(visual)
    except ValueError as error:
        raise ProbeRefusal(f"rung e: the shipped fp32_vision cast refuses the trainer tower: {error}") from None
    return visual


def build_trainer_tower(config, dtype: torch.dtype, device: str, *, table_dtype_interpolation: bool = True):
    """The Transformers tower with Arctic's vision hooks, random weights from a fixed seed, rounded to bf16 once.

    The seeded fp32 init is rounded to bf16 once and then cast to *dtype*, so a fp32 tower (rung e, the reference)
    carries the same weight values as the bf16 tower and as the copy vLLM loads: only the arithmetic dtype differs.
    The three hooks are the ones ``loaders.huggingface._attach_vlm_media_support`` attaches; that function returns
    early for ``qwen3_vl`` (not in ``media_spec.QWEN_VL_MODEL_TYPES``), so they are applied here.
    """
    from transformers import Qwen3VLForConditionalGeneration

    from arctic_platform.correctness.diagnostics import vision_rotary
    from arctic_platform.model.implementations.moe.vlm import interpolate_position_embeddings_in_table_dtype
    from arctic_platform.model.implementations.moe.vlm import keep_attention_local_in
    from arctic_platform.model.implementations.moe.vlm import keep_text_varlen_kwargs_out_of

    torch.manual_seed(TINY_SEED)
    model = Qwen3VLForConditionalGeneration(config)
    visual = trainer_tower_dtype(model.model.visual.to(torch.bfloat16).to(device=device).eval(), dtype)
    # The rotary inv_freq as Arctic's training loaders leave it: fp32 (from_pretrained keeps the init's fp32 buffer),
    # not rounded by the bf16 cast above.
    vision_rotary.init_trainer_rotary_fp32(visual)
    keep_text_varlen_kwargs_out_of(visual)
    keep_attention_local_in(visual)
    if table_dtype_interpolation:  # rung a; --rungs none leaves the stock fp32-summed resampling
        interpolate_position_embeddings_in_table_dtype(visual)
    return visual


_VISUAL_PREFIXES = ("model.visual.", "visual.")


def _checkpoint_file(model: str, name: str) -> Optional[str]:
    """A local checkpoint directory's file, else the Hub file (downloaded into the HF cache), else None."""
    local = Path(model) / name
    if Path(model).is_dir():
        return str(local) if local.is_file() else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        return hf_hub_download(model, name)
    except EntryNotFoundError:
        return None


def checkpoint_visual_weights(model: str) -> Dict[str, torch.Tensor]:
    """The vision tower's tensors of a safetensors checkpoint, names relative to the tower; only their shards are read.

    The shard index tells which files hold ``model.visual.*`` (or ``visual.*``); the LM's shards are never fetched.
    """
    from safetensors import safe_open

    index_path = _checkpoint_file(model, "model.safetensors.index.json")
    if index_path is not None:
        weight_map = json.loads(Path(index_path).read_text())["weight_map"]
        shards = sorted({f for k, f in weight_map.items() if k.startswith(_VISUAL_PREFIXES)})
    else:
        shards = ["model.safetensors"]
    weights: Dict[str, torch.Tensor] = {}
    for shard in shards:
        path = _checkpoint_file(model, shard)
        if path is None:
            raise ProbeRefusal(f"{model!r} has no {shard}")
        with safe_open(path, framework="pt") as handle:
            for key in handle.keys():
                prefix = next((p for p in _VISUAL_PREFIXES if key.startswith(p)), None)
                if prefix is not None:
                    weights[key[len(prefix) :]] = handle.get_tensor(key)
    if not weights:
        raise ProbeRefusal(f"{model!r} holds no vision tower weights (model.visual.* / visual.*)")
    return weights


def checkpoint_trainer_tower(
    model: str, config, dtype: torch.dtype, device: str, *, table_dtype_interpolation: bool = True
):
    """A checkpoint's Transformers vision tower alone, its weights in bf16, with Arctic's three vision hooks.

    The tower class is the one Transformers builds for the config (the full model is made on the meta device only to
    find it, so no LM weight is allocated or read). The hooks come from the loader's own ``_attach_vlm_media_support``
    (what every Arctic VLM load runs), applied to the meta skeleton holding the real tower; a model type the loader
    gives no media support refuses.
    """
    from transformers import AutoModelForImageTextToText

    from arctic_platform.correctness.diagnostics import vision_rotary
    from arctic_platform.model.implementations.moe.vlm import get_vision_encoder
    from arctic_platform.model.loaders.huggingface import _attach_vlm_media_support

    with torch.device("meta"):
        skeleton = AutoModelForImageTextToText.from_config(config)
    meta_visual = get_vision_encoder(skeleton)
    if meta_visual is None:
        raise ProbeRefusal(f"Arctic finds no vision encoder in {type(skeleton).__name__}")
    visual = type(meta_visual)._from_config(config.vision_config)
    missing, unexpected = visual.load_state_dict(checkpoint_visual_weights(model), strict=False)
    if missing or unexpected:
        raise ProbeRefusal(
            f"{model!r}'s vision weights do not fit {type(visual).__name__}: missing {missing[:3]}, "
            f"unexpected {unexpected[:3]}"
        )
    visual = trainer_tower_dtype(visual.to(torch.bfloat16).to(device=device).eval(), dtype)
    vision_rotary.init_trainer_rotary_fp32(visual)  # fp32, as the training loaders leave it (see build_trainer_tower)
    # The loader's own attach function, run on the skeleton with the real tower in the encoder's place.
    (path,) = [name for name, module in skeleton.named_modules() if module is meta_visual]
    parent_name, _, attr = path.rpartition(".")
    setattr(skeleton.get_submodule(parent_name) if parent_name else skeleton, attr, visual)
    _attach_vlm_media_support(skeleton)
    if get_vision_encoder(skeleton) is not visual:
        raise ProbeRefusal("the loader's vision encoder is not the tower the probe loaded")
    if not table_dtype_interpolation:  # --rungs none: drop the loader's table-dtype resampling hook again
        for key, hook in list(visual._forward_pre_hooks.items()):
            if getattr(hook, "__name__", "") == "cast_interpolation_weights":
                del visual._forward_pre_hooks[key]
                visual._forward_pre_hooks_with_kwargs.pop(key, None)
    return visual


def stage_names(depth: int, deepstack: Sequence[int]) -> Dict[str, Any]:
    names: Dict[str, Any] = {
        "patch_embed": "patch_embed",
        "pos_embed": ("pre", "blocks.0"),
        "rotary": ("rotary", "blocks.0"),
        "block_0": "blocks.0",
        "block_mid": f"blocks.{depth // 2}",
        "block_last": f"blocks.{depth - 1}",
        "merger": "merger",
    }
    for k in range(len(deepstack)):
        names[f"deepstack_{k}"] = f"deepstack_merger_list.{k}"
    return names


def _first_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        return _first_tensor(value[0])
    for attr in ("last_hidden_state", "pooler_output"):
        if getattr(value, attr, None) is not None:
            return getattr(value, attr)
    raise TypeError(f"no tensor in {type(value).__name__}")


def capture_trainer(
    visual, pixels: torch.Tensor, grids: torch.Tensor, names: Dict[str, Any]
) -> Dict[str, torch.Tensor]:
    """Every stage's output of one forward of the Transformers tower, flattened to ``[tokens, features]``."""
    modules = dict(visual.named_modules())
    captured: Dict[str, torch.Tensor] = {}
    handles = []
    for stage, target in names.items():
        if isinstance(target, tuple):
            kind, module_name = target

            def pre(_module, args, kwargs, stage=stage, kind=kind):
                if kind == "pre":
                    captured[stage] = _first_tensor(args[0] if args else kwargs["hidden_states"]).detach().clone()
                else:
                    if kwargs.get("position_embeddings") is not None:
                        cos, _sin = kwargs["position_embeddings"]
                        # Transformers repeats the rotary half: cos(cat(freqs, freqs)); vLLM keeps one half.
                        cos = cos[..., : cos.shape[-1] // 2]
                    else:
                        cos = kwargs["rotary_pos_emb"].cos()
                    captured[stage] = cos.detach().clone()
                return None

            handles.append(modules[module_name].register_forward_pre_hook(pre, with_kwargs=True))
        else:

            def post(_module, _args, output, stage=stage):
                captured[stage] = _first_tensor(output).detach().clone()

            handles.append(modules[target].register_forward_hook(post))
    try:
        with torch.no_grad():
            visual(pixels.to(device=visual.patch_embed.proj.weight.device), grid_thw=grids.to(pixels.device))
    finally:
        for handle in handles:
            handle.remove()
    return {k: v.reshape(-1, v.shape[-1]) for k, v in captured.items()}


def _attn_backend(visual) -> str:
    """The backend the tower's attention ran: vLLM's pinned op's name (rung c / e), else Transformers' setting."""
    from arctic_platform.correctness.diagnostics import vision_ladder

    pinned = vision_ladder.ran_backend(visual)
    return pinned if pinned is not None else str(getattr(visual.config, "_attn_implementation", None))


def vision_ladder_precision(backend: Optional[str], dtype: torch.dtype, device: str) -> Optional[str]:
    from arctic_platform.correctness.diagnostics import vision_ladder

    return vision_ladder.attention_precision(backend, dtype, device)


def _tower_label(dtype: torch.dtype, precision: Optional[str]) -> str:
    """What the trainer tower ran, e.g. ``fp32 tower, TF32 attention`` (never fp32 attention that was TF32)."""
    return f"{dtype_name(dtype)} tower, {(precision or 'unknown-precision').upper()} attention"


def _attn_precision(visual, dtype: torch.dtype, device: str) -> Optional[str]:
    """The precision of the attention that ran: the pinned vLLM op's (rung c / e), else Transformers' own."""
    return vision_ladder_precision(_attn_backend(visual), dtype, device)


def reference_attention_kernel(reference, device: str):
    """``(context, name)``: the attention kernel the true-fp32 reference runs, forced so "true fp32" holds.

    On CUDA a Transformers ``sdpa`` tower runs inside ``sdpa_kernel(SDPBackend.MATH)``: only the math backend may run
    (flash has no fp32 path; mem-efficient is a different reduction), so the name is ``math``. ``eager`` towers need
    nothing. On CPU nothing is forced (the trainer and reference keep the same CPU dispatch) and the name says so.
    Only the reference is affected; the trainer and sampler sides stay as they are.
    """
    import contextlib

    impl = str(getattr(reference.config, "_attn_implementation", None))
    if impl == "eager":
        return contextlib.nullcontext(), "eager"
    if impl != "sdpa":
        return contextlib.nullcontext(), f"{impl} (not forced)"
    if device != "cuda":
        return contextlib.nullcontext(), "sdpa:cpu-default (not forced)"
    from torch.nn.attention import SDPBackend
    from torch.nn.attention import sdpa_kernel

    return sdpa_kernel(SDPBackend.MATH), "math"


def apply_rung_f(trainer, grids: torch.Tensor, device: str) -> Dict[str, Any]:
    """Rung f: vLLM's position embeddings on the trainer (replacing the loader's table-dtype hook), in the form vLLM runs on *device*.

    On CUDA with Triton the trainer runs ``triton_port`` (``vision_pos_embed_triton``: vLLM 0.35.0's fused kernel,
    ported, no vLLM import). Elsewhere it runs vLLM's torch form ``native`` (what vLLM itself runs without Triton);
    ``bitwise_claim`` is then None: nothing was checked against a kernel. When vLLM is importable the probe also runs
    vLLM's own kernel on the same table and records ``port_vs_vllm_bits_diff`` (a check only: the trainer's numbers
    are always the port's).
    """
    from arctic_platform.correctness.diagnostics import vision_ladder
    from arctic_platform.correctness.diagnostics import vision_pos_embed_triton as port

    table = trainer.pos_embed.weight
    if device == "cuda" and port.available(table.device):
        form = "triton_port"
        kernel = f"triton:{port.KERNEL_SOURCE}, {port.KERNEL_VERSION} (ported)"
        side, m = int(trainer.num_grid_per_side), int(trainer.config.spatial_merge_size)
        try:  # a trial launch: a port that cannot run refuses the rung by name instead of failing mid-forward
            vision_ladder.vllm_pos_embeds(table.detach(), grids.tolist(), side, m, form)
        except Exception as error:  # noqa: BLE001
            raise ProbeRefusal(
                f"rung f: the trainer cannot run the port of vLLM's position kernel ({port.KERNEL_SOURCE}, "
                f"{port.KERNEL_VERSION}) on this device ({type(error).__name__}: {error})"
            ) from None
    else:
        form = "native"
        kernel = "torch:pos_embed_interpolate_native form (vLLM 0.35.0 qwen3_vl.py:313), no Triton"
    record = vision_ladder.apply_vllm_pos_embed(trainer, form)
    record["kernel"] = kernel
    record["kernel_source"] = f"{port.KERNEL_SOURCE}, {port.KERNEL_VERSION}" if form == "triton_port" else None
    record["bitwise_claim"] = None
    record["port_vs_vllm_bits_diff"] = None
    record["port_vs_vllm_reason"] = None
    if form == "triton_port":
        record.update(
            port_vs_vllm(
                table.detach(), grids.tolist(), int(trainer.num_grid_per_side), int(trainer.config.spatial_merge_size)
            )
        )
    else:
        record["port_vs_vllm_reason"] = "the port did not run (no Triton or no CUDA): nothing to compare"
    return record


def port_vs_vllm(table: torch.Tensor, grids, side: int, m: int) -> Dict[str, Any]:
    """Probe-only check: the port against vLLM's own ``triton_pos_embed_interpolate`` on the same table.

    ``port_vs_vllm_bits_diff`` = number of elements whose bits differ; None (with the reason) when vLLM or its Triton
    kernel is not importable. Never used to fill the trainer's numbers.
    """
    from arctic_platform.correctness.diagnostics import vision_ladder

    try:
        from vllm.model_executor.models import qwen3_vl

        if not getattr(qwen3_vl, "HAS_TRITON", False):
            return {"port_vs_vllm_reason": "vLLM is importable but runs no Triton kernel here"}
        theirs = torch.cat(
            [
                qwen3_vl.triton_pos_embed_interpolate(table, int(t), int(h), int(w), side, m, table.dtype)
                for t, h, w in grids
            ],
            dim=0,
        )
    except Exception as error:  # noqa: BLE001 - no vLLM kernel: the check is absent, not filled
        return {"port_vs_vllm_reason": f"vLLM's kernel could not run ({type(error).__name__}: {error})"}
    ours = vision_ladder.vllm_pos_embeds(table, grids, side, m, "triton_port")
    if ours.shape != theirs.shape:
        return {"port_vs_vllm_reason": f"shapes differ: port {list(ours.shape)}, vLLM {list(theirs.shape)}"}
    diff = int(
        (
            ours.reshape(-1).view(torch.int16 if ours.element_size() == 2 else torch.int32)
            != theirs.reshape(-1).view(torch.int16 if theirs.element_size() == 2 else torch.int32)
        ).sum()
    )
    return {"port_vs_vllm_bits_diff": diff, "bitwise_claim": diff == 0}


def apply_attention_pin(trainer, dtype: torch.dtype, device: str, rungs: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Rungs c / e: the trainer runs vLLM's ViT attention op for the backend vLLM picks for its dtype.

    Only the trainer is pinned. The fp32 reference keeps Transformers' own attention (true fp32, TF32 off), so it is
    the same yardstick with and without c / e, and ``trainer_vs_fp32`` is not zero by construction under e.
    """
    from arctic_platform.correctness.diagnostics import vision_ladder

    vision = trainer.config
    head_dim = int(vision.hidden_size) // int(vision.num_heads)
    which = "c" if "c" in rungs else "e"
    if which == "e" and device != "cuda" and importlib.util.find_spec("vllm") is None:
        # Rung e alone pins attention only to match vLLM's tower; with no vLLM there is no tower to match (the
        # sampler is unavailable) and the trainer keeps its own attention. Rung c without vLLM still refuses.
        return None
    try:
        backend = vision_ladder.sampler_vit_backend(head_dim, dtype, device)
        record = vision_ladder.pin_attention(trainer, backend)
    except ProbeRefusal:
        raise
    except Exception as error:  # noqa: BLE001 - vLLM's op cannot be run by the trainer: refuse the rung by name
        raise ProbeRefusal(
            f"rung {which}: the trainer tower cannot run vLLM's ViT attention op ({type(error).__name__}: {error})"
        ) from None
    record["dtype"] = dtype_name(dtype)
    record["precision"] = vision_ladder.attention_precision(backend, dtype, device)
    return record


def capture_sampler_side(args, config, trainer, same_pixels, grids, names, sampler, batch_invariant):
    """``(stage outputs or None, attention backend, stage -> reason, aa_floor, rung d record)`` of vLLM's tower.

    A partly loaded vLLM tower refuses the cell (``ProbeRefusal`` from ``check_loaded``). Any other failure of vLLM's
    side becomes ``sampler["available"] = False`` with the reason, and the trainer's numbers stay.
    """
    if not sampler["available"]:
        return None, None, {}, {}, None
    try:
        from arctic_platform.correctness.diagnostics import vision_parity_vllm
    except Exception as error:  # noqa: BLE001 - an import failure is a reason, not a crash
        sampler.update(available=False, reason=f"the vLLM tower capture could not be imported ({error})")
        return None, None, {}, {}, None
    rung_d = None
    try:
        if batch_invariant:
            rung_d = vision_parity_vllm.enable_batch_invariance()
        kwargs = {"model": args.model, "batch_invariant": batch_invariant, "vit_backend": sampler_vit_backend(args)}
        out, backend, reasons = vision_parity_vllm.capture_sampler(
            trainer, config, same_pixels, grids, names, **kwargs
        )
        floor = (
            vision_parity_vllm.packed_floor(trainer, config, same_pixels, grids, names, **kwargs)
            if args.packed
            else {}
        )
    except ProbeRefusal:
        raise
    except Exception as error:  # noqa: BLE001 - vLLM's side failed: say why, keep the trainer's numbers
        sampler.update(available=False, reason=f"vLLM's tower failed ({type(error).__name__}: {error})")
        return None, None, {}, {}, rung_d
    return out, backend, reasons, floor, rung_d


def stage1(args, config) -> Dict[str, Any]:
    """Stage 1. Under rung e vLLM's tower is built in bf16, then cast by the shipped switch's own function
    (``fp32_vision.cast_vision_tower_to_fp32``; recorded as ``config.sampler_fp32``). No env var is set
    (``config.sampler_env`` is None) and the merger output is compared in fp32, before the shipped forward's cast
    back to the loaded dtype. No Triton setting is changed (``config.attn_precision_sampler``)."""
    return _stage1(args, config, None)


def sampler_tf32(vit_backend: Optional[str], ran: bool) -> Optional[Dict[str, str]]:
    """The sampler tower's matmul precision (``fp32_vision.sampler_matmul_precision``: the worker's
    ``VLLM_FLOAT32_MATMUL_PRECISION`` and its attention's); None when no sampler tower ran."""
    if not ran:
        return None
    try:
        from arctic_platform.inference.vllm.fp32_vision import sampler_matmul_precision
    except ImportError:
        return None
    return sampler_matmul_precision(vit_backend)


# What stage 1 runs on vLLM's tower under rung e: the shipped cast alone (no env var is set), and its merger output
# is compared in fp32, before the shipped forward would cast the embeddings back to the loaded dtype.
STAGE1_SAMPLER_FP32 = {
    "cast": "arctic_platform.inference.vllm.fp32_vision.cast_vision_tower_to_fp32",
    "env_set": False,
    "merger_output": "fp32, compared before the shipped forward's cast back to the loaded dtype",
}


def tf32_flags() -> Dict[str, Any]:
    """The TF32 settings in force: cuBLAS matmuls, cuDNN (the patch-embed Conv3d), and the fp32 matmul precision."""
    return {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _stage1(args, config, sampler_env: Optional[Dict[str, str]]) -> Dict[str, Any]:
    images = load_images(args.images)
    pixels, grids, _how = trainer_media(args.model, config, images, args.rungs)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ProbeRefusal("--device cuda but torch sees no CUDA device")
    vision = config.vision_config
    names = stage_names(vision.depth, getattr(vision, "deepstack_visual_indexes", None) or [])

    trainer_dtype = torch.float32 if "e" in args.rungs else torch.bfloat16
    if is_tiny(args.model):
        trainer = build_trainer_tower(config, trainer_dtype, device, table_dtype_interpolation="a" in args.rungs)
    else:
        trainer = checkpoint_trainer_tower(
            args.model, config, trainer_dtype, device, table_dtype_interpolation="a" in args.rungs
        )
    pos_embed = apply_rung_f(trainer, grids, device) if "f" in args.rungs else None
    reference = copy.deepcopy(trainer).to(torch.float32)
    from arctic_platform.correctness.diagnostics import vision_rotary

    rotary_inv_freq = vision_rotary.inv_freq_record(trainer)
    attn_pin = None
    if "c" in args.rungs:
        attn_pin = apply_attention_pin(trainer, trainer_dtype, device, args.rungs)
    # After the pin (which replaces each attention forward): g wraps whatever forward the attention now has.
    rotary = vision_rotary.apply_rung_g(trainer, grids, trainer_dtype, device) if "g" in args.rungs else None
    # No TF32 pin of the probe's own: the trainer runs under the job's settings (cuDNN TF32 on by default), and a fp32
    # trainer tower (rung e) under the shipped fp32_vision forward's (moe.vlm.fp32_vision_precision: TF32 off). The
    # true-fp32 reference runs under that same context. config.tf32 records what each side ran with.
    from arctic_platform.model.implementations.moe.vlm import fp32_vision_precision

    trainer_ctx = fp32_vision_precision(device) if trainer_dtype == torch.float32 else contextlib.nullcontext()
    # Both sides get the same pixel tensor, the bf16 pixels; a fp32 tower (the reference, rung e) gets them upcast.
    same_pixels = pixels.to(torch.bfloat16).to(device)
    with trainer_ctx:
        tf32 = {"trainer": tf32_flags()}
        out_trainer = capture_trainer(trainer, same_pixels.to(trainer_dtype), grids, names)
    if pos_embed is not None:  # rung a: the resampled position table alone (the pos_embed row adds patch_embed)
        out_trainer["pos_embed_table"] = pos_embed["last"].clone()
    ref_ctx, attn_kernel_reference = reference_attention_kernel(reference, device)
    with fp32_vision_precision(device), ref_ctx:
        tf32["reference"] = tf32_flags()
        out_fp32 = capture_trainer(reference, same_pixels.to(torch.float32), grids, names)
    if pos_embed is not None:  # the reference's forward ran the same (shared) hook after the trainer's
        out_fp32["pos_embed_table"] = pos_embed["last"].clone()
        names = {**names, "pos_embed_table": ("method", "fast_pos_embed_interpolate")}
    if attn_pin is not None:
        from arctic_platform.correctness.diagnostics import vision_ladder

        if vision_ladder.ran_backend(trainer) != attn_pin["backend"]:
            raise ProbeRefusal(f"rung c: the trainer's pinned attention did not run in every block ({attn_pin})")
    if pos_embed is not None and pos_embed["calls"] < 1:
        raise ProbeRefusal("rung f: the trainer tower's forward did not take vLLM's position-embedding path")
    vision_rotary.check_ran(trainer)

    sampler = vllm_status(device, needs_tower=True)
    batch_invariant = "d" in args.rungs
    if batch_invariant and not sampler["available"]:
        raise ProbeRefusal(
            "rung d (batch-invariant kernels on the sampler) needs vLLM's tower, which cannot run here: "
            f"{sampler['reason']}"
        )
    # Rung e: vLLM's tower is built in the trainer's dtype (fp32) and given the same pixels in it.
    sampler_pixels = same_pixels.to(trainer_dtype)
    out_sampler, sampler_backend, stage_reasons, aa_floor, rung_d = capture_sampler_side(
        args, config, trainer, sampler_pixels, grids, names, sampler, batch_invariant
    )
    if attn_pin is not None and sampler_backend is not None and sampler_backend != attn_pin["backend"]:
        raise ProbeRefusal(
            f"rung c: the trainer ran vLLM's {attn_pin['backend']} op but vLLM's tower ran {sampler_backend}"
        )

    stages: Dict[str, Any] = {}
    for stage in names:
        row: Dict[str, Any] = {"trainer_vs_fp32": compare(out_trainer[stage], out_fp32[stage])}
        row["trainer_vs_sampler"] = None
        row["sampler_vs_fp32"] = None
        if out_sampler is not None and stage in out_sampler:
            value = out_sampler[stage]
            if value.shape == out_trainer[stage].shape:
                row["trainer_vs_sampler"] = compare(out_trainer[stage], value)
                row["sampler_vs_fp32"] = compare(value, out_fp32[stage])
            else:
                row["sampler_reason"] = (
                    f"vLLM's {stage} is {list(value.shape)}, the trainer's {list(out_trainer[stage].shape)}: "
                    "not the same quantity, not compared"
                )
        else:
            row["sampler_reason"] = stage_reasons.get(stage) or sampler.get("reason") or "vLLM's tower did not run"
        stages[stage] = row
    # Rung a's own row, kept out of "stages" so the stage rows stay the ones they were: the resampled position table
    # alone, both sides (the pos_embed stage row is patch_embed + table and so also carries patch_embed's difference).
    pos_embed_table = stages.pop("pos_embed_table", None)
    aa_floor.pop("pos_embed_table", None)
    return {
        "stage": 1,
        "stages": stages,
        "pos_embed_table": pos_embed_table,
        "aa_floor": aa_floor,
        "config": {
            "attn_backend_trainer": _attn_backend(trainer),
            "attn_backend_reference": _attn_backend(reference),
            "attn_backend_sampler": sampler_backend,
            # The mm_encoder_attn_backend the sampler tower was asked for (rung e), None for the platform's default.
            "sampler_vit_backend": sampler_vit_backend(args),
            "tf32": {
                **tf32,
                "sampler": sampler_tf32(sampler_backend or sampler_vit_backend(args), out_sampler is not None),
            },
            "attn_precision_trainer": _attn_precision(trainer, trainer_dtype, device),
            "attn_precision_reference": _attn_precision(reference, torch.float32, device),
            "attn_precision_sampler": (
                vision_ladder_precision(sampler_backend, sampler_pixels.dtype, device)
                if out_sampler is not None
                else None
            ),
            "attn_pin": attn_pin,
            "sampler_env": dict(sampler_env) if sampler_env else None,
            "sampler_fp32": dict(STAGE1_SAMPLER_FP32) if "e" in args.rungs and out_sampler is not None else None,
            "attn_kernel_reference": attn_kernel_reference,
            "trainer_tower": _tower_label(trainer_dtype, _attn_precision(trainer, trainer_dtype, device)),
            "pos_embed": {k: v for k, v in (pos_embed or {}).items() if k != "last"} or None,
            "rotary": dict(rotary) if rotary is not None else None,
            "rotary_inv_freq": rotary_inv_freq,
            "dtype_trainer": dtype_name(trainer_dtype),
            "dtype_reference": dtype_name(torch.float32),
            "dtype_sampler": dtype_name(sampler_pixels.dtype) if out_sampler is not None else None,
            "rungs": list(args.rungs),
            "rung_effects": _rung_effects(1, args.rungs),
            "sampler_batch_invariant": rung_d,
            "device": device,
            "image_grid_thw": grids.tolist(),
        },
        "sampler": sampler,
    }


# --------------------------------------------------------------------------------------------------------- CLI


def parse_rungs(value: str) -> List[str]:
    """``a,b,c,d,e,f,g`` or ``none``. The default is ``a`` (which Arctic's loader always applies)."""
    if value.strip().lower() == "none":
        return []
    rungs = [r.strip() for r in value.split(",") if r.strip()]
    unknown = [r for r in rungs if r not in RUNGS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown rungs {unknown}; rungs are {','.join(RUNGS)} or none")
    return rungs


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m arctic_platform.correctness.diagnostics.vision_parity")
    p.add_argument("--stage", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--model", required=True, help="'tiny' or a Hugging Face model id")
    p.add_argument("--images", required=True, help="directory of images")
    p.add_argument("--prompt-turns", type=int, default=1)
    p.add_argument("--packed", action="store_true", help="also measure one image alone vs packed (aa_floor)")
    p.add_argument(
        "--rungs",
        type=parse_rungs,
        default=list(DEFAULT_RUNGS),
        help=(
            "comma list of a,b,c,d,e,f,g, or none (default a). a: table-dtype position resampling on the trainer; "
            "b: trainer normalises pixels as vLLM does (stages 0, 2); c: trainer attention on vLLM's ViT op (stages 1, "
            "2); d: vLLM's batch-invariant kernels on the sampler (stage 1, CUDA; stage 2 refuses it); e: both vision "
            "towers in fp32 as shipped (fp32_vision; vLLM's built in bf16, then the ARCTIC_FP32_VISION cast; stages 1, "
            "2; no attention pin, no Triton setting; precision and sampler_env recorded); f: vLLM's position-embedding form on the trainer (stages 1, 2); g: the trainer's rotary as vLLM's (stages 1, 2)"
        ),
    )
    p.add_argument(
        "--sampler-vit-backend",
        choices=SAMPLER_VIT_BACKENDS,
        default=DEFAULT_SAMPLER_VIT_BACKEND,
        help=(
            "rung e: the mm_encoder_attn_backend every vLLM tower of the probe is built with (stages 1, 2; the engine's "
            "too), as an ARCTIC_FP32_VISION user sets it (default TORCH_SDPA: true fp32, as the trainer's sdpa tower; "
            "TRITON_ATTN runs TF32 on CUDA). Off rung e the platform's default is used."
        ),
    )
    p.add_argument("--text-prompts", default=None, help="stage 2: JSONL of text-only prompts (prompt_ids or text)")
    p.add_argument(
        "--continuation-tokens", type=int, default=300, help="stage 2: fixed continuation length per prompt"
    )
    p.add_argument("--seed", type=int, default=0, help="stage 2: seed of the continuation tokens")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--json", required=True, help="output JSON path")
    return p


# Model types whose shipped trainer is Arctic's own model (with its own get_image_features), not the Transformers
# model with the HF loader's vision hooks that stages 1 and 2 load: the probe's numbers would not be that trainer's,
# so it refuses them (qwen4_exp's fp32_vision half has its own unit tests).
UNDRIVEN_TRAINER_MODEL_TYPES = {
    "qwen4_exp": "Qwen4ExpModelPrimeRL (modeling_qwen4_exp)",
    "qwen4_moe": "the qwen4_moe model (modeling_qwen4_moe)",
}


def refuse_undriven_trainer(config, stage: int) -> None:
    model_type = getattr(config, "model_type", None)
    if stage >= 1 and model_type in UNDRIVEN_TRAINER_MODEL_TYPES:
        raise ProbeRefusal(
            f"stage {stage} drives the Transformers model with the HF loader's vision hooks, but {model_type}'s "
            f"shipped trainer is Arctic's own model, {UNDRIVEN_TRAINER_MODEL_TYPES[model_type]}; the probe cannot "
            f"run that trainer"
        )


def is_shipped_refusal(error: BaseException) -> bool:
    """A ``ValueError`` raised by shipped trainer or sampler code (``arctic_platform.model`` / ``.inference``): a
    refusal of the setup the probe asked for, which the probe records as a refusal rather than a crash."""
    shipped = (
        os.sep + os.path.join("arctic_platform", "model") + os.sep,
        os.sep + os.path.join("arctic_platform", "inference") + os.sep,
    )
    trace = error.__traceback__
    last = None
    while trace is not None:
        last = trace.tb_frame.f_code.co_filename
        trace = trace.tb_next
    return last is not None and any(part in last for part in shipped)


def run(args) -> Dict[str, Any]:
    config = model_config(args.model)
    refuse_undriven_trainer(config, args.stage)
    if args.stage == 2:
        from arctic_platform.correctness.diagnostics.vision_swap import stage2

        result = stage2(args, config)
    else:
        result = stage0(args, config) if args.stage == 0 else stage1(args, config)
    return {"stage": args.stage, "model": args.model, "versions": versions(), **result}


def nonfinite_comparisons(result: Dict[str, Any]) -> List[str]:
    """``stage/pair`` of every stage-1 comparison that saw a NaN/inf element or produced a non-finite metric."""
    bad = []
    for stage, row in (result.get("stages") or {}).items():
        for pair, metrics in row.items():
            if isinstance(metrics, dict) and is_nonfinite(metrics):
                bad.append(f"{stage}/{pair}")
    for stage, metrics in (result.get("aa_floor") or {}).items():
        if isinstance(metrics, dict) and is_nonfinite(metrics):
            bad.append(f"aa_floor/{stage}")
    # Stage 2: a cell or text cell whose logprobs hold a NaN or an infinity.
    for group in ("cells", "text_cells"):
        for name, cell in (result.get(group) or {}).items():
            values = [v for row in (cell.get("logprobs") or []) for v in row]
            if any(not math.isfinite(v) for v in values):
                bad.append(f"{group}/{name}")
    pixels = (result.get("fields") or {}).get("pixel_values") or {}
    for side in ("trainer", "sampler"):
        if pixels.get(f"nonfinite_{side}"):
            bad.append(f"pixel_values/{side}")
    return bad


def main(argv: Optional[List[str]] = None) -> int:
    args = parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        result = run(args)
        code = 0
        bad = nonfinite_comparisons(result)
        if bad:
            # A non-finite metric is a failure, not a missing measurement: list where, exit nonzero.
            result["nonfinite"] = bad
            code = 1
    except ProbeRefusal as refusal:
        result = {"stage": args.stage, "model": args.model, "versions": versions(), "refused": str(refusal)}
        code = 2
    except ValueError as error:
        if not is_shipped_refusal(error):
            raise
        refused = f"the shipped code refused the setup ({error})"
        result = {"stage": args.stage, "model": args.model, "versions": versions(), "refused": refused}
        code = 2
    Path(args.json).write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
    tail = f" (refused: {result['refused']})" if code == 2 else f" (non-finite: {result['nonfinite']})" if code else ""
    print(f"vision_parity: stage {args.stage} -> {args.json}" + tail)
    return code


if __name__ == "__main__":
    # Run the importable module's main, not this __main__ copy: vision_parity_vllm / vision_swap raise
    # arctic_platform...vision_parity.ProbeRefusal, which a __main__.ProbeRefusal handler would not catch (a refusal
    # would then be reported as "vLLM's tower failed" with the cell's sampler numbers null instead of refusing it).
    from arctic_platform.correctness.diagnostics import vision_parity as _module

    sys.exit(_module.main())
