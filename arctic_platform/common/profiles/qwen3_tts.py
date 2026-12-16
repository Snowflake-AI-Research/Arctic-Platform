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

"""Profile of the ``qwen3_tts`` loader (supervised fine-tuning of a Qwen3-TTS-12Hz checkpoint).

Options are ``Qwen3TTSOptions`` fields, or a ``ModelSpec`` field the loader accepts: ``attn_implementation`` for
``attention.backend`` (the talker's and code predictor's attention) and ``dtype`` for ``numerics.optimization_dtype``.
The loader rejects every ``Patches`` wrapper and allows data parallelism only, so none of the memory and speed options
of the full-model loaders apply.
"""

from __future__ import annotations

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    """Register the ``qwen3_tts`` profile into ``registry``."""
    register_profile(
        "qwen3_tts",
        supports=[
            "attention.backend",
            "numerics.optimization_dtype",
        ],
        unsupported={
            "numerics.row_invariant_projections": "this loader does not install the projection pad",
            "checkpointing.mode": (
                "the loader has no activation checkpointing; it rejects `patches.gradient_checkpointing`"
            ),
            "checkpointing.freq": "the loader rejects `patches.gradient_checkpointing`",
            "checkpointing.targets": "the loader has no activation checkpointing",
            "checkpointing.offload": "the loader rejects `patches.activation_offload`",
            "tiled_mlp.token_chunk_size": "the loader rejects `patches.tiled_mlp`",
            "lm_head.fp32": "the loss upcasts the codec heads' logits itself; the loader rejects `patches.lm_head`",
            "lm_head.token_chunk_size": "the loader rejects `patches.lm_head`",
            "lm_head.cross_entropy": "the model computes its own cross-entropy over codec codes",
            "lm_head.vocab_chunk_size": "the loader rejects `patches.lm_head`",
            "numerics.reduce_dtype": "no equivalent option",
            "numerics.fp32_parity": "this loader has no fp32_parity option",
            "numerics.fp32_residual": "this loader has no fp32_residual option; only huggingface has one",
            "numerics.fp32_routed_weighting": "the model has no routed experts",
            "numerics.fp32_kda": "the model has no KDA layers",
            "liger": "the loader rejects `patches.liger`",
            "compile.fullgraph": "the loader rejects `patches.compile`",
            "peft": "the loader rejects `patches.peft`: the talker and code predictor train in full",
            "zorro_train": "the loader rejects `patches.zorro_train`",
        },
        not_applicable={
            "attention.sparse_mla": "Qwen3-TTS does not use sparse MLA attention",
            "moe.*": "the loader rejects expert parallelism and has no expert options",
        },
        registry=registry,
    )
