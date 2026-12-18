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

"""Profile of the ``cosmos3_generator`` loader (the Cosmos3 reasoner with its generation tower attached).

The loader's one option, ``loader_options.trainable_keys``, trains only the parameters whose name contains one of its
keys (the generation tower, for the vision SFT recipe's keys) and freezes the rest; it is not a registry option. It
accepts ``ModelSpec.attn_implementation`` for ``attention.backend`` (the reasoner's own forward; the generation
forward's two-tower attention runs flash-attention varlen for CUDA fp16/bf16 (required), dense otherwise),
``ModelSpec.dtype`` for ``numerics.optimization_dtype`` and ``ModelSpec.patches.peft`` for ``peft`` (adapters on
reasoner or generation-tower modules, by module name). It rejects every other ``Patches`` wrapper and allows data
parallelism only.
"""

from __future__ import annotations

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    """Register the ``cosmos3_generator`` profile into ``registry``."""
    register_profile(
        "cosmos3_generator",
        supports=[
            "attention.backend",
            "numerics.optimization_dtype",
            "peft",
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
            "lm_head.fp32": "the loader rejects `patches.lm_head`",
            "lm_head.token_chunk_size": "the loader rejects `patches.lm_head`",
            "lm_head.cross_entropy": "the loader has no fused cross-entropy option",
            "lm_head.vocab_chunk_size": "the loader rejects `patches.lm_head`",
            "numerics.reduce_dtype": "no equivalent option",
            "numerics.fp32_parity": "this loader has no fp32_parity option",
            "numerics.fp32_residual": "this loader has no fp32_residual option; only huggingface has one",
            "numerics.fp32_routed_weighting": "the reasoner and the generation tower have no routed experts here",
            "numerics.fp32_kda": "the model has no KDA layers",
            "liger": "the loader rejects `patches.liger`",
            "compile.fullgraph": "the loader rejects `patches.compile`",
            "zorro_train": "the loader rejects `patches.zorro_train`",
        },
        not_applicable={
            "attention.sparse_mla": "Cosmos3 does not use sparse MLA attention",
            "moe.*": "the loader rejects expert parallelism and has no expert options",
        },
        registry=registry,
    )
