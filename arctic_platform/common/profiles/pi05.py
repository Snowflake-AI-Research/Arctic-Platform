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
"""Profile of the ``pi05`` loader (pi0.5 vision-language-action training, LoRA or full weights).

Options are ``ModelSpec`` fields the loader accepts: ``attn_implementation`` for ``attention.backend`` (sdpa or eager),
``dtype`` for ``numerics.optimization_dtype``, ``patches.peft`` for ``peft`` and ``patches.gradient_checkpointing``
for ``checkpointing.freq``, which the loader applies itself so the VLM prefix cache survives the recompute. It rejects
every other ``Patches`` wrapper and allows data parallelism only. The model has no LM head in training and no experts.
"""

from __future__ import annotations

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    """Register the ``pi05`` profile into ``registry``."""
    register_profile(
        "pi05",
        supports=[
            "attention.backend",
            "numerics.optimization_dtype",
            "peft",
            "checkpointing.freq",
        ],
        unsupported={
            "checkpointing.mode": "the loader checkpoints whole layers; it has no selective mode",
            "checkpointing.targets": "the loader checkpoints whole layers; it has no selective targets",
            "checkpointing.offload": "the loader rejects `patches.activation_offload`",
            "tiled_mlp.token_chunk_size": "the loader rejects `patches.tiled_mlp`",
            "liger": "the loader rejects `patches.liger`",
            "compile.fullgraph": "the loader rejects `patches.compile`",
            "zorro_train": "the loader rejects `patches.zorro_train`",
            "numerics.reduce_dtype": "no equivalent option",
            "numerics.fp32_parity": "this loader has no fp32_parity option",
            "numerics.fp32_residual": "this loader has no fp32_residual option; only huggingface has one",
            "numerics.row_invariant_projections": "this loader does not install the projection pad",
            "numerics.vllm_aligned": "this loader has no vllm_aligned option",
        },
        not_applicable={
            "lm_head.*": (
                "the flow-matching objective reads the action projection; the training forward has no LM head"
            ),
            "attention.sparse_mla": "neither the PaliGemma VLM nor the action expert uses sparse MLA attention",
            "numerics.fp32_routed_weighting": "the model has no routed experts",
            "numerics.fp32_kda": "the model has no KDA layers",
            "moe.*": "the model is dense: the loader rejects expert parallelism and has no expert options",
        },
        registry=registry,
    )
