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

"""Profile of the ``diffusers_generator`` loader (a Diffusers Wan or Qwen-Image transformer, trained as itself).

The loader takes no options. It accepts ``ModelSpec.attn_implementation`` (``sdpa``, ``flash_attention_2`` or
``flash_attention_3``, run by Diffusers' matching backend) for ``attention.backend``, ``ModelSpec.dtype`` for ``numerics.optimization_dtype``,
``ModelSpec.patches.gradient_checkpointing`` (every block, by Diffusers' own switch) for ``checkpointing.mode`` and
``ModelSpec.patches.peft`` for ``peft``. It rejects every other ``Patches`` wrapper and allows data parallelism only.
"""

from __future__ import annotations

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    """Register the ``diffusers_generator`` profile into ``registry``."""
    register_profile(
        "diffusers_generator",
        supports=[
            "attention.backend",
            "checkpointing.mode",
            "numerics.optimization_dtype",
            "peft",
        ],
        unsupported={
            "numerics.row_invariant_projections": "this loader does not install the projection pad",
            "checkpointing.freq": "the loader checkpoints every block or none",
            "checkpointing.targets": "the loader checkpoints whole blocks",
            "checkpointing.offload": "the loader rejects `patches.activation_offload`",
            "tiled_mlp.token_chunk_size": "the loader rejects `patches.tiled_mlp`",
            "numerics.reduce_dtype": "no equivalent option",
            "numerics.fp32_parity": "this loader has no fp32_parity option",
            "numerics.fp32_residual": "this loader has no fp32_residual option; only huggingface has one",
            "liger": "the loader rejects `patches.liger`",
            "compile.fullgraph": "the loader rejects `patches.compile`",
            "zorro_train": "the loader rejects `patches.zorro_train`",
        },
        not_applicable={
            "attention.sparse_mla": "the transformers have no MLA attention",
            "lm_head.*": "the transformers have no language-model head",
            "moe.*": "the transformers have no experts",
            "numerics.fp32_routed_weighting": "the transformers have no routed experts",
            "numerics.fp32_kda": "the transformers have no KDA layers",
        },
        registry=registry,
    )
