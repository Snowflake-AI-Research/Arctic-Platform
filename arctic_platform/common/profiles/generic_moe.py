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

"""Profile of the ``generic_moe`` loader (Qwen3-MoE, GLM-4-MoE, MiniMax, AFMoE, Nemotron-H).

Options are ``GenericMoeOptions`` fields, or a ``ModelSpec`` field the loader accepts (``attn_implementation`` for
``attention.backend``, ``dtype`` for ``numerics.optimization_dtype``). The loader rejects the ``Patches`` wrappers.
"""

from __future__ import annotations

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    """Register the ``generic_moe`` profile into ``registry``."""
    register_profile(
        "generic_moe",
        supports=[
            "checkpointing.mode",
            "checkpointing.freq",
            "checkpointing.targets",
            "checkpointing.offload",
            "tiled_mlp.token_chunk_size",
            "lm_head.fp32",
            "lm_head.token_chunk_size",
            "lm_head.cross_entropy",
            "moe.grouped_mm",
            "moe.sonicmoe",
            "moe.comm_backend",
            "moe.comm_sms",
            "moe.comm_token_chunk",
            "moe.frozen_expert_offload",
            "moe.shard_frozen_dense",
            "moe.w8a8_experts",
            "moe.ultraep_spares",
            "moe.ultraep_ipc_symm",
            "moe.expert_replicas",
            "moe.expert_placement",
            "attention.backend",
            "numerics.reduce_dtype",
            "numerics.row_invariant_projections",
            "numerics.optimization_dtype",
        ],
        unsupported={
            "shard_dense": "the huggingface loader's option (patches.dense_shard)",
            "numerics.fp32_parity": "no fp32_parity option; see qwen3_5_moe, huggingface, glm5_next, qwen4_exp",
            "numerics.fp32_residual": "this loader has no fp32_residual option; only huggingface has one",
            "numerics.vllm_aligned": "this loader has no vllm_aligned option; only huggingface has one",
            "numerics.fp32_routed_weighting": "no fp32_routed_weighting option; see glm5_next, qwen4_exp",
            "numerics.fp32_kda": "no fp32_kda option; only glm5_next has one",
            "numerics.fp8_indexer": "no fp8_indexer option; only glm5_next has one",
            "lm_head.vocab_chunk_size": "no equivalent option",
            "liger": "the loader rejects `patches.liger`; set `lm_head.cross_entropy` to liger instead",
            "compile.fullgraph": "the loader rejects `patches.compile`",
            "peft": "the loader rejects `patches.peft`: expert adapter integration is not yet supported",
            "zorro_train": "the loader rejects `patches.zorro_train`",
        },
        not_applicable={
            "attention.sparse_mla": "no model family behind this loader uses sparse MLA attention",
        },
        registry=registry,
    )
