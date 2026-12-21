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

"""Options supported by the unified ``model_contract`` loader (1P builtin models and 3P plugins)."""

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    register_profile(
        "model_contract",
        supports=[
            "attention.backend",
            "checkpointing.freq",
            "lm_head.fp32",
            "lm_head.token_chunk_size",
            "moe.comm_backend",
            "numerics.optimization_dtype",
            "peft",
        ],
        unsupported={
            "attention.sparse_mla": "sparse MLA kernels are not yet exposed through the shared contract",
            "checkpointing.mode": "only full per-layer activation checkpointing is supported",
            "checkpointing.targets": "only full per-layer activation checkpointing is supported",
            "checkpointing.offload": "activation CPU offload is not yet wired in model_contract",
            "compile.fullgraph": "torch.compile patch is not supported by model_contract",
            "liger": "Liger patches are not applied to model_contract models",
            "lm_head.cross_entropy": "uses token_logprobs (vocab-tiled chunked_lm_head_logprobs on CUDA)",
            "lm_head.vocab_chunk_size": "vocab tiling is fixed automatically inside chunked_lm_head_logprobs",
            "moe.comm_sms": "uses default DeepEP/UCCL SM count; per-job tuning is not yet exposed",
            "moe.comm_token_chunk": "uses full-step dispatch rather than chunked DeepEP token windows",
            "moe.freeze_router": "router freezing is not yet wired in model_contract",
            "moe.grouped_mm": "automatically enabled on CUDA BF16/FP16 via grouped_swiglu_experts (not a toggle)",
            "moe.sonicmoe": "SonicMoE behind experts_core is planned for Day-1 contract fast paths",
            "numerics.fp32_kda": "model-specific KDA fp32 option is outside the shared contract",
            "numerics.fp32_parity": "contract models control fp32 numerics via mark(..., dtype='fp32')",
            "numerics.fp32_residual": "contract models control residual precision directly",
            "numerics.fp32_routed_weighting": "contract MoE modules control routing-weight precision directly",
            "numerics.reduce_dtype": "gradient reduction dtype is controlled by DeepSpeed config",
            "numerics.row_invariant_projections": "projection padding is not yet wired in model_contract",
            "tiled_mlp.token_chunk_size": "tiled MLP chunking is not yet wired in model_contract",
            "zorro_train": "ZoRRo Train attention patching is not supported by model_contract",
        },
        registry=registry,
    )
