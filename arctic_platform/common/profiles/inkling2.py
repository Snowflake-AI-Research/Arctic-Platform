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

"""Options supported by the Inkling2 text training loader."""

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    register_profile(
        "inkling2",
        extends="generic_moe",
        # lm_head.cross_entropy accepts only false: training always uses the native causal LM loss.
        supports=[
            "peft",
            "lm_head.fp32",
            "lm_head.token_chunk_size",
            "lm_head.cross_entropy",
            "numerics.vllm_aligned",
        ],
        unsupported={
            "numerics.row_invariant_projections": "this loader does not install the projection pad",
            "checkpointing.targets": "only full activation checkpointing is supported",
            "liger": "native Inkling2 causal LM loss is used",
            "moe.sonicmoe": "routed experts use grouped GEMM or the expert loop",
            "tiled_mlp.token_chunk_size": "Inkling2 has no shared experts to tile",
        },
        registry=registry,
    )
