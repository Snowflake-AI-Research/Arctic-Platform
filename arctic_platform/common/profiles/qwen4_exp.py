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

"""Profile of the ``qwen4_exp`` loader (Qwen3.8-Flash-Next).

The loader registers ``FlashMoeOptions`` (``GenericMoeOptions`` plus ``fp32_parity`` and ``fp32_routed_weighting``),
so it extends the ``generic_moe`` profile and overrides only what differs: it supports ``numerics.fp32_parity``,
which evaluates the QSA rotary embedding, softmax probabilities, P·V product and output gate in fp32, as vLLM does,
and ``numerics.fp32_routed_weighting``, which weights the BF16 experts' fp32 down-projection accumulator before
rounding. The ``qwen4_moe`` profile (Qwen4-35B-A3B) also supports ``numerics.vllm_aligned``.
"""

from __future__ import annotations

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_profile


def register(registry: Registry) -> None:
    """Register the ``qwen4_exp`` profile into ``registry``."""
    register_profile(
        "qwen4_exp",
        extends="generic_moe",
        supports=["numerics.fp32_parity", "numerics.fp32_routed_weighting"],
        not_applicable={
            "attention.sparse_mla": "Qwen3.8-Flash-Next uses QSA attention, not sparse MLA",
        },
        registry=registry,
    )
    register_profile(
        "qwen4_moe",
        extends="qwen4_exp",
        supports=["numerics.vllm_aligned"],
        not_applicable={"attention.sparse_mla": "Qwen4-35B-A3B uses QSA attention, not sparse MLA"},
        registry=registry,
    )
