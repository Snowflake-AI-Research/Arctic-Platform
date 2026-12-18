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

"""Ensure vLLM's GatedDeltaNet ``in_proj_qkvz`` accepts separate Q/K/V/Z LoRA slices.

GatedDeltaNet's ``in_proj_qkvz`` is a 4-slice ``MergedColumnParallelLinear`` with
``output_sizes = [key_dim, key_dim, value_dim, value_dim]``. Upstream vLLM versions
before vllm#36372 listed only two entries ``["in_proj_qkv", "in_proj_z"]`` in
``packed_modules_mapping`` and hardcoded 2 packed sub-modules in
``MergedColumnParallelLinearWithLoRA``. Upgrading that legacy 2-entry mapping to
``["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z"]`` lets vLLM serve separate
``in_proj_q``, ``in_proj_k``, ``in_proj_v``, and ``in_proj_z`` adapters natively
(while ``receiver.py`` splits legacy fused ``in_proj_qkv`` adapters on sync).
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

GDN_QKVZ_PACKED_MODULES = ("in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z")
_LEGACY_GDN_QKVZ_PACKED_MODULES = ("in_proj_qkv", "in_proj_z")

_GDN_MODEL_CLASSES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "vllm.model_executor.models.qwen3_5",
        (
            "Qwen3_5ForCausalLMBase",
            "Qwen3_5ForCausalLM",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
        ),
    ),
    (
        "vllm.models.qwen4_exp",
        (
            "Qwen4ExpForCausalLM",
            "Qwen4ExpForConditionalGeneration",
        ),
    ),
)

_PATCHED = False


def _is_missing_module(error: ImportError, module_name: str) -> bool:
    return isinstance(error, ModuleNotFoundError) and (
        error.name == module_name or module_name.startswith(f"{error.name}.")
    )


def _patch_qkvz_packed_modules_mapping() -> int:
    patched = 0
    for module_name, class_names in _GDN_MODEL_CLASSES:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            if _is_missing_module(exc, module_name):
                continue
            raise
        for class_name in class_names:
            cls = getattr(module, class_name, None)
            if cls is None:
                continue
            mapping = getattr(cls, "packed_modules_mapping", None)
            if not isinstance(mapping, dict):
                continue
            current = mapping.get("in_proj_qkvz")
            if isinstance(current, (list, tuple)) and tuple(current) == _LEGACY_GDN_QKVZ_PACKED_MODULES:
                cls.packed_modules_mapping = {**mapping, "in_proj_qkvz": list(GDN_QKVZ_PACKED_MODULES)}
                patched += 1
    return patched


def _patch_merged_column_parallel_lora() -> bool:
    try:
        from vllm.lora.layers.column_parallel_linear import (
            MergedColumnParallelLinearWithLoRA,
            MergedColumnParallelLinearWithShardedLoRA,
        )
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    except ImportError:
        return False

    if not getattr(MergedColumnParallelLinearWithLoRA, "_ap_gdn_multi_slice_patched", False):
        orig_can_replace = MergedColumnParallelLinearWithLoRA.can_replace_layer.__func__

        def _can_replace_layer(
            cls: Any,
            source_layer: Any,
            lora_config: Any,
            packed_modules_list: Any,
            model_config: Any = None,
        ) -> bool:
            if (
                isinstance(source_layer, MergedColumnParallelLinear)
                and hasattr(source_layer, "output_sizes")
                and len(packed_modules_list) != len(source_layer.output_sizes)
            ):
                return False
            if orig_can_replace(cls, source_layer, lora_config, packed_modules_list, model_config):
                return True
            if (
                not getattr(lora_config, "fully_sharded_loras", False)
                and isinstance(source_layer, MergedColumnParallelLinear)
                and len(packed_modules_list) > 2
                and len(packed_modules_list) == len(getattr(source_layer, "output_sizes", ()))
            ):
                return type(source_layer) is MergedColumnParallelLinear or getattr(source_layer, "tp_size", 1) == 1
            return False

        MergedColumnParallelLinearWithLoRA.can_replace_layer = classmethod(_can_replace_layer)
        MergedColumnParallelLinearWithLoRA._ap_gdn_multi_slice_patched = True

    if not getattr(MergedColumnParallelLinearWithShardedLoRA, "_ap_gdn_multi_slice_patched", False):
        orig_slice_lora_a = MergedColumnParallelLinearWithShardedLoRA.slice_lora_a

        def _slice_lora_a(self: Any, lora_a: Any) -> Any:
            if len(lora_a) == 2:
                return orig_slice_lora_a(self, lora_a)
            output_shard_size = self.lora_a_stacked[0].shape[2]
            output_start_idx = self.tp_rank * output_shard_size
            return [
                a[output_start_idx : output_start_idx + output_shard_size, :] if a is not None else None
                for a in lora_a
            ]

        MergedColumnParallelLinearWithShardedLoRA.slice_lora_a = _slice_lora_a
        MergedColumnParallelLinearWithShardedLoRA._ap_gdn_multi_slice_patched = True

    return True


def ensure_gdn_qkv_lora() -> None:
    global _PATCHED
    if _PATCHED:
        return
    patched_classes = _patch_qkvz_packed_modules_mapping()
    _patch_merged_column_parallel_lora()
    if patched_classes:
        logger.info("Upgraded in_proj_qkvz packed_modules_mapping on %d vLLM model class(es)", patched_classes)
    _PATCHED = True
