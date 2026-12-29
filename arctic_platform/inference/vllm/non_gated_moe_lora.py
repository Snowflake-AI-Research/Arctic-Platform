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

"""A PEFT 3D-format LoRA adapter on a non-gated MoE's routed experts (Nemotron-H), served whole.

With ``enable_mixed_moe_lora_format``, vLLM converts a 3D-format expert adapter (``target_parameters``) to its
per-expert 2D layout in ``LoRAModelManager._convert_3d_to_2d_moe_lora``. It splits the first projection's ``lora_B``
into gate and up halves, as for a gated MoE. A non-gated MoE's experts have no gate, and their single first-projection
slice takes only the first half: the update of the second half of the up projection's outputs is lost. Here a
non-gated MoE's first projection keeps the whole ``lora_B``.
"""

from __future__ import annotations

from typing import Any
from typing import Callable

_PATCHED = False


def convert_non_gated(original: Callable[..., None]) -> Callable[..., None]:
    """``_convert_3d_to_2d_moe_lora`` that keeps a non-gated MoE's up projection whole; ``original`` otherwise."""

    def convert(self: Any, lora_model: Any, module: Any, module_name: str) -> None:
        if not getattr(self, "_is_non_gated_moe", False):
            return original(self, lora_model, module, module_name)
        up = self._get_lora_layer_weights(lora_model, module_name + ".base_layer")
        down = self._get_lora_layer_weights(lora_model, module_name)
        if up is None or down is None:
            return None
        start = module.ep_rank * module.local_num_experts
        end = start + module.local_num_experts
        experts = module.global_num_experts

        def per_expert_a(lora_a):  # (experts * rank, input) -> (experts, rank, input)
            return lora_a.reshape(experts, -1, lora_a.shape[-1])[start:end].contiguous()

        def per_expert_b(lora_b):  # (output, rank * experts) -> (experts, output, rank)
            return lora_b.reshape(lora_b.shape[0], -1, experts)[..., start:end].permute(2, 0, 1).contiguous()

        up_a, up_b = per_expert_a(up.lora_a), per_expert_b(up.lora_b)
        # The 2D layer reads w1 alone for a non-gated MoE; w3 is the same tensor.
        down.lora_a = [up_a, per_expert_a(down.lora_a), up_a]
        down.lora_b = [up_b, per_expert_b(down.lora_b), up_b]
        self._pop_lora_weights(lora_model, [module_name + ".base_layer"])
        return None

    convert.__wrapped__ = original  # type: ignore[attr-defined]
    return convert


def ensure_non_gated_moe_lora() -> None:
    global _PATCHED
    if _PATCHED:
        return
    try:
        from vllm.lora.model_manager import LoRAModelManager
    except ImportError:
        return
    original = getattr(LoRAModelManager, "_convert_3d_to_2d_moe_lora", None)
    if original is None:
        return
    LoRAModelManager._convert_3d_to_2d_moe_lora = convert_non_gated(original)
    _PATCHED = True
