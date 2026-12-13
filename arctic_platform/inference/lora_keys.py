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

"""Served-module names for LoRA keys, shared by the weight-sync receiver and model mappers.

Kept free of heavy imports so model classes and tests can use them without the server package.
"""


def _served_lm_module_prefix(model) -> str:
    """Prefix under which ``model`` registers its decoder layers: ``model.`` for
    dense LMs, ``language_model.model.`` for multimodal wrappers (e.g.
    ``Qwen3_5MoeForConditionalGeneration``)."""
    if model is None:
        return "model."
    try:
        for name, _ in model.named_modules():
            i = name.find("layers.")
            if i > 0 and name[:i].endswith("model."):
                return name[:i]
    except Exception:
        pass
    return "model."


def _remap_lora_key(name: str, served_prefix: str) -> str:
    """Normalize one synced LoRA key to the served model's modules: strip
    DeepSpeed AC wraps, then remap the trainer LM root to ``served_prefix``.

    Dense PEFT emits ``base_model.model.model.layers.…``. Multimodal / MoE
    trainers (e.g. Qwen3.6) often wrap a nest and emit
    ``base_model.model.model.language_model.layers.…``. Served wrappers use
    ``language_model.model.layers.…``, so both trainer roots must map onto
    ``served_prefix``; matching ``model.`` before ``model.language_model.``
    would double the nest and bind the adapter to zero modules (silent no-op).
    No-op for dense LMs (``served_prefix`` is ``model.``).
    """
    name = name.replace("._checkpoint_wrapped_module", "")
    if served_prefix == "model.":
        return name
    head = "base_model.model." if name.startswith("base_model.model.") else ""
    body = name[len(head) :]
    # Longer trainer root first so ``model.language_model.`` is not
    # partially rewritten via the ``model.`` branch.
    for trainer_root in ("model.language_model.", "model."):
        if body.startswith(trainer_root):
            body = served_prefix + body[len(trainer_root) :]
            break
    return head + body
