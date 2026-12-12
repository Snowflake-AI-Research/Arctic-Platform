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

"""Cosmos3 with a weight mapper for Hugging Face-named LoRA adapters.

vLLM's Cosmos3 mapper is written for the checkpoint's flat layout (``layers.N``,
``blocks.N``). An adapter trained on transformers' ``Cosmos3OmniForConditionalGeneration``
names its modules ``model.language_model.layers.N...``, which that mapper leaves
unbound. This class adds the ``model.language_model.`` rule, aimed at the served
decoder layers, for adapters loaded from disk and for adapters synced by Arctic's
weight-sync receiver (which reads the same instance mapper).

vLLM's Cosmos3 reads weight files only from the checkpoint's own folders (its
``allow_patterns_overrides``). A checkpoint written by ``save_pretrained`` keeps the
same flat tensor names in shards at its root, so when the folders hold no weights this
class drops the override and lets vLLM's loader pick the root files with its default
patterns. That keeps the loader's index filtering, which it skips under an override:
root files the index does not name (a single-file copy of the shards, an adapter file)
are not read as base weights.
"""

import glob
import logging
import os
import re
from typing import TYPE_CHECKING

from vllm.model_executor.models.cosmos3 import Cosmos3ForConditionalGeneration
from vllm.model_executor.models.utils import WeightsMapper

from arctic_platform.inference.lora_keys import served_lm_module_prefix

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)

HF_LM_PREFIX = "model.language_model."
_PROBE = "layers.{}.self_attn.o_proj"
_LAYER_RE = re.compile(r"^(.*?)layers\.(\d+)\.self_attn\.o_proj$")


# Root files that make a checkpoint root-sharded. Only detection: vLLM's own patterns choose the files read.
_ROOT_WEIGHT_GLOB = "*.safetensors"


def reads_root_weights(model_dir: str, patterns: list[str] | None) -> bool:
    """Whether a local checkpoint keeps its weights at its root, matching none of ``patterns``."""
    if not patterns or not os.path.isdir(model_dir):
        return False
    if any(glob.glob(os.path.join(model_dir, pattern)) for pattern in patterns):
        return False
    return bool(glob.glob(os.path.join(model_dir, _ROOT_WEIGHT_GLOB)))


def _maps_every_layer(mapper: WeightsMapper, module_names: set[str], layer_ids: list[int]) -> bool:
    for i in layer_ids:
        mapped = mapper.apply_list([HF_LM_PREFIX + _PROBE.format(i) + ".weight"])
        if len(mapped) != 1 or mapped[0][: -len(".weight")] not in module_names:
            return False
    return True


def _layer_ids_to_probe(found: dict[str, set[int]], target: str, prefixes: list[str]) -> list[int]:
    # A target with no served layers of its own (the flat name "") is probed with the top-ranked prefix's layers.
    return sorted(found.get(target) or (found[prefixes[0]] if prefixes else ()))


def cosmos3_hf_lora_mapper(
    base: WeightsMapper | None, module_names: set[str], served_prefix: str | None = None
) -> WeightsMapper:
    """``base`` plus a ``model.language_model.`` rule that sends layer ``N`` of the
    trained language model to the served model's decoder layer ``N``.

    Targets tried in order: ``served_prefix`` (the weight-sync receiver's
    ``served_lm_module_prefix``, so synced and disk adapters bind alike), each
    other served decoder-layer prefix (e.g. ``language_model.model.``), then
    ``""`` (the flat checkpoint name, which ``base`` already maps). The first that
    lands every layer's ``o_proj`` on its own served module wins; the new rule runs
    before ``base``'s rules.
    """
    base = base or WeightsMapper()
    found: dict[str, set[int]] = {}
    for name in module_names:
        m = _LAYER_RE.match(name)
        if m:
            found.setdefault(m.group(1), set()).add(int(m.group(2)))
    # The receiver's prefix first, then one naming the language model, then the most layers.
    prefixes = sorted(found, key=lambda p: (p != served_prefix, "language_model" not in p, -len(found[p]), p))
    for target in [*prefixes, ""]:
        ids = _layer_ids_to_probe(found, target, prefixes)
        if not ids:
            break
        mapper = WeightsMapper(orig_to_new_prefix={HF_LM_PREFIX: target}) | base
        if _maps_every_layer(mapper, module_names, ids):
            return mapper
    raise RuntimeError(f"Cosmos3: no rule maps {HF_LM_PREFIX!r} onto served decoder layers (candidates: {prefixes})")


class Cosmos3LoRAForConditionalGeneration(Cosmos3ForConditionalGeneration):
    # vLLM's initialize_model passes ``vllm_config`` and ``prefix`` only to a class whose
    # ``__init__`` names both, as its in-tree models do.
    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model_config = getattr(vllm_config, "model_config", None)
        model_dir = getattr(model_config, "model", None)
        if isinstance(model_dir, str):
            if reads_root_weights(model_dir, getattr(self, "allow_patterns_overrides", None)):
                logger.info("Cosmos3: no weights in its folders under %s; reading its root weights", model_dir)
                # None: vLLM's default patterns, and its index filtering, which it skips under an override.
                self.allow_patterns_overrides = None
        base = getattr(Cosmos3ForConditionalGeneration, "hf_to_vllm_mapper", None)
        names = {name for name, _ in self.named_modules()}
        try:
            mapper = cosmos3_hf_lora_mapper(base, names, served_lm_module_prefix(self))
        except RuntimeError as e:
            # Only an engine that serves LoRA needs the adapter rule; without one,
            # base weights load through the upstream mapper as before.
            if getattr(vllm_config, "lora_config", None) is not None:
                raise
            logger.warning("%s; LoRA is not enabled, keeping the base mapper", e)
            return
        self.hf_to_vllm_mapper = mapper
        logger.info("Cosmos3 LoRA mapper: %s -> %s", HF_LM_PREFIX, mapper.orig_to_new_prefix.get(HF_LM_PREFIX))
