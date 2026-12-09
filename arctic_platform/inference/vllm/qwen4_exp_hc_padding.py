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

"""Count Qwen3.8-Flash-Next's hyper-connection pad as loaded, so vLLM 0.34 loads the model.

vLLM pads each ``GatedResidual``'s merged down and inject projection (``input_mix_weight_down_block_inject``) to a
multiple of 16 rows with a third shard, ``_input_mix_padding``, that no checkpoint tensor fills. vLLM 0.34 checks that
every shard of a merged projection was loaded (``StackedColumnParallelLinear.pop_missing_shards``), so a bf16
Flash-Next checkpoint fails to load with ``Following weights were not initialized from checkpoint:
{'...input_mix_weight_down_block_inject.weight.2', ...}``. After the model's own load, each such projection that took a
shard has its pad rows zeroed and its pad shard recorded; the forward drops the pad's output columns.

Remove once vLLM's Qwen4Exp loader fills the pad itself.
"""

import importlib

import torch

from arctic_platform.inference.patching import ArcticPatch

_PATCHED = False

# The modules whose load_weights reaches every GatedResidual: the main model and the MTP draft.
_LOADERS = (("model", "Qwen4ExpModel"), ("mtp", "Qwen4ExpMultiTokenPredictor"))


def fill_hyper_connection_pads(model: torch.nn.Module) -> int:
    """Zero each merged hyper-connection projection's pad rows and record its pad shard as loaded.

    Only a projection that took a shard from this load is recorded, so one the checkpoint never reached still fails
    vLLM's check.

    Returns:
        The number of pads filled.

    Raises:
        ValueError: If a padded projection is not laid out as down, inject, pad.
    """
    filled = 0
    for module in model.modules():
        projection = getattr(module, "input_mix_weight_down_block_inject", None)
        pad = getattr(module, "pad_size", 0)
        if projection is None or not pad:
            continue
        sizes = list(projection.output_sizes)
        if len(sizes) != 3 or sizes[2] != pad:
            raise ValueError(f"hyper-connection projection {sizes} is not laid out as down, inject, pad {pad}")
        weight = projection.weight
        with torch.no_grad():
            weight[(sizes[0] + sizes[1]) // projection.tp_size :].zero_()
        if getattr(projection, "loaded_shard_ids", {}).get("weight"):
            projection.validate_shard_id(2, weight)
        filled += 1
    return filled


def _fill_pads_after_load(cls) -> None:
    class LoadWeightsPatch(ArcticPatch[cls]):
        _orig_load_weights = cls.load_weights

        def load_weights(self, weights):
            loaded = self._orig_load_weights(weights)
            fill_hyper_connection_pads(self)
            return loaded

    LoadWeightsPatch.apply_patch()


def ensure_qwen4_exp_hc_padding_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return

    from vllm.platforms import current_platform

    family = "amd" if current_platform.is_rocm() else "nvidia"
    for module_name, class_name in _LOADERS:
        module = importlib.import_module(f"vllm.models.qwen4_exp.{family}.{module_name}")
        _fill_pads_after_load(getattr(module, class_name))
    _PATCHED = True
