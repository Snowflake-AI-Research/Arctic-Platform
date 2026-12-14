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

"""Opt-in: let GatedDeltaNet hybrids run under ``VLLM_BATCH_INVARIANT=1``.

vLLM refuses batch-invariant mode for the GDN backend. Its kernels are
row-local except for two shape-dependent choices: Triton autotuning in the
vendored FLA ops, and the gated RMSNorm's rows-per-block tiling. Pinning both
makes a token's result independent of how many tokens share the call, which
is what the ``vllm_aligned`` trainer forward relies on. The trainer calls
:func:`pin_gdn_kernels` too, so both processes run the same tile configs.
Qwen3.5 is served from vLLM's generic implementation, the one the trainer
reproduces (:func:`serve_generic_qwen3_5`).
"""

import os

ENV_VAR = "ARCTIC_GDN_BATCH_INVARIANT"

_FLA_AUTOTUNED_MODULES = (
    "chunk_delta_h",
    "chunk_o",
    "chunk_scaled_dot_kkt",
    "cumsum",
    "l2norm",
    "solve_tril",
    "wy_fast",
)

# FLA builds these kernels' config lists at import from a shared-memory query, which fails in a process that has not
# initialized CUDA yet (vLLM 0.34 imports FLA that way in its engine process), so their first config differs between a
# sampler and a trainer process. Both lists hold these block sizes; the first config holding them is what both pin.
_CANONICAL_CONFIGS = {
    "chunk_fwd_kernel_o": {"BK": 64, "BV": 64},
    "chunk_local_cumsum_vector_kernel": {"BS": 32},
}

_PINNED = False
_APPLIED = False


def gdn_batch_invariance_requested() -> bool:
    return os.environ.get(ENV_VAR, "0") == "1"


def _pinned_config(autotuner):
    want = _CANONICAL_CONFIGS.get(getattr(getattr(autotuner, "base_fn", None), "__name__", None), {})
    for config in autotuner.configs:
        if all(config.kwargs.get(key) == value for key, value in want.items()):
            return config
    return autotuner.configs[0]


def _pin_autotuner(obj, autotuner_cls) -> int:
    pinned = 0
    seen: set[int] = set()
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        if isinstance(obj, autotuner_cls) and len(obj.configs) > 1:
            obj.configs = [_pinned_config(obj)]
            obj.cache.clear()
            pinned += 1
        obj = getattr(obj, "fn", None)
    return pinned


def pin_gdn_kernels() -> int:
    """Pin FLA autotuners to one config each (:data:`_CANONICAL_CONFIGS` or the first) and gated-norm tiling to one
    row."""
    global _PINNED
    if _PINNED:
        return 0
    import importlib

    from triton.runtime.autotuner import Autotuner

    pinned = 0
    for name in _FLA_AUTOTUNED_MODULES:
        module = importlib.import_module(f"vllm.third_party.flash_linear_attention.ops.{name}")
        for obj in list(vars(module).values()):
            pinned += _pin_autotuner(obj, Autotuner)

    from vllm.third_party.flash_linear_attention.ops import layernorm_guard

    layernorm_guard.calc_rows_per_block = lambda M, device: 1
    _PINNED = True
    return pinned


_GENERIC_QWEN3_5_MODULE = "vllm.model_executor.models.qwen3_5"
_QWEN3_5_ARCHITECTURES = (
    "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
)


def serve_generic_qwen3_5() -> list[str]:
    """Serve Qwen3.5 from vLLM's generic implementation; returns the architectures re-registered.

    On CUDA, vLLM 0.34 serves Qwen3.5 from ``vllm.models.qwen3_5``'s NVIDIA variant, which swaps in FlashInfer Gemma
    norms, a fused GatedDeltaNet gated norm and a fused attention output gate. The ``vllm_aligned`` trainer
    reproduces the generic implementation, which vLLM keeps for the other platforms (and served on CUDA up to 0.32).
    """
    import importlib

    from vllm import ModelRegistry

    try:
        generic = importlib.import_module(_GENERIC_QWEN3_5_MODULE)
    except ImportError:
        return []
    registered = []
    for arch in _QWEN3_5_ARCHITECTURES:
        current = ModelRegistry.models.get(arch)
        if current is None or not hasattr(generic, arch):
            continue
        if getattr(current, "module_name", None) == _GENERIC_QWEN3_5_MODULE:
            continue
        ModelRegistry.register_model(arch, f"{_GENERIC_QWEN3_5_MODULE}:{arch}")
        registered.append(arch)
    return registered


def ensure_gdn_batch_invariance() -> None:
    global _APPLIED
    if _APPLIED or not gdn_batch_invariance_requested():
        return
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

    GDNAttentionBackend.supports_batch_invariance = classmethod(lambda cls: True)
    pin_gdn_kernels()
    serve_generic_qwen3_5()
    _APPLIED = True
