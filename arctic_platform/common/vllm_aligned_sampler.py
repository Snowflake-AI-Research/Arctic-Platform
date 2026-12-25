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
"""The sampler side of ``numerics.vllm_aligned``: the vLLM engine settings whose logprobs the aligned trainer forward
reproduces bitwise, for the dense Qwen2/Qwen3 and Qwen3.5 families, Qwen MoE and Nemotron-H.

``apply_vllm_aligned_sampler`` merges them into a sub-job's ``vllm_config`` and refuses settings that would break the
match. It does not read the model: the Qwen3.5 GatedDeltaNet and Mamba-2 switches have no effect on a model without
those layers, so one set serves every family. No torch or vLLM import, so the job server can call it before a GPU
worker exists.

* ``VLLM_BATCH_INVARIANT=1``: vLLM's batch-invariant normalization and attention split (``num_splits=1``), with the
  bf16 linears on cuBLASLt without split-K rather than its Triton persistent matmul;
* decode-only full CUDA graphs without torch.compile: a graph replays the eager kernels, while compilation would fuse
  operators and change the arithmetic; prefill and mixed steps run eagerly;
* no prefix caching: a cached prefix changes where a GatedDeltaNet state is resumed;
* chunked prefill cut only at multiples of 128 tokens (:mod:`arctic_platform.inference.vllm.aligned_prefill_chunks`):
  a GatedDeltaNet or Mamba-2 prefill resumed at a multiple of its chunk size (64, 128) gives an uncut prompt's bits,
  so the trainer prefills each prompt whole, while a cut wherever the step's token budget runs out does not;
* the Triton GatedDeltaNet prefill with its batch-invariant patches, and no packed recurrent decode;
* Mamba-2 under batch invariance with its SSD prefill kernels pinned
  (:mod:`arctic_platform.inference.vllm.mamba_batch_invariance`);
* no speculative decoding: draft tokens verified in one step change how a Mamba or GatedDeltaNet state is updated;
* rescoring (:mod:`arctic_platform.inference.vllm.forced_tokens`): a request can be given its output tokens and gets
  their logprobs, bitwise those the sampler gave them when it sampled them under the same weights, with the engine's
  logprobs taken from the logits before processors (``logprobs_mode`` ``raw_logprobs``).
"""

from __future__ import annotations

from typing import Any

SAMPLER_ENV = {
    "VLLM_BATCH_INVARIANT": "1",
    "ARCTIC_INFERENCE_ENABLED": "0",
    "ARCTIC_GDN_BATCH_INVARIANT": "1",
    "ARCTIC_MAMBA_BATCH_INVARIANT": "1",
    "ARCTIC_QWEN4_BATCH_INVARIANT": "1",
    "ARCTIC_INKLING2_BATCH_INVARIANT": "1",
    "ARCTIC_DEEPSEEK_V41_BATCH_INVARIANT": "1",
    # GatedDeltaNet decodes with the Triton kernel the trainer replays; a non-interleaved layout (Qwen4) would take the
    # fused CUDA kernel instead.
    "VLLM_GDN_DECODE_KERNEL": "triton",
    # Unquantized bf16 fused MoE keeps vLLM's per-batch-size tiles (arctic_platform.inference.vllm.moe_tile_configs).
    "ARCTIC_MOE_STOCK_TILE_CONFIGS": "1",
    "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0",
    "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
    # bf16 linears on cuBLASLt without split-K (arctic_platform.inference.vllm.cublaslt_linear); the trainer matches.
    "ARCTIC_VLLM_CUBLASLT_LINEAR": "1",
    "CUBLASLT_WORKSPACE_SIZE": "1",
    # Any multiple of it is kept as given (_keeps_the_match).
    "ARCTIC_PREFILL_CHUNK_ALIGN": "128",
    # A LoRA adapter's update added inside vLLM's expand kernel, as the trainer adds it (vllm_aligned.lora); the
    # dual-stream path adds it to the base output afterwards, which rounds differently.
    "VLLM_LORA_ENABLE_DUAL_STREAM": "0",
}
COMPILATION_CONFIG = {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}
# The rescoring logits processor (arctic_platform.inference.vllm.forced_tokens), named here without importing vLLM,
# and the extra_args key of a request's given output tokens.
FORCED_TOKENS_PROCESSOR = "arctic_platform.inference.vllm.forced_tokens:ForcedTokens"
FORCED_TOKENS_KEY = "arctic_forced_tokens"
# Graph modes that replay the eager kernels; "NONE" is the fully eager engine (exact too, slower).
_EXACT_CUDAGRAPH_MODES = ("FULL_DECODE_ONLY", "NONE")


def _keeps_the_match(key: str, given: Any) -> bool:
    """Whether a caller's value of a :data:`SAMPLER_ENV` key, other than ours, preserves the match."""
    if key == "ARCTIC_PREFILL_CHUNK_ALIGN":
        return str(given).isdigit() and int(given) > 0 and int(given) % int(SAMPLER_ENV[key]) == 0
    return False


def apply_vllm_aligned_sampler(vllm_config: dict[str, Any]) -> dict[str, Any]:
    """``vllm_config`` with the aligned sampler settings merged in; raises ``ValueError`` on one that conflicts.

    Settings the caller left unset are filled in; one the caller set is kept when it preserves the match (for example
    ``enforce_eager=True``) and refused otherwise, naming the field.
    """
    config = dict(vllm_config)
    env = dict(config.get("extra_env") or {})
    for key, value in SAMPLER_ENV.items():
        if key in env and str(env[key]) != value:
            if not _keeps_the_match(key, env[key]):
                raise ValueError(f"numerics.vllm_aligned needs vllm_config.extra_env.{key}={value}, got {env[key]!r}")
            continue
        env[key] = value
    config["extra_env"] = env
    if config.get("enable_prefix_caching"):
        raise ValueError("numerics.vllm_aligned needs vllm_config.enable_prefix_caching false")
    if config.get("speculative_config"):
        raise ValueError("numerics.vllm_aligned needs vllm_config.speculative_config unset")
    config["enable_prefix_caching"] = False
    backend = config.get("gdn_prefill_backend")
    if backend not in (None, "triton"):
        raise ValueError(f"numerics.vllm_aligned needs vllm_config.gdn_prefill_backend 'triton', got {backend!r}")
    config["gdn_prefill_backend"] = "triton"
    config.setdefault("enforce_eager", False)
    extra = dict(config.get("extra_engine_kwargs") or {})
    compilation = dict(extra.get("compilation_config") or {})
    for key, value in COMPILATION_CONFIG.items():
        given = compilation.get(key)
        allowed = _EXACT_CUDAGRAPH_MODES if key == "cudagraph_mode" else (value,)
        if given is not None and str(given) not in allowed:
            raise ValueError(f"numerics.vllm_aligned needs compilation_config.{key} in {allowed}, got {given!r}")
        compilation.setdefault(key, value)
    extra["compilation_config"] = compilation
    # Rescoring (forced_tokens): a request generates the tokens it is given and gets their logprobs, which the
    # engine takes from the logits before processors in raw_logprobs mode.
    if str(extra.get("logprobs_mode", "raw_logprobs")) != "raw_logprobs":
        raise ValueError(f"numerics.vllm_aligned needs logprobs_mode raw_logprobs, got {extra['logprobs_mode']!r}")
    processors = list(extra.get("logits_processors") or [])
    if FORCED_TOKENS_PROCESSOR not in processors:
        processors.append(FORCED_TOKENS_PROCESSOR)
    extra["logits_processors"] = processors
    config["extra_engine_kwargs"] = extra
    return config
