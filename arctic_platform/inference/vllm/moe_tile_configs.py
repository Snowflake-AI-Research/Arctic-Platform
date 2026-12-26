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

"""Opt-in: under ``VLLM_BATCH_INVARIANT=1``, keep vLLM's per-batch-size tile configs for unquantized bf16 fused MoE.

Batch-invariant mode runs every fused-MoE call with one fixed config (64 x 64 x 32 tiles). For unquantized bf16
experts the tiles do not change a token's bits: the Triton kernel accumulates each output over K in fp32 in the same
order whatever the tile shape, and split-K is never used. So the sampler can keep vLLM's per-batch-size choice (its
tuned tables, else its default heuristic), whose small M tiles suit decode, where a step routes a few tokens to each
expert. On Nemotron-3-Nano (H200, TP 1) that is 1.4x faster generation, with the sampler still batch-invariant and
bitwise equal to the ``vllm_aligned`` trainer at the fixed config. Quantized experts keep the fixed config: with block
scales the K tile changes the bits.
"""

import os

ENV_VAR = "ARCTIC_MOE_STOCK_TILE_CONFIGS"

_APPLIED = False


def moe_stock_tile_configs_requested() -> bool:
    return os.environ.get(ENV_VAR, "0") == "1"


class _WithoutBatchInvariance:
    def __init__(self, envs):
        self._envs = envs

    def __getattr__(self, name):
        return False if name == "VLLM_BATCH_INVARIANT" else getattr(self._envs, name)


def _no_split_k(config: dict) -> dict:
    return {**config, "SPLIT_K": 1} if config.get("SPLIT_K", 1) != 1 else config


def ensure_moe_stock_tile_configs() -> None:
    global _APPLIED
    if _APPLIED or not moe_stock_tile_configs_requested():
        return
    from vllm.model_executor.layers.fused_moe import fused_moe

    get_moe_configs, get_default_config = fused_moe.get_moe_configs, fused_moe.get_default_config
    get_moe_configs.cache_clear()  # lru_cache: a lookup made under batch invariance cached "no table"

    def stock(fn, *args, **kwargs):
        envs = fused_moe.envs
        fused_moe.envs = _WithoutBatchInvariance(envs)
        try:
            return fn(*args, **kwargs)
        finally:
            fused_moe.envs = envs

    def moe_configs(E, N, dtype, block_n=None, block_k=None):
        if dtype is not None:
            return get_moe_configs(E, N, dtype, block_n, block_k)
        configs = stock(get_moe_configs, E, N, dtype, block_n, block_k)
        return None if configs is None else {m: _no_split_k(c) for m, c in configs.items()}

    def default_config(M, E, N, K, topk, dtype, block_shape=None):
        if dtype is not None:
            return get_default_config(M, E, N, K, topk, dtype, block_shape)
        return _no_split_k(stock(get_default_config, M, E, N, K, topk, dtype, block_shape))

    fused_moe.get_moe_configs = moe_configs
    fused_moe.get_default_config = default_config
    _APPLIED = True
