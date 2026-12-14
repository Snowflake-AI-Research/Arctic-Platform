import functools
import sys
import types

import pytest

from arctic_platform.inference.vllm import moe_tile_configs

FIXED = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "SPLIT_K": 1}


def _fake_fused_moe():
    """vLLM's two config lookups as they branch on batch invariance: no table and one fixed config under it."""
    module = types.ModuleType("fused_moe")
    module.envs = types.SimpleNamespace(VLLM_BATCH_INVARIANT=True, OTHER="kept")

    @functools.lru_cache
    def get_moe_configs(E, N, dtype, block_n=None, block_k=None):
        if module.envs.VLLM_BATCH_INVARIANT:
            return None
        return {16: {"BLOCK_SIZE_M": 16, "SPLIT_K": 2}} if N == 768 else None

    def get_default_config(M, E, N, K, topk, dtype, block_shape=None):
        if module.envs.VLLM_BATCH_INVARIANT:
            return dict(FIXED)
        assert module.envs.OTHER == "kept"
        return {"BLOCK_SIZE_M": 16 if M <= 64 else 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "SPLIT_K": 1}

    module.get_moe_configs, module.get_default_config = get_moe_configs, get_default_config
    return module


@pytest.fixture
def fused_moe(monkeypatch):
    module = _fake_fused_moe()
    names = ["vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["vllm.model_executor.layers.fused_moe"].fused_moe = module
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.fused_moe", module)
    module.get_moe_configs(1, 768, None)  # a lookup made under batch invariance, cached
    monkeypatch.setattr(moe_tile_configs, "_APPLIED", False)
    monkeypatch.setenv(moe_tile_configs.ENV_VAR, "1")
    moe_tile_configs.ensure_moe_stock_tile_configs()
    return module


def test_bf16_experts_get_the_per_batch_size_config_without_split_k(fused_moe):
    assert fused_moe.get_default_config(8, 128, 1856, 2688, 6, None)["BLOCK_SIZE_M"] == 16
    assert fused_moe.get_default_config(4096, 128, 1856, 2688, 6, None)["BLOCK_SIZE_M"] == 64
    assert fused_moe.get_moe_configs(1, 768, None) == {16: {"BLOCK_SIZE_M": 16, "SPLIT_K": 1}}
    assert fused_moe.envs.VLLM_BATCH_INVARIANT is True


def test_quantized_experts_keep_the_fixed_config(fused_moe):
    assert fused_moe.get_default_config(8, 256, 2048, 7168, 8, "fp8_w8a8", [128, 128]) == FIXED
    assert fused_moe.get_moe_configs(1, 2048, "fp8_w8a8", 128, 128) is None


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(moe_tile_configs.ENV_VAR, raising=False)
    monkeypatch.setattr(moe_tile_configs, "_APPLIED", False)
    moe_tile_configs.ensure_moe_stock_tile_configs()
    assert moe_tile_configs._APPLIED is False
