from types import SimpleNamespace

import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec

from arctic_platform.inference.vllm.kv_group_size import KV_GROUP_SIZE_KEY, uniform_page_size_groups


def test_group_size_splits_only_compatible_layers():
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
    layers = {
        **{f"full.{i}": FullAttentionManager.layer_config(spec) for i in range(5)},
        **{f"window.{i}": SlidingWindowManager.layer_config(spec, sliding_window=32) for i in range(3)},
    }
    config = SimpleNamespace(additional_config={KV_GROUP_SIZE_KEY: 2})
    groups = uniform_page_size_groups(config, layers, lambda _: None)
    assert [group.layer_names for group in groups] == [
        ["full.0", "full.3"], ["full.1", "full.4"], ["full.2"],
        ["window.0", "window.2"], ["window.1"],
    ]
    assert all(len(group.layer_names) <= 2 for group in groups)
    assert [group.manager_cls for group in groups] == [FullAttentionManager] * 3 + [SlidingWindowManager] * 2
