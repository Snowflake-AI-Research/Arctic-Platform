from types import SimpleNamespace

import pytest
import torch
import vllm

from arctic_platform.inference.utils import VLLM_VERSION_QWEN4
from arctic_platform.testing_utils import require_torch_gpu

pytestmark = pytest.mark.skipif(vllm.__version__ != VLLM_VERSION_QWEN4, reason="requires the Qwen4 vLLM build")


@pytest.fixture
def manager_class(monkeypatch):
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from arctic_platform.inference.vllm.hybrid_state_fixes_035 import MambaManagerPatch035

    monkeypatch.setattr(MambaManager, "zeroes_new_blocks", True)
    monkeypatch.setattr(MambaManager, "_orig_allocate_new_blocks_035", MambaManager.allocate_new_blocks, raising=False)
    monkeypatch.setattr(
        MambaManager, "_orig_prepare_prefill_checkpoint_035", MambaManager.prepare_prefill_checkpoint, raising=False
    )
    monkeypatch.setattr(MambaManager, "allocate_new_blocks", MambaManagerPatch035.allocate_new_blocks)
    monkeypatch.setattr(MambaManager, "prepare_prefill_checkpoint", MambaManagerPatch035.prepare_prefill_checkpoint)
    return MambaManager


def _manager(manager_class, *, prefix_caching, zeroing=True):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec, ManagerConfig

    spec = MambaSpec(block_size=4, shapes=((1, 1),), dtypes=(torch.float32,))
    config = ManagerConfig(
        manager_class,
        manager_class.Params(enable_prefix_caching=prefix_caching, num_prefill_checkpoint_blocks=1,
                             prefill_checkpoint_alignment=1),
    )
    group = KVCacheGroup(kv_cache_specs={"layer": spec}, manager_config=config, block_size=4)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=prefix_caching, hash_block_size=4)
    return manager_class(group, pool, enable_caching=prefix_caching, kv_cache_group_id=0,
                         scheduler_block_size=4, needs_kv_cache_zeroing=zeroing, retention_interval=0)


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("zeroing", [False, True])
def test_new_mamba_state_allocations_are_recorded(manager_class, prefix_caching, zeroing):
    manager = _manager(manager_class, prefix_caching=prefix_caching, zeroing=zeroing)
    blocks = manager.allocate_new_blocks("request", 4, 4)
    assert manager.take_new_block_ids() == ([block.block_id for block in blocks] if zeroing else [])
    assert "get_new_blocks" not in vars(manager.block_pool)


def test_detached_prefill_checkpoint_is_recorded(manager_class):
    manager = _manager(manager_class, prefix_caching=True)
    checkpoint = manager.prepare_prefill_checkpoint(
        request=None, total_computed_tokens=0, num_tokens_main_model=10,
        prefill_end=10, num_prompt_tokens=10, retention_interval=None,
    )
    assert checkpoint is not None
    assert manager.take_new_block_ids() == [checkpoint[1].block_id]


def test_cached_allocation_records_only_physical_blocks(manager_class):
    from arctic_platform.inference.vllm.hybrid_state_fixes_035 import MambaManagerPatch035

    class Pool:
        def get_new_blocks(self, count):
            return [SimpleNamespace(block_id=i) for i in range(10, 10 + count)]

    pool = Pool()
    manager = SimpleNamespace(prefix_caching=True, _record_new_block_ids=True, block_pool=pool, new_block_ids=[])
    manager._orig_allocate_new_blocks_035 = lambda *_: [SimpleNamespace(block_id=3), *pool.get_new_blocks(2)]
    result = MambaManagerPatch035.allocate_new_blocks(manager, "request", 8, 8)
    assert [block.block_id for block in result] == [3, 10, 11]
    assert manager.new_block_ids == [10, 11]


@require_torch_gpu
def test_selected_mamba_blocks_are_zeroed():
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.utils import KVBlockZeroer
    from arctic_platform.inference.vllm.hybrid_state_fixes import KVBlockZeroerPatch

    conv = torch.ones((4, 3, 2), device="cuda")
    recurrent = torch.ones((4, 2, 2), device="cuda")
    spec = MambaSpec(block_size=4, shapes=((3, 2), (2, 2)), dtypes=(torch.float32, torch.float32))
    group = SimpleNamespace(kv_cache_spec=spec, kv_cache_group_id=0, layer_names=["layer"], kernel_block_stride=0)
    zeroer = SimpleNamespace()
    KVBlockZeroerPatch.__init__(
        zeroer, torch.device("cuda"), [group], [4], {"layer": SimpleNamespace(kv_cache=[conv, recurrent])}, 4
    )
    KVBlockZeroer.zero_block_ids(zeroer, [1, 3])
    for state in (conv, recurrent):
        expected = torch.ones_like(state)
        expected[[1, 3]] = 0
        torch.testing.assert_close(state, expected, rtol=0, atol=0)
