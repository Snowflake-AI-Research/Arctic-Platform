import pytest
import torch
import vllm

from arctic_platform.inference.utils import VLLM_VERSION_QWEN4

pytestmark = pytest.mark.skipif(vllm.__version__ != VLLM_VERSION_QWEN4, reason="requires the Qwen4 vLLM build")


@pytest.fixture
def completion_patches(monkeypatch):
    from arctic_platform.inference.vllm.mamba_completion_refresh_035 import (
        MambaResumePatch035, SlidingWindowResumePatch035, apply_completion_refresh_035,
    )

    for patch in (MambaResumePatch035, SlidingWindowResumePatch035):
        target = patch._arctic_patch_target
        monkeypatch.setattr(target, "_arctic_patches", dict(target.__dict__.get("_arctic_patches", {})), raising=False)
        for name, value in patch.__dict__.items():
            if name in ("_arctic_patch_target", "__dict__", "__weakref__", "__module__", "__doc__", "__parameters__"):
                continue
            monkeypatch.setattr(target, name, getattr(target, name, value), raising=False)
    apply_completion_refresh_035()


@pytest.mark.parametrize("with_window", [False, True])
@pytest.mark.parametrize("attention_block_size", [16, 64])
@pytest.mark.parametrize("retention", [None, 0])
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_finished_hybrid_request_reuses_latest_boundary(
    completion_patches, with_window, attention_block_size, retention, pressure, deferred, shared
):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec
    from vllm.v1.request import Request

    block_size = 16
    init_none_hash(sha256)

    def group(name, spec, config):
        return KVCacheGroup({name: spec}, config, spec.block_size)

    attention = AttentionSpec(block_size=attention_block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    state = MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,))
    groups = [group("attention", attention, FullAttentionManager.config()),
              group("state", state, MambaManager.config(enable_prefix_caching=True))]
    if with_window:
        window = AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
        groups.append(group("window", window, SlidingWindowManager.config(sliding_window=32)))
    config = KVCacheConfig(num_blocks=80, kv_cache_tensors=[], kv_cache_groups=groups,
                           prefix_cache_retention_interval=retention)
    manager = KVCacheManager(config, max_model_len=8192, enable_caching=True, hash_block_size=block_size,
                             scheduler_block_size=attention_block_size)

    def request(name, tokens):
        params = SamplingParams(max_tokens=256)
        params.update_from_generation_config({}, eos_token_id=10000)
        return Request(request_id=name, prompt_token_ids=tokens, mm_features=None, sampling_params=params,
                       pooling_params=None, block_hasher=get_request_block_hasher(block_size, sha256))

    initial = request("first", [i for i in range(3) for _ in range(block_size)] + [3] * 4)
    for end in (16, 32, 48, 52):
        assert manager.allocate_slots(initial, end - initial.num_computed_tokens)
        initial.num_computed_tokens = end
    for token in range(100, 220):
        initial.append_output_token_ids(token)
        assert manager.allocate_slots(initial, 1)
        initial.num_computed_tokens += 1

    pool = manager.block_pool
    sibling = None
    if shared:
        manager.new_step_starts()
        sibling = request("sibling", list(initial.all_token_ids) + [8] * 20)
        cached, sibling_hit, _ = manager.get_computed_blocks(sibling)
        if sibling_hit == 0:
            assert retention == 0 and attention_block_size == 64
            pytest.skip("sparse retention has no reusable live boundary in this layout")
        assert manager.allocate_slots(sibling, 1, sibling_hit, cached)
        shared_blocks = [block for group in cached.blocks for block in group if not block.is_null and block.ref_cnt > 1]
        assert shared_blocks
    churn = pool.get_new_blocks(pool.get_num_free_blocks()) if pressure else []
    if deferred:
        pending = manager.pop_blocks_for_free(initial)
        assert all(block.ref_cnt > 0 for block in pending if not block.is_null)
        pool.free_blocks(reversed(pending))
    else:
        manager.free(initial)
    if sibling is not None:
        assert all(block.ref_cnt > 0 for block in shared_blocks)
    followup = request("followup", list(initial.all_token_ids) + [7] * 20)
    _, hit, _ = manager.get_computed_blocks(followup)
    assert hit == initial.num_computed_tokens // attention_block_size * attention_block_size
    pool.free_blocks(churn)
    if sibling is not None:
        manager.free(sibling)
    assert all(block.ref_cnt == 0 for block in pool.blocks if not block.is_null)
