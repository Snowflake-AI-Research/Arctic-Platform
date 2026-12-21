from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup
from vllm.v1.worker.utils import KVBlockZeroer

from arctic_platform.inference.vllm.hybrid_state_fixes import KVBlockZeroerPatch
from arctic_platform.inference.vllm.hybrid_state_fixes import MambaManagerPatch
from arctic_platform.inference.vllm.hybrid_state_fixes import _sanitize_stale_gdn_metadata
from arctic_platform.testing_utils import require_torch_gpu


def test_stale_gdn_rows_are_nulled_and_clamped():
    metadata = SimpleNamespace(
        num_accepted_tokens=torch.tensor([0, 2], dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.int32),
    )

    result = _sanitize_stale_gdn_metadata(metadata)

    assert result is metadata
    torch.testing.assert_close(metadata.num_accepted_tokens, torch.tensor([1, 2], dtype=torch.int32))
    torch.testing.assert_close(
        metadata.spec_state_indices_tensor,
        torch.tensor([[NULL_BLOCK_ID] * 3, [21, 22, 23]], dtype=torch.int32),
    )


def test_mamba_managers_record_blocks_when_zeroing_is_enabled(monkeypatch):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    monkeypatch.setattr(MambaManager, "zeroes_new_blocks", MambaManagerPatch.zeroes_new_blocks)
    spec = MambaSpec(block_size=4, shapes=((1, 1),), dtypes=(torch.float32,))
    group = KVCacheGroup({"state": spec}, MambaManager.config(enable_prefix_caching=True), 4)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=4)
    manager = MambaManager(group, pool, enable_caching=True, kv_cache_group_id=0,
                           scheduler_block_size=4, needs_kv_cache_zeroing=True)
    assert manager._record_new_block_ids


def test_align_mode_without_zeroing_delegates_without_recording():
    manager = SimpleNamespace(prefix_caching=True, _record_new_block_ids=False)
    manager._orig_allocate_new_blocks = lambda request_id, num_tokens, num_tokens_main_model: ["delegated"]
    assert MambaManagerPatch.allocate_new_blocks(manager, "request", 8, 8) == ["delegated"]


def test_align_mode_records_only_physical_allocations():

    class BlockPool:

        def __init__(self):
            self.next_id = 7

        def get_new_blocks(self, count):
            blocks = [SimpleNamespace(block_id=block_id) for block_id in range(self.next_id, self.next_id + count)]
            self.next_id += count
            return blocks

    pool = BlockPool()
    manager = SimpleNamespace(
        prefix_caching=True,
        _record_new_block_ids=True,
        block_pool=pool,
        new_block_ids=[],
    )
    relocated_block = SimpleNamespace(block_id=3)
    manager._orig_allocate_new_blocks = lambda request_id, num_tokens, num_tokens_main_model: [
        relocated_block,
        *pool.get_new_blocks(2),
    ]

    result = MambaManagerPatch.allocate_new_blocks(manager, "request", 8, 8)

    assert [block.block_id for block in result] == [3, 7, 8]
    assert manager.new_block_ids == [7, 8]
    assert "get_new_blocks" not in vars(pool)


def test_mamba_state_tensors_are_included_in_zeroing_metadata():
    device = torch.device("cpu")
    conv_state = torch.ones((4, 3, 2), dtype=torch.float32)
    recurrent_state = torch.ones((4, 2, 2), dtype=torch.float32)
    spec = MambaSpec(
        block_size=2,
        shapes=((3, 2), (2, 2)),
        dtypes=(torch.float32, torch.float32),
    )
    layer_name = "model.layers.0.linear_attn"
    group = SimpleNamespace(
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        layer_names=[layer_name],
        kernel_block_stride=0,
    )
    zeroer = SimpleNamespace()

    KVBlockZeroerPatch.__init__(
        zeroer,
        device,
        [group],
        [2],
        {layer_name: SimpleNamespace(kv_cache=[conv_state, recurrent_state])},
        num_blocks=4,
    )

    assert zeroer._meta is not None
    addresses = set(zeroer._meta[0].tolist())
    assert addresses == {conv_state.data_ptr(), recurrent_state.data_ptr()}


def _packed_attention_fixture(device):
    num_blocks = 5
    spec = MLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float32,
        tokens_per_state=2,
    )
    layer_name = "model.layers.3.self_attn.indexer.k_cache"
    group = AttentionGroup(
        backend=None,
        layer_names=[layer_name],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        kernel_block_size=4,
    )
    # Two other layers' pages sit between this layer's blocks.
    packed = torch.ones((num_blocks, 3, 4, 16), dtype=torch.float32, device=device)
    kv_cache = group.map_kv_cache_to_kernel_blocks(packed[:, :1])
    assert group.kernel_block_stride
    assert kv_cache.shape[0] % num_blocks != 0
    static_forward_context = {layer_name: SimpleNamespace(kv_cache=kv_cache)}
    return packed, group, static_forward_context, num_blocks


def test_packed_cache_bound_to_kernel_blocks_matches_upstream_zeroer():
    device = torch.device("cpu")
    _, group, static_forward_context, num_blocks = _packed_attention_fixture(device)

    expected = KVBlockZeroer(device, [group], [8], static_forward_context, num_blocks)
    zeroer = SimpleNamespace()
    KVBlockZeroerPatch.__init__(zeroer, device, [group], [8], static_forward_context, num_blocks)

    assert zeroer._meta is not None
    for actual, reference in zip(zeroer._meta, expected._meta):
        if isinstance(reference, torch.Tensor):
            torch.testing.assert_close(actual, reference)
        else:
            assert actual == reference


def test_packed_attention_uses_manager_blocks_for_zeroing_metadata():
    packed, group, context, num_blocks = _packed_attention_fixture(torch.device("cpu"))
    zeroer = SimpleNamespace()
    KVBlockZeroerPatch.__init__(zeroer, torch.device("cpu"), [group], [8], context, num_blocks)

    addresses, strides, pages, _, _, count = zeroer._meta
    assert addresses.tolist() == [packed.data_ptr()]
    assert strides.tolist() == [packed.stride(0)]
    assert pages.tolist() == [packed[:, :1].numel() // num_blocks]
    assert count == 1


@require_torch_gpu
def test_packed_attention_zeroes_only_selected_manager_block():
    packed, group, context, num_blocks = _packed_attention_fixture(torch.device("cuda"))
    zeroer = SimpleNamespace()
    KVBlockZeroerPatch.__init__(zeroer, torch.device("cuda"), [group], [8], context, num_blocks)

    KVBlockZeroer.zero_block_ids(zeroer, [1])
    torch.cuda.synchronize()

    expected = torch.ones_like(packed)
    expected[1, :1] = 0
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("blocks_before_tail", [40, 41])
@pytest.mark.parametrize("scheduler_blocks", [1, 2, 3])
@pytest.mark.parametrize("hash_lookahead", [0, 7])
@pytest.mark.parametrize("completion_refresh", [False, True])
def test_resend_hits_replay_boundary_with_unequal_blocks(
    blocks_before_tail, scheduler_blocks, hash_lookahead, completion_refresh,
):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, get_reusable_prefix_length
    from vllm.v1.request import Request

    from arctic_platform.inference.vllm.hybrid_state_fixes import apply_hybrid_state_fixes
    from arctic_platform.inference.vllm.mamba_completion_refresh import ensure_mamba_completion_refresh

    apply_hybrid_state_fixes()
    if completion_refresh:
        ensure_mamba_completion_refresh()
    init_none_hash(sha256)
    block, budget, num_spec = 16, 96, 7
    scheduler_block = scheduler_blocks * block
    prompt = list(range(1000, 1000 + block * blocks_before_tail + 5))
    attention = AttentionSpec(block_size=block, num_kv_heads=1, head_size=1, dtype=torch.float32)
    state = MambaSpec(block_size=block, shapes=((1, 1),), dtypes=(torch.float32,))
    window = AttentionSpec(block_size=scheduler_block, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [
        KVCacheGroup.from_layers({"attn": FullAttentionManager.layer_config(attention)}),
        KVCacheGroup.from_layers({"state": MambaManager.layer_config(
            state, enable_prefix_caching=True, num_speculative_blocks=num_spec,
        )}),
        KVCacheGroup.from_layers({"window": SlidingWindowManager.layer_config(window, sliding_window=4 * block)}),
    ]
    manager = KVCacheManager(
        KVCacheConfig(num_blocks=4096, kv_cache_tensors=[], kv_cache_groups=groups, prefix_cache_retention_interval=0),
        max_model_len=8192, scheduler_block_size=scheduler_block, hash_block_size=block,
        num_hash_lookahead_tokens=hash_lookahead, enable_caching=True,
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.block_size = scheduler_block
    scheduler.cache_config = SimpleNamespace(block_size=block)
    scheduler.hash_block_size = block
    scheduler.num_hash_lookahead_tokens = hash_lookahead
    scheduler.max_num_scheduled_tokens = budget
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    scheduler.mamba_partial_cache_hit = False
    scheduler.mamba_shared_prefix_checkpoint = False
    scheduler.mamba_has_prefill_checkpoint_blocks = False
    scheduler.mamba_prefill_checkpoint_alignment = None
    assert not manager.coordinator.enable_partial_hash_hits

    def send(request_id):
        params = SamplingParams(max_tokens=1)
        params.update_from_generation_config({}, eos_token_id=0)
        request = Request(
            request_id=request_id, prompt_token_ids=prompt, mm_features=None, sampling_params=params,
            pooling_params=None, block_hasher=get_request_block_hasher(block, sha256, hash_lookahead),
        )
        hit_blocks, hit, _ = manager.get_computed_blocks(request)
        local = hit
        while request.num_computed_tokens < request.num_tokens:
            n = scheduler._mamba_block_aligned_split(
                request, min(request.num_tokens - request.num_computed_tokens - local, budget), local,
            )
            assert n > 0
            assert manager.allocate_slots(
                request, n, num_new_computed_tokens=local,
                new_computed_blocks=hit_blocks if local else None, num_lookahead_tokens=num_spec,
            ) is not None
            request.num_computed_tokens += local + n
            local = 0
            manager.new_step_starts()
        manager.free(request)
        manager.new_step_starts()
        return hit

    replay_boundary = get_reusable_prefix_length(len(prompt), hash_lookahead, alignment_tokens=scheduler_block)
    assert [send(f"send{i}") for i in range(3)] == [0, replay_boundary, replay_boundary]


@pytest.mark.parametrize(
    "partial, scheduler_block, tokens, lookahead, computed, local, external, size, expected",
    [
        (False, 32, 661, 0, 576, 0, 0, 80, 64),
        (True, 32, 661, 0, 576, 0, 0, 80, 80),
        (False, 16, 661, 0, 576, 0, 0, 80, 80),
        (False, 32, 645, 0, 576, 0, 0, 69, 69),
        (False, 32, 661, 0, 600, 10, 10, 36, 20),
        (False, 32, 645, 7, 576, 0, 0, 64, 32),
    ],
)
def test_replay_boundary_split_preserves_other_scheduler_cases(
    partial, scheduler_block, tokens, lookahead, computed, local, external, size, expected,
):
    from arctic_platform.inference.vllm.hybrid_state_fixes import SchedulerPatch

    calls = []

    def original(*args):
        calls.append(args)
        return size

    scheduler = SimpleNamespace(
        _orig_replay_boundary_split=original,
        mamba_partial_cache_hit=partial,
        block_size=scheduler_block,
        cache_config=SimpleNamespace(block_size=16),
        num_hash_lookahead_tokens=lookahead,
    )
    request = SimpleNamespace(num_computed_tokens=computed, num_prompt_tokens=tokens, num_tokens=tokens)
    assert SchedulerPatch._mamba_block_aligned_split(scheduler, request, size, local, external) == expected
    assert calls == [(request, size, local, external)]
