from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.utils import AttentionGroup, KVBlockZeroer

from arctic_platform.inference.vllm.hybrid_state_fixes import (
    KVBlockZeroerPatch,
    MambaManagerPatch,
    SingleTypeKVCacheManagerPatch,
    _sanitize_stale_gdn_metadata,
    apply_hybrid_state_fixes,
)


def test_stale_gdn_rows_are_nulled_and_clamped():
    metadata = SimpleNamespace(
        num_accepted_tokens=torch.tensor([0, 2], dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor(
            [[11, 12, 13], [21, 22, 23]], dtype=torch.int32),
    )

    result = _sanitize_stale_gdn_metadata(metadata)

    assert result is metadata
    torch.testing.assert_close(metadata.num_accepted_tokens,
                               torch.tensor([1, 2], dtype=torch.int32))
    torch.testing.assert_close(
        metadata.spec_state_indices_tensor,
        torch.tensor(
            [[NULL_BLOCK_ID] * 3, [21, 22, 23]], dtype=torch.int32),
    )


def test_mamba_managers_record_blocks_when_zeroing_is_enabled():
    manager = SimpleNamespace()

    def original_init(*args):
        manager._record_new_block_ids = False

    manager._orig_init = original_init
    spec = MambaSpec(
        block_size=4,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )

    SingleTypeKVCacheManagerPatch.__init__(
        manager,
        spec,
        object(),
        False,
        0,
        4,
        needs_kv_cache_zeroing=True,
    )

    assert manager._record_new_block_ids


def test_align_mode_without_zeroing_delegates_without_recording():
    manager = SimpleNamespace(mamba_cache_mode="align")

    def original_init(*args):
        manager._record_new_block_ids = False

    manager._orig_init = original_init
    manager._orig_allocate_new_blocks = (
        lambda request_id, num_tokens, num_tokens_main_model: ["delegated"])
    spec = MambaSpec(
        block_size=4,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )

    SingleTypeKVCacheManagerPatch.__init__(
        manager,
        spec,
        object(),
        False,
        0,
        4,
        needs_kv_cache_zeroing=False,
    )
    result = MambaManagerPatch.allocate_new_blocks(manager, "request", 8, 8)

    assert not manager._record_new_block_ids
    assert result == ["delegated"]


def test_align_mode_records_only_physical_allocations():

    class BlockPool:

        def __init__(self):
            self.next_id = 7

        def get_new_blocks(self, count):
            blocks = [
                SimpleNamespace(block_id=block_id)
                for block_id in range(self.next_id, self.next_id + count)
            ]
            self.next_id += count
            return blocks

    pool = BlockPool()
    manager = SimpleNamespace(
        mamba_cache_mode="align",
        _record_new_block_ids=True,
        block_pool=pool,
        new_block_ids=[],
    )
    relocated_block = SimpleNamespace(block_id=3)
    manager._orig_allocate_new_blocks = (
        lambda request_id, num_tokens, num_tokens_main_model:
        [relocated_block, *pool.get_new_blocks(2)])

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
        mamba_cache_mode="align",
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
        {
            layer_name:
            SimpleNamespace(kv_cache=[conv_state, recurrent_state])
        },
        num_blocks=4,
    )

    assert zeroer._meta is not None
    addresses = set(zeroer._meta[0].tolist())
    assert addresses == {conv_state.data_ptr(), recurrent_state.data_ptr()}


def test_packed_cache_bound_to_kernel_blocks_matches_upstream_zeroer():
    device = torch.device("cpu")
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
    packed = torch.zeros((num_blocks, 3, 4, 16), dtype=torch.float32)
    kv_cache = group.map_kv_cache_to_kernel_blocks(packed[:, :1])
    assert group.kernel_block_stride
    assert kv_cache.shape[0] % num_blocks != 0
    static_forward_context = {layer_name: SimpleNamespace(kv_cache=kv_cache)}

    expected = KVBlockZeroer(device, [group], [8], static_forward_context,
                             num_blocks)
    zeroer = SimpleNamespace()
    KVBlockZeroerPatch.__init__(zeroer, device, [group], [8],
                                static_forward_context, num_blocks)

    assert zeroer._meta is not None
    for actual, reference in zip(zeroer._meta, expected._meta):
        if isinstance(reference, torch.Tensor):
            torch.testing.assert_close(actual, reference)
        else:
            assert actual == reference


def _hybrid_kv_cache_manager(hash_block_size, dcp, checkpoint_blocks, max_model_len=1 << 16):
    apply_hybrid_state_fixes()
    mamba = MambaSpec(
        block_size=640,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_prefill_checkpoint_blocks=checkpoint_blocks,
        prefill_checkpoint_alignment=16 if checkpoint_blocks else None,
    )
    mla = MLAAttentionSpec(
        block_size=640, num_kv_heads=1, head_size=1, dtype=torch.float32)
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["kda"], mamba),
                         KVCacheGroupSpec(["mla"], mla)],
    )
    return KVCacheManager(
        config,
        max_model_len=max_model_len,
        enable_caching=True,
        hash_block_size=hash_block_size,
        scheduler_block_size=640 * dcp,
        dcp_world_size=dcp,
    )


@pytest.mark.parametrize("dcp", [1, 8])
def test_hits_inside_a_checkpointed_mamba_block_are_refused(dcp):
    with pytest.raises(ValueError, match="prefix_match_unit=640"):
        _hybrid_kv_cache_manager(hash_block_size=64, dcp=dcp, checkpoint_blocks=1)


def test_short_context_cannot_run_past_an_internal_checkpoint():
    _hybrid_kv_cache_manager(64, 1, 1, max_model_len=1280)


@pytest.mark.parametrize("hash_block_size, dcp, checkpoint_blocks",
                         [(640, 1, 1), (640, 8, 1), (64, 1, 0)])
def test_block_aligned_hits_or_no_checkpoints_are_accepted(
        hash_block_size, dcp, checkpoint_blocks):
    _hybrid_kv_cache_manager(hash_block_size, dcp, checkpoint_blocks)
@pytest.mark.parametrize("blocks_before_tail", [40, 41])
@pytest.mark.parametrize("scheduler_blocks", [1, 2, 3])
def test_resend_hits_at_the_replay_boundary_when_block_sizes_differ(blocks_before_tail, scheduler_blocks):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig,
                                            KVCacheGroupSpec, SlidingWindowSpec)
    from vllm.v1.request import Request

    from arctic_platform.inference.vllm.hybrid_state_fixes import apply_hybrid_state_fixes

    apply_hybrid_state_fixes()
    init_none_hash(sha256)
    A, budget, num_spec = 16, 96, 7
    scheduler_block_size = scheduler_blocks * A
    prompt = list(range(1000, 1000 + A * blocks_before_tail + 5))
    f32 = torch.float32
    manager = KVCacheManager(
        KVCacheConfig(
            num_blocks=4096,
            kv_cache_tensors=[],
            prefix_cache_retention_interval=0,
            kv_cache_groups=[
                KVCacheGroupSpec(["attn"], FullAttentionSpec(
                    block_size=A, num_kv_heads=1, head_size=1, dtype=f32)),
                KVCacheGroupSpec(["gdn"], MambaSpec(
                    block_size=A, shapes=((1, 1),), dtypes=(f32,),
                    mamba_cache_mode="align", num_speculative_blocks=num_spec)),
                KVCacheGroupSpec(["draft"], SlidingWindowSpec(
                    block_size=scheduler_block_size, num_kv_heads=1, head_size=1, dtype=f32,
                    sliding_window=4 * A)),
            ],
        ),
        max_model_len=8192,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=A,
        enable_caching=True,
        use_eagle=False,
    )
    scheduler = SimpleNamespace(
        _orig_mamba_block_aligned_split=lambda *args: Scheduler._orig_mamba_block_aligned_split(scheduler, *args),
        block_size=scheduler_block_size,
        cache_config=SimpleNamespace(block_size=A),
        hash_block_size=A,
        use_eagle_block_drop=False,
        num_hash_lookahead_tokens=0,
        max_num_scheduled_tokens=budget,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=False,
        mamba_prefill_checkpoint_alignment=None,
    )

    def send(request_id):
        params = SamplingParams(max_tokens=1)
        params.update_from_generation_config({}, eos_token_id=0)
        request = Request(request_id=request_id, prompt_token_ids=prompt, mm_features=None,
                          sampling_params=params, pooling_params=None,
                          block_hasher=get_request_block_hasher(A, sha256))
        hit_blocks, hit, *_ = manager.get_computed_blocks(request)
        local = hit
        while request.num_computed_tokens < request.num_tokens:
            n = Scheduler._mamba_block_aligned_split(
                scheduler, request, min(request.num_tokens - request.num_computed_tokens - local, budget), local)
            assert manager.allocate_slots(request, n, num_new_computed_tokens=local,
                                          new_computed_blocks=hit_blocks if local else None,
                                          num_lookahead_tokens=num_spec) is not None
            request.num_computed_tokens += local + n
            local = 0
            manager.new_step_starts()
        manager.free(request)
        manager.new_step_starts()
        return hit

    replay_boundary = (len(prompt) - 1) // scheduler_block_size * scheduler_block_size
    assert [send(f"send{i}") for i in range(3)] == [0, replay_boundary, replay_boundary]
