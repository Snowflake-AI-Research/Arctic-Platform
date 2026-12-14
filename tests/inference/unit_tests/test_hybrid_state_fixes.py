from types import SimpleNamespace

import pytest
import torch
import vllm
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_cache_interface import KVCacheGroupSpec
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup
from vllm.v1.worker.utils import KVBlockZeroer

from arctic_platform.inference.vllm.hybrid_state_fixes import KVBlockZeroerPatch
from arctic_platform.inference.vllm.hybrid_state_fixes import MambaManagerPatch
from arctic_platform.inference.vllm.hybrid_state_fixes import SingleTypeKVCacheManagerPatch
from arctic_platform.inference.vllm.hybrid_state_fixes import _sanitize_stale_gdn_metadata
from arctic_platform.inference.vllm.hybrid_state_fixes import apply_hybrid_state_fixes
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.inference.utils import VLLM_VERSION_QWEN4

vllm_034_only = pytest.mark.skipif(vllm.__version__ == VLLM_VERSION_QWEN4, reason="vLLM 0.34 cache manager API")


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


@vllm_034_only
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


@vllm_034_only
def test_align_mode_without_zeroing_delegates_without_recording():
    manager = SimpleNamespace(mamba_cache_mode="align")

    def original_init(*args):
        manager._record_new_block_ids = False

    manager._orig_init = original_init
    manager._orig_allocate_new_blocks = lambda request_id, num_tokens, num_tokens_main_model: ["delegated"]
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


@vllm_034_only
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
        mamba_cache_mode="align",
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


@vllm_034_only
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
