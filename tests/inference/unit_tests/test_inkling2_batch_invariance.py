import pytest

from arctic_platform.inference.vllm import inkling2_batch_invariance as inkling2


class _Kernel:
    """Records Triton-style launches, ``kernel[grid](*args, **kwargs)``."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, kwargs))

        return launch


@pytest.mark.parametrize("block_d, num_warps, programs", [(128, 1, 1), (128, 2, 1), (32, 4, 4)])
def test_the_split_merge_takes_the_small_batch_tiling_at_every_batch(block_d, num_warps, programs):
    kernel = _Kernel()
    inkling2.PinnedCombine(kernel)[(300, 6, programs)](D=128, BLOCK_D=block_d, NUM_SPLITS=16, num_warps=num_warps)
    ((grid, kwargs),) = kernel.launches
    assert grid == (300, 6, 4)
    assert (kwargs["BLOCK_D"], kwargs["num_warps"], kwargs["NUM_SPLITS"]) == (32, 4, 16)


def test_local_decode_splits_do_not_depend_on_the_batch():
    pytest.importorskip("triton")
    pytest.importorskip("vllm.models.inkling2.nvidia.ops.attention")
    splits = {inkling2.decode_attention_splits(True, requests, 1, 6, 1, 1024) for requests in (1, 4, 300)}
    assert splits == {9}


def test_multi_token_queries_leave_the_split_path():
    pytest.importorskip("triton")
    pytest.importorskip("vllm.models.inkling2.nvidia.ops.attention")
    assert inkling2.decode_attention_splits(True, 4, 2, 6, 1, 1024) == 0
    assert inkling2.decode_attention_splits(False, 4, 5, 6, 1, 1024) == 0
