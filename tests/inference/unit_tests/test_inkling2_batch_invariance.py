from types import SimpleNamespace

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


class _Custom:
    """A custom all-reduce that serves every input and multiplies it by the world size."""

    disabled = False

    def __init__(self, batch_invariant):
        self.batch_invariant = batch_invariant

    def should_custom_ar(self, x):
        return True

    def custom_all_reduce(self, x):
        return x * 8


def _layers_sum(monkeypatch, custom):
    torch = pytest.importorskip("torch")
    distributed = pytest.importorskip("vllm.distributed")
    determinism = pytest.importorskip("vllm.model_executor.determinism.batch_invariant")
    tp = SimpleNamespace(world_size=8, device_communicator=SimpleNamespace(ca_comm=custom))
    monkeypatch.setattr(distributed, "get_tp_group", lambda: tp)
    monkeypatch.setattr(inkling2, "_data_group", lambda group: "fixed-order group")
    monkeypatch.setattr(determinism, "all_reduce_batch_invariant", lambda x, group: (x * 0, group))
    return inkling2.all_reduce(torch.ones(2, 16))


def test_the_layers_sum_on_the_custom_all_reduce_when_it_keeps_rank_order(monkeypatch):
    out = _layers_sum(monkeypatch, _Custom(batch_invariant=True))
    assert out.unique().tolist() == [8.0]


def test_the_layers_sum_in_rank_order_over_nccl_without_a_batch_invariant_custom_all_reduce(monkeypatch):
    out, group = _layers_sum(monkeypatch, _Custom(batch_invariant=False))
    assert group == "fixed-order group" and out.unique().tolist() == [0.0]


class _Processor:
    use_all_gather = True

    def __init__(self, marked):
        if marked:
            self.gather_unpinned = True


def _gather(monkeypatch, marked):
    torch = pytest.importorskip("torch")
    distributed = pytest.importorskip("vllm.distributed")
    monkeypatch.setattr(distributed, "get_tp_group", lambda: SimpleNamespace(world_size=2, device_group="pinned"))
    monkeypatch.setattr(inkling2, "_data_group", lambda group: "unpinned")
    monkeypatch.setattr(inkling2, "_DEFAULT_GATHER_LOGITS", lambda self, logits: "vllm's gather")

    def all_gather_into_tensor(out, x, group):
        assert group == "unpinned"
        out[0].copy_(x)
        out[1].copy_(x + 100)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", all_gather_into_tensor)
    logits = torch.arange(6.0).view(2, 3)
    return inkling2.gather_logits(_Processor(marked), logits), logits


def test_inkling2_logits_are_the_vocab_shards_in_rank_order(monkeypatch):
    out, logits = _gather(monkeypatch, marked=True)
    assert out.tolist() == [row + [x + 100 for x in row] for row in logits.tolist()]


def test_other_heads_gather_as_vllm_does(monkeypatch):
    out, _ = _gather(monkeypatch, marked=False)
    assert out == "vllm's gather"
