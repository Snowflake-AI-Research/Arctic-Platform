from types import ModuleType

import pytest
import torch

from arctic_platform.inference.vllm import qwen4_cache_options, sparse_topk_order


@pytest.mark.parametrize("key", ["arctic_packed_kv_pages", "arctic_window_prefix_hits"])
def test_unavailable_qwen4_cache_options_are_rejected(monkeypatch, key):
    import vllm.config

    class Config:
        def __init__(self, options):
            self.additional_config = options
            self.__post_init__()

        def __post_init__(self):
            self.initialized = True

    monkeypatch.setattr(vllm.config, "VllmConfig", Config)
    qwen4_cache_options.ensure_qwen4_cache_options_guard()
    qwen4_cache_options.ensure_qwen4_cache_options_guard()
    assert Config(None).initialized
    assert Config({key: False}).initialized
    with pytest.raises(ValueError, match="not supported"):
        Config({key: True})
    with pytest.raises(ValueError, match="boolean"):
        Config({key: "true"})


def test_qwen4_topk_forwards_new_arguments_and_sorts(monkeypatch):
    from vllm.models.glm5next.nvidia import ops as glm_ops
    from vllm.models.qwen4_exp.nvidia import ops as qwen_ops

    glm = ModuleType("kpool_compress")
    qsa = ModuleType("qsa_indexer")
    seen = []

    def expand(pools, seq_lens, size, *, seq_offset, out):
        seen.append((pools.tolist(), seq_offset, out))

    glm.expand_pools_and_append_tail = expand

    def topk(logits, visible, token_topk, ratio, blocks, workspace, topk_backend, *, prefill):
        seen.append((topk_backend, prefill))
        blocks.copy_(torch.tensor([[3, -1, 1]], dtype=torch.int32))

    qsa._topk = topk
    monkeypatch.setattr(glm_ops, "kpool_compress", glm, raising=False)
    monkeypatch.setattr(qwen_ops, "qsa_indexer", qsa, raising=False)
    monkeypatch.setattr(sparse_topk_order, "_PATCHED", False)
    sparse_topk_order.apply_sparse_topk_order_fix()
    blocks = torch.empty((1, 3), dtype=torch.int32)
    qsa._topk(None, None, 1, 4, blocks, None, "triton", prefill=True)
    assert seen == [("triton", True)]
    assert blocks.tolist() == [[1, 3, -1]]
    seen.clear()
    glm.expand_pools_and_append_tail(torch.tensor([[3, -1, 1]]), None, 4, seq_offset=1, out="target")
    assert seen == [([[1, 3, -1]], 1, "target")]


def test_router_replay_targets_connector_that_commits_output():
    from vllm.distributed.aux_output_connector import worker

    from arctic_platform.inference.vllm.own_route_rows import AuxOutputWorkerOwnRowsPatch

    target = getattr(worker, "InlineAuxOutputWorkerConnector", worker.AuxOutputWorkerConnector)
    assert AuxOutputWorkerOwnRowsPatch._arctic_patch_target is target
    assert callable(target._commit_output)
