import pytest
import torch

from arctic_platform.inference.vllm import deepseek_v41_batch_invariance as deepseek


def test_topk_rows_come_out_ascending_with_unused_entries_last():
    indices = torch.tensor([[7, -1, 3, 9, -1], [4, 2, 8, 1, 0]], dtype=torch.int32)
    deepseek.sort_topk_indices(indices)
    assert indices.tolist() == [[3, 7, 9, -1, -1], [0, 1, 2, 4, 8]]


def test_one_set_of_indices_in_any_order_sorts_to_one_row():
    torch.manual_seed(0)
    selected = torch.randperm(1000)[:512].to(torch.int32)
    rows = torch.stack([selected[torch.randperm(512)] for _ in range(4)])
    deepseek.sort_topk_indices(rows)
    assert all(torch.equal(row, rows[0]) for row in rows)


def test_the_patch_applies_only_when_requested(monkeypatch):
    attention = pytest.importorskip("vllm.models.deepseek_v41.attention")
    quantization = pytest.importorskip("vllm.models.deepseek_v41.nvidia.quantization")
    from vllm.v1.attention.backend import AttentionBackend

    monkeypatch.setattr(deepseek, "_APPLIED", False)
    monkeypatch.delenv(deepseek.ENV_VAR, raising=False)
    original = attention.DeepseekV4Attention._sparse_indexer_and_attn
    deepseek.ensure_deepseek_v41_batch_invariance()
    assert attention.DeepseekV4Attention._sparse_indexer_and_attn is original

    monkeypatch.setenv(deepseek.ENV_VAR, "1")
    monkeypatch.setattr(attention.DeepseekV4Attention, "_sparse_indexer_and_attn", original)
    monkeypatch.setattr(quantization, "GEMV_MAX_ROWS", quantization.GEMV_MAX_ROWS)
    monkeypatch.setattr(AttentionBackend, "supports_batch_invariance", AttentionBackend.supports_batch_invariance)
    deepseek.ensure_deepseek_v41_batch_invariance()
    assert attention.DeepseekV4Attention._sparse_indexer_and_attn is deepseek._sparse_indexer_and_attn
    assert quantization.GEMV_MAX_ROWS == 0

    class SparseSwa(AttentionBackend):
        @staticmethod
        def get_name():
            return "DEEPSEEK_SPARSE_SWA"

    class Other(SparseSwa):
        @staticmethod
        def get_name():
            return "SOMETHING_ELSE"

    assert SparseSwa.supports_batch_invariance() and not Other.supports_batch_invariance()
