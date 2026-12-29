import pytest
import torch

from arctic_platform.inference.vllm import qwen4_batch_invariance as qwen4


def _topk(logits, visible, k):
    out = torch.full((logits.shape[0], k), 7, dtype=torch.int32)
    qwen4.stable_block_topk(logits, torch.tensor(visible, dtype=torch.int32), k, out)
    return out.tolist()


def test_a_row_keeps_its_highest_blocks_in_block_order():
    logits = torch.tensor([[0.1, 0.9, 0.3, 0.7, 0.5]])
    assert _topk(logits, [5], 3) == [[1, 3, 4]]


def test_tied_scores_go_to_the_lower_block():
    logits = torch.tensor([[0.5, 0.2, 0.5, 0.5, 0.1]])
    assert _topk(logits, [5], 2) == [[0, 2]]


def test_blocks_past_the_visible_count_are_never_kept():
    logits = torch.tensor([[0.1, 0.2, 0.3, 9.0, 9.0]])
    assert _topk(logits, [3], 2) == [[1, 2]]


def test_a_row_with_fewer_visible_blocks_than_k_keeps_them_all_first():
    logits = torch.tensor([[0.3, 0.1, 5.0, 5.0]])
    assert _topk(logits, [2], 3)[0][:2] == [0, 1]


def test_wider_logits_from_a_longer_batch_mate_do_not_change_the_selection():
    torch.manual_seed(0)
    row = torch.randint(0, 4, (1, 40)).float()  # many ties
    wide = torch.cat((row, torch.randn(1, 24)), dim=1)
    assert _topk(row, [40], 16) == _topk(wide, [40], 16)


def test_fewer_columns_than_k_pads_with_minus_one():
    assert _topk(torch.tensor([[1.0, 2.0]]), [2], 4) == [[0, 1, -1, -1]]


def test_the_sparse_attention_config_is_one_for_every_batch():
    pytest.importorskip("triton")
    configs = {qwen4._select_config(rows, 2, prefill, 2051) for rows in (1, 12, 16, 4096) for prefill in (True, False)}
    assert configs == {(64, 2, 33, 1)}


def test_the_patch_applies_only_when_requested(monkeypatch):
    pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
    from vllm.models.qwen4_exp.nvidia.ops import qsa
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    monkeypatch.setattr(qwen4, "_APPLIED", False)
    monkeypatch.delenv(qwen4.ENV_VAR, raising=False)
    original = qsa_indexer._topk
    qwen4.ensure_qwen4_batch_invariance()
    assert qsa_indexer._topk is original

    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend

    monkeypatch.setenv(qwen4.ENV_VAR, "1")
    monkeypatch.setattr(qsa_indexer, "_topk", original)
    monkeypatch.setattr(qsa, "_select_config", qsa._select_config)
    monkeypatch.setattr(AttentionBackend, "supports_batch_invariance", AttentionBackend.supports_batch_invariance)
    monkeypatch.setattr(
        PleShortConvAttentionBackend,
        "supports_batch_invariance",
        PleShortConvAttentionBackend.supports_batch_invariance,
    )
    qwen4.ensure_qwen4_batch_invariance()
    assert qsa_indexer._topk is qwen4._topk and qsa._select_config is qwen4._select_config
    assert PleShortConvAttentionBackend.supports_batch_invariance()

    class QSA(AttentionBackend):
        @staticmethod
        def get_name():
            return "QWEN4_EXP_QSA_TRITON"

    class Other(QSA):
        @staticmethod
        def get_name():
            return "SOMETHING_ELSE"

    assert QSA.supports_batch_invariance() and not Other.supports_batch_invariance()
