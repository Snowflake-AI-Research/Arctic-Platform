import pytest
import torch

from arctic_platform.inference.vllm import deepseek_v41_batch_invariance as deepseek


def test_topk_rows_come_out_ascending_with_unused_entries_last():
    indices = torch.tensor([[7, -1, 3, 9, -1], [4, 2, 8, 1, 0]], dtype=torch.int32)
    deepseek.sort_topk_indices(indices)
    assert indices.tolist() == [[3, 7, 9, -1, -1], [0, 1, 2, 4, 8]]


@pytest.mark.parametrize(
    ("targets", "expected"),
    [(None, True), (["wq_a", "wkv", "wq_b", "wo_b"], False), (["wq_a", "experts"], True), (["w2"], True)],
)
def test_experts_take_lora_only_when_the_targets_reach_them(targets, expected):
    class LoRAConfig:
        target_modules = targets

    assert deepseek.experts_take_lora(LoRAConfig()) is expected
    assert deepseek.experts_take_lora(None) is False


def test_one_set_of_indices_in_any_order_sorts_to_one_row():
    torch.manual_seed(0)
    selected = torch.randperm(1000)[:512].to(torch.int32)
    rows = torch.stack([selected[torch.randperm(512)] for _ in range(4)])
    deepseek.sort_topk_indices(rows)
    assert all(torch.equal(row, rows[0]) for row in rows)


def test_the_patch_applies_only_when_requested(monkeypatch):
    attention = pytest.importorskip("vllm.models.deepseek_v41.attention")
    quantization = pytest.importorskip("vllm.models.deepseek_v41.nvidia.quantization")
    hopper = pytest.importorskip("vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention")
    model = pytest.importorskip("vllm.models.deepseek_v41.nvidia.model")
    from vllm.v1.attention.backend import AttentionBackend

    monkeypatch.setattr(deepseek, "_APPLIED", False)
    monkeypatch.delenv(deepseek.ENV_VAR, raising=False)
    original = attention.DeepseekV4Attention._sparse_indexer_and_attn
    deepseek.ensure_deepseek_v41_batch_invariance()
    assert attention.DeepseekV4Attention._sparse_indexer_and_attn is original

    monkeypatch.setenv(deepseek.ENV_VAR, "1")
    monkeypatch.setattr(attention.DeepseekV4Attention, "_sparse_indexer_and_attn", original)
    monkeypatch.setattr(quantization, "GEMV_MAX_ROWS", quantization.GEMV_MAX_ROWS)
    monkeypatch.setattr(hopper, "sparse_mla", hopper.sparse_mla)
    monkeypatch.setattr(model.DeepseekV4Model, "_decoder_replay_supported",
                        model.DeepseekV4Model._decoder_replay_supported)  # fmt: skip
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    monkeypatch.setattr(FusedMoEConfig, "__post_init__", FusedMoEConfig.__post_init__)
    from vllm.distributed.device_communicators import cuda_communicator

    monkeypatch.setattr(cuda_communicator.CudaCommunicator, "all_reduce", cuda_communicator.CudaCommunicator.all_reduce)
    monkeypatch.setattr(model.DeepseekV4Model, "__init__", model.DeepseekV4Model.__init__)
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.models.deepseek_v4.nvidia.ops import o_proj

    monkeypatch.setattr(GateLinear, "forward", GateLinear.forward)
    monkeypatch.setattr(o_proj, "deep_gemm_fp8_o_proj", o_proj.deep_gemm_fp8_o_proj)
    monkeypatch.setattr(AttentionBackend, "supports_batch_invariance", AttentionBackend.supports_batch_invariance)
    deepseek.ensure_deepseek_v41_batch_invariance()
    assert attention.DeepseekV4Attention._sparse_indexer_and_attn is deepseek._sparse_indexer_and_attn
    assert quantization.GEMV_MAX_ROWS == 0
    assert getattr(hopper.sparse_mla, "_arctic_pinned", False)
    assert not model.DeepseekV4Model._decoder_replay_supported(None, None, 0)
    assert getattr(cuda_communicator.CudaCommunicator.all_reduce, "_arctic_multimem", False)
    assert getattr(GateLinear.forward, "_arctic_cublaslt", False)
    assert o_proj.deep_gemm_fp8_o_proj.__module__ == deepseek.__name__

    class SparseSwa(AttentionBackend):
        @staticmethod
        def get_name():
            return "DEEPSEEK_SPARSE_SWA"

    class Other(SparseSwa):
        @staticmethod
        def get_name():
            return "SOMETHING_ELSE"

    assert SparseSwa.supports_batch_invariance() and not Other.supports_batch_invariance()


def _stable_topk(logits, starts, ends, k):
    logits = torch.tensor(logits)
    out = torch.full((logits.shape[0], k + 2), 7, dtype=torch.int32)
    deepseek.stable_topk(
        logits,
        None if starts is None else torch.tensor(starts, dtype=torch.int32),
        torch.tensor(ends, dtype=torch.int32),
        out,
        k,
        row_chunk=1,
    )
    return out.tolist()


def test_tied_scores_go_to_the_lower_position_and_come_out_ascending():
    logits = [[0.5, 0.9, 0.5, 0.5, 0.1]]
    assert _stable_topk(logits, None, [5], 3) == [[0, 1, 2, -1, -1]]


def test_rows_select_within_their_range_relative_to_its_start():
    logits = [[9.0, 0.2, 0.8, 0.5, 0.7]]
    assert _stable_topk(logits, [1], [5], 2) == [[1, 3, -1, -1]]


def test_short_rows_fill_with_minus_one():
    logits = [[0.3, 0.1, 5.0, 5.0]]
    assert _stable_topk(logits, None, [2], 3) == [[0, 1, -1, -1, -1]]


def test_a_masked_candidate_inside_the_row_outranks_columns_outside_it():
    inf = float("inf")
    logits = [[1.0, 2.0, -inf, 0.5, 3.0]]
    assert _stable_topk(logits, [2], [4], 2) == [[0, 1, -1, -1]]
