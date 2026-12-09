from dataclasses import dataclass
from types import SimpleNamespace
import pickle

import numpy as np
import pytest
import torch
from arctic_platform.testing_utils import require_torch_gpu

from arctic_platform.inference.vllm.spec_decode_grammar import (
    attach_spec_token_ids, mask_unvalidated_drafts_v2,
)


@dataclass
class InputBatch:
    req_ids: list
    num_draft_tokens: int
    num_draft_tokens_per_req: np.ndarray
    cu_num_logits_np: np.ndarray
    input_ids: torch.Tensor
    logits_indices: torch.Tensor
    idx_mapping_np: np.ndarray
    idx_mapping: torch.Tensor
    expanded_idx_mapping: torch.Tensor
    expanded_local_pos: torch.Tensor


def test_masks_only_unvalidated_structured_drafts_without_mutating_batch():
    queries = [[1, 10, 11, 12], [2, 20, 21, 22], [3], [4, 40, 41, 42], [5, 50, 51]]
    ids, indices, cumulative = [], [], [0]
    for query in queries:
        ids += [0, 0]
        indices += range(len(ids), len(ids) + len(query))
        ids += query
        cumulative.append(cumulative[-1] + len(query))
    batch = InputBatch(
        ["a", "b", "c", "d", "e"], 11,
        np.array([3, 3, 0, 3, 2]), np.array(cumulative),
        torch.tensor(ids), torch.tensor(indices),
        np.array([4, 2, 0, 3, 1]), torch.tensor([4, 2, 0, 3, 1]),
        torch.tensor([4]*4 + [2]*4 + [0] + [3]*4 + [1]*3),
        torch.tensor([0, 1, 2, 3]*2 + [0] + [0, 1, 2, 3] + [0, 1, 2]),
    )
    pytest.importorskip("vllm")
    from vllm.v1.core.sched.output import GrammarOutput

    grammar = GrammarOutput(["a", "b", "d"], np.zeros((1, 1), dtype=np.int32))
    scheduled = {"a": [10, 11, 12], "b": [20, -1, -1], "d": [-1], "e": [50, 51]}
    attach_spec_token_ids(grammar, SimpleNamespace(scheduled_spec_decode_tokens=scheduled))
    scheduled["b"][1] = 21
    grammar = pickle.loads(pickle.dumps(grammar))
    masked = mask_unvalidated_drafts_v2(grammar, batch)
    if hasattr(grammar, "spec_token_ids"):
        expected = [1, 10, 11, 12, 2, 20, -1, -1, 3, 4, -1, -1, -1, 5, 50, 51]
    else:
        # vLLM 0.35's GrammarOutput is slotted: every draft of a structured request is masked.
        expected = [1, -1, -1, -1, 2, -1, -1, -1, 3, 4, -1, -1, -1, 5, 50, 51]
    assert masked.input_ids[batch.logits_indices].tolist() == expected
    assert batch.input_ids[batch.logits_indices].tolist() == sum(queries, [])


def test_no_placeholder_returns_original_batch():
    batch = InputBatch(["a"], 2, np.array([2]), np.array([0, 3]), torch.tensor([1, 2, 3]), torch.arange(3),
                       np.array([0]), torch.tensor([0]), torch.tensor([0, 0, 0]), torch.tensor([0, 1, 2]))
    assert mask_unvalidated_drafts_v2(SimpleNamespace(spec_token_ids={"a": [2, 3]}), batch) is batch


def test_adaptive_layout_uses_device_expansion_and_preserves_runner_metadata():
    batch = InputBatch(["a", "b"], 3, np.array([2, 2]), np.array([0, 3, 5]),
                       torch.tensor([1, 10, 2, 20, 21]), torch.arange(5),
                       np.array([3, 1]), torch.tensor([3, 1]),
                       torch.tensor([3, 3, 1, 1, 1]), torch.tensor([0, 1, 0, 1, 2]))
    batch._arctic_invalid_draft_inputs = "metadata"
    masked = mask_unvalidated_drafts_v2(SimpleNamespace(spec_token_ids={"a": [-1, -1], "b": [20, -1]}), batch)
    assert masked.input_ids.tolist() == [1, -1, 2, 20, -1]
    assert masked._arctic_invalid_draft_inputs == "metadata"


def test_missing_scheduler_metadata_rejects_structured_drafts():
    batch = InputBatch(["a", "b"], 2, np.array([1, 1]), np.array([0, 2, 4]),
                       torch.tensor([1, 2, 3, 4]), torch.arange(4),
                       np.array([0, 1]), torch.tensor([0, 1]), torch.tensor([0, 0, 1, 1]),
                       torch.tensor([0, 1, 0, 1]))
    grammar = SimpleNamespace(structured_output_request_ids=["a"])
    assert mask_unvalidated_drafts_v2(grammar, batch).input_ids.tolist() == [1, -1, 3, 4]


def test_install_patches_scheduler_and_v2_once(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from arctic_platform.inference.vllm.spec_decode_grammar import ensure_spec_decode_grammar_fix

    monkeypatch.setattr(Scheduler, "get_grammar_bitmask", Scheduler.get_grammar_bitmask)
    monkeypatch.setattr(GPUModelRunner, "sample", GPUModelRunner.sample)
    ensure_spec_decode_grammar_fix()
    scheduler, sample = Scheduler.get_grammar_bitmask, GPUModelRunner.sample
    ensure_spec_decode_grammar_fix()
    assert Scheduler.get_grammar_bitmask is scheduler
    assert GPUModelRunner.sample is sample
    assert scheduler._arctic_spec_grammar and sample._arctic_spec_grammar


def test_install_wraps_a_runner_patch_installed_after_required_patch(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from arctic_platform.inference.vllm.spec_decode_grammar import ensure_spec_decode_grammar_fix

    monkeypatch.setattr(Scheduler, "get_grammar_bitmask", Scheduler.get_grammar_bitmask)
    monkeypatch.setattr(GPUModelRunner, "sample", lambda self, hidden, batch, grammar: batch)
    ensure_spec_decode_grammar_fix()
    batch = InputBatch(["a"], 1, np.array([1]), np.array([0, 2]), torch.tensor([1, 2]), torch.arange(2),
                       np.array([0]), torch.tensor([0]), torch.tensor([0, 0]), torch.tensor([0, 1]))
    result = GPUModelRunner.sample(None, None, batch, SimpleNamespace(spec_token_ids={"a": [-1]}))
    assert result.input_ids.tolist() == [1, -1]


@require_torch_gpu
def test_unvalidated_draft_is_rejected_by_gpu_sampler():
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    device = torch.device("cuda")
    batch = InputBatch(["a"], 2, np.array([2]), np.array([0, 3]),
                       torch.tensor([3, 5, 6], device=device), torch.arange(3, device=device),
                       np.array([0]), torch.tensor([0], device=device),
                       torch.tensor([0, 0, 0], device=device), torch.tensor([0, 1, 2], device=device))
    masked = mask_unvalidated_drafts_v2(SimpleNamespace(spec_token_ids={"a": [5, -1]}), batch)
    positions = torch.tensor([10, 11, 12], device=device)
    logits = torch.full((3, 16), -10.0, device=device)
    logits[torch.arange(3, device=device), torch.tensor([5, 6, 7], device=device)] = 10

    def verify(input_ids):
        drafts, pos = gather_draft_sampled(input_ids, positions, batch.logits_indices,
                                           batch.expanded_idx_mapping, batch.expanded_local_pos,
                                           torch.tensor([1], dtype=torch.int32, device=device))
        return rejection_sample(logits, None, drafts, torch.tensor([0, 3], dtype=torch.int32, device=device),
                                pos, batch.idx_mapping, batch.expanded_idx_mapping, batch.expanded_local_pos,
                                torch.zeros(1, device=device), torch.zeros(1, dtype=torch.int64, device=device), 2)

    original_tokens, original_count = verify(batch.input_ids)
    tokens, count = verify(masked.input_ids)
    assert original_count.tolist() == [3]
    assert original_tokens[0, :3].tolist() == [5, 6, 7]
    assert count.tolist() == [2]
    assert tokens[0, :2].tolist() == [5, 6]
