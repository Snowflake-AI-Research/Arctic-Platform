from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from arctic_platform.inference.vllm.spec_decode_grammar import (
    attach_spec_token_ids,
    clear_sample_metadata,
    metadata_for_sample,
    reject_unvalidated_drafts,
    stage_sample_metadata,
)


@dataclass
class _Metadata:
    draft_token_ids: torch.Tensor
    num_draft_tokens: list


@dataclass
class _Grammar:
    spec_token_ids: dict = field(default_factory=dict)


def test_reject_unvalidated_drafts_keeps_checked_drafts_only():
    # Requests a, b, c (no drafts), d, e. e is not in the grammar output.
    draft_ids = torch.tensor(
        [10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41], dtype=torch.int32
    )
    metadata = _Metadata(draft_ids.clone(), [3, 3, 0, 3, 2])
    grammar = _Grammar(
        {
            "a": [10, 11, 12],
            "b": [20, -1, -1],
            "d": [-1, -1, -1],
        }
    )

    rejected = reject_unvalidated_drafts(
        grammar, ["a", "b", "c", "d", "e"], metadata
    )

    assert rejected is not metadata
    assert rejected.draft_token_ids.tolist() == [
        10, 11, 12, 20, -1, -1, -1, -1, -1, 40, 41
    ]
    assert metadata.draft_token_ids.tolist() == draft_ids.tolist()


def test_reject_unvalidated_drafts_returns_same_metadata_when_rows_match():
    metadata = _Metadata(torch.tensor([10, 11, 12], dtype=torch.int32), [3])

    rejected = reject_unvalidated_drafts(
        _Grammar({"a": [10, 11, 12]}), ["a"], metadata
    )

    assert rejected is metadata


def test_reject_from_first_placeholder_covers_the_runners_longer_draft_span():
    metadata = _Metadata(torch.tensor([8, 9, 10], dtype=torch.int32), [3])

    rejected = reject_unvalidated_drafts(_Grammar({"a": [-1]}), ["a"], metadata)

    assert rejected.draft_token_ids.tolist() == [-1, -1, -1]


def test_attach_spec_token_ids_snapshots_the_scheduled_drafts():
    scheduled = {"a": [-1, 4], "b": [7]}
    grammar = SimpleNamespace(structured_output_request_ids=["a", "c"])
    scheduler_output = SimpleNamespace(scheduled_spec_decode_tokens=scheduled)

    attached = attach_spec_token_ids(grammar, scheduler_output)
    scheduled["a"].append(9)

    assert attached is grammar
    assert grammar.spec_token_ids == {"a": [-1, 4]}
    assert attach_spec_token_ids(None, scheduler_output) is None


def test_sample_override_does_not_replace_the_metadata_used_for_drafting():
    draft_ids = torch.tensor([20, 21, 22], dtype=torch.int32)
    metadata = _Metadata(draft_ids.clone(), [3])
    runner = SimpleNamespace(
        execute_model_state=SimpleNamespace(spec_decode_metadata=metadata),
        input_batch=SimpleNamespace(req_ids=["b"]),
    )
    grammar = _Grammar({"b": [20, -1, -1]})

    stage_sample_metadata(runner, grammar)
    try:
        verified = metadata_for_sample(runner, metadata)
        assert verified.draft_token_ids.tolist() == [20, -1, -1]
        assert runner.execute_model_state.spec_decode_metadata is metadata
        assert metadata.draft_token_ids.tolist() == draft_ids.tolist()
    finally:
        clear_sample_metadata(runner)

    assert metadata_for_sample(runner, metadata) is metadata


def test_grammar_output_keeps_spec_token_ids_across_pickle():
    pickle = pytest.importorskip("pickle")
    np = pytest.importorskip("numpy")
    pytest.importorskip("vllm")
    from vllm.v1.core.sched.output import GrammarOutput

    grammar = GrammarOutput(["a"], np.zeros((1, 1), dtype=np.int32))
    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens={"a": [-1, 5]}
    )
    attach_spec_token_ids(grammar, scheduler_output)

    restored = pickle.loads(pickle.dumps(grammar))

    assert restored.spec_token_ids == {"a": [-1, 5]}


def test_ensure_spec_decode_grammar_fix_is_idempotent():
    pytest.importorskip("vllm")
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from arctic_platform.inference.vllm.spec_decode_grammar import (
        ensure_spec_decode_grammar_fix,
    )

    ensure_spec_decode_grammar_fix()
    get_grammar_bitmask = Scheduler.get_grammar_bitmask
    sample_tokens = GPUModelRunner.sample_tokens
    sample = GPUModelRunner._sample

    ensure_spec_decode_grammar_fix()

    assert Scheduler.get_grammar_bitmask is get_grammar_bitmask
    assert GPUModelRunner.sample_tokens is sample_tokens
    assert GPUModelRunner._sample is sample
    assert get_grammar_bitmask._arctic_spec_grammar is True
    assert sample_tokens._arctic_spec_grammar is True
    assert sample._arctic_spec_grammar is True


def test_fix_reaches_model_runner_v2(monkeypatch):
    # vLLM 0.30.0 builds Model Runner V2 (vllm.v1.worker.gpu.model_runner) for
    # DFlash2 drafts, and V2 verifies input_ids[logits_indices]: entry r + 1 is
    # the draft checked at logits row r. Stand-ins replace the vLLM classes so
    # the real installer and wrappers run on CPU.
    import sys
    import types

    import numpy as np

    import arctic_platform.inference.utils as utils
    import arctic_platform.inference.vllm.spec_decode_grammar as sdg

    class Scheduler:
        def get_grammar_bitmask(self, scheduler_output):
            return SimpleNamespace(
                structured_output_request_ids=["a", "b", "d"])

        def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
            return None

    class GPUModelRunner:
        def sample_tokens(self, grammar_output):
            return None

        def _sample(self, logits, spec_decode_metadata):
            return None

    class GPUModelRunnerV2:
        def sample(self, hidden_states, input_batch, grammar_output):
            return input_batch.input_ids[input_batch.logits_indices].tolist()

    leaves = {
        "vllm.v1.core.sched.scheduler": {"Scheduler": Scheduler},
        "vllm.v1.worker.gpu_model_runner": {"GPUModelRunner": GPUModelRunner},
        "vllm.v1.worker.gpu.model_runner": {"GPUModelRunner": GPUModelRunnerV2},
    }
    for name, attrs in leaves.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            monkeypatch.setitem(
                sys.modules, ".".join(parts[:i]),
                types.ModuleType(".".join(parts[:i])))
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)
    monkeypatch.setattr(
        utils, "require_supported_vllm_version", lambda *args: "0.30.0")
    monkeypatch.setattr(sdg, "_APPLIED", False)

    sdg.ensure_spec_decode_grammar_fix()

    # Requests a, b, c (no drafts), d, e (not structured). Each query is the
    # last sampled token then the drafts; two other tokens sit between queries.
    # d is the first step after a weight-sync resume: its rows were built from
    # placeholders while the runner holds real drafts.
    queries = {"a": [1, 10, 11, 12], "b": [2, 20, 21, 22], "c": [3],
               "d": [4, 40, 41, 42], "e": [5, 50, 51]}
    input_ids, logits_indices, cu = [], [], [0]
    for query in queries.values():
        input_ids += [0, 0]
        logits_indices += range(len(input_ids), len(input_ids) + len(query))
        input_ids += query
        cu.append(cu[-1] + len(query))

    @dataclass
    class _InputBatch:
        req_ids: list
        num_draft_tokens: int
        num_draft_tokens_per_req: np.ndarray
        cu_num_logits_np: np.ndarray
        input_ids: torch.Tensor
        logits_indices: torch.Tensor

    batch = _InputBatch(
        list(queries), 11,
        np.array([len(q) - 1 for q in queries.values()], dtype=np.int32),
        np.array(cu, dtype=np.int32),
        torch.tensor(input_ids, dtype=torch.int32),
        torch.tensor(logits_indices, dtype=torch.int64))
    grammar = Scheduler().get_grammar_bitmask(SimpleNamespace(
        scheduled_spec_decode_tokens={
            "a": [10, 11, 12], "b": [20, -1, -1], "d": [-1, -1, -1],
            "e": [50, 51]}))

    verified = GPUModelRunnerV2().sample(None, batch, grammar)

    assert verified == [1, 10, 11, 12, 2, 20, -1, -1, 3,
                        4, -1, -1, -1, 5, 50, 51]
    assert batch.input_ids[batch.logits_indices].tolist()[9:13] == [
        4, 40, 41, 42], "the drafter keeps the real ids"



def _install_stand_ins(monkeypatch, scheduler, runner_v2):
    import sys
    import types

    import arctic_platform.inference.utils as utils
    import arctic_platform.inference.vllm.spec_decode_grammar as sdg

    leaves = {
        "vllm.v1.core.sched.scheduler": {"Scheduler": scheduler},
        "vllm.v1.worker.gpu_model_runner": {"GPUModelRunner": type(
            "GPUModelRunner", (), {"sample_tokens": lambda self, g: None,
                                   "_sample": lambda self, logits, m: None})},
        "vllm.v1.worker.gpu.model_runner": {"GPUModelRunner": runner_v2},
    }
    for name, attrs in leaves.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            monkeypatch.setitem(
                sys.modules, ".".join(parts[:i]),
                types.ModuleType(".".join(parts[:i])))
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)
    monkeypatch.setattr(
        utils, "require_supported_vllm_version", lambda *args: "0.33.0")
    monkeypatch.setattr(sdg, "_APPLIED", False)
    sdg.ensure_spec_decode_grammar_fix()


@pytest.mark.parametrize("config", ["standard", "synthetic", "adaptive"])
def test_v2_verifies_a_grammar_refused_draft_against_its_row(monkeypatch, config):
    # Requests b, c, e, f had a draft refused by their grammar at index 1
    # (num_invalid_spec_tokens). b's row there excludes the drafter's id 21: b
    # keeps it for verification, the drafts after it stay -1. c's row allows
    # its id; e has a thinking-token budget; f proposed only one draft (its -1
    # is padding). d's -1s are placeholders. Synthetic acceptance and adaptive
    # verification keep today's masking for everyone.
    import numpy as np

    @dataclass
    class _GrammarOutput:
        structured_output_request_ids: list
        grammar_bitmask: np.ndarray
        num_acceptable_drafts: list

    seen = {}
    ids = ["b", "c", "d", "e", "f"]
    budget = {"e": 64}

    class Scheduler:
        vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(
            rejection_sample_method="synthetic" if config == "synthetic" else "standard",
            enable_adaptive_verification=config == "adaptive"))
        requests = {r: SimpleNamespace(sampling_params=SimpleNamespace(
            thinking_token_budget=budget.get(r))) for r in ids}

        def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
            scheduler_output.num_invalid_spec_tokens = {"b": 2, "c": 2, "e": 2, "f": 2}

        def get_grammar_bitmask(self, scheduler_output):
            spec = scheduler_output.scheduled_spec_decode_tokens
            bitmask = np.full((4 * len(ids), 2), -1, dtype=np.int32)  # 4 rows per request
            for i, r in enumerate(ids):
                if r != "c":  # every row at index 1 refuses its draft except c's
                    token = 10 * (i + 2) + 1
                    bitmask[4 * i + 1, token >> 5] = ~(1 << (token & 31))
            return _GrammarOutput(ids, bitmask, [
                len(spec[r]) - spec[r].count(-1) for r in ids])

    class GPUModelRunnerV2:
        def sample(self, hidden_states, input_batch, grammar_output):
            seen["acceptable"] = list(grammar_output.num_acceptable_drafts)
            return input_batch.input_ids[input_batch.logits_indices].tolist()

    _install_stand_ins(monkeypatch, Scheduler, GPUModelRunnerV2)

    queries = {r: [i + 2] + [10 * (i + 2) + j for j in range(3)]
               for i, r in enumerate(ids)}
    input_ids = [t for q in queries.values() for t in q]

    @dataclass
    class _InputBatch:
        req_ids: list
        num_draft_tokens: int
        num_draft_tokens_per_req: np.ndarray
        cu_num_logits_np: np.ndarray
        input_ids: torch.Tensor
        logits_indices: torch.Tensor

    batch = _InputBatch(
        ids, 15, np.array([3] * 5, dtype=np.int32),
        np.arange(0, 21, 4, dtype=np.int32),
        torch.tensor(input_ids, dtype=torch.int32),
        torch.arange(len(input_ids), dtype=torch.int64))
    proposed = {r: q[1:] for r, q in queries.items()}
    proposed["f"] = proposed["f"][:1]
    scheduler_output = SimpleNamespace(scheduled_spec_decode_tokens={
        "b": [20, -1, -1], "c": [30, -1, -1], "d": [-1, -1, -1],
        "e": [50, -1, -1], "f": [60, -1, -1]})
    Scheduler().update_draft_token_ids_in_output(
        SimpleNamespace(req_ids=list(proposed), draft_token_ids=list(proposed.values())),
        scheduler_output)
    grammar = Scheduler().get_grammar_bitmask(scheduler_output)

    verified = GPUModelRunnerV2().sample(None, batch, grammar)

    kept = config == "standard"
    assert verified == [2, 20, 21 if kept else -1, -1, 3, 30, -1, -1, 4, -1, -1, -1,
                        5, 50, -1, -1, 6, 60, -1, -1]
    assert seen["acceptable"] == [2 if kept else 1, 1, 0, 1, 1]
