"""The token Model Runner V2 emits at a draft position follows the target row.

Speculative sampling with a probabilistic proposal q is exact only if a draft
that fails verification is replaced by a draw from the rejection residual
max(p - q, 0). A draft the grammar refuses must be treated the same way.

This test drives the installed scheduler and runner wrappers into vLLM's own
``grammar_invalid_drafts``, ``gather_draft_sampled`` and ``rejection_sample``
kernels. A subprocess runs it under Triton's CPU interpreter, because
``TRITON_INTERPRET`` is read when the kernels are defined. There are 8 token
ids and one draft per request. Each request has its own engine seed, so the
emitted tokens are independent draws of the emitted law. The law is compared
with the target row p by a chi-square test.

Harness substitutions, none of them in the logic under test:
- the three vLLM classes the patch wraps are stand-ins; the scheduler's draft
  update pads refused drafts with -1 as vLLM 0.33.0 does;
- an empty ``CUDA_VISIBLE_DEVICES`` keeps vLLM on real Triton without a driver;
- libdevice ``log1p``, which the interpreter lacks, runs as ``log(1 + x)``;
- the bitmask is applied to the logits directly, as
  ``StructuredOutputsWorker.apply_grammar_bitmask`` does on the GPU;
- the host-to-device copy in ``grammar_invalid_drafts`` is a plain CPU copy.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

N = 1000
P_GRAMMAR = [0.30, 0.25, 0.20, 0.15, 0.10, 0.0, 0.0, 0.0]  # ids 5-7 refused
Q = [0.30, 0.10, 0.10, 0.05, 0.05, 0.20, 0.15, 0.05]  # 0.40 on refused ids
P_FREE = [0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05]


def test_emitted_token_follows_the_target_row():
    pytest.importorskip("vllm")
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join(
                   [str(Path(__file__).resolve().parents[3]),
                    os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, __file__], env=env, check=True,
                          capture_output=True, text=True, timeout=280)
    result = json.loads(done.stdout.strip().splitlines()[-1])
    for arm, (law, chi2, pvalue) in result.items():
        p = P_FREE if arm == "no_grammar" else P_GRAMMAR
        assert all(law[i] == 0 for i in range(8) if p[i] == 0), (arm, law)
        assert pvalue > 1e-3, (arm, law, chi2)


def _emitted(arm):
    import dataclasses
    import types

    import numpy as np
    import torch
    import triton.language as tl

    import vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils as rsu
    import vllm.v1.worker.gpu.structured_outputs as so
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        gather_draft_sampled)

    import arctic_platform.inference.utils as utils
    import arctic_platform.inference.vllm.spec_decode_grammar as sdg

    rsu.tldevice = types.SimpleNamespace(log1p=lambda x: tl.log(1.0 + x))
    so.async_tensor_h2d = lambda x, device: torch.from_numpy(x).to(device)

    grammar = arm != "no_grammar"
    p = np.array(P_GRAMMAR if grammar else P_FREE)
    q = np.array(Q)
    valid = p > 0
    rng = np.random.default_rng(1129)
    if arm == "greedy_drafts":
        draft = np.full(N, 5)  # a one-hot proposal on a refused id
    else:
        draft = rng.choice(8, size=N, p=q)
    req_ids = [f"r{i}" for i in range(N)]
    words = np.array([int(sum(1 << i for i in range(8) if valid[i]))],
                     dtype=np.int32)
    class Scheduler:
        vllm_config = types.SimpleNamespace(speculative_config=types.SimpleNamespace(
            rejection_sample_method="standard", enable_adaptive_verification=False))
        requests = {r: types.SimpleNamespace(sampling_params=types.SimpleNamespace(
            thinking_token_budget=None)) for r in req_ids}

        def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
            # vLLM 0.33.0: keep the grammar-valid prefix, pad the rest with -1.
            refused = {}
            for r, drafts in zip(draft_token_ids.req_ids,
                                 draft_token_ids.draft_token_ids):
                ok = drafts if not grammar or valid[drafts[0]] else []
                scheduler_output.scheduled_spec_decode_tokens[r] = (
                    list(ok) + [-1] * (len(drafts) - len(ok)))
                if len(ok) < len(drafts):
                    refused[r] = len(drafts) - len(ok)
            scheduler_output.num_invalid_spec_tokens = refused

        def get_grammar_bitmask(self, scheduler_output):
            if not grammar:
                return None
            scheduled = scheduler_output.scheduled_spec_decode_tokens
            return GrammarOutput(
                req_ids, np.tile(words, (2 * N, 1)),
                [len(scheduled[r]) - scheduled[r].count(-1) for r in req_ids])

    class GPUModelRunnerV2:
        def sample(self, hidden_states, input_batch, grammar_output):
            invalid = None
            if grammar_output is not None:
                invalid = so.grammar_invalid_drafts(
                    input_batch, grammar_output.structured_output_request_ids,
                    grammar_output.num_acceptable_drafts)
            draft_sampled, pos = gather_draft_sampled(
                input_batch.input_ids, input_batch.positions,
                input_batch.logits_indices, input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos, torch.zeros(N, dtype=torch.int32))
            if invalid is not None:  # RejectionSampler.__call__
                draft_sampled = draft_sampled.masked_fill(invalid, -1)
            with np.errstate(divide="ignore"):
                logits = torch.tensor(np.tile(np.log(p), (2 * N, 1)),
                                      dtype=torch.float32)
            draft_logits = None
            if arm != "greedy_drafts":
                draft_logits = torch.tensor(
                    np.tile(np.log(q), (N, 1)).reshape(N, 1, 8),
                    dtype=torch.float32)
            sampled, _ = rsu.rejection_sample(
                logits, draft_logits, draft_sampled, input_batch.cu_num_logits,
                pos, torch.arange(N, dtype=torch.int32),
                input_batch.expanded_idx_mapping, input_batch.expanded_local_pos,
                torch.ones(N), torch.tensor(rng.integers(1, 2**62, size=N)), 1)
            return sampled[:, 0].numpy()

    stubs = {
        "vllm.v1.core.sched.scheduler": {"Scheduler": Scheduler},
        "vllm.v1.worker.gpu_model_runner": {
            "GPUModelRunner": type("GPUModelRunner", (), {
                "sample_tokens": lambda self, g: None,
                "_sample": lambda self, logits, m: None})},
        "vllm.v1.worker.gpu.model_runner": {"GPUModelRunner": GPUModelRunnerV2},
    }
    for name, attrs in stubs.items():
        sys.modules[name] = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)
    utils.require_supported_vllm_version = lambda *args: "0.33.0"
    sdg._APPLIED = False
    sdg.ensure_spec_decode_grammar_fix()

    @dataclasses.dataclass
    class InputBatch:
        req_ids: list
        num_reqs: int
        num_draft_tokens: int
        num_draft_tokens_per_req: np.ndarray
        cu_num_logits_np: np.ndarray
        cu_num_logits: torch.Tensor
        input_ids: torch.Tensor
        positions: torch.Tensor
        logits_indices: torch.Tensor
        expanded_idx_mapping: torch.Tensor
        expanded_local_pos: torch.Tensor

    # Each request: last sampled token (id 0) at position 100, its draft at 101.
    input_ids = torch.tensor(np.stack([np.zeros(N), draft], 1).reshape(-1),
                             dtype=torch.int32)
    batch = InputBatch(
        req_ids, N, N, np.ones(N, dtype=np.int32),
        np.arange(0, 2 * N + 1, 2, dtype=np.int32),
        torch.arange(0, 2 * N + 1, 2, dtype=torch.int32), input_ids,
        torch.tensor([100, 101] * N, dtype=torch.int64),
        torch.arange(2 * N, dtype=torch.int64),
        torch.arange(N, dtype=torch.int32).repeat_interleave(2),
        torch.tensor([0, 1] * N, dtype=torch.int32))
    scheduler_output = types.SimpleNamespace(
        scheduled_spec_decode_tokens={r: [-1] for r in req_ids},
        num_invalid_spec_tokens=None)
    Scheduler().update_draft_token_ids_in_output(
        types.SimpleNamespace(req_ids=req_ids,
                              draft_token_ids=[[int(x)] for x in draft]),
        scheduler_output)
    grammar_output = Scheduler().get_grammar_bitmask(scheduler_output)
    got = GPUModelRunnerV2().sample(None, batch, grammar_output)
    counts = np.bincount(got, minlength=8)
    support = p > 0
    expected = N * p[support]
    chi2 = float(((counts[support] - expected) ** 2 / expected).sum())
    pvalue = float(torch.special.gammaincc(
        torch.tensor((support.sum() - 1) / 2.0), torch.tensor(chi2 / 2)))
    return (counts / N).round(4).tolist(), round(chi2, 2), pvalue


if __name__ == "__main__":
    print(json.dumps({arm: _emitted(arm) for arm in
                      ("refused_drafts", "no_grammar", "greedy_drafts")}))
