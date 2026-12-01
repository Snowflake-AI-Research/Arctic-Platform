# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU test: under ARCTIC_GLM5_BATCH_INVARIANT=1 a forced row weighs its experts as the batch-invariant router does."""

import types

import torch

from arctic_platform.inference.vllm import forced_routes
from arctic_platform.inference.vllm.glm5_batch_invariance import _ordered_sum


class _Router:
    scoring_func, renormalize, routed_scaling_factor = "sigmoid", True, 2.5

    def _compute_routing(self, hidden_states, router_logits, indices_type, *, input_ids=None):
        return torch.zeros(router_logits.shape[0], 8), torch.zeros(router_logits.shape[0], 8, dtype=torch.int32)


def test_forced_rows_renormalize_by_the_selection_order_sum(monkeypatch):
    torch.manual_seed(0)
    logits = torch.randn(64, 288) * 4
    ids = torch.stack([torch.randperm(288)[:8] for _ in range(64)]).to(torch.int32)
    forced = types.SimpleNamespace(mask=torch.ones(64, dtype=torch.bool), ids=ids[:, None, :])
    monkeypatch.setenv("ARCTIC_GLM5_BATCH_INVARIANT", "1")
    router = _Router()
    forced_routes.bind_router(router, 0, forced)
    weights, got = router._compute_routing(None, logits, torch.int32)
    picked = torch.sigmoid(logits).gather(1, ids.long())
    assert torch.equal(got, ids) and torch.equal(weights, picked / _ordered_sum(picked) * 2.5)
