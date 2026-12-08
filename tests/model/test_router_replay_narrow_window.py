# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Replayed routing in ``ROUTED_EXPERTS_DTYPE``, on CPU: each router widens its layer's routing to int64, so a
narrow window routes, scores and selects sparse-attention pools exactly as the same values in int64."""

from unittest.mock import patch

import pytest
import torch

from arctic_platform.model import ROUTED_EXPERTS_DTYPE
from arctic_platform.model import ROUTER_REPLAY_FRESH
from arctic_platform.model.implementations.glm53 import context_parallel as cp
from arctic_platform.model.implementations.moe.layers.moe import TokenChoiceTopKRouter
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal
from tests.model.test_glm53_indexer_replay import LAYERS
from tests.model.test_glm53_indexer_replay import ROWS
from tests.model.test_glm53_indexer_replay import _model


@pytest.fixture(autouse=True)
def _cpu_integer_histc(monkeypatch):
    # CPU has no integer histc; CUDA's returns the same counts in the ids' dtype.
    histc = torch.histc
    monkeypatch.setattr(
        torch, "histc", lambda values, *args, **kwargs: histc(values.float(), *args, **kwargs).to(values.dtype)
    )


@pytest.mark.parametrize("use_expert_bias", [False, True])
@pytest.mark.parametrize("fresh_routing", [False, True])
def test_router_reads_narrow_routing_as_int64(fresh_routing, use_expert_bias):
    set_seed(0)
    router = TokenChoiceTopKRouter(
        dim=8, num_experts=6, top_k=2, score_func="sigmoid", route_norm=True, route_scale=1.0
    )
    if fresh_routing:
        router.enable_fresh_replay_routing()
    x = torch.randn(5, 8)
    expert_bias = torch.linspace(-0.5, 0.5, 6) if use_expert_bias else None
    routed = torch.tensor([[5, 4], [0, 1], [3, 2], [1, 0], [2, 5]])
    if fresh_routing:
        routed[[1, 3]] = ROUTER_REPLAY_FRESH

    wide = router(x, expert_bias, routed_experts=routed)
    narrow = router(x, expert_bias, routed_experts=routed.to(ROUTED_EXPERTS_DTYPE))

    assert narrow[1].dtype == torch.int64
    for actual, expected in zip(narrow, wide, strict=True):
        torch_assert_equal(actual, expected)


@pytest.mark.parametrize("fresh_routing", [False, True])
def test_glm53_narrow_window_replays_like_int64(fresh_routing):
    """Routes, pool codes and a fresh token through the model's real routers and sparse attention."""
    model = _model()
    text = model.config.text_config
    top_k, length = text.num_experts_per_tok, sum(ROWS)
    routers = [layer.mlp.router for layer in model.model.language_model.layers]
    for layer in model.model.language_model.layers:
        layer.mlp.ep_comm_backend = "local"  # dispatch EP needs GPUs
        if fresh_routing:
            layer.mlp.router.enable_fresh_replay_routing()
    set_seed(1)
    tokens = torch.randint(2, text.vocab_size, (1, length))
    positions = torch.cat([torch.arange(n) for n in ROWS])[None]
    boundaries = torch.tensor([0, *torch.tensor(ROWS).cumsum(0).tolist()], dtype=torch.int32)
    routes = torch.randint(0, text.n_routed_experts, (1, length, LAYERS, top_k))
    pools = torch.randint(0, max(ROWS) // text.index_kpool + 1, (1, length, LAYERS, top_k))
    window = torch.cat([routes, pools], dim=2).to(torch.uint16).long()
    if fresh_routing:
        window[0, 20] = ROUTER_REPLAY_FRESH

    def run(routed_experts):
        attended, selected, hidden, pad = [], [], [], cp._pad_sparse_indices

        def record(indices, *args, **kwargs):
            attended.append(indices.clone())
            return pad(indices, *args, **kwargs)

        handles = [r.register_forward_hook(lambda _m, _a, out: selected.append(out[1])) for r in routers]
        handles.append(model.model.language_model.register_forward_hook(lambda _m, _a, out: hidden.append(out[0])))
        try:
            with patch.object(cp, "_pad_sparse_indices", record), torch.no_grad():
                model(
                    input_ids=tokens,
                    position_ids=positions,
                    cu_seq_lens_q=boundaries,
                    routed_experts=routed_experts,
                    use_cache=False,
                )
        finally:
            for handle in handles:
                handle.remove()
        return attended, selected, hidden

    wide, narrow = run(window), run(window.to(ROUTED_EXPERTS_DTYPE))

    assert [s.dtype for s in narrow[1]] == [torch.int64] * LAYERS
    for actual, expected in zip(narrow, wide, strict=True):
        assert len(actual) == len(expected) > 0
        for a, e in zip(actual, expected, strict=True):
            torch_assert_equal(a, e)
