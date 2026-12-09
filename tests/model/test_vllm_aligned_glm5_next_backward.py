# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the per-op backward of the vLLM-aligned GLM-5.3-Flash forward (``glm5_next_backward``)."""

import torch

from arctic_platform.model.implementations.vllm_aligned import glm5_next_backward as bw


def test_vllm_op_takes_the_kernels_value_and_the_references_gradient():
    x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
    w = torch.tensor(0.5, requires_grad=True)
    out = bw.vllm_op(lambda x, w: (x * w).round(), lambda x, w: x * w * 3.0, x, w)
    assert out.tolist() == [0.0, -1.0, 2.0]
    out.sum().backward()
    assert x.grad.tolist() == [1.5, 1.5, 1.5] and w.grad.item() == 6.0


def test_op_routes_through_vllm_op_only_in_differentiable_mode():
    from arctic_platform.model.implementations.vllm_aligned import glm5_next

    x = torch.randn(3, 4, requires_grad=True)
    weight = torch.randn(2, 4)
    kernel = lambda x, weight, *, scale: x @ weight.t() * scale
    assert torch.equal(glm5_next._op(kernel, "ref_linear", x, weight, scale=1.0), x @ weight.t())
    with glm5_next.differentiable():
        out = glm5_next._op(kernel, "ref_linear", x, weight, scale=2.0)
    assert torch.equal(out, x @ weight.t() * 2.0)
    out.sum().backward()
    assert torch.allclose(x.grad, weight.sum(0).expand(3, 4))  # the reference's gradient: no factor 2


def test_routed_experts_reference_runs_the_stock_dispatch_and_shares_its_gradient_across_tp_outputs():
    from arctic_platform.model.implementations.vllm_aligned import glm5_next

    class FakeMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_expert = torch.nn.Linear(4, 4)
            self.combine_replay = "replay"
            self.ep_comm_backend = "deepep"
            self.seen = None

        def _run_deepep_routed_experts(self, x, ids, weights):
            self.seen = (self.shared_expert, self.combine_replay, ids.dtype)
            return x * weights.sum(-1, keepdim=True)

    moe = FakeMoE()
    x = torch.randn(3, 4, requires_grad=True)
    weights = torch.rand(3, 2, requires_grad=True)
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.int32)
    kernel = lambda x, weights, ids, *, tp: tuple(x * weights.sum(-1, keepdim=True) / tp for _ in range(tp))
    with glm5_next.differentiable():
        parts = glm5_next._op(kernel, "ref_routed_experts_ep", x, weights, ids, moe=moe, tp=4)
    assert len(parts) == 4 and moe.seen is None  # the reference runs only in the backward
    glm5_next.tp_sum(list(parts)).sum().backward()
    assert moe.seen == (None, None, torch.int64)
    assert isinstance(moe.shared_expert, torch.nn.Linear) and moe.combine_replay == "replay"
    assert torch.allclose(x.grad, weights.detach().sum(-1, keepdim=True).expand(3, 4))
    assert torch.allclose(weights.grad, x.detach().sum(-1, keepdim=True).expand(3, 2))


def _naive_kda(q, k, v, g, beta, a_log, dt_bias, lower_bound):
    heads, dim = q.shape[1:]
    h = torch.zeros(heads, v.shape[-1], dim, dtype=torch.float64)
    out = []
    for t in range(q.shape[0]):
        qt = q[t].double() / torch.sqrt((q[t].double() ** 2).sum(-1, keepdim=True) + 1e-6) * dim**-0.5
        kt = k[t].double() / torch.sqrt((k[t].double() ** 2).sum(-1, keepdim=True) + 1e-6)
        gate = lower_bound / (1 + torch.exp(-torch.exp(a_log.double()).unsqueeze(-1) * (g[t].double() + dt_bias.double().view(heads, dim))))
        h = h * torch.exp(gate).unsqueeze(1)
        vt = (v[t].double() - torch.einsum("hvk,hk->hv", h, kt)) * torch.sigmoid(beta[t].double()).unsqueeze(-1)
        h = h + torch.einsum("hv,hk->hvk", vt, kt)
        out.append(torch.einsum("hvk,hk->hv", h, qt))
    return torch.stack(out)


def test_kda_reference_is_the_gated_delta_rule_per_request_and_chunk_invariant():
    torch.manual_seed(0)
    tokens, heads, dim = 7, 2, 4
    q, k, v, g = (torch.randn(1, tokens, heads, dim) for _ in range(4))
    beta, a_log, dt_bias = torch.randn(tokens, heads), torch.randn(heads), torch.randn(heads * dim)
    cu = torch.tensor([0, 3, 7])
    out = bw.ref_kda_core(q, k, v, g, beta, a_log, dt_bias, cu, -5.0, chunk=2)
    assert torch.allclose(out, bw.ref_kda_core(q, k, v, g, beta, a_log, dt_bias, cu, -5.0, chunk=64))
    for s0, s1 in ((0, 3), (3, 7)):
        expected = _naive_kda(q[0, s0:s1], k[0, s0:s1], v[0, s0:s1], g[0, s0:s1], beta[s0:s1], a_log, dt_bias, -5.0)
        assert torch.allclose(out[s0:s1].double(), expected, atol=1e-5)
    leaves = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias)]
    bw.ref_kda_core(*leaves, cu, -5.0, chunk=2).sum().backward()
    assert all(t.grad is not None and t.grad.abs().sum() > 0 for t in leaves)


def test_sparse_mla_reference_attends_to_each_tokens_rows():
    torch.manual_seed(1)
    tokens, heads, rope, latent, width = 5, 2, 3, 4, 3
    q_rope, q_v = torch.randn(tokens, heads, rope), torch.randn(tokens, heads, latent)
    k_cache, v_cache = torch.randn(tokens, 1, 1, rope), torch.randn(tokens, 1, 1, latent)
    rows = torch.tensor([[0, -1, -1], [0, 1, -1], [1, 2, -1], [0, 2, 3], [4, 3, -1]], dtype=torch.int32)
    valid = (rows >= 0).sum(-1).to(torch.int32)
    out = bw.ref_sparse_mla(q_rope, k_cache, v_cache, q_v, rows, valid, 0.7, chunk=2)
    k, v = k_cache.reshape(tokens, rope), v_cache.reshape(tokens, latent)
    for t in range(tokens):
        sel = rows[t, : valid[t]].long()
        scores = (q_rope[t] @ k[sel].t() + q_v[t] @ v[sel].t()) * 0.7
        assert torch.allclose(out[t], torch.softmax(scores, -1) @ v[sel], atol=1e-6)


def test_sparse_mla_reference_runs_causal_rows_dense_and_matches_the_gather_in_value_and_gradient():
    torch.manual_seed(5)
    heads, rope, latent, width = 3, 4, 6, 8
    # Request A: 6 causal tokens. Request B: 3 causal tokens, then 2 that attend to a subset (the sparse path).
    rows = [list(range(t + 1)) for t in range(6)] + [[6 + j for j in range(t + 1)] for t in range(3)]
    rows += [[6, 8, 9], [7, 9, 10]]
    tokens = len(rows)
    rows = torch.tensor([r + [-1] * (width - len(r)) for r in rows], dtype=torch.int32)
    valid = (rows >= 0).sum(-1).to(torch.int32)
    leaves = [torch.randn(tokens, heads, rope), torch.randn(tokens, 1, 1, rope), torch.randn(tokens, 1, 1, latent),
              torch.randn(tokens, heads, latent)]  # fmt: skip
    leaves = [t.requires_grad_(True) for t in leaves]
    out = bw.ref_sparse_mla(leaves[0], leaves[1], leaves[2], leaves[3], rows, valid, 0.7, chunk=2)
    expected = []
    k, v = leaves[1].reshape(tokens, rope), leaves[2].reshape(tokens, latent)
    for t in range(tokens):
        sel = rows[t, : valid[t]].long()
        scores = (leaves[0][t] @ k[sel].t() + leaves[3][t] @ v[sel].t()) * 0.7
        expected.append(torch.softmax(scores, -1) @ v[sel])
    expected = torch.stack(expected)
    assert torch.allclose(out, expected, atol=1e-6)
    R = torch.randn(out.shape)
    got = torch.autograd.grad((out * R).sum(), leaves, retain_graph=True)
    want = torch.autograd.grad((expected * R).sum(), leaves)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(got, want))


def test_fused_sparse_mla_reference_in_query_chunks_has_the_whole_calls_value_and_gradient(monkeypatch):
    torch.manual_seed(6)
    tokens, heads, latent, width = 7, 2, 4, 3

    def fused(q_v, v_cache, rows, softmax_scale):  # one gather attention per query, as FlashMLA's
        v = torch.cat([v_cache.reshape(v_cache.shape[0], -1), v_cache.new_zeros(1, latent)])
        picked = v[rows.long().masked_fill(rows < 0, v.shape[0] - 1)]
        scores = torch.einsum("tnl,twl->tnw", q_v, picked).masked_fill((rows < 0)[:, None, :], float("-inf"))
        return torch.einsum("tnw,twl->tnl", torch.softmax(scores * softmax_scale, -1), picked)

    monkeypatch.setattr(bw, "_fused", lambda *t: True)
    monkeypatch.setattr(bw, "_fused_sparse_mla", fused)
    rows = torch.tensor([[t, t - 1 if t else -1, -1] for t in range(tokens)], dtype=torch.int32)
    valid = (rows >= 0).sum(-1).to(torch.int32)
    q_v = torch.randn(tokens, heads, latent, requires_grad=True)
    v_cache = torch.randn(tokens, 1, 1, latent, requires_grad=True)
    zero = torch.zeros(tokens, heads, 1)
    whole = bw.ref_sparse_mla(zero, torch.zeros(tokens, 1, 1, 1), v_cache, q_v, rows, valid, 0.5)
    monkeypatch.setenv(bw.MLA_REF_CHUNK_ENV, "3")
    chunked = bw.ref_sparse_mla(zero, torch.zeros(tokens, 1, 1, 1), v_cache, q_v, rows, valid, 0.5)
    assert torch.equal(whole, chunked)
    R = torch.randn(whole.shape)
    got = torch.autograd.grad((chunked * R).sum(), (q_v, v_cache))
    want = torch.autograd.grad((whole * R).sum(), (q_v, v_cache))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(got, want))


def test_chunked_kda_reference_matches_the_token_by_token_one_in_value_and_gradient():
    torch.manual_seed(6)
    heads, dim = 2, 8
    cu = torch.tensor([0, 37, 42, 106, 107])
    tokens = int(cu[-1])
    base = [torch.randn(1, tokens, heads, dim) for _ in range(4)] + [torch.randn(tokens, heads), torch.randn(heads),
                                                                     torch.randn(heads * dim)]  # fmt: skip
    runs = []
    for stepwise in (True, False):
        leaves = [t.clone().requires_grad_(True) for t in base]
        out = bw.ref_kda_core(*leaves, cu, -5.0, chunk=16, stepwise=stepwise)
        out.backward(torch.linspace(-1, 1, out.numel()).reshape(out.shape))
        runs.append((out.detach(), [t.grad for t in leaves]))
    (o1, g1), (o2, g2) = runs
    assert torch.allclose(o1, o2, atol=1e-5, rtol=1e-4)
    assert all(torch.allclose(a, b, atol=1e-4, rtol=1e-3) for a, b in zip(g1, g2))


def test_causal_conv_reference_restarts_at_each_request():
    torch.manual_seed(2)
    x, weight = torch.randn(6, 3), torch.randn(3, 4)
    out = bw.ref_causal_conv_silu(x, weight, torch.tensor([0, 2, 6]))
    for s0, s1 in ((0, 2), (2, 6)):
        for t in range(s0, s1):
            acc = sum(weight[:, 3 - j] * x[t - j] for j in range(4) if t - j >= s0)
            assert torch.allclose(out[t], torch.nn.functional.silu(acc), atol=1e-6)


def test_router_weights_are_renormalized_sigmoid_scores_at_the_ids():
    logits = torch.tensor([[0.0, 1.0, -1.0, 2.0]])
    ids = torch.tensor([[3, 1]], dtype=torch.int32)
    s = torch.sigmoid(logits[0, [3, 1]])
    assert torch.allclose(bw.ref_router_weights(logits, ids, True, 2.5), (s / s.sum() * 2.5).unsqueeze(0))
    assert torch.allclose(bw.ref_router_weights(logits, ids, False, 1.0), s.unsqueeze(0))


def test_add_lora_reference_adds_each_slices_delta_and_pads_narrow_b():
    torch.manual_seed(3)
    y, x = torch.randn(4, 7), torch.randn(4, 5)
    a0, b0, a1, b1 = torch.randn(2, 5), torch.randn(3, 2), torch.randn(2, 5), torch.randn(2, 2)
    out = bw.ref_add_lora(y, x, a0, b0, a1, b1, slices=(3, 4))
    assert torch.allclose(out[:, :3], y[:, :3] + x @ a0.t() @ b0.t(), atol=1e-6)
    assert torch.allclose(out[:, 3:5], y[:, 3:5] + x @ a1.t() @ b1.t(), atol=1e-6)
    assert torch.equal(out[:, 5:], y[:, 5:])


def test_mhc_pre_reference_mixes_streams_with_a_doubly_normalized_comb():
    torch.manual_seed(4)
    n, hidden, tokens = 4, 8, 3
    streams = torch.randn(tokens, n, hidden).to(torch.bfloat16)
    fn, scale, base = torch.randn(2 * n + n * n, n * hidden) * 0.1, torch.ones(3), torch.zeros(2 * n + n * n)
    post, comb, x = bw.ref_mhc_pre(streams, fn, scale, base, torch.ones(hidden), 1e-6, 1e-6, 1e-6, 2.0, 20, 1e-6)
    assert post.shape == (tokens, n) and comb.shape == (tokens, n, n) and x.shape == (tokens, hidden)
    assert torch.allclose(comb.sum(-2), torch.ones(tokens, n), atol=1e-4)
    assert torch.allclose(comb.sum(-1), torch.ones(tokens, n), atol=1e-2)
    assert bool((post > 0).all() and (post < 2.0).all())


def test_kda_reference_runs_a_chain_of_turns_in_one_batch_per_turn_with_each_turns_prefix():
    import types

    torch.manual_seed(11)
    heads, dim = 2, 4
    # Three turns, each resuming inside the one before: (start, length, resume).
    spans = [(0, 8, None), (8, 6, (0, 5)), (14, 5, (1, 4))]
    cuts, batches = bw._kda_schedule(spans)
    assert cuts == [[5, 8], [4, 6], [5]]
    # Each turn starts as soon as the one before reaches its resume point: 3 batches, where level by level took 5.
    assert batches == [[(0, 0)], [(0, 1), (1, 0)], [(1, 1), (2, 0)]]
    tokens = 19
    base = [torch.randn(1, tokens, heads, dim) for _ in range(4)] + [torch.randn(tokens, heads), torch.randn(heads),
                                                                     torch.randn(heads * dim)]  # fmt: skip
    cu = torch.tensor([0, 8, 14, tokens])
    out = bw.ref_kda_core(*base[:5], *base[5:], cu, -5.0, chunk=4, layout=types.SimpleNamespace(spans=spans))
    # Turn 3 is turn 1's first 5 tokens, turn 2's first 4, then its own 5, as one request.
    joined = torch.cat([torch.arange(5), torch.arange(8, 12), torch.arange(14, tokens)])
    whole = bw.ref_kda_core(*[t[:, joined] if t.dim() == 4 else t[joined] for t in base[:5]], *base[5:],
                            torch.tensor([0, 14]), -5.0, chunk=4)  # fmt: skip
    assert torch.allclose(out[14:], whole[9:], atol=1e-5)


def test_kda_and_conv_references_resume_a_span_from_its_providers_prefix():
    import types

    torch.manual_seed(9)
    heads, dim, provider_len, offset, own_len = 2, 8, 13, 9, 7
    tokens = provider_len + own_len
    layout = types.SimpleNamespace(spans=[(0, provider_len, None), (provider_len, own_len, (0, offset))])
    cu = torch.tensor([0, provider_len, tokens])
    base = [torch.randn(1, tokens, heads, dim) for _ in range(4)] + [torch.randn(tokens, heads), torch.randn(heads),
                                                                     torch.randn(heads * dim)]  # fmt: skip
    weight = torch.randn(6, 4)
    x_conv = torch.randn(tokens, 6)
    # The resumed span is the provider's first ``offset`` tokens followed by its own, as one request.
    joined = torch.cat([torch.arange(offset), torch.arange(provider_len, tokens)])

    def per_token(t):
        return t[:, joined] if t.dim() == 4 else t[joined]

    leaves = [t.clone().requires_grad_(True) for t in base[:5]]
    out = bw.ref_kda_core(*leaves, *base[5:], cu, -5.0, chunk=4, layout=layout)
    seen = torch.linspace(-1, 1, own_len * heads * dim).reshape(own_len, heads, dim)
    (out[provider_len:] * seen).sum().backward()
    direct = [t.clone().requires_grad_(True) for t in base[:5]]
    whole = bw.ref_kda_core(*[per_token(t) for t in direct], *base[5:], torch.tensor([0, offset + own_len]), -5.0,
                            chunk=4)  # fmt: skip
    (whole[offset:] * seen).sum().backward()
    assert torch.allclose(out[provider_len:], whole[offset:], atol=1e-5)
    assert torch.allclose(out[:provider_len], bw.ref_kda_core(*base[:5], *base[5:], cu, -5.0)[:provider_len], atol=1e-5)
    for a, b in zip(leaves, direct):
        assert torch.allclose(a.grad, b.grad, atol=1e-5, rtol=1e-4)

    x = x_conv.clone().requires_grad_(True)
    conv = bw.ref_causal_conv_silu(x, weight, cu, layout=layout)
    (conv[provider_len:] * torch.linspace(-1, 1, own_len * 6).reshape(own_len, 6)).sum().backward()
    x2 = x_conv.clone().requires_grad_(True)
    conv2 = bw.ref_causal_conv_silu(x2[joined], weight, torch.tensor([0, offset + own_len]))
    (conv2[offset:] * torch.linspace(-1, 1, own_len * 6).reshape(own_len, 6)).sum().backward()
    assert torch.allclose(conv[provider_len:], conv2[offset:], atol=1e-6)
    assert torch.allclose(x.grad, x2.grad, atol=1e-6)


def test_kda_schedule_capped_at_a_token_budget_runs_long_spans_as_chained_pieces():
    """``_split_long_spans`` + ``_run_kda_schedule(cap=...)`` give every span the outputs of the uncapped schedule, for
    random turn plans whose spans resume from inside their providers, with a recurrence standing in for KDA."""
    import random

    def run_for(x):
        def run(pieces, h0):
            outs, finals = [], []
            for (lo, hi), h in zip(pieces, h0):
                running = torch.cumsum(x[lo:hi], 0) + h
                outs.append(running)
                finals.append(running[-1] if hi > lo else h)
            return torch.cat(outs), torch.stack(finals)

        return run

    rng = random.Random(0)
    for _ in range(200):
        spans, start = [], 0
        for i in range(rng.randint(1, 6)):
            length = rng.randint(1, 60)
            resume = None
            if i and rng.random() > 0.2:
                provider = rng.randrange(i)
                resume = (provider, rng.randint(1, spans[provider][1]))
            spans.append((start, length, resume))
            start += length
        x = torch.randn(start, dtype=torch.float64)
        zero = torch.zeros((), dtype=torch.float64)
        expected = torch.cat(bw._run_kda_schedule(spans, zero, run_for(x)))
        cap = rng.randint(1, 40)
        got = torch.cat(bw._run_kda_schedule(bw._split_long_spans(spans, cap), zero, run_for(x), cap))
        assert torch.allclose(expected, got)
