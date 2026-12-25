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
"""ARCTIC_FP32_GDN: the torch chunked gated delta rule against a token-by-token recurrence, and the dispatch."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from arctic_platform.inference.vllm import fp32_gdn

K_HEADS, V_HEADS, K_DIM, V_DIM = 2, 4, 8, 6


def _recurrent(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm, stop_at=None):
    """The gated delta rule one token at a time in fp64, as FLA's fused_recurrent kernel; state [N, H, V, K].

    Returns (o, final states, states after ``stop_at[n]`` tokens of sequence n).
    """
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    if use_qk_l2norm:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    if cu_seqlens is None:
        spans = [(b, 0, q.shape[1]) for b in range(q.shape[0])]
    else:
        bounds = cu_seqlens.tolist()
        spans = [(0, bounds[n], bounds[n + 1]) for n in range(len(bounds) - 1)]
    group = v.shape[2] // k.shape[2]
    o = torch.zeros_like(v)
    finals, stops = [], []
    for n, (b, start, end) in enumerate(spans):
        state = (
            initial_state[n].double().clone()
            if initial_state is not None
            else torch.zeros(v.shape[2], v.shape[3], k.shape[3], dtype=torch.float64)
        )
        stop = None
        for t in range(start, end):
            if stop_at is not None and t - start == stop_at[n]:
                stop = state.clone()
            for h in range(v.shape[2]):
                kt, qt = k[b, t, h // group], q[b, t, h // group] * scale
                s = state[h] * torch.exp(g[b, t, h])
                vt = (v[b, t, h] - s @ kt) * beta[b, t, h]
                s = s + torch.outer(vt, kt)
                state[h] = s
                o[b, t, h] = s @ qt
        finals.append(state)
        stops.append(stop)
    return o, torch.stack(finals), stops


def _inputs(lengths, dtype, batched=False, seed=0):
    gen = torch.Generator().manual_seed(seed)
    b, t = (len(lengths), lengths[0]) if batched else (1, sum(lengths))

    def randn(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    q, k = randn(b, t, K_HEADS, K_DIM), randn(b, t, K_HEADS, K_DIM)
    v = randn(b, t, V_HEADS, V_DIM)
    # Unit-norm keys keep the recurrence contractive, as the model's l2-normed keys do.
    k = k / k.norm(dim=-1, keepdim=True)
    g = -torch.nn.functional.softplus(randn(b, t, V_HEADS)) * 0.3
    beta = torch.sigmoid(randn(b, t, V_HEADS))
    h0 = randn(len(lengths), V_HEADS, V_DIM, K_DIM) * 0.5
    cu = None if batched else torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return tuple(x.to(dtype) for x in (q, k, v, g, beta, h0)) + (cu,)


TOL = {torch.float32: {"atol": 2e-5, "rtol": 1e-4}, torch.float64: {"atol": 1e-11, "rtol": 1e-10}}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("use_qk_l2norm", [False, True])
def test_varlen_with_initial_and_final_state_matches_the_recurrence(dtype, use_qk_l2norm):
    lengths = [5, 64, 130, 1]
    q, k, v, g, beta, h0, cu = _inputs(lengths, dtype)
    scale = 0.37 if use_qk_l2norm else None

    o, final = fp32_gdn.torch_chunk_gated_delta_rule(
        q, k, v, g, beta, scale=scale, initial_state=h0, output_final_state=True, cu_seqlens=cu,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
    )

    ref_o, ref_final, _ = _recurrent(q, k, v, g, beta, scale or K_DIM**-0.5, h0, cu, use_qk_l2norm)
    assert o.dtype == dtype and o.shape == v.shape
    assert final.dtype == dtype and final.shape == (len(lengths), V_HEADS, V_DIM, K_DIM)
    torch.testing.assert_close(o.double(), ref_o, **TOL[dtype])
    torch.testing.assert_close(final.double(), ref_final, **TOL[dtype])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_without_initial_state(dtype):
    q, k, v, g, beta, _, _ = _inputs([70, 70], dtype, batched=True, seed=1)

    o, final = fp32_gdn.torch_chunk_gated_delta_rule(q, k, v, g, beta)

    ref_o, _, _ = _recurrent(q, k, v, g, beta, K_DIM**-0.5, None, None, False)
    assert final is None
    torch.testing.assert_close(o.double(), ref_o, **TOL[dtype])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoints_land_on_chunk_boundaries_strictly_inside_the_sequence(dtype):
    lengths = [5, 70, 130, 64, 200]
    q, k, v, g, beta, h0, cu = _inputs(lengths, dtype, seed=2)
    offsets = torch.tensor([0, 64, 128, 64, 100])  # stored: 70 > 64 and 130 > 128 only
    sentinel = -7.0
    checkpoints = torch.full((len(lengths), V_HEADS, V_DIM, K_DIM), sentinel, dtype=dtype)
    out = torch.zeros(sum(lengths) * V_HEADS * V_DIM + 11, dtype=dtype)

    o, _ = fp32_gdn.torch_chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=h0, cu_seqlens=cu, core_attn_out=out,
        checkpoint_state=checkpoints, checkpoint_offsets=offsets,
    )

    ref_o, _, stops = _recurrent(q, k, v, g, beta, K_DIM**-0.5, h0, cu, False, stop_at=offsets.tolist())
    for n in (1, 2):
        torch.testing.assert_close(checkpoints[n].double(), stops[n], **TOL[dtype])
    for n in (0, 3, 4):
        assert (checkpoints[n] == sentinel).all()
    assert o.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out[: o.numel()].view(v.shape).double(), ref_o, **TOL[dtype])
    assert (out[o.numel():] == 0).all()


def _batched_reference(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm, checkpoint_state,
                       checkpoint_offsets):
    """The kernel's earlier batched form: every sequence padded to the longest and scanned together."""
    chunk = fp32_gdn.CHUNK_SIZE
    num_seqs = len(cu_seqlens) - 1
    num_k_heads = k.shape[2]
    num_v_heads, v_dim = v.shape[-2:]
    dtype = torch.promote_types(q.dtype, torch.float32)
    bounds = cu_seqlens.tolist()
    spans = [(0, bounds[n], bounds[n + 1]) for n in range(num_seqs)]
    lengths = [end - start for _, start, end in spans]
    padded = max(1, -(-max(lengths) // chunk)) * chunk
    num_chunks = padded // chunk

    def pack(x):
        out = x.new_zeros((num_seqs, padded, *x.shape[2:]), dtype=dtype)
        for n, (b, start, end) in enumerate(spans):
            out[n, : end - start] = x[b, start:end]
        return out

    query, key, value, decay, beta_ = (pack(x) for x in (q, k, v, g, beta))
    if use_qk_l2norm:
        query, key = fp32_gdn._l2norm(query), fp32_gdn._l2norm(key)
    query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    query, key, value = (x.transpose(1, 2).contiguous() for x in (query, key, value))
    decay, beta_ = (x.transpose(1, 2).contiguous() for x in (decay, beta_))
    query = query * scale
    v_beta, k_beta = value * beta_.unsqueeze(-1), key * beta_.unsqueeze(-1)
    query, key, k_beta, v_beta = (
        x.reshape(num_seqs, num_v_heads, num_chunks, chunk, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    )
    cum = decay.reshape(num_seqs, num_v_heads, num_chunks, chunk).cumsum(dim=-1)
    upper = torch.ones(chunk, chunk, dtype=torch.bool).triu(1)
    pairwise = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ key.transpose(-1, -2)) * pairwise
    intra = (query @ key.transpose(-1, -2)) * pairwise
    new_values = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut, k_beta * cum.exp().unsqueeze(-1), upper=False,
                                               unitriangular=True)
    query = query * cum.exp().unsqueeze(-1)
    key = key * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    state = initial_state.to(dtype).transpose(-1, -2).clone()
    stops = [o // chunk if 0 < o < lengths[n] and o % chunk == 0 else -1
             for n, o in enumerate(checkpoint_offsets.tolist())]
    out = torch.empty(num_seqs, num_v_heads, num_chunks, chunk, v_dim, dtype=dtype)
    for i in range(num_chunks):
        for n, stop in enumerate(stops):
            if stop == i:
                checkpoint_state[n].copy_(state[n].transpose(-1, -2))
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        out[:, :, i] = query[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(num_seqs, num_v_heads, padded, v_dim).transpose(1, 2)
    o = torch.empty(v.shape, dtype=q.dtype)
    for n, (b, start, end) in enumerate(spans):
        o[b, start:end] = out[n, : end - start]
    return o, state.transpose(-1, -2).contiguous()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("use_qk_l2norm", [False, True])
def test_per_sequence_scan_equals_the_batched_math_on_a_mixed_length_batch(dtype, use_qk_l2norm):
    lengths = [1, 200, 64, 7, 129, 0, 65]
    q, k, v, g, beta, h0, cu = _inputs(lengths, dtype, seed=5)
    offsets = torch.tensor([0, 128, 0, 64, 64, 64, 64])
    checkpoints = torch.full((len(lengths), V_HEADS, V_DIM, K_DIM), -7.0, dtype=dtype)
    want_checkpoints = checkpoints.clone()

    o, final = fp32_gdn.torch_chunk_gated_delta_rule(
        q, k, v, g, beta, scale=0.41, initial_state=h0, output_final_state=True, cu_seqlens=cu,
        use_qk_l2norm_in_kernel=use_qk_l2norm, checkpoint_state=checkpoints, checkpoint_offsets=offsets,
    )

    want_o, want_final = _batched_reference(q, k, v, g, beta, 0.41, h0, cu, use_qk_l2norm, want_checkpoints, offsets)
    tol = {torch.float32: {"atol": 1e-6, "rtol": 1e-5}, torch.float64: {"atol": 1e-13, "rtol": 1e-12}}[dtype]
    assert final.dtype == want_final.dtype and final.shape == want_final.shape
    torch.testing.assert_close(o, want_o, **tol)
    torch.testing.assert_close(final, want_final, **tol)
    torch.testing.assert_close(checkpoints, want_checkpoints, **tol)
    torch.testing.assert_close(final[5], h0[5].to(final.dtype), rtol=0, atol=0)  # an empty sequence keeps h0


def test_keeps_flas_argument_checks():
    q, k, v, g, beta, h0, cu = _inputs([5, 9], torch.float32)
    with pytest.raises(ValueError, match="number of initial states"):
        fp32_gdn.torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=h0[:1], cu_seqlens=cu)
    with pytest.raises(ValueError, match="share a dtype"):
        fp32_gdn.torch_chunk_gated_delta_rule(q, k.double(), v, g, beta, cu_seqlens=cu)
    with pytest.raises(ValueError, match="go together"):
        fp32_gdn.torch_chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu, checkpoint_state=h0.clone())


def _fake_gdn_module():
    module = ModuleType("fake_qwen_gdn_linear_attn")
    module.calls = []

    def fla(q, k, v, g, beta, **kwargs):
        module.calls.append(q.dtype)
        return "fla", None

    module.fla_chunk_gated_delta_rule = fla
    module._resolve_gdn_prefill_backend = lambda vllm_config: ("auto", vllm_config.active)
    return module


def _config(dtype, active, backend="TRITON_ATTN", backend_per_kind=None):
    attention = SimpleNamespace(backend=None if backend is None else SimpleNamespace(name=backend),
                                backend_per_kind=backend_per_kind or {})
    return SimpleNamespace(model_config=SimpleNamespace(dtype=dtype), attention_config=attention, active=active)


@pytest.fixture
def fp32_env(monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    monkeypatch.delenv("VLLM_FLOAT32_MATMUL_PRECISION", raising=False)
    return monkeypatch


def test_dispatch_routes_fp32_to_torch_and_bf16_to_fla():
    module = _fake_gdn_module()
    fp32_gdn._gdn_module_patch(module).apply_patch()

    q, k, v, g, beta, h0, cu = _inputs([5, 66], torch.float32)
    o, final = module.fla_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=h0, output_final_state=True,
                                                 cu_seqlens=cu)
    assert module.calls == [] and o.dtype == torch.float32 and final.shape == h0.shape

    bf16 = [x.bfloat16() for x in (q, k, v, g, beta)]
    assert module.fla_chunk_gated_delta_rule(*bf16, cu_seqlens=cu) == ("fla", None)
    assert module.calls == [torch.bfloat16]


def test_resolver_refuses_an_fp32_model_off_the_triton_slot(fp32_env):
    module = _fake_gdn_module()
    fp32_gdn._gdn_module_patch(module).apply_patch()

    assert module._resolve_gdn_prefill_backend(_config(torch.float32, "triton")) == ("auto", "triton")
    assert module._resolve_gdn_prefill_backend(_config(torch.bfloat16, "flashinfer")) == ("auto", "flashinfer")
    with pytest.raises(ValueError, match="gdn_prefill_backend='triton'"):
        module._resolve_gdn_prefill_backend(_config(torch.float32, "flashinfer"))


def _patched_resolver():
    module = _fake_gdn_module()
    fp32_gdn._gdn_module_patch(module).apply_patch()
    return module._resolve_gdn_prefill_backend


def test_triton_f32_default_must_be_ieee(fp32_env):
    resolve = _patched_resolver()
    assert resolve(_config(torch.float32, "triton")) == ("auto", "triton")
    for value in (None, "tf32", "tf32x3"):
        if value is None:
            fp32_env.delenv("TRITON_F32_DEFAULT")
        else:
            fp32_env.setenv("TRITON_F32_DEFAULT", value)
        with pytest.raises(ValueError, match="TRITON_F32_DEFAULT=ieee"):
            resolve(_config(torch.float32, "triton"))
        assert resolve(_config(torch.bfloat16, "triton")) == ("auto", "triton")  # bf16 is not checked


def test_attention_backend_must_be_triton_attn(fp32_env):
    resolve = _patched_resolver()
    assert resolve(_config(torch.float32, "triton", backend_per_kind={"full": SimpleNamespace(name="TRITON_ATTN")})) \
        == ("auto", "triton")
    for backend in (None, "FLASH_ATTN", "FLEX_ATTENTION"):
        with pytest.raises(ValueError, match="attention_backend='TRITON_ATTN'"):
            resolve(_config(torch.float32, "triton", backend=backend))
    with pytest.raises(ValueError, match=r"backend_per_kind\['sliding'\]='TRITON_ATTN'"):
        resolve(_config(torch.float32, "triton", backend_per_kind={"sliding": SimpleNamespace(name="FLASH_ATTN")}))
    assert resolve(_config(torch.bfloat16, "triton", backend="FLASH_ATTN")) == ("auto", "triton")


def test_float32_matmul_precision_must_be_highest(fp32_env):
    resolve = _patched_resolver()
    for value in ("highest", "HIGHEST"):
        fp32_env.setenv("VLLM_FLOAT32_MATMUL_PRECISION", value)
        assert resolve(_config(torch.float32, "triton")) == ("auto", "triton")
    for value in ("high", "medium"):
        fp32_env.setenv("VLLM_FLOAT32_MATMUL_PRECISION", value)
        with pytest.raises(ValueError, match="VLLM_FLOAT32_MATMUL_PRECISION=highest"):
            resolve(_config(torch.float32, "triton"))
        assert resolve(_config(torch.bfloat16, "triton")) == ("auto", "triton")


class _FakeNorm(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(hidden, generator=torch.Generator().manual_seed(3)) * 0.1)
        self.variance_epsilon = 1e-6

    def forward(self, x, residual=None):
        return "original"


def _gemma_ref(h, w, eps):
    h = h.double()
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * (1 + w.double())).float()


def test_rms_norm_runs_fp32_in_torch_in_place_and_leaves_bf16_alone():
    norm_cls = type("FakeQwen35RMSNorm", (_FakeNorm,), {})
    fp32_gdn._rms_norm_patch(norm_cls).apply_patch()
    norm = norm_cls(16)
    gen = torch.Generator().manual_seed(4)
    x = torch.randn(3, 16, generator=gen)
    residual = torch.randn(3, 16, generator=gen)
    want_residual = x + residual

    torch.testing.assert_close(norm(x), _gemma_ref(x, norm.weight, 1e-6))
    out, res = norm(x, residual)
    assert out is x and res is residual
    torch.testing.assert_close(residual, want_residual)
    torch.testing.assert_close(x, _gemma_ref(want_residual, norm.weight, 1e-6))

    assert norm(x.bfloat16()) == "original"
    assert norm(x.bfloat16(), residual.bfloat16()) == "original"


def test_switch_off_installs_nothing(monkeypatch):
    monkeypatch.delenv("ARCTIC_FP32_GDN", raising=False)
    monkeypatch.setattr(fp32_gdn, "_PATCHED", False)
    monkeypatch.setitem(sys.modules, "vllm", None)  # importing vLLM would raise

    fp32_gdn.ensure_fp32_gdn_patch()

    assert fp32_gdn._PATCHED is False


def test_switch_on_patches_the_gdn_module_and_the_cuda_norm(monkeypatch):
    gdn = _fake_gdn_module()
    norm_cls = type("Qwen3_5RMSNorm", (_FakeNorm,), {})
    original_fla, original_forward = gdn.fla_chunk_gated_delta_rule, norm_cls.forward
    modules = {
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": gdn,
        "vllm.platforms": SimpleNamespace(current_platform=SimpleNamespace(is_cuda=lambda: True)),
        "vllm.models.qwen3_5.nvidia.model": SimpleNamespace(Qwen3_5RMSNorm=norm_cls),
    }
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.mamba",
                 "vllm.model_executor.layers.mamba.gdn", "vllm.models", "vllm.models.qwen3_5",
                 "vllm.models.qwen3_5.nvidia"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["vllm.model_executor.layers.mamba.gdn"], "qwen_gdn_linear_attn", gdn,
                        raising=False)
    monkeypatch.setenv("ARCTIC_FP32_GDN", "1")
    monkeypatch.setattr(fp32_gdn, "_PATCHED", False)

    fp32_gdn.ensure_fp32_gdn_patch()
    fp32_gdn.ensure_fp32_gdn_patch()  # idempotent: a second ArcticPatch on the same names would raise

    assert fp32_gdn._PATCHED is True
    assert gdn.fla_chunk_gated_delta_rule._arctic_fp32_gdn_original is original_fla
    assert norm_cls.forward is not original_forward and norm_cls._orig_forward is original_forward
