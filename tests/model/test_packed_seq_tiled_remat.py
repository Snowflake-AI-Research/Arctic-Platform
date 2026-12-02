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
"""CPU checks for packed mixer tiling: budget, batch size, and missing packed boundaries."""

from __future__ import annotations

import importlib.util
import types

import pytest
import torch
from torch import nn

from arctic_platform.model.config import TiledRematPatch
from arctic_platform.model.patches.packed_seq_tiled_remat import install_packed_seq_tiled_remat

_RUNTIME = "deepspeed.runtime.activation_checkpointing.tiled_rematerialization"


class _Attn(nn.Module):
    def forward(self, hidden_states, position_ids=None, cu_seq_lens_q=None, cu_seq_lens_k=None, seq_idx=None):
        return hidden_states


class _DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()
        self.mlp = nn.Identity()


class _Model(nn.Module):
    def __init__(self, impl):
        super().__init__()
        self.config = type("Config", (), {"_attn_implementation": impl})()
        self.layer = _DecoderLayer()


@pytest.fixture(autouse=True)
def _restore_attn_forward():
    original = _Attn.forward
    yield
    _Attn.forward = original


def test_token_budget_default_is_8192():
    assert TiledRematPatch().token_budget == 8192


def test_rejects_attention_that_is_not_flash():
    model = _Model("sdpa")
    with pytest.raises(ValueError, match="flash attention"):
        install_packed_seq_tiled_remat(model, 128)


def test_plan_packed_tiles_keeps_whole_samples_under_the_budget():
    runtime = pytest.importorskip(_RUNTIME)
    cu_seqlens = torch.tensor([0, 100, 200, 350], dtype=torch.int32)
    tiles = runtime.plan_packed_tiles(cu_seqlens, token_budget=150)
    assert tiles == [(0, 1, 0, 100), (1, 2, 100, 200), (2, 3, 200, 350)]
    one_sample = torch.tensor([0, 500], dtype=torch.int32)
    assert runtime.plan_packed_tiles(one_sample, token_budget=150) == [(0, 1, 0, 500)]


def test_rejects_a_missing_mixer():
    pytest.importorskip(_RUNTIME)

    class _Bare(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"_attn_implementation": "flash_attention_2"})()

    with pytest.raises(RuntimeError, match="no self_attn/linear_attn"):
        install_packed_seq_tiled_remat(_Bare(), 128)


def test_rejects_micro_batch_above_one():
    pytest.importorskip(_RUNTIME)
    model = _Model("flash_attention_2")
    install_packed_seq_tiled_remat(model, 128)
    hidden = torch.zeros(2, 4, 8)
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="micro batch 1"):
        model.layer.self_attn(hidden, cu_seq_lens_q=cu_seqlens)


def test_rejects_a_forward_without_packed_boundaries():
    pytest.importorskip(_RUNTIME)
    model = _Model("flash_attention_2")
    install_packed_seq_tiled_remat(model, 128)
    hidden = torch.zeros(1, 4, 8)
    with pytest.raises(RuntimeError, match="Packed batches are required"):
        model.layer.self_attn(hidden)


def test_rejects_seq_idx_that_disagrees_with_cu_seqlens():
    pytest.importorskip(_RUNTIME)
    model = _Model("flash_attention_2")
    install_packed_seq_tiled_remat(model, 128)
    hidden = torch.zeros(1, 4, 8)
    cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32)
    seq_idx = torch.zeros(1, 4, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="seq_idx disagrees"):
        model.layer.self_attn(hidden, cu_seq_lens_q=cu_seqlens, seq_idx=seq_idx)


def test_forward_passes_the_configured_token_budget():
    runtime = pytest.importorskip(_RUNTIME)
    seen = {}
    real_compute = runtime.packed_seq_tiled_rematerialize_compute
    real_classify = runtime.classify_packed_kwarg

    def _compute(
        fn,
        hidden,
        cu_seqlens,
        shards=None,
        token_budget=None,
        compute_params=None,
        pass_cu_seqlens_cpu=False,
        tile_kwargs_fn=None,
        **kwargs,
    ):
        seen["token_budget"] = token_budget
        seen["cu_seqlens"] = cu_seqlens
        return hidden

    def _classify(name, value, num_samples):
        return "pass"

    runtime.packed_seq_tiled_rematerialize_compute = _compute
    runtime.classify_packed_kwarg = _classify
    try:
        model = _Model("flash_attention_2")
        install_packed_seq_tiled_remat(model, 128)
        hidden = torch.zeros(1, 4, 8)
        cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32)
        out = model.layer.self_attn(hidden, cu_seq_lens_q=cu_seqlens)
    finally:
        runtime.packed_seq_tiled_rematerialize_compute = real_compute
        runtime.classify_packed_kwarg = real_classify
    assert out.shape == hidden.shape
    assert seen["token_budget"] == 128
    assert torch.equal(seen["cu_seqlens"], cu_seqlens)


def _instance_forward(
    self, hidden_states, position_ids=None, cu_seq_lens_q=None, cu_seq_lens_k=None, seq_idx=None, **kw
):
    self.calls.append("instance")
    return hidden_states


def test_tiles_an_instance_level_forward(monkeypatch):
    # fp32_parity sets the attention forward on the instance; it shadows the class, so it must be tiled itself.
    runtime = pytest.importorskip(_RUNTIME)
    calls = []

    def _compute(
        fn,
        hidden,
        cu_seqlens,
        shards=None,
        token_budget=None,
        compute_params=None,
        pass_cu_seqlens_cpu=False,
        tile_kwargs_fn=None,
        **kwargs,
    ):
        calls.append("compute")
        return fn(hidden, cu_seqlens=cu_seqlens)

    monkeypatch.setattr(runtime, "packed_seq_tiled_rematerialize_compute", _compute)
    monkeypatch.setattr(runtime, "classify_packed_kwarg", lambda name, value, num_samples: "pass")
    model = _Model("flash_attention_2")
    attn = model.layer.self_attn
    attn.calls = calls
    attn.forward = types.MethodType(_instance_forward, attn)
    install_packed_seq_tiled_remat(model, 128)
    hidden = torch.zeros(1, 4, 8)
    out = attn(hidden, cu_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32))
    assert calls == ["compute", "instance"]
    assert out.shape == hidden.shape


def test_rejects_an_instance_forward_not_bound_to_the_mixer():
    pytest.importorskip(_RUNTIME)
    model = _Model("flash_attention_2")
    model.layer.self_attn.forward = lambda hidden_states, **kw: hidden_states
    with pytest.raises(RuntimeError, match="instance-level forward"):
        install_packed_seq_tiled_remat(model, 128)


def test_installing_twice_does_not_tile_twice():
    pytest.importorskip(_RUNTIME)
    model = _Model("flash_attention_2")
    install_packed_seq_tiled_remat(model, 128)
    tiled = _Attn.forward
    install_packed_seq_tiled_remat(model, 128)
    assert _Attn.forward is tiled


def test_tiles_full_attention_under_fp32_parity(monkeypatch):
    # Regression: with fp32_parity on, the Qwen3.5 full-attention layers ran untiled (instance forward shadowing).
    pytest.importorskip(_RUNTIME)
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from arctic_platform.model.implementations.gpu import qwen3_5_dense_parity
    from arctic_platform.model.patches import packed_seq_tiled_remat

    attention_cls = modeling_qwen3_5.Qwen3_5Attention
    monkeypatch.setattr(attention_cls, "forward", vars(attention_cls)["forward"])
    config = Qwen3_5TextConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        vocab_size=64,
        layer_types=["full_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    model = modeling_qwen3_5.Qwen3_5ForCausalLM(config)
    # Build on sdpa (no flash package needed on CPU); the installer only checks the configured implementation.
    model.config._attn_implementation = "flash_attention_2"
    assert qwen3_5_dense_parity.apply_fp32_parity(model, sequence_parallel=False) == 1
    attns = [m for m in model.modules() if isinstance(m, attention_cls)]
    assert attns and all("forward" in m.__dict__ for m in attns)
    install_packed_seq_tiled_remat(model, 128)
    assert all(packed_seq_tiled_remat._runs_tiled(m) for m in attns)
    if importlib.util.find_spec("deepspeed.runtime.activation_checkpointing.tiled_rowwise") is not None:
        norms = [m for m in model.modules() if hasattr(m, qwen3_5_dense_parity._NORM_EPSILON_ATTRIBUTE)]
        assert norms and all(getattr(m, qwen3_5_dense_parity._ROW_CHUNK_ATTRIBUTE) == 128 for m in norms)


@pytest.mark.parametrize("tile_forward", [False, True])
def test_forward_passes_tile_forward(monkeypatch, tile_forward):
    runtime = pytest.importorskip(_RUNTIME)
    seen = {}

    def _compute(
        fn,
        hidden,
        cu_seqlens,
        shards=None,
        token_budget=None,
        compute_params=None,
        pass_cu_seqlens_cpu=False,
        tile_kwargs_fn=None,
        **kwargs,
    ):
        seen["tile_forward"] = kwargs.get("tile_forward")
        return hidden

    monkeypatch.setattr(runtime, "packed_seq_tiled_rematerialize_compute", _compute)
    monkeypatch.setattr(runtime, "classify_packed_kwarg", lambda name, value, num_samples: "pass")
    model = _Model("flash_attention_2")
    install_packed_seq_tiled_remat(model, 128, tile_forward=tile_forward)
    model.layer.self_attn(torch.zeros(1, 4, 8), cu_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32))
    assert seen["tile_forward"] is tile_forward


@pytest.mark.parametrize("fp32_residual", [False, True])
def test_parity_norm_row_chunks_match_the_whole_row(fp32_residual):
    pytest.importorskip("deepspeed.runtime.activation_checkpointing.tiled_rowwise")
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from arctic_platform.model.implementations.gpu import qwen3_5_dense_parity as parity

    config = Qwen3_5TextConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        vocab_size=64,
        layer_types=["full_attention"],
    )
    config._attn_implementation = "sdpa"
    model = modeling_qwen3_5.Qwen3_5ForCausalLM(config).to(torch.bfloat16)
    parity.apply_fp32_parity(model, sequence_parallel=False)
    norm = model.model.layers[0].input_layernorm
    with torch.no_grad():
        norm.weight.normal_(0.0, 0.2)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 37, 32, generator=g).to(torch.bfloat16)
    r0 = torch.randn(1, 37, 32, generator=g).to(torch.bfloat16)
    g_out = torch.randn(1, 37, 32, generator=g)
    g_res = torch.randn(1, 37, 32, generator=g)

    def run(row_chunk):
        if row_chunk is None:
            norm.__dict__.pop(parity._ROW_CHUNK_ATTRIBUTE, None)
        else:
            setattr(norm, parity._ROW_CHUNK_ATTRIBUTE, row_chunk)
        norm.weight.grad = None
        x, r = x0.clone().requires_grad_(), r0.clone().requires_grad_()
        out, residual = parity._fused_add_rms_norm(norm, x, r, fp32_residual)
        (out.float() * g_out).sum().add_((residual.float() * g_res).sum()).backward()
        return out, residual, x.grad, r.grad, norm.weight.grad.clone()

    ref = run(None)
    got = run(5)
    for a, b in zip(got[:4], ref[:4]):
        assert torch.equal(a, b)
    torch.testing.assert_close(got[4].float(), ref[4].float(), rtol=1e-2, atol=1e-2)


def test_fla_chunk_indices_follow_the_varlen_chunk_layout():
    from arctic_platform.model.patches.packed_seq_tiled_remat import _fla_chunk_indices

    # Lengths 1, 63, 1, 135: one 64-token chunk each, except three for the last sample.
    cu_seqlens = torch.tensor([0, 1, 64, 65, 200], dtype=torch.int32)
    indices = _fla_chunk_indices(cu_seqlens, torch.device("cpu"))["chunk_indices"]
    assert indices.dtype == cu_seqlens.dtype
    assert indices.tolist() == [[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 2]]


def test_fla_chunk_indices_match_fla():
    index = pytest.importorskip("fla.ops.utils.index")
    from arctic_platform.model.patches.packed_seq_tiled_remat import _fla_chunk_indices

    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        lens = torch.randint(1, 300, (12,), generator=gen)
        cu_seqlens = torch.nn.functional.pad(lens.cumsum(0), (1, 0)).to(torch.int32)
        ours = _fla_chunk_indices(cu_seqlens, torch.device("cpu"))["chunk_indices"]
        assert torch.equal(ours, index.prepare_chunk_indices(cu_seqlens, 64))

