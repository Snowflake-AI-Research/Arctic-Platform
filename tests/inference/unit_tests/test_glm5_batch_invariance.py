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

from arctic_platform.inference.vllm.glm5_batch_invariance import _single_split


def test_sparse_mla_attention_runs_one_split():
    seen = {}

    def flash_attn_varlen_func(*args, **kwargs):
        seen.update(kwargs)
        return "out"

    call = _single_split(flash_attn_varlen_func)
    assert call(q=1, num_splits=0) == "out"
    assert seen == {"q": 1, "num_splits": 1}
    assert call.__wrapped__ is flash_attn_varlen_func


def test_grouped_topk_is_row_invariant_and_matches_the_reference_math():
    import torch

    from arctic_platform.inference.vllm.glm5_batch_invariance import grouped_topk

    torch.manual_seed(0)
    logits = torch.randn(7, 288)
    bias = torch.randn(288) * 0.1
    kwargs = dict(topk=8, renormalize=True, num_expert_group=1, topk_group=1, scoring_func="sigmoid",
                  routed_scaling_factor=2.5, e_score_correction_bias=bias)  # fmt: skip
    weights, ids = grouped_topk(None, logits, **kwargs)
    scores = logits.sigmoid()
    want_ids = torch.topk(scores + bias, k=8, dim=-1, sorted=True)[1]
    want = scores.gather(1, want_ids)
    want = want / want.sum(-1, keepdim=True) * 2.5
    assert torch.equal(ids, want_ids.int())
    torch.testing.assert_close(weights, want)
    for row in range(7):
        alone_w, alone_ids = grouped_topk(None, logits[row : row + 1], **kwargs)
        assert torch.equal(alone_w[0], weights[row]) and torch.equal(alone_ids[0], ids[row])

    padding = torch.tensor([False, False, True, False, False, False, True])
    padded_w, padded_ids = grouped_topk(None, logits, **kwargs, is_padding=padding)
    assert torch.equal(padded_w[~padding], weights[~padding]) and torch.equal(padded_ids[~padding], ids[~padding])
    assert bool((padded_w[padding] == 0).all()) and bool((padded_ids[padding] == -1).all())


def test_deterministic_topk_breaks_ties_by_column_and_orders_descending():
    import torch

    from arctic_platform.inference.vllm.glm5_batch_invariance import deterministic_topk

    logits = torch.tensor(
        [
            [0.5, 2.0, 2.0, -1.0, 2.0, 0.0],  # ties at columns 1, 2, 4; window [0, 6)
            [9.0, -3.0, -0.0, 0.0, -2.0, 7.0],  # window [1, 5): columns 1..4
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # window [4, 6): fewer valid columns than k
        ]
    )
    starts, ends = torch.tensor([0, 1, 4]), torch.tensor([6, 5, 6])
    out = torch.empty(3, 3, dtype=torch.int32)
    deterministic_topk(logits, starts, ends, 3, out)
    assert out.tolist() == [[4, 2, 1], [3, 2, 1], [1, 0, -1]]
    torch.manual_seed(0)
    big = torch.randn(5, 300).round(decimals=1)  # many ties
    zeros, ends = torch.zeros(5, dtype=torch.long), torch.full((5,), 300)
    a = deterministic_topk(big, zeros, ends, 64, torch.empty(5, 64, dtype=torch.int32))
    b = deterministic_topk(big[2:3], zeros[:1], ends[:1], 64, torch.empty(1, 64, dtype=torch.int32))
    assert torch.equal(a[2:3], b)
    assert torch.equal(a.sort(dim=-1, descending=True).values, a)


def test_indexer_topk_covers_both_entry_points_of_vllms_selector():
    import inspect

    import pytest
    import torch

    pytest.importorskip("vllm")
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.models.glm5next.nvidia import sparse_indexer

    from arctic_platform.inference.vllm import glm5_batch_invariance

    original = sparse_indexer.get_indexer_topk
    kernel_calls = []

    class Kernel:
        def forward_prefill(self, logits, row_starts, row_ends, topk_indices, topk_tokens):
            kernel_calls.append(row_starts)
            topk_indices.fill_(-1)

    sparse_indexer.get_indexer_topk = lambda backend: Kernel()
    try:
        glm5_batch_invariance._deterministic_indexer_topk()
        topk = sparse_indexer.get_indexer_topk("auto")
    finally:
        sparse_indexer.get_indexer_topk = original
    logits = torch.tensor([[1.0, 3.0, 3.0, 9.0], [2.0, 0.0, 5.0, 5.0]])  # row 0 holds 3 keys: 9.0 is not one
    ends = torch.tensor([3, 4], dtype=torch.int32)
    prefill, decode = torch.empty(2, 2, dtype=torch.int32), torch.empty(2, 2, dtype=torch.int32)
    topk.forward_prefill(logits, None, ends, prefill, 2)
    topk(logits, ends[:, None], 1, decode, 2, 4)
    assert prefill.tolist() == decode.tolist() == [[2, 1], [3, 2]]
    assert kernel_calls == [None]
    methods = {"forward_prefill": SparseIndexerTopk.forward_prefill, "__call__": SparseIndexerTopk.forward}
    for name, vllm_method in methods.items():
        ours = list(inspect.signature(getattr(type(topk), name)).parameters)
        assert ours == list(inspect.signature(vllm_method).parameters), name


def test_shardq_is_off_for_the_sparse_attention_backend(monkeypatch):
    import pytest

    pytest.importorskip("vllm")
    from vllm.v1.attention.backends.mla.flashattn_mla_sparse import FlashAttnMLASparseImpl

    from arctic_platform.inference.vllm import glm5_batch_invariance

    monkeypatch.setattr(FlashAttnMLASparseImpl, "supports_shardq", True)  # raises if vLLM renames the switch
    glm5_batch_invariance._no_shardq()
    assert FlashAttnMLASparseImpl.supports_shardq is False


def test_indexer_head_weights_use_the_batch_invariant_matmul(monkeypatch):
    import sys
    import types

    import torch

    from arctic_platform.inference.vllm import batch_invariant_fp32_logits
    from arctic_platform.inference.vllm import glm5_batch_invariance

    calls = []

    def matmul_fp32_out(a, b):
        calls.append((a.dtype, b.dtype))
        return a.float() @ b.float()

    attention = types.ModuleType("vllm.models.glm5next.common.attention")
    attention.torch = torch
    common = types.ModuleType("vllm.models.glm5next.common")
    common.attention = attention
    for name, module in (("vllm", types.ModuleType("vllm")), ("vllm.models", types.ModuleType("vllm.models")),
                         ("vllm.models.glm5next", types.ModuleType("vllm.models.glm5next")),
                         ("vllm.models.glm5next.common", common),
                         ("vllm.models.glm5next.common.attention", attention)):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(batch_invariant_fp32_logits, "matmul_fp32_out", matmul_fp32_out)
    glm5_batch_invariance._batch_invariant_indexer_head_weights()

    hidden = torch.randn(5, 8, dtype=torch.bfloat16)
    weight = torch.randn(8, 3, dtype=torch.bfloat16).float()
    out = attention.torch.mm(hidden.float(), weight)
    assert calls == [(torch.bfloat16, torch.bfloat16)]
    assert torch.equal(out, hidden.float() @ weight)
    assert attention.torch.mm(hidden, hidden.t()).dtype == torch.bfloat16 and len(calls) == 1
    assert attention.torch.float32 is torch.float32 and attention.torch.Tensor is torch.Tensor


def test_router_gate_keeps_a_force_fp32_compute_weight_in_the_model_dtype(monkeypatch):
    import sys
    import types

    import torch

    from arctic_platform.inference.vllm import batch_invariant_fp32_logits
    from arctic_platform.inference.vllm import glm5_batch_invariance

    class GateLinear(torch.nn.Module):
        def __init__(self, input_size, output_size, bias=False, out_dtype=None, params_dtype=None,
                     force_fp32_compute=False, prefix=""):  # fmt: skip
            super().__init__()
            # vLLM 0.34 under batch invariance: the router kernels are off, so force_fp32_compute stores fp32.
            dtype = torch.float32 if force_fp32_compute else torch.bfloat16
            self.weight = torch.nn.Parameter(torch.randn(output_size, input_size).to(dtype), requires_grad=False)
            self.out_dtype, self.bias = out_dtype, None

        def forward(self, x):
            raise AssertionError("the stock forward picks its kernel by token count")

        def _return(self, output):
            return output, None

    gate_linear = types.ModuleType("vllm.model_executor.layers.fused_moe.router.gate_linear")
    gate_linear.GateLinear = GateLinear
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe",
                 "vllm.model_executor.layers.fused_moe.router"):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, gate_linear.__name__, gate_linear)
    calls = []

    def matmul_fp32_out(a, b):
        calls.append((a.dtype, b.dtype))
        return a.float() @ b.float()

    monkeypatch.setattr(batch_invariant_fp32_logits, "matmul_fp32_out", matmul_fp32_out)
    glm5_batch_invariance.ensure_batch_invariant_router_gate()

    gate = GateLinear(8, 4, out_dtype=torch.float32, force_fp32_compute=True, prefix="gate")
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    logits, _ = gate(x)
    assert gate.weight.dtype == torch.bfloat16
    assert calls == [(torch.bfloat16, torch.bfloat16)] and logits.dtype == torch.float32
    assert torch.equal(logits, x.float() @ gate.weight.float().t())


def test_sparse_mla_prefill_always_takes_the_mqa_path(monkeypatch):
    import sys
    import types

    from arctic_platform.inference.vllm import glm5_batch_invariance

    class MLAAttention:
        def _use_sparse_mha(self, attn_metadata):
            return True

    mla_attention = types.ModuleType("vllm.model_executor.layers.attention.mla_attention")
    mla_attention.MLAAttention = MLAAttention
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.attention"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, mla_attention.__name__, mla_attention)
    glm5_batch_invariance._sparse_mla_always_mqa()

    assert MLAAttention()._use_sparse_mha(object()) is False


def test_tokens_that_fit_in_index_topk_get_causal_indices_beside_longer_sequences(monkeypatch):
    import sys
    import types

    import torch

    from arctic_platform.inference.vllm import glm5_batch_invariance

    def _fill_causal_indices(rows, positions):
        causal_range = torch.arange(rows.shape[1], dtype=torch.int32)
        rows[:] = causal_range[None, :]
        rows[causal_range[None, :] > positions[:, None].to(torch.int32)] = -1

    def sparse_attn_indexer_kpool(hidden_states, topk_tokens, topk_indices_buffer, positions=None):
        topk_indices_buffer[: hidden_states.shape[0]] = 7  # stands in for scored selections
        return topk_indices_buffer

    common = types.ModuleType("vllm.models.glm5next.common.sparse_indexer")
    common._fill_causal_indices = _fill_causal_indices
    nvidia = types.ModuleType("vllm.models.glm5next.nvidia.sparse_indexer")
    nvidia.sparse_attn_indexer_kpool = sparse_attn_indexer_kpool
    for name in ("vllm", "vllm.models", "vllm.models.glm5next", "vllm.models.glm5next.common",
                 "vllm.models.glm5next.nvidia"):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, common.__name__, common)
    monkeypatch.setitem(sys.modules, nvidia.__name__, nvidia)
    sys.modules["vllm.models.glm5next.nvidia"].sparse_indexer = nvidia
    glm5_batch_invariance._causal_indices_per_token()

    buffer = torch.full((4, 4), -2, dtype=torch.int32)
    positions = torch.tensor([0, 2, 3, 9])
    out = nvidia.sparse_attn_indexer_kpool(torch.zeros(4, 1), 4, buffer, positions=positions)

    assert out is buffer
    assert buffer[:3].tolist() == [[0, -1, -1, -1], [0, 1, 2, -1], [0, 1, 2, 3]]
    assert buffer[3].tolist() == [7, 7, 7, 7]


def test_an_unknown_patch_to_skip_is_rejected(monkeypatch):
    import pytest

    from arctic_platform.inference.vllm import glm5_batch_invariance

    monkeypatch.setenv(glm5_batch_invariance.ENV_VAR, "1")
    monkeypatch.setenv(glm5_batch_invariance.SKIP_ENV_VAR, "one_split, no_such_patch")
    monkeypatch.setattr(glm5_batch_invariance, "_APPLIED", False)
    with pytest.raises(ValueError, match="no_such_patch"):
        glm5_batch_invariance.ensure_glm5_batch_invariance()


def test_causal_rows_fill_without_a_host_sync_matches_the_row_selection():
    import torch

    from arctic_platform.inference.vllm.glm5_batch_invariance import fill_causal_rows

    def by_selection(buffer, positions, topk_tokens):
        positions = positions[: buffer.shape[0]]
        rows = torch.nonzero(positions < topk_tokens).flatten()
        col = torch.arange(buffer.shape[1], dtype=torch.int32)
        causal = col[None, :].repeat(rows.numel(), 1)
        causal[col[None, :] > positions[rows, None].to(torch.int32)] = -1
        buffer[rows] = causal

    torch.manual_seed(0)
    for rows, n_positions in ((6, 6), (6, 4), (4, 6)):
        buffer = torch.randint(-1, 50, (rows, 16), dtype=torch.int32)
        positions = torch.randint(0, 24, (n_positions,))
        expected = buffer.clone()
        by_selection(expected[:n_positions], positions, 12)
        fill_causal_rows(buffer, positions, 12)
        assert torch.equal(buffer, expected)


def test_indexer_key_norm_runs_eagerly_with_the_reference_math(monkeypatch):
    import sys
    import types

    import torch
    import torch.nn.functional as F

    from arctic_platform.inference.vllm import glm5_batch_invariance

    attention = types.ModuleType("vllm.models.glm5next.common.attention")
    attention._fused_indexer_k_norm = "compiled"
    common = types.ModuleType("vllm.models.glm5next.common")
    common.attention = attention
    for name, module in (("vllm", types.ModuleType("vllm")), ("vllm.models", types.ModuleType("vllm.models")),
                         ("vllm.models.glm5next", types.ModuleType("vllm.models.glm5next")),
                         ("vllm.models.glm5next.common", common),
                         ("vllm.models.glm5next.common.attention", attention)):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, module)
    glm5_batch_invariance._eager_indexer_k_norm()

    x = torch.randn(16, 128, dtype=torch.bfloat16)
    weight, bias = torch.randn(128), torch.randn(128)
    out = attention._fused_indexer_k_norm(x, weight, bias, 128, 1e-6)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, F.layer_norm(x.float(), (128,), weight, bias, 1e-6).to(torch.bfloat16))
    assert torch.equal(attention._fused_indexer_k_norm(x[3:4], weight, bias, 128, 1e-6), out[3:4])


def test_block_fp8_moe_takes_one_fixed_config_at_every_batch_size(monkeypatch):
    import sys
    import types

    from arctic_platform.inference.vllm import glm5_batch_invariance

    fused_moe = types.ModuleType("vllm.model_executor.layers.fused_moe.fused_moe")
    fused_moe.get_default_config = lambda M, E, N, K, topk, dtype, block_shape=None: {"BLOCK_SIZE_M": M}
    package = types.ModuleType("vllm.model_executor.layers.fused_moe")
    package.fused_moe = fused_moe
    for name, module in (("vllm", types.ModuleType("vllm")),
                         ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
                         ("vllm.model_executor.layers", types.ModuleType("vllm.model_executor.layers")),
                         ("vllm.model_executor.layers.fused_moe", package),
                         ("vllm.model_executor.layers.fused_moe.fused_moe", fused_moe)):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, module)
    glm5_batch_invariance._fixed_fp8_block_moe_config()

    configs = [fused_moe.get_default_config(m, 256, 512, 4096, 8, "fp8_w8a8", [128, 128]) for m in (1, 37, 4096)]
    assert configs == [glm5_batch_invariance.FP8_BLOCK_MOE_CONFIG] * 3
    assert configs[0] is not glm5_batch_invariance.FP8_BLOCK_MOE_CONFIG
    bf16 = [fused_moe.get_default_config(m, 256, 512, 4096, 8, None) for m in (1, 37, 4096)]
    assert bf16 == [glm5_batch_invariance.BF16_MOE_CONFIG] * 3
    assert fused_moe.get_default_config(7, 256, 512, 4096, 8, "fp8_w8a8", None) == {"BLOCK_SIZE_M": 7}
    assert fused_moe.get_default_config(7, 256, 512, 4096, 8, "int8_w8a16", None) == {"BLOCK_SIZE_M": 7}


def test_prefill_chunks_end_at_whole_kpools(monkeypatch):
    import sys
    import types

    from arctic_platform.inference.vllm import glm5_batch_invariance

    assert glm5_batch_invariance.kpool_aligned_chunk_tokens(0, 1001, 6000, 4) == 1000
    assert glm5_batch_invariance.kpool_aligned_chunk_tokens(1000, 1001, 6000, 4) == 1000
    assert glm5_batch_invariance.kpool_aligned_chunk_tokens(4000, 1001, 6000, 4) == 1000
    assert glm5_batch_invariance.kpool_aligned_chunk_tokens(5000, 1003, 6000, 4) == 1003  # the prompt's last chunk
    assert glm5_batch_invariance.kpool_aligned_chunk_tokens(4352, 3, 6000, 4) == 0  # waits for a whole pool
    assert glm5_batch_invariance.kpool_aligned_chunk_tokens(0, 1001, 6000, 1) == 1001

    class Scheduler:
        def __init__(self, vllm_config, mamba_split):
            self.vllm_config = vllm_config
            self.need_mamba_block_aligned_split = mamba_split

        def _mamba_block_aligned_split(self, request, num_new_tokens, local=0, external=0):
            return min(num_new_tokens, 4352 - request.num_computed_tokens - local - external)

    module = types.ModuleType("vllm.v1.core.sched.scheduler")
    module.Scheduler = Scheduler
    for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", module)
    glm5_batch_invariance._kpool_aligned_chunks()
    config = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(index_kpool=4)))
    request = types.SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=6000, num_tokens=6000)
    plain = Scheduler(config, False)
    assert plain.need_mamba_block_aligned_split
    assert plain._mamba_block_aligned_split(request, 4097) == 4096
    aligned = Scheduler(config, True)
    assert aligned._mamba_block_aligned_split(request, 5000) == 4352


def test_kda_prefill_checkpoints_are_off_and_narrowed_to_a_mixed_steps_prefills(monkeypatch):
    import dataclasses
    import sys
    import types

    import torch

    from arctic_platform.inference.vllm import glm5_batch_invariance

    @dataclasses.dataclass
    class Checkpoint:
        checkpoint_offsets: torch.Tensor
        state_indices: torch.Tensor
        offsets: list | None = None
        request_rows: torch.Tensor | None = None
        block_cols: torch.Tensor | None = None

    full = Checkpoint(torch.tensor([0, 0, 5, 7]), torch.tensor([1, 2, 3, 4]), [0, 0, 5, 7], torch.arange(4), None)
    narrowed = glm5_batch_invariance._prefill_checkpoint(full, 2)
    assert narrowed.checkpoint_offsets.tolist() == [5, 7] and narrowed.state_indices.tolist() == [3, 4]
    assert narrowed.offsets == [5, 7] and narrowed.request_rows.tolist() == [2, 3] and narrowed.block_cols is None
    assert glm5_batch_invariance._prefill_checkpoint(None, 2) is None

    @dataclasses.dataclass(frozen=True)
    class Spec:
        num_prefill_checkpoint_blocks: int = 1
        prefill_checkpoint_alignment: int | None = 64

    # vLLM 0.35: a layer's config holds its cache manager's config, whose params carry the checkpoint settings.
    @dataclasses.dataclass(frozen=True)
    class Manager:
        params: Spec = Spec()

    @dataclasses.dataclass(frozen=True)
    class Layer:
        manager_config: Manager = Manager()

    class Glm5NextLinearAttention:
        def get_kv_cache_config(self, vllm_config):
            return Layer()

    module = types.ModuleType("vllm.models.glm5next.common.kda")
    module.Glm5NextLinearAttention = Glm5NextLinearAttention
    for name in ("vllm", "vllm.models", "vllm.models.glm5next", "vllm.models.glm5next.common"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.models.glm5next.common.kda", module)
    glm5_batch_invariance._no_kda_prefill_checkpoints()
    assert Glm5NextLinearAttention().get_kv_cache_config(None) == Layer(Manager(Spec(0, None)))


def test_kda_decode_gets_contiguous_qkv_whatever_the_projection_width(monkeypatch):
    import pytest
    import torch

    from arctic_platform.inference.vllm import glm5_batch_invariance

    kda = pytest.importorskip("vllm.models.glm5next.common.kda")
    seen = {}

    def kernel(**kwargs):
        seen.update({name: kwargs[name].stride() for name in ("q", "k", "v")})
        return kwargs["q"]

    monkeypatch.setattr(kda, "fused_recurrent_kda", kernel)
    glm5_batch_invariance._contiguous_kda_decode_inputs()
    heads, dim = 8, 128  # GLM-5.3-Flash at TP 8: the merged projection's rows are 3336 wide, not a multiple of 16
    merged = torch.randn(5, 3 * heads * dim + heads + 256)
    q, k, v = (part.view(1, 5, heads, dim) for part in merged[:, : 3 * heads * dim].split(heads * dim, dim=1))
    assert q.stride(1) == 3336
    out = kda.fused_recurrent_kda(q=q, k=k, v=v)
    assert seen == dict.fromkeys(("q", "k", "v"), (5 * heads * dim, heads * dim, dim, 1))
    assert torch.equal(out, q)


def test_hc_contract_as_elementwise_adds_has_the_batch_invariant_means_bits(monkeypatch):
    import pytest
    import torch

    from arctic_platform.inference.vllm import glm5_batch_invariance

    mhc = pytest.importorskip("vllm.model_executor.layers.mhc")
    model = pytest.importorskip("vllm.models.glm5next.common.model")
    batch_invariant = pytest.importorskip("vllm.model_executor.determinism.batch_invariant")
    if not torch.cuda.is_available():
        pytest.skip("vLLM's batch-invariant mean is a CUDA kernel")
    calls = []
    monkeypatch.setattr(mhc, "hc_contract", lambda x, n: calls.append(1))
    monkeypatch.setattr(model, "hc_contract", mhc.hc_contract)
    glm5_batch_invariance._elementwise_hc_contract()
    x = (torch.randn(300, 4, 512, device="cuda") * torch.exp2(torch.randint(-30, 10, (300, 4, 512), device="cuda"))).bfloat16()
    assert torch.equal(model.hc_contract(x, 4), batch_invariant.mean_batch_invariant(x, [1]))
    assert not calls  # the start-up comparison passed, so vLLM's mean is not used


def test_mhc_split_count_defaults_to_one_and_rejects_what_the_kernels_do_not_compile(monkeypatch):
    import pytest

    from arctic_platform.inference.vllm.glm5_batch_invariance import MHC_SPLIT_BUCKETS
    from arctic_platform.inference.vllm.glm5_batch_invariance import fixed_splits

    monkeypatch.delenv("ARCTIC_TEST_SPLITS", raising=False)
    assert fixed_splits("ARCTIC_TEST_SPLITS", MHC_SPLIT_BUCKETS) == 1
    monkeypatch.setenv("ARCTIC_TEST_SPLITS", "16")
    assert fixed_splits("ARCTIC_TEST_SPLITS", MHC_SPLIT_BUCKETS) == 16
    for bad in ("8", "0"):
        monkeypatch.setenv("ARCTIC_TEST_SPLITS", bad)
        with pytest.raises(ValueError):
            fixed_splits("ARCTIC_TEST_SPLITS", MHC_SPLIT_BUCKETS)


def _needs_cuda():
    import pytest
    import torch

    pytest.importorskip("vllm")
    if not torch.cuda.is_available():
        pytest.skip("Triton and cuBLASLt kernels need a GPU")


def test_fused_router_picks_the_compositions_experts_and_weights_and_drops_padding(monkeypatch):
    import torch

    from arctic_platform.inference.vllm.glm5_batch_invariance import grouped_topk

    _needs_cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.randn(3001, 288, device="cuda", generator=gen)
    bias = torch.randn(288, device="cuda", generator=gen) * 0.1
    padding = torch.arange(3001, device="cuda") % 7 == 0
    kwargs = dict(topk=8, renormalize=True, num_expert_group=1, topk_group=1, scoring_func="sigmoid",
                  routed_scaling_factor=2.5, e_score_correction_bias=bias, is_padding=padding)  # fmt: skip
    monkeypatch.delenv("ARCTIC_GLM5_FUSED_ROUTER", raising=False)
    weights, ids = grouped_topk(None, logits, **kwargs)
    monkeypatch.setenv("ARCTIC_GLM5_FUSED_ROUTER", "1")
    fused_weights, fused_ids = grouped_topk(None, logits, **kwargs)
    assert torch.equal(fused_ids, ids) and torch.equal(fused_weights, weights)
    assert (fused_ids[padding] == -1).all() and (fused_weights[padding] == 0).all()


def test_triton_topk_keys_select_what_the_composition_selects(monkeypatch):
    import torch

    from arctic_platform.inference.vllm.glm5_batch_invariance import deterministic_topk

    _needs_cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    logits = (torch.randn(513, 2050, device="cuda", generator=gen) * 4).round() / 4  # many ties
    starts = torch.randint(0, 40, (513,), device="cuda", generator=gen)
    ends = starts + torch.randint(0, 2000, (513,), device="cuda", generator=gen)
    out = [torch.empty(513, 512, dtype=torch.int32, device="cuda") for _ in range(2)]
    monkeypatch.delenv("ARCTIC_GLM5_TRITON_TOPK", raising=False)
    deterministic_topk(logits, starts, ends, 512, out[0])
    monkeypatch.setenv("ARCTIC_GLM5_TRITON_TOPK", "1")
    deterministic_topk(logits, starts, ends, 512, out[1])
    assert torch.equal(out[0], out[1])
