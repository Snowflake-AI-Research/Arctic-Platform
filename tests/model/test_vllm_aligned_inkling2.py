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

from types import SimpleNamespace

import pytest
import torch

from arctic_platform.model.implementations.inkling2.configuration_inkling2 import Inkling2TextConfig
from arctic_platform.model.implementations.inkling2.weights import decode_mxfp8
from arctic_platform.model.implementations.vllm_aligned import inkling2 as ink


def _config(**overrides):
    values = dict(hidden_size=256, num_hidden_layers=6, num_attention_heads=16, num_key_value_heads=8,
                  local_layer_ids=[0, 1, 2, 3, 4], n_routed_experts=16, intermediate_size=128,
                  log_scaling_n_floor=8192, unpadded_vocab_size=1000, vocab_size=1024)  # fmt: skip
    values.update(overrides)
    return Inkling2TextConfig(**values)


def _mxfp8_weight(*shape):
    """Weights as AP's loader decodes an MXFP8 checkpoint: E4M3 values times a UE8M0 scale per 32 inputs."""
    torch.manual_seed(0)
    values = (torch.randn(*shape) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.randint(110, 130, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8)
    return decode_mxfp8(values, scales).to(torch.bfloat16)


def test_mxfp8_reencoding_is_exact():
    weight = _mxfp8_weight(3, 64, 128)
    values, scales = ink.encode_mxfp8(weight)
    assert values.dtype == torch.float8_e4m3fn and scales.dtype == torch.uint8
    assert scales.shape == (3, 64, 4)
    assert torch.equal(decode_mxfp8(values, scales).to(torch.bfloat16), weight)


def test_an_all_zero_block_reencodes_to_zero():
    weight = _mxfp8_weight(2, 64)
    weight[:, :32] = 0
    values, scales = ink.encode_mxfp8(weight)
    assert torch.equal(decode_mxfp8(values, scales).to(torch.bfloat16), weight)


def test_weights_off_the_mxfp8_grid_are_refused():
    weight = _mxfp8_weight(2, 64)
    weight[0, 0] = weight[0, 0] * 1.01 + 1e-3
    with pytest.raises(ValueError, match="not MXFP8 values"):
        ink.encode_mxfp8(weight)


def test_geometry_splits_heads_and_experts_over_the_sampler_ranks():
    g = ink.Inkling2Geometry.from_config(_config(), tensor_parallel=8)
    assert (g.heads, g.kv_heads, g.swa_heads, g.swa_kv_heads) == (2, 1, 2, 1)
    assert g.attention_shape(0) == (2, 1, 128, 1024) and g.attention_shape(5) == (2, 1, 128, 1024)
    assert g.vocab == 1000 and g.local_layers == frozenset({0, 1, 2, 3, 4})


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(num_key_value_heads=4), "num_key_value_heads=4 does not split"),
        (dict(n_routed_experts=12), "n_routed_experts=12 does not split"),
    ],
)
def test_configs_the_sampler_cannot_shard_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        ink.Inkling2Geometry.from_config(_config(**overrides), tensor_parallel=8)


def test_another_model_type_is_refused():
    config = SimpleNamespace(model_type="qwen3_moe")
    with pytest.raises(ValueError, match="covers"):
        ink.check_supported_config(config, 8)


def test_conv_metadata_keeps_packed_sequences_apart():
    spans = [ink.Span(0, 5, 5), ink.Span(5, 7, 1), ink.Span(7, 16, 3)]
    meta = ink.conv_metadata(spans, 0, 16, torch.device("cpu"))
    assert meta.seq_idx.tolist() == [0] * 5 + [1] * 2 + [2] * 9
    assert meta.query_start.tolist() == [0] * 5 + [5] * 2 + [7] * 9
    assert meta.pos.tolist() == [0, 1, 2, 3, 4, 0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    # Every row has its own slot, in its sequence's own blocks.
    assert len(set(meta.slots.tolist())) == 16 and int(meta.slots.min()) >= ink._CONV_PAGE


def test_conv_metadata_of_a_shard_window_starts_mid_sequence():
    spans = [ink.Span(0, 10, 10), ink.Span(10, 32, 4)]
    meta = ink.conv_metadata(spans, 5, 16, torch.device("cpu"))
    assert meta.seq_idx.tolist() == [0] * 5 + [1] * 6
    assert meta.query_start.tolist() == [0] * 5 + [5] * 6
    assert meta.pos.tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5]


def test_a_sequence_without_parallelism_runs_every_sampler_rank():
    g = ink.Inkling2Geometry.from_config(_config(), tensor_parallel=8)
    spans = [ink.Span(0, 12, 4)]
    seq = ink.Sequence(spans=spans, positions=torch.arange(12), tau=None, lo=0, hi=12, halo=0,
                       conv_meta=ink.conv_metadata(spans, 0, 12, torch.device("cpu")), sampler_ranks=range(8))  # fmt: skip
    assert list(seq.sampler_ranks) == list(range(8)) and (seq.lo, seq.hi, seq.halo) == (0, 12, 0)
    assert g.tensor_parallel == len(seq.sampler_ranks)


def _rank_attention(heads=2, kv_heads=1, head_dim=128, d_rel=16, hidden=256):
    q, kv, r = heads * head_dim, kv_heads * head_dim, heads * d_rel
    split = [q, r, q, heads, kv, kv]
    pad = -sum(split) % 8
    split.append(pad)
    return ink.RankAttention(qkvr=torch.zeros(sum(split), hidden, dtype=torch.bfloat16), split=split,
                             wo_ud=torch.zeros(hidden, q, dtype=torch.bfloat16), q_scale=torch.ones(1),
                             r_scale=torch.ones(1), rel_proj=torch.zeros(1), k_conv=torch.zeros(1),
                             v_conv=torch.zeros(1))  # fmt: skip


def test_lora_shards_as_vllm_merged_column_and_row_parallel_layers():
    torch.manual_seed(0)
    hidden, rank_r, tp = 256, 4, 8
    heads, kv_heads, head_dim = 2, 1, 128
    w = _rank_attention(heads, kv_heads, head_dim, hidden=hidden)
    sizes = dict(wq_du=heads * head_dim, wk_dv=kv_heads * head_dim)
    lora = {name: (torch.randn(rank_r, hidden), torch.randn(size * tp, rank_r), 2.0) for name, size in sizes.items()}
    lora["wo_ud"] = (torch.randn(rank_r, heads * head_dim * tp), torch.randn(hidden, rank_r), 2.0)
    ink._shard_lora(w, lora, 3, w.split, torch.bfloat16)
    assert w.qkvr_lora is not None and len(w.qkvr_lora) == 6
    a, b = w.qkvr_lora[0]
    assert torch.equal(a, lora["wq_du"][0].to(torch.bfloat16))
    assert torch.equal(b, (lora["wq_du"][1].to(torch.bfloat16) * 2.0)[3 * 256 : 4 * 256])
    assert not w.qkvr_lora[1][0].any() and w.qkvr_lora[1][1].shape == (heads * 16, rank_r)
    assert torch.equal(w.qkvr_lora[4][1], (lora["wk_dv"][1].to(torch.bfloat16) * 2.0)[3 * 128 : 4 * 128])
    a, b = w.wo_lora
    assert torch.equal(a, lora["wo_ud"][0].to(torch.bfloat16)[:, 3 * 256 : 4 * 256])
    assert torch.equal(b, lora["wo_ud"][1].to(torch.bfloat16) * 2.0)


def test_lora_outside_the_attention_projections_is_refused():
    w = _rank_attention()
    with pytest.raises(ValueError, match="attention LoRA"):
        ink._shard_lora(w, {"mlp_w13": (torch.zeros(4, 256), torch.zeros(8, 4), 1.0)}, 0, w.split, torch.bfloat16)


def test_the_model_check_refuses_an_expert_adapter():
    class Module(torch.nn.Module):
        def __init__(self, lora):
            super().__init__()
            self.lora_A = lora

    model = torch.nn.Module()
    model.attn = torch.nn.Module()
    model.attn.wq_du = Module({"default": object()})
    ink._check_adapters(model)
    model._vllm_aligned_adapters_checked = False
    model.experts = Module({"default": object()})
    with pytest.raises(ValueError, match="experts has an adapter"):
        ink._check_adapters(model)


def test_the_sampler_blas_setup_needs_the_one_byte_workspace(monkeypatch):
    monkeypatch.delenv("CUBLASLT_WORKSPACE_SIZE", raising=False)
    with pytest.raises(RuntimeError, match="CUBLASLT_WORKSPACE_SIZE=1"):
        with ink.sampler_blas():
            pass
