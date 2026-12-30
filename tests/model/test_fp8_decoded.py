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
"""Block-FP8 GEMMs that decode the frozen weight to BF16 on CUDA: the input gradient, and the expert forward."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from arctic_platform.model.implementations import fp8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the decoded FP8 paths run on CUDA")


def _quantized(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
    if len(shape) == 2:
        return fp8.quantize_to_fp8_blockwise(torch.randn(*shape, device="cuda") * 0.02, 128)
    pairs = [_quantized(*shape[1:]) for _ in range(shape[0])]
    return torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("shape", [(576, 6144), (1000, 300), (3, 512, 768)])
def test_decode_matches_reference_including_partial_blocks(shape):
    from arctic_platform.model.implementations.kernels.fp8_block_dequant import dequantize_fp8_blocks

    torch.manual_seed(0)
    weight, scale = _quantized(*shape)
    expected = fp8.dequantize_from_fp8_blockwise(weight, scale, dtype=torch.float32)
    # Only the final BF16 rounding differs.
    torch.testing.assert_close(dequantize_fp8_blocks(weight, scale).float(), expected, rtol=8e-3, atol=1e-6)


def test_fp8_linear_input_gradient_decodes_to_bf16():
    torch.manual_seed(0)
    weight, scale = _quantized(1536, 4096)
    x = torch.randn(700, 4096, device="cuda").bfloat16().requires_grad_(True)
    out = fp8.fp8_linear(x, weight, scale, 128)
    grad = torch.randn_like(out)
    out.backward(grad)
    expected = fp8._fp8_linear_bwd_input(grad.float(), weight, scale, 128)
    assert _rel(x.grad, expected) < 1e-2


def test_grouped_fp8_mm_input_gradient_decodes_and_zeroes_padding_rows():
    torch.manual_seed(0)
    weight, scale = _quantized(4, 512, 768)
    counts = torch.tensor([100, 0, 37, 255], device="cuda")
    routed = int(counts.sum())
    x = torch.randn(routed + 9, 768, device="cuda").bfloat16().requires_grad_(True)
    out = fp8.grouped_fp8_mm(x, weight, scale, counts, 128)
    grad = torch.randn_like(out)
    out.backward(grad)
    grads = torch.split(grad[:routed].float(), counts.tolist())
    expected = torch.cat([fp8._fp8_linear_bwd_input(g, weight[i], scale[i], 128) for i, g in enumerate(grads)])
    assert _rel(x.grad[:routed], expected) < 1e-2
    assert (x.grad[routed:] == 0).all()


def _no_deep_gemm():
    raise AssertionError("DeepGEMM takes only power-of-two FP32 scales on Blackwell")


def test_fp8_linear_forward_decodes_on_blackwell(monkeypatch):
    monkeypatch.setattr(fp8, "_disable_ue8m0_cast", lambda: False)
    monkeypatch.setattr(fp8, "_deep_gemm", _no_deep_gemm)
    torch.manual_seed(0)
    weight, scale = _quantized(1536, 4096)
    x = torch.randn(700, 4096, device="cuda").bfloat16()
    out = fp8.fp8_linear(x, weight, scale, 128)
    expected = x.float() @ fp8.dequantize_from_fp8_blockwise(weight, scale, dtype=torch.float32).T
    assert out.dtype == torch.bfloat16
    assert _rel(out, expected) < 1e-2


def test_grouped_fp8_mm_forward_decodes_on_blackwell(monkeypatch):
    monkeypatch.setattr(fp8, "_disable_ue8m0_cast", lambda: False)
    monkeypatch.setattr(fp8, "_deep_gemm", _no_deep_gemm)
    torch.manual_seed(0)
    weight, scale = _quantized(4, 512, 768)
    counts = torch.tensor([100, 0, 37, 255], device="cuda")
    routed = int(counts.sum())
    x = torch.randn(routed + 9, 768, device="cuda").bfloat16()
    out = fp8.grouped_fp8_mm(x, weight, scale, counts, 128)
    decoded = fp8.dequantize_from_fp8_blockwise(weight, scale, dtype=torch.float32)
    tokens = torch.split(x[:routed].float(), counts.tolist())
    expected = torch.cat([t @ decoded[i].T for i, t in enumerate(tokens)])
    assert _rel(out[:routed], expected) < 1e-2
    assert (out[routed:] == 0).all()


def test_decoded_fp8_linear_keeps_its_weight_when_another_stream_decodes_before_its_gemm(monkeypatch):
    monkeypatch.setattr(fp8, "_disable_ue8m0_cast", lambda: False)
    monkeypatch.setattr(fp8, "_deep_gemm", _no_deep_gemm)
    ones, ones_scale = fp8.quantize_to_fp8_blockwise(torch.ones(256, 128, device="cuda"), 128)
    twos, twos_scale = fp8.quantize_to_fp8_blockwise(torch.full((256, 128), 2.0, device="cuda"), 128)
    decode = fp8._decode_fp8_to_bf16
    side = torch.cuda.Stream()

    def decode_then_interleave(weight, scale, block_size):
        decoded = decode(weight, scale, block_size)
        if weight.data_ptr() == ones.data_ptr():
            # The side stream's decode runs after this one and before the GEMM that reads it.
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                decode(twos, twos_scale, block_size)
            main.wait_stream(side)
        return decoded

    monkeypatch.setattr(fp8, "_decode_fp8_to_bf16", decode_then_interleave)
    out = fp8.fp8_linear(torch.ones(64, 128, device="cuda").bfloat16(), ones, ones_scale, 128)
    torch.testing.assert_close(out, torch.full_like(out, 128.0))


def _in_threads(*targets) -> None:
    errors = []

    def run(target):
        try:
            target()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the test's thread
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(t,)) for t in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch.cuda.synchronize()
    if errors:
        raise errors[0]


def test_decoded_fp8_linear_keeps_its_weight_when_another_thread_decodes_before_its_gemm(monkeypatch):
    monkeypatch.setattr(fp8, "_disable_ue8m0_cast", lambda: False)
    monkeypatch.setattr(fp8, "_deep_gemm", _no_deep_gemm)
    x = torch.ones(64, 128, device="cuda").bfloat16()
    weights = {v: fp8.quantize_to_fp8_blockwise(torch.full((256, 128), v, device="cuda"), 128) for v in (1.0, 2.0)}
    decoded = {v: threading.Event() for v in weights}
    decode = fp8._decode_fp8_to_bf16

    def decode_then_wait(weight, scale, block_size):
        mine = next(v for v, (w, _) in weights.items() if w.data_ptr() == weight.data_ptr())
        out = decode(weight, scale, block_size)
        decoded[mine].set()
        # Both threads use the default stream. Unless decodes are serialized through their GEMMs, the other
        # thread's decode is enqueued here, after this decode and before this GEMM.
        decoded[3.0 - mine].wait(timeout=2.0)
        return out

    # Both threads use the default stream's workspace; create it first, or each thread may grow its own.
    fp8.fp8_linear(x, *weights[1.0], 128)
    monkeypatch.setattr(fp8, "_decode_fp8_to_bf16", decode_then_wait)
    outs = {}

    def forward(v):
        outs[v] = fp8.fp8_linear(x, *weights[v], 128)

    _in_threads(lambda: forward(1.0), lambda: forward(2.0))
    torch.testing.assert_close(outs[1.0], torch.full_like(outs[1.0], 128.0))
    torch.testing.assert_close(outs[2.0], torch.full_like(outs[2.0], 256.0))


def test_host_threads_on_one_stream_each_multiply_by_their_own_weight(monkeypatch):
    monkeypatch.setattr(fp8, "_disable_ue8m0_cast", lambda: False)
    monkeypatch.setattr(fp8, "_deep_gemm", _no_deep_gemm)
    x = torch.ones(64, 128, device="cuda").bfloat16()
    weights = {v: fp8.quantize_to_fp8_blockwise(torch.full((256, 128), v, device="cuda"), 128) for v in (1.0, 2.0)}
    fp8.fp8_linear(x, *weights[1.0], 128)
    outs = {v: [] for v in weights}
    start = threading.Barrier(len(weights))

    def forwards(v):
        start.wait()
        for _ in range(200):
            outs[v].append(fp8.fp8_linear(x, *weights[v], 128))

    _in_threads(lambda: forwards(1.0), lambda: forwards(2.0))
    wrong = {v: sum(not torch.equal(o, torch.full_like(o, 128.0 * v)) for o in outs[v]) for v in outs}
    assert wrong == {1.0: 0, 2.0: 0}


def test_every_decoded_gemm_holds_the_decode_lock_until_it_is_enqueued(monkeypatch):
    from arctic_platform.model.implementations.kernels.scored_swiglu_down import scored_swiglu_down

    monkeypatch.setattr(fp8, "_disable_ue8m0_cast", lambda: False)
    monkeypatch.setattr(fp8, "_deep_gemm", _no_deep_gemm)
    decode = fp8._decode_fp8_to_bf16
    held = []

    def decode_under_lock(weight, scale, block_size):
        held.append(fp8._DECODE_LOCK.locked())
        return decode(weight, scale, block_size)

    monkeypatch.setattr(fp8, "_decode_fp8_to_bf16", decode_under_lock)
    torch.manual_seed(0)
    dense, dense_scale = _quantized(512, 768)
    experts, experts_scale = _quantized(4, 512, 768)
    down, down_scale = _quantized(4, 768, 256)
    counts = torch.tensor([100, 0, 37, 255], device="cuda")
    offsets = torch.cumsum(counts, 0, dtype=torch.int32)
    rows = int(counts.sum())

    x = torch.randn(rows, 768, device="cuda").bfloat16().requires_grad_(True)
    fp8.fp8_linear(x, dense, dense_scale, 128).sum().backward()
    fp8.grouped_fp8_mm(x, experts, experts_scale, counts, 128).sum().backward()
    gate_up = torch.randn(rows, 512, device="cuda").bfloat16().requires_grad_(True)
    scores = torch.rand(rows, device="cuda").requires_grad_(True)
    scored_swiglu_down(gate_up, scores, down, down_scale, offsets, rows, 128).sum().backward()
    # The DeepGEMM grouped path's backward decodes too; its forward needs Hopper.
    ctx = SimpleNamespace(counts=counts.tolist(), block_size=128, x_shape=(rows, 768))
    grad = torch.randn(rows, 512, device="cuda").bfloat16()
    fp8._GroupedBlockFp8MmFn._backward_decoded(ctx, grad, experts, experts_scale, counts)

    # Forward and backward of the dense, grouped and scored down GEMMs, then the DeepGEMM path's backward.
    assert held == [True] * 7


@pytest.mark.parametrize("forced_decode", [True, False], ids=["decoded", "deep_gemm"])
def test_grouped_fp8_mm_refuses_counts_past_the_rows(monkeypatch, forced_decode):
    if forced_decode:
        monkeypatch.setattr(fp8, "_disable_ue8m0_cast", lambda: False)
        monkeypatch.setattr(fp8, "_deep_gemm", _no_deep_gemm)
    elif not fp8._disable_ue8m0_cast() or fp8._deep_gemm() is None:
        pytest.skip("the grouped DeepGEMM path runs on Hopper with DeepGEMM installed")
    weight, scale = _quantized(4, 512, 768)
    counts = torch.tensor([100, 0, 37, 255], device="cuda")
    x = torch.randn(int(counts.sum()) - 1, 768, device="cuda").bfloat16()
    with pytest.raises(ValueError, match="1 past its end"):
        fp8.grouped_fp8_mm(x, weight, scale, counts, 128)


def test_grouped_fp8_decoded_mm_refuses_rows_past_the_operand():
    weight, scale = _quantized(4, 512, 768)
    offsets = torch.cumsum(torch.tensor([100, 0, 37, 255], device="cuda"), 0, dtype=torch.int32)
    x = torch.randn(391, 768, device="cuda").bfloat16()
    with pytest.raises(ValueError, match="1 past its end"):
        fp8.grouped_fp8_decoded_mm(x, weight, scale, offsets, 392, 128)


def test_grouped_fp8_decoded_mm_matches_decoded_weights_and_zeroes_padding_rows():
    torch.manual_seed(0)
    weight, scale = _quantized(4, 512, 768)
    counts = torch.tensor([100, 0, 37, 255], device="cuda")
    offsets = torch.cumsum(counts, 0, dtype=torch.int32)
    routed = int(counts.sum())
    x = torch.randn(routed + 9, 768, device="cuda").bfloat16().requires_grad_(True)
    out = fp8.grouped_fp8_decoded_mm(x, weight, scale, offsets, routed, 128)
    grad = torch.randn_like(out)
    out.backward(grad)

    decoded = fp8.dequantize_from_fp8_blockwise(weight, scale, dtype=torch.float32)
    tokens = torch.split(x[:routed].float(), counts.tolist())
    grads = torch.split(grad[:routed].float(), counts.tolist())
    expected = torch.cat([t @ decoded[i].T for i, t in enumerate(tokens)])
    expected_dx = torch.cat([g @ decoded[i] for i, g in enumerate(grads)])
    assert type(out.grad_fn).__name__ == "_GroupedDecodedFp8MmFnBackward"
    assert _rel(out[:routed], expected) < 1e-2
    assert _rel(x.grad[:routed], expected_dx) < 1e-2
    assert (out[routed:] == 0).all() and (x.grad[routed:] == 0).all()


def test_grouped_fp8_decoded_mm_stacks_side_by_side():
    torch.manual_seed(0)
    w1, s1 = _quantized(4, 256, 768)
    w3, s3 = _quantized(4, 384, 768)
    counts = torch.tensor([100, 0, 37, 255], device="cuda")
    offsets = torch.cumsum(counts, 0, dtype=torch.int32)
    routed = int(counts.sum())
    x = torch.randn(routed + 9, 768, device="cuda").bfloat16().requires_grad_(True)
    out = fp8.grouped_fp8_decoded_mm(x, (w1, w3), (s1, s3), offsets, routed, 128)
    grad = torch.randn_like(out)
    out.backward(grad)
    stacked_dx = x.grad.clone()

    x.grad = None
    gate = fp8.grouped_fp8_decoded_mm(x, w1, s1, offsets, routed, 128)
    up = fp8.grouped_fp8_decoded_mm(x, w3, s3, offsets, routed, 128)
    (gate * grad[:, :256]).sum().add((up * grad[:, 256:]).sum()).backward()

    assert out.shape == (routed + 9, 640)
    assert _rel(out[:routed], torch.cat([gate, up], 1)[:routed]) < 1e-3
    assert _rel(stacked_dx[:routed], x.grad[:routed]) < 1e-2
    assert (out[routed:] == 0).all() and (stacked_dx[routed:] == 0).all()


@pytest.mark.parametrize("rows, cols", [(1001, 384), (4096, 2048)])
def test_mn_major_activation_quant_matches_the_per_group_kernel_and_layout(rows, cols):
    deep_gemm = fp8._deep_gemm()
    if deep_gemm is None:
        pytest.skip("DeepGEMM is unavailable")
    from arctic_platform.model.implementations.kernels.fp8_quant import per_token_group_quant_fp8
    from arctic_platform.model.implementations.kernels.fp8_quant import per_token_group_quant_fp8_mn_major

    torch.manual_seed(0)
    x = (torch.randn(rows, cols, device="cuda") * 3).bfloat16()
    x[5] = 0  # all-zero groups take the eps floor
    q_ref, s_ref = per_token_group_quant_fp8(x, 128, use_ue8m0=False)
    s_ref = deep_gemm.get_mn_major_tma_aligned_tensor(s_ref)
    q, s = per_token_group_quant_fp8_mn_major(x, 128)

    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s, s_ref) and s.stride() == s_ref.stride()


def test_decodes_reuse_one_workspace_per_stream():
    torch.manual_seed(0)
    small, small_scale = _quantized(2, 256, 384)
    large, large_scale = _quantized(2, 512, 768)
    first = fp8._decode_fp8_to_bf16(large, large_scale, 128)
    expected = fp8.dequantize_from_fp8_blockwise(small, small_scale, dtype=torch.float32)
    second = fp8._decode_fp8_to_bf16(small, small_scale, 128)

    # The smaller decode lands in the buffer the larger one grew; each result is right when it is used.
    assert second.data_ptr() == first.data_ptr()
    torch.testing.assert_close(second.float(), expected, rtol=8e-3, atol=1e-6)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        other = fp8._decode_fp8_to_bf16(small, small_scale, 128)
    torch.cuda.current_stream().wait_stream(side)
    assert other.data_ptr() != first.data_ptr()
    torch.testing.assert_close(other.float(), expected, rtol=8e-3, atol=1e-6)
