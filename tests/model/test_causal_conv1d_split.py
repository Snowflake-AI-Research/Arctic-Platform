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

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from arctic_platform.model.implementations.gpu import causal_conv1d_split as split
from arctic_platform.model.implementations.gpu.sp import gated_delta_net
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

# Convolution channels of Qwen3.5-4B's GatedDeltaNet (2 * 16 key heads * 128 + 32 value heads * 128).
QWEN35_4B_CONV_DIM = 8192
WIDTH = 4


def reference_causal_conv1d(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    final_states_out=None,
    activation=None,
):
    """causal_conv1d_fn in plain torch: ``x`` is ``[B, D, T]``, ``weight`` is ``[D, W]``."""
    batch, channels, length = x.shape
    width = weight.shape[-1]
    history = x.new_zeros(batch, channels, width - 1) if initial_states is None else initial_states
    padded = torch.cat([history, x], dim=-1)
    windows = padded.unfold(-1, width, 1)
    if seq_idx is not None:
        positions = torch.arange(length, device=x.device)
        source = positions[:, None] - (width - 1) + torch.arange(width, device=x.device)[None, :]
        same = seq_idx[:, source.clamp(min=0)] == seq_idx[:, :, None]
        windows = windows * (same & (source >= 0)).to(x.dtype)[:, None]
    out = (windows * weight[None, :, None, :]).sum(-1)
    if bias is not None:
        out = out + bias[None, :, None]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    if not return_final_states:
        return out
    final_states = padded[..., -(width - 1) :]
    if final_states_out is not None:
        final_states_out.copy_(final_states)
        final_states = final_states_out
    return out, final_states


class RecordingKernel:
    """Calls ``kernel`` and records the largest input and dense-output offset of each call."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.offsets: list[int] = []

    def __call__(self, x, *args, **kwargs):
        self.offsets.append(split.max_element_offset(x))
        return self.kernel(x, *args, **kwargs)


def channel_last(batch, channels, length, *, dtype=torch.float64, device="cpu"):
    return torch.randn(batch, length, channels, dtype=dtype, device=device).transpose(1, 2)


def run_with_grads(kernel, x, weight, bias, *, grad_out, **kwargs):
    leaves = [x, weight] + ([] if bias is None else [bias])
    for leaf in leaves:
        leaf.grad = None
    out = kernel(x, weight, bias, **kwargs)
    out.backward(grad_out)
    return out.detach().clone(), [leaf.grad.clone() for leaf in leaves]


def leaf(tensor):
    return tensor.detach().clone().requires_grad_()


def gamma(terms, dtype):
    """Higham's ``gamma(n) = n * u / (1 - n * u)``: the relative error bound of a sum of ``n`` rounded products."""
    unit = torch.finfo(dtype).eps / 2
    return terms * unit / (1 - terms * unit)


def absolute_terms(x, weight, bias, grad_out, *, seq_idx=None, initial_states=None):
    """Sums of the absolute terms behind each input, weight and bias gradient element of a silu convolution, in float64.

    Two summation orders of the same ``n`` products differ by at most ``2 * gamma(n)`` times these sums; the kernel adds
    the per-chunk weight and bias partials with ``atomicAdd``, so its own order is not fixed.
    """
    x64 = x.detach().double()
    weight64 = weight.detach().double()
    bias64 = None if bias is None else bias.detach().double()
    initial64 = None if initial_states is None else initial_states.detach().double()
    pre = reference_causal_conv1d(x64, weight64, bias64, seq_idx=seq_idx, initial_states=initial64)
    sigmoid = torch.sigmoid(pre)
    grad = (grad_out.double() * sigmoid * (1 + pre * (1 - sigmoid))).abs()
    x_abs = leaf(x64.abs())
    weight_abs = leaf(weight64.abs())
    initial_abs = None if initial64 is None else initial64.abs()
    reference_causal_conv1d(x_abs, weight_abs, None, seq_idx=seq_idx, initial_states=initial_abs).backward(grad)
    return x_abs.grad, weight_abs.grad, grad.sum(dim=(0, 2))


def assert_within(actual, expected, bound):
    excess = (actual.double() - expected.double()).abs() - bound
    worst = excess.max().item()
    assert worst <= 0, f"{int((excess > 0).sum())} elements exceed the rounding bound, by up to {worst:.3e}"


def test_call_below_the_limit_is_forwarded_unchanged():
    calls = []

    def kernel(*args, **kwargs):
        calls.append((args, kwargs))
        return "kernel result"

    wrapped = split.split_causal_conv1d_on_index_overflow(kernel)
    x = channel_last(1, 8, 16)
    weight = torch.randn(8, WIDTH, dtype=torch.float64)
    extra = object()

    assert wrapped(x, weight, None, activation="silu", seq_idx=None, model_kwarg=extra) == "kernel result"
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is x and args[1] is weight and args[2] is None
    assert kwargs == {"activation": "silu", "seq_idx": None, "model_kwarg": extra}


@pytest.mark.parametrize("length", [524_288, 524_289, 557_056, 819_200])
def test_qwen35_4b_channel_last_plan_keeps_every_offset_below_2_32(length):
    x = torch.empty(1, length, QWEN35_4B_CONV_DIM, dtype=torch.bfloat16, device="meta").transpose(1, 2)
    pieces = split.plan_convolution_pieces(x, WIDTH)

    if length <= 2**32 // QWEN35_4B_CONV_DIM:
        assert pieces == []
        return
    assert len(pieces) >= 2
    assert pieces[0].start == 0 and pieces[-1].stop == length
    for previous, piece in zip(pieces, pieces[1:]):
        assert piece.start == previous.stop
    for piece in pieces:
        assert piece.input_start == max(piece.start - (WIDTH - 1), 0)
        view = x[piece.batch : piece.batch + 1, :, piece.input_start : piece.stop]
        assert split.max_element_offset(view) < split.CAUSAL_CONV1D_INDEX_LIMIT


def test_qwen35_4b_wall_length_runs_unsplit():
    x = torch.empty(1, 524_288, QWEN35_4B_CONV_DIM, dtype=torch.bfloat16, device="meta").transpose(1, 2)
    assert split.max_element_offset(x) == 2**32 - 1
    assert split.plan_convolution_pieces(x, WIDTH) == []


def test_channel_last_split_with_seq_idx_matches_unsplit():
    torch.manual_seed(0)
    channels, length = 6, 50
    x = leaf(channel_last(1, channels, length))
    weight = leaf(torch.randn(channels, WIDTH, dtype=torch.float64))
    bias = leaf(torch.randn(channels, dtype=torch.float64))
    seq_idx = torch.repeat_interleave(torch.arange(4), torch.tensor([9, 12, 3, 26]))[None].int()
    grad_out = channel_last(1, channels, length)
    limit = 13 * channels
    recording = RecordingKernel(reference_causal_conv1d)
    wrapped = split.split_causal_conv1d_on_index_overflow(recording, offset_limit=limit)

    expected, expected_grads = run_with_grads(
        reference_causal_conv1d, x, weight, bias, grad_out=grad_out, seq_idx=seq_idx, activation="silu"
    )
    actual, actual_grads = run_with_grads(
        wrapped, x, weight, bias, grad_out=grad_out, seq_idx=seq_idx, activation="silu"
    )

    assert len(split.plan_convolution_pieces(x, WIDTH, limit)) >= 4
    assert recording.offsets and max(recording.offsets) < limit
    torch_assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch_assert_close(actual_grad, expected_grad)


def test_initial_and_final_states_split_matches_unsplit():
    torch.manual_seed(1)
    channels, length = 5, 40
    x = leaf(channel_last(1, channels, length))
    weight = leaf(torch.randn(channels, WIDTH, dtype=torch.float64))
    initial = leaf(torch.randn(1, WIDTH - 1, channels, dtype=torch.float64).transpose(1, 2))
    grad_out = channel_last(1, channels, length)
    grad_final = torch.randn(1, channels, WIDTH - 1, dtype=torch.float64)
    limit = 11 * channels
    wrapped = split.split_causal_conv1d_on_index_overflow(reference_causal_conv1d, offset_limit=limit)

    results = []
    for kernel in (reference_causal_conv1d, wrapped):
        for tensor in (x, weight, initial):
            tensor.grad = None
        final_out = torch.empty(1, WIDTH - 1, channels, dtype=torch.float64).transpose(1, 2)
        out, final = kernel(
            x, weight, None, initial_states=initial, return_final_states=True, final_states_out=final_out
        )
        assert final is final_out
        torch.autograd.backward([out, final], [grad_out, grad_final])
        results.append([out.detach().clone(), final.detach().clone(), x.grad, weight.grad, initial.grad])

    assert len(split.plan_convolution_pieces(x, WIDTH, limit)) >= 3
    for actual, expected in zip(results[1], results[0]):
        torch_assert_close(actual, expected)


def test_channel_first_split_matches_unsplit():
    torch.manual_seed(2)
    channels, length = 12, 30
    x = leaf(torch.randn(1, channels, length, dtype=torch.float64))
    weight = leaf(torch.randn(channels, WIDTH, dtype=torch.float64))
    bias = leaf(torch.randn(channels, dtype=torch.float64))
    grad_out = torch.randn(1, channels, length, dtype=torch.float64)
    limit = 5 * length
    recording = RecordingKernel(reference_causal_conv1d)
    wrapped = split.split_causal_conv1d_on_index_overflow(recording, offset_limit=limit)

    expected, expected_grads = run_with_grads(reference_causal_conv1d, x, weight, bias, grad_out=grad_out)
    actual, actual_grads = run_with_grads(wrapped, x, weight, bias, grad_out=grad_out)

    pieces = split.plan_convolution_pieces(x, WIDTH, limit)
    assert len(pieces) == 3 and all(piece.input_start == 0 and piece.stop == length for piece in pieces)
    assert max(recording.offsets) < limit
    torch_assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch_assert_close(actual_grad, expected_grad)


def test_batch_rows_are_split_when_only_the_batch_overflows():
    torch.manual_seed(3)
    channels, length = 4, 20
    x = leaf(channel_last(3, channels, length))
    weight = leaf(torch.randn(channels, WIDTH, dtype=torch.float64))
    grad_out = channel_last(3, channels, length)
    limit = channels * length
    wrapped = split.split_causal_conv1d_on_index_overflow(reference_causal_conv1d, offset_limit=limit)

    expected, expected_grads = run_with_grads(reference_causal_conv1d, x, weight, None, grad_out=grad_out)
    actual, actual_grads = run_with_grads(wrapped, x, weight, None, grad_out=grad_out)

    pieces = split.plan_convolution_pieces(x, WIDTH, limit)
    assert [(piece.batch, piece.start, piece.stop) for piece in pieces] == [(row, 0, length) for row in range(3)]
    torch_assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch_assert_close(actual_grad, expected_grad)


def test_limit_too_small_for_the_look_back_raises():
    x = channel_last(1, 4, 20)
    with pytest.raises(ValueError, match="look-back"):
        split.plan_convolution_pieces(x, WIDTH, offset_limit=4 * 5)


def test_wrapper_keeps_wrapped_kernel_and_transformers_applicable_params():
    from arctic_platform.model.patches.packed_seq_tiled_remat import _hf_kernel_applicable_params

    def make_hub_wrapper(impl):
        applicable_params = {"x", "weight", "bias", "activation", "seq_idx"}

        def hub(*args, **kwargs):
            return impl(*args, **{key: value for key, value in kwargs.items() if key in applicable_params})

        hub.__wrapped__ = impl
        return hub

    hub = make_hub_wrapper(reference_causal_conv1d)
    wrapped = split.split_causal_conv1d_on_index_overflow(hub)

    assert wrapped.__wrapped__ is hub
    assert _hf_kernel_applicable_params(wrapped) == {"x", "weight", "bias", "activation", "seq_idx"}
    assert split.causal_conv1d_offset_limit(wrapped) == split.CAUSAL_CONV1D_INDEX_LIMIT
    assert split.split_causal_conv1d_on_index_overflow(wrapped) is wrapped
    assert split.causal_conv1d_offset_limit(hub) is None


def _fake_gated_delta_net(monkeypatch, name, *, delta_rule=True):
    implementation = types.ModuleType(name)

    def causal_conv1d_fn(*args, **kwargs):
        return args, kwargs

    implementation.causal_conv1d_fn = causal_conv1d_fn
    if delta_rule:
        implementation.torch_chunk_gated_delta_rule = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, name, implementation)

    class FakeGatedDeltaNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_kernel_size = WIDTH

    FakeGatedDeltaNet.__module__ = name
    return implementation, FakeGatedDeltaNet


def test_install_wraps_module_global_and_instance_kernels_once(monkeypatch):
    implementation, gated_delta_net_cls = _fake_gated_delta_net(monkeypatch, "fake_split_gdn_impl")
    _, mamba_cls = _fake_gated_delta_net(monkeypatch, "fake_split_mamba_impl", delta_rule=False)
    package_global = implementation.causal_conv1d_fn
    model = nn.Sequential(gated_delta_net_cls(), gated_delta_net_cls(), mamba_cls())
    instance_kernel = lambda *args, **kwargs: None  # noqa: E731
    model[1]._causal_conv1d_fn = instance_kernel
    mamba_global = sys.modules["fake_split_mamba_impl"].causal_conv1d_fn

    assert split.install_causal_conv1d_index_split(model) == 2
    assert implementation.causal_conv1d_fn.__wrapped__ is package_global
    assert model[1]._causal_conv1d_fn.__wrapped__ is instance_kernel
    assert sys.modules["fake_split_mamba_impl"].causal_conv1d_fn is mamba_global
    assert split.install_causal_conv1d_index_split(model) == 0


def test_resolver_rewraps_the_package_kernel_of_a_split_dispatch(monkeypatch):
    implementation, gated_delta_net_cls = _fake_gated_delta_net(monkeypatch, "fake_split_resolver_impl")

    def hub(*args, **kwargs):
        return args, kwargs

    hub.__wrapped__ = implementation.causal_conv1d_fn
    implementation.causal_conv1d_fn = split.split_causal_conv1d_on_index_overflow(hub, offset_limit=1024)
    package = types.ModuleType("causal_conv1d")

    def package_kernel(*args, **kwargs):
        return args, kwargs

    package.causal_conv1d_fn = package_kernel
    monkeypatch.setitem(sys.modules, "causal_conv1d", package)

    kernel = gated_delta_net._resolve_gated_delta_net_kernel(gated_delta_net_cls(), "causal_conv1d_fn")

    assert kernel.__wrapped__ is package_kernel
    assert split.causal_conv1d_offset_limit(kernel) == 1024


def test_huggingface_loader_installs_the_split(monkeypatch):
    from arctic_platform.model import ModelSpec
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders.huggingface import load_huggingface

    implementation, gated_delta_net_cls = _fake_gated_delta_net(monkeypatch, "fake_split_loader_impl")
    package_global = implementation.causal_conv1d_fn
    model = nn.Sequential(gated_delta_net_cls())
    model.config = types.SimpleNamespace(model_type="fake_split_loader")
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *args, **kwargs: model)
    spec = ModelSpec(model_path_or_name="tiny", loader="huggingface", loader_options={"fp32_parity": False})

    load_huggingface(LoaderContext(spec=spec))

    assert implementation.causal_conv1d_fn.__wrapped__ is package_global
    assert split.causal_conv1d_offset_limit(implementation.causal_conv1d_fn) == split.CAUSAL_CONV1D_INDEX_LIMIT


def test_stock_qwen35_gated_delta_net_keeps_its_packed_boundary_kernels(monkeypatch):
    modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    pytest.importorskip("causal_conv1d")
    pytest.importorskip("fla")
    from arctic_platform.model.patches.packed_seq_tiled_remat import _gdn_boundary_reset_gaps

    monkeypatch.setattr(modeling, "causal_conv1d_fn", modeling.causal_conv1d_fn)
    config = modeling.Qwen3_5TextConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        vocab_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=WIDTH,
    )
    model = modeling.Qwen3_5ForCausalLM(config)

    split.install_causal_conv1d_index_split(model)
    assert split.causal_conv1d_offset_limit(modeling.causal_conv1d_fn) == split.CAUSAL_CONV1D_INDEX_LIMIT
    assert _gdn_boundary_reset_gaps(modeling.Qwen3_5GatedDeltaNet) == []
    gated_delta_net.validate_packed_gated_delta_net_kernels(model)


def _package_kernel():
    return pytest.importorskip("causal_conv1d").causal_conv1d_fn


@require_torch_gpu
@pytest.mark.parametrize("layout", ["channel_last", "channel_first"])
def test_gpu_split_matches_package_kernel_fp32(layout):
    kernel = _package_kernel()
    torch.manual_seed(4)
    channels, length = 256, 5000
    if layout == "channel_last":
        x = leaf(channel_last(1, channels, length, dtype=torch.float32, device="cuda"))
        seq_idx = torch.repeat_interleave(
            torch.arange(3, device="cuda"), torch.tensor([1700, 1800, 1500], device="cuda")
        )[None].int()
        limit = 1500 * channels
    else:
        x = leaf(torch.randn(1, channels, length, dtype=torch.float32, device="cuda"))
        seq_idx = None
        limit = 70 * length
    weight = leaf(torch.randn(channels, WIDTH, dtype=torch.float32, device="cuda"))
    bias = leaf(torch.randn(channels, dtype=torch.float32, device="cuda"))
    grad_out = torch.randn_like(x)
    recording = RecordingKernel(kernel)
    wrapped = split.split_causal_conv1d_on_index_overflow(recording, offset_limit=limit)

    expected, expected_grads = run_with_grads(
        kernel, x, weight, bias, grad_out=grad_out, seq_idx=seq_idx, activation="silu"
    )
    actual, actual_grads = run_with_grads(
        wrapped, x, weight, bias, grad_out=grad_out, seq_idx=seq_idx, activation="silu"
    )

    assert len(split.plan_convolution_pieces(x, WIDTH, limit)) >= 3
    assert max(recording.offsets) < limit
    torch_assert_close(actual, expected)
    torch_assert_close(actual_grads[0], expected_grads[0])
    _, weight_terms, bias_terms = absolute_terms(x, weight, bias, grad_out, seq_idx=seq_idx)
    assert_within(actual_grads[1], expected_grads[1], 2 * gamma(length, torch.float32) * weight_terms)
    assert_within(actual_grads[2], expected_grads[2], 2 * gamma(length, torch.float32) * bias_terms)


@require_torch_gpu
def test_gpu_split_initial_and_final_states_match_package_kernel():
    kernel = _package_kernel()
    torch.manual_seed(5)
    channels, length = 128, 3000
    x = leaf(channel_last(1, channels, length, dtype=torch.float32, device="cuda"))
    weight = leaf(torch.randn(channels, WIDTH, dtype=torch.float32, device="cuda"))
    initial = leaf(torch.randn(1, WIDTH - 1, channels, dtype=torch.float32, device="cuda").transpose(1, 2))
    grad_out = torch.randn_like(x)
    grad_final = torch.randn(1, WIDTH - 1, channels, dtype=torch.float32, device="cuda").transpose(1, 2)
    limit = 1000 * channels
    wrapped = split.split_causal_conv1d_on_index_overflow(kernel, offset_limit=limit)

    results = []
    for fn in (kernel, wrapped):
        for tensor in (x, weight, initial):
            tensor.grad = None
        out, final = fn(x, weight, None, initial_states=initial, return_final_states=True, activation="silu")
        torch.autograd.backward([out, final], [grad_out, grad_final])
        results.append([out.detach().clone(), final.detach().clone(), x.grad, weight.grad, initial.grad])

    assert len(split.plan_convolution_pieces(x, WIDTH, limit)) >= 3
    for index in (0, 1, 2, 4):
        torch_assert_close(results[1][index], results[0][index])
    weight_terms = absolute_terms(x, weight, None, grad_out, initial_states=initial)[1]
    assert_within(results[1][3], results[0][3], 2 * gamma(length, torch.float32) * weight_terms)


@require_torch_gpu
def test_gpu_split_matches_package_kernel_bf16_at_qwen35_4b_width():
    kernel = _package_kernel()
    torch.manual_seed(6)
    length = 12_000
    x = leaf(channel_last(1, QWEN35_4B_CONV_DIM, length, dtype=torch.bfloat16, device="cuda"))
    weight = leaf(torch.randn(QWEN35_4B_CONV_DIM, WIDTH, dtype=torch.bfloat16, device="cuda"))
    bias = leaf(torch.randn(QWEN35_4B_CONV_DIM, dtype=torch.bfloat16, device="cuda"))
    grad_out = torch.randn_like(x)
    limit = 2**25
    wrapped = split.split_causal_conv1d_on_index_overflow(kernel, offset_limit=limit)

    expected, expected_grads = run_with_grads(kernel, x, weight, bias, grad_out=grad_out, activation="silu")
    actual, actual_grads = run_with_grads(wrapped, x, weight, bias, grad_out=grad_out, activation="silu")

    pieces = split.plan_convolution_pieces(x, WIDTH, limit)
    assert len(pieces) == 3
    # Each output row is computed from the same window in both runs.
    torch_assert_equal(actual, expected)
    # Input-gradient rows outside the look-back rows come from one piece only.
    look_back = torch.zeros(length, dtype=torch.bool, device="cuda")
    for piece in pieces:
        look_back[piece.input_start : piece.start] = True
    torch_assert_equal(actual_grads[0][..., ~look_back], expected_grads[0][..., ~look_back])
    # A look-back row rounds each piece's fp32 sum and their sum to bf16, against one rounding in the kernel.
    x_terms = absolute_terms(x, weight, bias, grad_out)[0][..., look_back]
    bound = (4 * torch.finfo(torch.bfloat16).eps / 2 + 2 * gamma(WIDTH + 1, torch.float32)) * x_terms
    assert_within(actual_grads[0][..., look_back], expected_grads[0][..., look_back], bound)


@require_torch_gpu
def test_gpu_default_limit_writes_rows_past_2_19_at_qwen35_4b_width():
    kernel = _package_kernel()
    length, first_wrapped_row = 557_056, 2**19
    element_bytes = torch.finfo(torch.bfloat16).bits // 8
    # x, out, grad_out and grad_x at full size, plus about two pieces of transients.
    needed = 6 * length * QWEN35_4B_CONV_DIM * element_bytes
    if torch.cuda.mem_get_info()[0] < needed:
        pytest.skip(f"needs {needed / 2**30:.1f} GiB of free GPU memory")
    torch.manual_seed(7)
    x = leaf(channel_last(1, QWEN35_4B_CONV_DIM, length, dtype=torch.bfloat16, device="cuda"))
    weight = leaf(torch.randn(QWEN35_4B_CONV_DIM, WIDTH, dtype=torch.bfloat16, device="cuda"))
    grad_out = torch.randn_like(x)
    wrapped = split.split_causal_conv1d_on_index_overflow(kernel)

    out = wrapped(x, weight, None, activation="silu")
    out.backward(grad_out)

    # The tail from row 2**19 - (W - 1) on stays below 2**32 offsets, so the package kernel computes it correctly.
    tail_start = first_wrapped_row - (WIDTH - 1)
    x_tail = leaf(x.detach()[:, :, tail_start:])
    out_tail = kernel(x_tail, weight.detach(), None, activation="silu")
    out_tail.backward(grad_out[:, :, tail_start:])
    torch_assert_close(out.detach()[:, :, first_wrapped_row:], out_tail.detach()[:, :, WIDTH - 1 :])
    torch_assert_close(x.grad[:, :, first_wrapped_row:], x_tail.grad[:, :, WIDTH - 1 :])
    assert torch.isfinite(weight.grad).all()
