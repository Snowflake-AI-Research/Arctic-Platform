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
"""Split causal-conv1d calls whose element offsets overflow the kernel's 32-bit index.

causal-conv1d 1.6.2 indexes every tensor with ``index_t = uint32_t`` (``csrc/causal_conv1d.h``). A channel-last input
``[B, D, T]`` addresses row ``t`` at offset ``t * D``; with the 8192 convolution channels of Qwen3.5-4B that offset
reaches ``2**32`` at row ``2**19`` and wraps. From that row on the output and the input gradient are never written and
the weight gradient is wrong, and the kernel raises nothing. A channel-first input wraps the same way once
``channel * T`` reaches ``2**32``.

:func:`split_causal_conv1d_on_index_overflow` wraps a causal-conv1d entry point. A call whose largest element offset
stays below the limit runs the wrapped function exactly as called. A larger call runs it once per piece, one batch row
at a time: along the sequence for a channel-last input, each piece carrying the ``width - 1`` rows before it so the
convolution window and ``seq_idx`` see the same history, and along the channels for a channel-first input. The backward
recomputes each piece and differentiates it, so the look-back rows add the input gradients of both pieces that read
them. Each piece's weight and bias gradients arrive in the parameter dtype and are summed over pieces in at least fp32
before the cast back.

:func:`install_causal_conv1d_index_split` installs the wrapper on the entry points the GatedDeltaNet modules of a model
call: the ``causal_conv1d_fn`` global of their implementation module, which the Transformers forward reads at call time,
and a ``causal_conv1d_fn`` / ``_causal_conv1d_fn`` attribute of the module itself.
"""

from __future__ import annotations

import functools
import logging
import sys
from dataclasses import dataclass
from typing import Any
from typing import Callable

import torch
from torch import nn

# causal-conv1d's index type is uint32_t, so every element offset it computes must stay below 2**32.
CAUSAL_CONV1D_INDEX_LIMIT = 2**32

logger = logging.getLogger(__name__)

_OFFSET_LIMIT_ATTRIBUTE = "_ap_causal_conv1d_offset_limit"
# Positional parameter order of causal_conv1d.causal_conv1d_fn.
_PARAMETERS = (
    "x",
    "weight",
    "bias",
    "seq_idx",
    "initial_states",
    "return_final_states",
    "final_states_out",
    "activation",
)
_KERNEL_ATTRIBUTES = ("causal_conv1d_fn", "_causal_conv1d_fn")
_DELTA_RULE_ATTRIBUTES = ("chunk_gated_delta_rule", "_chunk_gated_delta_rule")


def causal_conv1d_offset_limit(kernel: Any) -> int | None:
    """The offset limit ``kernel`` splits at, or ``None`` when it is not a split wrapper."""
    return getattr(kernel, _OFFSET_LIMIT_ATTRIBUTE, None)


def max_element_offset(tensor: torch.Tensor) -> int:
    """Largest element offset a kernel computes for ``tensor`` or for a dense tensor of its shape.

    causal-conv1d allocates its output and gradients densely, so the dense offset ``numel - 1`` bounds them while the
    strided offset bounds the input it reads.
    """
    if tensor.numel() == 0:
        return 0
    strided = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return max(strided, tensor.numel() - 1)


def _is_channel_last(x: torch.Tensor) -> bool:
    # The layout test of csrc/causal_conv1d.cpp.
    return x.stride(1) == 1 and x.stride(2) > 1


@dataclass(frozen=True)
class ConvolutionPiece:
    """One kernel call of a split convolution.

    The call reads batch row ``batch``, channels ``[channel_start, channel_stop)`` and sequence rows
    ``[input_start, stop)``, and keeps the outputs of rows ``[start, stop)``.
    """

    batch: int
    channel_start: int
    channel_stop: int
    input_start: int
    start: int
    stop: int


def plan_convolution_pieces(
    x: torch.Tensor, width: int, offset_limit: int = CAUSAL_CONV1D_INDEX_LIMIT
) -> list[ConvolutionPiece]:
    """Pieces of ``x`` (``[B, D, T]``) whose element offsets stay below ``offset_limit``.

    The list is empty when every offset of ``x`` already does, which is the only case in which the wrapped kernel is
    called unsplit.
    """
    if max_element_offset(x) < offset_limit:
        return []
    batch, channels, length = x.shape
    _, channel_stride, length_stride = x.stride()
    last = offset_limit - 1
    history = width - 1
    pieces = []
    if _is_channel_last(x):
        # Row r of a piece sits at r * row_stride + (D - 1) at most, in the input and in a dense output.
        row_stride = max(length_stride, channels)
        rows = (last - (channels - 1)) // row_stride + 1
        if rows >= length:
            # Only the batch dimension overflows: one piece per batch row, with no look-back.
            return [ConvolutionPiece(row, 0, channels, 0, 0, length) for row in range(batch)]
        core = rows - history
        if core < max(history, 1):
            raise ValueError(
                f"causal-conv1d input of shape {tuple(x.shape)} and strides {tuple(x.stride())} cannot be split "
                f"under an offset limit of {offset_limit}: a piece holds {rows} rows, below twice the "
                f"{history}-row look-back"
            )
        count = -(-length // core)
        core = -(-length // count)
        for row in range(batch):
            for start in range(0, length, core):
                stop = min(start + core, length)
                pieces.append(ConvolutionPiece(row, 0, channels, max(start - history, 0), start, stop))
        return pieces
    # Channel c of a piece sits at c * channel_stride + (T - 1) * length_stride in the input, and at c * T + T - 1 in a
    # dense output.
    group = min((last - (length - 1) * length_stride) // max(channel_stride, 1) + 1, (last + 1) // length)
    if group < 1:
        raise ValueError(
            f"causal-conv1d input of shape {tuple(x.shape)} and strides {tuple(x.stride())} cannot be split under an "
            f"offset limit of {offset_limit}: one channel of the sequence already exceeds it"
        )
    count = -(-channels // group)
    group = -(-channels // count)
    for row in range(batch):
        for channel_start in range(0, channels, group):
            pieces.append(ConvolutionPiece(row, channel_start, min(channel_start + group, channels), 0, 0, length))
    return pieces


def _piece_inputs(piece: ConvolutionPiece, x, weight, bias, seq_idx, initial_states):
    rows = slice(piece.batch, piece.batch + 1)
    channels = slice(piece.channel_start, piece.channel_stop)
    positions = slice(piece.input_start, piece.stop)
    return (
        x[rows, channels, positions],
        weight[channels],
        None if bias is None else bias[channels],
        None if seq_idx is None else seq_idx[rows, positions],
        None if initial_states is None or piece.start != 0 else initial_states[rows, channels],
    )


def _call_piece(kernel, x, weight, bias, seq_idx, initial_states, final, activation):
    kwargs: dict[str, Any] = {"seq_idx": seq_idx, "activation": activation}
    if initial_states is not None:
        kwargs["initial_states"] = initial_states
    if final:
        kwargs["return_final_states"] = True
    return kernel(x, weight, bias, **kwargs)


class _SplitCausalConv1d(torch.autograd.Function):
    # custom_bwd runs the backward under the forward's autocast state, so each recomputed piece matches the
    # forward's.
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, x, weight, bias, seq_idx, initial_states, return_final_states, activation, kernel, pieces):
        length = x.shape[2]
        width = weight.shape[-1]
        out = torch.empty_like(x)
        final_states = None
        if return_final_states:
            final_states = x.new_empty(x.shape[0], width - 1, x.shape[1]).transpose(1, 2)
        with torch.no_grad():
            for piece in pieces:
                inputs = _piece_inputs(piece, x, weight, bias, seq_idx, initial_states)
                final = return_final_states and piece.stop == length
                result = _call_piece(kernel, *inputs, final, activation)
                piece_out = result[0] if final else result
                out[piece.batch, piece.channel_start : piece.channel_stop, piece.start : piece.stop] = piece_out[
                    0, :, piece.start - piece.input_start :
                ]
                if final:
                    final_states[piece.batch, piece.channel_start : piece.channel_stop] = result[1][0]
                del result, piece_out
        ctx.save_for_backward(x, weight, bias, seq_idx, initial_states)
        ctx.kernel = kernel
        ctx.pieces = pieces
        ctx.activation = activation
        ctx.return_final_states = return_final_states
        if return_final_states:
            return out, final_states
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_out, grad_final_states=None):
        x, weight, bias, seq_idx, initial_states = ctx.saved_tensors
        length = x.shape[2]
        needs_x, needs_weight, needs_bias, _, needs_initial = ctx.needs_input_grad[:5]
        grad_x = torch.zeros_like(x) if needs_x else None
        # Per-piece weight and bias gradients are summed in at least fp32, as the kernel accumulates them.
        accumulate = torch.promote_types(weight.dtype, torch.float32)
        grad_weight = torch.zeros_like(weight, dtype=accumulate) if needs_weight else None
        grad_bias = torch.zeros_like(bias, dtype=accumulate) if needs_bias and bias is not None else None
        grad_initial = torch.zeros_like(initial_states) if needs_initial and initial_states is not None else None
        for piece in ctx.pieces:
            x_piece, weight_piece, bias_piece, seq_idx_piece, initial_piece = _piece_inputs(
                piece, x, weight, bias, seq_idx, initial_states
            )
            leaves = [x_piece.detach().requires_grad_(), weight_piece.detach().requires_grad_()]
            if bias_piece is not None:
                leaves.append(bias_piece.detach().requires_grad_())
            if initial_piece is not None:
                leaves.append(initial_piece.detach().requires_grad_())
            bias_leaf = leaves[2] if bias_piece is not None else None
            initial_leaf = leaves[-1] if initial_piece is not None else None
            final = ctx.return_final_states and piece.stop == length
            with torch.enable_grad():
                result = _call_piece(
                    ctx.kernel, leaves[0], leaves[1], bias_leaf, seq_idx_piece, initial_leaf, final, ctx.activation
                )
            piece_out = result[0] if final else result
            channels = slice(piece.channel_start, piece.channel_stop)
            head = piece.start - piece.input_start
            # The piece's output buffer is reused as its incoming gradient: zero on the look-back rows, whose outputs
            # belong to the previous piece, and the caller's gradient on the rows this piece produced.
            with torch.no_grad():
                incoming = piece_out.detach()
                incoming[:, :, :head].zero_()
                incoming[0, :, head:].copy_(grad_out[piece.batch, channels, piece.start : piece.stop])
            outputs = [piece_out]
            grads = [incoming]
            if final and grad_final_states is not None:
                outputs.append(result[1])
                grads.append(grad_final_states[piece.batch : piece.batch + 1, channels])
            piece_grads = torch.autograd.grad(outputs, leaves, grads, allow_unused=True)
            del result, piece_out, incoming, outputs, grads
            with torch.no_grad():
                dx, dweight = piece_grads[0], piece_grads[1]
                if grad_x is not None and dx is not None:
                    grad_x[piece.batch, channels, piece.start : piece.stop] = dx[0, :, head:]
                    if head:
                        grad_x[piece.batch, channels, piece.input_start : piece.start] += dx[0, :, :head]
                if grad_weight is not None and dweight is not None:
                    grad_weight[channels] += dweight.to(accumulate)
                if grad_bias is not None and piece_grads[2] is not None:
                    grad_bias[channels] += piece_grads[2].to(accumulate)
                if grad_initial is not None and initial_piece is not None and piece_grads[-1] is not None:
                    grad_initial[piece.batch : piece.batch + 1, channels] = piece_grads[-1]
            del piece_grads
        if grad_weight is not None:
            grad_weight = grad_weight.to(weight.dtype)
        if grad_bias is not None:
            grad_bias = grad_bias.to(bias.dtype)
        return grad_x, grad_weight, grad_bias, None, grad_initial, None, None, None, None


def _bind_arguments(args: tuple, kwargs: dict) -> dict[str, Any]:
    if len(args) > len(_PARAMETERS):
        raise TypeError(f"causal_conv1d_fn takes at most {len(_PARAMETERS)} positional arguments, got {len(args)}")
    bound = dict(zip(_PARAMETERS, args))
    for name in _PARAMETERS:
        if name in kwargs:
            if name in bound:
                raise TypeError(f"causal_conv1d_fn got multiple values for argument {name!r}")
            bound[name] = kwargs[name]
    return bound


def split_causal_conv1d_on_index_overflow(
    kernel: Callable[..., Any], *, offset_limit: int = CAUSAL_CONV1D_INDEX_LIMIT
) -> Callable[..., Any]:
    """Wrap the causal-conv1d entry point ``kernel`` so that no call it receives computes an offset of ``offset_limit``.

    ``kernel`` takes the arguments of ``causal_conv1d.causal_conv1d_fn``. Calls whose input offsets stay below the limit,
    and calls whose input is not a ``[B, D, T]`` tensor, are forwarded unchanged. The wrapper keeps ``kernel`` under
    ``__wrapped__``, and wrapping a wrapper of the same limit returns it unchanged.
    """
    if causal_conv1d_offset_limit(kernel) == offset_limit:
        return kernel

    @functools.wraps(kernel)
    def split_kernel(*args, **kwargs):
        call = _bind_arguments(args, kwargs)
        x = call.get("x")
        weight = call.get("weight")
        if not torch.is_tensor(x) or x.dim() != 3 or not torch.is_tensor(weight):
            return kernel(*args, **kwargs)
        pieces = plan_convolution_pieces(x, int(weight.shape[-1]), offset_limit)
        if not pieces:
            return kernel(*args, **kwargs)
        return_final_states = bool(call.get("return_final_states", False))
        result = _SplitCausalConv1d.apply(
            x,
            weight,
            call.get("bias"),
            call.get("seq_idx"),
            call.get("initial_states"),
            return_final_states,
            call.get("activation"),
            kernel,
            tuple(pieces),
        )
        if not return_final_states:
            return result
        out, final_states = result
        final_states_out = call.get("final_states_out")
        if final_states_out is not None:
            final_states_out.copy_(final_states)
            final_states = final_states_out
        return out, final_states

    setattr(split_kernel, _OFFSET_LIMIT_ATTRIBUTE, offset_limit)
    return split_kernel


def _is_gated_delta_net(module: nn.Module, implementation: Any) -> bool:
    if not hasattr(module, "conv_kernel_size"):
        return False
    if any(hasattr(module, name) for name in _DELTA_RULE_ATTRIBUTES):
        return True
    return any(hasattr(implementation, name) for name in ("chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"))


def install_causal_conv1d_index_split(model: nn.Module, *, offset_limit: int = CAUSAL_CONV1D_INDEX_LIMIT) -> int:
    """Wrap every causal-conv1d entry point the GatedDeltaNet modules of ``model`` call; return how many were wrapped.

    The ``causal_conv1d_fn`` global of a GatedDeltaNet's implementation module is replaced, so every module of that
    class calls the wrapper, including modules built later; a ``causal_conv1d_fn`` / ``_causal_conv1d_fn`` attribute
    of the module itself is replaced on that module. Entry points that already split at ``offset_limit`` are left as
    they are, so installing twice wraps nothing the second time.
    """
    installed = 0
    delta_net_modules = 0
    implementations: set[str] = set()
    for module in model.modules():
        implementation = sys.modules.get(type(module).__module__)
        if not _is_gated_delta_net(module, implementation):
            continue
        delta_net_modules += 1
        for attribute in _KERNEL_ATTRIBUTES:
            kernel = module.__dict__.get(attribute)
            if callable(kernel) and causal_conv1d_offset_limit(kernel) != offset_limit:
                setattr(module, attribute, split_causal_conv1d_on_index_overflow(kernel, offset_limit=offset_limit))
                installed += 1
        if implementation is None or implementation.__name__ in implementations:
            continue
        implementations.add(implementation.__name__)
        kernel = getattr(implementation, "causal_conv1d_fn", None)
        if callable(kernel) and causal_conv1d_offset_limit(kernel) != offset_limit:
            setattr(
                implementation,
                "causal_conv1d_fn",
                split_causal_conv1d_on_index_overflow(kernel, offset_limit=offset_limit),
            )
            installed += 1
    # A call that overflows the kernel's index is silently wrong, so say what was covered. Zero wrapped entry points is
    # expected when the split is already installed, or when causal-conv1d is not installed and the PyTorch path runs.
    logger.info(
        "causal-conv1d index split: wrapped %d entry points across %d GatedDeltaNet modules",
        installed,
        delta_net_modules,
    )
    return installed
