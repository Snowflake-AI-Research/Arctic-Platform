"""Expert dispatch and combine using DeepEP's EPBuffer API."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..routing_weights import apply_routing_weights
from .combine_replay import CombineReplay
from .token_permute import permute_tokens
from .token_permute import unpermute_tokens

_buffer: Any = None
# Handles from earlier forwards may still need their buffers during backward.
_buffers: list[Any] = []
_buffer_shape: tuple[int, int] | None = None
_num_sms = 20
_pending_combines: list[Any] = []


def _ep_buffer_class():
    for name in ("deep_ep_v2", "deep_ep"):
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
            continue
        if hasattr(module, "EPBuffer"):
            return module.EPBuffer
    raise ImportError("DeepEP v2 is required for ep_comm_backend='deepep_v2'")


def configure_num_sms(num_sms: int) -> None:
    global _num_sms
    _num_sms = num_sms


def _get_buffer(group: ProcessGroup, hidden_states: torch.Tensor, num_topk: int):
    global _buffer, _buffer_shape

    max_tokens = torch.tensor([hidden_states.shape[0]], dtype=torch.int64, device=hidden_states.device)
    dist.all_reduce(max_tokens, op=dist.ReduceOp.MAX, group=group)
    capacity = 1 << (max(1, int(max_tokens.item())) - 1).bit_length()
    shape = (hidden_states.shape[1], num_topk)
    if _buffer is None or _buffer.group != group or _buffer_shape != shape or _buffer.num_max_tokens_per_rank < capacity:
        qps = int(os.environ.get("ARCTIC_DEEPEP_V2_NUM_QPS", "0"))
        if qps < 0:
            raise ValueError("ARCTIC_DEEPEP_V2_NUM_QPS must be non-negative")
        _buffer = _ep_buffer_class()(
            group,
            num_max_tokens_per_rank=capacity,
            hidden=shape[0],
            num_topk=shape[1],
            num_allocated_qps=qps,
            explicitly_destroy=True,
        )
        _buffers.append(_buffer)
        _buffer_shape = shape
    return _buffer


@dataclass
class _Handle:
    buffer: Any = None
    handle: Any = None
    event: Any = None
    # Preserve backward collectives when this rank receives no expert rows.
    anchor: torch.Tensor | None = None
    scores_anchor: torch.Tensor | None = None


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, indices, scores, num_experts, group, state):
        buffer = _get_buffer(group, x, indices.shape[1])
        recv_x, recv_indices, recv_scores, handle, event = buffer.dispatch(
            x,
            topk_idx=indices,
            topk_weights=scores,
            num_experts=num_experts,
            num_max_tokens_per_rank=buffer.num_max_tokens_per_rank,
            num_sms=_num_sms,
            previous_event=buffer.capture(),
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            do_cpu_sync=True,
            do_expand=False,
        )
        state.buffer, state.handle, state.event = buffer, handle, event
        ctx.buffer, ctx.handle = buffer, handle
        ctx.input_dtype = x.dtype
        ctx.recv_shape, ctx.recv_dtype, ctx.recv_device = recv_x.shape, recv_x.dtype, recv_x.device
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(recv_indices)
        return recv_x, recv_indices, recv_scores

    @staticmethod
    def backward(ctx, grad_x, _grad_indices, grad_scores):
        if grad_x is None and grad_scores is None:
            return None, None, None, None, None, None
        if grad_x is None:
            grad_x = torch.zeros(ctx.recv_shape, dtype=ctx.recv_dtype, device=ctx.recv_device)
        buffer = ctx.buffer
        grad_hidden, grad_weights, event = buffer.combine(
            grad_x.contiguous(),
            handle=ctx.handle,
            topk_weights=None if grad_scores is None else grad_scores.float().contiguous(),
            previous_event=buffer.capture(),
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            use_fp32_output=ctx.input_dtype == torch.float32,
        )
        event.current_stream_wait()
        return grad_hidden.to(ctx.input_dtype), None, grad_weights, None, None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, state, anchor, scores_anchor):
        buffer, handle = state.buffer, state.handle
        combined, _, event = buffer.combine(
            x.contiguous(),
            handle=handle,
            previous_event=buffer.capture(),
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
        )
        _pending_combines.append(event)
        ctx.buffer, ctx.handle, ctx.input_dtype = buffer, handle, x.dtype
        ctx.anchor_shape, ctx.anchor_dtype, ctx.anchor_device = anchor.shape, anchor.dtype, anchor.device
        ctx.scores_shape, ctx.scores_dtype, ctx.scores_device = scores_anchor.shape, scores_anchor.dtype, scores_anchor.device
        return combined

    @staticmethod
    def backward(ctx, grad_combined):
        buffer, handle = ctx.buffer, ctx.handle
        grad_x, _, _, _, event = buffer.dispatch(
            grad_combined.contiguous(),
            handle=handle,
            num_sms=handle.num_sms,
            previous_event=buffer.capture(),
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            do_expand=False,
        )
        event.current_stream_wait()
        anchor_grad = torch.zeros(ctx.anchor_shape, dtype=ctx.anchor_dtype, device=ctx.anchor_device)
        scores_grad = torch.zeros(ctx.scores_shape, dtype=ctx.scores_dtype, device=ctx.scores_device)
        return grad_x.to(ctx.input_dtype), None, anchor_grad, scores_grad


class _ReplayedCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, combined):
        return combined.clone()

    @staticmethod
    def backward(ctx, grad_combined):
        raise RuntimeError("a replayed DeepEP combine has no backward")


@dataclass
class _PendingDispatchState:
    hidden_states: torch.Tensor
    dispatched_indices: torch.Tensor
    dispatched_scores: torch.Tensor
    state: _Handle
    num_local_experts: int
    score_before_experts: bool


@dataclass
class _DispatchState:
    state: _Handle
    permuted_indices: torch.Tensor
    num_recv_tokens: int
    permuted_scores: torch.Tensor | None = None


@torch.compiler.disable()
def dispatch_tokens_async(
    hidden_states: torch.Tensor,
    selected_experts_indices: torch.Tensor,
    top_scores: torch.Tensor,
    num_experts: int,
    group: ProcessGroup,
    *,
    score_before_experts: bool = True,
) -> _PendingDispatchState:
    if num_experts % group.size():
        raise ValueError("Expert count must be divisible by EP size")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("DeepEP v2 requires bfloat16 hidden states")
    indices = selected_experts_indices.contiguous().masked_fill(top_scores == 0, -1)
    scores = top_scores.float().contiguous()
    state = _Handle()
    hidden, indices, scores = _Dispatch.apply(hidden_states, indices, scores, num_experts, group, state)
    state.anchor = hidden
    state.scores_anchor = scores
    return _PendingDispatchState(hidden, indices, scores, state, num_experts // group.size(), score_before_experts)


def _sync_dispatch(state: _Handle) -> None:
    if state.event is not None:
        state.event.current_stream_wait()
        state.event = None


def finalize_dispatch_tokens(pending: _PendingDispatchState) -> tuple[torch.Tensor, torch.Tensor, _DispatchState]:
    _sync_dispatch(pending.state)
    hidden, scores, indices, counts = permute_tokens(
        pending.hidden_states, pending.dispatched_indices, pending.dispatched_scores, pending.num_local_experts
    )
    if pending.score_before_experts:
        hidden = apply_routing_weights(hidden, scores)
        scores = None
    return hidden, counts.to(hidden.device), _DispatchState(state=pending.state, permuted_indices=indices,
                                                            num_recv_tokens=pending.hidden_states.shape[0],
                                                            permuted_scores=scores)


def finalize_dispatch_rows(pending: _PendingDispatchState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _sync_dispatch(pending.state)
    return pending.hidden_states, pending.dispatched_indices, pending.dispatched_scores


def _combine(hidden_states: torch.Tensor, state: _Handle, replay: CombineReplay | None) -> torch.Tensor:
    assert state.anchor is not None and state.scores_anchor is not None
    if replay is None:
        return _Combine.apply(hidden_states, state, state.anchor, state.scores_anchor)
    return replay.run(
        lambda: _Combine.apply(hidden_states, state, state.anchor, state.scores_anchor),
        lambda combined: _ReplayedCombine.apply(hidden_states, combined),
    )


def combine_rows(
    hidden_states: torch.Tensor, pending: _PendingDispatchState, replay: CombineReplay | None = None
) -> torch.Tensor:
    return _combine(hidden_states, pending.state, replay)


def combine_tokens(
    hidden_states: torch.Tensor, state: _DispatchState, replay: CombineReplay | None = None
) -> torch.Tensor:
    if state.permuted_scores is not None:
        hidden_states = apply_routing_weights(hidden_states, state.permuted_scores)
    hidden_states = unpermute_tokens(hidden_states, state.permuted_indices, state.num_recv_tokens)
    return _combine(hidden_states, state.state, replay)


@torch.compiler.disable()
def sync_combine() -> None:
    for event in _pending_combines:
        event.current_stream_wait()
    _pending_combines.clear()


def release_buffers() -> None:
    global _buffer, _buffer_shape

    if not _buffers:
        return
    sync_combine()
    torch.cuda.synchronize()
    for buffer in _buffers:
        buffer.destroy()
    _buffers.clear()
    _buffer = None
    _buffer_shape = None
