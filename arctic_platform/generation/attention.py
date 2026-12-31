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
"""Two-tower attention over one packed sequence of several samples.

A generation model with a reasoner (text) tower and a generation (diffusion) tower runs both towers over one packed
sequence. Every token belongs to one sample (``sample_ids``, ``-1`` for padding) and to one tower (``is_gen``):

- a reasoner query reads the reasoner keys of its own sample at or before its own position (causal), and never a
  generation key, even one that comes earlier in the sequence;
- a generation query reads every non-padding token of its own sample (both towers, not causal);
- padding reads nothing and is read by nothing; its output rows are zeros.

The work is two variable-length attention calls, as a packed varlen layer does it:

1. the reasoner stream (each sample's reasoner tokens, in sequence order) against itself, causal;
2. the generation queries (each sample's generation tokens) against that sample's whole stream (its reasoner tokens,
   then its generation tokens), not causal, with different query and key ranges.

Both calls run over streams gathered out of the packed sequence, one contiguous segment per sample, so no range spans
two samples and padding is in no stream at all; the outputs are scattered back to the packed order and every row no
call writes (padding) is zero. Which kernel runs the calls:

- CUDA, fp16/bf16: ``flash_attn_varlen_func`` of an installed flash-attention build (2, 3 or 4). Without one the call
  raises ``RuntimeError`` naming the package to install; nothing falls back to a slower path silently.
- CUDA, fp32/fp64: the dense reference path below, which is the exact-parity path (flash-attention has no fp32
  kernel). The first such call in a process logs a warning saying so.
- CPU: the dense reference path: each segment is computed directly in the input dtype, with the same ranges.

The flash-attention modules are imported on the first CUDA fp16/bf16 call, not when this module is imported.
"""

import functools
import importlib
import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

# Kernel preference when several builds are installed: FA2 runs on every supported GPU, so it comes first. Each entry
# is (version, module, the module's varlen function).
_FLASH_BUILDS = (
    (2, "flash_attn", "flash_attn_varlen_func"),
    (3, "flash_attn_interface", "flash_attn_varlen_func"),
    (4, "flash_attn.cute", "flash_attn_varlen_func"),
)

_FLASH_DTYPES = (torch.float16, torch.bfloat16)
_DENSE_CUDA_DTYPES = (torch.float32, torch.float64)


@dataclass(frozen=True)
class VarlenRanges:
    """One variable-length attention call over streams gathered from the packed sequence.

    ``query_index`` / ``key_index`` are positions in the packed sequence; the gathered streams are cut into segments
    by ``cu_seqlens_q`` / ``cu_seqlens_k`` (int32, ``[num_segments + 1]``), segment ``i`` of the queries attending
    segment ``i`` of the keys. Every segment is one sample and holds at least one query.
    """

    query_index: torch.Tensor
    key_index: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int

    @property
    def num_segments(self) -> int:
        return self.cu_seqlens_q.shape[0] - 1


@dataclass(frozen=True)
class TwoTowerRanges:
    """The two calls of :func:`two_tower_attention`; ``None`` for a call that has no queries in this pack."""

    reasoner: VarlenRanges | None
    generation: VarlenRanges | None


def _cu_seqlens(counts: torch.Tensor) -> torch.Tensor:
    cu = torch.zeros(counts.shape[0] + 1, dtype=torch.int32, device=counts.device)
    cu[1:] = torch.cumsum(counts, dim=0)
    return cu


def _group_by_sample(positions: torch.Tensor, sort_key: torch.Tensor) -> torch.Tensor:
    """``positions`` reordered by ``sort_key``, ties kept in sequence order."""
    order = torch.sort(sort_key, stable=True).indices
    return positions[order]


def build_two_tower_ranges(sample_ids: torch.Tensor, is_gen: torch.Tensor) -> TwoTowerRanges:
    """Build the gather indices and cumulative sequence lengths of both calls from per-token labels.

    Samples are ordered by id; within a sample, tokens keep their sequence order. The all-token key stream of a
    sample is its reasoner tokens followed by its generation tokens. Padding (``sample_ids == -1``) is in no stream.
    """
    _check_labels(sample_ids, is_gen)
    sample_ids = sample_ids.long()
    positions = torch.arange(sample_ids.shape[0], device=sample_ids.device)
    real = sample_ids >= 0

    # Call 1: reasoner queries over reasoner keys, one segment per sample that has reasoner tokens.
    reasoner_pos = positions[real & ~is_gen]
    reasoner_pos = _group_by_sample(reasoner_pos, sample_ids[reasoner_pos])
    reasoner = None
    if reasoner_pos.shape[0] > 0:
        _, counts = torch.unique_consecutive(sample_ids[reasoner_pos], return_counts=True)
        cu = _cu_seqlens(counts)
        max_len = int(counts.max().item())
        reasoner = VarlenRanges(
            query_index=reasoner_pos,
            key_index=reasoner_pos,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max_len,
            max_seqlen_k=max_len,
        )

    # Call 2: generation queries over all tokens of their sample, one segment per sample that has generation tokens.
    gen_pos = positions[real & is_gen]
    gen_pos = _group_by_sample(gen_pos, sample_ids[gen_pos])
    generation = None
    if gen_pos.shape[0] > 0:
        gen_samples, q_counts = torch.unique_consecutive(sample_ids[gen_pos], return_counts=True)
        key_pos = positions[real & torch.isin(sample_ids, gen_samples)]
        # Reasoner tokens (is_gen 0) before generation tokens (is_gen 1) within a sample.
        key_pos = _group_by_sample(key_pos, sample_ids[key_pos] * 2 + is_gen[key_pos].long())
        key_samples, k_counts = torch.unique_consecutive(sample_ids[key_pos], return_counts=True)
        assert torch.equal(key_samples, gen_samples), "query and key segments must pair sample by sample"
        generation = VarlenRanges(
            query_index=gen_pos,
            key_index=key_pos,
            cu_seqlens_q=_cu_seqlens(q_counts),
            cu_seqlens_k=_cu_seqlens(k_counts),
            max_seqlen_q=int(q_counts.max().item()),
            max_seqlen_k=int(k_counts.max().item()),
        )

    return TwoTowerRanges(reasoner=reasoner, generation=generation)


def _check_labels(sample_ids: torch.Tensor, is_gen: torch.Tensor) -> None:
    if sample_ids.dim() != 1 or is_gen.dim() != 1 or sample_ids.shape != is_gen.shape:
        raise ValueError(
            f"sample_ids and is_gen must both be [N], got {tuple(sample_ids.shape)} and {tuple(is_gen.shape)}"
        )
    if sample_ids.dtype.is_floating_point or sample_ids.dtype.is_complex or sample_ids.dtype == torch.bool:
        raise ValueError(f"sample_ids must be an integer tensor, got {sample_ids.dtype}")
    if is_gen.dtype != torch.bool:
        raise ValueError(f"is_gen must be a bool tensor, got {is_gen.dtype}")
    if sample_ids.device != is_gen.device:
        raise ValueError(f"sample_ids is on {sample_ids.device} but is_gen is on {is_gen.device}")
    if sample_ids.shape[0] > 0 and bool((sample_ids < -1).any()):
        raise ValueError("sample_ids must be >= 0 for tokens and -1 for padding")


def _check_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.dim() != 3:
        raise ValueError(f"q must be [N, H, D], got {tuple(q.shape)}")
    for name, t in (("k", k), ("v", v)):
        if t.shape != q.shape:
            raise ValueError(
                f"{name} must have q's shape {tuple(q.shape)} (heads already repeated), got {tuple(t.shape)}"
            )
        if t.dtype != q.dtype:
            raise ValueError(f"{name} has dtype {t.dtype}, q has {q.dtype}")
        if t.device != q.device:
            raise ValueError(f"{name} is on {t.device}, q is on {q.device}")
    if not q.dtype.is_floating_point:
        raise ValueError(f"q, k and v must be floating point, got {q.dtype}")


@functools.cache
def _flash_varlen_func():
    """``(version, flash_attn_varlen_func)`` of the first installed flash-attention build, or ``(None, None)``.

    Imported here, on first use, so importing this module (or anything that imports it) loads no flash-attention."""
    for version, module_name, attribute in _FLASH_BUILDS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        func = getattr(module, attribute, None)
        if func is not None:
            return version, func
    return None, None


@functools.cache
def _warn_dense_cuda_once() -> None:
    logger.warning(
        "two_tower_attention: running fp32/fp64 CUDA inputs on the dense reference path (exact, not fast); "
        "flash-attention runs only fp16/bf16 inputs"
    )


def _use_flash(q: torch.Tensor) -> bool:
    """Whether the call runs flash-attention: CUDA fp16/bf16 must, CUDA fp32/fp64 and CPU take the dense path."""
    if not q.is_cuda:
        return False
    if q.dtype in _FLASH_DTYPES:
        if _flash_varlen_func()[1] is None:
            raise RuntimeError(
                f"two_tower_attention needs flash-attention for {q.dtype} inputs on CUDA, and no build is installed: "
                "install the flash-attn package (flash_attn; or flash_attn_interface for FA3, flash_attn.cute for "
                "FA4), or run in float32 for the dense reference path"
            )
        return True
    if q.dtype in _DENSE_CUDA_DTYPES:
        _warn_dense_cuda_once()
        return False
    raise ValueError(f"two_tower_attention runs float16, bfloat16, float32 or float64 on CUDA, got {q.dtype}")


def _flash_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: VarlenRanges,
    *,
    causal: bool,
    softmax_scale: float,
) -> torch.Tensor:
    """One ``flash_attn_varlen_func`` call over gathered ``[total, H, D]`` streams."""
    version, func = _flash_varlen_func()
    kwargs: dict = dict(causal=causal, softmax_scale=softmax_scale)
    if version == 4:
        # FA4's flash_attn_varlen_func has qv as the 4th positional arg, so the ranges go by keyword.
        kwargs.update(cu_seqlens_q=ranges.cu_seqlens_q, cu_seqlens_k=ranges.cu_seqlens_k)
        out = torch._dynamo.disable(func)(q, k, v, **kwargs)
    else:
        out = func(
            q,
            k,
            v,
            ranges.cu_seqlens_q,
            ranges.cu_seqlens_k,
            ranges.max_seqlen_q,
            ranges.max_seqlen_k,
            **kwargs,
        )
    if isinstance(out, tuple):
        out = out[0]
    return out


def _segment_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: VarlenRanges,
    *,
    causal: bool,
    softmax_scale: float,
) -> torch.Tensor:
    """The dense reference path: the same call as :func:`_flash_varlen`, segment by segment, in the input dtype (any
    device, dtype, head dim).

    ``causal`` is used only where a segment's queries and keys are the same tokens (the reasoner call), where the
    top-left and bottom-right causal alignments agree.
    """
    cu_q = ranges.cu_seqlens_q.tolist()
    cu_k = ranges.cu_seqlens_k.tolist()
    outs = []
    for i in range(ranges.num_segments):
        q_s = q[cu_q[i] : cu_q[i + 1]].transpose(0, 1)  # [H, Lq, D]
        k_s = k[cu_k[i] : cu_k[i + 1]].transpose(0, 1)  # [H, Lk, D]
        v_s = v[cu_k[i] : cu_k[i + 1]].transpose(0, 1)  # [H, Lk, D]
        scores = torch.matmul(q_s, k_s.transpose(-1, -2)) * softmax_scale  # [H, Lq, Lk]
        if causal:
            lq, lk = scores.shape[-2], scores.shape[-1]
            assert lq == lk, "causal segments must have as many queries as keys"
            future = torch.ones(lq, lk, dtype=torch.bool, device=q.device).triu(diagonal=1)
            scores = scores.masked_fill(future, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, v_s).transpose(0, 1))  # [Lq, H, D]
    return torch.cat(outs, dim=0)


def _varlen(q, k, v, ranges: VarlenRanges, *, causal: bool, softmax_scale: float) -> torch.Tensor:
    if _use_flash(q):
        return _flash_varlen(q, k, v, ranges, causal=causal, softmax_scale=softmax_scale)
    return _segment_varlen(q, k, v, ranges, causal=causal, softmax_scale=softmax_scale)


def two_tower_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sample_ids: torch.Tensor,
    is_gen: torch.Tensor,
) -> torch.Tensor:
    """Reasoner-causal / generation-full attention over one packed sequence.

    Args:
        q, k, v: ``[N, H, D]`` over the packed sequence, key/value heads already repeated to ``H``.
        sample_ids: ``[N]`` integer sample of each token; ``-1`` marks padding.
        is_gen: ``[N]`` bool, True for generation-tower tokens.

    Returns:
        ``[N, H, D]`` in q's dtype; rows of padding tokens are zeros. Scale is ``1/sqrt(D)``.

    Raises:
        RuntimeError: fp16/bf16 inputs on CUDA without an installed flash-attention build.
    """
    _check_qkv(q, k, v)
    if sample_ids.shape != (q.shape[0],):
        raise ValueError(f"sample_ids must be [N] with N={q.shape[0]}, got {tuple(sample_ids.shape)}")
    if sample_ids.device != q.device:
        raise ValueError(f"sample_ids is on {sample_ids.device}, q is on {q.device}")

    ranges = build_two_tower_ranges(sample_ids, is_gen)
    softmax_scale = q.shape[-1] ** -0.5
    out = q.new_zeros(q.shape)

    if ranges.reasoner is not None:
        r = ranges.reasoner
        res = _varlen(
            q.index_select(0, r.query_index),
            k.index_select(0, r.key_index),
            v.index_select(0, r.key_index),
            r,
            causal=True,
            softmax_scale=softmax_scale,
        )
        out = out.index_copy(0, r.query_index, res.to(q.dtype))

    if ranges.generation is not None:
        g = ranges.generation
        res = _varlen(
            q.index_select(0, g.query_index),
            k.index_select(0, g.key_index),
            v.index_select(0, g.key_index),
            g,
            causal=False,
            softmax_scale=softmax_scale,
        )
        out = out.index_copy(0, g.query_index, res.to(q.dtype))

    return out
