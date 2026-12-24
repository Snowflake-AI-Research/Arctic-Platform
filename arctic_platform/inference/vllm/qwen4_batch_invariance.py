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

"""Opt-in: let vLLM's Qwen4-Exp run under ``VLLM_BATCH_INVARIANT=1``.

vLLM refuses batch-invariant mode for three of the model's backends: the per-layer embedding's dilated short conv and
QSA's indexer and sparse attention. Their kernels are row-local except for two choices in QSA that depend on the batch:

* the top-k that selects each query's compressed blocks. The cooperative and persistent top-k split a row across
  thread blocks by the shape of the whole batch's logits, so blocks with tied scores (a repeated passage gives
  identical compressed keys) are kept or dropped by batch. Here a query keeps its highest-scoring blocks with ties to
  the lower block, emitted in block order: the order its sparse attention accumulates them in;
* the sparse attention's tile size, warps and split-K count, keyed on the number of rows. Here every call runs one
  config.

The trainer's matching forward calls :func:`stable_block_topk` and :data:`QSA_ATTENTION_CONFIG` too.
"""

from __future__ import annotations

import os
from typing import Any

ENV_VAR = "ARCTIC_QWEN4_BATCH_INVARIANT"
# (BLOCK_N, num_warps, num_splits) of QSA's sparse attention, for prefill and decode at any number of rows.
QSA_ATTENTION_CONFIG = (64, 2, 1)
# QSA's backends keep vLLM's default, False; they are allowed by name, since importing vllm.models.qwen4_exp.nvidia.qsa
# on its own is circular.
QSA_BACKENDS = frozenset({"QWEN4_EXP_QSA_INDEXER", "QWEN4_EXP_QSA_TRITON"})

_APPLIED = False


def qwen4_batch_invariance_requested() -> bool:
    return os.environ.get(ENV_VAR, "0") == "1"


def stable_block_topk(logits: Any, visible_blocks: Any, block_topk: int, out: Any) -> None:
    """Each row's ``block_topk`` highest logits among its first ``visible_blocks`` columns, ties to the lower column,
    written to ``out`` in ascending column order; ``-1`` where the row has fewer columns."""
    import torch

    columns = torch.arange(logits.shape[1], device=logits.device)
    masked = logits.masked_fill(columns >= visible_blocks[:, None].long(), float("-inf"))
    chosen = torch.sort(masked, dim=1, descending=True, stable=True).indices[:, :block_topk]
    out.fill_(-1)
    out[:, : chosen.shape[1]] = torch.sort(chosen, dim=1).values.to(out.dtype)


def _topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend, prefill):
    stable_block_topk(logits, visible_blocks, token_topk // compress_ratio, block_indices)


def _select_config(num_rows: int, num_kv_heads: int, use_prefill_config: bool, num_columns: int, is_fp8: bool = False):
    import triton

    block_n, num_warps, num_splits = QSA_ATTENTION_CONFIG
    return block_n, num_warps, triton.cdiv(num_columns, block_n), num_splits


def pin_qsa_kernels() -> None:
    """QSA's block top-k and sparse attention config as the patched sampler runs them. Not gated: the trainer's
    ``numerics.vllm_aligned`` forward calls the same kernels."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    qsa_indexer._topk = _topk
    qsa._select_config = _select_config


def ensure_qwen4_batch_invariance() -> None:
    global _APPLIED
    if _APPLIED or not qwen4_batch_invariance_requested():
        return
    try:
        from vllm.v1.attention.backend import AttentionBackend
        from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend

        pin_qsa_kernels()
    except ImportError:
        return
    PleShortConvAttentionBackend.supports_batch_invariance = classmethod(lambda cls: True)
    default = AttentionBackend.supports_batch_invariance.__func__

    def supports_batch_invariance(cls) -> bool:
        return cls.get_name() in QSA_BACKENDS or default(cls)

    AttentionBackend.supports_batch_invariance = classmethod(supports_batch_invariance)
    _APPLIED = True
