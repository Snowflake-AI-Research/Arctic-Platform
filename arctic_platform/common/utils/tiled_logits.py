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

"""Memory-efficient logits / cross-entropy primitives shared by RL and SFT.

These building blocks turn hidden states (or a materialized ``[N, V]`` logits
block) into per-token log-probs (and optionally entropy) while bounding the
peak memory of the vocab-projection follow-up. They back the three
``logits_optimization`` modes used across the platform:

  * ``none``    -> full logits + a single-shot follow-up
    (:func:`tiled_logprobs_entropy_from_hidden`).
  * ``compute`` -> full logits once, but the softmax / entropy follow-up runs in
    token chunks so the full-size intermediates are never materialized at once
    (:func:`chunked_logprobs_entropy_from_hidden`).
  * ``memory``  -> the logits are never fully manifested; hidden states are
    tiled, projected per tile under ``no_grad``, and replayed in backward
    (:class:`TiledLogProbEntropy`). Requires a DeepSpeed engine for the tied
    lm-head / embedding weight grad bookkeeping.

Originally lived in ``rl/zorro_train/qwen_model_patcher.py``; extracted here so
SFT (``sft_ce``) can reuse the exact same math. RL imports these back under its
historical names.
"""

from __future__ import annotations

from typing import Any

import torch

try:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

    FLASH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = True
except ImportError:
    FLASH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = False


ENABLE_TIMERS = False
if ENABLE_TIMERS:
    from arctic_platform.common.utils.debug import SynchronizedWallClockTimerSimple

    timers = SynchronizedWallClockTimerSimple(wall_clock_breakdown=True)
else:
    from arctic_platform.common.utils.debug import SynchronizedWallClockTimerSimpleDummy

    timers = SynchronizedWallClockTimerSimpleDummy(wall_clock_breakdown=True)


def logits_chunk_rows(vocab_size, peak_mem_gib, bytes_per_elem=4):
    """Max number of token rows whose ``[rows, vocab_size]`` logits block stays within ``peak_mem_gib`` GiB of
    peak memory overhead.

    Used to size the chunks/shards/tiles for the `memory` and `compute` logits-optimization modes from a single
    memory budget (``arctic_rl.train.logits.optimization_peak_mem_size_in_gib``). ``bytes_per_elem`` defaults to 4
    (fp32), the conservative accounting used by the logits follow-up math. Always returns at least 1.
    """
    budget_bytes = max(1, int(peak_mem_gib * 2**30))
    row_bytes = max(1, int(vocab_size) * bytes_per_elem)
    return max(1, budget_bytes // row_bytes)


def _same_tensor_storage(lhs: torch.Tensor | None, rhs: torch.Tensor | None) -> bool:
    if lhs is None or rhs is None:
        return False
    if lhs is rhs:
        return True
    if tuple(lhs.shape) != tuple(rhs.shape):
        return False
    try:
        return (
            lhs.untyped_storage().data_ptr() == rhs.untyped_storage().data_ptr()
            and lhs.storage_offset() == rhs.storage_offset()
        )
    except RuntimeError:
        return False


def lm_head_weight_is_tied_to_input_embedding(model: Any) -> bool:
    """Whether the output projection and input embedding are the same parameter storage."""
    head = getattr(model, "lm_head", None)
    head_weight = getattr(head, "weight", None)
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if not callable(get_input_embeddings):
        return False
    input_embeddings = get_input_embeddings()
    input_weight = getattr(input_embeddings, "weight", None)
    return _same_tensor_storage(head_weight, input_weight)


def deepspeed_lm_head_compute_params(model: Any) -> tuple[list[torch.nn.Parameter], bool]:
    """LM-head params and whether their reduction is owned by the tied embedding path."""
    head = getattr(model, "lm_head", None)
    head_weight = getattr(head, "weight", None)
    if head_weight is None:
        return [], False
    return [head_weight], lm_head_weight_is_tied_to_input_embedding(model)


def lm_head_logits(
    model, hidden_states, temperature=1.0, logits_compute_from_fp32_inputs=False, logits_compute_in_fp32=False
):
    """Project hidden states to vocab logits via the LM head, applying optional
    temperature scaling.

    Shared by the `none`/`compute` logits-optimization paths; the full logits are
    manifested here (the `memory` path avoids this by tiling inside the autograd
    function instead).

    When ``logits_compute_from_fp32_inputs`` is set, the LM-head input is upcast to fp32 so the projection
    (and hence the logits / logprob / entropy math) runs in fp32 (arctic_rl.train.logits.compute_from_fp32_inputs).

    When ``logits_compute_in_fp32`` is set, the produced logits are upcast to fp32 before they are consumed
    (temperature scaling + downstream logprob/entropy math) (arctic_rl.train.logits.compute_in_fp32). No-op if
    already fp32.
    """
    if logits_compute_from_fp32_inputs:
        hidden_states = hidden_states.float()
    logits = model.lm_head(hidden_states)
    if logits_compute_in_fp32:
        logits = logits.float()
    if temperature != 1.0:
        temperature = torch.tensor(temperature, device=logits.device)
        logits.div_(temperature.clamp(min=1e-8).unsqueeze(-1).to(logits.dtype))
    return logits


def logprobs_entropy_from_flat_logits(flat_logits, flat_labels, calculate_entropy):
    """Per-token logprobs (and optionally entropy) from a 2D ``[N, V]`` logits
    block, returned as 1D ``[N]`` tensors (entropy is ``None`` when not
    requested).

    Uses the fused flash-attn cross-entropy kernel when available, otherwise a
    logsumexp/gather fallback. This is the common core for both the single-shot
    (`tiled_...`) and chunked (`chunked_...`) entrypoints; callers own any
    reshape back to the original batch dims.
    """
    entropy = None
    # The flash-attn CE kernel is Triton and only runs on CUDA tensors; fall back
    # to the logsumexp/gather path on CPU so callers (e.g. sft_ce's ``none`` path)
    # stay valid off-GPU. GPU behavior is unchanged.
    if FLASH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE and flat_logits.is_cuda:
        inplace_backward = flat_logits.requires_grad
        output = cross_entropy_loss(flat_logits, flat_labels, inplace_backward=inplace_backward)
        logprobs = -output[0]
        if calculate_entropy:
            gathered_logits = torch.gather(flat_logits, -1, flat_labels.unsqueeze(-1)).squeeze(-1)
            logsumexp = gathered_logits - logprobs
            probs = torch.exp(flat_logits - logsumexp.unsqueeze(-1))
            entropy = logsumexp - torch.sum(probs * flat_logits, dim=-1)
    else:
        # using 2 different implementation paths to optimize for whether
        # calculate_entropy is needed or not
        if calculate_entropy:
            logsumexp = torch.logsumexp(flat_logits, dim=-1)
            logprobs = torch.gather(flat_logits, -1, flat_labels.unsqueeze(-1)).squeeze(-1) - logsumexp
            probs = torch.exp(flat_logits - logsumexp.unsqueeze(-1))
            entropy = logsumexp - torch.sum(probs * flat_logits, dim=-1)
        else:
            # Fastest logprobs-only: log_softmax fused kernel (single pass) +
            # gather on the result.
            logprobs = torch.gather(
                torch.nn.functional.log_softmax(flat_logits, dim=-1), -1, flat_labels.unsqueeze(-1)
            ).squeeze(-1)
    return logprobs, entropy


def tiled_logprobs_entropy_from_hidden(
    model,
    hidden_states,
    labels,
    temperature=1.0,
    calculate_entropy=True,
    logits_compute_from_fp32_inputs=False,
    logits_compute_in_fp32=False,
):
    # `none` mode: manifest the full logits, then compute logprobs/entropy in one shot. (Also reused per-shard
    # by TiledLogProbEntropy in `memory` mode, where it is called on tiled hidden_states so the full logits
    # aren't manifested.)
    tname_e2e = timers.start("logprob: tiled_logprobs_entropy_from_hidden e2e")

    logits = lm_head_logits(
        model,
        hidden_states,
        temperature,
        logits_compute_from_fp32_inputs=logits_compute_from_fp32_inputs,
        logits_compute_in_fp32=logits_compute_in_fp32,
    )

    batch_dim = logits.shape[:-1]
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1)

    logprobs, entropy = logprobs_entropy_from_flat_logits(flat_logits, flat_labels, calculate_entropy)
    logprobs = logprobs.view(*batch_dim)
    if entropy is not None:
        entropy = entropy.view(*batch_dim)

    timers.stop_and_print_elapsed(tname_e2e)

    return logprobs, entropy


def chunked_logprobs_entropy_from_hidden(
    model,
    hidden_states,
    labels,
    temperature=1.0,
    calculate_entropy=True,
    peak_mem_gib=4.0,
    logits_compute_from_fp32_inputs=False,
    logits_compute_in_fp32=False,
):
    """`compute` logits-optimization mode.

    Manifests the full logits once (a single ``model.lm_head`` over all tokens)
    and then runs the softmax/entropy follow-up in chunks along the token
    dimension, so the full-size follow-up intermediates (``probs`` /
    ``log_softmax``, each as large as the logits) are never materialized at once.
    Each chunk's follow-up working set is bounded by ``peak_mem_gib`` GiB
    (arctic_rl.train.logits.optimization_peak_mem_size_in_gib).
    Memory cost: the full logits tensor, once. Compute cost: a Python loop over
    token chunks.

    Contrast with the other modes:
      * ``none``   -> :func:`tiled_logprobs_entropy_from_hidden`:
                      full logits + full-size follow-up intermediates.
      * ``memory`` -> :class:`TiledLogProbEntropy`: logits never fully manifested,
                      at the cost of an extra forward replay in backward.
    """
    tname_e2e = timers.start("logprob: chunked_logprobs_entropy_from_hidden e2e")

    logits = lm_head_logits(
        model,
        hidden_states,
        temperature,
        logits_compute_from_fp32_inputs=logits_compute_from_fp32_inputs,
        logits_compute_in_fp32=logits_compute_in_fp32,
    )

    batch_dim = logits.shape[:-1]
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1)

    chunk_size = logits_chunk_rows(flat_logits.shape[-1], peak_mem_gib)

    logprobs_chunks = []
    entropy_chunks = [] if calculate_entropy else None
    for start in range(0, flat_logits.shape[0], chunk_size):
        end = min(start + chunk_size, flat_logits.shape[0])
        logprobs_chunk, entropy_chunk = logprobs_entropy_from_flat_logits(
            flat_logits[start:end], flat_labels[start:end], calculate_entropy
        )
        logprobs_chunks.append(logprobs_chunk)
        if calculate_entropy:
            entropy_chunks.append(entropy_chunk)

    logprobs = torch.cat(logprobs_chunks, dim=0).view(*batch_dim)
    entropy = torch.cat(entropy_chunks, dim=0).view(*batch_dim) if calculate_entropy else None

    timers.stop_and_print_elapsed(tname_e2e)

    return logprobs, entropy


class TiledLogProbEntropy(torch.autograd.Function):
    """
    TiledLogProbEntropy implementation using gradient hooks (the grad hooks were copied from Axolotl). This has been adapted from TiledMLP in Deepspeed.
    """

    @staticmethod
    def forward(
        ctx,
        fn,
        model,
        hidden_states,
        labels,
        temperature,
        calculate_entropy,
        shards,
        compute_params,
        defer_compute_params_to_outer_graph,
    ) -> torch.Tensor:

        # don't store anything for bwd if this is a torch.no_grad forward
        if hidden_states.requires_grad:
            ctx.fn = fn
            ctx.model = model
            ctx.shards = shards
            ctx.compute_params = [p for p in compute_params if p.requires_grad]
            ctx.defer_compute_params_to_outer_graph = defer_compute_params_to_outer_graph
            ctx.temperature = temperature
            ctx.calculate_entropy = calculate_entropy
            ctx.save_for_backward(hidden_states, labels)

        hidden_states_shards = list(torch.chunk(hidden_states, chunks=shards, dim=0))
        labels_shards = list(torch.chunk(labels, chunks=shards, dim=0))

        with torch.no_grad():
            logprobs_shards, entropy_shards = list(
                zip(
                    *[
                        fn(model, hidden_states_shards[idx], labels_shards[idx], temperature, calculate_entropy)
                        for idx in range(shards)
                    ]
                )
            )

        if calculate_entropy:
            entropy = torch.cat(entropy_shards, dim=0)
            # pr(f"{entropy.shape=}")
        else:
            entropy = None

        logprobs = torch.cat(logprobs_shards, dim=0)

        return logprobs, entropy

    @staticmethod
    def backward(ctx, *grads) -> torch.Tensor:
        fn = ctx.fn
        (hidden_states, labels) = ctx.saved_tensors
        model = ctx.model
        shards = ctx.shards
        compute_params = ctx.compute_params
        defer_compute_params_to_outer_graph = ctx.defer_compute_params_to_outer_graph

        temperature = ctx.temperature
        calculate_entropy = ctx.calculate_entropy

        hs = hidden_states

        hs_requires_grad = hs.requires_grad
        hs = hs.detach()
        hs.requires_grad_(hs_requires_grad)

        logprobs_grads, entropy_grads = grads

        hs_grad = torch.zeros_like(hs)

        # return (None, None, hs_grad, None, None, None, None, None)

        hs_shards = list(torch.chunk(hs, chunks=shards, dim=0))
        labels_shards = list(torch.chunk(labels, chunks=shards, dim=0))

        # not using GradientAccumulator since it's not needed under deepspeed (needed for ddp/fsdp, so leaving the code here, but commented out)
        # Create a gradient accumulator for parameters
        # grad_accumulator = GradientAccumulator(compute_params, shards, dtype=hs.dtype)

        labels_step = labels_shards[0].shape[0]
        shard_step = hs_shards[0].numel()
        for i, hs_shard in enumerate(hs_shards):
            # DeepSpeed ZeRO 1/2 reduces trainable params from autograd hooks. A tiled replay would fire that
            # hook once per tile, so mirror DeepSpeed's tiled-module convention: suppress non-final tiles and
            # let the final tile reduce the fully accumulated grad. Tied heads are special because the same
            # storage also receives the input-embedding gradient later in the outer graph, so the lm-head
            # replay stays suppressed and the outer embedding hook owns the single reduction.
            if compute_params:
                grad_is_ready = False if defer_compute_params_to_outer_graph else i + 1 == len(hs_shards)
                for param in compute_params:
                    param.ds_grad_is_ready = grad_is_ready

            hs_shard.requires_grad_(hs_requires_grad)

            shard_offset = i * shard_step
            hs_shard.grad = hs_grad.view(-1).narrow(0, shard_offset, hs_shard.numel()).view_as(hs_shard)

            # Install hooks for this shard
            # is_last_shard = i + 1 == shards
            # grad_accumulator.install_hooks(is_last_shard)

            with torch.enable_grad():
                logprobs_shard, entropy_shard = fn(model, hs_shard, labels_shards[i], temperature, calculate_entropy)

            incoming_grad_shards = []
            tensors = []
            if entropy_shard is not None:
                tensors += [entropy_shard]
                incoming_grad_shards += [
                    (
                        entropy_grads.view(-1)
                        .narrow(0, i * labels_step, labels_shards[i].shape[0])
                        .view(labels_shards[i].shape[0])
                    )
                ]

            tensors += [logprobs_shard]
            incoming_grad_shards += [
                (
                    logprobs_grads.view(-1)
                    .narrow(0, i * labels_step, labels_shards[i].shape[0])
                    .view(labels_shards[i].shape[0])
                )
            ]

            torch.autograd.backward(tensors, incoming_grad_shards)

        if defer_compute_params_to_outer_graph:
            for param in compute_params:
                param.ds_grad_is_ready = True

        # Clean up hooks
        # grad_accumulator.cleanup()
        # del grad_accumulator

        return (
            None,
            None,
            hs_grad,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def memory_logprobs_entropy_from_hidden(
    model,
    hidden_states,
    labels,
    temperature=1.0,
    calculate_entropy=False,
    peak_mem_gib=4.0,
    logits_compute_in_fp32=False,
    sync_shards=True,
):
    """`memory` logits-optimization mode over a forward that returned hidden states.

    ``hidden_states`` is ``[..., H]`` and ``labels`` has its leading shape. Returns ``[N]`` log-probs and entropy
    (``None`` unless requested) for ``N`` flattened positions, reshaped by the caller. The full ``[N, V]`` logits are
    never built: :class:`TiledLogProbEntropy` projects one tile at a time and replays each tile in backward.

    Every rank must run the same number of tiles, because under ZeRO-3 each tile gathers the lm-head weights.
    ``sync_shards`` takes the maximum tile count over the process group when one is running.
    """
    from functools import partial

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_labels = labels.reshape(-1)
    chunk_rows = logits_chunk_rows(model.config.vocab_size, peak_mem_gib)
    num_shards = max(1, -(-flat_hidden.shape[0] // chunk_rows))
    if sync_shards and torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() > 1:
            local = torch.tensor(num_shards, dtype=torch.long, device=flat_hidden.device)
            torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.MAX)
            num_shards = int(local.item())
    compute_params, defer_compute_params_to_outer_graph = deepspeed_lm_head_compute_params(model)
    return TiledLogProbEntropy.apply(
        partial(tiled_logprobs_entropy_from_hidden, logits_compute_in_fp32=logits_compute_in_fp32),
        model,
        flat_hidden,
        flat_labels,
        temperature,
        calculate_entropy,
        num_shards,
        compute_params,
        defer_compute_params_to_outer_graph,
    )
