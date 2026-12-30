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
"""Chunked LM-head logprobs and FP32 LM-head projection.

These two transforms reduce memory and improve precision around the final
``hidden @ lm_head_weight.T`` projection used to compute per-token logprobs:

* The full logits tensor for a backbone output is ``[B, S, V]``, which for
  large ``V`` (e.g. 150k) dominates activation memory. Materializing it in
  ``token_chunk_size x vocab_chunk_size`` tiles keeps peak memory bounded
  while still producing exact per-token logprobs via an online (streaming)
  log-sum-exp over the vocab tiles.
* Casting the final projection to fp32 avoids low-precision noise in
  ``log(softmax(logits))`` (and its gradient), which matters for stable RL
  grad-log-prob updates.

Public API:

* :func:`enable_fp32_lm_head` — monkey-patch ``model.lm_head.forward`` to
  upcast hidden states, weights, and bias to fp32 before the projection, and,
  on a Liger-patched model, set its fused loss to accumulate in fp32.
* :func:`enable_chunked_lm_head_logprobs` — install a ``dss_compute_logprobs``
  branch on ``model.forward`` that runs the backbone once and computes
  per-token logprobs via tiled matmuls instead of materializing full logits.
* :func:`chunked_lm_head_logprobs` — the underlying tiled-matmul logprob
  function, exposed for direct invocation and testing.

The chunked autograd Function is built lazily on first use so this module's
top-level import stays torch-free.
"""

from __future__ import annotations

import functools
import sys
import types
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from arctic_platform.model.implementations.gpu.action_masks import action_masks_to_lm_head
from arctic_platform.model.implementations.gpu.action_masks import apply_lm_head_action_masks_
from arctic_platform.model.implementations.gpu.action_masks import filter_lm_head_action_masks
from arctic_platform.model.implementations.gpu.action_masks import slice_action_masks_for_logits_to_keep
from arctic_platform.model.implementations.gpu.action_masks import slice_lm_head_action_masks
from arctic_platform.model.implementations.gpu.action_masks import validate_action_mask_targets
from arctic_platform.model.implementations.gpu.packing import IGNORE_INDEX

# Vocabulary index the ignore-index sentinel is scored at. Any index in ``[0, vocab_size)`` would do: the
# substitute only has to be gatherable from some vocab tile, since callers exclude ignored positions from the
# loss and :func:`filter_lm_head_action_masks` drops the constraints recorded at them.
IGNORE_INDEX_SUBSTITUTE = 0


def safe_chunked_labels(labels):
    """Map ``IGNORE_INDEX`` onto a scoreable vocabulary index, and report which positions carried it.

    Returns the substituted labels and a boolean mask of the positions that carried the sentinel.

    The tiled forward gathers a position's target logit only from the vocab tile that contains its label, so a
    label outside ``[0, vocab_size)`` is gathered from no tile and the position keeps the zero its target logit
    was initialized to. It is then reported as ``-softplus(logsumexp(logits))``, which is finite but is not the
    log-probability of any token.

    Any other out-of-range label is a caller error rather than a position to substitute, and
    :func:`validate_lm_head_targets` is what rejects it. That check runs on the host before the labels reach
    here, so nothing in this function reads them back from the device.
    """
    import torch

    ignore_mask = labels == IGNORE_INDEX
    substitute = labels.new_full((), IGNORE_INDEX_SUBSTITUTE)
    return torch.where(ignore_mask, substitute, labels).contiguous(), ignore_mask.contiguous()


_VALIDATED_TARGETS_ATTR = "_ap_validated_lm_head_vocab_size"


def mark_lm_head_targets_validated(labels, *, vocab_size: int):
    """Mark a tensor whose ids were checked on CPU before transfer."""
    setattr(labels, _VALIDATED_TARGETS_ATTR, int(vocab_size))
    return labels


def inherit_lm_head_target_validation(source, transformed):
    """Carry CPU validation metadata through a view or shape transform of the same target ids."""
    vocab_size = getattr(source, _VALIDATED_TARGETS_ATTR, None)
    if vocab_size is not None:
        mark_lm_head_targets_validated(transformed, vocab_size=vocab_size)
    return transformed


def validated_lm_head_targets_to(labels, *, device, vocab_size: int):
    """Validate recoverably on CPU, transfer, and mark the device tensor for the chunked head."""
    if labels.device.type != "cpu":
        raise ValueError("LM-head targets must be validated before their first device transfer")
    validate_lm_head_targets(labels, vocab_size=vocab_size)
    return mark_lm_head_targets_validated(labels.to(device), vocab_size=vocab_size)


def validate_lm_head_targets(labels_flat, *, vocab_size: int) -> None:
    """Reject targets that no vocabulary tile can claim, for any chunked LM head.

    A chunked head reads each token's target logit out of the tile that covers it, selected with
    ``(labels >= vocab_start) & (labels < vocab_end)``. A label outside ``[0, vocab_size)`` matches no tile,
    so that token's target logit keeps the zero it was initialized with: a finite logprob, a finite gradient,
    and nothing to distinguish it from a token the head really scored. Unfused cross-entropy raises on the
    same input, and a head that silently trains on it is the more dangerous of the two.

    ``IGNORE_INDEX`` is the one value allowed through: SFT marks the positions it does not train with it and
    masks them out of the loss, so those tokens are expected to carry a meaningless logprob.
    """
    import torch

    from arctic_platform.model.implementations.gpu.packing import IGNORE_INDEX

    if labels_flat.dtype == torch.bool or labels_flat.is_floating_point() or labels_flat.is_complex():
        raise ValueError(f"chunked LM-head targets must have an integer dtype, got {labels_flat.dtype}")
    if getattr(labels_flat, _VALIDATED_TARGETS_ATTR, None) == int(vocab_size):
        return
    # Direct callers can still hand the public helper a device tensor. Copy it back and raise recoverably;
    # production validates before transfer and reaches the marker fast path above, so valid requests do not
    # pay this synchronization and malformed requests cannot poison the long-lived CUDA context.
    labels_for_validation = labels_flat.detach().cpu() if labels_flat.device.type != "cpu" else labels_flat
    invalid_targets = (labels_for_validation != IGNORE_INDEX) & (
        (labels_for_validation < 0) | (labels_for_validation >= vocab_size)
    )
    if bool(invalid_targets.any().item()):
        first_invalid = int(labels_for_validation[invalid_targets][0].item())
        raise ValueError(
            f"chunked LM-head target {first_invalid} is outside the vocabulary [0, {vocab_size}); "
            f"only IGNORE_INDEX ({IGNORE_INDEX}) may lie outside it"
        )


def _is_peft_lora_linear(module) -> bool:
    """Return whether ``module`` is a PEFT LoRA linear wrapper with adapter tables."""
    return (
        hasattr(module, "lora_A")
        and hasattr(module, "lora_B")
        and hasattr(module, "active_adapters")
        and hasattr(module, "scaling")
        and hasattr(module, "lora_dropout")
        and (hasattr(module, "get_base_layer") or hasattr(module, "base_layer"))
    )


def active_lm_head_lora_parameters(lm_head) -> tuple[torch.Tensor, ...]:
    """Return active unmerged LoRA parameter tensors on ``lm_head`` (empty if none)."""
    if not _is_peft_lora_linear(lm_head):
        return ()
    if getattr(lm_head, "disable_adapters", False) or getattr(lm_head, "merged", False):
        return ()
    params: list[torch.Tensor] = []
    for active_adapter in lm_head.active_adapters:
        if active_adapter not in lm_head.lora_A or active_adapter not in lm_head.lora_B:
            continue
        lora_a = lm_head.lora_A[active_adapter]
        lora_b = lm_head.lora_B[active_adapter]
        params.append(lora_a.weight)
        params.append(lora_b.weight)
        if getattr(lora_b, "bias", None) is not None:
            params.append(lora_b.bias)
    return tuple(params)


def extract_lm_head_lora_terms(lm_head, hidden_flat, *, vocab_limit: int | None = None):
    """Extract base ``(weight, bias)`` and active low-rank ``((z, B), ...)`` terms from ``lm_head``.

    For each active unmerged LoRA adapter, ``z = lora_A(dropout(x)) * scaling`` has shape ``[N, r]`` and
    ``B = lora_B.weight[:vocab_limit]`` has shape ``[V, r]``. Computing ``z`` once outside the chunked autograd
    ``Function`` keeps a single dropout mask across forward and backward and delegates ``lora_A`` / ``hidden``
    gradients to standard PyTorch autograd, while letting the chunked kernel compute ``z @ B.T`` per tile without
    ever materializing ``[N, V]`` logits or ``[V, H]`` adapter deltas.
    """
    if not _is_peft_lora_linear(lm_head):
        weight = lm_head.weight[:vocab_limit] if vocab_limit is not None else lm_head.weight
        bias = getattr(lm_head, "bias", None)
        if bias is not None and vocab_limit is not None:
            bias = bias[:vocab_limit]
        return weight, bias, ()

    base_layer = lm_head.get_base_layer() if hasattr(lm_head, "get_base_layer") else lm_head.base_layer
    base_weight = base_layer.weight[:vocab_limit] if vocab_limit is not None else base_layer.weight
    combined_bias = getattr(base_layer, "bias", None)
    if combined_bias is not None and vocab_limit is not None:
        combined_bias = combined_bias[:vocab_limit]

    if getattr(lm_head, "disable_adapters", False):
        if getattr(lm_head, "merged", False):
            lm_head.unmerge()
        return base_weight, combined_bias, ()
    if getattr(lm_head, "merged", False):
        return base_weight, combined_bias, ()

    lora_terms: list[tuple[torch.Tensor, torch.Tensor]] = []
    lora_variant = getattr(lm_head, "lora_variant", {}) or {}
    for active_adapter in lm_head.active_adapters:
        if active_adapter not in lm_head.lora_A:
            continue
        if active_adapter in lora_variant:
            raise NotImplementedError(
                f"LoRA variant for adapter {active_adapter!r} is not supported on chunked lm_head"
            )
        lora_a = lm_head.lora_A[active_adapter]
        lora_b = lm_head.lora_B[active_adapter]
        dropout = lm_head.lora_dropout[active_adapter]
        scaling = lm_head.scaling[active_adapter]
        x_lora = lm_head._cast_input_dtype(hidden_flat, lora_a.weight.dtype)
        z = lora_a(dropout(x_lora)) * scaling
        b_weight = lora_b.weight[:vocab_limit] if vocab_limit is not None else lora_b.weight
        lora_terms.append((z, b_weight))
        if getattr(lora_b, "bias", None) is not None:
            b_bias = (lora_b.bias[:vocab_limit] if vocab_limit is not None else lora_b.bias) * scaling
            combined_bias = b_bias if combined_bias is None else (combined_bias + b_bias)
    return base_weight, combined_bias, tuple(lora_terms)


# TODO: replace ``SequenceChunkedLogProbFn`` with an OSS kernel such as
# LigerFusedLinearCrossEntropy once it is a viable drop-in for DSS per-token
# logprob output.
@functools.lru_cache(maxsize=None)
def _get_sequence_chunked_logprob_fn():
    """Build (and cache) the chunked autograd Function. Defers torch import
    so this module stays import-light for callers that only need the
    enable_* helpers at config-validation time."""
    import torch

    from arctic_platform.model.implementations.gpu.grouped_lm_head import GroupedLogProbAccumulator

    def online_logsumexp_update(m, s, chunk_logits, target_rows, target_columns):
        """Streaming logsumexp over every logit but each row's target: combine
        the running ``(max, sum_exp)`` state ``(m, s)`` with a new ``[N, k]``
        chunk's logits, returning the updated state. Standard max-shift trick
        keeps every exp() in [0, 1].
        """
        chunk_m = torch.amax(chunk_logits, dim=-1)
        m_new = torch.maximum(m, chunk_m)
        exp_old = torch.where(torch.isfinite(m), torch.exp(m - m_new), torch.zeros_like(m))
        finite_chunk = torch.isfinite(chunk_logits)
        shifted = torch.where(finite_chunk, chunk_logits - m_new.unsqueeze(-1), torch.zeros_like(chunk_logits))
        chunk_exp = torch.where(finite_chunk, torch.exp(shifted), torch.zeros_like(chunk_logits))
        # A near-certain target's exp(0) = 1 would absorb the rest of the sum in fp32.
        chunk_exp[target_rows, target_columns] = 0.0
        return m_new, s * exp_old + chunk_exp.sum(dim=-1)

    def softcap_logits(logits, softcap):
        """Gemma's ``softcap * tanh(logits / softcap)``, with the ``tanh`` kept for its derivative."""
        if softcap is None:
            return logits, None
        squashed = torch.tanh(logits / softcap)
        return squashed * softcap, squashed

    class SequenceChunkedLogProbFn(torch.autograd.Function):
        """Compute ``log_softmax(softcap(hidden @ weight.T) / temperature)[label]``
        per row of ``hidden``, tiling over (token, vocab) so peak memory is
        ``O(token_chunk_size * vocab_chunk_size)`` instead of ``O(N * V)``.

        The forward caches the per-row log-partition ``logz`` for backward;
        backward then re-materializes logits tile by tile (memory-vs-time
        tradeoff) and assembles
        ``d/d(logits) = grad_logprob * (onehot(target) - softmax(logits))``.
        """

        @staticmethod
        def forward(
            ctx,
            hidden,
            weight,
            labels,
            inv_temperature,
            bias,
            token_chunk_size: int,
            vocab_chunk_size: int,
            fp32_lm_head: bool,
            action_masks=None,
            group_token_ids=None,
            softcap=None,
            *lora_flat,
        ):
            if hidden.dim() != 2 or weight.dim() != 2:
                raise ValueError(
                    f"expected hidden [N,H] and weight [V,H], got {tuple(hidden.shape)} and {tuple(weight.shape)}"
                )
            if labels.dim() != 1 or inv_temperature.dim() != 1:
                raise ValueError(
                    "expected labels [N] and inv_temperature [N], got "
                    f"{tuple(labels.shape)} and {tuple(inv_temperature.shape)}"
                )
            n_tokens, hidden_size = hidden.shape
            vocab_size = weight.shape[0]
            if not (n_tokens == labels.shape[0] == inv_temperature.shape[0]):
                raise ValueError("hidden/labels/inv_temperature N mismatch")
            if hidden_size != weight.shape[1]:
                raise ValueError("hidden/weight H mismatch")
            if token_chunk_size <= 0 or vocab_chunk_size <= 0:
                raise ValueError("chunk sizes must be positive")
            if len(lora_flat) % 2 != 0:
                raise ValueError("lora_flat must contain alternating (z, b) tensor pairs")
            lora_pairs = tuple((lora_flat[i], lora_flat[i + 1]) for i in range(0, len(lora_flat), 2))
            for z_tensor, b_tensor in lora_pairs:
                if z_tensor.dim() != 2 or b_tensor.dim() != 2:
                    raise ValueError(
                        f"expected lora (z [N,r], b [V,r]), got {tuple(z_tensor.shape)} and {tuple(b_tensor.shape)}"
                    )
                if (
                    z_tensor.shape[0] != n_tokens
                    or b_tensor.shape[0] != vocab_size
                    or z_tensor.shape[1] != b_tensor.shape[1]
                ):
                    raise ValueError(
                        f"lora shape mismatch: z={tuple(z_tensor.shape)}, b={tuple(b_tensor.shape)} "
                        f"for N={n_tokens}, V={vocab_size}"
                    )

            device = hidden.device
            labels = labels.to(torch.long)
            inv_temperature = inv_temperature.to(torch.float32)
            grouped = (
                None
                if group_token_ids is None
                else GroupedLogProbAccumulator(
                    group_token_ids,
                    inv_temperature,
                    vocab_size,
                )
            )

            logprobs = torch.empty(n_tokens, device=device, dtype=torch.float32)
            logz = torch.empty(n_tokens, device=device, dtype=torch.float32)
            others_minus_target = torch.empty(n_tokens, device=device, dtype=torch.float32)

            for start in range(0, n_tokens, token_chunk_size):
                end = min(start + token_chunk_size, n_tokens)
                hidden_chunk = hidden[start:end]
                labels_chunk = labels[start:end]
                inv_t_chunk = inv_temperature[start:end].unsqueeze(-1)
                tk = end - start

                # Running (max, sum_exp) state for the online logsumexp.
                m = torch.full((tk,), float("-inf"), device=device, dtype=torch.float32)
                s = torch.zeros(tk, device=device, dtype=torch.float32)
                # Logit at each row's target label, gathered across vocab tiles.
                target_logits = torch.zeros(tk, device=device, dtype=torch.float32)
                token_masks = slice_lm_head_action_masks(action_masks, token_start=start, token_end=end)

                for vocab_start in range(0, vocab_size, vocab_chunk_size):
                    vocab_end = min(vocab_start + vocab_chunk_size, vocab_size)
                    weight_chunk = weight[vocab_start:vocab_end]
                    if fp32_lm_head:
                        logits_chunk = hidden_chunk.float() @ weight_chunk.float().t()
                    else:
                        logits_chunk = hidden_chunk @ weight_chunk.t()
                    for z_tensor, b_tensor in lora_pairs:
                        z_chunk = z_tensor[start:end]
                        b_chunk = b_tensor[vocab_start:vocab_end]
                        if fp32_lm_head:
                            logits_chunk = logits_chunk + (z_chunk.float() @ b_chunk.float().t())
                        else:
                            logits_chunk = logits_chunk + (z_chunk.to(b_chunk.dtype) @ b_chunk.t())
                    if bias is not None:
                        bias_chunk = bias[vocab_start:vocab_end]
                        logits_chunk = logits_chunk + (
                            bias_chunk.float() if fp32_lm_head else bias_chunk.to(logits_chunk.dtype)
                        )
                    capped_logits, _ = softcap_logits(logits_chunk.to(torch.float32), softcap)
                    scaled_logits = capped_logits * inv_t_chunk
                    apply_lm_head_action_masks_(
                        scaled_logits,
                        token_masks,
                        token_start=0,
                        vocab_start=vocab_start,
                        vocab_end=vocab_end,
                    )

                    # Pick out logits at target labels that fall in this vocab tile.
                    rows = ((labels_chunk >= vocab_start) & (labels_chunk < vocab_end)).nonzero().squeeze(-1)
                    idx = (labels_chunk[rows] - vocab_start).to(torch.long)
                    target_logits[rows] = scaled_logits[rows, idx]
                    m, s = online_logsumexp_update(m, s, scaled_logits, rows, idx)
                    if grouped is not None:
                        grouped.accumulate_forward_tile(scaled_logits, start, vocab_start)

                # log_softmax(x)[t] = -softplus(logsumexp_{j != t}(x) - x[t]). The difference is formed as
                # (m - x[t]) + log(s): m - x[t] is exactly 0 when the target is the max, whereas m + log(s) would
                # round at the max logit's scale first. Cache it with logz so backward can rebuild softmax
                # without re-streaming logits.
                log_s = torch.log(s)
                others_minus_target_chunk = (m - target_logits) + log_s
                logz_chunk = torch.logaddexp(m + log_s, target_logits)
                validate_action_mask_targets(labels_chunk, token_masks, token_start=start, target_logits=target_logits)
                logz[start:end] = logz_chunk
                others_minus_target[start:end] = others_minus_target_chunk
                logprobs[start:end] = -torch.nn.functional.softplus(others_minus_target_chunk)

            # save_for_backward only takes tensors, so signal bias presence via
            # an attribute and append bias and LoRA tensors to the saved tuple.
            saved: tuple[torch.Tensor, ...] = (hidden, weight, labels, inv_temperature, logz, others_minus_target)
            if bias is not None:
                saved = saved + (bias,)
            if lora_flat:
                saved = saved + tuple(lora_flat)
            ctx.save_for_backward(*saved)
            ctx.has_bias = bias is not None
            ctx.num_lora_pairs = len(lora_pairs)
            ctx.action_masks = action_masks
            ctx.token_chunk_size = token_chunk_size
            ctx.vocab_chunk_size = vocab_chunk_size
            ctx.fp32_lm_head = fp32_lm_head
            ctx.softcap = softcap
            ctx.grouped = grouped
            if grouped is None:
                return logprobs
            return logprobs, grouped.normalized_log_probs(token_chunk_size)

        @staticmethod
        def backward(ctx, grad_logprobs, grad_group_log_probs=None):
            saved = ctx.saved_tensors
            hidden, weight, labels, inv_temperature, logz, others_minus_target = saved[:6]
            offset = 6
            bias = saved[offset] if ctx.has_bias else None
            if ctx.has_bias:
                offset += 1
            num_lora_pairs: int = ctx.num_lora_pairs
            lora_pairs = tuple((saved[offset + 2 * i], saved[offset + 2 * i + 1]) for i in range(num_lora_pairs))
            token_chunk_size: int = ctx.token_chunk_size
            vocab_chunk_size: int = ctx.vocab_chunk_size
            fp32_lm_head: bool = ctx.fp32_lm_head
            softcap = ctx.softcap
            action_masks = ctx.action_masks
            grouped = ctx.grouped

            n_tokens = hidden.shape[0]
            vocab_size = weight.shape[0]

            # Sum the tiles in fp32 even when the projection runs in bf16: a bf16 running sum rounds once per
            # tile. Skip buffers and GEMMs for frozen inputs (e.g. frozen base weight when training lm_head LoRA).
            need_hidden = ctx.needs_input_grad[0]
            need_weight = ctx.needs_input_grad[1]
            need_bias = bias is not None and ctx.needs_input_grad[4]
            need_lora_z = tuple(ctx.needs_input_grad[11 + 2 * i] for i in range(num_lora_pairs))
            need_lora_b = tuple(ctx.needs_input_grad[11 + 2 * i + 1] for i in range(num_lora_pairs))

            grad_hidden = torch.zeros_like(hidden, dtype=torch.float32) if need_hidden else None
            grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
            grad_bias = torch.zeros_like(bias, dtype=torch.float32) if need_bias else None
            grad_zs = [
                torch.zeros_like(lora_pairs[i][0], dtype=torch.float32) if need_lora_z[i] else None
                for i in range(num_lora_pairs)
            ]
            grad_bs = [
                torch.zeros_like(lora_pairs[i][1], dtype=torch.float32) if need_lora_b[i] else None
                for i in range(num_lora_pairs)
            ]

            for start in range(0, n_tokens, token_chunk_size):
                end = min(start + token_chunk_size, n_tokens)
                hidden_chunk = hidden[start:end]
                labels_chunk = labels[start:end]
                grad_chunk = grad_logprobs[start:end].to(torch.float32)
                inv_t_chunk = inv_temperature[start:end].to(torch.float32).unsqueeze(-1)
                logz_chunk = logz[start:end]
                token_masks = slice_lm_head_action_masks(action_masks, token_start=start, token_end=end)
                normalizer_gradients = grad_chunk
                group_gradient_state = None
                if grouped is not None:
                    if grad_group_log_probs is None:
                        grad_group_log_probs = torch.zeros_like(grouped.groups)
                    normalizer_gradients, group_gradient_state = grouped.combine_output_gradients(
                        grad_chunk, grad_group_log_probs, start, end
                    )

                for vocab_start in range(0, vocab_size, vocab_chunk_size):
                    vocab_end = min(vocab_start + vocab_chunk_size, vocab_size)
                    weight_chunk = weight[vocab_start:vocab_end]
                    h_proj = hidden_chunk.float() if fp32_lm_head else hidden_chunk
                    w_proj = weight_chunk.float() if fp32_lm_head else weight_chunk
                    logits_chunk = h_proj @ w_proj.t()
                    for z_tensor, b_tensor in lora_pairs:
                        z_chunk = z_tensor[start:end]
                        b_chunk = b_tensor[vocab_start:vocab_end]
                        if fp32_lm_head:
                            logits_chunk = logits_chunk + (z_chunk.float() @ b_chunk.float().t())
                        else:
                            logits_chunk = logits_chunk + (z_chunk.to(b_chunk.dtype) @ b_chunk.t())
                    if bias is not None:
                        bias_chunk = bias[vocab_start:vocab_end]
                        logits_chunk = logits_chunk + (
                            bias_chunk.float() if fp32_lm_head else bias_chunk.to(logits_chunk.dtype)
                        )
                    capped_logits, squashed = softcap_logits(logits_chunk.to(torch.float32), softcap)
                    scaled_logits = capped_logits * inv_t_chunk
                    apply_lm_head_action_masks_(
                        scaled_logits,
                        token_masks,
                        token_start=0,
                        vocab_start=vocab_start,
                        vocab_end=vocab_end,
                    )
                    # softmax(scaled) recovered from cached logz; this is the
                    # memory-vs-time tradeoff (recompute logits, skip storing).
                    probs = torch.exp(scaled_logits - logz_chunk.unsqueeze(-1))

                    # d log_softmax(z)[t] / d z = onehot(t) - softmax(z).
                    grad_logits = (-normalizer_gradients).unsqueeze(-1) * probs
                    rows = ((labels_chunk >= vocab_start) & (labels_chunk < vocab_end)).nonzero().squeeze(-1)
                    idx = (labels_chunk[rows] - vocab_start).to(torch.long)
                    # At the target, 1 - softmax = sigmoid(logsumexp_{j != t} - z[t]), which stays nonzero
                    # where 1 - exp(z[t] - logz) rounds to 0.
                    target_complement = torch.sigmoid(others_minus_target[start:end][rows])
                    grad_logits[rows, idx] = (
                        grad_chunk[rows] * target_complement
                        - (normalizer_gradients - grad_chunk)[rows] * probs[rows, idx]
                    )
                    if grouped is not None:
                        grouped.add_group_gradients_to_tile(
                            grad_logits,
                            scaled_logits,
                            group_gradient_state,
                            vocab_start,
                        )
                    # Chain rule for temperature scaling: scaled = logits * inv_t.
                    grad_logits = grad_logits * inv_t_chunk
                    if squashed is not None:
                        grad_logits = grad_logits * (1 - squashed * squashed)

                    if need_hidden or need_weight:
                        grad_logits_proj = grad_logits.to(w_proj.dtype)
                        if need_hidden:
                            assert grad_hidden is not None
                            grad_hidden[start:end].add_(grad_logits_proj @ w_proj)
                        if need_weight:
                            assert grad_weight is not None
                            grad_weight[vocab_start:vocab_end].add_(grad_logits_proj.t() @ h_proj)
                    if grad_bias is not None:
                        grad_bias[vocab_start:vocab_end].add_(grad_logits.sum(dim=0))
                    for i, (z_tensor, b_tensor) in enumerate(lora_pairs):
                        if not (need_lora_z[i] or need_lora_b[i]):
                            continue
                        z_chunk = z_tensor[start:end]
                        b_chunk = b_tensor[vocab_start:vocab_end]
                        b_proj = b_chunk.float() if fp32_lm_head else b_chunk
                        z_proj = z_chunk.float() if fp32_lm_head else z_chunk.to(b_proj.dtype)
                        grad_logits_lora = (
                            grad_logits
                            if (fp32_lm_head or b_proj.dtype == torch.float32)
                            else grad_logits.to(b_proj.dtype)
                        )
                        if need_lora_z[i]:
                            assert grad_zs[i] is not None
                            grad_zs[i][start:end].add_(grad_logits_lora @ b_proj)
                        if need_lora_b[i]:
                            assert grad_bs[i] is not None
                            grad_bs[i][vocab_start:vocab_end].add_(grad_logits_lora.t() @ z_proj)

            grad_lora: list[torch.Tensor | None] = []
            for i, (z_tensor, b_tensor) in enumerate(lora_pairs):
                grad_lora.append(grad_zs[i].to(z_tensor.dtype) if grad_zs[i] is not None else None)
                grad_lora.append(grad_bs[i].to(b_tensor.dtype) if grad_bs[i] is not None else None)

            return (
                grad_hidden.to(hidden.dtype) if grad_hidden is not None else None,
                grad_weight.to(weight.dtype) if grad_weight is not None else None,
                None,
                None,
                grad_bias.to(bias.dtype) if grad_bias is not None else None,
                None,
                None,
                None,
                None,
                None,
                None,
                *grad_lora,
            )

    return SequenceChunkedLogProbFn


def inv_temperature_for_tokens(temperature, batch_size: int, seq_len: int, device) -> torch.Tensor:
    """Reciprocal temperature as float32 ``[B * S]``.

    A missing value, a Python number, or a one-element tensor is broadcast.
    A ``[B, S]`` or ``[B * S]`` tensor is kept so direct kernel tests can pass
    a real per-token scale. Zero is treated as 1, matching the previous heads.
    """
    import torch

    n_tokens = batch_size * seq_len

    def broadcast(value: float) -> torch.Tensor:
        if value == 0.0:
            value = 1.0
        return torch.full((n_tokens,), 1.0 / value, device=device, dtype=torch.float32)

    if temperature is None:
        return torch.ones(n_tokens, device=device, dtype=torch.float32)
    if isinstance(temperature, bool):
        raise ValueError("temperature must be a real scalar or a [B, S] tensor, not bool")
    if not torch.is_tensor(temperature):
        if isinstance(temperature, (int, float)):
            return broadcast(float(temperature))
        raise ValueError(f"temperature must be a real scalar or a [B, S] tensor; got {type(temperature).__name__}")
    if temperature.numel() == 1:
        return broadcast(float(temperature.detach().to(dtype=torch.float64).reshape(()).item()))
    if temperature.shape == (batch_size, seq_len) or temperature.shape == (n_tokens,):
        flat = temperature.to(device=device, dtype=torch.float32).reshape(n_tokens)
        return flat.masked_fill(flat == 0, 1.0).reciprocal().contiguous()
    raise ValueError(
        f"temperature shape {tuple(temperature.shape)} is incompatible with "
        f"hidden states shape [{batch_size}, {seq_len}, *]"
    )


def slice_temperature_for_logits_to_keep(temperature, slice_indices):
    """Narrow a ``[B, S]`` temperature to the columns ``logits_to_keep`` scores.

    A scalar has no sequence axis, so it is returned unchanged.
    """
    import torch

    if torch.is_tensor(temperature) and temperature.ndim >= 2:
        return temperature[:, slice_indices]
    return temperature


def _coerce_BS_shape(name: str, t, batch_size: int, seq_len: int):
    """Reshape ``t`` to ``[B, S]`` if its element count matches, else error."""
    if t.shape == (batch_size, seq_len):
        return t
    if t.numel() != batch_size * seq_len:
        raise ValueError(
            f"{name} shape {tuple(t.shape)} is incompatible with hidden states shape [{batch_size}, {seq_len}, *]"
        )
    return t.reshape(batch_size, seq_len)


def _coerce_BSG_shape(name: str, tensor, batch_size: int, seq_len: int):
    """Reshape candidate ids to ``[B, S, M]`` while preserving their width."""
    positions = batch_size * seq_len
    if tensor.ndim >= 3 and tuple(tensor.shape[:2]) == (batch_size, seq_len):
        return tensor.reshape(batch_size, seq_len, -1)
    if tensor.ndim < 2 or positions == 0 or tensor.numel() % positions:
        raise ValueError(
            f"{name} shape {tuple(tensor.shape)} must provide the same candidate "
            f"width for hidden states [{batch_size}, {seq_len}, *]"
        )
    return tensor.reshape(batch_size, seq_len, -1)


def chunked_lm_head_logprobs(
    hidden_states,
    weight,
    labels,
    *,
    bias=None,
    temperature=None,
    token_chunk_size: int,
    vocab_chunk_size: int,
    fp32_lm_head: bool,
    action_masks=None,
    group_token_ids=None,
    softcap: float | None = None,
    lora_terms=(),
):
    """Per-token and optional grouped log probabilities via tiled matmuls.

    Flattens ``[B, S, *]`` to ``[B*S, *]`` so the autograd Function can iterate
    a 1-D token axis. When ``group_token_ids`` is present, returns
    ``(logprobs [B,S], group_log_probs [B,S,M+1])``. ``softcap`` applies
    Gemma's ``final_logit_softcapping`` to the logits before temperature.
    ``lora_terms`` is an optional sequence of ``(z [B*S, r], B [V, r])`` pairs
    from active unmerged LoRA adapters on ``lm_head``.
    """
    import torch

    from arctic_platform.model.implementations.gpu.grouped_lm_head import prepare_group_temperature

    if hidden_states.dim() != 3:
        raise ValueError(f"expected hidden_states [B,S,H], got {tuple(hidden_states.shape)}")
    if labels is None:
        raise ValueError("chunked LM-head logprobs require labels")

    batch_size, seq_len, hidden_size = hidden_states.shape
    n_tokens = batch_size * seq_len
    validate_lm_head_targets(labels, vocab_size=int(weight.shape[0]))
    labels = _coerce_BS_shape("labels", labels.to(hidden_states.device), batch_size, seq_len)
    if group_token_ids is not None:
        group_token_ids = _coerce_BSG_shape(
            "group_token_ids",
            group_token_ids,
            batch_size,
            seq_len,
        )
        temperature = prepare_group_temperature(
            temperature,
            token_shape=(batch_size, seq_len),
            device=hidden_states.device,
        )

    hidden_flat = hidden_states.reshape(n_tokens, hidden_size).contiguous()
    labels_flat, ignore_mask = safe_chunked_labels(labels.reshape(n_tokens).to(torch.long))
    lm_head_action_masks = filter_lm_head_action_masks(
        action_masks_to_lm_head(action_masks, device=hidden_states.device), ~ignore_mask
    )

    inv_temperature = inv_temperature_for_tokens(temperature, batch_size, seq_len, hidden_states.device)
    flat_lora_args = []
    for z_tensor, b_tensor in lora_terms:
        flat_lora_args.append(z_tensor.reshape(n_tokens, -1).contiguous())
        flat_lora_args.append(b_tensor)

    fn = _get_sequence_chunked_logprob_fn()
    outputs = fn.apply(
        hidden_flat,
        weight,
        labels_flat,
        inv_temperature,
        bias,
        int(token_chunk_size),
        int(vocab_chunk_size),
        bool(fp32_lm_head),
        lm_head_action_masks,
        group_token_ids,
        float(softcap) if softcap else None,
        *flat_lora_args,
    )
    if group_token_ids is None:
        return outputs.reshape(batch_size, seq_len)
    return (
        outputs[0].reshape(batch_size, seq_len),
        outputs[1].reshape(batch_size, seq_len, -1),
    )


def enable_chunked_lm_head_logprobs(
    model,
    *,
    token_chunk_size: int,
    vocab_chunk_size: int,
    fp32_lm_head: bool,
) -> None:
    """Install a chunked-logprob branch on ``model.forward``.

    The patched forward keeps default-arg behavior unchanged (delegates to
    the original ``forward``), and only switches into chunked-logprob mode
    when the caller passes ``dss_compute_logprobs=True``. That lets us share
    the same ``HF AutoModelForCausalLM`` instance for both training loss
    forward/backward and RL grad-log-prob passes.
    """
    if getattr(model, "lm_head", None) is None:
        raise ValueError("fused_lm_head_token_chunk_size requires model.lm_head")
    if getattr(model, "model", None) is None:
        raise ValueError("fused_lm_head_token_chunk_size requires model.model")
    if token_chunk_size <= 0:
        raise ValueError("fused_lm_head_token_chunk_size must be positive")
    if vocab_chunk_size <= 0:
        raise ValueError("fused_lm_head_vocab_chunk_size must be positive")

    # Re-enabling on an already-patched model just updates the chunk sizes;
    # avoids stacking wrappers if a job is reconfigured.
    if getattr(model, "_dss_chunked_lm_head_logprobs", False):
        model._dss_chunked_lm_head_token_chunk_size = int(token_chunk_size)
        model._dss_chunked_lm_head_vocab_chunk_size = int(vocab_chunk_size)
        model._dss_chunked_lm_head_fp32 = bool(fp32_lm_head)
        return

    old_forward = model.forward

    def dss_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        logits_to_keep: int = 0,
        temperature=None,
        action_masks=None,
        dss_compute_logprobs: bool = False,
        group_token_ids=None,
        **kwargs,
    ):
        import torch

        if not dss_compute_logprobs:
            # ``logits_to_keep`` is either an int count of trailing positions or a tensor of column indices,
            # so it cannot be put in a truth test: a multi-element tensor raises, and a one-element one answers
            # about the index it holds rather than about whether a selection was asked for. Only the int form
            # carries "0 means keep everything", which is the sole reason the argument is ever dropped here.
            if isinstance(logits_to_keep, int):
                if logits_to_keep:
                    kwargs["logits_to_keep"] = logits_to_keep
            elif logits_to_keep is not None:
                kwargs["logits_to_keep"] = logits_to_keep
            return old_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )

        # Labels are the caller's to supply, and cannot be reconstructed here. This forward sees one ``[B, S]``
        # tensor and cannot tell a whole row from a shard of one or from several packed rows, so the token that
        # follows the window's last position may not be present at all. Deriving targets from ``input_ids`` scores
        # that position against the window's own first token and returns a plausible number: wrong at one position
        # per window, with nothing to signal it. The whole row does exist before it is split, which is where
        # ``ensure_next_token_labels`` in ``dss/ray_dss/jobs/gpu/sp/data_plane.py`` builds them.
        if labels is None:
            raise ValueError(
                "dss_compute_logprobs requires labels: a next-token target cannot be reconstructed from "
                "input_ids in this forward, because the window it receives may end mid-row and the target "
                "for its last position is then a token it does not hold. Build labels on the whole row "
                "before it is split (ensure_next_token_labels in dss/ray_dss/jobs/gpu/sp/data_plane.py)."
            )

        # Run only the backbone — we explicitly skip the (full-vocab) lm_head
        # call that the default HF forward would do, since the whole point is
        # to compute logprobs without ever materializing [B, S, V] logits.
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        if labels.dim() != 2:
            labels = inherit_lm_head_target_validation(labels, labels.reshape(hidden_states.shape[:2]))
        if group_token_ids is not None:
            from arctic_platform.model.implementations.gpu.grouped_lm_head import prepare_group_temperature

            temperature = prepare_group_temperature(
                temperature,
                token_shape=tuple(hidden_states.shape[:2]),
                device=hidden_states.device,
            )
        elif torch.is_tensor(temperature) and temperature.numel() > 1 and temperature.dim() != 2:
            temperature = temperature.reshape(hidden_states.shape[:2])
        if group_token_ids is not None:
            group_token_ids = _coerce_BSG_shape(
                "group_token_ids",
                group_token_ids,
                int(hidden_states.shape[0]),
                int(hidden_states.shape[1]),
            )

        # ``logits_to_keep > 0`` is the HF convention for "only score the last
        # k tokens" (e.g. RL rollouts of length k); a 1D integer tensor names the kept columns directly.
        # Action-mask positions index the full sequence, so they have to move into the kept columns' space
        # before the hidden states and labels are narrowed to it.
        action_masks = slice_action_masks_for_logits_to_keep(
            action_masks,
            batch_size=int(hidden_states.shape[0]),
            original_seq_len=int(hidden_states.shape[1]),
            logits_to_keep=logits_to_keep,
        )
        if isinstance(logits_to_keep, int):
            slice_indices = slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
        else:
            slice_indices = logits_to_keep
        hidden_states = hidden_states[:, slice_indices, :]
        labels = inherit_lm_head_target_validation(labels, labels[:, slice_indices])
        temperature = slice_temperature_for_logits_to_keep(temperature, slice_indices)
        if group_token_ids is not None:
            group_token_ids = group_token_ids[:, slice_indices]

        base_weight, combined_bias, lora_terms = extract_lm_head_lora_terms(
            self.lm_head,
            hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous(),
        )
        outputs = {
            "logprobs": chunked_lm_head_logprobs(
                hidden_states,
                base_weight,
                labels,
                bias=combined_bias,
                temperature=temperature,
                token_chunk_size=self._dss_chunked_lm_head_token_chunk_size,
                vocab_chunk_size=self._dss_chunked_lm_head_vocab_chunk_size,
                fp32_lm_head=self._dss_chunked_lm_head_fp32,
                action_masks=action_masks,
                group_token_ids=group_token_ids,
                softcap=self._dss_chunked_lm_head_softcap,
                lora_terms=lora_terms,
            )
        }
        if group_token_ids is not None:
            outputs["logprobs"], outputs["group_log_probs"] = outputs["logprobs"]
        return outputs

    model.forward = types.MethodType(dss_forward, model)
    model._dss_chunked_lm_head_old_forward = old_forward
    model._dss_chunked_lm_head_token_chunk_size = int(token_chunk_size)
    model._dss_chunked_lm_head_vocab_chunk_size = int(vocab_chunk_size)
    model._dss_chunked_lm_head_fp32 = bool(fp32_lm_head)
    model._dss_chunked_lm_head_softcap = _final_logit_softcapping(model)
    model._dss_chunked_lm_head_logprobs = True


def _final_logit_softcapping(model) -> float | None:
    """Gemma's logit cap, which the original forward applies and the chunked branch has to as well."""
    config = getattr(model, "config", None)
    if config is None:
        return None
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    softcap = getattr(text_config, "final_logit_softcapping", None)
    return float(softcap) if softcap else None


def enable_fp32_lm_head(model) -> None:
    """Replace ``model.lm_head.forward`` with an fp32 projection.

    Hidden states, weight, and bias are upcast to fp32 before the linear so
    the resulting logits — and the softmax/logprob that follow — get fp32
    precision regardless of the model's native dtype (bf16/fp16).
    """
    import torch.nn.functional as F

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("fp32_lm_head requires model.lm_head")
    target = (
        lm_head.get_base_layer() if _is_peft_lora_linear(lm_head) and hasattr(lm_head, "get_base_layer") else lm_head
    )
    old_forward = target.forward

    def fp32_forward(self, hidden_states):
        bias = getattr(self, "bias", None)
        return F.linear(
            hidden_states.float(),
            self.weight.float(),
            bias.float() if bias is not None else None,
        )

    target.forward = types.MethodType(fp32_forward, target)
    target._dss_fp32_lm_head_old_forward = old_forward
    target._dss_fp32_lm_head = True
    lm_head._dss_fp32_lm_head = True

    liger_module = _liger_patched_module(model)
    if liger_module is not None:
        _enable_fp32_liger_fused_loss(liger_module)


def _liger_patched_module(model):
    """Return the ``liger_kernel`` module that owns ``model``'s forward, or ``None`` if Liger has not patched it.

    Liger replaces the causal-LM ``forward`` with one defined in ``liger_kernel``, so the defining module is what
    tells us whether the fused path is in play. Reading it off the instance covers both patch styles: loading
    through ``AutoLigerKernelForCausalLM`` rebinds the class attribute, while ``apply_liger_kernel_to_*(model=...)``
    rebinds only this instance.
    """
    forward = getattr(model, "forward", None)
    module_name = getattr(forward, "__module__", "") or ""
    if not module_name.startswith("liger_kernel"):
        return None
    return sys.modules.get(module_name)


def _enable_fp32_liger_fused_loss(module) -> None:
    """Make the Liger fused loss in ``module`` accumulate the lm_head gradient in fp32.

    While training with labels, a Liger-patched forward hands ``lm_head.weight`` to the fused cross-entropy
    kernel instead of calling ``lm_head.forward``, so upcasting the projection cannot reach the loss. That kernel
    derives its chunk count from the token count and by default accumulates the weight gradient in the weight's
    dtype, which makes the bf16 sum depend on how the tokens were split across calls; ``accum_dtype`` keeps the
    accumulator and each chunk's product in fp32 instead. See docs/lm_head_gradient_precision.md.
    """
    import torch

    loss_function = getattr(module, "LigerForCausalLMLoss", None)
    if loss_function is None:
        raise ValueError(
            f"fp32_lm_head cannot reach the fused loss: Liger module {module.__name__!r} exposes no "
            "LigerForCausalLMLoss to configure"
        )
    module.LigerForCausalLMLoss = functools.partial(loss_function, accum_dtype=torch.float32)
