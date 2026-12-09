from __future__ import annotations

import inspect
import types
from typing import TypedDict

import torch
import torch.nn as nn
from torch import Tensor

from arctic_platform.model.implementations.gpu.action_masks import action_masks_to_lm_head
from arctic_platform.model.implementations.gpu.action_masks import apply_lm_head_action_masks_
from arctic_platform.model.implementations.gpu.action_masks import filter_lm_head_action_masks
from arctic_platform.model.implementations.gpu.action_masks import slice_action_masks_for_logits_to_keep
from arctic_platform.model.implementations.gpu.action_masks import slice_lm_head_action_masks
from arctic_platform.model.implementations.gpu.action_masks import validate_action_mask_targets
from arctic_platform.model.implementations.gpu.grouped_lm_head import GroupedLogProbAccumulator
from arctic_platform.model.implementations.gpu.grouped_lm_head import prepare_group_temperature
from arctic_platform.model.implementations.gpu.lm_head import inherit_lm_head_target_validation
from arctic_platform.model.implementations.gpu.lm_head import inv_temperature_for_tokens
from arctic_platform.model.implementations.gpu.lm_head import safe_chunked_labels
from arctic_platform.model.implementations.gpu.lm_head import slice_temperature_for_logits_to_keep
from arctic_platform.model.implementations.gpu.lm_head import validate_lm_head_targets
from arctic_platform.model.implementations.gpu.packing import IGNORE_INDEX

from ..logging_utils import get_logger
from .moe import arm_balance_stats
from .moe import collect_balance_stats


class PrimeLmOutput(TypedDict, total=False):
    """Output from LM head - a TypedDict so pytree can find tensors for FSDP2 hooks."""

    logits: Tensor | None
    logprobs: Tensor | None
    entropy: Tensor | None
    loss: Tensor | None
    group_log_probs: Tensor | None
    moe_balance_stats: tuple[Tensor, Tensor, Tensor] | None


def _zero_lm_head_loss(hidden_states: Tensor, weight: Tensor) -> Tensor:
    hidden_zero = hidden_states.reshape(-1)[0].float() * 0.0
    weight_zero = weight.reshape(-1)[0].float() * 0.0
    return hidden_zero + weight_zero


def cast_float_and_contiguous(output: PrimeLmOutput) -> PrimeLmOutput:
    """Convert tensors in PrimeLmOutput to float and make contiguous."""

    def _float_and_contiguous(tensor: Tensor | None) -> Tensor | None:
        return tensor.float().contiguous() if tensor is not None else None

    return PrimeLmOutput(
        logits=_float_and_contiguous(output.get("logits")),
        logprobs=_float_and_contiguous(output.get("logprobs")),
        entropy=_float_and_contiguous(output.get("entropy")),
        loss=output.get("loss"),
        group_log_probs=_float_and_contiguous(output.get("group_log_probs")),
    )


class FusedOutputLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int, chunk_size: int, fp32_lm_head: bool = False):
        super().__init__(in_features, out_features, bias=False)
        self.chunk_size = chunk_size
        self.fp32_lm_head = fp32_lm_head

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
        action_masks: dict | None = None,
        dss_force_zero_loss: bool = False,
        group_token_ids: Tensor | None = None,
    ) -> PrimeLmOutput:
        if dss_force_zero_loss:
            return PrimeLmOutput(loss=_zero_lm_head_loss(hidden_states, self.weight))
        if labels is None:
            raise ValueError(
                "FusedOutputLinear requires labels: a next-token target cannot be reconstructed from the "
                "hidden states this layer receives, because the window it is given may end mid-row and "
                "the target for its last position is then a token it does not hold. Build labels on the "
                "whole row before it is split (ensure_next_token_labels in "
                "dss/ray_dss/jobs/gpu/sp/data_plane.py)."
            )
        b, s, h = hidden_states.shape
        if group_token_ids is not None:
            temperature = prepare_group_temperature(
                temperature,
                token_shape=(b, s),
                device=hidden_states.device,
            )
        validate_lm_head_targets(labels, vocab_size=int(self.weight.shape[0]))
        inv_t = inv_temperature_for_tokens(temperature, b, s, hidden_states.device)
        hidden_states = hidden_states.reshape(b * s, h).contiguous()
        labels, ignore_mask = safe_chunked_labels(labels.reshape(b * s))
        lm_head_action_masks = filter_lm_head_action_masks(
            action_masks_to_lm_head(action_masks, device=hidden_states.device), ~ignore_mask
        )

        logprobs, entropy, *group_outputs = _SequenceChunkedLogProbEntropyFn.apply(
            hidden_states,
            self.weight,
            labels,
            inv_t,
            self.chunk_size,
            self.fp32_lm_head,
            lm_head_action_masks,
            group_token_ids,
        )

        logprobs = logprobs.reshape(b, s)
        entropy = entropy.reshape(b, s)
        output = PrimeLmOutput(logprobs=logprobs, entropy=entropy)
        if group_outputs:
            output["group_log_probs"] = group_outputs[0].reshape(b, s, -1)
        return output


class VanillaOutputLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int, fp32_lm_head: bool = False):
        super().__init__(in_features, out_features, bias=False)
        self.fp32_lm_head = fp32_lm_head

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
        dss_force_zero_loss: bool = False,
    ) -> PrimeLmOutput:
        if dss_force_zero_loss:
            return PrimeLmOutput(loss=_zero_lm_head_loss(hidden_states, self.weight))
        # VanillaOutputLinear just returns logits - temperature scaling is done externally in train.py
        if self.fp32_lm_head:
            return PrimeLmOutput(logits=nn.functional.linear(hidden_states.float(), self.weight.float()))
        return PrimeLmOutput(logits=super().forward(hidden_states))


class FusedCrossEntropyOutputLinear(torch.nn.Linear):
    """Fused lm_head + cross-entropy loss using Liger kernel.

    Avoids materializing the full [N, V] logits tensor by fusing the linear
    projection with the cross-entropy loss computation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        softcap: float | None = None,
        fp32_lm_head: bool = False,
    ):
        super().__init__(in_features, out_features, bias=False)
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

        # Liger derives its chunk count from the token count and by default accumulates the weight gradient in the
        # weight's dtype, so in bf16 the same sum rounds differently depending on how the tokens are split across
        # calls: 3.7e-03 relative on a V=4096, H=512 head. accum_dtype keeps the accumulator, and each chunk's
        # product through addmm(out_dtype=float32), in fp32, which makes the sum partition-independent. Requires
        # liger_kernel >= 0.8.1; earlier versions accept accum_dtype but round each product to bf16 first, which
        # does not fix it. See docs/lm_head_gradient_precision.md.
        self.fused_ce = LigerFusedLinearCrossEntropyLoss(
            ignore_index=IGNORE_INDEX,
            reduction="mean",
            softcap=softcap,
            accum_dtype=torch.float32 if fp32_lm_head else None,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
        dss_force_zero_loss: bool = False,
    ) -> PrimeLmOutput:
        if dss_force_zero_loss:
            return PrimeLmOutput(loss=_zero_lm_head_loss(hidden_states, self.weight))
        if labels is None:
            return PrimeLmOutput(logits=super().forward(hidden_states))

        b, s, h = hidden_states.shape
        hidden_flat = hidden_states.reshape(b * s, h).contiguous()
        labels_flat = labels.reshape(b * s).contiguous()
        loss = self.fused_ce(self.weight, hidden_flat, labels_flat)
        return PrimeLmOutput(loss=loss)


class QuackFusedCrossEntropyOutputLinear(torch.nn.Linear):
    """Fused lm_head + cross-entropy loss using quack-kernels.

    Chunks the linear projection and cross-entropy computation to avoid
    materializing the full [N, V] logits tensor, using quack's optimized
    CuTe DSL kernels for CE and GEMM.
    """

    def __init__(self, in_features: int, out_features: int, chunk_size: int = 4096):
        super().__init__(in_features, out_features, bias=False)
        self.chunk_size = chunk_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
        dss_force_zero_loss: bool = False,
    ) -> PrimeLmOutput:
        if dss_force_zero_loss:
            return PrimeLmOutput(loss=_zero_lm_head_loss(hidden_states, self.weight))
        if labels is None:
            return PrimeLmOutput(logits=super().forward(hidden_states))

        from quack.linear_cross_entropy import chunked_linear_cross_entropy

        b, s, h = hidden_states.shape
        hidden_flat = hidden_states.reshape(b * s, h).contiguous()
        labels_flat = labels.reshape(b * s).contiguous()
        loss = chunked_linear_cross_entropy(
            hidden_flat,
            self.weight,
            labels_flat,
            chunk_size=self.chunk_size,
            ignore_index=IGNORE_INDEX,
            reduction="mean",
        )
        return PrimeLmOutput(loss=loss)


def _online_logsumexp_and_weighted_update(
    m: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    chunk_logits: torch.Tensor,
    target_rows: torch.Tensor,
    target_columns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chunk_m = torch.amax(chunk_logits, dim=-1)
    m_new = torch.maximum(m, chunk_m)
    exp_old = torch.where(torch.isfinite(m), torch.exp(m - m_new), torch.zeros_like(m))
    finite_chunk = torch.isfinite(chunk_logits)
    shifted = torch.where(finite_chunk, chunk_logits - m_new.unsqueeze(-1), torch.zeros_like(chunk_logits))
    chunk_exp = torch.where(finite_chunk, torch.exp(shifted), torch.zeros_like(chunk_logits))
    # Each row's target is left out of both sums: a near-certain target's exp(0) = 1 would absorb the rest in fp32.
    chunk_exp[target_rows, target_columns] = 0.0
    weighted_logits = torch.where(finite_chunk, chunk_logits, torch.zeros_like(chunk_logits))
    s_new = s * exp_old + chunk_exp.sum(dim=-1)
    t_new = t * exp_old + (chunk_exp * weighted_logits).sum(dim=-1)
    return m_new, s_new, t_new


def _fused_tiles(hidden: Tensor, fp32_lm_head: bool, action_masks, grouped) -> bool:
    """Whether the per-tile FP32 work runs as one Triton pass per tile (kernels/lm_head_logprobs.py): BF16 tiles on
    CUDA without action masks or grouped log-probs, whose extra per-tile terms stay on the PyTorch path."""
    if not hidden.is_cuda or fp32_lm_head or grouped is not None:
        return False
    if action_masks is not None and getattr(action_masks, "has_constraints", True):
        return False
    try:
        from arctic_platform.model.implementations.kernels import lm_head_logprobs  # noqa: F401
    except ImportError:
        return False
    return True


class _SequenceChunkedLogProbEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,  # [N, H]
        weight: torch.Tensor,  # [V, H]
        labels: torch.Tensor,  # [N]
        inv_temperature: torch.Tensor,  # [N]
        chunk_size: int,
        fp32_lm_head: bool,
        action_masks=None,
        group_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """
        Returns per-token logprobs and entropy by chunking over flattened sequence tokens.
        """
        assert hidden.dim() == 2, f"expected hidden [N,H], got {tuple(hidden.shape)}"
        assert weight.dim() == 2, f"expected weight [V,H], got {tuple(weight.shape)}"
        assert labels.dim() == 1, f"expected labels [N], got {tuple(labels.shape)}"
        assert inv_temperature.dim() == 1, f"expected inv_temperature [N], got {tuple(inv_temperature.shape)}"
        assert hidden.shape[0] == labels.shape[0], "hidden/labels N mismatch"
        assert hidden.shape[1] == weight.shape[1], "hidden/weight H mismatch"
        assert hidden.shape[0] == inv_temperature.shape[0], "hidden/inv_temperature N mismatch"
        assert chunk_size > 0

        device = hidden.device
        n = hidden.shape[0]
        vocab = weight.shape[0]
        vocab_chunk_size = min(vocab, 8192)
        grouped = (
            None if group_token_ids is None else GroupedLogProbAccumulator(group_token_ids, inv_temperature, vocab)
        )
        logprobs = torch.empty((n,), device=device, dtype=torch.float32)
        entropy = torch.empty((n,), device=device, dtype=torch.float32)
        logz = torch.empty((n,), device=device, dtype=torch.float32)
        others_minus_target = torch.empty((n,), device=device, dtype=torch.float32)
        fused = _fused_tiles(hidden, fp32_lm_head, action_masks, grouped)
        if fused:
            from arctic_platform.model.implementations.kernels.lm_head_logprobs import lse_tile_update_

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            hidden_chunk = hidden[start:end]
            labels_chunk = labels[start:end]
            inv_t_chunk = inv_temperature[start:end].unsqueeze(-1)
            token_count = end - start

            m = torch.full((token_count,), float("-inf"), device=device, dtype=torch.float32)
            s = torch.zeros((token_count,), device=device, dtype=torch.float32)
            t = torch.zeros((token_count,), device=device, dtype=torch.float32)
            target_logits = torch.zeros((token_count,), device=device, dtype=torch.float32)
            token_masks = slice_lm_head_action_masks(action_masks, token_start=start, token_end=end)

            for vocab_start in range(0, vocab, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab)
                weight_chunk = weight[vocab_start:vocab_end]
                if fp32_lm_head:
                    logits_chunk = hidden_chunk.float() @ weight_chunk.float().t()
                else:
                    logits_chunk = hidden_chunk @ weight_chunk.t()
                if fused:
                    # m, s, t and the target logit in one pass over the BF16 tile, without a host sync.
                    lse_tile_update_(
                        logits_chunk, labels_chunk, vocab_start, inv_temperature[start:end], m, s, t, target_logits
                    )
                    continue
                scaled_logits = logits_chunk.to(torch.float32) * inv_t_chunk
                apply_lm_head_action_masks_(
                    scaled_logits,
                    token_masks,
                    token_start=0,
                    vocab_start=vocab_start,
                    vocab_end=vocab_end,
                )

                rows = ((labels_chunk >= vocab_start) & (labels_chunk < vocab_end)).nonzero().squeeze(-1)
                idx = (labels_chunk[rows] - vocab_start).to(torch.long)
                target_logits[rows] = scaled_logits[rows, idx]
                m, s, t = _online_logsumexp_and_weighted_update(m, s, t, scaled_logits, rows, idx)
                if grouped is not None:
                    grouped.accumulate_forward_tile(scaled_logits, start, vocab_start)

            # log_softmax(x)[t] = -softplus(logsumexp_{j != t}(x) - x[t]), with the difference formed as
            # (m - x[t]) + log(s) so it is not rounded at the max logit's scale; the entropy adds the target back.
            log_s = torch.log(s)
            others_minus_target_chunk = (m - target_logits) + log_s
            logz_chunk = torch.logaddexp(m + log_s, target_logits)
            validate_action_mask_targets(labels_chunk, token_masks, token_start=start, target_logits=target_logits)
            target_exp = torch.exp(target_logits - m)
            logz[start:end] = logz_chunk
            others_minus_target[start:end] = others_minus_target_chunk
            logprobs[start:end] = -torch.nn.functional.softplus(others_minus_target_chunk)
            entropy[start:end] = logz_chunk - (t + target_exp * target_logits) / (s + target_exp)

        ctx.save_for_backward(hidden, weight, labels, inv_temperature, logz, others_minus_target)
        ctx.action_masks = action_masks
        ctx.chunk_size = chunk_size
        ctx.fp32_lm_head = fp32_lm_head
        ctx.grouped = grouped
        ctx.fused = fused

        if grouped is None:
            return logprobs, entropy
        return logprobs, entropy, grouped.normalized_log_probs(chunk_size)

    @staticmethod
    def backward(
        ctx,
        grad_logprobs: torch.Tensor,
        grad_entropy: torch.Tensor | None,
        grad_group_log_probs: torch.Tensor | None = None,
    ):
        assert grad_entropy is None or torch.all(
            grad_entropy == 0.0
        ), "Backward through entropy is not implemented in FusedOutputLinear"

        hidden, weight, labels, inv_temperature, logz, others_minus_target = ctx.saved_tensors
        action_masks = ctx.action_masks
        chunk_size: int = ctx.chunk_size
        fp32_lm_head: bool = ctx.fp32_lm_head
        grouped = ctx.grouped

        n, _ = hidden.shape
        vocab = weight.shape[0]
        vocab_chunk_size = min(vocab, 8192)

        # A frozen LM head (LoRA elsewhere) needs no weight gradient: no [vocab, hidden] buffer, no GEMM per tile.
        # Sum the tiles in fp32 even when the projection runs in bf16: a bf16 running sum rounds once per tile.
        need_hidden, need_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_hidden = torch.zeros_like(hidden, dtype=torch.float32) if need_hidden else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            hidden_chunk = hidden[start:end]
            labels_chunk = labels[start:end]
            grad_chunk = grad_logprobs[start:end].to(torch.float32)
            inv_t_chunk = inv_temperature[start:end].unsqueeze(-1)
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

            for vocab_start in range(0, vocab, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab)
                weight_chunk = weight[vocab_start:vocab_end]
                hidden_for_logits = hidden_chunk.float() if fp32_lm_head else hidden_chunk
                weight_for_logits = weight_chunk.float() if fp32_lm_head else weight_chunk
                logits_chunk = hidden_for_logits @ weight_for_logits.t()
                if ctx.fused:
                    from arctic_platform.model.implementations.kernels.lm_head_logprobs import logprob_tile_grad

                    # The same FP32 terms per element as below, read once from the BF16 tile, written once as BF16.
                    grad_logits = logprob_tile_grad(
                        logits_chunk,
                        labels_chunk,
                        vocab_start,
                        inv_temperature[start:end],
                        logz_chunk,
                        others_minus_target[start:end],
                        grad_chunk,
                        hidden.dtype,
                    )
                elif grouped is None:
                    # The same FP32 operations in the same order, in place on one tile: at 8192 x 8192 the
                    # out-of-place chain held four 256 MiB FP32 tiles at the start of backward, the step's peak.
                    grad_logits = logits_chunk.to(torch.float32).mul_(inv_t_chunk)
                    apply_lm_head_action_masks_(
                        grad_logits,
                        token_masks,
                        token_start=0,
                        vocab_start=vocab_start,
                        vocab_end=vocab_end,
                    )
                    grad_logits.sub_(logz_chunk.unsqueeze(-1)).exp_()
                    # Label term without a host sync: each row's target entry is rewritten, and rows whose label is
                    # outside this tile write back the entry they have. At the target, 1 - softmax =
                    # sigmoid(logsumexp_{j != t} - z[t]), which stays nonzero where 1 - exp(z[t] - logz) rounds to 0.
                    local = labels_chunk - vocab_start
                    in_tile = (local >= 0) & (local < vocab_end - vocab_start)
                    idx = local.clamp(0, vocab_end - vocab_start - 1).to(torch.long).unsqueeze(-1)
                    target_probs = grad_logits.gather(1, idx).squeeze(-1)
                    grad_logits.mul_((-normalizer_gradients).unsqueeze(-1))
                    target_complement = torch.sigmoid(others_minus_target[start:end])
                    target_grad = grad_chunk * target_complement - (normalizer_gradients - grad_chunk) * target_probs
                    grad_logits.scatter_(
                        1, idx, torch.where(in_tile, target_grad, grad_logits.gather(1, idx).squeeze(-1)).unsqueeze(-1)
                    )
                    grad_logits.mul_(inv_t_chunk)
                else:
                    scaled_logits = logits_chunk.to(torch.float32) * inv_t_chunk
                    apply_lm_head_action_masks_(
                        scaled_logits,
                        token_masks,
                        token_start=0,
                        vocab_start=vocab_start,
                        vocab_end=vocab_end,
                    )
                    probs = torch.exp(scaled_logits - logz_chunk.unsqueeze(-1))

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
                    grouped.add_group_gradients_to_tile(
                        grad_logits,
                        scaled_logits,
                        group_gradient_state,
                        vocab_start,
                    )
                    grad_logits = grad_logits * inv_t_chunk

                if need_hidden:
                    assert grad_hidden is not None
                    grad_logits_for_hidden = grad_logits if fp32_lm_head else grad_logits.to(hidden.dtype)
                    grad_hidden[start:end].add_(grad_logits_for_hidden @ weight_for_logits)
                if need_weight:
                    assert grad_weight is not None
                    grad_logits_for_weight = grad_logits if fp32_lm_head else grad_logits.to(weight.dtype)
                    grad_weight[vocab_start:vocab_end].add_(grad_logits_for_weight.t() @ hidden_for_logits)

        return (
            grad_hidden.to(hidden.dtype) if grad_hidden is not None else None,
            grad_weight.to(weight.dtype) if grad_weight is not None else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def inject_prime_lm_head(
    model: nn.Module,
    chunk_size: int | None = None,
    fused_cross_entropy: bool | str = False,
    fp32_lm_head: bool = False,
) -> None:
    """
    Inject a PrimeRL LM head into a model.

    This replaces the model's lm_head and overrides the forward method to use labels
    and temperature for chunked loss computation.

    Args:
        model: The model to wrap.
        chunk_size: When set to an int, uses FusedOutputLinear with sequence-token chunked
            logprob/entropy computation (for RL).
        fused_cross_entropy: Controls fused lm_head + CE loss. Accepts:
            - False: no fusion
            - True or "liger": Liger kernel fusion
            - "quack": quack-kernels fusion (chunked linear + CE with CuTe DSL kernels)
    """
    # Guards so we have nicer error messages when a non-standard model is used
    assert hasattr(model, "model"), f"model doesnt have backbone in model.model:\n{model}"
    assert isinstance(model.model, nn.Module), f"model.model is not a nn.Module: {type(model.model)}\n{model}"
    assert hasattr(model, "lm_head"), f"model doesnt have lm_head in model.lm_head:\n{model}"
    assert isinstance(model.lm_head, nn.Linear), f"model.lm_head is not a nn.Linear: {type(model.lm_head)}\n{model}"
    assert (
        not hasattr(model.lm_head, "bias") or model.lm_head.bias is None
    ), f"model.lm_head.bias is not supported: {model.lm_head}\n{model}"

    logger = get_logger()

    # Gemma-style softcapping is not supported by this shared MoE integration.
    # Fail loudly rather than silently misbehaving.
    final_logit_softcapping = getattr(model.config, "final_logit_softcapping", None)
    if final_logit_softcapping:
        if fused_cross_entropy == "quack":
            raise ValueError("quack_fused does not support Gemma logit softcapping.")
        if not fused_cross_entropy:
            raise NotImplementedError(
                "Gemma-style final_logit_softcapping is not supported by the shared MoE model "
                "integration; use fused_cross_entropy='liger'."
            )

    # Replace the lm_head with the appropriate wrapper
    old_lm_head = model.lm_head
    if fused_cross_entropy == "quack":
        if fp32_lm_head:
            raise ValueError("fp32_lm_head is not supported with fused_cross_entropy='quack'")
        logger.info("Injecting fused cross-entropy LM head (quack-kernels)")
        model.lm_head = QuackFusedCrossEntropyOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
        )
    elif fused_cross_entropy:
        logger.info(
            "Injecting fused cross-entropy LM head (Liger kernel)"
            + (" with float32 gradient accumulation" if fp32_lm_head else "")
        )
        model.lm_head = FusedCrossEntropyOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            softcap=final_logit_softcapping,
            fp32_lm_head=fp32_lm_head,
        )
    elif isinstance(chunk_size, int):
        logger.info(
            f"Injecting chunked LM head with chunk size {chunk_size}" + (" and float32 matmul" if fp32_lm_head else "")
        )
        model.lm_head = FusedOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            chunk_size=chunk_size,
            fp32_lm_head=fp32_lm_head,
        )
    else:
        logger.info("Injecting vanilla LM head" + (" with float32 matmul" if fp32_lm_head else ""))
        model.lm_head = VanillaOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            fp32_lm_head=fp32_lm_head,
        )
    model.lm_head.weight = old_lm_head.weight
    del old_lm_head

    _patch_model_forward(model)


def _patch_model_forward(model: nn.Module) -> None:
    inner_forward_parameters = inspect.signature(model.model.forward).parameters
    inner_model_accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in inner_forward_parameters.values()
    )
    inner_model_kwarg_names = frozenset(
        name
        for name, parameter in inner_forward_parameters.items()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    )

    # Patch the forward method to use the new lm_head with labels and temperature
    def new_forward(
        self: nn.Module,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        logits_to_keep: int = 0,
        temperature: torch.Tensor | None = None,
        action_masks: dict | None = None,
        dss_compute_logprobs: bool = False,
        dss_force_zero_loss: bool = False,
        use_cache: bool | None = None,
        group_token_ids: torch.Tensor | None = None,
        moe_balance_rows: tuple[torch.Tensor, int] | None = None,
        **kwargs: object,
    ) -> PrimeLmOutput:
        if use_cache not in (None, False):
            raise ValueError("use_cache=True is not supported by the custom MoE LM head")
        # For VLM with images, don't create position_ids - let model compute MRoPE internally
        is_multimodal = kwargs.get("pixel_values") is not None
        if position_ids is None and not is_multimodal:
            reference_tensor = input_ids if input_ids is not None else inputs_embeds
            if reference_tensor is None:
                raise ValueError("input_ids or inputs_embeds is required")
            position_ids = torch.arange(1, reference_tensor.shape[1] + 1, device=reference_tensor.device).unsqueeze(0)
        inner_kwargs = (
            kwargs
            if inner_model_accepts_kwargs
            else {key: value for key, value in kwargs.items() if key in inner_model_kwarg_names}
        )
        routers = (
            arm_balance_stats(self, moe_balance_rows, inner_kwargs.get("routed_experts") is not None)
            if moe_balance_rows is not None
            else ()
        )
        try:
            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                **inner_kwargs,
            )
            if routers:
                balance_stats = collect_balance_stats(routers)
        finally:
            for router in routers:
                router.balance_rows = None
                router.balance_stats.clear()
        hidden_states = outputs.last_hidden_state

        # Slice hidden states for logits_to_keep, which is either a count of trailing columns or a 1D integer
        # tensor naming the kept columns. Action-mask positions index the full sequence, so they have to move
        # into the kept columns' space before the hidden states and labels are narrowed to it.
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

        # action_masks is RL-only (chunked-logprob head); SFT/CE heads reject it, so forward only when set.
        lm_head_kwargs = {}
        if action_masks is not None:
            lm_head_kwargs["action_masks"] = action_masks
        if group_token_ids is not None and isinstance(self.lm_head, FusedOutputLinear):
            temperature = prepare_group_temperature(
                temperature,
                token_shape=tuple(hidden_states.shape[:2]),
                device=hidden_states.device,
            )
            positions = int(hidden_states.shape[0]) * int(hidden_states.shape[1])
            if group_token_ids.ndim < 2 or positions == 0 or group_token_ids.numel() % positions:
                raise ValueError(
                    f"group_token_ids shape {tuple(group_token_ids.shape)} must provide "
                    "the same candidate width at every model position"
                )
            group_token_ids = group_token_ids.reshape(int(hidden_states.shape[0]), int(hidden_states.shape[1]), -1)
            lm_head_kwargs["group_token_ids"] = group_token_ids[:, slice_indices]
        output = self.lm_head(
            hidden_states[:, slice_indices, :],
            inherit_lm_head_target_validation(labels, labels[:, slice_indices]) if labels is not None else None,
            temperature=slice_temperature_for_logits_to_keep(temperature, slice_indices),
            dss_force_zero_loss=dss_force_zero_loss,
            **lm_head_kwargs,
        )
        if routers:
            output["moe_balance_stats"] = balance_stats
        return output

    # Bind the new forward to the model
    model.forward = types.MethodType(new_forward, model)
