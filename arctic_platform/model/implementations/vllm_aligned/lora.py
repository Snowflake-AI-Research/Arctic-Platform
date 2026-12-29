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
"""PEFT LoRA adapters on the vLLM-aligned forwards, computed as vLLM serves the synced adapter.

vLLM adds an adapter's update to a projection's output in two kernels (``add_lora_linear``): the shrink ``x @ A.T``
into an fp32 ``[slices, tokens, rank]`` buffer, then the expand adding ``buffer @ B.T`` onto each output slice in place.
It holds the adapter as the weight sync delivers it: ``A`` and ``B`` cast to the model dtype, then ``B`` multiplied by
the adapter's scaling (``LoRALayerWeights.optimize``). :func:`add_lora` calls those kernels on those factors; under
``VLLM_BATCH_INVARIANT=1`` they give a token the same bits at any number of tokens, and a rank zero-padded to the
engine's ``max_lora_rank`` adds only exact zeros. The backward is the fp32 math of ``x @ A.T @ B.T`` and returns the
adapter's gradients in the dtype PEFT holds them in.
"""

from __future__ import annotations

from typing import Any

import torch

# The projections a dense Qwen3 decoder layer runs through vLLM's LoRA layers.
DENSE_TARGETS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})
# A Qwen3-MoE model's attention: PEFT puts gate_proj, up_proj and down_proj on its fused routed experts.
QWEN3_MOE_TARGETS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
# A Qwen3.5 GatedDeltaNet layer's too: vLLM packs in_proj_qkv/in_proj_z and in_proj_b/in_proj_a. On Qwen3.5-MoE the
# MLP projections are the shared expert's.
QWEN3_5_TARGETS = DENSE_TARGETS | {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"}
# A Nemotron-H model's attention, Mamba-2 in_proj and relu2 MLPs (dense and shared experts). PEFT refuses the Mamba
# out_proj and conv1d, whose weights the stock Mamba kernel reads directly.
NEMOTRON_H_TARGETS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "up_proj", "down_proj"})
# A PEFT target_parameters adapter on the routed experts: vLLM serves one on the first projection and the down
# projection together.
QWEN_MOE_EXPERT_PARAMETERS = frozenset({"experts.gate_up_proj", "experts.down_proj"})
NEMOTRON_H_EXPERT_PARAMETERS = frozenset({"experts.up_proj", "experts.down_proj"})
# Options the sampler doesn't serve: LoRA weight sync accepts only r, lora_alpha, dropout, bias and the targets
# (normalize_lora_peft_config).
_UNSERVED_OPTIONS = (
    "use_dora", "lora_bias", "modules_to_save", "rank_pattern", "alpha_pattern", "use_rslora"
)  # fmt: skip
# Rows per piece of the backward's fp32 temporaries.
_BACKWARD_ROWS = 4096


def check_peft_config(
    peft_config: dict[str, Any],
    targets: frozenset[str] = DENSE_TARGETS,
    *,
    all_linear: bool = True,
    expert_parameters: frozenset[str] | None = None,
) -> None:
    """Refuse a PEFT config whose adapter vLLM would not serve as :func:`add_lora` computes it; ``targets`` are the
    modules the model's aligned forward adds an adapter to. ``all_linear=False`` refuses ``"all-linear"``, which on
    a MoE model also adapts the router, the routed experts or the shared expert's gate. ``expert_parameters`` are the
    routed experts' ``target_parameters`` a MoE model accepts, all of them together; ``None`` refuses any."""
    if str(peft_config.get("peft_type", "")).upper() != "LORA":
        raise ValueError(f"vllm_aligned supports LoRA adapters only, got peft_type={peft_config.get('peft_type')!r}")
    if float(peft_config.get("lora_dropout") or 0.0) != 0.0:
        raise ValueError("vllm_aligned reproduces the sampler, which applies no dropout: set lora_dropout to 0")
    requested = sorted(name for name in _UNSERVED_OPTIONS if peft_config.get(name))
    if requested:
        raise ValueError(f"vllm_aligned does not support these LoRA options: {', '.join(requested)}")
    if peft_config.get("bias", "none") != "none":
        raise ValueError("vllm_aligned serves LoRA factors only: set bias='none'")
    target_parameters = peft_config.get("target_parameters") or []
    if target_parameters and expert_parameters is None:
        raise ValueError("vllm_aligned supports target_parameters on the routed experts of a MoE model only")
    if target_parameters and set(target_parameters) != expert_parameters:
        raise ValueError(
            f"vllm_aligned supports target_parameters {sorted(expert_parameters or ())} together, as vLLM serves a"
            f" routed-expert adapter, got {target_parameters!r}"
        )
    target_modules = peft_config.get("target_modules")
    if target_modules == "all-linear" and all_linear:
        return
    if not target_modules and target_parameters:
        return
    if isinstance(target_modules, str) or not target_modules or not set(target_modules) <= targets:
        alternative = " (or 'all-linear')" if all_linear else ""
        raise ValueError(
            f"vllm_aligned supports LoRA target_modules among {sorted(targets)}{alternative}, got {target_modules!r}"
        )


def adapter(module: Any) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """A projection's active PEFT LoRA ``(A, B, scaling)``, or ``None`` without one."""
    lora_a = getattr(module, "lora_A", None)
    if not lora_a or getattr(module, "disable_adapters", False):
        return None
    names = [name for name in module.active_adapters if name in lora_a]
    if not names:
        return None
    if len(names) > 1:
        raise NotImplementedError("vLLM serves one LoRA adapter at a time")
    if getattr(module, "merged", False):
        raise NotImplementedError("vllm_aligned needs the LoRA adapter unmerged, as the sampler serves it")
    name = names[0]
    return lora_a[name].weight, module.lora_B[name].weight, float(module.scaling[name])


def _served(a: torch.Tensor, b: torch.Tensor, scaling: float, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """The factors as vLLM holds them: cast to the model dtype, then ``B`` scaled in that dtype."""
    b = b.to(dtype)
    return a.to(dtype).contiguous(), (b if scaling == 1 else b * scaling).contiguous()


def expert_adapters(experts: Any) -> tuple[Any, dict[str, tuple[torch.Tensor, torch.Tensor, float]]]:
    """The routed experts module under PEFT's ``ParamWrapper`` nest, and the active ``(A, B, scaling)`` of each
    wrapped parameter, outermost first; no wrappers give ``experts`` itself and no factors."""
    factors = {}
    module = experts
    while getattr(module, "parameter_name", None) is not None and hasattr(module, "base_layer"):
        found = adapter(module)
        if found is not None:
            factors[module.parameter_name] = found
        module = module.base_layer
    return module, factors


ExpertLoRA = tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]


def expert_lora(
    factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    first: str,
    num_experts: int,
    dtype: torch.dtype,
    *,
    gated: bool,
) -> ExpertLoRA:
    """A routed-expert adapter as vLLM serves it with ``enable_mixed_moe_lora_format`` (the sampling job's setting for
    ``target_parameters``): per expert ``A [experts, rank, in]`` and ``B [experts, out, rank]`` (PEFT's
    ``get_delta_factors`` layout), cast and scaled as :func:`_served` gives them. A gated MoE's first projection is two
    slices, its gate and up halves of ``B``, each with ``A``. Returns the first projection's ``A`` and ``B`` per slice
    and the down projection's ``A`` and ``B``."""
    if list(factors) != ["down_proj", first]:
        raise NotImplementedError(
            f"vllm_aligned covers a routed-expert adapter on {first} and down_proj with down_proj's outermost, which"
            f" is how vLLM reads PEFT's nest; got {list(factors)}"
        )

    def per_expert(a: torch.Tensor, b: torch.Tensor, scaling: float) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = _served(a, b, scaling, dtype)
        return a.reshape(num_experts, -1, a.shape[-1]), b.reshape(b.shape[0], -1, num_experts).permute(2, 0, 1)

    first_a, first_b = per_expert(*factors[first])
    down_a, down_b = per_expert(*factors["down_proj"])
    slices = first_b.chunk(2, dim=1) if gated else (first_b,)
    return (first_a,) * len(slices), tuple(b.contiguous() for b in slices), down_a, down_b.contiguous()


def _lora_ops():
    from vllm.lora.ops.triton_ops import LoRAKernelMeta
    from vllm.lora.ops.triton_ops import lora_expand
    from vllm.lora.ops.triton_ops import lora_shrink
    from vllm.lora.ops.triton_ops import utils

    return LoRAKernelMeta, lora_shrink, lora_expand, utils


def add_lora_kernel(y: torch.Tensor, x: torch.Tensor, served: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    """``y`` plus vLLM's ``add_lora_linear`` with every token on one adapter; ``served`` holds each output slice's
    ``(A, B)`` as :func:`_served` gives them."""
    LoRAKernelMeta, lora_shrink, lora_expand, utils = _lora_ops()
    tokens, rank = x.shape[0], served[0][0].shape[0]
    out = y.clone()
    if tokens == 0:
        return out
    # vLLM caches a weight list's pointers and strides by data_ptr alone; these tensors are new every call.
    utils._LORA_A_PTR_DICT.clear()
    utils._LORA_B_PTR_DICT.clear()
    meta = LoRAKernelMeta.make(1, tokens, x.device)
    meta.prepare_tensors(torch.zeros(tokens, dtype=torch.int32, device=x.device))
    buffer = torch.empty((len(served), tokens, rank), dtype=torch.float32, device=x.device)
    lora_shrink(x.contiguous(), [a.unsqueeze(0) for a, _ in served], buffer, *meta.meta_args(tokens, False), 1.0)
    lora_expand(buffer, [b.unsqueeze(0) for _, b in served], out, *meta.meta_args(tokens, False), offset_start=0,
                add_inputs=True)  # fmt: skip
    return out


class _AddLoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, x, scalings, *factors):
        pairs = list(zip(factors[0::2], factors[1::2]))
        out = add_lora_kernel(y, x, [_served(a, b, s, x.dtype) for (a, b), s in zip(pairs, scalings)])
        ctx.save_for_backward(x, *factors)
        ctx.scalings = scalings
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, *factors = ctx.saved_tensors
        pairs = list(zip(factors[0::2], factors[1::2]))
        widths = [b.shape[0] for _, b in pairs]
        grad_x = torch.empty_like(x) if ctx.needs_input_grad[1] else None
        grad_a = [torch.zeros(a.shape, dtype=torch.float32, device=a.device) for a, _ in pairs]
        grad_b = [torch.zeros(b.shape, dtype=torch.float32, device=b.device) for _, b in pairs]
        for start in range(0, x.shape[0], _BACKWARD_ROWS):
            rows = slice(start, start + _BACKWARD_ROWS)
            xf = x[rows].float()
            gx = torch.zeros_like(xf) if grad_x is not None else None
            offset = 0
            for i, ((a, b), scaling, width) in enumerate(zip(pairs, ctx.scalings, widths)):
                g = grad_out[rows, offset : offset + width].float()
                offset += width
                af, bf = a.float(), b.float() * scaling
                h = xf @ af.t()
                grad_h = g @ bf
                grad_b[i] += (g.t() @ h) * scaling
                grad_a[i] += grad_h.t() @ xf
                if gx is not None:
                    gx += grad_h @ af
            if grad_x is not None:
                grad_x[rows] = gx.to(x.dtype)
        grads = []
        for (a, b), ga, gb in zip(pairs, grad_a, grad_b):
            grads += [ga.to(a.dtype), gb.to(b.dtype)]
        return grad_out, grad_x, None, *grads


def add_lora(y: torch.Tensor, x: torch.Tensor, groups: tuple[tuple[Any, tuple[int, ...]], ...]) -> torch.Tensor:
    """``y``, the output of a projection over the modules of ``groups`` concatenated along their outputs, with their
    LoRA adapters' update added as vLLM adds it; ``y`` itself when none has one.

    Each group is a module and the widths of vLLM's output slices it covers, in order. A module covering several
    slices (``in_proj_qkv`` covers q, k and v of ``in_proj_qkvz``) gives each its ``A`` and its rows of ``B``, as
    vLLM expands a packed adapter; a module without an adapter gives zero factors, as in vLLM's stacked buffers.
    """
    adapters = [adapter(module) for module, _ in groups]
    present = [found for found in adapters if found is not None]
    if not present:
        return y
    rank = present[0][0].shape[0]
    if any(a.shape[0] != rank for a, _, _ in present):
        raise NotImplementedError("vllm_aligned covers one LoRA rank across a merged projection")
    factors: list[torch.Tensor] = []
    scalings: list[float] = []
    for found, (_, widths) in zip(adapters, groups):
        if found is None:
            a = x.new_zeros(rank, x.shape[1], dtype=present[0][0].dtype)
            found = (a, a.new_zeros(sum(widths), rank), 1.0)
        a, b, scaling = found
        if b.shape[0] != sum(widths):
            raise ValueError(f"a LoRA B with {b.shape[0]} rows on {sum(widths)} output columns")
        start = 0
        for width in widths:
            factors += [a, b[start : start + width]]
            scalings.append(scaling)
            start += width
    return _AddLoRA.apply(y, x, tuple(scalings), *factors)
