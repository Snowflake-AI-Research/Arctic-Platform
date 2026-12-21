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

"""Expert SwiGLU on BF16 inputs: the forward and the up gradient keep their rounding, the gate gradient rounds once."""

import pytest
import torch

from arctic_platform.testing_utils import require_torch_gpu


@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_expert_swiglu_preserves_forward_and_widens_gate_gradient(device, limit):
    from arctic_platform.model.implementations.moe.layers.moe import _apply_swiglu

    # Element zero distinguishes both placements of the rounding; the rest exercise the clamp boundaries.
    gate = torch.tensor([0.21875, 10, 11, -1], dtype=torch.bfloat16, device=device, requires_grad=True)
    up = torch.tensor([1.15625, -10, 10, 11], dtype=torch.bfloat16, device=device, requires_grad=True)
    grad = torch.full_like(up, 1.4375)
    output = _apply_swiglu(gate, up, limit, fp32_gate_grad=True)
    output.backward(grad)

    clamped_gate, clamped_up = gate.detach(), up.detach()
    if limit is not None:
        clamped_gate, clamped_up = clamped_gate.clamp(max=limit), clamped_up.clamp(-limit, limit)
    silu = torch.nn.functional.silu(clamped_gate.double()).bfloat16()
    expected_up = grad * silu
    sig = clamped_gate.double().sigmoid()
    expected_gate = grad.double() * clamped_up * sig * (1 + clamped_gate * (1 - sig))
    if limit is not None:
        # Whether a clamp passes the gradient at its bound is torch's convention (2.15 stopped passing it).
        def passes(x, low):
            probe = x.detach().double().requires_grad_()
            return torch.autograd.grad(probe.clamp(low, limit).sum(), probe)[0]

        expected_gate *= passes(gate, None)
        expected_up *= passes(up, -limit).to(expected_up.dtype)
    assert torch.equal(output, silu * clamped_up)
    assert torch.equal(up.grad, expected_up)
    assert torch.equal(gate.grad, expected_gate.bfloat16())


def test_expert_swiglu_up_gradient_retains_its_dependence_on_gate():
    from arctic_platform.model.implementations.moe.layers.moe import _apply_swiglu

    gate = torch.tensor([0.21875, 2], dtype=torch.bfloat16, requires_grad=True)
    up = torch.tensor(1.15625, dtype=torch.bfloat16, requires_grad=True)
    (up_grad,) = torch.autograd.grad(_apply_swiglu(gate, up, None, fp32_gate_grad=True).sum(), up, create_graph=True)
    (mixed,) = torch.autograd.grad(up_grad, gate)
    (expected,) = torch.autograd.grad(torch.nn.functional.silu(gate).sum(), gate)
    assert torch.equal(mixed, expected)


def _check_default_and_torch_func(device):
    from arctic_platform.model.implementations.moe.layers.moe import _apply_swiglu

    gate = torch.tensor([0.21875, -0.5], dtype=torch.bfloat16, device=device)
    up = torch.tensor([1.15625, 1.5], dtype=torch.bfloat16, device=device)
    tangent = torch.tensor([1.4375, -1.0], dtype=torch.bfloat16, device=device)

    def native(g, u):
        return torch.nn.functional.silu(g) * u

    def widened(g, u):
        return _apply_swiglu(g, u, None, fp32_gate_grad=True)

    reference = torch.func.grad(lambda g, u: (native(g, u) * tangent).sum(), argnums=(0, 1))(gate, up)
    default = torch.func.grad(lambda g, u: (_apply_swiglu(g, u, None) * tangent).sum(), argnums=(0, 1))(gate, up)
    assert all(torch.equal(a, b) for a, b in zip(default, reference))

    expected_gate = torch.ops.aten.silu_backward(tangent.float() * up.float(), gate.float()).bfloat16()
    expected_up = tangent * torch.nn.functional.silu(gate)
    actual = torch.func.grad(lambda g, u: (widened(g, u) * tangent).sum(), argnums=(0, 1))(gate, up)
    assert torch.equal(actual[0], expected_gate)
    assert torch.equal(actual[1], expected_up)
    expected_jvp = torch.func.jvp(native, (gate, up), (tangent, tangent))
    actual_jvp = torch.func.jvp(widened, (gate, up), (tangent, tangent))
    assert all(torch.equal(a, b) for a, b in zip(actual_jvp, expected_jvp))
    assert torch.equal(torch.vmap(widened)(gate[None], up[None]), widened(gate, up)[None])
    batch = torch.stack((up, up))
    up_grad = torch.func.grad(lambda u: widened(gate, u).sum())
    assert torch.equal(torch.vmap(up_grad)(batch), torch.stack([up_grad(u) for u in batch]))
    with torch.autograd.forward_ad.dual_level():
        dual_gate = torch.autograd.forward_ad.make_dual(gate, tangent)
        dual_output = widened(dual_gate, up)
        _, partial = torch.autograd.forward_ad.unpack_dual(dual_output)
    _, expected_partial = torch.func.jvp(native, (gate, up), (tangent, torch.zeros_like(up)))
    assert torch.equal(partial, expected_partial)
    with torch.autograd.forward_ad.dual_level():
        dual_up = torch.autograd.forward_ad.make_dual(up, tangent)
        _, partial = torch.autograd.forward_ad.unpack_dual(widened(gate, dual_up))
    _, expected_partial = torch.func.jvp(native, (gate, up), (torch.zeros_like(gate), tangent))
    assert torch.equal(partial, expected_partial)


def test_expert_swiglu_default_and_torch_func_cpu():
    _check_default_and_torch_func("cpu")


@require_torch_gpu
def test_expert_swiglu_default_and_torch_func_gpu():
    _check_default_and_torch_func("cuda")


def test_loader_option_configures_experts_and_shared_experts():
    from arctic_platform.model.implementations.moe.deepspeed_integration import _configure_fp32_swiglu_gate_grad
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.implementations.moe.layers.moe import MoEArgs

    moe = MoE(MoEArgs(num_experts=2, num_shared_experts=1), dim=2, hidden_dim=2)
    assert not moe.experts.fp32_swiglu_gate_grad
    assert not moe.shared_expert.fp32_swiglu_gate_grad
    _configure_fp32_swiglu_gate_grad(moe, use_sonicmoe=False)
    assert moe.experts.fp32_swiglu_gate_grad
    assert moe.shared_expert.fp32_swiglu_gate_grad
    with pytest.raises(ValueError, match="SonicMoE"):
        moe.set_use_sonicmoe(True)

    fp8 = MoE(MoEArgs(num_experts=2, num_shared_experts=0, fp8_block_size=2), dim=2, hidden_dim=2)
    with pytest.raises(ValueError, match="FP8"):
        _configure_fp32_swiglu_gate_grad(fp8, use_sonicmoe=False)
    with pytest.raises(ValueError, match="SonicMoE"):
        _configure_fp32_swiglu_gate_grad(moe, use_sonicmoe=True)


def test_loader_option_reaches_runtime_config():
    from arctic_platform.model.implementations.glm52.deepspeed_integration import _build_model_config as glm_config
    from arctic_platform.model.implementations.qwen35.deepspeed_integration import _build_model_config as qwen_config
    from arctic_platform.model.loaders.generic_moe import GenericMoeOptions
    from arctic_platform.model.loaders.glm_moe_dsa import GlmMoeDsaOptions
    from arctic_platform.model.loaders.qwen3_5_moe import Qwen3_5MoeOptions

    generic = GenericMoeOptions(fp32_swiglu_gate_grad=True).model_dump(exclude_unset=True)
    for options, build in (
        (Qwen3_5MoeOptions.model_validate(generic), qwen_config),
        (GlmMoeDsaOptions(fp32_swiglu_gate_grad=True), glm_config),
    ):
        assert build("model", 2, 1, "bfloat16", "sdpa", options).fp32_swiglu_gate_grad


@pytest.mark.parametrize("kind", ["linear", "packed"])
def test_shared_expert_and_tiled_forward_use_opt_in(kind):
    from arctic_platform.model.implementations.glm52.deepspeed_integration import shared_expert_bc_mlp_forward
    from arctic_platform.model.implementations.moe.layers.moe import BCFeedForward
    from arctic_platform.model.implementations.moe.layers.moe import FeedForward
    from arctic_platform.model.implementations.qwen35.deepspeed_integration import shared_expert_mlp_forward

    if kind == "linear":
        module, tiled = FeedForward(1, 1).bfloat16(), shared_expert_mlp_forward
        w1, w2, w3 = module.w1.weight, module.w2.weight, module.w3.weight
    else:
        module, tiled = BCFeedForward(1, 1).bfloat16(), shared_expert_bc_mlp_forward
        w1, w2, w3 = module.w1, module.w2, module.w3
    with torch.no_grad():
        w1.fill_(0.21875)
        w2.fill_(1.0)
        w3.fill_(1.15625)
    x = torch.ones(1, 1, dtype=torch.bfloat16)

    def run(enabled, forward):
        module.fp32_swiglu_gate_grad = enabled
        module.zero_grad()
        output = forward(module, x)
        output.backward(torch.full_like(output, 1.4375))
        return output.detach(), w1.grad.item(), w3.grad.item()

    baseline = run(False, lambda layer, value: layer(value))
    direct = run(True, lambda layer, value: layer(value))
    tiled_result = run(True, tiled)
    assert baseline == (direct[0], 1.015625, direct[2])
    assert direct == (direct[0], 1.0078125, direct[2])
    assert tiled_result == direct


def test_compiled_training_and_func_grad():
    from arctic_platform.model.implementations.moe.layers.moe import _apply_swiglu

    def wide(g, u):
        return _apply_swiglu(g, u, None, fp32_gate_grad=True)

    gate = torch.tensor([0.21875], dtype=torch.bfloat16)
    up = torch.tensor([1.15625], dtype=torch.bfloat16)

    def run(fn):
        g, u = gate.clone().requires_grad_(), up.clone().requires_grad_()
        output = fn(g, u)
        return output, *torch.autograd.grad(output.sum(), (g, u))

    actual = run(torch.compile(wide, backend="aot_eager", fullgraph=True))
    assert all(torch.equal(a, b) for a, b in zip(actual, run(wide)))

    transformed = torch.func.grad(lambda g, u: wide(g, u).sum(), argnums=(0, 1))
    expected = transformed(gate, up)
    torch._dynamo.reset()
    with pytest.raises(torch._dynamo.exc.Unsupported):
        torch.compile(transformed, backend="aot_eager", fullgraph=True)(gate, up)
    compiled = torch.compile(transformed, backend="aot_eager", fullgraph=False)
    assert all(torch.equal(a, b) for a, b in zip(compiled(gate, up), expected))


def test_opted_in_expert_checkpoint_recomputes_the_same_gradients():
    from torch.utils.checkpoint import checkpoint

    from arctic_platform.model.implementations.moe.layers.moe import BCFeedForward

    module = BCFeedForward(1, 1).bfloat16()
    module.fp32_swiglu_gate_grad = True
    with torch.no_grad():
        module.w1.fill_(0.21875)
        module.w2.fill_(1.0)
        module.w3.fill_(1.15625)

    def run(recompute):
        module.zero_grad()
        x = torch.ones(1, 1, dtype=torch.bfloat16, requires_grad=True)
        output = checkpoint(module, x, use_reentrant=False) if recompute else module(x)
        output.backward(torch.full_like(output, 1.4375))
        return output.detach(), x.grad, module.w1.grad, module.w3.grad

    assert all(torch.equal(a, b) for a, b in zip(run(False), run(True)))


@require_torch_gpu
@pytest.mark.parametrize("grouped", [False, True])
def test_routed_experts_opt_in_widens_gate_gradient(grouped):
    from arctic_platform.model.implementations.moe.layers.moe import GroupedExperts

    experts = GroupedExperts(dim=16, hidden_dim=16, num_experts=1, use_grouped_mm=grouped).cuda().bfloat16()
    with torch.no_grad():
        for weight in (experts.w1, experts.w2, experts.w3):
            weight.zero_()
        experts.w1[0, 0, 0] = 0.21875
        experts.w2[0, 0, 0] = 1
        experts.w3[0, 0, 0] = 1.15625
    x = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 1
    counts = torch.tensor([16], device="cuda")
    grad = torch.zeros_like(x)
    grad[:, 0] = 1.4375 / 16

    def run(enabled):
        experts.fp32_swiglu_gate_grad = enabled
        experts.zero_grad()
        output = experts(x, counts)
        output.backward(grad)
        return output.detach(), experts.w1.grad.detach().clone(), experts.w3.grad.detach().clone()

    old, old_gate, old_up = run(False)
    new, new_gate, new_up = run(True)
    assert torch.equal(old, new)
    assert torch.equal(old_up, new_up)
    assert old_gate[0, 0, 0].item() == 1.015625
    assert new_gate[0, 0, 0].item() == 1.0078125
