from types import SimpleNamespace

import pytest
import torch

from arctic_platform.testing_utils import require_torch_gpu, set_seed


@pytest.mark.parametrize(
    "version,is_cuda,native_support",
    [
        ("0.34.0", True, False),
        ("0.36.0", True, False),
        ("0.35.0rc1", True, False),
        ("dev", True, False),
        ("0.35.0", False, False),
        ("0.35.0", True, True),
    ],
)
def test_patch_skips_other_versions_platforms_and_native_support(monkeypatch, version, is_cuda, native_support):
    import vllm
    from vllm.models.inkling2.nvidia.moe import Inkling2Experts, Inkling2MoE
    from vllm.platforms import current_platform

    from arctic_platform.inference.vllm.inkling2_expert_lora import ensure_inkling2_expert_lora

    monkeypatch.setattr(vllm, "__version__", version)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(Inkling2Experts, "supports_lora", native_support)
    original_forward = Inkling2MoE.forward
    ensure_inkling2_expert_lora()
    assert Inkling2MoE.forward is original_forward


@require_torch_gpu
def test_exported_expert_lora_maps_to_served_projections():
    from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration

    from arctic_platform.inference.server.weight_sync.receiver import _build_lora_model
    from arctic_platform.model.implementations.inkling2.modeling_inkling2 import (
        Inkling2ForCausalLMPrimeRL,
    )

    prefix = "base_model.model.model.layers.0.mlp.experts"
    tensors = []
    for projection, out_dim, in_dim in (("w1", 4, 8), ("w3", 4, 8), ("w2", 8, 4)):
        tensors.append((f"{prefix}.{projection}.lora_A.weight", torch.randn(2, 2, in_dim)))
        tensors.append((f"{prefix}.{projection}.lora_B.weight", torch.randn(2, out_dim, 2)))
    attention = "base_model.model.model.layers.0.attn.wq_du"
    tensors.extend(
        [
            (f"{attention}.lora_A.weight", torch.randn(2, 8)),
            (f"{attention}.lora_B.weight", torch.randn(8, 2)),
        ]
    )
    exported = dict(Inkling2ForCausalLMPrimeRL.vllm_lora_tensors(tensors))
    served = torch.nn.Module()
    served.hf_to_vllm_mapper = Inkling2ForConditionalGeneration.hf_to_vllm_mapper
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 2,
        "lora_alpha": 2,
        "bias": "none",
        "target_modules": [],
    }
    adapter = _build_lora_model(1, exported, config, torch.device("cuda"), torch.float32, served)
    assert set(adapter.loras) == {
        "model.layers.0.mlp_w13",
        "model.layers.0.mlp_w2",
        "model.layers.0.attn.wq_du",
    }
    for projection in ("w13", "w2"):
        loaded = adapter.loras[f"model.layers.0.mlp_{projection}"]
        for kind in ("a", "b"):
            actual = getattr(loaded, f"lora_{kind}").cpu()
            expected = exported[f"{prefix}.{projection}_weight.lora_{kind.upper()}.weight"]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for kind in ("a", "b"):
        actual = getattr(adapter.loras["model.layers.0.attn.wq_du"], f"lora_{kind}").cpu()
        torch.testing.assert_close(actual, exported[f"{attention}.lora_{kind.upper()}.weight"], rtol=0, atol=0)


@require_torch_gpu
@pytest.mark.parametrize("ep_size,ep_rank", [(1, 0), (2, 0), (2, 1)])
def test_mxfp8_expert_lora_hopper_matches_reference(monkeypatch, ep_size, ep_rank):
    from vllm.config.lora import LoRAConfig
    from vllm.models.inkling2.nvidia import moe as moe_module
    from vllm.models.inkling2.nvidia.lora import (
        Inkling2MoEWithLoRA,
        _expert_lora_capable,
    )
    from vllm.models.inkling2.nvidia.ops.moe import combine
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability(90):
        pytest.skip("requires Hopper")

    from arctic_platform.inference.vllm.inkling2_expert_lora import (
        ensure_inkling2_expert_lora,
    )

    ensure_inkling2_expert_lora()
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: ep_rank)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: ep_size)
    set_seed(7)
    cfg = SimpleNamespace(
        hidden_size=512,
        intermediate_size=256,
        n_routed_experts=16,
        n_shared_experts=0,
        num_experts_per_tok=8,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        use_gate_bias=True,
    )
    with torch.device("cuda"):
        moe = moe_module.Inkling2MoE(cfg, "mxfp8")
    weights = {
        "gate.weight": (torch.randn(16, 512, device="cuda") * 0.05).bfloat16(),
        "gate.bias": torch.randn(16, device="cuda") * 0.01,
    }
    for name, n, k in (("w13", 512, 512), ("w2", 512, 256)):
        weights[f"experts.{name}_weight"] = torch.randn(16, n, k, device="cuda").to(torch.float8_e4m3fn)
        weights[f"experts.{name}_weight_scale"] = torch.full((16, n, k // 32), 123, dtype=torch.uint8, device="cuda")
    for name, param in moe.named_parameters():
        param.weight_loader(param, weights[name])
    moe.experts.process_weights_after_loading()
    assert _expert_lora_capable(moe)

    wrapper = Inkling2MoEWithLoRA(moe)
    wrapper.create_lora_weights(1, LoRAConfig(max_lora_rank=8, lora_dtype=torch.bfloat16))
    adapters = [(torch.randn(16, rank, n, device="cuda") * 0.08).bfloat16() for rank, n in ((16, 512), (8, 256))]
    outputs = [(torch.randn(16, n, rank, device="cuda") * 0.08).bfloat16() for n, rank in ((512, 16), (512, 8))]
    wrapper.set_lora(0, adapters, outputs)
    x = torch.randn(5, 512, device="cuda").bfloat16()
    wrapper.set_mapping(SimpleNamespace(_token_lora_indices=torch.tensor([0, -1, 0, -1, 0], device="cuda")))
    base_rows, base_map = moe(x, reduce=False)
    base = combine(base_rows, base_map, cfg.num_experts_per_tok, x.dtype)
    rows, mapping = wrapper(x, reduce=False)
    actual = combine(rows, mapping, cfg.num_experts_per_tok, x.dtype)
    torch.testing.assert_close(actual[1::2], base[1::2], rtol=0, atol=0)
    assert (actual[::2] - base[::2]).abs().max() > 0.01

    ids, gammas, _ = select_experts(x, moe.gate.weight, moe.gate.bias, 8, 8.0, moe.experts.expert_bounds)

    def reference(use_lora):
        result = torch.zeros_like(x, dtype=torch.float32)
        for token in range(x.shape[0]):
            for slot in range(8):
                expert = ids[token, slot].item()
                if expert < 0:
                    continue
                expert += ep_rank * cfg.n_routed_experts // ep_size
                gate_up = (x[token].double() @ weights["experts.w13_weight"][expert].double().T / 16).bfloat16()
                if use_lora and token % 2 == 0:
                    delta = (x[token].double() @ adapters[0][expert].double().T).bfloat16()
                    gate_up = (gate_up.double() + delta.double() @ outputs[0][expert].double().T).bfloat16()
                gate, up = gate_up[0::2].float(), gate_up[1::2].float()
                activated = (
                    4
                    * torch.tanh(gate / 4)
                    * torch.sigmoid(gate)
                    * 25
                    * torch.tanh(up / 25)
                    * gammas[token * 8 + slot]
                ).bfloat16()
                down = (activated.double() @ weights["experts.w2_weight"][expert].double().T / 16).bfloat16()
                if use_lora and token % 2 == 0:
                    delta = (activated.double() @ adapters[1][expert].double().T).bfloat16()
                    down = (down.double() + delta.double() @ outputs[1][expert].double().T).bfloat16()
                result[token] += down.float()
        return result.bfloat16().float()

    expected, expected_base = reference(True), reference(False)
    # BF16 Humming GEMMs and accumulation introduce rounding around the FP64 reference.
    assert torch.linalg.vector_norm(actual.float() - expected) / torch.linalg.vector_norm(expected) < 0.01
    expected_delta = expected - expected_base
    actual_delta = actual.float() - base.float()
    assert torch.linalg.vector_norm(actual_delta - expected_delta) / torch.linalg.vector_norm(expected_delta) < 0.03

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_rows, graph_map = wrapper(x, reduce=False)
        captured = combine(graph_rows, graph_map, 8, x.dtype)
    graph.replay()
    torch.testing.assert_close(captured, actual, rtol=0, atol=0)
