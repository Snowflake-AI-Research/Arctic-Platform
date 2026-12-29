from types import SimpleNamespace

import pytest
import torch

from arctic_platform.inference.vllm.non_gated_moe_lora import convert_non_gated

NAME = "model.layers.1.mixer.experts"
EXPERTS, RANK, HIDDEN, INTERMEDIATE = 4, 2, 6, 8


class _Manager:
    def __init__(self, non_gated):
        self._is_non_gated_moe = non_gated
        self.model = SimpleNamespace(config=SimpleNamespace(architectures=["NemotronHForCausalLM"]))

    def _get_lora_layer_weights(self, lora_model, name):
        return lora_model.get(name)

    def _pop_lora_weights(self, lora_model, names):
        for name in names:
            lora_model.pop(name)


def _adapter(seed=0):
    """PEFT's 3D layout: the up projection under ``.base_layer``, ``lora_A (experts * rank, in)`` and
    ``lora_B (out, rank * experts)``."""
    torch.manual_seed(seed)

    def factors(inputs, outputs):
        return SimpleNamespace(lora_a=torch.randn(EXPERTS * RANK, inputs), lora_b=torch.randn(outputs, RANK * EXPERTS))

    return {NAME + ".base_layer": factors(HIDDEN, INTERMEDIATE), NAME: factors(INTERMEDIATE, HIDDEN)}


_MODULE = SimpleNamespace(ep_rank=0, local_num_experts=EXPERTS, global_num_experts=EXPERTS)


def test_a_non_gated_moe_keeps_every_row_of_the_up_projection():
    loras = _adapter()
    up_b = loras[NAME + ".base_layer"].lora_b.clone()
    convert_non_gated(lambda *args: pytest.fail("the gated conversion ran"))(_Manager(True), loras, _MODULE, NAME)

    assert list(loras) == [NAME]
    w1_b = loras[NAME].lora_b[0]
    assert w1_b.shape == (EXPERTS, INTERMEDIATE, RANK)
    for expert in range(EXPERTS):
        assert torch.equal(w1_b[expert], up_b.reshape(INTERMEDIATE, RANK, EXPERTS)[:, :, expert])


def test_a_gated_moe_runs_vllms_conversion():
    calls = []
    convert_non_gated(lambda *args: calls.append(args[-1]))(_Manager(False), _adapter(), _MODULE, NAME)
    assert calls == [NAME]


def test_the_up_projection_is_vllms_gate_and_up_halves_together():
    model_manager = pytest.importorskip("vllm.lora.model_manager")
    original = model_manager.LoRAModelManager._convert_3d_to_2d_moe_lora
    original = getattr(original, "__wrapped__", original)
    gated, non_gated = _adapter(), _adapter()
    original(_Manager(False), gated, _MODULE, NAME)
    convert_non_gated(original)(_Manager(True), non_gated, _MODULE, NAME)

    (gate_a, down_a, up_a), (gate_b, down_b, up_b) = gated[NAME].lora_a, gated[NAME].lora_b
    assert torch.equal(gate_a, up_a)
    assert torch.equal(non_gated[NAME].lora_a[0], gate_a)
    assert torch.equal(non_gated[NAME].lora_b[0], torch.cat((gate_b, up_b), dim=1))
    assert torch.equal(non_gated[NAME].lora_a[1], down_a) and torch.equal(non_gated[NAME].lora_b[1], down_b)


def test_the_patch_wraps_vllms_conversion_once():
    model_manager = pytest.importorskip("vllm.lora.model_manager")
    from arctic_platform.inference.vllm.non_gated_moe_lora import ensure_non_gated_moe_lora

    ensure_non_gated_moe_lora()
    ensure_non_gated_moe_lora()
    patched = model_manager.LoRAModelManager._convert_3d_to_2d_moe_lora
    assert hasattr(patched, "__wrapped__") and not hasattr(patched.__wrapped__, "__wrapped__")
