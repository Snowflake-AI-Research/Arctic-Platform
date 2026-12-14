from vllm import ModelRegistry
from vllm.platforms import current_platform

from arctic_platform.inference.vllm import deepseek_v41_lora


def test_deepseek_v41_lora_registration_is_rocm_only(monkeypatch):
    calls = []
    monkeypatch.setattr(deepseek_v41_lora, "_REGISTERED", False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(ModelRegistry, "get_supported_archs", lambda: {deepseek_v41_lora.ARCHITECTURE})
    monkeypatch.setattr(ModelRegistry, "register_model", lambda *args: calls.append(args))
    deepseek_v41_lora.ensure_deepseek_v41_lora()
    assert not calls
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    deepseek_v41_lora.ensure_deepseek_v41_lora()
    deepseek_v41_lora.ensure_deepseek_v41_lora()
    assert calls == [(deepseek_v41_lora.ARCHITECTURE,
                      "arctic_platform.inference.vllm.deepseek_v41_lora_model:DeepseekV41LoRAForCausalLM")]
