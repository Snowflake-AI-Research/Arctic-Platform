import torch
from vllm.config import VllmConfig, set_current_vllm_config

from arctic_platform.testing_utils import require_torch_gpu, torch_assert_close
from arctic_platform.inference.vllm.spec_dec.fp8 import Fp8ConfigWithEmbedding, OriginalFp8LinearMethod


@require_torch_gpu
@torch.inference_mode()
def test_speculator_head_quantizes_bf16_checkpoint_weights(monkeypatch):
    import vllm.model_executor.parameter as parameter

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with set_current_vllm_config(VllmConfig()):
            method = OriginalFp8LinearMethod(Fp8ConfigWithEmbedding())
            layer = torch.nn.Module()
            method.create_weights(layer, 64, [64], 64, 64, params_dtype=torch.bfloat16)
            layer = layer.cuda()
            layer.weight.copy_(torch.eye(64, device="cuda", dtype=torch.bfloat16))
            method.process_weights_after_loading(layer)
            inputs = torch.zeros(1, 64, device="cuda", dtype=torch.bfloat16)
            inputs[0, :3] = torch.tensor([0.25, 0.5, 1.0], device="cuda")
            logits = method.apply(layer, inputs)
    finally:
        torch.set_default_dtype(previous_dtype)

    torch_assert_close(logits.float(), inputs.float(), rtol=0, atol=1e-3)
