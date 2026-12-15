from types import SimpleNamespace

import torch
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config

from arctic_platform.testing_utils import torch_assert_equal
from arctic_platform.inference.vllm.swiftkv.llama_swiftkv import LlamaSwiftKVForCausalLM, LlamaSwiftKVModel


def _model(quant_config):
    model = LlamaSwiftKVModel.__new__(LlamaSwiftKVModel)
    torch.nn.Module.__init__(model)
    model.quant_config = quant_config
    causal = LlamaSwiftKVForCausalLM.__new__(LlamaSwiftKVForCausalLM)
    torch.nn.Module.__init__(causal)
    causal.config = SimpleNamespace(tie_word_embeddings=False)
    causal.model = model
    return causal


def test_swiftkv_loads_weights_with_compressed_tensors_config():
    model = _model(CompressedTensorsConfig({}, [], "float-quantized"))
    model.model.weight = torch.nn.Parameter(torch.zeros(2))

    assert model.load_weights([("model.weight", torch.tensor([1.0, 2.0]))]) == {"model.weight"}
    torch_assert_equal(model.model.weight, torch.tensor([1.0, 2.0]))


def test_swiftkv_loads_mapped_fp8_cache_scale():
    model = _model(Fp8Config())
    model.model.self_attn = torch.nn.Module()
    model.model.self_attn.attn = torch.nn.Module()
    model.model.self_attn.attn.k_scale = torch.nn.Parameter(torch.zeros(()))

    assert model.load_weights([("model.self_attn.k_proj.output_scale", torch.tensor([0.25]))]) == {
        "model.self_attn.attn.k_scale"
    }
    assert model.model.self_attn.attn.k_scale.item() == 0.25
