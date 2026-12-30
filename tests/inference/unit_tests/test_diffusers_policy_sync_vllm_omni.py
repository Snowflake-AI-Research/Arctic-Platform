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
"""A trained Wan or Qwen-Image LoRA served by vLLM-Omni's own transformers and LoRA manager. CPU only.

The trainer's model (Diffusers with PEFT) and the served one (vLLM-Omni, its self-attention projections fused) are both
real, at tiny sizes. The adapter goes the way a policy sync takes it: the LoRA stream's names, ``omni_adapter``, an
adapter directory, ``DiffusionLoRAManager``. Skipped where vLLM-Omni is not installed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm_omni")
pytest.importorskip("diffusers")
pytest.importorskip("deepspeed")

from arctic_platform.generation.adapters import adapter_for
from arctic_platform.generation.sampler_sync import check_pipeline_modules
from arctic_platform.generation.sampler_sync import load_diffusers_weights
from arctic_platform.generation.sampler_sync import omni_adapter
from arctic_platform.generation.sampler_sync import write_omni_adapter
from tests.model.diffusers_checkpoint import WRITERS
from tests.model.diffusers_checkpoint import build
from tests.model.diffusers_checkpoint import item

PIPELINES = {"wan": "Wan22Pipeline", "wan_ti2v": "Wan22Pipeline", "qwen_image": "QwenImagePipeline"}
# Every linear the adapter names of a published LoRA recipe reach, the feed-forwards too.
TARGETS = {
    "wan": ["to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"],
    "wan_ti2v": ["to_q", "to_v", "to_out.0"],
    "qwen_image": ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"],
}


@pytest.fixture(scope="module")
def parallel_state(tmp_path_factory):
    import torch.distributed as dist
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed import parallel_state as state
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.platforms import current_omni_platform
    from vllm.config import DeviceConfig
    from vllm.config import VllmConfig
    from vllm.lora import lora_model

    patch = pytest.MonkeyPatch()
    # The models here are on the CPU, whatever the host has: name vLLM-Omni's PyTorch attention, and send its CUDA
    # path through PyTorch's scaled_dot_product_attention.
    sdpa = "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend"
    patch.setattr(type(current_omni_platform), "get_diffusion_attn_backend_cls", classmethod(lambda cls, *a, **k: sdpa))
    patch.setattr(SDPAImpl, "forward", SDPAImpl.forward_cuda)
    patch.setattr(lora_model, "PIN_MEMORY", False)  # pinning initializes CUDA
    od_config = OmniDiffusionConfig(model=str(tmp_path_factory.mktemp("model")), dtype=torch.float32)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config):
        if not dist.is_initialized():
            # vLLM-Omni's own init picks a GPU by rank, which a host with none cannot do.
            init = tmp_path_factory.mktemp("dist") / "store"
            dist.init_process_group("gloo", init_method=f"file://{init}", world_size=1, rank=0)
        state.init_distributed_environment(world_size=1, rank=0, backend="gloo")
        state.initialize_model_parallel(backend="gloo")
        yield od_config
    patch.undo()
    state.destroy_distributed_env()
    if dist.is_initialized():
        dist.destroy_process_group()


def _served(kind, trained, od_config):
    """vLLM-Omni's transformer of ``kind`` with the training model's base weights, inside a pipeline-like module."""
    base = trained.get_base_model() if hasattr(trained, "get_base_model") else trained
    config = {k: v for k, v in base.config.items() if not k.startswith("_")}
    if kind == "qwen_image":
        from vllm_omni.diffusion.models.qwen_image.qwen_image_transformer import QwenImageTransformer2DModel

        transformer = QwenImageTransformer2DModel(od_config=od_config, **config)
    else:
        from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformer3DModel

        config.pop("qk_norm", None)
        transformer = WanTransformer3DModel(**config)
    weights = [
        (name.replace(".base_layer.", "."), parameter.detach().clone())
        for name, parameter in base.named_parameters()
        if "lora_" not in name
    ]
    transformer.load_weights(weights)
    # vLLM's step after loading (it builds the CPU kernels of its linears).
    for module in transformer.modules():
        if getattr(module, "quant_method", None) is not None:
            module.quant_method.process_weights_after_loading(module)
        if getattr(module, "apply_rotary_emb_vllm_flash_attn", None) is not None:
            module.apply_rotary_emb_vllm_flash_attn = None  # its CUDA kernel; without it, PyTorch's rotary
    pipeline = type(PIPELINES[kind], (torch.nn.Module,), {})()
    pipeline.transformer = transformer.eval()
    return pipeline


def _velocity(adapter, model, example):
    with torch.no_grad():
        return adapter.velocity(model, [example], [example["latents"]], torch.tensor([0.5]))[0]


class _As(torch.nn.Module):
    """The served transformer called as the training one is (its adapter reads only the reference weight besides)."""

    def __init__(self, transformer, kind):
        super().__init__()
        self.transformer, self.kind = transformer, kind

    def forward(self, **kwargs):
        if self.kind == "qwen_image":
            kwargs["txt_seq_lens"] = [kwargs["encoder_hidden_states"].shape[1]] * len(kwargs["hidden_states"])
        out = self.transformer(**kwargs)
        return (getattr(out, "sample", out),) if not isinstance(out, tuple) else out


@pytest.mark.parametrize("kind", list(PIPELINES))
def test_vllm_omni_serves_the_trained_adapter(kind, parallel_state, tmp_path, monkeypatch):
    from vllm.lora.request import LoRARequest
    from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager

    source = WRITERS[kind](tmp_path / kind)
    trained = build(source, lora=TARGETS[kind])
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, parameter in trained.named_parameters():
            if "lora_B" in name:
                parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
    adapter = adapter_for(trained)
    example = item(source, kind, "a cat")
    expected = _velocity(adapter, trained, example)
    with trained.disable_adapter():
        base = _velocity(adapter, trained, example)
    assert (expected - base).abs().max() > 1e-2

    pipeline = _served(kind, trained, parallel_state)
    served = _As(pipeline.transformer, kind)
    reference = SimpleNamespace(dtype=torch.float32, device=torch.device("cpu"))
    monkeypatch.setattr(adapter, "reference_parameter", lambda model: reference, raising=False)
    torch.testing.assert_close(_velocity(adapter, served, example), base, rtol=1e-3, atol=1e-4)

    config = trained.peft_config["default"].to_dict()
    config = {**config, "peft_type": "LORA", "target_modules": sorted(config["target_modules"])}
    stream = {
        name.replace(".default.weight", ".weight"): parameter.detach()
        for name, parameter in trained.named_parameters()
        if "lora_" in name
    }
    tensors, adapter_config = omni_adapter(stream, config, pipeline=type(pipeline).__name__)
    check_pipeline_modules(pipeline, {name[len("base_model.model.") :].rpartition(".lora_")[0] for name in tensors})
    write_omni_adapter(tmp_path / "adapter", tensors, adapter_config)

    manager = DiffusionLoRAManager(pipeline=pipeline, device=torch.device("cpu"), dtype=torch.float32)
    request = LoRARequest(lora_name="policy", lora_int_id=1, lora_path=str(tmp_path / "adapter"))
    manager.add_adapter(request)
    manager.set_active_adapter(request, 1.0)
    torch.testing.assert_close(_velocity(adapter, served, example), expected, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("kind", list(PIPELINES))
def test_vllm_omni_serves_the_synced_full_weights(kind, parallel_state, tmp_path, monkeypatch):
    from arctic_platform.model import iter_model_weights

    source = WRITERS[kind](tmp_path / kind)
    trained = build(source)
    adapter = adapter_for(trained)
    example = item(source, kind, "a cat")
    pipeline = _served(kind, trained, parallel_state)
    served = _As(pipeline.transformer, kind)
    base = _velocity(adapter, trained, example)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for parameter in trained.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    expected = _velocity(adapter, trained, example)
    assert (expected - base).abs().max() > 1e-2

    stream = [
        (name, tensor.clone())
        for name, tensor in iter_model_weights(trained, "vllm", is_master=True, is_zero3=False)
    ]
    result = load_diffusers_weights(pipeline, iter(stream))
    assert result["num_tensors"] == len(stream)
    assert result["recv_l2_sq"] == pytest.approx(sum(float(t.double().pow(2).sum()) for _, t in stream), rel=1e-12)
    reference = SimpleNamespace(dtype=torch.float32, device=torch.device("cpu"))
    monkeypatch.setattr(adapter, "reference_parameter", lambda model: reference, raising=False)
    torch.testing.assert_close(_velocity(adapter, served, example), expected, rtol=1e-3, atol=1e-4)

    # One of a fused projection's parts, a plain weight, and a name the served transformer does not have.
    part = next(i for i, (name, _) in enumerate(stream) if name.endswith(".to_k.weight"))
    with pytest.raises(ValueError, match="the trainer sent"):
        load_diffusers_weights(pipeline, iter(stream[:part] + stream[part + 1 :]))
    with pytest.raises(ValueError, match="sent no weights for 1 served"):
        load_diffusers_weights(pipeline, iter([pair for pair in stream if pair[0] != "proj_out.weight"]))
    with pytest.raises(ValueError, match="the trainer sent"):
        load_diffusers_weights(pipeline, iter([*stream, ("blocks.0.extra.weight", torch.ones(3))]))
    with pytest.raises(ValueError, match="came twice"):
        load_diffusers_weights(pipeline, iter([stream[0], stream[0]]))
