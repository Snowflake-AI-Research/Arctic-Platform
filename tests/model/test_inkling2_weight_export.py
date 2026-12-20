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

"""Inkling2 ``hf`` weight export in the bf16 layout and in the official MXFP8 checkpoint layout."""

from types import SimpleNamespace

import pytest
import torch

from arctic_platform.common.mxfp8 import MXFP8_BLOCK
from arctic_platform.model.implementations.inkling2.deepspeed_integration import get_model
from arctic_platform.model.implementations.inkling2.modeling_inkling2 import Inkling2ForCausalLMPrimeRL
from arctic_platform.model.implementations.inkling2.weights import CheckpointReader
from arctic_platform.model.implementations.inkling2.weights import decode_mxfp8
from arctic_platform.model.implementations.inkling2.weights import encode_mxfp8
from arctic_platform.model.implementations.inkling2.weights import load_weights
from arctic_platform.model.implementations.inkling2.weights import weight_targets
from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights
from arctic_platform.testing_utils import torch_assert_equal
from tests.model.test_inkling2_training import tiny_config
from tests.model.test_inkling2_training import write_checkpoint
from tests.model.test_inkling2_vision import IMAGE_TOKEN
from tests.model.test_inkling2_vision import VISION


def mxfp8_block_values(shape, generator):
    """E4M3 values whose block maxima are 240 or more, as a quantizer that fills E4M3's range writes them."""
    values = (torch.randn(shape, generator=generator) * 64).clamp(-448, 448)
    blocks = values.unflatten(-1, (-1, MXFP8_BLOCK))
    top = 240 + 208 * torch.rand(blocks.shape[:-1], generator=generator)
    blocks[..., 0] = torch.where(torch.rand(top.shape, generator=generator) < 0.5, top, -top)
    return blocks.flatten(-2).to(torch.float8_e4m3fn)


def official_checkpoint(config, generator):
    """A tiny checkpoint in the official layout: bf16 ``model.llm.*`` tensors, MXFP8 routed experts."""
    source = Inkling2ForCausalLMPrimeRL(config)
    tensors = {}
    for name, value in source.state_dict().items():
        if ".mlp.experts." in name or name.startswith("model.visual."):
            continue
        if name == "lm_head.weight":
            tensors["model.llm.unembed.weight"] = value.bfloat16()
        else:
            tensors[name.replace("model.", "model.llm.", 1).replace("embed_tokens", "embed", 1)] = value.bfloat16()
    experts, inter, hidden = config.n_routed_experts, config.intermediate_size, config.hidden_size
    for index in range(config.num_hidden_layers):
        prefix = f"model.llm.layers.{index}.mlp.experts."
        for name, shape in (("w13_weight", (experts, 2 * inter, hidden)), ("w2_weight", (experts, hidden, inter))):
            tensors[prefix + name] = mxfp8_block_values(shape, generator)
            scale_shape = (*shape[:-1], shape[-1] // MXFP8_BLOCK)
            tensors[prefix + name + "_scale"] = torch.randint(118, 134, scale_shape, dtype=torch.uint8)
    return tensors


def load_tiny(path, layout):
    runtime = SimpleNamespace(name=path, ep=1, moe_use_grouped_mm=False)
    model = get_model(runtime, device=torch.device("meta"), dtype=torch.bfloat16)
    load_weights(model, runtime, None, device="cpu")
    model.set_weight_export_layout(layout)
    return model


def export(model):
    iterator = build_iter_full_hf_weights(model)
    return dict(iterator()), iterator.weight_names()


def assert_same_bits(actual, expected, name):
    assert actual.dtype == expected.dtype, name
    assert actual.shape == expected.shape, name
    torch_assert_equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8), msg=name)


def test_mxfp8_export_reproduces_the_checkpoint_bit_for_bit(tmp_path):
    config = tiny_config()
    tensors = official_checkpoint(config, torch.Generator().manual_seed(5))
    model = load_tiny(write_checkpoint(tmp_path, config, tensors), "mxfp8")
    exported, names = export(model)
    assert exported.keys() == tensors.keys() == names
    for name, value in tensors.items():
        assert_same_bits(exported[name], value, name)


def test_mxfp8_export_of_moved_weights_is_within_one_quantization_step(tmp_path):
    config = tiny_config()
    generator = torch.Generator().manual_seed(6)
    tensors = official_checkpoint(config, generator)
    model = load_tiny(write_checkpoint(tmp_path, config, tensors), "mxfp8")
    trained = {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mlp.experts.w" in name:
                parameter.mul_(1 + 1e-3 * torch.randn(parameter.shape, generator=generator))
                trained[name] = parameter.float().clone()
    exported, _ = export(model)
    for index in range(config.num_hidden_layers):
        prefix = f"model.layers.{index}.mlp.experts."
        w13 = torch.stack((trained[prefix + "w1"], trained[prefix + "w3"]), dim=2).flatten(1, 2)
        for name, moved in (("w13_weight", w13), ("w2_weight", trained[prefix + "w2"])):
            key = f"model.llm.layers.{index}.mlp.experts.{name}"
            values, scales = exported[key], exported[key + "_scale"]
            assert values.dtype == torch.float8_e4m3fn and scales.dtype == torch.uint8
            decoded = decode_mxfp8(values, scales)
            # One E4M3 step at the moved value: 2^(exponent - 3) for normals, 2^-9 for subnormals, times the scale.
            scale = torch.exp2(scales.float() - 127).repeat_interleave(MXFP8_BLOCK, dim=-1)
            unit = (moved / scale).abs()
            step = torch.exp2(torch.floor(torch.log2(unit.clamp(min=2.0**-6))) - 3) * scale
            assert ((decoded - moved).abs() <= step).all(), key


def test_mxfp8_encoder_rejects_ragged_blocks_and_keeps_meta_shapes():
    with pytest.raises(ValueError, match="multiple of 32"):
        encode_mxfp8(torch.ones(2, 33))
    values, scales = encode_mxfp8(torch.empty(4, 64, device="meta"))
    assert (values.shape, values.dtype, scales.shape, scales.dtype) == (
        (4, 64),
        torch.float8_e4m3fn,
        (4, 2),
        torch.uint8,
    )


def checkpoint_index(config, generator):
    """The tiny official index plus the vision tower (``model.visual.*``), as an Inkling2 VLM checkpoint has it."""
    tensors = official_checkpoint(config, generator)
    model = Inkling2ForCausalLMPrimeRL(config)
    tensors.update({name: value.bfloat16() for name, value in model.state_dict().items() if "visual" in name})
    return tensors


@pytest.mark.parametrize("layout", ["bf16", "mxfp8"])
def test_export_names_map_one_to_one_onto_the_checkpoint_index(tmp_path, layout):
    """Each export name stands for exactly one checkpoint tensor and every checkpoint tensor is exported."""
    config = tiny_config(vision_config=VISION, image_token_id=IMAGE_TOKEN)
    tensors = checkpoint_index(config, torch.Generator().manual_seed(7))
    path = write_checkpoint(tmp_path, config, tensors)
    assert any(name.startswith("model.visual.") for name in CheckpointReader(path).names())
    model = load_tiny(path, layout)
    _, names = export(model)
    if layout == "mxfp8":
        assert names == tensors.keys()
        return
    # bf16: the training names, with gate and up fused back into w13_weight and no scale tensors.
    covered = {}
    for name in tensors:
        if name.endswith("_weight_scale"):
            continue
        targets = weight_targets(name)
        assert targets, name
        export_name = targets[0][0]
        if export_name.endswith(".mlp.experts.w1"):
            export_name = export_name.removesuffix("w1") + "w13_weight"
        elif export_name.endswith(".mlp.experts.w2"):
            export_name = export_name.removesuffix("w2") + "w2_weight"
        assert export_name not in covered, (name, covered.get(export_name))
        covered[export_name] = name
    assert names == covered.keys()


def test_default_layout_is_unchanged_bf16():
    model = Inkling2ForCausalLMPrimeRL(tiny_config())
    assert model.weight_export_layout == "bf16"
    exported, names = export(model)
    assert "model.layers.0.mlp.experts.w13_weight" in names and "lm_head.weight" in names
    assert not any(name.startswith("model.llm.") or name.endswith("_scale") for name in names)
    model.set_weight_export_layout("mxfp8")
    model.set_weight_export_layout("bf16")
    assert export(model)[1] == names
    with pytest.raises(ValueError, match="layout"):
        model.set_weight_export_layout("nvfp4")


@pytest.mark.parametrize("layout", [None, "bf16"])
def test_jobs_export_the_layout_vllm_serves_unless_told_otherwise(tmp_path, layout):
    """A job's model (built from ``Inkling2Options``) exports the official layout by default, so its weights-only
    saves load in vLLM, whose Inkling 2 loader refuses BF16 experts; ``"bf16"`` is an explicit choice."""
    from arctic_platform.model.implementations.inkling2.deepspeed_integration import _adapter_for_inkling2
    from arctic_platform.model.loaders.inkling2 import Inkling2Options

    config = tiny_config()
    tensors = official_checkpoint(config, torch.Generator().manual_seed(9))
    runtime = SimpleNamespace(name=write_checkpoint(tmp_path, config, tensors), ep=1, moe_use_grouped_mm=False)
    options = Inkling2Options() if layout is None else Inkling2Options(weight_export_layout=layout)
    model = _adapter_for_inkling2(options).get_model(runtime, device=torch.device("meta"), dtype=torch.bfloat16)
    load_weights(model, runtime, None, device="cpu")
    exported, names = export(model)
    if layout is None:
        assert names == tensors.keys()
        for name, value in tensors.items():
            assert_same_bits(exported[name], value, name)
    else:
        assert "model.layers.0.mlp.experts.w13_weight" in names
        assert not any(name.startswith("model.llm.") or name.endswith("_scale") for name in names)


MXFP8_QUANTIZATION = {"quant_method": "mxfp8", "fmt": "e4m3", "weight_block_size": [1, 32]}


@pytest.mark.parametrize("layout", ["bf16", "mxfp8"])
def test_weights_only_save_config_matches_its_tensors_and_loads_back(tmp_path, layout):
    """The save's config.json declares MXFP8 only beside MXFP8 tensors, and Arctic's loader reads the save back."""
    import json

    from safetensors.torch import save_file

    from arctic_platform.model import hf_export_config

    config = tiny_config()
    generator = torch.Generator().manual_seed(8)
    (tmp_path / "source").mkdir()
    source = write_checkpoint(tmp_path / "source", config, official_checkpoint(config, generator))
    source_config = json.loads((tmp_path / "source" / "config.json").read_text())
    source_config["quantization_config"] = MXFP8_QUANTIZATION
    (tmp_path / "source" / "config.json").write_text(json.dumps(source_config))
    model = load_tiny(source, layout)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mlp.experts.w" in name:
                parameter.mul_(1 + 1e-2 * torch.randn(parameter.shape, generator=generator))
    exported, _ = export(model)
    saved = tmp_path / "saved"
    saved.mkdir()
    save_file({name: value.contiguous() for name, value in exported.items()}, saved / "model.safetensors")
    saved_config = hf_export_config(model, source_config)
    (saved / "config.json").write_text(json.dumps(saved_config))

    if layout == "mxfp8":
        assert saved_config["quantization_config"] == MXFP8_QUANTIZATION
        assert any(value.dtype == torch.float8_e4m3fn for value in exported.values())
    else:
        assert "quantization_config" not in saved_config and "quantization_config" not in saved_config["text_config"]
        assert not any(value.dtype in (torch.float8_e4m3fn, torch.uint8) for value in exported.values())
        assert source_config["quantization_config"] == MXFP8_QUANTIZATION
    reloaded = load_tiny(str(saved), layout)
    if layout == "bf16":
        state = dict(model.named_parameters())
        for name, parameter in reloaded.named_parameters():
            torch_assert_equal(parameter, state[name], msg=name)
    again, _ = export(reloaded)
    assert again.keys() == exported.keys()
    for name, value in exported.items():
        assert_same_bits(again[name], value, name)


def test_export_config_leaves_other_models_alone():
    from arctic_platform.model import hf_export_config

    config = {"model_type": "other", "quantization_config": MXFP8_QUANTIZATION}
    assert hf_export_config(torch.nn.Linear(2, 2), config) is config


def test_sync_export_layout_follows_the_sampler_and_restores_the_model():
    """A weight sync exports in the layout the sampler serves (``"mxfp8"``: checkpoint names, E4M3 + UE8M0 experts)
    and leaves the model's own layout, which weights-only saves use, as it was."""
    from arctic_platform.model import sync_export_layout

    model = Inkling2ForCausalLMPrimeRL(tiny_config())
    _, bf16_names = export(model)
    with sync_export_layout(model, "mxfp8"):
        exported, _ = export(model)
    assert model.weight_export_layout == "bf16" and export(model)[1] == bf16_names
    w13 = "model.llm.layers.0.mlp.experts.w13_weight"
    assert exported[w13].dtype == torch.float8_e4m3fn and exported[w13 + "_scale"].dtype == torch.uint8
    assert not any(name.startswith("model.layers.") for name in exported)
    with sync_export_layout(model, None):
        assert export(model)[1] == bf16_names
    with pytest.raises(ValueError, match="has no export layouts"):
        with sync_export_layout(torch.nn.Linear(2, 2), "mxfp8"):
            pass


@pytest.mark.parametrize("layout", ["bf16", "mxfp8", "full"])
def test_trainer_export_matches_the_receiver_fixture(layout, tmp_path):
    """The vLLM-side sync test feeds ``fixtures/inkling2_export_*.safetensors`` as the trainer's export; the trainer
    must still emit exactly those names, in that order, with those bits. The export runs as the fixture was made: in a
    child on PyTorch's portable CPU kernels (``make_inkling2_export.exported``), so the seeded init is the same on
    every host (x86's AVX2 ``normal_`` can differ from it by an fp32 ulp, which flips bf16 bits)."""
    from safetensors import safe_open

    from tests.inference.weight_sync.fixtures import make_inkling2_export as fixture

    with safe_open(str(fixture.FIXTURES / f"inkling2_export_{layout}.safetensors"), "pt") as f:
        expected = [(name, f.get_tensor(name)) for name in f.metadata()["order"].split(",")]
    actual = fixture.exported(layout, tmp_path / f"{layout}.safetensors")
    assert [name for name, _ in actual] == [name for name, _ in expected]
    for (name, value), (_, want) in zip(actual, expected):
        assert value.device.type == "cpu", name
        if value.dtype == want.dtype and value.shape == want.shape:
            differ = int((value.contiguous().view(torch.uint8) != want.contiguous().view(torch.uint8)).sum())
            name = f"{name}: {differ} of {want.numel() * want.element_size()} bytes differ"
        assert_same_bits(value, want, name)
