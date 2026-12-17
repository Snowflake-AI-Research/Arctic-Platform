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

"""MXFP8 expert encoding on the weights' own device, in bounded pieces, for the Inkling 2 ``"mxfp8"`` sync."""

import pytest
import torch

from arctic_platform.common import mxfp8
from arctic_platform.common.mxfp8 import E4M3_MAX
from arctic_platform.common.mxfp8 import E4M3_ROUNDS_TO_MAX
from arctic_platform.common.mxfp8 import encode_mxfp8
from arctic_platform.common.mxfp8 import encode_mxfp8_in_pieces
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import torch_assert_equal
from tests.model.test_inkling2_training import tiny_config
from tests.model.test_inkling2_training import write_checkpoint
from tests.model.test_inkling2_weight_export import assert_same_bits
from tests.model.test_inkling2_weight_export import export
from tests.model.test_inkling2_weight_export import load_tiny
from tests.model.test_inkling2_weight_export import official_checkpoint


def expert_blocks(dtype=torch.bfloat16):
    """Random experts with edge-case blocks: zeros, +-448, +-464, powers of two, bf16 subnormals and the bf16 max."""
    generator = torch.Generator().manual_seed(11)
    weights = torch.randn((5, 6, 128), generator=generator) * torch.exp2(torch.randint(-30, 30, (5, 6, 1)).float())
    weights[0, 0] = 0
    weights[0, 1, :32] = E4M3_MAX
    weights[0, 1, 32:64] = -E4M3_MAX
    weights[0, 1, 64:96] = E4M3_ROUNDS_TO_MAX
    weights[0, 1, 96:] = -E4M3_ROUNDS_TO_MAX * 2.0**-20
    weights[1, 0] = torch.exp2(torch.arange(-64, 64).float())
    tiny = torch.finfo(torch.bfloat16).smallest_normal
    weights[1, 1, :64] = tiny * torch.linspace(-1, 1, 64)
    weights[1, 1, 64:96] = tiny * 2.0**-7
    weights[1, 1, 96:] = torch.finfo(torch.bfloat16).max
    weights[2, 0, :31] = 0
    return weights.to(dtype)


def assert_same_encoding(actual, expected):
    for got, want in zip(actual, expected):
        assert got.dtype == want.dtype and got.shape == want.shape
        # Bit for bit: the encodings' bytes, compared with rtol and atol 0.
        torch_assert_equal(got.cpu().view(torch.uint8), want.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("piece", [1, 2 * 6 * 128, 10**9])
def test_pieces_encode_the_same_bits_as_one_call(dtype, piece):
    weights = expert_blocks(dtype)
    assert_same_encoding(encode_mxfp8_in_pieces(weights, piece), encode_mxfp8(weights))


@pytest.mark.integration
@require_torch_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_encode_equals_cpu_encode_bit_for_bit(dtype):
    weights = expert_blocks(dtype)
    random = (torch.randn((8, 64, 4096), generator=torch.Generator().manual_seed(12)) * 0.02).to(dtype)
    for blocks in (weights, random):
        on_gpu = encode_mxfp8_in_pieces(blocks.cuda(), 64 * 4096)
        assert all(tensor.is_cuda for tensor in on_gpu)
        assert_same_encoding(on_gpu, encode_mxfp8(blocks))


def test_no_fp32_copy_is_larger_than_one_piece(monkeypatch):
    weights = expert_blocks()
    widened = []
    encode = mxfp8.encode_mxfp8

    def recording(piece):
        widened.append(piece.numel())
        return encode(piece)

    monkeypatch.setattr(mxfp8, "encode_mxfp8", recording)
    encode_mxfp8_in_pieces(weights, 2 * 6 * 128)
    assert widened == [2 * 6 * 128, 2 * 6 * 128, 6 * 128]
    widened.clear()
    # A piece smaller than one expert still encodes one expert at a time.
    encode_mxfp8_in_pieces(weights, 1)
    assert widened == [6 * 128] * 5


def test_device_encoded_mxfp8_export_matches_the_host_encoded_one(tmp_path, monkeypatch):
    """The sync's device encode gives the names, shapes and bytes the whole-tensor host encode gave, on moved
    weights (so experts are re-quantized), and only the routed experts are encoded on the device."""
    config = tiny_config()
    generator = torch.Generator().manual_seed(13)
    model = load_tiny(write_checkpoint(tmp_path, config, official_checkpoint(config, generator)), "mxfp8")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mlp.experts.w" in name:
                parameter.mul_(1 + 1e-2 * torch.randn(parameter.shape, generator=generator))
    encoded = []
    encoder = model.export_device_encoder

    def recording(name):
        found = encoder(name)
        if found is not None:
            encoded.append(name)
        return found

    monkeypatch.setattr(model, "export_device_encoder", recording)
    exported, names = export(model)
    assert sorted(encoded) == sorted(
        f"model.layers.{index}.mlp.experts.{weight}"
        for index in range(config.num_hidden_layers)
        for weight in ("w1", "w2", "w3")
    )
    monkeypatch.setattr(model, "export_device_encoder", lambda name: None)
    host_encoded, host_names = export(model)
    assert list(exported) == list(host_encoded) and names == host_names == exported.keys()
    for name, value in host_encoded.items():
        assert_same_bits(exported[name], value, name)


def test_bf16_layout_encodes_nothing_on_the_device(tmp_path):
    config = tiny_config()
    model = load_tiny(write_checkpoint(tmp_path, config, official_checkpoint(config, torch.Generator())), "bf16")
    assert model.export_device_encoder("model.layers.0.mlp.experts.w1") is None
    model.set_weight_export_layout("mxfp8")
    assert model.export_device_encoder("model.layers.0.mlp.experts.w1") is encode_mxfp8_in_pieces
    assert model.export_device_encoder("model.layers.0.mlp.shared_experts.gate_proj.weight") is None
