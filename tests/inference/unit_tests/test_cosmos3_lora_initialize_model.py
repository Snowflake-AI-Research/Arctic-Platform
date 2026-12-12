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

"""Cosmos3's LoRA model class built the way vLLM's engine builds it: ``initialize_model``.

``initialize_model`` passes ``vllm_config`` and ``prefix`` only to a class whose ``__init__`` names both; a class
that takes ``*args, **kwargs`` gets neither and fails in the upstream constructor. CPU only, on a tiny random
``cosmos3_omni`` config with the layout of nvidia/Cosmos3-Nano's (Qwen3-VL text and vision configs, merge 2).
"""

from __future__ import annotations

import json
import socket

import pytest
import torch

pytest.importorskip("vllm")
pytest.importorskip("vllm.model_executor.models.cosmos3")
transformers = pytest.importorskip("transformers")
if "cosmos3_omni" not in transformers.models.auto.configuration_auto.CONFIG_MAPPING_NAMES:
    pytest.skip("this transformers has no cosmos3_omni", allow_module_level=True)

from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig  # noqa: E402
from vllm.config import DeviceConfig  # noqa: E402
from vllm.config import LoadConfig  # noqa: E402
from vllm.config import LoRAConfig  # noqa: E402
from vllm.config import ModelConfig  # noqa: E402
from vllm.config import VllmConfig  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader  # noqa: E402
from vllm.model_executor.model_loader.utils import initialize_model  # noqa: E402

from arctic_platform.inference.vllm.cosmos3_lora_model import HF_LM_PREFIX  # noqa: E402
from arctic_platform.inference.vllm.cosmos3_lora_model import Cosmos3LoRAForConditionalGeneration  # noqa: E402

LAYERS = 2
PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tiny_config():
    config = AutoConfig.for_model(
        "cosmos3_omni",
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
        tie_word_embeddings=False,
        text_config={
            "model_type": "qwen3_vl_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 256,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
            "rope_theta": 5000000,
        },
        vision_config={
            "model_type": "qwen3_vl",
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
    )
    config.architectures = ["Cosmos3ForConditionalGeneration"]
    return config


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("cosmos3_omni")
    _tiny_config().save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def single_rank():
    """A one-rank gloo group with tensor and pipeline parallel size 1, torn down afterwards."""
    parallel_state.init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{_free_port()}",
        backend="gloo",
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        parallel_state.ensure_model_parallel_initialized(1, 1)
    yield
    parallel_state.destroy_model_parallel()
    parallel_state.destroy_distributed_environment()


def _model_config(model_dir):
    return ModelConfig(
        model=model_dir,
        tokenizer=model_dir,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=128,
        enforce_eager=True,
    )


def _build(model_dir, lora_config):
    model_config = _model_config(model_dir)
    vllm_config = VllmConfig(
        model_config=model_config, device_config=DeviceConfig(device="cpu"), lora_config=lora_config
    )
    # float32 is torch's default dtype, the config's dtype.
    with set_current_vllm_config(vllm_config), torch.device("cpu"):
        return initialize_model(vllm_config=vllm_config, model_class=Cosmos3LoRAForConditionalGeneration)


def _served(model, name):
    # vLLM's LoRA manager binds a packed projection's adapter to the module that packs it.
    parent, leaf = name.rsplit(".", 1)
    packed = type(model).packed_modules_mapping
    return f"{parent}.{next((k for k, v in packed.items() if leaf in v), leaf)}"


def test_cosmos3_lora_model_builds_through_vllm_initialize_model_with_lora(model_dir, single_rank):
    model = _build(model_dir, LoRAConfig(max_lora_rank=8, max_loras=1))
    assert isinstance(model, Cosmos3LoRAForConditionalGeneration)
    modules = {name for name, _ in model.named_modules()}
    mapper = model.hf_to_vllm_mapper
    assert HF_LM_PREFIX in mapper.orig_to_new_prefix
    # Every layer and projection of a Hugging Face-named adapter lands on its own served module.
    for i in range(LAYERS):
        for proj in PROJECTIONS:
            attn_or_mlp = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            (mapped,) = mapper.apply_list([f"{HF_LM_PREFIX}layers.{i}.{attn_or_mlp}.{proj}.weight"])
            served = _served(model, mapped[: -len(".weight")])
            assert served in modules
            assert f"layers.{i}.{attn_or_mlp}." in served


def test_cosmos3_lora_model_builds_through_vllm_initialize_model_without_lora(model_dir, single_rank):
    model = _build(model_dir, None)
    assert isinstance(model, Cosmos3LoRAForConditionalGeneration)
    # The base checkpoint's flat layer names still reach the served decoder layers.
    modules = {name for name, _ in model.named_modules()}
    (mapped,) = model.hf_to_vllm_mapper.apply_list(["layers.0.self_attn.o_proj.weight"])
    assert mapped[: -len(".weight")] in modules


# Flat tensor names, as the checkpoint's own shards and a ``save_pretrained`` export name them.
_TEXT_TENSOR = "layers.0.self_attn.o_proj.weight"
_VISION_TENSOR = "blocks.0.attn.proj.weight"


def _write_shard(path, *names):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: torch.zeros(2, 2) for name in names}, str(path))


def _weights_read(model_dir, model):
    # A sorted list, not a set: a file read on top of the shards shows up as a repeated name.
    loader = DefaultModelLoader(LoadConfig())
    return sorted(name for name, _ in loader.get_all_weights(_model_config(model_dir), model))


def test_cosmos3_lora_model_reads_the_checkpoints_own_folders(tmp_path, single_rank):
    _tiny_config().save_pretrained(tmp_path)
    _write_shard(tmp_path / "transformer" / "model.safetensors", _TEXT_TENSOR)
    _write_shard(tmp_path / "vision_encoder" / "model.safetensors", _VISION_TENSOR)
    index = {"transformer/model.safetensors": _TEXT_TENSOR, "vision_encoder/model.safetensors": _VISION_TENSOR}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {name: shard for shard, name in index.items()}})
    )
    model = _build(str(tmp_path), LoRAConfig(max_lora_rank=8, max_loras=1))
    assert model.allow_patterns_overrides == Cosmos3LoRAForConditionalGeneration.allow_patterns_overrides
    assert model.allow_patterns_overrides is not None
    assert _weights_read(str(tmp_path), model) == sorted([_TEXT_TENSOR, _VISION_TENSOR])


def _write_root_sharded(model_dir):
    # A save_pretrained export: the same flat names, sharded at the root, with its index.
    _tiny_config().save_pretrained(model_dir)
    _write_shard(model_dir / "model-00001-of-00002.safetensors", _TEXT_TENSOR)
    _write_shard(model_dir / "model-00002-of-00002.safetensors", _VISION_TENSOR)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    _TEXT_TENSOR: "model-00001-of-00002.safetensors",
                    _VISION_TENSOR: "model-00002-of-00002.safetensors",
                },
            }
        )
    )


def test_cosmos3_lora_model_reads_a_root_sharded_checkpoint(tmp_path, single_rank):
    _write_root_sharded(tmp_path)
    _write_shard(tmp_path / "default" / "adapter_model.safetensors", "lora_A.weight")
    model = _build(str(tmp_path), LoRAConfig(max_lora_rank=8, max_loras=1))
    # No override: vLLM's own patterns and index filtering choose the root files.
    assert model.allow_patterns_overrides is None
    assert _weights_read(str(tmp_path), model) == sorted([_TEXT_TENSOR, _VISION_TENSOR])


@pytest.mark.parametrize(
    "stray, names",
    [
        ("adapter_model.safetensors", ["base_model.model.layers.0.self_attn.o_proj.lora_A.weight"]),
        ("model.safetensors", [_TEXT_TENSOR, _VISION_TENSOR]),
    ],
    ids=["root-adapter", "single-file-copy"],
)
def test_cosmos3_lora_model_skips_root_files_the_index_does_not_name(tmp_path, single_rank, stray, names):
    # A root safetensors file next to the indexed shards is not a base-weight shard: reading it would load an
    # adapter as base weights, or every tensor twice.
    _write_root_sharded(tmp_path)
    _write_shard(tmp_path / stray, *names)
    model = _build(str(tmp_path), LoRAConfig(max_lora_rank=8, max_loras=1))
    assert model.allow_patterns_overrides is None
    assert _weights_read(str(tmp_path), model) == sorted([_TEXT_TENSOR, _VISION_TENSOR])
