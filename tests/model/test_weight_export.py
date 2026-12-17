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
from __future__ import annotations

import json
import sys
import weakref
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arctic_platform.model import PEFT_ADAPTER_DIRNAME
from arctic_platform.model import WeightExportContract
from arctic_platform.model import gather_peft_adapter_state_dict
from arctic_platform.model import hf_checkpoint_name_map
from arctic_platform.model import hf_export_parameter_name
from arctic_platform.model import hf_sync_name_map
from arctic_platform.model import iter_lora_weights
from arctic_platform.model import iter_model_weights
from arctic_platform.model import read_checkpoint_weight_names
from arctic_platform.model import requires_hf_weight_sync
from arctic_platform.model import save_hf_pretrained
from arctic_platform.model import save_peft_adapters
from arctic_platform.model import supports_weight_format
from arctic_platform.model.weight_export import register_weight_export
from arctic_platform.model.weight_export import transfer_weight_export
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal


class _Model(nn.Module):
    def __init__(self, parameters=(), peft_config=None):
        super().__init__()
        self._parameters_for_test = list(parameters)
        self.peft_config = peft_config

    def named_parameters(self, *args, **kwargs):
        del args, kwargs
        return iter(self._parameters_for_test)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ),
        (
            "model.layers.0.self_attn.q_proj._checkpoint_wrapped_module.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ),
        (
            "model.layers.0.mlp.experts.base_layer.base_layer.w1.weight",
            "model.layers.0.mlp.experts.w1",
        ),
        (
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight",
            None,
        ),
    ],
)
def test_hf_export_parameter_name(name, expected):
    assert hf_export_parameter_name(name) == expected


def test_registered_weight_export_survives_model_replacement():
    source = nn.Linear(2, 2)
    target = nn.Sequential(source)

    def hf_builder(model):
        return lambda: iter((("registered.weight", next(model.parameters())),))

    register_weight_export(source, WeightExportContract(hf=hf_builder))
    transfer_weight_export(source, target)

    assert supports_weight_format(target, "hf")
    assert not supports_weight_format(target, "vllm")
    names = [
        name
        for name, _ in iter_model_weights(
            target,
            "hf",
            is_master=True,
            is_zero3=False,
        )
    ]
    assert names == ["registered.weight"]
    assert not hasattr(target, "_iter_full_hf_weights")


def test_iter_model_weights_forwards_complete_hf_export_mode():
    model = nn.Linear(2, 2)
    received = []

    def hf_builder(_model):
        def iterator(*, include_skipped=False):
            received.append(include_skipped)
            yield "registered.weight", model.weight

        return iterator

    register_weight_export(model, WeightExportContract(hf=hf_builder))

    assert [
        name
        for name, _ in iter_model_weights(
            model,
            "hf",
            is_master=True,
            is_zero3=False,
            include_skipped=True,
        )
    ] == ["registered.weight"]
    assert received == [True]


@pytest.mark.parametrize("is_master", [False, True])
@pytest.mark.parametrize("include_skipped", [False, True])
@pytest.mark.parametrize("coordinated", [False, True])
@pytest.mark.parametrize("after_tensor", [False, True])
def test_checkpoint_coordinated_abort_boundary(is_master, include_skipped, coordinated, after_tensor):
    from arctic_platform.model.weight_export import CollectiveWeightExportError

    model = nn.Linear(2, 2)
    error_type = CollectiveWeightExportError if coordinated else RuntimeError
    reached = []

    def builder(_model):
        def iterator(*, include_skipped=False):
            if after_tensor:
                reached.append("ordinary stream completed")
                if is_master:
                    yield "registered.weight", model.weight
            raise error_type("coordinated sidecar failure")
            yield "unreachable", model.weight

        return iterator

    register_weight_export(model, WeightExportContract(hf=builder))
    stream = iter_model_weights(model, "hf", is_master=is_master, is_zero3=False, include_skipped=include_skipped)
    if coordinated and include_skipped and not is_master:
        assert list(stream) == []
    else:
        with pytest.raises(error_type, match="coordinated sidecar failure"):
            list(stream)
    assert reached == (["ordinary stream completed"] if after_tensor else [])


def test_iter_lora_weights_normalizes_dense_adapter_names():
    tensor = torch.ones(2, 2)
    model = _Model(
        [
            (
                "base_model.model.q_proj.lora_A.default.weight",
                SimpleNamespace(requires_grad=True, data=tensor),
            )
        ],
        peft_config={"default": SimpleNamespace(r=8)},
    )

    assert list(iter_lora_weights(model, is_master=True, is_zero3=False)) == [
        ("base_model.model.q_proj.lora_A.weight", tensor)
    ]


def test_iter_lora_weights_reshapes_expert_adapters(monkeypatch):
    num_experts, rank, hidden, intermediate = 4, 8, 16, 32
    lora_a = torch.arange(num_experts * rank * hidden, dtype=torch.float32).reshape(num_experts * rank, hidden)
    lora_b = torch.arange(intermediate * num_experts * rank, dtype=torch.float32).reshape(
        intermediate, num_experts * rank
    )

    def fake_iter(_model):
        yield (
            "model.layers.0.mlp.experts",
            "w1",
            "A",
            SimpleNamespace(
                data=lora_a,
                group_name=None,
                allreduce=True,
            ),
            rank,
        )
        yield (
            "model.layers.0.mlp.experts",
            "w1",
            "B",
            SimpleNamespace(
                data=lora_b,
                group_name=None,
                allreduce=True,
            ),
            rank,
        )

    monkeypatch.setattr(
        "arctic_platform.model.weight_export._iter_param_wrapper_expert_loras",
        fake_iter,
    )
    model = _Model(peft_config={"default": SimpleNamespace(r=rank)})
    exported = [
        (name, tuple(tensor.shape))
        for name, tensor in iter_lora_weights(
            model,
            is_master=True,
            is_zero3=False,
        )
    ]
    assert exported == [
        ("model.layers.0.mlp.experts.w1.lora_A.weight", (num_experts, rank, hidden)),
        (
            "model.layers.0.mlp.experts.w1.lora_B.weight",
            (num_experts, intermediate, rank),
        ),
    ]


def test_gather_peft_adapter_state_dict_uses_expert_layout(monkeypatch):
    # Rank 2, one expert per EP rank: A rows are (expert, r), B columns are (r, expert) with the expert fastest.
    a_shards = [torch.ones(2, 3), torch.full((2, 3), 2)]
    b_shards = [torch.ones(4, 2), torch.full((4, 2), 2)]
    model = _Model(
        [
            (
                "model.layers.0.mlp.experts.lora_A.default.weight",
                SimpleNamespace(data=a_shards[0], group_name="ep_size_2", allreduce=False),
            ),
            (
                "model.layers.0.mlp.experts.lora_B.default.weight",
                SimpleNamespace(data=b_shards[0], group_name="ep_size_2", allreduce=False),
            ),
        ],
        peft_config={"default": SimpleNamespace(r=2)},
    )

    group = object()
    groups_module = ModuleType("deepspeed.utils.groups")
    groups_module._get_expert_parallel_group = lambda _name: group
    utils_module = ModuleType("deepspeed.utils")
    utils_module.__path__ = []
    utils_module.groups = groups_module
    deepspeed_module = ModuleType("deepspeed")
    deepspeed_module.__path__ = []
    deepspeed_module.utils = utils_module
    monkeypatch.setitem(sys.modules, "deepspeed", deepspeed_module)
    monkeypatch.setitem(sys.modules, "deepspeed.utils", utils_module)
    monkeypatch.setitem(sys.modules, "deepspeed.utils.groups", groups_module)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    shard_sets = iter((a_shards, b_shards))

    def all_gather(outputs, local, group=None):
        expected = next(shard_sets)
        for output, shard in zip(outputs, expected, strict=True):
            output.copy_(shard)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    state = gather_peft_adapter_state_dict(model, rank=0, is_zero3=False)

    torch.testing.assert_close(
        state["model.layers.0.mlp.experts.lora_A.default.weight"], torch.tensor([[1.0] * 3] * 2 + [[2.0] * 3] * 2)
    )
    torch.testing.assert_close(
        state["model.layers.0.mlp.experts.lora_B.default.weight"], torch.tensor([[1.0, 2.0, 1.0, 2.0]] * 4)
    )


def test_gather_peft_adapter_state_dict_uses_each_adapters_rank(monkeypatch):
    # Two adapters, one expert per EP rank. Each lora_B view uses that adapter's r, so the ranks interleave
    # separately: r=2 stays [1, 2, 1, 2], r=4 interleaves four columns per expert.
    a_default = [torch.ones(2, 3), torch.full((2, 3), 2.0)]
    b_default = [torch.ones(4, 2), torch.full((4, 2), 2.0)]
    a_other = [torch.ones(4, 3), torch.full((4, 3), 3.0)]
    b_other = [torch.ones(4, 4), torch.full((4, 4), 3.0)]
    model = _Model(
        [
            (
                "model.layers.0.mlp.experts.lora_A.default.weight",
                SimpleNamespace(data=a_default[0], group_name="ep_size_2", allreduce=False),
            ),
            (
                "model.layers.0.mlp.experts.lora_B.default.weight",
                SimpleNamespace(data=b_default[0], group_name="ep_size_2", allreduce=False),
            ),
            (
                "model.layers.0.mlp.experts.lora_A.other.weight",
                SimpleNamespace(data=a_other[0], group_name="ep_size_2", allreduce=False),
            ),
            (
                "model.layers.0.mlp.experts.lora_B.other.weight",
                SimpleNamespace(data=b_other[0], group_name="ep_size_2", allreduce=False),
            ),
        ],
        peft_config={"default": SimpleNamespace(r=2), "other": SimpleNamespace(r=4)},
    )

    group = object()
    groups_module = ModuleType("deepspeed.utils.groups")
    groups_module._get_expert_parallel_group = lambda _name: group
    utils_module = ModuleType("deepspeed.utils")
    utils_module.__path__ = []
    utils_module.groups = groups_module
    deepspeed_module = ModuleType("deepspeed")
    deepspeed_module.__path__ = []
    deepspeed_module.utils = utils_module
    monkeypatch.setitem(sys.modules, "deepspeed", deepspeed_module)
    monkeypatch.setitem(sys.modules, "deepspeed.utils", utils_module)
    monkeypatch.setitem(sys.modules, "deepspeed.utils.groups", groups_module)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    shard_sets = iter((a_default, b_default, a_other, b_other))

    def all_gather(outputs, local, group=None):
        expected = next(shard_sets)
        for output, shard in zip(outputs, expected, strict=True):
            output.copy_(shard)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    state = gather_peft_adapter_state_dict(model, rank=0, is_zero3=False)

    torch.testing.assert_close(
        state["model.layers.0.mlp.experts.lora_B.default.weight"], torch.tensor([[1.0, 2.0, 1.0, 2.0]] * 4)
    )
    torch.testing.assert_close(
        state["model.layers.0.mlp.experts.lora_B.other.weight"],
        torch.tensor([[1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0]] * 4),
    )


class _Base:
    def __init__(self):
        self.saved_state = None

    def save_pretrained(self, path, state_dict=None, **_kwargs):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.saved_state = state_dict
        (Path(path) / "config.json").write_text("{}")


class _PeftModel(_Model):
    def __init__(self, base):
        super().__init__(
            [
                ("base_model.model.proj.base_layer.weight", torch.ones(2, 2)),
                ("base_model.model.proj.lora_A.default.weight", torch.ones(1, 2)),
            ],
            peft_config={"default": object()},
        )
        self.base = base

    def get_base_model(self):
        return self.base


def test_hf_checkpoint_contract(tmp_path):
    base = _Base()
    model = _PeftModel(base)

    save_hf_pretrained(model, str(tmp_path))

    assert set(base.saved_state) == {"proj.weight"}


class _AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)

    def forward(self, hidden):
        return hidden + self.q_proj(hidden)


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(_AttentionBlock() for _ in range(2))

    def forward(self, hidden):
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


def test_peft_adapter_checkpoint_strips_activation_checkpoint_wrappers(tmp_path):
    from peft import LoraConfig
    from peft import PeftModel
    from peft import get_peft_model
    from safetensors.torch import load_file
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    torch.manual_seed(0)
    base = _Decoder()
    reference = _Decoder()
    reference.load_state_dict(base.state_dict())
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"]))
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(parameter)
    # Activation checkpointing wraps the blocks after PEFT, as the gradient-checkpointing patch does.
    layers = model.base_model.model.layers
    for index in range(len(layers)):
        layers[index] = checkpoint_wrapper(layers[index])
    assert any("_checkpoint_wrapped_module" in name for name, _ in model.named_parameters())

    save_peft_adapters(model, str(tmp_path))

    adapter_dir = tmp_path / PEFT_ADAPTER_DIRNAME
    saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
    assert set(saved) == {
        f"base_model.model.layers.{index}.q_proj.lora_{kind}.weight" for index in range(2) for kind in "AB"
    }
    trained = {name.replace("._checkpoint_wrapped_module", ""): p for name, p in model.named_parameters()}
    for key, tensor in saved.items():
        torch.testing.assert_close(tensor, trained[key.replace(".weight", ".default.weight")], rtol=0, atol=0)

    hidden = torch.randn(3, 8)
    reloaded = PeftModel.from_pretrained(reference, str(adapter_dir))
    with torch.no_grad():
        torch.testing.assert_close(reloaded(hidden), model(hidden))


def test_save_peft_adapters_writes_the_families_served_lora_names(tmp_path):
    from peft import LoraConfig
    from peft import get_peft_model
    from safetensors.torch import load_file
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    from arctic_platform.model.implementations.deepseek_v4.converting_deepseek_v4 import vllm_lora_name as served_name

    class _Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_a_proj = nn.Linear(4, 4, bias=False)
            self.kv_proj = nn.Linear(4, 4, bias=False)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _Attention()

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Layer() for _ in range(2)])

    class _Family(nn.Module):
        vllm_lora_name = staticmethod(served_name)

        def __init__(self):
            super().__init__()
            self.model = _Inner()

    lora = LoraConfig(r=4, lora_alpha=4, target_modules=r".*self_attn\.(q_a_proj|kv_proj)$", init_lora_weights=False)
    model = get_peft_model(_Family(), lora)
    layers = model.base_model.model.model.layers
    for index, layer in enumerate(layers):
        layers[index] = checkpoint_wrapper(layer)

    save_peft_adapters(model, str(tmp_path))

    adapter_dir = tmp_path / PEFT_ADAPTER_DIRNAME
    saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
    assert set(saved) == {
        f"base_model.model.layers.{index}.attn.{module}.lora_{kind}.weight"
        for index in range(2)
        for module in ("wq_a", "wkv")
        for kind in "AB"
    }
    trained = {
        name.replace("._checkpoint_wrapped_module", "").replace(".default.weight", ".weight"): p
        for name, p in model.named_parameters()
        if "lora_" in name
    }
    for name, parameter in trained.items():
        torch.testing.assert_close(saved[served_name(name)], parameter, rtol=0, atol=0)
    with open(adapter_dir / "adapter_config.json") as f:
        assert json.load(f)["target_modules"] == ["wkv", "wq_a"]


def test_save_peft_adapters_writes_peft_names_under_activation_checkpointing(tmp_path):
    from peft import LoraConfig
    from peft import get_peft_model
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
    from transformers import LlamaConfig
    from transformers import LlamaForCausalLM

    def pack(wrap):
        torch.manual_seed(0)
        config = LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            vocab_size=128,
        )
        targets = ["q_proj", "o_proj", "embed_tokens"]
        lora = LoraConfig(r=8, lora_alpha=8, target_modules=targets, init_lora_weights=False)
        model = get_peft_model(LlamaForCausalLM(config), lora)
        if wrap:
            layers = model.base_model.model.model.layers
            for index, layer in enumerate(layers):
                layers[index] = checkpoint_wrapper(layer)
        save_peft_adapters(model, str(tmp_path / f"wrap_{wrap}"))
        return model, load_file(tmp_path / f"wrap_{wrap}" / PEFT_ADAPTER_DIRNAME / "adapter_model.safetensors")

    plain_model, plain = pack(wrap=False)
    _, wrapped = pack(wrap=True)

    expected = get_peft_model_state_dict(plain_model, save_embedding_layers=False)
    assert len(plain) == 10
    assert plain.keys() == expected.keys()
    assert all(torch.equal(plain[name], expected[name]) for name in expected)
    assert wrapped.keys() == plain.keys()
    assert all(torch.equal(wrapped[name], plain[name]) for name in plain)


class _AdapterBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.head = nn.Linear(4, 2, bias=False)
        self.embed = nn.Embedding(8, 4)
        self.config = {"model_type": "test"}

    def forward(self, hidden):
        return self.head(self.proj(hidden))


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("adapter_names", [("default",), ("trained",), ("default", "trained"), ("first", "second")])
def test_peft_checkpoint_roundtrip_preserves_trained_tensors(tmp_path, wrapped, adapter_names):
    from peft import LoraConfig
    from peft import PeftModel
    from peft import get_peft_model
    from safetensors.torch import load_file
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    set_seed(0)
    config = LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "embed"], modules_to_save=["head"])
    model = get_peft_model(_AdapterBase(), config, adapter_name=adapter_names[0])
    for adapter_name in adapter_names[1:]:
        model.add_adapter(adapter_name, config)
    expected = {}
    for index, adapter_name in enumerate(adapter_names):
        with torch.no_grad():
            model.base_model.model.proj.lora_A[adapter_name].weight.fill_(0.25 + index)
            model.base_model.model.proj.lora_B[adapter_name].weight.fill_(0.5 + index)
            model.base_model.model.head.modules_to_save[adapter_name].weight.fill_(0.75 + index)
            model.base_model.model.embed.lora_embedding_A[adapter_name].fill_(0.125 + index)
            model.base_model.model.embed.lora_embedding_B[adapter_name].fill_(0.375 + index)
        expected[adapter_name] = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if adapter_name in name.split(".") and ("lora_" in name or "modules_to_save" in name)
        }
    if wrapped:
        model.base_model.model.proj = checkpoint_wrapper(model.base_model.model.proj)
        model.base_model.model.head = checkpoint_wrapper(model.base_model.model.head)
        model.base_model.model.embed = checkpoint_wrapper(model.base_model.model.embed)

    save_peft_adapters(model, str(tmp_path))

    for adapter_name in adapter_names:
        adapter = tmp_path / PEFT_ADAPTER_DIRNAME
        if adapter_name != "default":
            adapter /= adapter_name
        saved = load_file(adapter / "adapter_model.safetensors")
        assert len(saved) == 5
        assert all("_checkpoint_wrapped_module" not in name for name in saved)
        reloaded = PeftModel.from_pretrained(_AdapterBase(), adapter, adapter_name=adapter_name)
        actual = {
            name: parameter.detach()
            for name, parameter in reloaded.named_parameters()
            if "lora_" in name or "modules_to_save" in name
        }
        assert actual.keys() == expected[adapter_name].keys()
        for name, tensor in expected[adapter_name].items():
            torch_assert_equal(actual[name], tensor, msg=name)


@pytest.mark.parametrize("is_zero3", [False, True])
@pytest.mark.parametrize("keep_checkpoint_wrappers", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_gather_peft_adapter_state_dict_preserves_public_name_contract(
    monkeypatch, is_zero3, keep_checkpoint_wrappers, rank
):
    from peft import LoraConfig
    from peft import get_peft_model
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = get_peft_model(_AdapterBase(), LoraConfig(r=2, target_modules=["proj"]))
    model.base_model.model.proj = checkpoint_wrapper(model.base_model.model.proj)
    live = {name: parameter for name, parameter in model.named_parameters() if "lora_" in name}
    entered = []

    class GatheredParameters:
        def __init__(self, parameters, modifier_rank):
            assert [id(parameter) for parameter in parameters] == [id(parameter) for parameter in live.values()]
            assert modifier_rank == 0

        def __enter__(self):
            entered.append(True)

        def __exit__(self, *_exc):
            pass

    if is_zero3:
        _install_gathered_parameters(monkeypatch, GatheredParameters)
    kwargs = dict(keep_checkpoint_wrappers=True) if keep_checkpoint_wrappers else {}
    state = gather_peft_adapter_state_dict(model, rank=rank, is_zero3=is_zero3, **kwargs)

    assert entered == ([True] if is_zero3 else [])
    if rank != 0:
        assert state == {}
        return
    expected = {
        name if keep_checkpoint_wrappers else name.replace("._checkpoint_wrapped_module", ""): parameter
        for name, parameter in live.items()
    }
    assert state.keys() == expected.keys()
    for name, tensor in state.items():
        torch_assert_equal(tensor, expected[name])


@pytest.mark.parametrize("wrapped", [False, True])
def test_peft_checkpoint_handles_shared_adapter_storage(tmp_path, wrapped):
    from peft import LoraConfig
    from peft import get_peft_model
    from safetensors.torch import load_file
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = get_peft_model(_AdapterBase(), LoraConfig(r=2, target_modules=["proj", "head"]))
    model.base_model.model.head.lora_A["default"].weight.data = model.base_model.model.proj.lora_A[
        "default"
    ].weight.data
    expected = model.base_model.model.proj.lora_A["default"].weight.detach().clone()
    if wrapped:
        model.base_model.model.proj = checkpoint_wrapper(model.base_model.model.proj)
        model.base_model.model.head = checkpoint_wrapper(model.base_model.model.head)

    save_peft_adapters(model, str(tmp_path))

    saved = load_file(tmp_path / PEFT_ADAPTER_DIRNAME / "adapter_model.safetensors")
    assert len(saved) == 4
    for module_name in ("proj", "head"):
        torch_assert_equal(saved[f"base_model.model.{module_name}.lora_A.weight"], expected)


def test_peft_checkpoint_saves_peft_auto_mapping(tmp_path):
    from peft import LoraConfig
    from peft import get_peft_model

    model = get_peft_model(_AdapterBase(), LoraConfig(r=2, target_modules=["proj"]))

    save_peft_adapters(model, str(tmp_path))

    config = json.loads((tmp_path / PEFT_ADAPTER_DIRNAME / "adapter_config.json").read_text())
    assert config["auto_mapping"] == dict(base_model_class="_AdapterBase", parent_library=__name__)
    assert config["inference_mode"] is True
    assert model.peft_config["default"].inference_mode is False


@pytest.mark.parametrize("wrapped", [False, True])
def test_peft_checkpoint_rejects_empty_adapter(tmp_path, monkeypatch, wrapped):
    from peft import LoraConfig
    from peft import get_peft_model
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = get_peft_model(_AdapterBase(), LoraConfig(r=2, target_modules=["proj"]))
    if wrapped:
        model.base_model.model.proj = checkpoint_wrapper(model.base_model.model.proj)
    monkeypatch.setattr("peft.peft_model.get_peft_model_state_dict", lambda *args, **kwargs: {})

    with pytest.raises(ValueError, match="PEFT saved an empty adapter: default"):
        save_peft_adapters(model, str(tmp_path))


def test_peft_checkpoint_rejects_colliding_portable_names(tmp_path, monkeypatch):
    from peft import LoraConfig
    from peft import get_peft_model
    from safetensors.torch import save_file
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = get_peft_model(_AdapterBase(), LoraConfig(r=2, target_modules=["proj"]))
    model.base_model.model.proj = checkpoint_wrapper(model.base_model.model.proj)

    def save_with_collision(tensors, filename, **kwargs):
        name = next(iter(tensors))
        tensors = dict(tensors)
        tensors[name.replace("._checkpoint_wrapped_module", "")] = tensors[name].clone()
        save_file(tensors, filename, **kwargs)

    monkeypatch.setattr("peft.peft_model.safe_save_file", save_with_collision)

    with pytest.raises(ValueError, match="PEFT checkpoint names collide after unwrapping"):
        save_peft_adapters(model, str(tmp_path))


def test_peft_normalization_failure_preserves_the_saved_adapter(tmp_path, monkeypatch):
    from peft import LoraConfig
    from peft import get_peft_model
    from safetensors.torch import load_file
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = get_peft_model(_AdapterBase(), LoraConfig(r=2, target_modules=["proj"]))
    model.base_model.model.proj = checkpoint_wrapper(model.base_model.model.proj)
    weights_path = tmp_path / PEFT_ADAPTER_DIRNAME / "adapter_model.safetensors"
    original_bytes = []

    def failed_save(tensors, filename, **kwargs):
        original_bytes.append(weights_path.read_bytes())
        assert Path(filename) != weights_path
        Path(filename).write_bytes(b"incomplete normalization")
        raise OSError("injected write failure")

    monkeypatch.setattr("safetensors.torch.save_file", failed_save)
    with pytest.raises(OSError, match="injected write failure"):
        save_peft_adapters(model, str(tmp_path))

    assert weights_path.read_bytes() == original_bytes[0]
    saved = load_file(weights_path)
    assert len(saved) == 2
    assert all("_checkpoint_wrapped_module" in name for name in saved)
    assert list(weights_path.parent.glob(".adapter-*")) == []


def test_iter_lora_weights_rejects_non_lora_trainables():
    model = _Model(
        [
            (
                "base_model.model.q_proj.lora_A.default.weight",
                SimpleNamespace(requires_grad=True, data=torch.ones(1)),
            ),
            (
                "base_model.model.lm_head.modules_to_save.default.weight",
                SimpleNamespace(requires_grad=True, data=torch.ones(1)),
            ),
        ],
        peft_config={"default": SimpleNamespace(r=8)},
    )

    with pytest.raises(NotImplementedError, match="Unsupported trainable"):
        list(iter_lora_weights(model, is_master=True, is_zero3=False))


def _export_names(model, weight_format, monkeypatch, **kwargs):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    return [
        name
        for name, _ in iter_model_weights(
            model,
            weight_format,
            is_master=True,
            is_zero3=False,
            **kwargs,
        )
    ]


@pytest.mark.parametrize("weight_format", ["vllm", "hf"])
def test_full_weight_sync_refuses_trainable_lora_parameters(weight_format, monkeypatch):
    model = _Model(
        [
            ("base_model.model.proj.base_layer.weight", SimpleNamespace(requires_grad=False, data=torch.ones(1))),
            ("base_model.model.proj.lora_A.default.weight", SimpleNamespace(requires_grad=True, data=torch.ones(1))),
            ("base_model.model.proj.lora_B.default.weight", SimpleNamespace(requires_grad=True, data=torch.ones(1))),
        ],
        peft_config={"default": SimpleNamespace(r=8)},
    )

    with pytest.raises(ValueError, match=r"2 trainable LoRA parameter.*weight_format='lora'"):
        _export_names(model, weight_format, monkeypatch)


def test_hf_checkpoint_export_of_a_peft_model_writes_the_unmerged_base(monkeypatch):
    from peft import LoraConfig
    from peft import get_peft_model

    model = get_peft_model(_AdapterBase(), LoraConfig(r=2, target_modules=["proj"]))
    base_weight = model.base_model.model.proj.base_layer.weight

    with pytest.raises(ValueError, match="weight_format='lora'"):
        _export_names(model, "hf", monkeypatch)
    exported = dict(iter_model_weights(model, "hf", is_master=True, is_zero3=False, include_skipped=True))

    assert not any("lora_" in name for name in exported)
    assert torch.equal(exported["proj.weight"], base_weight)


@pytest.mark.parametrize("weight_format", ["vllm", "hf"])
def test_full_weight_sync_accepts_frozen_lora_parameters(weight_format, monkeypatch):
    model = _Model(
        [
            ("base_model.model.proj.base_layer.weight", SimpleNamespace(requires_grad=False, data=torch.ones(1))),
            ("base_model.model.proj.lora_A.default.weight", SimpleNamespace(requires_grad=False, data=torch.ones(1))),
            ("base_model.model.proj.lora_B.default.weight", SimpleNamespace(requires_grad=False, data=torch.ones(1))),
        ],
        peft_config={"default": SimpleNamespace(r=8)},
    )

    expected = ["proj.weight"] if weight_format == "hf" else [name for name, _ in model.named_parameters()]
    assert _export_names(model, weight_format, monkeypatch) == expected


@pytest.mark.parametrize("weight_format", ["vllm", "hf"])
def test_full_weight_sync_accepts_dense_trainable_parameters(weight_format, monkeypatch):
    model = _Model([("proj.weight", SimpleNamespace(requires_grad=True, data=torch.ones(1)))])

    assert _export_names(model, weight_format, monkeypatch) == ["proj.weight"]


def test_peft_wrapped_qwen3_moe_keeps_hf_family_export(monkeypatch):
    from peft import LoraConfig
    from peft import get_peft_model

    from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights
    from arctic_platform.model.implementations.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from arctic_platform.model.implementations.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

    family = Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            use_grouped_mm=False,
            attn_implementation="sdpa",
        )
    )
    register_weight_export(family, WeightExportContract(hf=build_iter_full_hf_weights))
    wrapped = get_peft_model(family, LoraConfig(r=4, lora_alpha=8, target_modules=["lm_head"]))
    transfer_weight_export(family, wrapped)

    assert wrapped.get_base_model() is family
    assert type(wrapped).__name__.startswith("Peft")
    with pytest.raises(RuntimeError, match="convert_layer_to_hf"):
        build_iter_full_hf_weights(wrapped)

    names = _export_names(wrapped, "hf", monkeypatch, include_skipped=True)
    assert "model.layers.0.mlp.gate.weight" in names
    assert any(name.startswith("model.layers.0.mlp.experts.") for name in names)
    assert not any("lora_" in name for name in names)


def test_peft_wrapped_qwen3_5_moe_keeps_vllm_family_export(monkeypatch):
    from peft import LoraConfig
    from peft import get_peft_model

    from arctic_platform.model.implementations.qwen35.deepspeed_integration import _build_iter_full_vllm_weights
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
    )
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM,
    )

    family = Qwen3_5MoeForCausalLM(
        Qwen3_5MoeConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=32,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            layer_types=["full_attention"],
            use_grouped_mm=False,
            attn_implementation="sdpa",
        )
    )
    register_weight_export(family, WeightExportContract(vllm=_build_iter_full_vllm_weights))
    wrapped = get_peft_model(family, LoraConfig(r=4, lora_alpha=8, target_modules=["lm_head"]))
    transfer_weight_export(family, wrapped)

    assert wrapped.get_base_model() is family
    with pytest.raises(AssertionError, match="PeftModel"):
        _build_iter_full_vllm_weights(wrapped)

    wrapped.requires_grad_(False)
    names = _export_names(wrapped, "vllm", monkeypatch)
    assert "model.layers.0.mlp.gate.weight" in names
    assert "model.layers.0.mlp.experts.w13_weight" in names


def _tiny_gemma3_checkpoint(tmp_path, checkpoint_name):
    from safetensors.torch import save_file
    from transformers import Gemma3Config
    from transformers import Gemma3ForConditionalGeneration

    config = Gemma3Config(
        text_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": 300,
            "sliding_window": 8,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
        mm_tokens_per_image=4,
    )
    state = {
        checkpoint_name(name): tensor.contiguous()
        for name, tensor in Gemma3ForConditionalGeneration(config).state_dict().items()
        if name != "lm_head.weight"
    }
    config.save_pretrained(tmp_path)
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    return Gemma3ForConditionalGeneration.from_pretrained(tmp_path), set(state)


def _nested_siglip(name):
    return name.replace("model.vision_tower.", "model.vision_tower.vision_model.")


def _legacy_llava(name):
    name = _nested_siglip(name)
    for live, saved in (
        ("model.language_model.", "language_model.model."),
        ("model.vision_tower.", "vision_tower."),
        ("model.multi_modal_projector.", "multi_modal_projector."),
    ):
        if name.startswith(live):
            return saved + name[len(live) :]
    return name


@pytest.mark.parametrize("with_checkpoint_dir", [False, True])
@pytest.mark.parametrize("checkpoint_name", [_nested_siglip, _legacy_llava])
def test_generic_hf_export_emits_the_loaded_checkpoint_names(tmp_path, checkpoint_name, with_checkpoint_dir):
    model, checkpoint_names = _tiny_gemma3_checkpoint(tmp_path, checkpoint_name)
    checkpoint_dir = str(tmp_path) if with_checkpoint_dir else None

    exported = {
        name
        for name, _ in iter_model_weights(model, "hf", is_master=True, is_zero3=False, checkpoint_dir=checkpoint_dir)
    }

    assert "model.vision_tower.embeddings.patch_embedding.weight" in dict(model.named_parameters())
    assert exported == checkpoint_names
    assert requires_hf_weight_sync(model, checkpoint_dir)


def test_hf_checkpoint_name_map_is_empty_without_load_renames():
    assert hf_checkpoint_name_map(nn.Linear(2, 2)) == {}


def _save_checkpoint_keys(path, names):
    from safetensors.torch import save_file

    save_file({name: torch.zeros(1) for name in names}, path / "model.safetensors")
    return str(path)


def _with_load_renames(monkeypatch, renames):
    monkeypatch.setattr("arctic_platform.model.weight_export.hf_checkpoint_name_map", lambda _model: renames)


def _named(*names):
    return _Model([(name, nn.Parameter(torch.ones(1))) for name in names])


def test_read_checkpoint_weight_names_prefers_the_index(tmp_path):
    _save_checkpoint_keys(tmp_path, ["shard.weight"])
    assert read_checkpoint_weight_names(str(tmp_path)) == {"shard.weight"}

    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {"indexed.weight": "a"}}')
    assert read_checkpoint_weight_names(str(tmp_path)) == {"indexed.weight"}
    assert read_checkpoint_weight_names(str(tmp_path / "missing")) == set()


def test_hf_sync_name_map_keeps_live_names_the_checkpoint_has(tmp_path, monkeypatch):
    _with_load_renames(monkeypatch, {"model.layers.0.weight": "model.language_model.layers.0.weight"})
    checkpoint_dir = _save_checkpoint_keys(tmp_path, ["model.layers.0.weight"])

    assert hf_sync_name_map(_named("model.layers.0.weight"), checkpoint_dir) == {}


def test_hf_sync_name_map_rejects_partial_translation(tmp_path, monkeypatch):
    _with_load_renames(monkeypatch, {"vision.a.weight": "vision.vision_model.a.weight"})
    checkpoint_dir = _save_checkpoint_keys(tmp_path, ["vision.vision_model.a.weight"])

    with pytest.raises(RuntimeError, match="translation is incomplete"):
        hf_sync_name_map(_named("vision.a.weight", "vision.b.weight", "lm_head.weight"), checkpoint_dir)


def test_requires_hf_weight_sync_honors_model_flag_and_vllm_contract():
    flagged = nn.Linear(2, 2)
    flagged._requires_hf_weight_sync = True
    direct = nn.Linear(2, 2)
    register_weight_export(direct, WeightExportContract(vllm=lambda _model: lambda: iter(())))

    assert requires_hf_weight_sync(flagged)
    assert not requires_hf_weight_sync(direct)
    assert not requires_hf_weight_sync(nn.Linear(2, 2))


@pytest.mark.parametrize(
    "name",
    [
        "model.language_model.layers.0.weight",
        "base_model.model.model.language_model.layers.0._checkpoint_wrapped_module.weight",
    ],
)
def test_requires_hf_weight_sync_for_a_nested_language_model_without_load_renames(name):
    assert hf_checkpoint_name_map(_named(name)) == {}
    assert requires_hf_weight_sync(_named(name))
    assert not requires_hf_weight_sync(_named("model.layers.0.weight", "lm_head.weight"))


def test_generic_vllm_export_streams_unwrapped_names_without_a_contract():
    model = _named("layers.0._checkpoint_wrapped_module.weight")

    assert supports_weight_format(model, "vllm")
    assert [name for name, _ in iter_model_weights(model, "vllm", is_master=True, is_zero3=False)] == [
        "layers.0.weight"
    ]


def _install_gathered_parameters(monkeypatch, gathered):
    deepspeed_module = ModuleType("deepspeed")
    deepspeed_module.zero = SimpleNamespace(GatheredParameters=gathered)
    monkeypatch.setitem(sys.modules, "deepspeed", deepspeed_module)


@pytest.mark.parametrize("is_master", [True, False])
def test_generic_export_gathers_zero3_parameters_in_lockstep(monkeypatch, is_master):
    full = torch.arange(4.0)
    parameter = nn.Parameter(torch.empty(0))
    parameter.ds_id = 0
    entered = []

    class GatheredParameters:
        def __init__(self, gathered_parameter):
            assert gathered_parameter is parameter

        def __enter__(self):
            entered.append(True)
            parameter.data = full

        def __exit__(self, *_exc):
            parameter.data = torch.empty(0)

    _install_gathered_parameters(monkeypatch, GatheredParameters)

    weights = list(
        iter_model_weights(_Model([("layers.0.weight", parameter)]), "hf", is_master=is_master, is_zero3=True)
    )

    assert entered == [True]
    if is_master:
        assert [name for name, _ in weights] == ["layers.0.weight"]
        assert torch.equal(weights[0][1], full)
    else:
        assert weights == []


@pytest.mark.parametrize("weight_format", ["hf", "vllm"])
def test_generic_export_requires_a_contract_for_ep_shards(weight_format):
    parameter = nn.Parameter(torch.ones(2))
    parameter.group_name = "ep_size_2"
    parameter.allreduce = False
    model = _Model([("experts.weight", parameter)])

    assert not supports_weight_format(model, weight_format)
    with pytest.raises(RuntimeError, match="EP-sharded models require an AP weight-export contract"):
        list(iter_model_weights(model, weight_format, is_master=True, is_zero3=False))


@pytest.mark.parametrize("rank", [0, 1])
def test_vllm_ep_export_frees_each_gather_before_the_next(monkeypatch, rank):
    """Every rank all-gathers each expert tensor whole; one gather's buffers must be gone before the next is allocated,
    and while rank 0 hands its tensors out."""
    import deepspeed.utils.groups as ds_groups
    from torch.utils._python_dispatch import TorchDispatchMode

    from arctic_platform.model.implementations.moe.deepspeed_integration import tag_expert_params_for_deepspeed
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.implementations.moe.vllm_weights import build_iter_full_vllm_weights
    from arctic_platform.model.implementations.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from arctic_platform.model.implementations.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

    model = Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            num_experts=4,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            use_grouped_mm=False,
            attn_implementation="sdpa",
        )
    )
    for module in model.modules():  # this rank's expert-parallel half, as DeepEPExpertParallel leaves it
        if isinstance(module, MoE):
            for name, parameter in list(module.experts.named_parameters(recurse=False)):
                module.experts.register_parameter(name, nn.Parameter(parameter.data[: len(parameter) // 2].clone()))
    tag_expert_params_for_deepspeed(model, "ep_size_2")

    gathered = []

    def all_gather(outputs, local, group=None):
        for output in outputs:
            output.copy_(local)
            gathered.append(weakref.ref(output))

    def alive():
        return sum(ref() is not None for ref in gathered)

    class AliveAtAllocation(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func.overloadpacket is torch.ops.aten.empty_like:
                at_allocation.append(alive())
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(ds_groups, "_get_expert_parallel_group", lambda group_name: None)
    at_allocation, at_yield = [], []
    with AliveAtAllocation():
        for _, tensor in build_iter_full_vllm_weights(model)():
            at_yield.append(alive())
            del tensor

    assert len(gathered) == 12  # 2 layers x 3 expert tensors x 2 buffers
    assert at_allocation == [0] * 12
    assert not any(at_yield) and bool(at_yield) == (rank == 0)


def test_iter_lora_weights_expands_shared_expert_factors(monkeypatch):
    from arctic_platform.model import apply_peft

    torch.manual_seed(99)
    num_local_experts, dim, hidden, rank = 2, 8, 12, 3

    class GroupedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(num_local_experts, hidden, dim))
            self.w2 = nn.Parameter(torch.randn(num_local_experts, dim, hidden))
            self.w3 = nn.Parameter(torch.randn(num_local_experts, hidden, dim))

    class TinyMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = GroupedExperts()

    wrapped = apply_peft(
        TinyMoE(),
        {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": 6,
            "target_modules": [],
            "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
            "share_expert_lora_factors": True,
        },
    )
    with torch.no_grad():
        for p in wrapped.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.25)

    exported = dict(iter_lora_weights(wrapped, is_master=True, is_zero3=False))
    prefix = "base_model.model.experts"
    assert exported[f"{prefix}.w1.lora_A.weight"].shape == (num_local_experts, rank, dim)
    assert exported[f"{prefix}.w1.lora_B.weight"].shape == (num_local_experts, hidden, rank)
    assert exported[f"{prefix}.w3.lora_A.weight"].shape == (num_local_experts, rank, dim)
    assert exported[f"{prefix}.w3.lora_B.weight"].shape == (num_local_experts, hidden, rank)
    assert exported[f"{prefix}.w2.lora_A.weight"].shape == (num_local_experts, rank, hidden)
    assert exported[f"{prefix}.w2.lora_B.weight"].shape == (num_local_experts, dim, rank)

    torch.testing.assert_close(exported[f"{prefix}.w1.lora_A.weight"][0], exported[f"{prefix}.w1.lora_A.weight"][1])
    torch.testing.assert_close(exported[f"{prefix}.w3.lora_A.weight"][0], exported[f"{prefix}.w3.lora_A.weight"][1])
    torch.testing.assert_close(exported[f"{prefix}.w2.lora_B.weight"][0], exported[f"{prefix}.w2.lora_B.weight"][1])

    from peft.tuners.lora.layer import ParamWrapper

    for mod in wrapped.modules():
        if isinstance(mod, ParamWrapper):
            key = mod.parameter_name
            a = exported[f"{prefix}.{key}.lora_A.weight"]
            b = exported[f"{prefix}.{key}.lora_B.weight"]
            delta_from_export = torch.bmm(b, a) * mod.scaling["default"]
            torch.testing.assert_close(delta_from_export, mod.get_delta_weight("default"), rtol=1e-5, atol=1e-5)

    from arctic_platform.model.patches.peft import is_shared_expert_lora_param

    for p in wrapped.parameters():
        if not p.requires_grad:
            continue
        if is_shared_expert_lora_param(p):
            p._ap_shared_expert_ep_group_name = "ep_size_2"
        else:
            p.allreduce = False
            p.group_name = "ep_size_2"

    group = object()
    groups_module = ModuleType("deepspeed.utils.groups")
    groups_module._get_expert_parallel_group = lambda _name: group
    utils_module = ModuleType("deepspeed.utils")
    utils_module.__path__ = []
    utils_module.groups = groups_module
    deepspeed_module = ModuleType("deepspeed")
    deepspeed_module.__path__ = []
    deepspeed_module.utils = utils_module
    monkeypatch.setitem(sys.modules, "deepspeed", deepspeed_module)
    monkeypatch.setitem(sys.modules, "deepspeed.utils", utils_module)
    monkeypatch.setitem(sys.modules, "deepspeed.utils.groups", groups_module)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    all_gather_calls = []

    def fake_all_gather(outputs, local, group=None):
        all_gather_calls.append(tuple(local.shape))
        for idx, out in enumerate(outputs):
            out.copy_(local + idx)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    exported_ep = dict(iter_lora_weights(wrapped, is_master=True, is_zero3=False))

    assert len(all_gather_calls) == 3
    e_total = num_local_experts * 2
    assert exported_ep[f"{prefix}.w1.lora_A.weight"].shape == (e_total, rank, dim)
    assert exported_ep[f"{prefix}.w1.lora_B.weight"].shape == (e_total, hidden, rank)
    assert exported_ep[f"{prefix}.w2.lora_A.weight"].shape == (e_total, rank, hidden)
    assert exported_ep[f"{prefix}.w2.lora_B.weight"].shape == (e_total, dim, rank)
    for e in range(1, e_total):
        torch.testing.assert_close(
            exported_ep[f"{prefix}.w1.lora_A.weight"][0], exported_ep[f"{prefix}.w1.lora_A.weight"][e]
        )
        torch.testing.assert_close(
            exported_ep[f"{prefix}.w2.lora_B.weight"][0], exported_ep[f"{prefix}.w2.lora_B.weight"][e]
        )

    state_ep = gather_peft_adapter_state_dict(wrapped, rank=0, is_zero3=False)
    for name, tensor in state_ep.items():
        if "lora_A" in name:
            assert tensor.shape[0] == e_total * rank
        elif "lora_B" in name:
            assert tensor.shape[1] == e_total * rank


def test_save_peft_adapters_shared_expert_lora_reloads_into_vanilla_peft(tmp_path):
    from peft import PeftModel

    from arctic_platform.model import apply_peft

    torch.manual_seed(2026)
    num_experts, dim, hidden, rank = 4, 8, 12, 3

    class GroupedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(num_experts, hidden, dim) * 0.1)
            self.w2 = nn.Parameter(torch.randn(num_experts, dim, hidden) * 0.1)
            self.w3 = nn.Parameter(torch.randn(num_experts, hidden, dim) * 0.1)

        def forward(self, x):
            gate = torch.einsum("ebd,ehd->ebh", x, self.w1)
            up = torch.einsum("ebd,ehd->ebh", x, self.w3)
            return torch.einsum("ebh,edh->ebd", torch.nn.functional.silu(gate) * up, self.w2)

    class TinyMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = GroupedExperts()

        def forward(self, x):
            return self.experts(x)

    base = TinyMoE()
    fresh_base = TinyMoE()
    fresh_base.load_state_dict(base.state_dict())

    wrapped = apply_peft(
        base,
        {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": 6,
            "target_modules": [],
            "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
            "share_expert_lora_factors": True,
        },
    )
    with torch.no_grad():
        for p in wrapped.parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.2)

    x = torch.randn(num_experts, 5, dim)
    wrapped.eval()
    with torch.no_grad():
        expected_out = wrapped(x)

    save_peft_adapters(wrapped, str(tmp_path))
    adapter_dir = tmp_path / PEFT_ADAPTER_DIRNAME
    assert (adapter_dir / "adapter_config.json").is_file()
    assert (adapter_dir / "adapter_model.safetensors").is_file()

    reloaded = PeftModel.from_pretrained(fresh_base, str(adapter_dir)).eval()
    with torch.no_grad():
        actual_out = reloaded(x)
    torch.testing.assert_close(actual_out, expected_out, rtol=1e-5, atol=1e-5)
