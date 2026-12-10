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

"""CPU tests for loading a checkpoint's PEFT adapter pack into the sampler, and binding synced adapters.

Without vLLM installed the file stands in for the few vLLM and Ray names the worker and receiver import, so run it in
its own interpreter (as CI does) to keep those stand-ins out of other tests.
"""

import asyncio
import json
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn


def _stand_in(name: str, **attributes) -> ModuleType:
    module = ModuleType(name)
    vars(module).update(attributes)
    sys.modules[name] = module
    return module


try:
    import vllm  # noqa: F401
except ImportError:
    from arctic_platform.inference.utils import SUPPORTED_VLLM_VERSIONS

    _stand_in("vllm", __version__=SUPPORTED_VLLM_VERSIONS[0])
    _stand_in("vllm.lora.request", LoRARequest=SimpleNamespace)
    from arctic_platform.inference.vllm import router_replay
    from arctic_platform.inference.vllm import xgrammar_stop_mask

    # The receiver patches vLLM when it loads.
    router_replay.ensure_router_replay_vllm_patches = lambda: None
    xgrammar_stop_mask.ensure_xgrammar_stop_mask_fix = lambda: None
    # The server package's __init__ starts the replica pool, whose metrics import vLLM.
    _stand_in("arctic_platform.inference.server").__path__ = [
        str(Path(__file__).parents[3] / "arctic_platform" / "inference" / "server")
    ]
    _stand_in("arctic_platform.inference.server.metrics", RingStatLogger=object, get_collector=lambda: None)
    try:
        import ray  # noqa: F401
    except ImportError:
        _stand_in("ray", remote=lambda cls: cls)

from arctic_platform.inference.server import engine_builder  # noqa: E402
from arctic_platform.inference.server import worker as worker_module  # noqa: E402
from arctic_platform.inference.server.weight_sync import receiver as receiver_module  # noqa: E402
from arctic_platform.inference.server.weight_sync.receiver import WeightSyncExtension  # noqa: E402

TEXT_ONLY_NAME = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
NESTED_NAME = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
SERVED_NAME = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight"


def _decoder() -> nn.Module:
    root = nn.Module()
    root.layers = nn.ModuleList([nn.Linear(2, 2)])
    return root


def _extension(model: nn.Module, adapter_manager=None) -> WeightSyncExtension:
    ext = object.__new__(WeightSyncExtension)
    ext.model_runner = SimpleNamespace(model=model, lora_manager=SimpleNamespace(_adapter_manager=adapter_manager))
    return ext


def test_served_lora_names_moves_trainer_roots_under_a_multimodal_wrapper():
    served = nn.Module()
    served.language_model = nn.Module()
    served.language_model.model = _decoder()

    names = _extension(served).served_lora_names([TEXT_ONLY_NAME, NESTED_NAME])

    assert names == [SERVED_NAME, SERVED_NAME]


def test_served_lora_names_keeps_a_dense_models_names():
    served = nn.Module()
    served.model = _decoder()

    assert _extension(served).served_lora_names([TEXT_ONLY_NAME]) == [TEXT_ONLY_NAME]


NEMOTRON_H_TRAINER_NAMES = [
    "base_model.model.model.layers.4.self_attn.q_proj.lora_A.weight",
    "base_model.model.model.layers.0.mamba.in_proj.lora_B.weight",
    "base_model.model.model.layers.1.mlp.shared_expert.up_proj.lora_A.weight",
    "base_model.model.model.layers.1.mlp.fc1_latent_proj.lora_B.weight",
]
NEMOTRON_H_SERVED_NAMES = [
    "base_model.model.model.layers.4.mixer.q_proj.lora_A.weight",
    "base_model.model.model.layers.0.mixer.in_proj.lora_B.weight",
    "base_model.model.model.layers.1.mixer.shared_experts.up_proj.lora_A.weight",
    "base_model.model.model.layers.1.mixer.fc1_latent_proj.lora_B.weight",
]


def _served_model(model_type: str) -> nn.Module:
    served = nn.Module()
    served.model = _decoder()
    served.config = SimpleNamespace(model_type=model_type)
    return served


def test_served_lora_names_renames_a_nemotron_h_pack_saved_under_trainer_modules():
    ext = _extension(_served_model("nemotron_h"))

    assert ext.served_lora_names(NEMOTRON_H_TRAINER_NAMES) == NEMOTRON_H_SERVED_NAMES
    assert ext.served_lora_names(NEMOTRON_H_SERVED_NAMES) == NEMOTRON_H_SERVED_NAMES


def test_served_lora_names_keeps_trainer_modules_of_other_families():
    assert _extension(_served_model("qwen3")).served_lora_names(NEMOTRON_H_TRAINER_NAMES) == NEMOTRON_H_TRAINER_NAMES


def _manager(loras, modules, text_names=None):
    """A LoRA manager whose layer lookup also accepts ``text_names[module]``, as vLLM's does under a VLM wrapper."""
    text_names = text_names or {}

    def lookup(lora_model, module_name):
        return lora_model.loras.get(module_name) or lora_model.loras.get(text_names.get(module_name))

    return SimpleNamespace(
        get_adapter=lambda lora_int_id: SimpleNamespace(loras=loras) if lora_int_id == 1 else None,
        modules=modules,
        _get_lora_layer_weights=lookup,
    )


def test_unbound_lora_modules_lists_adapter_modules_with_no_served_layer():
    loras = {"model.layers.0.self_attn.qkv_proj": object(), "model.layers.0.self_attn.q_proj": object()}
    ext = _extension(nn.Module(), _manager(loras, {"model.layers.0.self_attn.qkv_proj": object()}))

    assert ext.unbound_lora_modules(1) == ["model.layers.0.self_attn.q_proj"]
    with pytest.raises(RuntimeError, match="not registered"):
        ext.unbound_lora_modules(2)


def test_unbound_lora_modules_counts_modules_the_layer_lookup_resolves():
    served = "language_model.model.layers.0.self_attn.o_proj"
    text_only = "model.layers.0.self_attn.o_proj"
    manager = _manager({text_only: object()}, {served: object()}, text_names={served: text_only})

    assert _extension(nn.Module(), manager).unbound_lora_modules(1) == []


def test_unbound_lora_modules_counts_modules_a_served_layer_packs():
    loras = {"model.layers.0.self_attn.q_proj": object(), "model.layers.0.self_attn.k_proj": object()}
    qkv = "model.layers.0.self_attn.qkv_proj"
    manager = _manager(loras, {qkv: object()})
    manager.packed_modules = {qkv: [f"model.layers.0.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj")]}

    assert _extension(nn.Module(), manager).unbound_lora_modules(1) == []


class _Engine:
    def __init__(self, unbound_per_rank, served_model=None):
        self.unbound_per_rank = unbound_per_rank
        self.served_model = served_model
        self.requests = []

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        if method == "served_lora_names":
            (names,) = args
            if self.served_model is not None:
                return [_extension(self.served_model).served_lora_names(names)]
            return [[name.replace("base_model.model.model.", "base_model.model.language_model.model.") for name in names]]
        assert method == "unbound_lora_modules" and args == (1,)
        return self.unbound_per_rank

    async def add_lora(self, request):
        self.requests.append(request)
        return True


def _pack(tmp_path):
    adapter_dir = tmp_path / "default"
    adapter_dir.mkdir()
    save_file({TEXT_ONLY_NAME: torch.ones(2, 2)}, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "target_modules": ["q_proj"]}))
    return adapter_dir


def _worker(engine):
    cls = worker_module.InferenceWorker
    worker = object.__new__(getattr(getattr(cls, "__ray_metadata__", None), "modified_class", cls))
    worker.llm = engine
    worker._served_checkpoint_lora_dir = None
    worker._active_lora_int_id = None
    worker._active_lora_name = None
    worker._active_lora_is_3d = False
    worker._lora_sync_error = None
    return worker


def test_checkpoint_lora_adapter_loads_under_served_names(tmp_path):
    adapter_dir = _pack(tmp_path)
    engine = _Engine(unbound_per_rank=[[], []])

    loaded_lora = asyncio.run(engine_builder._load_checkpoint_lora(engine, str(adapter_dir)))

    [request] = engine.requests
    assert request.lora_path != str(adapter_dir)
    loaded = load_file(f"{request.lora_path}/adapter_model.safetensors")
    assert list(loaded) == [SERVED_NAME]
    assert torch.equal(loaded[SERVED_NAME], torch.ones(2, 2))
    with open(f"{request.lora_path}/adapter_config.json") as f:
        assert json.load(f)["target_modules"] == ["q_proj"]
    assert loaded_lora.int_id == 1
    assert loaded_lora.served_dir.name == request.lora_path


def test_the_remapped_adapter_lives_as_long_as_the_engine(tmp_path):
    import gc
    import os

    engine = _Engine(unbound_per_rank=[[], []])
    loaded_lora = asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_pack(tmp_path))))
    served = loaded_lora.served_dir.name
    [request] = engine.requests

    # A caller that keeps only the engine still has the directory vLLM reloads an evicted adapter from.
    del loaded_lora, request
    gc.collect()
    assert os.path.isdir(served)

    del engine
    gc.collect()
    assert not os.path.exists(served)


def test_checkpoint_lora_adapter_tolerates_modules_another_rank_serves(tmp_path):
    engine = _Engine(unbound_per_rank=[["layers.3.self_attn.qkv_proj"], []])

    asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_pack(tmp_path))))

    assert len(engine.requests) == 1


def test_checkpoint_lora_adapter_fails_when_a_module_binds_nowhere(tmp_path):
    engine = _Engine(unbound_per_rank=[["model.layers.0.self_attn.q_proj"], ["model.layers.0.self_attn.q_proj"]])

    with pytest.raises(RuntimeError, match="1 module"):
        asyncio.run(engine_builder._load_checkpoint_lora(engine, str(_pack(tmp_path))))


def test_nemotron_h_pack_saved_under_trainer_modules_loads_under_served_names(tmp_path):
    adapter_dir = tmp_path / "default"
    adapter_dir.mkdir()
    tensors = {name: torch.full((2, 2), float(index)) for index, name in enumerate(NEMOTRON_H_TRAINER_NAMES)}
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "target_modules": ["q_proj", "in_proj"]}))
    engine = _Engine(unbound_per_rank=[[]], served_model=_served_model("nemotron_h"))

    asyncio.run(engine_builder._load_checkpoint_lora(engine, str(adapter_dir)))

    [request] = engine.requests
    loaded = load_file(f"{request.lora_path}/adapter_model.safetensors")
    assert sorted(loaded) == sorted(NEMOTRON_H_SERVED_NAMES)
    for trainer_name, served_name in zip(NEMOTRON_H_TRAINER_NAMES, NEMOTRON_H_SERVED_NAMES):
        assert torch.equal(loaded[served_name], tensors[trainer_name])


QKV = "model.layers.0.self_attn.qkv_proj"
O_PROJ = "model.layers.1.self_attn.o_proj"
UNSERVED = "model.layers.0.self_attn.q_proj"
LORA_CONFIG = {"peft_type": "Lora", "r": 8, "lora_alpha": 16, "target_modules": ["qkv_proj", "o_proj"]}
# The pool hot-swaps the adapter in place under ``hotswap``, and evicts it before receiving under every other strategy.
EVICT_FIRST = {"hotswap": False, "pause": True}


EXPERTS = "model.layers.0.mlp.experts"
EXPERTS_2D = [f"{EXPERTS}.0.{proj}" for proj in ("w1", "w2", "w3")]


class _Weights:
    def __init__(self, value):
        self.value = value


class _Manager:
    """vLLM's LoRA manager as weight sync drives it: the served LoRA layers, registered adapters and active ones.

    ``packed`` maps a served layer to the adapter modules it packs; ``experts_3d`` lists served expert layers that take
    fused 3D adapters. Adding an adapter converts it as vLLM 0.34 does, through the same layer lookup.
    """

    def __init__(self, modules, fail_add=False, packed=None, experts_3d=()):
        self.modules = dict.fromkeys([*modules, *experts_3d])
        self.packed_modules = packed or {}
        self.experts_3d = experts_3d
        self.registered = {}
        self.active = set()
        self.fail_add = fail_add

    def _get_lora_layer_weights(self, lora_model, module_name):
        return lora_model.loras.get(module_name)

    def _validate_moe_lora_format(self, lora_model):
        pass

    def _create_merged_loras_inplace(self, lora_model):
        for module_name, packed_names in self.packed_modules.items():
            parts = [self._get_lora_layer_weights(lora_model, name) for name in packed_names]
            if any(parts):
                lora_model.loras[module_name] = _Weights([part and part.value for part in parts])
                for name in packed_names:
                    lora_model.loras.pop(name, None)
        # _stack_moe_lora_weights: ``experts`` holds the down half and ``experts.base_layer`` the gate/up half.
        for module_name in self.experts_3d:
            down = self._get_lora_layer_weights(lora_model, module_name)
            if down is not None:
                gate_up = self._get_lora_layer_weights(lora_model, module_name + ".base_layer")
                down.value = [gate_up.value, down.value]
                lora_model.loras.pop(module_name + ".base_layer", None)

    def get_adapter(self, lora_int_id):
        return self.registered.get(lora_int_id)

    def add_adapter(self, lora_model):
        if self.fail_add or lora_model.id in self.registered:
            return False
        self._validate_moe_lora_format(lora_model)
        self._create_merged_loras_inplace(lora_model)
        self.registered[lora_model.id] = lora_model
        return True

    def activate_adapter(self, lora_int_id):
        if lora_int_id in self.active:
            return False
        self.active.add(lora_int_id)
        return True

    def remove_adapter(self, lora_int_id):
        self.active.discard(lora_int_id)
        return self.registered.pop(lora_int_id, None) is not None

    def served(self, lora_int_id):
        """The weights requests for ``lora_int_id`` read on this rank, by module, or None if none would."""
        if lora_int_id not in self.active:
            return None
        return {name: weights.value for name, weights in self.registered[lora_int_id].loras.items()}


class _Trainer:
    """The broadcast group as each rank's receiver sees it: the adapter the trainer sends next."""

    def __init__(self):
        self.adapter = {}
        self.fail_build_on_rank = None

    def receive_weights(self):
        yield from ((f"base_model.model.{name}.lora_A.weight", torch.tensor(value)) for name, value in self.adapter.items())

    def release_staging_buffers(self):
        pass


class _Replica:
    """A sampler replica's engine: its collective RPCs run each rank's real weight sync receiver."""

    def __init__(self, ranks):
        self.ranks = ranks
        self.rpcs = []

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        self.rpcs.append(method)
        return [getattr(rank, method)(*args, **(kwargs or {})) for rank in self.ranks]


@pytest.fixture
def replica(monkeypatch):
    """A worker over two ranks that serve different layers (pipeline parallelism), and the trainer feeding them."""
    trainer = _Trainer()
    managers = [_Manager([QKV]), _Manager([O_PROJ])]
    models = [nn.Module() for _ in managers]

    def build(lora_int_id, tensors, lora_config, device, dtype, model=None):
        if trainer.fail_build_on_rank is not None and model is models[trainer.fail_build_on_rank]:
            raise RuntimeError("adapter build failed")
        loras = {
            name.removeprefix("base_model.model.").removesuffix(".lora_A.weight"): _Weights(float(tensor))
            for name, tensor in tensors.items()
        }
        return SimpleNamespace(id=lora_int_id, loras=loras, is_3d_lora_weight=False)

    monkeypatch.setattr(receiver_module, "_build_lora_model", build)
    monkeypatch.setattr(receiver_module, "_memory_before", lambda device: {})
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.parallel_state", ModuleType("vllm.distributed.parallel_state")
    )
    sys.modules["vllm.distributed.parallel_state"].get_world_group = lambda: SimpleNamespace(rank=0)
    monkeypatch.setitem(sys.modules, "vllm.utils.platform_utils", ModuleType("vllm.utils.platform_utils"))
    sys.modules["vllm.utils.platform_utils"].is_pin_memory_available = lambda: False
    ranks = []
    for model, manager in zip(models, managers):
        rank = _extension(model, manager)
        rank.device = torch.device("cpu")
        rank.model_config = SimpleNamespace(dtype=torch.float32)
        rank._get_or_create_broadcast_engine = lambda *args: trainer
        rank._build_result = lambda start, mem_before, path, loaded: {"status": "done", "params_loaded": loaded}
        ranks.append(rank)
    engine = _Replica(ranks)
    return SimpleNamespace(worker=_worker(engine), engine=engine, trainer=trainer, managers=managers)


def _sync(replica, adapter, strategy="hotswap", engine_only=False):
    replica.trainer.adapter = adapter
    return asyncio.run(
        replica.worker.sync_lora_weights_broadcast(
            "127.0.0.1", 12345, 1, 3, 1, "policy", LORA_CONFIG, engine_only=engine_only, evict_first=EVICT_FIRST[strategy]
        )
    )


def _staged(rank):
    return getattr(rank, "_staged_lora_adapter", None)


def _served(replica):
    """The adapter a request to this replica samples with, as each rank applies it."""
    request = replica.worker._active_lora_request()
    if request is None:
        return None
    return [manager.served(request.lora_int_id) for manager in replica.managers]


def test_lora_sync_activates_an_adapter_whose_modules_another_rank_serves(replica):
    result = _sync(replica, {QKV: 1.0, O_PROJ: 2.0})

    assert result["status"] == "done" and result["lora_activated"]
    assert replica.engine.rpcs == ["sync_lora_weights_broadcast", "activate_staged_lora_adapter"]
    assert _served(replica) == [{QKV: 1.0, O_PROJ: 2.0}] * 2


def test_lora_sync_rejects_an_adapter_with_a_module_no_rank_serves(replica):
    with pytest.raises(RuntimeError, match=r"Synced LoRA adapter 'policy' has 1 module\(s\) that match no served"):
        _sync(replica, {QKV: 1.0, UNSERVED: 3.0})

    assert replica.engine.rpcs == ["sync_lora_weights_broadcast", "discard_staged_lora_adapter"]
    assert all(not manager.registered for manager in replica.managers)


def _use_manager(replica, rank, manager):
    replica.managers[rank] = manager
    replica.engine.ranks[rank].model_runner.lora_manager._adapter_manager = manager


def test_lora_sync_activates_a_fused_3d_expert_adapter(replica):
    _use_manager(replica, 0, _Manager([QKV], experts_3d=[EXPERTS]))

    result = _sync(replica, {QKV: 1.0, O_PROJ: 2.0, EXPERTS: 3.0, f"{EXPERTS}.base_layer": 4.0})

    assert result["lora_activated"]
    # Converted once, while staged: converting the stacked adapter again would find no gate/up half.
    assert replica.managers[0].served(1) == {QKV: 1.0, O_PROJ: 2.0, EXPERTS: [4.0, 3.0]}
    assert not {"_get_lora_layer_weights", "_create_merged_loras_inplace"} & set(vars(replica.managers[0]))


def test_lora_sync_rejects_a_fused_3d_gate_up_half_without_its_down_half(replica):
    _use_manager(replica, 0, _Manager([QKV], experts_3d=[EXPERTS]))

    with pytest.raises(RuntimeError, match=r"1 module\(s\) that match no served module, e.g. \['model.layers.0.mlp"):
        _sync(replica, {QKV: 1.0, O_PROJ: 2.0, f"{EXPERTS}.base_layer": 4.0})

    assert all(not manager.registered for manager in replica.managers)


def test_lora_sync_activates_a_per_expert_adapter_the_experts_layer_packs(replica):
    _use_manager(replica, 0, _Manager([QKV, EXPERTS], packed={EXPERTS: EXPERTS_2D}))

    result = _sync(replica, {QKV: 1.0, O_PROJ: 2.0, **dict(zip(EXPERTS_2D, (5.0, 6.0, 7.0)))})

    assert result["lora_activated"]
    assert replica.managers[0].served(1) == {QKV: 1.0, O_PROJ: 2.0, EXPERTS: [5.0, 6.0, 7.0]}


@pytest.mark.parametrize("strategy", ["hotswap", "pause"])
def test_failed_first_sync_refuses_requests_until_a_sync_succeeds(replica, strategy):
    with pytest.raises(RuntimeError, match="match no served"):
        _sync(replica, {QKV: 1.0, UNSERVED: 3.0}, strategy)

    with pytest.raises(RuntimeError, match="LoRA adapter 'policy' is unavailable after a failed sync"):
        _served(replica)
    _sync(replica, {QKV: 7.0, O_PROJ: 8.0}, strategy)
    assert _served(replica) == [{QKV: 7.0, O_PROJ: 8.0}] * 2


def test_first_hotswap_that_fails_on_one_rank_refuses_requests(replica):
    replica.trainer.fail_build_on_rank = 1

    with pytest.raises(RuntimeError, match="adapter build failed"):
        _sync(replica, {QKV: 1.0, O_PROJ: 2.0})

    with pytest.raises(RuntimeError, match="unavailable after a failed sync"):
        _served(replica)


def test_rejected_hotswap_keeps_serving_the_previous_adapter(replica):
    _sync(replica, {QKV: 1.0, O_PROJ: 2.0}, "hotswap")

    with pytest.raises(RuntimeError, match="match no served"):
        _sync(replica, {QKV: 5.0, UNSERVED: 3.0}, "hotswap")

    assert _served(replica) == [{QKV: 1.0, O_PROJ: 2.0}] * 2
    assert all(_staged(rank) is None for rank in replica.engine.ranks)
    _sync(replica, {QKV: 7.0, O_PROJ: 8.0}, "hotswap")
    assert _served(replica) == [{QKV: 7.0, O_PROJ: 8.0}] * 2


def test_rejected_update_after_eviction_refuses_requests_until_a_sync_succeeds(replica):
    _sync(replica, {QKV: 1.0, O_PROJ: 2.0}, "pause")

    with pytest.raises(RuntimeError, match="match no served"):
        _sync(replica, {QKV: 5.0, UNSERVED: 3.0}, "pause")

    assert all(not manager.registered for manager in replica.managers)
    with pytest.raises(RuntimeError, match="LoRA adapter 'policy' is unavailable after a failed sync"):
        _served(replica)
    _sync(replica, {QKV: 7.0, O_PROJ: 8.0}, "pause")
    assert _served(replica) == [{QKV: 7.0, O_PROJ: 8.0}] * 2


def test_hotswap_that_fails_on_one_rank_before_install_keeps_the_previous_adapter(replica):
    _sync(replica, {QKV: 1.0, O_PROJ: 2.0})
    replica.trainer.fail_build_on_rank = 1

    with pytest.raises(RuntimeError, match="adapter build failed"):
        _sync(replica, {QKV: 5.0, O_PROJ: 6.0})

    assert _served(replica) == [{QKV: 1.0, O_PROJ: 2.0}] * 2
    assert _staged(replica.engine.ranks[0]) is None


def test_hotswap_that_fails_while_ranks_install_refuses_requests(replica):
    _sync(replica, {QKV: 1.0, O_PROJ: 2.0})
    replica.managers[1].fail_add = True

    with pytest.raises(RuntimeError, match="failed to add synced LoRA adapter"):
        _sync(replica, {QKV: 5.0, O_PROJ: 6.0})

    with pytest.raises(RuntimeError, match="unavailable after a failed sync"):
        _served(replica)


def test_lora_sync_rendezvous_does_not_check_bindings(replica):
    _sync(replica, {UNSERVED: 3.0}, engine_only=True)

    assert replica.engine.rpcs == ["sync_lora_weights_broadcast"]
    assert all(_staged(rank) is None for rank in replica.engine.ranks)


def _model_config(model_type):
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))


@pytest.mark.parametrize("target", ["experts.w1", "mixer.experts.w2", "model.layers.1.mixer.experts.w1", "w2"])
def test_sampler_refuses_lora_on_nemotron_h_routed_experts_at_startup(target):
    peft_config = {"target_modules": ["q_proj"], "target_parameters": [target]}

    with pytest.raises(ValueError, match=r"Nemotron-H's routed experts, which are not gated"):
        engine_builder._validate_expert_lora_targets(_model_config("nemotron_h"), peft_config)


def test_sampler_accepts_other_lora_targets_and_other_families_routed_experts():
    engine_builder._validate_expert_lora_targets(_model_config("nemotron_h"), {"target_modules": ["fc1_latent_proj"]})
    engine_builder._validate_expert_lora_targets(_model_config("nemotron_h"), None)
    engine_builder._validate_expert_lora_targets(_model_config("qwen3_moe"), {"target_parameters": ["experts.w1"]})
