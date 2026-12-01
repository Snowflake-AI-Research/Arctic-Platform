from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

if "ray" not in sys.modules:
    try:
        __import__("ray")
    except ModuleNotFoundError:
        ray_module = types.ModuleType("ray")
        ray_module.actor = SimpleNamespace(ActorHandle=object)

        def remote(*args, **kwargs):
            if args and len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def decorator(obj):
                return obj

            return decorator

        ray_module.remote = remote
        ray_module.init = lambda *args, **kwargs: None
        ray_module.nodes = lambda: []
        ray_module.get = lambda *args, **kwargs: None
        ray_module.kill = lambda *args, **kwargs: None
        sys.modules["ray"] = ray_module

if "vllm" not in sys.modules:
    vllm_module = types.ModuleType("vllm")
    vllm_module.__path__ = []
    vllm_module.__version__ = "0.33.0"
    config_module = types.ModuleType("vllm.config")
    scheduler_module = types.ModuleType("vllm.v1.core.sched.scheduler")
    loggers_module = types.ModuleType("vllm.v1.metrics.loggers")
    stats_module = types.ModuleType("vllm.v1.metrics.stats")

    class VllmConfig:
        def _verify_aux_output_compatibility(self):
            return None

    VllmConfig._verify_aux_output_compatibility._arctic_allow_dcp = True

    class StatLoggerBase:
        pass

    class IterationStats:
        pass

    class SchedulerStats:
        pass

    def check_stop(*args, **kwargs):
        return False

    check_stop._arctic_router_replay_patch = True

    config_module.VllmConfig = VllmConfig
    scheduler_module.check_stop = check_stop
    loggers_module.StatLoggerBase = StatLoggerBase
    stats_module.IterationStats = IterationStats
    stats_module.SchedulerStats = SchedulerStats

    sys.modules["vllm"] = vllm_module
    sys.modules["vllm.config"] = config_module
    sys.modules["vllm.v1"] = types.ModuleType("vllm.v1")
    sys.modules["vllm.v1.core"] = types.ModuleType("vllm.v1.core")
    sys.modules["vllm.v1.core.sched"] = types.ModuleType("vllm.v1.core.sched")
    sys.modules["vllm.v1.core.sched.scheduler"] = scheduler_module
    sys.modules["vllm.v1.metrics"] = types.ModuleType("vllm.v1.metrics")
    sys.modules["vllm.v1.metrics.loggers"] = loggers_module
    sys.modules["vllm.v1.metrics.stats"] = stats_module
    xgrammar_mod = types.ModuleType("vllm.v1.structured_output.backend_xgrammar")

    class XgrammarGrammar:
        def fill_bitmask(self, bitmask, idx):
            return None

    XgrammarGrammar.fill_bitmask._arctic_stop_mask_fix = True
    xgrammar_mod.XgrammarGrammar = XgrammarGrammar
    structured_output = types.ModuleType("vllm.v1.structured_output")
    structured_output.__path__ = []
    sys.modules["vllm.v1.structured_output"] = structured_output
    sys.modules["vllm.v1.structured_output.backend_xgrammar"] = xgrammar_mod
    # The forced-routes patch targets, marked as patched like check_stop above.
    class NewRequestData:
        @classmethod
        def from_request(cls, request):
            return None

    class GPUModelRunner:
        def prepare_inputs(self, *args, **kwargs):
            return None

    NewRequestData.from_request.__func__._arctic_forced_routes = True
    GPUModelRunner.prepare_inputs._arctic_forced_routes = True
    for name, attrs in {
        "vllm.distributed": {},
        "vllm.distributed.aux_output_connector": {},
        "vllm.distributed.aux_output_connector.connector": dict(AuxOutputSchedulerConnector=object),
        # Route-capture patches need vLLM's connector classes; this file loads none of them.
        "arctic_platform.inference.vllm.own_route_rows": dict(ensure_own_route_rows=lambda: None),
        "vllm.v1.core.sched.output": dict(NewRequestData=NewRequestData),
        "vllm.v1.worker": {},
        "vllm.v1.worker.gpu": {},
        "vllm.v1.worker.gpu.model_runner": dict(GPUModelRunner=GPUModelRunner),
        "vllm.v1.worker.gpu_worker": dict(Worker=type("Worker", (), {})),
    }.items():
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__dict__.update(attrs)
    for name in (
        "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched", "vllm.v1.metrics", "vllm.distributed",
        "vllm.distributed.aux_output_connector", "vllm.v1.worker", "vllm.v1.worker.gpu",
    ):
        sys.modules[name].__path__ = []
    # The batched receiver asks vLLM which destinations lie in another pipeline stage's layers.
    models_utils = types.ModuleType("vllm.model_executor.models.utils")

    class PPMissingLayer(nn.Identity):
        pass

    def is_pp_missing_parameter(name, model):  # vLLM's rule: under a missing layer's prefix
        return any(
            name.startswith(prefix + ".")
            for prefix, module in model.named_modules()
            if isinstance(module, PPMissingLayer)
        )

    models_utils.PPMissingLayer = PPMissingLayer
    models_utils.is_pp_missing_parameter = is_pp_missing_parameter
    for name in ("vllm.model_executor", "vllm.model_executor.models"):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = []
    sys.modules["vllm.model_executor.models.utils"] = models_utils

from arctic_platform.inference.server.weight_sync.receiver import (
    WeightSyncExtension,
    _loaded_destination_names,
    _model_parameter_l2,
    _tensor_l2_sq,
)


def test_direct_zero_copy_keeps_non_contiguous_parameter_views(monkeypatch):
    base = torch.zeros((4, 4))
    view = base[:, 1]
    assert not view.is_contiguous()

    class FakeWriter:
        def __init__(self, model, device) -> None:
            pass

        def all_keys(self):
            return ["weight"]

        def get_view(self, name):
            assert name == "weight"
            return view

    class FakeEngine:
        def __init__(self) -> None:
            self.param_views = None

        def receive_weights_direct(self, param_views):
            self.param_views = param_views
            return {"params_loaded": 1}

    import arctic_platform.inference.server.weight_sync.utils as utils

    monkeypatch.setattr(utils, "_DirectParamWriter", FakeWriter)

    fake_engine = FakeEngine()
    loaded = WeightSyncExtension._load_direct_zero_copy(
        SimpleNamespace(device=torch.device("cpu")),
        model=object(),
        engine=fake_engine,
    )

    assert loaded == 1
    assert fake_engine.param_views["weight"] is view


def test_direct_zero_copy_rejects_orphan_sources(monkeypatch):
    class FakeWriter:
        def __init__(self, model, device) -> None:
            pass

        def all_keys(self):
            return ["weight"]

        def get_view(self, name):
            return torch.zeros(1)

    class FakeEngine:
        def receive_weights_direct(self, param_views):
            return {"params_loaded": 1, "orphan": 1}

    import arctic_platform.inference.server.weight_sync.utils as utils

    monkeypatch.setattr(utils, "_DirectParamWriter", FakeWriter)

    with pytest.raises(
        AssertionError,
        match=r"_load_direct_zero_copy.*1/1 tensor",
    ):
        WeightSyncExtension._load_direct_zero_copy(
            SimpleNamespace(device=torch.device("cpu")),
            model=object(),
            engine=FakeEngine(),
        )


def test_direct_param_writer_maps_checkpoint_wrapped_layer_keys(monkeypatch):
    class FakeQKVParallelLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.output_dim = 0
            self.output_sizes = [2, 2, 2]
            self.tp_size = 1
            self.weight = nn.Parameter(torch.arange(18, dtype=torch.float32).reshape(6, 3))

    class FakeMergedColumnParallelLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.output_dim = 0
            self.output_sizes = [2, 4]
            self.tp_size = 1
            self.weight = nn.Parameter(torch.arange(18, dtype=torch.float32).reshape(6, 3))

    linear_module = types.ModuleType("vllm.model_executor.layers.linear")
    linear_module.QKVParallelLinear = FakeQKVParallelLinear
    linear_module.MergedColumnParallelLinear = FakeMergedColumnParallelLinear
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor", types.ModuleType("vllm.model_executor"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers", types.ModuleType("vllm.model_executor.layers"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", linear_module)

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.qkv_proj = FakeQKVParallelLinear()
            self.mlp = nn.Module()
            self.mlp.gate_up_proj = FakeMergedColumnParallelLinear()
            self.mlp.experts = nn.Module()
            self.mlp.experts.routed_experts = nn.Module()
            self.mlp.experts.routed_experts.w13_weight = nn.Parameter(
                torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
            )
            self.mlp.experts.routed_experts.w2_weight = nn.Parameter(
                torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
            )
            self.input_layernorm = nn.LayerNorm(3)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

    from arctic_platform.inference.server.weight_sync.utils import _DirectParamWriter

    writer = _DirectParamWriter(Model(), torch.device("cpu"))

    unwrapped_q = writer.get_view("model.layers.0.self_attn.q_proj.weight")
    wrapped_q = writer.get_view(
        "model.layers.0._checkpoint_wrapped_module.self_attn.q_proj.weight"
    )
    unwrapped_gate = writer.get_view("model.layers.0.mlp.gate_proj.weight")
    wrapped_gate = writer.get_view(
        "model.layers.0._checkpoint_wrapped_module.mlp.gate_proj.weight"
    )
    unwrapped_w13 = writer.get_view(
        "model.layers.0.mlp.experts.w13_weight"
    )
    wrapped_w13 = writer.get_view(
        "model.layers.0._checkpoint_wrapped_module.mlp.experts.w13_weight"
    )
    unwrapped_w2 = writer.get_view(
        "model.layers.0.mlp.experts.w2_weight"
    )
    wrapped_w2 = writer.get_view(
        "model.layers.0._checkpoint_wrapped_module.mlp.experts.w2_weight"
    )
    unwrapped_ln = writer.get_view("model.layers.0.input_layernorm.weight")
    wrapped_ln = writer.get_view(
        "model.layers.0._checkpoint_wrapped_module.input_layernorm.weight"
    )

    assert wrapped_q is unwrapped_q
    assert wrapped_gate is unwrapped_gate
    assert wrapped_w13 is unwrapped_w13
    assert wrapped_w2 is unwrapped_w2
    assert wrapped_ln is unwrapped_ln
    assert unwrapped_q is not None
    assert unwrapped_gate is not None
    assert unwrapped_w13 is not None
    assert unwrapped_w2 is not None
    assert unwrapped_ln is not None
    assert tuple(unwrapped_q.shape) == (2, 3)
    assert tuple(unwrapped_gate.shape) == (2, 3)
    assert tuple(unwrapped_w13.shape) == (2, 3, 3)
    assert tuple(unwrapped_w2.shape) == (2, 3, 3)
    assert tuple(unwrapped_ln.shape) == (3,)

    assert writer.get_destination(
        "model.layers.0._checkpoint_wrapped_module.self_attn.q_proj.weight"
    ) == "model.layers.0.self_attn.qkv_proj.weight"
    assert writer.get_destination(
        "model.layers.0._checkpoint_wrapped_module.mlp.gate_proj.weight"
    ) == "model.layers.0.mlp.gate_up_proj.weight"
    assert writer.get_destination(
        "model.layers.0._checkpoint_wrapped_module.mlp.experts.w13_weight"
    ) == "model.layers.0.mlp.experts.routed_experts.w13_weight"
    assert writer.get_destination(
        "model.layers.0._checkpoint_wrapped_module.input_layernorm.weight"
    ) == "model.layers.0.input_layernorm.weight"


class _FakeEngine:
    def __init__(self, items):
        self._items = items

    def receive_weights(self, in_row_blocks=None):
        yield from self._items


def test_load_direct_tracks_canonical_destinations_and_fusion(monkeypatch):
    fused = torch.zeros(4)

    class FakeWriter:
        def __init__(self, model, device) -> None:
            self._views = {
                "q.weight": fused[:2],
                "k.weight": fused[2:],
            }

        def get_view(self, name):
            return self._views.get(name)

        def get_destination(self, name):
            return "qkv.weight" if name in self._views else None

    import arctic_platform.inference.server.weight_sync.utils as utils

    monkeypatch.setattr(utils, "_DirectParamWriter", FakeWriter)
    (
        loaded,
        recv_l2_sq,
        applied_source_l2_sq,
        mappings,
        skipped,
    ) = WeightSyncExtension._load_direct(
        SimpleNamespace(device=torch.device("cpu")),
        model=object(),
        engine=_FakeEngine(
            [
                ("q.weight", torch.tensor([1.0, 2.0])),
                ("k.weight", torch.tensor([3.0, 4.0])),
            ]
        ),
    )

    assert loaded == 2
    assert recv_l2_sq == 30.0
    assert applied_source_l2_sq == 30.0
    assert skipped == []
    assert mappings == {
        "q.weight": ["qkv.weight"],
        "k.weight": ["qkv.weight"],
    }
    assert _loaded_destination_names(mappings) == {"qkv.weight"}
    assert torch.equal(fused, torch.tensor([1.0, 2.0, 3.0, 4.0]))


def test_load_batched_tracks_many_sources_to_one_destination():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fused_weight = nn.Parameter(torch.zeros(4))

        def load_weights(self, weights):
            for name, tensor in weights:
                if name == "part_a":
                    self.fused_weight.data[:2].copy_(tensor)
                elif name == "part_b":
                    self.fused_weight.data[2:].copy_(tensor)
            return {"fused_weight"}

    model = Model()
    (
        loaded,
        recv_l2_sq,
        applied_source_l2_sq,
        mappings,
        skipped,
    ) = WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")),
        model,
        _FakeEngine(
            [
                ("part_a", torch.tensor([1.0, 4.0])),
                ("part_b", torch.tensor([5.0, 0.0])),
            ]
        ),
    )

    assert loaded == 2
    assert recv_l2_sq == 42.0
    assert applied_source_l2_sq == 42.0
    assert skipped == []
    assert mappings == {
        "part_a": ["fused_weight"],
        "part_b": ["fused_weight"],
    }
    full, loaded_subset, param_l2, loaded_param_l2 = _model_parameter_l2(
        model,
        torch.device("cpu"),
        _loaded_destination_names(mappings),
        collect=True,
    )
    assert full == loaded_subset == 42.0
    assert param_l2 == {"fused_weight": 42.0}
    assert loaded_param_l2 == {"fused_weight": 42.0}


def test_model_parameter_l2_excludes_receiver_only_composite_parameters():
    class CompositeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Parameter(torch.tensor([1.0, 4.0, 5.0]))
            self.vision_tower = nn.Parameter(torch.tensor([3.0, 7.0]))

    full, loaded_subset, param_l2, loaded_param_l2 = _model_parameter_l2(
        CompositeModel(),
        torch.device("cpu"),
        {"language_model"},
        collect=True,
    )

    assert full == 100.0
    assert loaded_subset == 42.0
    assert param_l2 == {
        "language_model": 42.0,
        "vision_tower": 58.0,
    }
    assert loaded_param_l2 == {"language_model": 42.0}


def _expected_tensor_l2_sq(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.float().pow(2).sum().double()


def test_tensor_l2_sq_accepts_noncontiguous_tensor():
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not tensor.is_contiguous()
    torch.testing.assert_close(
        _tensor_l2_sq(tensor, chunk_numel=5),
        _expected_tensor_l2_sq(tensor),
    )


@pytest.mark.parametrize(
    "tensor,chunk_numel",
    [
        (torch.empty(0), 1 << 20),
        (torch.tensor(3.0), 1),
        (torch.tensor([1.5], dtype=torch.float32), 1),
        (torch.arange(8, dtype=torch.float32), 4),
        (torch.arange(10, dtype=torch.float32), 3),
        (torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t(), 5),
    ],
)
def test_tensor_l2_sq_matches_single_shot_across_chunk_boundaries(tensor, chunk_numel):
    torch.testing.assert_close(
        _tensor_l2_sq(tensor, chunk_numel=chunk_numel),
        _expected_tensor_l2_sq(tensor),
    )


def test_load_batched_counts_empty_loader_result_as_rank_skip(caplog):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

        def load_weights(self, weights):
            name, tensor = next(iter(weights))
            if name == "weight":
                self.weight.data.copy_(tensor)
                return {"weight"}
            return set()

    result = WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")),
        Model(),
        _FakeEngine(
            [
                ("weight", torch.tensor([2.0])),
                ("non_local.weight", torch.tensor([3.0])),
            ]
        )
    )

    loaded, recv_l2_sq, applied_l2_sq, mappings, skipped = result
    assert loaded == 2
    assert recv_l2_sq == 13.0
    assert applied_l2_sq == 4.0
    assert mappings == {"weight": ["weight"]}
    assert skipped == ["non_local.weight"]
    assert [record for record in caplog.records if record.levelname == "WARNING"] == [
        caplog.records[-1]
    ]
    assert "skipped 1/2" in caplog.records[-1].getMessage()


def test_hf_sync_of_declared_export_buffers_passes_loaded_destination_check(monkeypatch):
    from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights

    def ngram_model():
        # Qwen3.8 shape: a trained parameter beside constant int64 hash tables that
        # Qwen4ExpTextNGramEmbeddingPrimeRL declares in _dss_weight_export_buffers.
        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([nn.Module()])
        ngram = model.model.layers[0].ngram_embedding = nn.Module()
        ngram._dss_weight_export_buffers = frozenset({"layer_multipliers"})
        ngram.weight = nn.Parameter(torch.zeros(2))
        ngram.register_buffer("layer_multipliers", torch.tensor([23703573157769, 8052911324071]))
        return model

    class Trainer(nn.Module):
        @staticmethod
        def convert_layer_to_hf(layer_state, layer_index):
            return layer_state

    class Sampler(nn.Module):
        def load_weights(self, weights):
            # vLLM's loaders also place persistent buffers and report them as loaded.
            state = self.state_dict(keep_vars=True)
            for name, tensor in weights:
                state[name].data.copy_(tensor)
            return {name for name, _ in weights}

    trainer, sampler = Trainer(), Sampler()
    trainer.model = ngram_model().model
    sampler.model = ngram_model().model
    trainer.model.layers[0].ngram_embedding.weight.data.copy_(torch.tensor([3.0, 4.0]))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    loaded, recv_l2_sq, applied_l2_sq, mappings, skipped = WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")),
        sampler,
        _FakeEngine(list(build_iter_full_hf_weights(trainer)())),
    )
    _, loaded_l2_sq, _, _ = _model_parameter_l2(
        sampler, torch.device("cpu"), _loaded_destination_names(mappings)
    )

    assert torch.equal(sampler.model.layers[0].ngram_embedding.weight, torch.tensor([3.0, 4.0]))
    assert recv_l2_sq == applied_l2_sq == loaded_l2_sq == 25.0
    assert skipped == []


def test_load_direct_still_rejects_orphan_sources(monkeypatch):
    class FakeWriter:
        def __init__(self, model, device) -> None:
            pass

        def get_view(self, name):
            return None

        def get_destination(self, name):
            return None

    import arctic_platform.inference.server.weight_sync.utils as utils

    monkeypatch.setattr(utils, "_DirectParamWriter", FakeWriter)

    with pytest.raises(AssertionError, match="dropped on the floor"):
        WeightSyncExtension._load_direct(
            SimpleNamespace(device=torch.device("cpu")),
            object(),
            _FakeEngine([("missing.weight", torch.ones(1))]),
        )


def test_load_fp8_tracks_all_received_bytes(monkeypatch):
    class FakeUpdater:
        pending = 0

        def __init__(self, model, dtype, device) -> None:
            self.names = []

        def feed(self, name, tensor):
            self.names.append(name)

    import arctic_platform.inference.server.weight_sync.utils as utils

    monkeypatch.setattr(utils, "_FP8InplaceUpdater", FakeUpdater)
    loaded, recv_l2_sq = WeightSyncExtension._load_fp8(
        SimpleNamespace(
            device=torch.device("cpu"),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
        object(),
        _FakeEngine(
            [
                ("first.weight", torch.tensor([1.0, 2.0])),
                ("second.weight", torch.tensor([3.0])),
            ]
        ),
    )

    assert loaded == 2
    assert recv_l2_sq == 14.0


def test_fp8_updater_uses_native_weight_loader_for_tp_sharding(monkeypatch):
    from arctic_platform.inference.server.weight_sync.utils import _FP8InplaceUpdater

    linear_module = types.ModuleType("vllm.model_executor.layers.linear")

    class RowParallelLinear:
        tp_rank = 3
        tp_size = 4

        def weight_loader(self, param, loaded):
            param.data.copy_(loaded.narrow(1, 6, 2))

    linear_module.RowParallelLinear = RowParallelLinear
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.linear", linear_module
    )

    target = nn.Parameter(
        torch.zeros((4, 2), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    target_scale = nn.Parameter(torch.zeros((2, 1)), requires_grad=False)
    module = RowParallelLinear()
    updater = _FP8InplaceUpdater.__new__(_FP8InplaceUpdater)
    updater._params = {
        "layer.down_proj.weight": target,
        "layer.down_proj.weight_scale_inv": target_scale,
    }
    updater._fp8_modules = {"layer.down_proj": module}
    updater._bufs = {}
    updater._shards_left = {}

    full = torch.arange(32, dtype=torch.float32).reshape(4, 8).to(
        torch.float8_e4m3fn
    )
    updater.feed("layer.down_proj.weight", full)
    full_scale = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    updater.feed("layer.down_proj.weight_scale_inv", full_scale)

    torch.testing.assert_close(target.data.float(), full[:, 6:8].float())
    torch.testing.assert_close(target_scale, full_scale[:, 3:4])
    assert updater.pending == 0


def _install_fp8_vllm_stubs(monkeypatch):
    class _Linear(nn.Module):
        def __init__(self, weight, *, tp_rank=0, tp_size=1, output_partition_sizes=None):
            super().__init__()
            self.weight = weight
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            if output_partition_sizes is not None:
                self.output_partition_sizes = output_partition_sizes

    class ColumnParallelLinear(_Linear):
        pass

    class MergedColumnParallelLinear(ColumnParallelLinear):
        def weight_loader(self, param, loaded, shard_id=None):
            rows = loaded.shape[0]
            param.data.narrow(0, shard_id * rows, rows).copy_(loaded)

    class QKVParallelLinear(ColumnParallelLinear):
        pass

    class RowParallelLinear(_Linear):
        pass

    class BasevLLMParameter(nn.Parameter):
        pass

    linear = types.ModuleType("vllm.model_executor.layers.linear")
    linear.ColumnParallelLinear = ColumnParallelLinear
    linear.MergedColumnParallelLinear = MergedColumnParallelLinear
    linear.QKVParallelLinear = QKVParallelLinear
    linear.RowParallelLinear = RowParallelLinear
    parameter = types.ModuleType("vllm.model_executor.parameter")
    parameter.BasevLLMParameter = BasevLLMParameter
    custom_ops = types.ModuleType("vllm._custom_ops")
    custom_ops.scaled_fp8_quant = lambda tensor, scale=None: (
        tensor.to(torch.float8_e4m3fn),
        torch.tensor([2.0]),
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", linear)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.parameter", parameter)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", custom_ops)
    return linear


def _frozen(tensor):
    return nn.Parameter(tensor, requires_grad=False)


@pytest.mark.parametrize("layer", ["row", "column", "merged"])
def test_fp8_updater_shards_scales_from_the_full_tensor(monkeypatch, layer):
    from arctic_platform.inference.server.weight_sync.utils import _FP8InplaceUpdater

    linear = _install_fp8_vllm_stubs(monkeypatch)
    full_scale = torch.arange(48, dtype=torch.float32).reshape(8, 6)
    weight = _frozen(torch.zeros((2, 2), dtype=torch.float8_e4m3fn))
    if layer == "row":
        module = linear.RowParallelLinear(weight, tp_rank=1, tp_size=2)
        expected = full_scale[:, 3:6]
    elif layer == "column":
        module = linear.ColumnParallelLinear(weight, tp_rank=1, tp_size=2)
        expected = full_scale[4:8]
    else:
        module = linear.MergedColumnParallelLinear(
            weight, tp_rank=1, tp_size=2, output_partition_sizes=[2, 2]
        )
        expected = torch.cat([full_scale[2:4], full_scale[6:8]])
    target_scale = _frozen(torch.zeros(expected.T.shape))
    updater = _FP8InplaceUpdater.__new__(_FP8InplaceUpdater)
    updater._params = {"layer.proj.weight_scale_inv": target_scale}
    updater._fp8_modules = {"layer.proj": module}

    updater.feed("layer.proj.weight_scale_inv", full_scale)

    torch.testing.assert_close(target_scale.data, expected.T)


def test_fp8_updater_rejects_scales_that_do_not_split_across_tp(monkeypatch):
    from arctic_platform.inference.server.weight_sync.utils import _FP8InplaceUpdater

    linear = _install_fp8_vllm_stubs(monkeypatch)
    weight = _frozen(torch.zeros((2, 2), dtype=torch.float8_e4m3fn))
    updater = _FP8InplaceUpdater.__new__(_FP8InplaceUpdater)
    updater._params = {"layer.proj.weight_scale_inv": _frozen(torch.zeros(1, 1))}
    updater._fp8_modules = {"layer.proj": linear.RowParallelLinear(weight, tp_size=2)}

    with pytest.raises(ValueError, match="does not split"):
        updater.feed("layer.proj.weight_scale_inv", torch.zeros(1, 3))


def test_fp8_updater_requantizes_bf16_and_copies_unquantized_layers(monkeypatch):
    from arctic_platform.inference.server.weight_sync.utils import _FP8InplaceUpdater

    linear = _install_fp8_vllm_stubs(monkeypatch)
    model = nn.Module()
    model.mlp = nn.Module()
    model.mlp.gate_up_proj = linear.MergedColumnParallelLinear(
        _frozen(torch.zeros((4, 6), dtype=torch.float8_e4m3fn))
    )
    model.mlp.gate_up_proj.weight_scale = _frozen(torch.zeros(1))
    model.mlp.down_proj = linear.RowParallelLinear(
        _frozen(torch.zeros((4, 6), dtype=torch.bfloat16))
    )
    updater = _FP8InplaceUpdater(model, torch.bfloat16, "cpu")
    gate = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    up = gate + 12
    down = torch.ones((4, 6), dtype=torch.bfloat16)

    updater.feed("mlp.gate_proj.weight", gate)
    updater.feed("mlp.up_proj.weight", up)
    updater.feed("mlp.down_proj.weight", down)

    assert updater.pending == 0
    torch.testing.assert_close(
        model.mlp.gate_up_proj.weight.data.float(),
        torch.cat([gate, up]).T.to(torch.float8_e4m3fn).float(),
    )
    torch.testing.assert_close(
        model.mlp.gate_up_proj.weight_scale.data, torch.tensor([2.0])
    )
    torch.testing.assert_close(model.mlp.down_proj.weight.data, down)


def test_fused_writer_reports_canonical_moe_destination():
    class RoutedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(1, 2, 1))
            self.w2_weight = nn.Parameter(torch.zeros(1, 1, 1))

        def _map_global_expert_id_to_local_expert_id(self, expert_id):
            return expert_id

        def weight_loader(self, *args, **kwargs):
            return True

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = nn.Module()
            self.mlp.experts.routed_experts = RoutedExperts()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

    from arctic_platform.inference.server.weight_sync.utils import _ShardAwareFusedWriter

    writer = _ShardAwareFusedWriter(Model(), torch.device("cpu"))

    assert writer.destination_name(
        "model.layers.0.mlp.experts.w13_weight"
    ) == "model.layers.0.mlp.experts.routed_experts.w13_weight"
    assert writer.destination_name(
        "model.layers.0.mlp.experts.w2_weight"
    ) == "model.layers.0.mlp.experts.routed_experts.w2_weight"
    wrapped_w13 = (
        "model.layers.0._checkpoint_wrapped_module.mlp.experts.w13_weight"
    )
    assert writer.destination_name(wrapped_w13) == (
        "model.layers.0.mlp.experts.routed_experts.w13_weight"
    )
    assert writer.feed(wrapped_w13, torch.ones(1, 2, 1))


def test_fused_writer_reports_minimax_block_sparse_moe_destination():
    class RoutedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(1, 2, 1))
            self.w2_weight = nn.Parameter(torch.zeros(1, 1, 1))

        def _map_global_expert_id_to_local_expert_id(self, expert_id):
            return expert_id

        def weight_loader(self, *args, **kwargs):
            return True

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_sparse_moe = nn.Module()
            self.block_sparse_moe.experts = nn.Module()
            self.block_sparse_moe.experts.routed_experts = RoutedExperts()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

    from arctic_platform.inference.server.weight_sync.utils import _ShardAwareFusedWriter

    writer = _ShardAwareFusedWriter(Model(), torch.device("cpu"))
    assert writer.destination_name(
        "model.layers.0.block_sparse_moe.experts.w13_weight"
    ) == "model.layers.0.block_sparse_moe.experts.routed_experts.w13_weight"


def test_canonicalize_fused_moe_destination_inserts_routed_experts():
    from arctic_platform.inference.server.weight_sync.receiver import (
        _canonicalize_fused_moe_destination,
    )

    params = {
        "model.layers.0.block_sparse_moe.experts.routed_experts.w13_weight",
        "model.layers.0.block_sparse_moe.experts.routed_experts.w2_weight",
    }
    assert _canonicalize_fused_moe_destination(
        "model.layers.0.block_sparse_moe.experts.w13_weight", params
    ) == "model.layers.0.block_sparse_moe.experts.routed_experts.w13_weight"
    assert _canonicalize_fused_moe_destination(
        "model.layers.0.block_sparse_moe.experts.routed_experts.w13_weight", params
    ) == "model.layers.0.block_sparse_moe.experts.routed_experts.w13_weight"


def test_fused_writer_feeds_nongated_w13_as_w1_only():
    calls: list[str] = []

    class RoutedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(2, 4, 1))
            self.w2_weight = nn.Parameter(torch.zeros(2, 1, 1))
            self.moe_config = SimpleNamespace(is_act_and_mul=False)

        def _map_global_expert_id_to_local_expert_id(self, expert_id):
            return expert_id

        def weight_loader(self, param, tensor, weight_name, shard_id, expert_id,
                          return_success=False):
            calls.append(shard_id)
            assert tensor.shape[0] == 4
            return True

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mixer = nn.Module()
            self.mixer.experts = RoutedExperts()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

    from arctic_platform.inference.server.weight_sync.utils import _ShardAwareFusedWriter

    writer = _ShardAwareFusedWriter(Model(), torch.device("cpu"))
    assert writer.feed(
        "model.layers.0.mixer.experts.w13_weight", torch.ones(2, 4, 1)
    )
    assert calls == ["w1", "w1"]


@pytest.fixture(autouse=True)
def cpu_device_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 0))


@pytest.mark.parametrize(
    ("quantization", "weight_format", "applicable"),
    [(None, "hf", True), ("fp8", "vllm", False)],
)
def test_broadcast_reports_loaded_validation_applicability(
    monkeypatch,
    quantization,
    weight_format,
    applicable,
):
    parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 1
    parallel_state.get_world_group = lambda: SimpleNamespace(rank=0)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.parallel_state",
        parallel_state,
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

    model = nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(2.0)
    extension = SimpleNamespace(
        device=torch.device("cpu"),
        model_runner=SimpleNamespace(model=model),
        model_config=SimpleNamespace(quantization=quantization),
        _get_or_create_broadcast_engine=lambda *args: object(),
        _load_batched=lambda model, engine: (
            1,
            4.0,
            4.0,
            {"source.weight": ["weight"]},
            [],
        ),
        _load_fp8=lambda model, engine: (1, 4.0),
        _build_result=lambda *args: {"status": "done"},
    )

    result = WeightSyncExtension.sync_weights_broadcast(
        extension,
        "127.0.0.1",
        1234,
        1,
        2,
        weight_format=weight_format,
    )

    assert result["recv_l2_sq"] == 4.0
    assert result["model_l2_sq_after"] == 4.0
    assert result["loaded_destination_validation_applicable"] is applicable
    assert result["loaded_destination_trace_collected"] is False
    assert ("loaded_model_l2_sq_after" in result) is applicable
    assert ("loaded_parameter_count" in result) is applicable
    assert ("applied_source_l2_sq" in result) is applicable


def test_broadcast_distinguishes_full_and_loaded_parameter_traces(monkeypatch):
    parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 1
    parallel_state.get_world_group = lambda: SimpleNamespace(rank=0)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.parallel_state",
        parallel_state,
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setenv("ARCTIC_INFERENCE_DUMP_PARAM_L2", "1")

    model = nn.Linear(1, 1)
    model.weight.data.fill_(2.0)
    model.bias.data.fill_(3.0)
    extension = SimpleNamespace(
        device=torch.device("cpu"),
        model_runner=SimpleNamespace(model=model),
        model_config=SimpleNamespace(quantization=None),
        _get_or_create_broadcast_engine=lambda *args: object(),
        _load_batched=lambda model, engine: (
            2,
            13.0,
            4.0,
            {"source.weight": ["weight"]},
            ["receiver_only.bias"],
        ),
        _build_result=lambda *args: {"status": "done"},
    )

    result = WeightSyncExtension.sync_weights_broadcast(
        extension,
        "127.0.0.1",
        1234,
        1,
        2,
        weight_format="hf",
    )

    assert result["param_l2"] == {"weight": 4.0, "bias": 9.0}
    assert result["loaded_param_l2"] == {"weight": 4.0}
    assert result["applied_source_l2_sq"] == 4.0
    assert result["skipped_source_count"] == 1
    assert result["skipped_source_names"] == ["receiver_only.bias"]
    assert result["loaded_destination_trace_collected"] is True


class _ShardingModel(nn.Module):
    """Installs its TP rank's row of ``proj`` and all of ``norm``; ``fault`` breaks rank 1's install."""

    def __init__(self, rank, fault):
        super().__init__()
        self.rank, self.fault = rank, fault if rank == 1 else None
        self.proj = nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.zeros(3))

    def load_weights(self, weights):
        for name, tensor in weights:
            value = tensor[self.rank] if name == "proj" else tensor
            if self.fault == "unapplied" or (self.fault == "dropped" and name == "norm"):
                continue
            if self.fault == "partial" and name == "proj":
                value = torch.cat([value[:1], self.proj.data[1:].float()])
            getattr(self, name).data.copy_(value)
        return {name for name, _ in weights}


def _broadcast_replica(monkeypatch, fault):
    """One TP-2 replica's reply: each rank loads the same received tensors, then the worker gathers the ranks."""
    from arctic_platform.inference.server.worker import InferenceWorker

    parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 2
    parallel_state.get_world_group = lambda: SimpleNamespace(rank=0)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    weights = [("proj", torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])), ("norm", torch.tensor([1.0, 1.0, 2.0]))]
    ranks = []
    for rank in range(2):
        extension = SimpleNamespace(
            device=torch.device("cpu"),
            model_runner=SimpleNamespace(model=_ShardingModel(rank, fault)),
            model_config=SimpleNamespace(quantization=None),
            _get_or_create_broadcast_engine=lambda *args: SimpleNamespace(receive_weights=lambda *a: iter(weights)),
            _build_result=lambda *args: {"status": "done"},
        )
        extension._load_batched = lambda model, engine, ext=extension: WeightSyncExtension._load_batched(
            ext, model, engine
        )
        ranks.append(WeightSyncExtension.sync_weights_broadcast(extension, "127.0.0.1", 1234, 1, 5))

    class FakeLLM:
        async def collective_rpc(self, *args, **kwargs):
            return ranks

    worker = SimpleNamespace(llm=FakeLLM(), abort_all_streams=_noop_abort_all_streams)
    worker_class = InferenceWorker.__ray_metadata__.modified_class
    return asyncio.run(worker_class.sync_weights_broadcast(worker, "127.0.0.1", 1234, 1, 5))


@pytest.mark.parametrize("fault", ["unapplied", "partial", "dropped"])
def test_broadcast_returns_every_ranks_installed_sum_of_squares(monkeypatch, fault):
    """A rank that kept old weights, wrote part of a tensor or dropped one differs from the same rank elsewhere."""
    healthy = _broadcast_replica(monkeypatch, fault=None)
    faulty = _broadcast_replica(monkeypatch, fault=fault)

    assert healthy["rank_recv_l2_sq"] == faulty["rank_recv_l2_sq"]
    assert healthy["rank_model_l2_sq_after"][0] == faulty["rank_model_l2_sq_after"][0]
    assert healthy["rank_model_l2_sq_after"][1] != faulty["rank_model_l2_sq_after"][1]


def _ipc_tensor(*args):
    return torch.ones(1)


def _ipc_payload(names):
    import base64
    import pickle

    handles = [{"gpu0": (_ipc_tensor, [None] * 7)} for _ in names]
    return {"names": names, "ipc_handles_pickled": base64.b64encode(pickle.dumps(handles))}


def _run_sync_entry_point(entry_point, extension, tmp_path):
    if entry_point in ("sync_weights", "sync_weights_broadcast", "sync_spec_weights"):
        return getattr(WeightSyncExtension, entry_point)(extension, "127.0.0.1", 1234, 1, 2)
    if entry_point == "load_weights_cuda_ipc":
        return WeightSyncExtension.load_weights_cuda_ipc(extension, _ipc_payload(["w"]))
    if entry_point == "load_weights_cuda_ipc_chunk":
        first = WeightSyncExtension.load_weights_cuda_ipc_chunk(extension, _ipc_payload(["w"]))
        assert "cached_weight_copies_refreshed" not in first
        return WeightSyncExtension.load_weights_cuda_ipc_chunk(extension, _ipc_payload(["w"]), validate_names=["w"])
    path = tmp_path / "weights.pt"
    torch.save([("w", torch.ones(1))], path)
    return WeightSyncExtension.load_weights_from_shm_path(extension, str(path))


@pytest.mark.parametrize(
    "entry_point,draft_attribute",
    [
        ("sync_weights", "drafter"),
        ("sync_weights_broadcast", "drafter"),
        ("sync_spec_weights", "drafter"),
        ("sync_spec_weights", "speculator"),
        ("load_weights_cuda_ipc", "drafter"),
        ("load_weights_cuda_ipc_chunk", "drafter"),
        ("load_weights_from_shm_path", "drafter"),
    ],
)
def test_sync_refreshes_glm5next_cached_weight_copies(monkeypatch, tmp_path, entry_point, draft_attribute):
    parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 2
    parallel_state.get_world_group = lambda: SimpleNamespace(rank=0)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(uuid="gpu0"))

    # vLLM 0.31.0 Glm5NextLinearAttention: fp32 [C, 1, 4] q/k/v conv weights, and the
    # merged weight its first forward caches under inference mode (kda.py:505-515).
    kda = nn.Module()
    convs = []
    for i, name in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
        conv = nn.Module()
        conv.weight = nn.Parameter(torch.arange(12.0).view(3, 1, 4) + 100 * i, requires_grad=False)
        setattr(kda, name, conv)
        convs.append(conv)

    def merged():
        return torch.cat([c.weight.view(c.weight.size(0), c.weight.size(2)) for c in convs]).contiguous()

    # Glm5NextIndexer: bf16 wk_weights_proj (head_dim key rows, then the head-gate rows), and the
    # fp32 transpose of the head-gate rows its first forward caches (attention.py:338-344).
    indexer = nn.Module()
    indexer.head_dim = 2
    indexer.wk_weights_proj = nn.Module()
    indexer.wk_weights_proj.weight = nn.Parameter(torch.arange(15.0).view(5, 3).bfloat16(), requires_grad=False)

    def head_gate():
        return indexer.wk_weights_proj.weight.data[indexer.head_dim :, :].t().contiguous().float()

    with torch.inference_mode():
        kda._merged_conv_weight = merged()
        indexer._wp_fp32 = head_gate()
    cache_address = kda._merged_conv_weight.data_ptr()
    head_gate_address = indexer._wp_fp32.data_ptr()

    def update_in_place():  # ColumnParallelLinear.weight_loader: param.data.copy_
        for param in (*(conv.weight for conv in convs), indexer.wk_weights_proj.weight):
            param.data.add_(1.0)

    class Model(nn.ModuleDict):
        def load_weights(self, weights):
            names = {name for name, _ in weights}
            update_in_place()
            return names

    def load_batched(model, engine):
        update_in_place()
        return 4, 0.0, 0.0, {}, []

    model = Model({"kda": kda, "indexer": indexer})
    extension = SimpleNamespace(
        device=torch.device("cpu"),
        model_runner=SimpleNamespace(
            model=model, get_draft_model=lambda: model, **{draft_attribute: SimpleNamespace(model=model)}
        ),
        model_config=SimpleNamespace(quantization=None),
        _get_or_create_engine=lambda *args, **kwargs: _FakeEngine([("w", torch.ones(1))]),
        _get_or_create_broadcast_engine=lambda *args: object(),
        _load_batched=load_batched,
        _build_result=lambda *args: {"status": "done"},
        _validate_weight_sync_names=lambda *args, **kwargs: None,
    )
    extension._load_cpu_weights_into_model = lambda weights: WeightSyncExtension._load_cpu_weights_into_model(
        extension, weights
    )

    result = _run_sync_entry_point(entry_point, extension, tmp_path)

    assert result["cached_weight_copies_refreshed"] == 2
    assert torch.equal(kda._merged_conv_weight, merged()), "sampler still convolves with pre-sync conv weights"
    assert kda._merged_conv_weight.data_ptr() == cache_address
    assert torch.equal(indexer._wp_fp32, head_gate()), "sparse indexer still gates with pre-sync weights"
    assert indexer._wp_fp32.data_ptr() == head_gate_address


async def _noop_abort_all_streams():
    return None


def test_worker_gathers_full_and_loaded_parameter_traces(monkeypatch):
    from arctic_platform.inference.server.worker import InferenceWorker

    class FakeLLM:
        async def collective_rpc(self, *args, **kwargs):
            return [
                {
                    "loaded_destination_trace_collected": True,
                    "param_l2": {"weight": 4.0, "extra": 9.0},
                    "loaded_param_l2": {"weight": 4.0},
                }
            ]

    monkeypatch.setenv("ARCTIC_INFERENCE_DUMP_PARAM_L2", "1")
    worker_class = InferenceWorker.__ray_metadata__.modified_class
    result = asyncio.run(
        worker_class.sync_weights_broadcast(
            SimpleNamespace(
                llm=FakeLLM(),
                abort_all_streams=_noop_abort_all_streams,
            ),
            "127.0.0.1",
            1234,
            1,
            2,
        )
    )

    assert result["all_rank_param_l2"] == [{"weight": 4.0, "extra": 9.0}]
    assert result["all_rank_loaded_param_l2"] == [{"weight": 4.0}]
    assert "param_l2" not in result
    assert "loaded_param_l2" not in result


def test_broadcast_sync_reports_every_rank_memory(monkeypatch):
    """One broadcast reply preserves both ranks' peaks and retained memory from this load."""
    from arctic_platform.inference.server.worker import InferenceWorker

    extension = WeightSyncExtension()
    extension.model_runner = SimpleNamespace(model=nn.Linear(1, 1, bias=False))
    extension.model_config = SimpleNamespace(quantization=None)
    extension._get_or_create_broadcast_engine = lambda *args: object()
    parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 2
    parallel_state.get_world_group = lambda: SimpleNamespace(rank=extension.device.index)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)

    gpus = [SimpleNamespace(allocated=100, reserved=120, peak=500, peak_reserved=600) for _ in range(2)]

    def reset(device):
        gpu = gpus[device.index]
        gpu.peak, gpu.peak_reserved = gpu.allocated, gpu.reserved

    for api, attr in (("memory_allocated", "allocated"), ("max_memory_allocated", "peak"),
                      ("memory_reserved", "reserved"), ("max_memory_reserved", "peak_reserved")):
        monkeypatch.setattr(torch.cuda, api, lambda device, attr=attr: getattr(gpus[device.index], attr))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000 - 80 - gpus[device.index].reserved, 1000))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    def load(model, engine):
        rank = extension.device.index
        gpu, transient = gpus[rank], 10 * (rank + 1)
        gpu.peak = max(gpu.peak, gpu.allocated + transient)
        gpu.peak_reserved = max(gpu.peak_reserved, gpu.reserved + transient)
        gpu.allocated += 1
        gpu.reserved += transient // 2
        return 1, 4.0, 4.0, {"source.weight": ["weight"]}, []

    extension._load_batched = load

    class FakeLLM:
        async def collective_rpc(self, method, args):
            results = []
            for rank in range(2):
                extension.device = torch.device("cpu", rank)
                results.append(getattr(extension, method)(*args))
            return results

    worker_class = InferenceWorker.__ray_metadata__.modified_class
    result = asyncio.run(
        worker_class.sync_weights_broadcast(
            SimpleNamespace(llm=FakeLLM(), abort_all_streams=_noop_abort_all_streams), "127.0.0.1", 1234, 1, 3
        )
    )

    assert result["rank_memory"] == [
        {
            "mem_before_bytes": 100, "mem_peak_bytes": 100 + transient, "mem_after_bytes": 101,
            "mem_extra_bytes": transient, "mem_reserved_before_bytes": 120,
            "mem_reserved_peak_bytes": 120 + transient, "mem_reserved_after_bytes": 120 + transient // 2,
            "device_free_before_bytes": 800, "device_free_after_bytes": 800 - transient // 2, "device_total_bytes": 1000,
        }
        for transient in (10, 20)
    ]
    rank_zero = result["rank_memory"][0]
    assert {key: result[key] for key in rank_zero} == rank_zero


def test_load_batched_holds_one_rebuilt_oversized_tensor_at_a_time(monkeypatch):
    """Each rank rebuilds a tensor larger than the bucket whole; no earlier rebuild may still be alive then.

    Flash-Next's 3,355,443,200-byte ``gate_up_proj`` above a 2 GiB bucket measured +2x that on sampler GPU 0.
    The stream covers both ways a previous rebuild stays referenced: a small tensor between two rebuilds
    (``big_a`` -> ``big_b``) and two rebuilds back to back (``big_b`` -> ``big_c``, as GLM's w13 -> w2).
    """
    import weakref

    from arctic_platform.inference.server.weight_sync.engine import NCCLEngine

    class Stream:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(torch.cuda, "Event", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream())

    def chunk(name, shape, tensor_offset, nbytes, total):
        return dict(
            name=name, shape=shape, dtype="torch.uint8", offset=0, nbytes=nbytes,
            tensor_offset=tensor_offset, tensor_nbytes=total,
        )

    small = dict(name="small", shape=[2], dtype="torch.uint8", offset=4, nbytes=2)
    buckets = [
        [chunk("big_a", [8], 0, 4, 8)],
        [chunk("big_a", [8], 4, 4, 8), small],
        [chunk("big_b", [6], 0, 4, 6)],
        [chunk("big_b", [6], 4, 2, 6)],
        [chunk("big_c", [6], 0, 4, 6)],
        [chunk("big_c", [6], 4, 2, 6)],
    ]
    receiver = NCCLEngine.__new__(NCCLEngine)
    receiver.is_sender = False
    receiver.device = torch.device("cpu")
    receiver._nccl_stream = Stream()
    receiver._data_bufs = [torch.zeros(8, dtype=torch.uint8), torch.zeros(8, dtype=torch.uint8)]
    receiver.ensure_staging_buffers = lambda: None
    metas = {}

    def recv_pair(idx, stream):
        metas[idx] = dict(tensors=buckets.pop(0), is_last=not buckets)

    receiver._recv_pair = recv_pair
    receiver._parse_meta = metas.__getitem__

    real_empty, rebuilt, peaks = torch.empty, [], []

    def tracked_empty(*args, **kwargs):
        tensor = real_empty(*args, **kwargs)
        rebuilt.append((weakref.ref(tensor.untyped_storage()), tensor.nbytes))
        peaks.append(sum(nbytes for ref, nbytes in rebuilt if ref() is not None))
        return tensor

    class Model(nn.Module):
        def load_weights(self, weights):
            return {name for name, _ in weights}

    monkeypatch.setattr(torch, "empty", tracked_empty)
    loaded = WeightSyncExtension._load_batched(SimpleNamespace(device=receiver.device), Model(), receiver)[0]
    monkeypatch.undo()

    assert loaded == 4
    assert peaks == [8, 6, 6]


def test_load_batched_leaves_another_pipeline_stages_tensors_to_that_stage():
    """A destination in a layer this stage holds as a PPMissingLayer is neither applied nor skipped (TP8 x PP2)."""
    from vllm.model_executor.models.utils import PPMissingLayer

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(1, 1, bias=False), PPMissingLayer()])

        def load_weights(self, weights):
            name, tensor = next(iter(weights))
            if name == "layers.0.weight":
                self.layers[0].weight.data.copy_(tensor.view(1, 1))
            return {name.replace(".weight", ".experts.w13_weight") if name.startswith("layers.1.") else name}

    loaded, recv_l2_sq, applied_l2_sq, mappings, skipped = WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")),
        Model(),
        _FakeEngine([("layers.0.weight", torch.tensor([2.0])), ("layers.1.weight", torch.tensor([3.0]))]),
    )

    assert loaded == 2
    assert recv_l2_sq == 13.0
    assert applied_l2_sq == 4.0
    assert mappings == {"layers.0.weight": ["layers.0.weight"]}
    assert skipped == []


class _TensorParallelExperts(nn.Module):
    """One tensor-parallel rank of a fused MoE layer whose ``weight_loader`` does what vLLM's per-expert loader does:
    narrow this rank's slice of one expert's w1, w3 or w2 and copy it into that expert's slot."""

    def __init__(self, experts, inter, hidden, *, tp, rank, gated):
        super().__init__()
        self.tp, self.rank = tp, rank
        self.moe_config = SimpleNamespace(is_act_and_mul=gated)
        w13_rows = (2 if gated else 1) * inter // tp
        self.w13_weight = nn.Parameter(torch.zeros(experts, w13_rows, hidden, dtype=torch.bfloat16))
        self.w2_weight = nn.Parameter(torch.zeros(experts, hidden, inter // tp, dtype=torch.bfloat16))

    def _map_global_expert_id_to_local_expert_id(self, expert_id):
        return expert_id

    def weight_loader(self, param, loaded, weight_name, shard_id, expert_id, return_success=False):
        dim = 1 if shard_id == "w2" else 0
        size = loaded.shape[dim] // self.tp
        target = param.data[expert_id]
        if shard_id != "w2":
            target = target.narrow(0, size if shard_id == "w3" else 0, size)
        target.copy_(loaded.narrow(dim, self.rank * size, size))
        return True


class _MoEModel(nn.Module):
    def __init__(self, experts, inter, hidden, *, tp, rank, gated):
        super().__init__()
        self.embed = nn.Parameter(torch.zeros(12, hidden, dtype=torch.bfloat16))
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].mlp = nn.Module()
        experts = _TensorParallelExperts(experts, inter, hidden, tp=tp, rank=rank, gated=gated)
        self.model.layers[0].mlp.experts = experts

    def load_weights(self, weights):
        for name, tensor in weights:
            self.get_parameter(name).data.copy_(tensor)
        return {name for name, _ in weights}


def _bucketed_receiver(monkeypatch, weights, bucket_size):
    """A receiving ``NCCLEngine`` fed, bucket by bucket, what the real sender packed from ``weights``."""
    from arctic_platform.inference.server.weight_sync.engine import NCCLEngine

    class Stream:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(torch.cuda, "Event", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream())
    engines = []
    for is_sender in (True, False):
        engine = NCCLEngine.__new__(NCCLEngine)
        engine.is_sender, engine.device, engine.bucket_size = is_sender, torch.device("cpu"), bucket_size
        engine._port, engine._nccl_stream = 0, Stream()
        engine._data_bufs = [torch.zeros(bucket_size, dtype=torch.uint8) for _ in range(2)]
        engines.append(engine)
    sender, receiver = engines
    buckets = []
    sender._flush_bucket_send = lambda idx, meta, *, is_last, prev_idx: buckets.append(
        (dict(tensors=[dict(entry) for entry in meta], is_last=is_last), sender._data_bufs[idx].clone())
    )
    sender.send_weights(weights)
    metas = {}

    def recv_pair(idx, stream):
        metas[idx], data = buckets.pop(0)
        receiver._data_bufs[idx].copy_(data)

    receiver._recv_pair = recv_pair
    receiver._parse_meta = metas.__getitem__
    return receiver


def _moe_weights(experts, inter, hidden, *, gated):
    generator = torch.Generator().manual_seed(0)
    shapes = {
        "embed": (12, hidden),
        "model.layers.0.mlp.experts.w13_weight": (experts, (2 if gated else 1) * inter, hidden),
        "model.layers.0.mlp.experts.w2_weight": (experts, hidden, inter),
    }
    return [(name, torch.randn(shape, generator=generator).to(torch.bfloat16)) for name, shape in shapes.items()]


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("rank", [0, 1])
# bf16 [4, 8, 6] w13 is 4 rows of 96 B and [4, 6, 4] w2 4 rows of 48 B: chunks end on rows (96), mid-row (100),
# mid-element (101), several chunks per row (7), or the bucket holds every tensor whole (1024).
@pytest.mark.parametrize("bucket_size", [96, 100, 101, 7, 1024])
def test_load_batched_places_fused_experts_received_in_row_blocks_exactly(monkeypatch, bucket_size, rank, gated):
    experts, inter, hidden, tp = 4, 4, 6, 2
    weights = _moe_weights(experts, inter, hidden, gated=gated)
    model = _MoEModel(experts, inter, hidden, tp=tp, rank=rank, gated=gated)

    loaded, recv_l2_sq, applied_l2_sq, mappings, skipped = WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")), model, _bucketed_receiver(monkeypatch, weights, bucket_size)
    )

    embed, w13, w2 = (tensor for _, tensor in weights)
    halves = w13.chunk(2, dim=1) if gated else (w13,)
    expected_w13 = torch.cat([half.chunk(tp, dim=1)[rank] for half in halves], dim=1)
    layer = model.model.layers[0].mlp.experts
    assert torch.equal(model.embed, embed)
    assert torch.equal(layer.w13_weight, expected_w13)
    assert torch.equal(layer.w2_weight, w2.chunk(tp, dim=2)[rank])
    assert loaded == 3 and skipped == []
    assert sorted(mappings) == sorted(name for name, _ in weights)
    whole = sum(_tensor_l2_sq(tensor) for _, tensor in weights).item()
    assert recv_l2_sq == pytest.approx(whole, rel=1e-12) and applied_l2_sq == pytest.approx(whole, rel=1e-12)


@pytest.mark.parametrize("bucket_size", [6 << 20, (12 << 20) + 1])
def test_load_batched_never_holds_a_whole_fused_moe_tensor(monkeypatch, bucket_size):
    """Measure live CPU tensor storage allocated during loading, including misaligned blocks of full rows."""
    import weakref

    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    class PeakAllocatedBytes(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.live = self.peak = 0
            self.tracked: set[int] = set()

        def _release(self, key, nbytes):
            self.tracked.discard(key)
            self.live -= nbytes

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            inputs = {id(t.untyped_storage()) for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
            for tensor in tree_leaves(out):
                if isinstance(tensor, torch.Tensor) and id(tensor.untyped_storage()) not in inputs | self.tracked:
                    storage = tensor.untyped_storage()
                    self.tracked.add(id(storage))
                    self.live += storage.nbytes()
                    self.peak = max(self.peak, self.live)
                    weakref.finalize(storage, self._release, id(storage), storage.nbytes())
            return out

    experts, inter, hidden = 16, 512, 2048
    weights = _moe_weights(experts, inter, hidden, gated=True)
    model = _MoEModel(experts, inter, hidden, tp=8, rank=3, gated=True)
    receiver = _bucketed_receiver(monkeypatch, weights, bucket_size)
    w13 = weights[1][1]

    with PeakAllocatedBytes() as allocated:
        WeightSyncExtension._load_batched(SimpleNamespace(device=torch.device("cpu")), model, receiver)

    row, checksum = w13[0].nbytes, 2 * 8 * (1 << 20)  # one buffered expert row; a float64 copy and square
    assert w13.nbytes == 16 * row == 64 << 20
    assert allocated.peak - row - checksum < 1024  # and a few scalars


def test_shadow_verifier_receives_fused_experts_whole(monkeypatch):
    from arctic_platform.debug import weight_sync as evidence

    monkeypatch.setenv(evidence.VERIFY_ENV, "1")
    weights = _moe_weights(4, 4, 6, gated=True)
    model = _MoEModel(4, 4, 6, tp=2, rank=0, gated=True)
    receiver = _bucketed_receiver(monkeypatch, weights, 101)
    worker = SimpleNamespace(device=torch.device("cpu"))
    with evidence.maybe_observe_broadcast_load(worker, model, receiver) as verifier:
        WeightSyncExtension._load_batched(worker, model, receiver)
    assert verifier.finish()["received"] == {
        name: {**evidence.tensor_manifest(value), "destinations": [name]} for name, value in weights
    }


def test_direct_load_reshapes_a_tensor_that_differs_only_by_size_one_dims():
    import torch

    from arctic_platform.inference.server.weight_sync.receiver import _as_view_shape

    view = torch.empty(1, 1, 4, 1)
    a_log = torch.arange(4.0)
    assert torch.equal(_as_view_shape(a_log, view), a_log.view(1, 1, 4, 1))
    other = torch.arange(8.0).reshape(2, 4)
    assert _as_view_shape(other, torch.empty(4, 2)) is other  # a different layout is left to fail loudly
