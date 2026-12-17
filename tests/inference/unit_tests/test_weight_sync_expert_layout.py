# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arctic_platform.inference.server.weight_sync import receiver
from arctic_platform.inference.server.weight_sync.receiver import WeightSyncExtension
from arctic_platform.inference.server.weight_sync.receiver import _RELAID_OUT_EXPERT_BACKENDS
from arctic_platform.inference.server.weight_sync.receiver import _convert_experts_to_kernel_layout

CHECKPOINT_LAYOUT_BACKENDS = ("TRITON", "BATCHED_TRITON")


class _ReversingMoEMethod:
    """Stands in for vLLM's unquantized MoE method: converting reverses each expert's rows in place."""

    def __init__(self, backend: str, events: list | None = None) -> None:
        self.unquantized_backend = SimpleNamespace(name=backend)
        self.events = events

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if self.events is not None:
            self.events.append("converted")
        layer.w13_weight.data.copy_(layer.w13_weight.data.flip(1))


def _cold_started_model(backend: str, events: list | None = None) -> nn.Module:
    model = nn.Module()
    model.experts = nn.Module()
    model.experts.w13_weight = nn.Parameter(torch.arange(24.0).reshape(2, 4, 3), requires_grad=False)
    model.experts.quant_method = _ReversingMoEMethod(backend, events)
    model.experts.quant_method.process_weights_after_loading(model.experts)
    if events is not None:
        events.clear()
    return model


def _sync(model: nn.Module) -> torch.Tensor:
    """Write new checkpoint-layout experts the way the weight loaders do."""
    synced = -torch.arange(24.0).reshape(2, 4, 3)
    model.experts.w13_weight.data.copy_(synced)
    return synced


@pytest.mark.parametrize("backend", sorted(_RELAID_OUT_EXPERT_BACKENDS))
def test_synced_experts_are_converted_to_their_kernel_layout_in_place(backend):
    model = _cold_started_model(backend)
    address = model.experts.w13_weight.data_ptr()

    synced = _sync(model)
    converted = _convert_experts_to_kernel_layout(model)

    assert converted == 1
    torch.testing.assert_close(model.experts.w13_weight, synced.flip(1), rtol=0, atol=0)
    assert model.experts.w13_weight.data_ptr() == address


@pytest.mark.parametrize("backend", CHECKPOINT_LAYOUT_BACKENDS)
def test_experts_whose_kernel_reads_the_checkpoint_layout_stay_as_synced(backend):
    model = _cold_started_model(backend)

    synced = _sync(model)
    converted = _convert_experts_to_kernel_layout(model)

    assert converted == 0
    torch.testing.assert_close(model.experts.w13_weight, synced, rtol=0, atol=0)


def test_broadcast_converts_experts_after_the_verifier_reads_what_the_loaders_wrote(monkeypatch):
    parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 1
    parallel_state.get_world_group = lambda: SimpleNamespace(rank=0)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    for counter in ("memory_allocated", "memory_reserved"):
        monkeypatch.setattr(torch.cuda, counter, lambda device: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 0))

    events = []
    model = _cold_started_model("FLASHINFER_TRTLLM", events)
    synced = {}

    def load_batched(model, engine):
        synced["experts"] = _sync(model)
        l2_sq = float(synced["experts"].square().sum())
        return 1, l2_sq, l2_sq, {"experts.w13_weight": ["experts.w13_weight"]}, []

    def verify(result, verifier, *, rank):
        events.append("verified")
        torch.testing.assert_close(model.experts.w13_weight, synced["experts"], rtol=0, atol=0)
        return result

    monkeypatch.setattr(receiver, "maybe_broadcast_receiver_result", verify)
    extension = SimpleNamespace(
        device=torch.device("cpu"),
        model_runner=SimpleNamespace(model=model),
        model_config=SimpleNamespace(quantization=None),
        _get_or_create_broadcast_engine=lambda *args: object(),
        _load_batched=load_batched,
        _build_result=lambda *args: {"status": "done"},
    )

    result = WeightSyncExtension.sync_weights_broadcast(extension, "127.0.0.1", 1234, 1, 2, weight_format="hf")

    assert events == ["verified", "converted"]
    assert result["moe_layers_converted"] == 1
    torch.testing.assert_close(model.experts.w13_weight, synced["experts"].flip(1), rtol=0, atol=0)


def test_relaid_out_backends_are_vllm_moe_backends():
    oracle = pytest.importorskip("vllm.model_executor.layers.fused_moe.oracle.unquantized")

    assert _RELAID_OUT_EXPERT_BACKENDS <= set(oracle.UnquantizedMoeBackend.__members__)
    assert not set(CHECKPOINT_LAYOUT_BACKENDS) & _RELAID_OUT_EXPERT_BACKENDS
