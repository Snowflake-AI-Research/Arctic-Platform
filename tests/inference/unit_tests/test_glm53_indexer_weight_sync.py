# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arctic_platform.inference.server.weight_sync.receiver import WeightSyncExtension
from arctic_platform.inference.server.weight_sync.receiver import _refresh_cached_weight_copies


class _Engine:
    def __init__(self, name, tensor):
        self.name, self.tensor = name, tensor

    def receive_weights(self, *args):
        yield self.name, self.tensor


def _model():
    from vllm.model_executor.models.utils import AutoWeightsLoader
    from vllm.models.glm5next.common.attention import Glm5NextIndexerWkWeightsLinear, Indexer
    from vllm.models.glm5next.common.model import Glm5NextForConditionalGeneration, Glm5NextModel

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module() for _ in range(4)])
            self.config = SimpleNamespace(n_routed_experts=None, mla_use_nope=False, qk_rope_head_dim=0,
                                          layer_types=["full_attention"] * 4)
            self.use_mega_moe = False

        load_weights = Glm5NextModel.load_weights

    class Model(nn.Module):
        hf_to_vllm_mapper = Glm5NextForConditionalGeneration.hf_to_vllm_mapper

        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = Inner()

        def load_weights(self, weights):
            return AutoWeightsLoader(self).load_weights(weights, mapper=self.hf_to_vllm_mapper)

    model = Model()
    layer = model.language_model.model.layers[3]
    layer.self_attn = nn.Module()
    indexer = layer.self_attn.indexer = Indexer.__new__(Indexer)
    nn.Module.__init__(indexer)
    indexer.head_dim = 4
    indexer.wk = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    indexer.weights_proj = nn.Linear(8, 2, bias=False, dtype=torch.bfloat16)
    indexer.wk.quant_method = None
    indexer.weights_proj.quant_method = None
    fused = indexer.wk_weights_proj = Glm5NextIndexerWkWeightsLinear.__new__(Glm5NextIndexerWkWeightsLinear)
    nn.Module.__init__(fused)
    fused.output_sizes = [4, 2]
    fused.tp_size = 1
    fused.weight = torch.zeros(6, 8, dtype=torch.bfloat16)
    indexer.wk.weight.data = fused.weight[:4]
    indexer.weights_proj.weight.data = fused.weight[4:]
    indexer.refresh_derived_weights = indexer.process_weights_after_loading
    fused.process_weights_after_loading()
    return model, indexer


@pytest.mark.parametrize("method", ["_load_batched", "_load_direct"])
@pytest.mark.parametrize("prefix", ["model.language_model", "model", "language_model.model"])
def test_glm53_fused_indexer_sync_loads_both_parameters_and_refreshes(method, prefix):
    model, indexer = _model()
    name = f"{prefix}.layers.3.self_attn.indexer.wk_weights_proj.weight"
    tensor = torch.arange(48, dtype=torch.bfloat16).reshape(6, 8)
    receiver = WeightSyncExtension()
    receiver.device = torch.device("cpu")
    gate_address = indexer.wk_weights_proj._gate_weight_fp32.data_ptr()

    loaded, _, _, mapping, skipped = getattr(receiver, method)(model, _Engine(name, tensor))
    refreshed = _refresh_cached_weight_copies(model)

    destination = "language_model.model.layers.3.self_attn.indexer"
    assert loaded == 1 and not skipped
    assert mapping[name] == [f"{destination}.weights_proj.weight", f"{destination}.wk.weight"]
    torch.testing.assert_close(indexer.wk.weight, tensor[:4], rtol=0, atol=0)
    torch.testing.assert_close(indexer.weights_proj.weight, tensor[4:], rtol=0, atol=0)
    torch.testing.assert_close(indexer.wk_weights_proj.weight, tensor, rtol=0, atol=0)
    torch.testing.assert_close(indexer.wk_weights_proj._gate_weight_fp32, tensor[4:].T.float(), rtol=0, atol=0)
    assert indexer.wk_weights_proj._gate_weight_fp32.data_ptr() == gate_address
    assert refreshed == 1


@pytest.mark.parametrize("method", ["_load_batched", "_load_direct"])
def test_glm53_fused_indexer_sync_rejects_bad_shape_before_writing(method):
    model, indexer = _model()
    name = "model.language_model.layers.3.self_attn.indexer.wk_weights_proj.weight"
    before = indexer.wk_weights_proj.weight.clone()
    receiver = WeightSyncExtension()
    receiver.device = torch.device("cpu")

    with pytest.raises(ValueError, match="expected fused indexer shape"):
        getattr(receiver, method)(model, _Engine(name, torch.zeros(5, 8)))
    torch.testing.assert_close(indexer.wk_weights_proj.weight, before, rtol=0, atol=0)


def test_glm53_fused_indexer_sync_rejects_missing_destination(monkeypatch):
    model, _ = _model()
    name = "model.language_model.layers.3.self_attn.indexer.wk_weights_proj.weight"
    receiver = WeightSyncExtension()
    receiver.device = torch.device("cpu")
    destination = "language_model.model.layers.3.self_attn.indexer.wk.weight"
    monkeypatch.setattr(model, "load_weights", lambda _: {destination})

    with pytest.raises(RuntimeError, match="indexer loader omitted destinations"):
        receiver._load_batched(model, _Engine(name, torch.zeros(6, 8)))
