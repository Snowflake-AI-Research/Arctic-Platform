from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import StageMissingLayer, WeightsMapper

from arctic_platform.inference.server.weight_sync.receiver import WeightSyncExtension


class Model(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"model.visual.": "visual."})

    def __init__(self, visual):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.visual = visual

    def load_weights(self, weights):
        name, value = next(iter(weights))
        if name == "weight":
            self.weight.data.copy_(value)
            return {"weight"}
        return set()


class Engine:
    def __init__(self, items):
        self.items = items

    def receive_weights(self, row_blocks=None):
        yield from self.items


def load(model, extra):
    receiver = SimpleNamespace(device=torch.device("cpu"))
    engine = Engine([("weight", torch.tensor([2.0])), (extra, torch.tensor([3.0]))])
    return WeightSyncExtension._load_batched(receiver, model, engine)


def test_hf_sync_accepts_only_sources_mapped_to_an_absent_vision_tower():
    model = Model(StageMissingLayer("vision_tower"))
    result = load(model, "model.visual.patch_embed.proj.weight")
    assert result == (2, 13.0, 4.0, {"weight": ["weight"]}, ["model.visual.patch_embed.proj.weight"])
    torch.testing.assert_close(model.weight, torch.tensor([2.0]))


@pytest.mark.parametrize(
    ("visual", "name"),
    [
        (StageMissingLayer("vision_tower"), "model.language_model.missing.weight"),
        (StageMissingLayer("language_model"), "model.visual.patch_embed.proj.weight"),
        (nn.Identity(), "model.visual.patch_embed.proj.weight"),
    ],
)
def test_hf_sync_rejects_other_missing_destinations(visual, name):
    with pytest.raises(AssertionError, match="dropped on the floor"):
        load(Model(visual), name)
