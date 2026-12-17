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

"""An MXFP8 sampler's fused experts update in place from BF16 (quantized on receive) or from E4M3 + UE8M0 scales."""

import pytest
import torch
from torch import nn

from arctic_platform.common.mxfp8 import MXFP8_BLOCK
from arctic_platform.common.mxfp8 import decode_mxfp8
from arctic_platform.inference.server.weight_sync.utils import _ShardAwareFusedWriter

EXPERTS, INTER, HIDDEN = 4, 32, 64
PREFIX = "model.layers.0.mlp.experts"


class _Experts(nn.Module):
    """The ``RoutedExperts`` surface the writer drives: fused params and a per-expert ``weight_loader`` (TP=1)."""

    def __init__(self, dtype=torch.float8_e4m3fn, scale_dtype=torch.uint8):
        super().__init__()
        shapes = {"w13_weight": (EXPERTS, 2 * INTER, HIDDEN), "w2_weight": (EXPERTS, HIDDEN, INTER)}
        for name, shape in shapes.items():
            self.register_parameter(name, nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False))
            scale = torch.zeros((*shape[:-1], shape[-1] // MXFP8_BLOCK), dtype=scale_dtype)
            self.register_parameter(name + "_scale", nn.Parameter(scale, requires_grad=False))
        self.calls = []

    def _map_global_expert_id_to_local_expert_id(self, expert_id):
        return expert_id

    def weight_loader(self, param, loaded, weight_name, shard_id, expert_id, return_success=False):
        self.calls.append((weight_name, shard_id, expert_id))
        rows = param.data[expert_id]
        if shard_id == "w1":
            rows = rows[: rows.shape[0] // 2]
        elif shard_id == "w3":
            rows = rows[rows.shape[0] // 2 :]
        rows.copy_(loaded)
        return True


class _Model(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].mlp = nn.Module()
        self.model.layers[0].mlp.experts = _Experts(**kwargs)

    @property
    def experts(self):
        return self.model.layers[0].mlp.experts


def _checkpoint(generator):
    """E4M3 experts whose block maxima are 240 or more, as the MXFP8 export writes them."""
    tensors = {}
    for name, shape in (("w13_weight", (EXPERTS, 2 * INTER, HIDDEN)), ("w2_weight", (EXPERTS, HIDDEN, INTER))):
        values = (torch.randn(shape, generator=generator) * 64).clamp(-448, 448)
        blocks = values.unflatten(-1, (-1, MXFP8_BLOCK))
        blocks[..., 0] = 240 + 208 * torch.rand(blocks.shape[:-1], generator=generator)
        tensors[name] = blocks.flatten(-2).to(torch.float8_e4m3fn)
        scale_shape = (*shape[:-1], shape[-1] // MXFP8_BLOCK)
        tensors[name + "_scale"] = torch.randint(118, 134, scale_shape, dtype=torch.uint8, generator=generator)
    return tensors


def _assert_holds(experts, tensors):
    for name, value in tensors.items():
        param = getattr(experts, name)
        assert param.dtype == value.dtype, name
        assert torch.equal(param.data.view(torch.uint8), value.view(torch.uint8)), name


@pytest.mark.parametrize("first_row", [0, 2], ids=["whole", "expert_block"])
def test_mxfp8_experts_load_as_sent(first_row):
    tensors = _checkpoint(torch.Generator().manual_seed(1))
    model = _Model()
    writer = _ShardAwareFusedWriter(model, "cpu")
    for name, value in tensors.items():
        assert writer.family(f"{PREFIX}.{name}") == ("moe_w13" if "w13" in name else "moe_w2")
        assert writer.loads_row_blocks(f"{PREFIX}.{name}")
        for start in sorted({0, first_row}):
            stop = first_row if start == 0 and first_row else EXPERTS
            assert writer.feed(f"{PREFIX}.{name}", value[start:stop], first_row=start)
    _assert_holds(model.experts, tensors)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bf16_experts_are_quantized_on_receive(dtype):
    tensors = _checkpoint(torch.Generator().manual_seed(2))
    model = _Model()
    writer = _ShardAwareFusedWriter(model, "cpu")
    for name in ("w13_weight", "w2_weight"):
        decoded = decode_mxfp8(tensors[name], tensors[name + "_scale"]).to(dtype)
        assert writer.feed(f"{PREFIX}.{name}", decoded)
    _assert_holds(model.experts, tensors)
    weight_names = {name for name, _, _ in model.experts.calls}
    assert weight_names == {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}


@pytest.mark.parametrize(
    "name,tensor,message",
    [
        ("w13_weight", torch.zeros(EXPERTS, 2 * INTER, HIDDEN, dtype=torch.float8_e5m2), "float8_e5m2"),
        ("w2_weight", torch.zeros(EXPERTS, HIDDEN, INTER // 2, dtype=torch.uint8), "uint8"),
        ("w2_weight_scale", torch.zeros(EXPERTS, HIDDEN, 1), "float32"),
    ],
    ids=["e5m2_values", "packed_fp4_values", "float_scales"],
)
def test_unsupported_forms_are_refused_by_name(name, tensor, message):
    writer = _ShardAwareFusedWriter(_Model(), "cpu")
    with pytest.raises(ValueError, match=f"MXFP8 expert .*{name}.*{message}"):
        writer.feed(f"{PREFIX}.{name}", tensor)


@pytest.mark.parametrize(
    "kwargs",
    [{"dtype": torch.bfloat16}, {"scale_dtype": torch.float32}],
    ids=["bf16_experts", "per_channel_fp8_scales"],
)
def test_other_quantizations_keep_their_scales_off_the_mxfp8_path(kwargs):
    """Non-MXFP8 experts are left as before: their ``*_weight_scale`` stays unregistered, weights load unchanged."""
    model = _Model(**kwargs)
    writer = _ShardAwareFusedWriter(model, "cpu")
    assert writer.family(f"{PREFIX}.w13_weight_scale") is None
    weight = torch.ones(EXPERTS, HIDDEN, INTER).to(model.experts.w2_weight.dtype)
    assert writer.feed(f"{PREFIX}.w2_weight", weight)
    assert torch.equal(model.experts.w2_weight.data.float(), weight.float())


def test_quantized_sampler_route_reaches_the_mxfp8_experts():
    """``_load_fp8``'s updater (any quantized sampler) hands both forms to the experts and leaves nothing unplaced."""
    pytest.importorskip("vllm.model_executor.layers.linear")
    from arctic_platform.inference.server.weight_sync.utils import _FP8InplaceUpdater

    tensors = _checkpoint(torch.Generator().manual_seed(3))
    model = _Model()
    updater = _FP8InplaceUpdater(model, torch.bfloat16, "cpu")
    updater.feed(f"{PREFIX}.w13_weight", decode_mxfp8(tensors["w13_weight"], tensors["w13_weight_scale"]).bfloat16())
    updater.feed(f"{PREFIX}.w2_weight", tensors["w2_weight"])
    updater.feed(f"{PREFIX}.w2_weight_scale", tensors["w2_weight_scale"])
    assert list(updater.unplaced) == [] and updater.pending == 0
    _assert_holds(model.experts, tensors)


# -- hf-named sync (``_load_batched``) on an MXFP8 sampler whose experts the fused writer does not drive -----------

HF_PREFIX = "model.layers.0.mlp.experts"
CKPT_PREFIX = "model.llm.layers.0.mlp.experts"


def _as_halves(tensors):
    """The checkpoint's experts with w13 (values and scales) as [gate | up] halves instead of interleaved rows."""
    return {
        name: torch.cat((value[:, 0::2], value[:, 1::2]), dim=1) if name.startswith("w13") else value
        for name, value in tensors.items()
    }


def _moved(tensors, generator):
    """The checkpoint after a small training step, in MXFP8 form (what a sync of trained weights sends)."""
    from arctic_platform.common.mxfp8 import encode_mxfp8

    moved = {}
    for name in ("w13_weight", "w2_weight"):
        weight = decode_mxfp8(tensors[name], tensors[name + "_scale"])
        weight = weight * (1 + 0.02 * torch.randn(weight.shape, generator=generator))
        moved[name], moved[name + "_scale"] = encode_mxfp8(weight.bfloat16())
    return moved


class _PlainExperts(nn.Module):
    """MXFP8 experts as a plain module: no ``RoutedExperts`` API, so ``_ShardAwareFusedWriter`` skips them."""

    def __init__(self, dtype=torch.float8_e4m3fn, held=None):
        super().__init__()
        for name, value in (held or _checkpoint(torch.Generator().manual_seed(0))).items():
            if held is None:
                value = torch.zeros_like(value, dtype=None if name.endswith("_scale") else dtype)
            self.register_parameter(name, nn.Parameter(value.clone(), requires_grad=False))


class _Sampler(nn.Module):
    """An MXFP8 sampler whose ``load_weights`` takes the checkpoint's names only (``checkpoint_loader``) or none.

    ``halves``: it keeps w13 as [gate | up] halves, and its checkpoint loader de-interleaves. ``hf_values_loader``:
    its loader also takes an expert under the hf name, placing the values only (never the scales)."""

    def __init__(
        self, checkpoint_loader=True, dtype=torch.float8_e4m3fn, path=HF_PREFIX, held=None, halves=False,
        hf_values_loader=False,
    ):
        super().__init__()
        self.checkpoint_loader = checkpoint_loader
        self.halves = halves
        self.hf_values_loader = hf_values_loader
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].mlp = nn.Module()
        self.model.layers[0].mlp.experts = _PlainExperts(dtype, held)
        if path != HF_PREFIX:
            self.model.layers[0].mlp.experts = nn.Module()
            self.model.layers[0].mlp.other = _PlainExperts(dtype)
        self.offered = []

    @property
    def experts(self):
        return self.model.layers[0].mlp.experts

    def load_weights(self, weights):
        loaded = set()
        for name, tensor in weights:
            self.offered.append((name, tensor.dtype))
            leaf = name.rsplit(".", 1)[1]
            if self.checkpoint_loader and name.startswith(CKPT_PREFIX + "."):
                if self.halves and leaf.startswith("w13"):
                    tensor = torch.cat((tensor[:, 0::2], tensor[:, 1::2]), dim=1)
                getattr(self.experts, leaf).data.copy_(tensor)
                loaded.add(f"{HF_PREFIX}.{leaf}")
            elif self.hf_values_loader and name.startswith(HF_PREFIX + ".") and not leaf.endswith("_scale"):
                getattr(self.experts, leaf).data.copy_(tensor.to(torch.float8_e4m3fn))
                loaded.add(name)
        return loaded


def _hf_form(tensors):
    names = ("w13_weight", "w2_weight")
    return {name: decode_mxfp8(tensors[name], tensors[name + "_scale"]).bfloat16() for name in names}


def _sent(tensors, form):
    if form == "hf":
        return {f"{HF_PREFIX}.{n}": t for n, t in _hf_form(tensors).items()}
    return {f"{CKPT_PREFIX}.{n}": t for n, t in tensors.items()}


@pytest.mark.parametrize("halves", [False, True], ids=["interleaved_sampler", "halves_sampler"])
@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_mxfp8_sampler_loader_places_both_forms_exactly(form, halves):
    """The checkpoint (interleaved w13) through the sampler's own loader lands byte exact in the sampler's layout."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    tensors = _checkpoint(torch.Generator().manual_seed(4))
    model = _Sampler(halves=halves)
    fallback = _MXFP8ExpertFallback(model)
    assert fallback.active
    for name, tensor in _sent(tensors, form).items():
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, _as_halves(tensors) if halves else tensors)
    if form == "hf":
        assert {name for name, _ in model.offered} == {f"{CKPT_PREFIX}.{n}" for n in tensors}


@pytest.mark.parametrize("halves", [False, True], ids=["interleaved_sampler", "halves_sampler"])
@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_mxfp8_in_place_copy_keeps_the_samplers_w13_layout(form, halves):
    """No loader takes the experts: the copy lays the interleaved w13 out as the served parameter does."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _checkpoint(torch.Generator().manual_seed(4))
    model = _Sampler(checkpoint_loader=False, held=_as_halves(served) if halves else served)
    trained = _moved(served, torch.Generator().manual_seed(5))
    fallback = _MXFP8ExpertFallback(model)
    for name, tensor in _sent(trained, form).items():
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, _as_halves(trained) if halves else trained)


def test_mxfp8_in_place_copy_refuses_a_w13_whose_layout_it_cannot_tell():
    """A zeroed (unserved) sampler parameter says nothing about its gate/up layout: refuse rather than guess."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    tensors = _checkpoint(torch.Generator().manual_seed(4))
    fallback = _MXFP8ExpertFallback(_Sampler(checkpoint_loader=False))
    with pytest.raises(ValueError, match="mxfp8"):
        fallback.load(f"{CKPT_PREFIX}.w13_weight", tensors["w13_weight"])
    assert fallback.load(f"{CKPT_PREFIX}.w2_weight", tensors["w2_weight"])


def test_a_loader_that_places_bf16_values_without_scales_is_not_a_load():
    """The sampler's loader takes a BF16 expert under its hf name but never its scales: the fallback does not count
    that, and the served experts end up byte exact, scales included."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _checkpoint(torch.Generator().manual_seed(4))
    trained = _moved(served, torch.Generator().manual_seed(6))
    model = _Sampler(checkpoint_loader=False, held=served, hf_values_loader=True)
    fallback = _MXFP8ExpertFallback(model)
    for name, tensor in _sent(trained, "hf").items():
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, trained)


def test_mxfp8_sampler_refuses_an_unplaceable_expert_naming_mxfp8():
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    tensors = _checkpoint(torch.Generator().manual_seed(5))
    fallback = _MXFP8ExpertFallback(_Sampler(checkpoint_loader=False, path="elsewhere"))
    with pytest.raises(ValueError, match="mxfp8"):
        fallback.load(f"{HF_PREFIX}.w13_weight", _hf_form(tensors)["w13_weight"])
    assert fallback.load(f"{HF_PREFIX}.w13_weight", _hf_form(tensors)["w13_weight"], refuse=False) == []
    with pytest.raises(ValueError, match="mxfp8"):
        fallback.load(f"{HF_PREFIX}.w2_weight", tensors["w2_weight"].view(torch.uint8))
    with pytest.raises(ValueError, match="mxfp8"):
        fallback.load(f"{CKPT_PREFIX}.w2_weight_scale", tensors["w2_weight_scale"].float())


def test_fallback_is_inactive_off_mxfp8():
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    model = _Sampler(checkpoint_loader=False, dtype=torch.bfloat16)
    fallback = _MXFP8ExpertFallback(model)
    assert not fallback.active
    assert fallback.load(f"{HF_PREFIX}.w13_weight", torch.ones(EXPERTS, 2 * INTER, HIDDEN)) == []
    assert model.offered == []


class _Engine:
    def __init__(self, items):
        self._items = items

    def receive_weights(self, in_row_blocks=None):
        yield from self._items


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_load_batched_on_an_mxfp8_sampler_loads_both_forms(form):
    """The hf-named batched receive places every expert tensor of either form; none is dropped."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tensors = _checkpoint(torch.Generator().manual_seed(6))
    model = _Sampler()
    sent = list(_sent(tensors, form).items())
    loaded, _, _, mappings, skipped = receiver.WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")), model, _Engine(sent)
    )
    assert loaded == len(sent) and skipped == [] and set(mappings) == {name for name, _ in sent}
    _assert_holds(model.experts, tensors)


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_load_batched_hands_interleaved_w13_to_the_expert_loader_as_gate_and_up(form):
    """A ``RoutedExperts`` sampler keeps w13 as [gate | up]: the checkpoint's interleaved rows land de-interleaved,
    byte exact with their scales, never split down the middle."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tensors = _checkpoint(torch.Generator().manual_seed(7))
    model = _Model()
    sent = list(_sent(tensors, form).items())
    loaded, _, _, mappings, skipped = receiver.WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")), model, _Engine(sent)
    )
    assert loaded == len(sent) and skipped == [] and set(mappings) == {name for name, _ in sent}
    _assert_holds(model.experts, _as_halves(tensors))
