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
from arctic_platform.testing_utils import require_torch_gpu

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
    """``_load_fp8``'s updater (any quantized sampler) hands both forms to the experts and leaves nothing unplaced; the
    checkpoint's interleaved w13 lands as the ``RoutedExperts`` sampler's [gate | up]."""
    pytest.importorskip("vllm.model_executor.layers.linear")
    from arctic_platform.inference.server.weight_sync.utils import _FP8InplaceUpdater

    tensors = _checkpoint(torch.Generator().manual_seed(3))
    model = _Model()
    updater = _FP8InplaceUpdater(model, torch.bfloat16, "cpu", w13_interleaved=True)
    updater.feed(f"{PREFIX}.w13_weight", decode_mxfp8(tensors["w13_weight"], tensors["w13_weight_scale"]).bfloat16())
    updater.feed(f"{PREFIX}.w2_weight", tensors["w2_weight"])
    updater.feed(f"{PREFIX}.w2_weight_scale", tensors["w2_weight_scale"])
    assert list(updater.unplaced) == [] and updater.pending == 0
    _assert_holds(model.experts, _as_halves(tensors))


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
                getattr(self.experts, leaf).data[: tensor.shape[0]].copy_(tensor.to(torch.float8_e4m3fn))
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
    fallback = _MXFP8ExpertFallback(model, w13_interleaved=True)
    assert fallback.active
    for name, tensor in _sent(tensors, form).items():
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, _as_halves(tensors) if halves else tensors)
    if form == "hf":
        assert {name for name, _ in model.offered} == {f"{CKPT_PREFIX}.{n}" for n in tensors}


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
@pytest.mark.parametrize("served", ["served", "zeroed"])
def test_mxfp8_in_place_copy_lays_a_marked_w13_out_as_gate_and_up(form, served):
    """No loader takes the experts: an interleaved w13 (as its sender says) is copied as vLLM's [gate | up], whatever
    the parameter held before; the copy never reads the served values."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    checkpoint = _checkpoint(torch.Generator().manual_seed(4))
    model = _Sampler(checkpoint_loader=False, held=_as_halves(checkpoint) if served == "served" else None)
    trained = _moved(checkpoint, torch.Generator().manual_seed(5))
    fallback = _MXFP8ExpertFallback(model, w13_interleaved=True)
    for name, tensor in _sent(trained, form).items():
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, _as_halves(trained))


@pytest.mark.parametrize("prefix", [HF_PREFIX, CKPT_PREFIX], ids=["hf_name", "checkpoint_name"])
@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_mxfp8_in_place_copy_takes_a_w13_the_sender_says_is_gate_and_up_as_sent(prefix, form):
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _as_halves(_checkpoint(torch.Generator().manual_seed(4)))
    trained = _moved(served, torch.Generator().manual_seed(7))
    model = _Sampler(checkpoint_loader=False, held=served)
    fallback = _MXFP8ExpertFallback(model, w13_halves=True)
    for name, tensor in _wire(trained, form, prefix):
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, trained)


@pytest.mark.parametrize("halves", [False, True], ids=["interleaved_served", "halves_served"])
def test_mxfp8_in_place_copy_refuses_a_w13_whose_sender_names_no_layout(halves):
    """An hf-named w13 with no ``w13_layout`` and no loader is refused naming ``w13_layout``, whatever the served
    values look like; its w2 still loads."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _checkpoint(torch.Generator().manual_seed(16))
    served = _as_halves(served) if halves else served
    trained = _moved(served, torch.Generator().manual_seed(17))
    model = _Sampler(checkpoint_loader=False, held=served)
    fallback = _MXFP8ExpertFallback(model)
    sent = _sent(trained, "hf")
    with pytest.raises(ValueError, match="w13_layout"):
        fallback.load(f"{HF_PREFIX}.w13_weight", sent[f"{HF_PREFIX}.w13_weight"])
    assert fallback.load(f"{HF_PREFIX}.w2_weight", sent[f"{HF_PREFIX}.w2_weight"])
    _assert_holds(model.experts, {"w13_weight": served["w13_weight"], "w13_weight_scale": served["w13_weight_scale"]})


def test_a_loader_that_places_bf16_values_without_scales_is_not_a_load():
    """The sampler's loader takes a BF16 expert under its hf name but never its scales: the fallback does not count
    that, puts back what it wrote, and the in-place copy lands the experts byte exact as [gate | up], scales included."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _checkpoint(torch.Generator().manual_seed(4))
    trained = _moved(served, torch.Generator().manual_seed(6))
    layout = _as_halves
    model = _Sampler(checkpoint_loader=False, held=layout(served), hf_values_loader=True)
    fallback = _MXFP8ExpertFallback(model, w13_interleaved=True)
    for name, tensor in _sent(trained, "hf").items():
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, layout(trained))


def test_mxfp8_sampler_refuses_an_unplaceable_expert_naming_mxfp8():
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    tensors = _checkpoint(torch.Generator().manual_seed(5))
    fallback = _MXFP8ExpertFallback(_Sampler(checkpoint_loader=False, path="elsewhere"), w13_interleaved=True)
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
    fallback = _MXFP8ExpertFallback(model, w13_interleaved=True)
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
        SimpleNamespace(device=torch.device("cpu")), model, _Engine(sent), w13_interleaved=True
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
        SimpleNamespace(device=torch.device("cpu")), model, _Engine(sent), w13_interleaved=True
    )
    assert loaded == len(sent) and skipped == [] and set(mappings) == {name for name, _ in sent}
    _assert_holds(model.experts, _as_halves(tensors))


# -- quantized-sampler receive (``_load_fp8``, P2P ``sync_weights``), mixed samplers, partial loads, row blocks ------


def _fp8_receiver(model):
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    extension = object.__new__(receiver.WeightSyncExtension)
    extension.device = torch.device("cpu")
    extension.model_config = SimpleNamespace(dtype=torch.bfloat16, hf_config=None, quantization="mxfp8")
    extension.model_runner = SimpleNamespace(model=model)
    return extension


def _wire(tensors, form, prefix=HF_PREFIX):
    if form == "hf":
        return [(f"{prefix}.{n}", t) for n, t in _hf_form(tensors).items()]
    return [(f"{prefix}.{n}", t) for n, t in tensors.items()]


@pytest.mark.parametrize("path", ["batched", "fp8"])
def test_mxfp8_sync_refuses_an_unhandled_kernel_layout(path):
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tensors = _checkpoint(torch.Generator().manual_seed(8))
    model = _Model()
    model.experts.quant_method = SimpleNamespace(fp8_backend=SimpleNamespace(name="FLASHINFER_CUTLASS"))
    layouts = receiver._ExpertKernelLayouts(model, "cpu", deferred=True)
    worker = _fp8_receiver(model)

    with pytest.raises(RuntimeError, match="backend re-lays them out"):
        getattr(worker, f"_load_{path}")(
            model, _Engine(_wire(tensors, "mxfp8")), layouts, w13_interleaved=True
        )


@pytest.mark.parametrize("prefix", [HF_PREFIX, CKPT_PREFIX], ids=["vllm_names", "checkpoint_names"])
@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_load_fp8_lays_interleaved_w13_out_as_the_samplers_gate_and_up(form, prefix):
    """``_load_fp8`` (every quantized sampler's P2P / non-hf broadcast route) places the checkpoint's interleaved w13
    on a [gate | up] ``RoutedExperts`` sampler de-interleaved, values and scales byte exact, never cut in halves."""
    pytest.importorskip("vllm.model_executor.layers.linear")
    tensors = _checkpoint(torch.Generator().manual_seed(8))
    model = _Model()
    sent = _wire(tensors, form, prefix)
    loaded, _ = _fp8_receiver(model)._load_fp8(model, _Engine(sent), w13_interleaved=True)
    assert loaded == len(sent)
    _assert_holds(model.experts, _as_halves(tensors))


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_p2p_sync_weights_on_an_mxfp8_sampler_loads_interleaved_w13_exactly(form, monkeypatch):
    """The P2P ``sync_weights`` entry sends a quantized sampler to ``_load_fp8``; the experts land byte exact."""
    pytest.importorskip("vllm.model_executor.layers.linear")
    tensors = _checkpoint(torch.Generator().manual_seed(9))
    model = _Model()
    extension = _fp8_receiver(model)
    sent = _wire(tensors, form)
    monkeypatch.setattr(extension, "_get_or_create_engine", lambda *args, **kwargs: _Engine(sent), raising=False)
    import vllm.distributed.parallel_state as parallel_state

    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    monkeypatch.setattr(receiver, "_memory_before", lambda device: {})
    monkeypatch.setattr(
        extension, "_build_result", lambda start, mem, path, loaded: {"update_path": path, "params_loaded": loaded},
        raising=False,
    )
    result = extension.sync_weights("127.0.0.1", 0, 1, 2, w13_layout="interleaved")
    assert result["update_path"] == "fp8" and result["params_loaded"] == len(sent)
    _assert_holds(model.experts, _as_halves(tensors))


class _MixedModel(nn.Module):
    """A sampler with one MXFP8 MoE layer (0) and one MoE layer it keeps in bf16 (1)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer, kwargs in zip(self.model.layers, ({}, {"dtype": torch.bfloat16, "scale_dtype": torch.float32})):
            layer.mlp = nn.Module()
            layer.mlp.experts = _Experts(**kwargs)
        del self.model.layers[1].mlp.experts.w13_weight_scale, self.model.layers[1].mlp.experts.w2_weight_scale


def _bf16_layer(generator):
    return {
        "w13_weight": torch.randn(EXPERTS, 2 * INTER, HIDDEN, generator=generator).bfloat16(),
        "w2_weight": torch.randn(EXPERTS, HIDDEN, INTER, generator=generator).bfloat16(),
    }


@pytest.mark.parametrize("route", ["load_batched", "load_fp8"])
def test_mixed_sampler_loads_its_bf16_moe_layer_as_the_base_does(route):
    """Whether an expert tensor is MXFP8 is decided by its destination parameter: the bf16 layer of a mixed sampler
    loads through the fused writer as on the base (no mxfp8 error, no E4M3 values), the MXFP8 layer byte exact."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    if route == "load_fp8":
        pytest.importorskip("vllm.model_executor.layers.linear")
    tensors = _checkpoint(torch.Generator().manual_seed(10))
    plain = _bf16_layer(torch.Generator().manual_seed(11))
    model = _MixedModel()
    sent = _wire(tensors, "mxfp8") + [(f"model.layers.1.mlp.experts.{n}", t) for n, t in plain.items()]
    if route == "load_batched":
        receiver.WeightSyncExtension._load_batched(
            SimpleNamespace(device=torch.device("cpu")), model, _Engine(sent), w13_interleaved=True
        )
    else:
        _fp8_receiver(model)._load_fp8(model, _Engine(sent), w13_interleaved=True)
    _assert_holds(model.model.layers[0].mlp.experts, _as_halves(tensors))
    _assert_holds(model.model.layers[1].mlp.experts, plain)


class _BlockEngine:
    """Sends each tensor the receiver takes in row blocks as blocks of whole experts, one expert at a time."""

    def __init__(self, items):
        self._items = items
        self.blocks = {}

    def receive_weights(self, in_row_blocks=None):
        for name, tensor in self._items:
            if in_row_blocks is not None and in_row_blocks(name):
                self.blocks[name] = tensor.shape[0]
                yield from ((name, row) for row in tensor.split(1))
            else:
                self.blocks[name] = 1
                yield name, tensor


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_routed_experts_mxfp8_receive_takes_blocks_of_whole_experts(form):
    """On a ``RoutedExperts`` sampler, MXFP8 experts arrive in blocks of whole experts (as the writer route took
    them), so no rank receives a whole fused expert tensor, and still land byte exact."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tensors = _checkpoint(torch.Generator().manual_seed(12))
    model = _Model()
    sent = list(_sent(tensors, form).items())
    engine = _BlockEngine(sent)
    loaded, _, _, mappings, skipped = receiver.WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")), model, engine, w13_interleaved=True
    )
    assert skipped == [] and set(mappings) == {name for name, _ in sent}
    assert all(blocks == EXPERTS for blocks in engine.blocks.values())
    _assert_holds(model.experts, _as_halves(tensors))


def test_partial_rank_refusal_keeps_a_w13s_values_and_scales_together():
    """On a rank holding part of the model (``refuse=False``) a w13 whose sender names no layout leaves both its
    values and its scales as they were: never new values with old scales, or the reverse."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _as_halves(_checkpoint(torch.Generator().manual_seed(4)))
    model = _Sampler(checkpoint_loader=False, held=served)
    held = {name: param.detach().clone() for name, param in model.experts.named_parameters()}
    trained = _as_halves(_moved(_checkpoint(torch.Generator().manual_seed(4)), torch.Generator().manual_seed(13)))
    fallback = _MXFP8ExpertFallback(model)
    assert fallback.load(f"{HF_PREFIX}.w13_weight", trained["w13_weight"], refuse=False) == []
    assert fallback.load(f"{HF_PREFIX}.w13_weight_scale", trained["w13_weight_scale"], refuse=False) == []
    _assert_holds(model.experts, {n: held[n] for n in ("w13_weight", "w13_weight_scale")})


def test_a_loader_that_places_scales_without_values_is_not_a_load():
    """A loader that reports the scales placed but not the values does not count; what it wrote is put back, and the
    in-place copy lands values and scales exact as [gate | up]."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _checkpoint(torch.Generator().manual_seed(4))
    trained = _moved(served, torch.Generator().manual_seed(14))
    layout = _as_halves
    model = _Sampler(checkpoint_loader=False, held=layout(served))

    def scales_only(weights):
        loaded = set()
        for name, tensor in weights:
            if name.endswith("_scale"):
                leaf = name.rsplit(".", 1)[1]
                getattr(model.experts, leaf).data.copy_(tensor)
                loaded.add(f"{HF_PREFIX}.{leaf}")
        return loaded

    model.load_weights = scales_only
    fallback = _MXFP8ExpertFallback(model, w13_interleaved=True)
    for name, tensor in _sent(trained, "hf").items():
        assert any(not dest.endswith("_scale") for dest in fallback.load(name, tensor))
    _assert_holds(model.experts, layout(trained))


class _ClonedParameterBytes:
    """Counts the bytes cloned out of a model's parameter storage while active (an undo snapshot's extra memory)."""

    def __init__(self, model, monkeypatch):
        self.storages = {param.untyped_storage().data_ptr() for param in model.parameters()}
        self.bytes = 0
        clone = torch.Tensor.clone

        def counting(tensor, *args, **kwargs):
            if tensor.untyped_storage().data_ptr() in self.storages:
                self.bytes += tensor.numel() * tensor.element_size()
            return clone(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "clone", counting)


def test_a_bf16_receive_the_in_place_copy_places_snapshots_nothing(monkeypatch):
    """A loader that places values without scales is not a load; the in-place copy rewrites both, so the receive
    clones none of the parameter (no whole-parameter undo copy on the GPU) and still lands byte exact."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _checkpoint(torch.Generator().manual_seed(4))
    trained = _moved(served, torch.Generator().manual_seed(18))
    model = _Sampler(checkpoint_loader=False, held=_as_halves(served), hf_values_loader=True)
    fallback = _MXFP8ExpertFallback(model, w13_interleaved=True)
    cloned = _ClonedParameterBytes(model, monkeypatch)
    for name, tensor in _sent(trained, "hf").items():
        assert fallback.load(name, tensor)
    assert cloned.bytes == 0
    _assert_holds(model.experts, _as_halves(trained))


def test_a_bf16_receive_that_cannot_be_placed_snapshots_only_the_experts_it_carries(monkeypatch):
    """Where no route places the experts (a w13 whose sender names no layout, on a rank holding part of the model),
    the values the loader wrote are put back from a snapshot of only the received experts' rows."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _as_halves(_checkpoint(torch.Generator().manual_seed(4)))
    model = _Sampler(checkpoint_loader=False, held=served, hf_values_loader=True)
    held = {name: param.detach().clone() for name, param in model.experts.named_parameters()}
    w13 = _hf_form(_moved(_checkpoint(torch.Generator().manual_seed(4)), torch.Generator().manual_seed(19)))
    first = w13["w13_weight"][:1]
    fallback = _MXFP8ExpertFallback(model)
    cloned = _ClonedParameterBytes(model, monkeypatch)
    assert fallback.load(f"{HF_PREFIX}.w13_weight", first, refuse=False) == []
    one_expert = held["w13_weight"][:1].nbytes + held["w13_weight_scale"][:1].nbytes
    assert cloned.bytes == one_expert < held["w13_weight"].nbytes
    _assert_holds(model.experts, {n: held[n] for n in ("w13_weight", "w13_weight_scale")})


def test_refused_hf_non_expert_tensors_on_an_mxfp8_sampler_name_mxfp8():
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    model = _Sampler()
    sent = [("model.layers.0.self_attn.q_proj.weight", torch.ones(HIDDEN, HIDDEN, dtype=torch.bfloat16))]
    with pytest.raises(AssertionError, match="mxfp8"):
        receiver.WeightSyncExtension._load_batched(
            SimpleNamespace(device=torch.device("cpu"), model_config=None), model, _Engine(sent)
        )


@pytest.mark.parametrize("halves", [False, True], ids=["interleaved_sampler", "halves_sampler"])
@pytest.mark.parametrize("form", ["hf", "mxfp8"])
def test_load_fp8_on_a_sampler_without_routed_experts_keeps_its_w13_layout(form, halves):
    """``_load_fp8`` on a sampler whose experts the fused writer does not drive: byte exact in either layout."""
    pytest.importorskip("vllm.model_executor.layers.linear")
    tensors = _checkpoint(torch.Generator().manual_seed(15))
    model = _Sampler(halves=halves)
    sent = list(_sent(tensors, form).items())
    loaded, _ = _fp8_receiver(model)._load_fp8(model, _Engine(sent), w13_interleaved=True)
    assert loaded == len(sent)
    _assert_holds(model.experts, _as_halves(tensors) if halves else tensors)


# -- a w13 the sender does not mark interleaved is vLLM's [gate | up] (any MoE model but Inkling 2) ----------------


def _gate_up(generator):
    """A non-Inkling MoE model's experts as vLLM lays them out: w13 (values and scales) [gate | up]."""
    return _as_halves(_checkpoint(generator))


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
@pytest.mark.parametrize("route", ["load_batched", "load_fp8", "p2p_sync_weights", "broadcast_hf"])
def test_gate_up_w13_of_another_moe_model_loads_as_on_the_base(route, form, monkeypatch):
    """Without an interleaved layout from the sender (``model.llm.*`` names, ``w13_layout``), a ``w13_weight`` on an
    MXFP8 ``RoutedExperts`` sampler goes to the fused writer as [gate | up], values and scales byte exact. An hf
    broadcast says nothing about the layout by its format alone."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    if route != "load_batched":
        pytest.importorskip("vllm.model_executor.layers.linear")
    tensors = _gate_up(torch.Generator().manual_seed(15))
    model = _Model()
    sent = _wire(tensors, form)
    if route == "load_batched":
        loaded, _, _, _, skipped = receiver.WeightSyncExtension._load_batched(
            SimpleNamespace(device=torch.device("cpu")), model, _Engine(sent)
        )
        assert skipped == []
    elif route == "load_fp8":
        loaded, _ = _fp8_receiver(model)._load_fp8(model, _Engine(sent))
    elif route == "broadcast_hf":
        import vllm.distributed.parallel_state as parallel_state

        extension = _fp8_receiver(model)
        monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
        monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(rank=0), raising=False)
        monkeypatch.setattr(receiver, "_memory_before", lambda device: {})
        monkeypatch.setattr(receiver, "maybe_admit_broadcast_receiver", lambda *args, **kwargs: None, raising=False)
        monkeypatch.setattr(
            extension, "_get_or_create_broadcast_engine", lambda *args, **kwargs: _Engine(sent), raising=False
        )
        monkeypatch.setattr(
            extension, "_build_result", lambda start, mem, path, loaded: {"update_path": path, "params_loaded": loaded},
            raising=False,
        )
        loaded = extension.sync_weights_broadcast("127.0.0.1", 0, 1, 2, weight_format="hf")["params_loaded"]
    else:
        extension = _fp8_receiver(model)
        monkeypatch.setattr(extension, "_get_or_create_engine", lambda *args, **kwargs: _Engine(sent), raising=False)
        import vllm.distributed.parallel_state as parallel_state

        monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
        monkeypatch.setattr(receiver, "_memory_before", lambda device: {})
        monkeypatch.setattr(
            extension, "_build_result", lambda start, mem, path, loaded: {"update_path": path, "params_loaded": loaded},
            raising=False,
        )
        loaded = extension.sync_weights("127.0.0.1", 0, 1, 2)["params_loaded"]
    assert loaded == len(sent)
    _assert_holds(model.experts, tensors)


def test_w13_layout_takes_only_the_known_layouts():
    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    assert receiver._w13_interleaved("interleaved") and not receiver._w13_interleaved("halves")
    assert not receiver._w13_interleaved(None)
    with pytest.raises(ValueError, match="w13_layout"):
        receiver._w13_interleaved("gate_up")


# -- a w13 its sender says is [gate | up] halves, on a sampler whose checkpoint loader takes interleaved rows -------


@pytest.mark.parametrize("halves", [False, True], ids=["interleaved_sampler", "halves_sampler"])
@pytest.mark.parametrize("form", ["hf", "mxfp8"])
@pytest.mark.parametrize("prefix", [HF_PREFIX, CKPT_PREFIX], ids=["hf_name", "checkpoint_name"])
def test_checkpoint_loader_gets_a_halves_w13_re_interleaved(form, halves, prefix):
    """A w13 sent as [gate | up] (``w13_layout="halves"``) reaches the checkpoint loader in the
    checkpoint's interleaved rows: values and scales exact, gate and up each in their own rows."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    tensors = _checkpoint(torch.Generator().manual_seed(18))
    model = _Sampler(halves=halves)
    fallback = _MXFP8ExpertFallback(model, w13_halves=True)
    for name, tensor in _wire(_as_halves(tensors), form, prefix):
        assert fallback.load(name, tensor)
    _assert_holds(model.experts, _as_halves(tensors) if halves else tensors)
    held = model.experts.w13_weight.view(torch.uint8)
    gate, up = held.chunk(2, dim=1) if halves else (held[:, 0::2], held[:, 1::2])
    sent = _as_halves(tensors)["w13_weight"].view(torch.uint8)
    assert torch.equal(gate, sent[:, :INTER]) and torch.equal(up, sent[:, INTER:])
    assert {name for name, _ in model.offered} >= {f"{CKPT_PREFIX}.w13_weight"}


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
@pytest.mark.parametrize("path", ["batched", "fp8"])
def test_checkpoint_named_halves_load_correctly_into_fused_experts(form, path):
    """An explicit halves layout overrides checkpoint names, including for scales and expert blocks."""
    tensors = _as_halves(_checkpoint(torch.Generator().manual_seed(22)))
    model = _Model()
    extension = _fp8_receiver(model)
    extension._sync_w13_halves = True
    sent = _wire(tensors, form, CKPT_PREFIX)
    engine = _BlockEngine(sent) if path == "batched" else _Engine(sent)

    result = getattr(extension, f"_load_{path}")(model, engine)

    assert result[0] == len(sent)
    _assert_holds(model.experts, tensors)


@pytest.mark.parametrize("form", ["hf", "mxfp8"])
@require_torch_gpu
def test_checkpoint_named_halves_load_through_a_gpu_checkpoint_loader(form):
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    tensors = _checkpoint(torch.Generator().manual_seed(23))
    model = _Sampler().cuda()
    fallback = _MXFP8ExpertFallback(model, w13_halves=True)
    for name, tensor in _wire(_as_halves(tensors), form, CKPT_PREFIX):
        assert fallback.load(name, tensor.cuda())
    _assert_holds(model.experts, {name: tensor.cuda() for name, tensor in tensors.items()})


def test_checkpoint_loader_is_not_offered_a_w13_whose_sender_names_no_layout():
    """With no ``w13_layout``, an hf-named w13 is not offered as the checkpoint's interleaved rows: it is refused
    naming ``w13_layout`` and the sampler's experts keep what they held."""
    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

    served = _checkpoint(torch.Generator().manual_seed(19))
    model = _Sampler(held=served)
    fallback = _MXFP8ExpertFallback(model)
    sent = _sent(_moved(served, torch.Generator().manual_seed(20)), "hf")
    with pytest.raises(ValueError, match="w13_layout"):
        fallback.load(f"{HF_PREFIX}.w13_weight", sent[f"{HF_PREFIX}.w13_weight"])
    assert all(not name.startswith(f"{CKPT_PREFIX}.w13") for name, _ in model.offered)
    _assert_holds(model.experts, {"w13_weight": served["w13_weight"], "w13_weight_scale": served["w13_weight_scale"]})


@pytest.mark.parametrize("halves", [False, True], ids=["interleaved_sampler", "halves_sampler"])
@pytest.mark.parametrize("form", ["hf", "mxfp8"])
@pytest.mark.parametrize("entry", ["p2p_sync_weights", "broadcast_vllm", "broadcast_hf"])
@pytest.mark.parametrize("prefix", [HF_PREFIX, CKPT_PREFIX], ids=["hf_name", "checkpoint_name"])
def test_a_halves_w13_reaches_a_checkpoint_loader_sampler_exactly_on_every_entry(
    entry, form, halves, prefix, monkeypatch
):
    """``sync_weights`` and ``sync_weights_broadcast`` (vllm and hf format) with ``w13_layout="halves"``: the
    receiver loads the [gate | up] w13 into a checkpoint-loader sampler exactly, in the sampler's own layout."""
    from types import SimpleNamespace

    pytest.importorskip("vllm.model_executor.layers.linear")
    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    import vllm.distributed.parallel_state as parallel_state

    tensors = _checkpoint(torch.Generator().manual_seed(21))
    model = _Sampler(halves=halves)
    extension = _fp8_receiver(model)
    sent = _wire(_as_halves(tensors), form, prefix)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(rank=0), raising=False)
    monkeypatch.setattr(receiver, "_memory_before", lambda device: {})
    monkeypatch.setattr(receiver, "maybe_admit_broadcast_receiver", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(
        extension, "_build_result", lambda start, mem, path, loaded: {"update_path": path, "params_loaded": loaded},
        raising=False,
    )
    if entry == "p2p_sync_weights":
        monkeypatch.setattr(extension, "_get_or_create_engine", lambda *args, **kwargs: _Engine(sent), raising=False)
        result = extension.sync_weights("127.0.0.1", 0, 1, 2, w13_layout="halves")
    else:
        monkeypatch.setattr(
            extension, "_get_or_create_broadcast_engine", lambda *args, **kwargs: _Engine(sent), raising=False
        )
        weight_format = entry.removeprefix("broadcast_")
        result = extension.sync_weights_broadcast("127.0.0.1", 0, 1, 2, weight_format=weight_format, w13_layout="halves")
    assert result["params_loaded"] == len(sent)
    _assert_holds(model.experts, _as_halves(tensors) if halves else tensors)
