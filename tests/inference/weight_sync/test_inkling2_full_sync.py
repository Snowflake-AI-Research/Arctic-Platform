"""Full-weight sync into vLLM's Inkling 2 with MXFP8 experts (``weight_sync/inkling2.py``).

The receiver loads a partial set of tensors through vLLM's renames, shard rules and per-parameter loaders, stages
this rank's experts from blocks of whole experts, and refreshes what the Hopper forward reads (``experts.humming``)
in place. Off GPU, vLLM's ``Inkling2ForConditionalGeneration`` cannot be imported (its attention ops need NVIDIA
gluon) and Humming cannot be built (it enters ``torch.cuda.device``), so the CPU tests run vLLM's real
``Inkling2MoE`` / ``Inkling2Experts`` inside a model carrying vLLM's own ``_renames`` / ``_shards`` (read from its
source), with Humming replaced by a recorder of its inputs; the GPU test runs the real model and Humming.
"""

from __future__ import annotations

import ast
import contextlib
import types

import pytest
import torch
from torch import nn

moe = pytest.importorskip("vllm.models.inkling2.nvidia.moe")

from arctic_platform.common.mxfp8 import encode_mxfp8  # noqa: E402
from arctic_platform.inference.server.weight_sync.inkling2 import Inkling2SyncLoader  # noqa: E402
from arctic_platform.inference.server.weight_sync.inkling2 import served_expert_layout  # noqa: E402

LAYERS, EXPERTS, HIDDEN, INTER = 2, 8, 64, 32
# The Hopper tests' widths: vLLM's ``HummingExperts`` (``ops/moe_sm90.py``) pads n to a multiple of 256 and k to 128 and
# asserts nothing was padded, so each expert GEMM's n and k must already be multiples (w13: n = 2 * inter, k = hidden;
# w2: n = hidden, k = inter). The served model has 4608 / 2304.
WIDE_HIDDEN, WIDE_INTER = 256, 128
WIDE = dict(hidden_size=WIDE_HIDDEN, intermediate_size=WIDE_INTER)


@contextlib.contextmanager
def _default_dtype(dtype):
    """Builds under *dtype* as vLLM's loader builds a model under ``model_config.dtype``."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def _wide_export(kind, tmp_path):
    """The tiny trainer's real sync export at the Hopper widths (``tiny_config(**WIDE)``), made in a child process
    (``fixtures/make_inkling2_export.py``): ``"bf16"`` / ``"mxfp8"`` (gate and experts of layers 0-1, as the committed
    fixtures) or ``"text"`` (every text tensor, ``"mxfp8"`` layout)."""
    from tests.inference.weight_sync.fixtures import make_inkling2_export as fixture

    return fixture.exported(kind, tmp_path / f"wide_{kind}.safetensors", **WIDE)


def _vllm_configs(hf_config, quant):
    """vLLM configs for building the real ``Inkling2ForConditionalGeneration`` without a checkpoint on disk: the
    ``vllm_config`` the model is given, and the current one its layers read (``get_current_vllm_config()``; e.g.
    ``InklingConvState`` reads ``model_config.dtype`` and supports bfloat16 only). Both carry one model config; build the
    model under ``_default_dtype(model_config.dtype)``. Attach it to the current config with ``_attach`` only after
    ``initialize_model_parallel``, which reads the current ``model_config`` (``is_moe``) and treats None as MoE."""
    from vllm.config import DeviceConfig
    from vllm.config import VllmConfig

    # Fields read: ``dtype`` (``InklingConvState``, bf16 only), ``head_dtype`` (``LogitsProcessor``: the lm_head dtype,
    # the model dtype unless overridden), and the model's own ``hf_config`` / ``enable_prompt_embeds`` /
    # ``multimodal_config``.
    model_config = types.SimpleNamespace(
        hf_config=hf_config, dtype=torch.bfloat16, head_dtype=torch.bfloat16, enable_prompt_embeds=False,
        multimodal_config=None,
    )
    vllm_config = types.SimpleNamespace(
        model_config=model_config, quant_config=quant, parallel_config=types.SimpleNamespace(pipeline_parallel_size=1),
        lora_config=None,
    )
    current = VllmConfig(device_config=DeviceConfig("cuda"))
    return vllm_config, current


def _new_forward_context(current):
    """Before each build: the layers register themselves by name in the current config's
    ``compilation_config.static_forward_context`` (``InklingConvState``, ``get_current_vllm_config()``) and refuse a
    name already there, so a second model under one config needs an empty context. These tests never run a forward
    or bind a KV cache, which is what reads the context."""
    current.compilation_config.static_forward_context.clear()


def _loaded_rows(model, name, param):
    """The rows of *param* a checkpoint loads: all of them, except ``attn.qkvr.weight``, whose last slice is padding."""
    if not name.endswith(".attn.qkvr.weight"):
        return param.shape[0]
    from vllm.distributed import get_tensor_model_parallel_world_size

    # vLLM attention.py:226-238: qkvr's slices are q, r, gate_attn, attn_sink_proj, k, v and a pad to a multiple of
    # 8 rows for cuBLAS alignment, which no checkpoint name maps to (model.py:539-544) and whose outputs are discarded.
    modules = dict(model.named_modules())
    attn, qkvr = modules[name.removesuffix(".qkvr.weight")], modules[name.removesuffix(".weight")]
    sizes = list(getattr(attn, "split_sizes", None) or qkvr.output_sizes)
    shards = {shard for new, shard in type(model)._shards.values() if "qkvr" in new}
    assert len(sizes) in (len(shards), len(shards) + 1), (name, sizes, shards)
    tp = get_tensor_model_parallel_world_size()
    rows = sum(size // tp for size in sizes[: len(shards)])
    assert param.shape[0] == sum(size // tp for size in sizes), (name, tuple(param.shape), sizes)
    return rows


def _attach(current, vllm_config):
    """VllmConfig builds its model config from a model path; this tiny config has none, so it is attached after."""
    object.__setattr__(current, "model_config", vllm_config.model_config)


def _vllm_name_rules() -> tuple[tuple, dict]:
    """``_renames`` and ``_shards`` of vLLM's ``Inkling2ForConditionalGeneration``, from its source."""
    import importlib.util

    path = importlib.util.find_spec("vllm.models.inkling2").submodule_search_locations[0] + "/nvidia/model.py"
    tree = ast.parse(open(path).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Inkling2ForConditionalGeneration")
    rules = {}
    for node in cls.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("_renames", "_shards"):
            rules[node.targets[0].id] = ast.literal_eval(node.value)
    return rules["_renames"], rules["_shards"]


def _config(hidden=HIDDEN, inter=INTER):
    return types.SimpleNamespace(
        n_routed_experts=EXPERTS, num_experts_per_tok=2, mlp_gate_softcap=0.0, mlp_up_softcap=0.0,
        hidden_size=hidden, intermediate_size=inter, use_gate_bias=True, route_scale=1.0, n_shared_experts=0,
        num_hidden_layers=LAYERS,
    )


def _sampler_class(hidden=HIDDEN, inter=INTER):
    renames, shards = _vllm_name_rules()

    class Layer(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.mlp = moe.Inkling2MoE(config, "mxfp8")

    class Body(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.embed_tokens = nn.Module()
            self.embed_tokens.weight = nn.Parameter(torch.empty(16, hidden, dtype=torch.bfloat16), requires_grad=False)
            self.layers = nn.ModuleList(Layer(config) for _ in range(LAYERS))
            # A quantized (fp8) non-expert parameter, which no BF16 tensor may be cast into raw.
            self.fp8_proj = nn.Module()
            self.fp8_proj.weight = nn.Parameter(torch.empty(4, hidden, dtype=torch.float8_e4m3fn), requires_grad=False)

    class Inkling2ForConditionalGeneration(nn.Module):
        _renames, _shards = renames, shards

        def __init__(self):
            super().__init__()
            self.text_config = _config(hidden, inter)
            self.visual = None
            self.model = Body(self.text_config)

    return Inkling2ForConditionalGeneration


@pytest.fixture
def tp(monkeypatch):
    """Sets this process's TP rank and size for the experts built after it."""

    def set_tp(rank, size):
        monkeypatch.setattr(moe, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(moe, "get_tensor_model_parallel_world_size", lambda: size)

    return set_tp


class _RecordedHumming:
    """Stands in for ``HummingExperts`` off GPU: its tensors are copies of its inputs (the checkpoint layout)."""

    def __init__(self, weights, shapes, nvfp4, input_schema=None):
        self.tensors = {
            name: {"weight": weight.clone(), "weight_scale": scale.clone()} for name, (weight, scale, _) in weights.items()
        }


@pytest.fixture
def humming(monkeypatch):
    from vllm.models.inkling2.nvidia.ops import moe_sm90

    monkeypatch.setattr(moe, "HummingExperts", _RecordedHumming)
    monkeypatch.setattr(moe_sm90, "HummingExperts", _RecordedHumming)


def _checkpoint(seed, hidden=HIDDEN, inter=INTER):
    """Checkpoint-form (``"mxfp8"`` export layout) expert tensors: ``model.llm.*`` names, E4M3 + UE8M0 scales."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for i in range(LAYERS):
        for leaf, shape in (("w13_weight", (EXPERTS, 2 * inter, hidden)), ("w2_weight", (EXPERTS, hidden, inter))):
            # Drawn on CPU with a CPU generator: the same values on every host, also inside a ``torch.device`` context.
            bf16 = torch.randn(shape, generator=g, device="cpu").to(torch.bfloat16)
            name = f"model.llm.layers.{i}.mlp.experts.{leaf}"
            out[name], out[name + "_scale"] = encode_mxfp8(bf16)
            out[name + "#bf16"] = bf16
    return out


def _fresh(checkpoint, process, hidden=HIDDEN, inter=INTER):
    """A sampler loaded from *checkpoint* by the experts' own loaders, as vLLM's ``load_weights`` does."""
    model = _sampler_class(hidden, inter)()
    params = dict(model.named_parameters())
    for name, tensor in checkpoint.items():
        if name.endswith("#bf16"):
            continue
        param = params[name.replace("model.llm.", "model.")]
        param.weight_loader(param, tensor)
    if process:
        for module in model.modules():
            if isinstance(module, moe.Inkling2Experts):
                module.process_weights_after_loading()
    return model


def _served(model):
    """What the forward reads of each layer's experts: Humming's tensors on Hopper, else the parameters."""
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, moe.Inkling2Experts):
            if module.humming is not None:
                for proj, tensors in module.humming.tensors.items():
                    for key, value in tensors.items():
                        out[f"{name}.humming.{proj}.{key}"] = value
            else:
                for key, value in module.named_parameters():
                    out[f"{name}.{key}"] = value
    return out


def _halves(checkpoint):
    """*checkpoint* with every w13 (values, scales and BF16) in vLLM's [gate | up] halves instead of interleaved."""
    return {
        name: torch.cat((tensor[:, 0::2], tensor[:, 1::2]), dim=1) if ".w13_weight" in name else tensor
        for name, tensor in checkpoint.items()
    }


def _sync(model, checkpoint, block=3, bf16=False, w13_halves=False):
    """Feed the tensors layer by layer as the broadcast receiver yields them: experts in blocks of whole experts."""
    loader = Inkling2SyncLoader(model, w13_halves=w13_halves)
    for name, tensor in checkpoint.items():
        if name.endswith("#bf16") != bf16 or (bf16 and name.endswith("_scale")):
            continue
        name = name.removesuffix("#bf16")
        if bf16:
            name = name.replace("model.llm.", "model.")
        for first in range(0, tensor.shape[0], block):
            assert loader.loads_row_blocks(name)
            assert loader.load(name, tensor[first : first + block], first)
    loader.finish()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("bf16", [False, True], ids=["mxfp8-wire", "bf16-wire"])
def test_hopper_experts_refreshed_in_place(tp, humming, rank, bf16):
    tp(rank, 2)
    old, new = _checkpoint(1), _checkpoint(2)
    model = _fresh(old, process=True)
    before = {key: value.data_ptr() for key, value in _served(model).items()}
    _sync(model, new, bf16=bf16)
    served, expected = _served(model), _served(_fresh(new, process=True))
    assert served.keys() == expected.keys() and served
    for key, value in served.items():
        assert value.data_ptr() == before[key], f"{key} was reallocated; captured CUDA graphs would read stale memory"
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key
    # The emptied checkpoint-layout parameters stay empty.
    assert all(p.numel() == 0 for n, p in model.named_parameters() if ".experts." in n)


def test_unprocessed_experts_load_through_the_module_loaders(tp):
    tp(1, 2)
    model = _fresh(_checkpoint(1), process=False)
    _sync(model, _checkpoint(2))
    expected = _served(_fresh(_checkpoint(2), process=False))
    for key, value in _served(model).items():
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key


@pytest.mark.parametrize("process", [True, False], ids=["humming", "module-loaders"])
@pytest.mark.parametrize("bf16", [False, True], ids=["mxfp8-wire", "bf16-wire"])
def test_a_w13_its_sender_declares_as_halves_is_re_interleaved(tp, humming, process, bf16):
    """A sender that declares vLLM's [gate | up] halves (``w13_layout="halves"``) gets the same served experts, values
    and scales, as one sending the checkpoint's interleaved rows."""
    tp(1, 2)
    model = _fresh(_checkpoint(1), process=process)
    _sync(model, _halves(_checkpoint(2)), bf16=bf16, w13_halves=True)
    expected = _served(_fresh(_checkpoint(2), process=process))
    for key, value in _served(model).items():
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key


def test_non_expert_tensors_use_the_renames_and_loaders(tp):
    tp(0, 1)
    model = _sampler_class()()
    loader = Inkling2SyncLoader(model)
    embed = torch.randn(16, HIDDEN).to(torch.bfloat16)
    gate = torch.randn(EXPERTS, HIDDEN).to(torch.bfloat16)
    assert loader.load("model.llm.embed.weight", embed) == ["model.embed_tokens.weight"]
    assert loader.load("model.layers.1.mlp.gate.weight", gate) == ["model.layers.1.mlp.gate.weight"]
    assert torch.equal(model.model.embed_tokens.weight, embed)
    assert torch.equal(model.model.layers[1].mlp.gate.weight, gate)
    # A layer the served model does not have is skipped, as vLLM's loader does for truncated models.
    assert loader.load("model.layers.7.mlp.gate.weight", gate) == []
    loader.finish()


def test_refusals_name_the_tensor(tp, humming):
    tp(0, 2)
    model = _fresh(_checkpoint(1), process=True)
    loader = Inkling2SyncLoader(model)
    with pytest.raises(ValueError, match=r"model\.layers\.0\.mlp\.gate\.weight: received torch\.int32"):
        loader.load("model.layers.0.mlp.gate.weight", torch.zeros(EXPERTS, HIDDEN, dtype=torch.int32))
    with pytest.raises(ValueError, match=r"model\.llm\.layers\.0\.mlp\.experts\.w2_weight: expert shape"):
        loader.load("model.llm.layers.0.mlp.experts.w2_weight", torch.zeros(2, HIDDEN, 2 * INTER, dtype=torch.float8_e4m3fn))
    with pytest.raises(ValueError, match=r"model\.fp8_proj\.weight: received torch\.bfloat16, the served .* is torch\.float8"):
        loader.load("model.fp8_proj.weight", torch.zeros(4, HIDDEN, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match=r"model\.nope\.weight: no parameter"):
        loader.load("model.nope.weight", torch.zeros(1))
    w13 = _checkpoint(3)["model.llm.layers.1.mlp.experts.w13_weight"]
    loader.load("model.llm.layers.1.mlp.experts.w13_weight", w13)
    with pytest.raises(ValueError, match=r"model\.layers\.1\.mlp\.experts: incomplete experts"):
        loader.finish()


def test_served_expert_layout(tp):
    tp(0, 1)
    assert served_expert_layout(_sampler_class()()) == "mxfp8"
    assert served_expert_layout(nn.Linear(2, 2)) is None
    model = _sampler_class()()
    model.model.layers[0].mlp.experts.nvfp4 = True
    assert served_expert_layout(model) is None


class _BlockEngine:
    """Yields what the broadcast receiver would: each tensor it takes in row blocks one expert at a time."""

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


def test_load_batched_syncs_an_inkling2_sampler(tp, humming):
    """The hf batched receive: the strict whole-checkpoint ``load_weights`` is never called, experts come in blocks of
    whole experts, and the served Humming tensors equal a fresh load."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tp(1, 2)
    model = _fresh(_checkpoint(1), process=True)
    model.load_weights = lambda weights: pytest.fail("vLLM's whole-checkpoint loader was called")
    new = _checkpoint(2)
    gate = torch.randn(EXPERTS, HIDDEN).to(torch.bfloat16)
    sent = [("model.llm.layers.0.mlp.gate.weight", gate)]
    sent += [(name, tensor) for name, tensor in new.items() if not name.endswith("#bf16")]
    engine = _BlockEngine(sent)
    loaded, _, _, mappings, skipped = receiver.WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")), model, engine
    )
    assert skipped == [] and set(mappings) == {name for name, _ in sent} and loaded == len(sent)
    assert all(engine.blocks[name] == EXPERTS for name, _ in sent[1:])
    assert torch.equal(model.model.layers[0].mlp.gate.weight, gate)
    expected = _served(_fresh(new, process=True))
    for key, value in _served(model).items():
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key


@pytest.mark.parametrize("w13_layout", [None, "interleaved", "halves"])
def test_load_batched_hands_the_declared_w13_layout_to_the_inkling2_loader(tp, humming, w13_layout):
    """The batched receive passes the sender's declared layout to the Inkling 2 loader; unsaid, a w13 is Inkling 2's
    own interleaved form."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tp(0, 2)
    model = _fresh(_checkpoint(1), process=True)
    new = _checkpoint(2)
    sent = _halves(new) if w13_layout == "halves" else new
    extension = SimpleNamespace(
        device=torch.device("cpu"),
        _sync_w13_interleaved=receiver._w13_interleaved(w13_layout),
        _sync_w13_halves=w13_layout == "halves",
    )
    receiver.WeightSyncExtension._load_batched(
        extension, model, _BlockEngine([(name, tensor) for name, tensor in sent.items() if not name.endswith("#bf16")])
    )
    expected = _served(_fresh(new, process=True))
    for key, value in _served(model).items():
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key


@pytest.mark.parametrize("entry", ["p2p", "broadcast_vllm"])
def test_every_quantized_receive_of_an_inkling2_sampler_takes_its_loader(tp, humming, entry, monkeypatch):
    """Point-to-point and non-hf broadcast receives into a quantized Inkling 2 go through the Inkling 2 loader too:
    the FP8 path would call vLLM's whole-checkpoint loader, which fails on Humming's emptied experts."""
    from types import SimpleNamespace

    import vllm.distributed.parallel_state as parallel_state

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tp(0, 2)
    model = _fresh(_checkpoint(1), process=True)
    model.load_weights = lambda weights: pytest.fail("vLLM's whole-checkpoint loader was called")
    new = _checkpoint(2)
    sent = [(name, tensor) for name, tensor in new.items() if not name.endswith("#bf16")]
    extension = object.__new__(receiver.WeightSyncExtension)
    extension.device = torch.device("cpu")
    extension.model_config = SimpleNamespace(dtype=torch.bfloat16, hf_config=None, quantization="inkling2")
    extension.model_runner = SimpleNamespace(model=model)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(rank=0), raising=False)
    monkeypatch.setattr(receiver, "_memory_before", lambda device: {})
    monkeypatch.setattr(receiver, "maybe_admit_broadcast_receiver", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(
        extension, "_build_result", lambda start, mem, path, loaded: {"update_path": path, "params_loaded": loaded},
        raising=False,
    )
    if entry == "p2p":
        monkeypatch.setattr(extension, "_get_or_create_engine", lambda *a, **k: _BlockEngine(sent), raising=False)
        result = extension.sync_weights("127.0.0.1", 0, 1, 2)
    else:
        monkeypatch.setattr(
            extension, "_get_or_create_broadcast_engine", lambda *a, **k: _BlockEngine(sent), raising=False
        )
        result = extension.sync_weights_broadcast("127.0.0.1", 0, 1, 2, weight_format="vllm")
    assert result["update_path"] == "batched" and result["params_loaded"] == len(sent)
    expected = _served(_fresh(new, process=True))
    for key, value in _served(model).items():
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key


def _trainer_export(layout):
    """The tiny trainer's real ``hf`` sync export (gate and experts of layers 0-1) in *layout*, in send order
    (``fixtures/make_inkling2_export.py``)."""
    from pathlib import Path

    from safetensors import safe_open

    path = Path(__file__).parent / "fixtures" / f"inkling2_export_{layout}.safetensors"
    with safe_open(str(path), "pt") as f:
        return [(name, f.get_tensor(name)) for name in f.metadata()["order"].split(",")]


@pytest.mark.parametrize("layout", ["mxfp8", "bf16"])
@pytest.mark.parametrize("rank", [0, 1])
def test_trainer_export_syncs_layer_by_layer(tp, humming, layout, rank):
    """The trainer's exported names and layouts, received layer by layer in blocks of whole experts: the served
    Humming tensors equal a fresh load of the trainer's MXFP8 checkpoint form (the BF16 wire quantized on receive
    lands on the same bytes as the trainer's own MXFP8 export)."""
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    tp(rank, 2)
    model = _fresh(_checkpoint(1), process=True)
    sent = _trainer_export(layout)
    engine = _BlockEngine(sent)
    _, _, _, mappings, skipped = receiver.WeightSyncExtension._load_batched(
        SimpleNamespace(device=torch.device("cpu")), model, engine
    )
    assert skipped == [] and set(mappings) == {name for name, _ in sent}
    assert all(engine.blocks[name] == EXPERTS for name, _ in sent if ".experts." in name)
    checkpoint = {name: tensor for name, tensor in _trainer_export("mxfp8") if ".experts." in name}
    expected = _served(_fresh(checkpoint, process=True))
    for key, value in _served(model).items():
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key
    gate = dict(sent)[f"{'model.llm' if layout == 'mxfp8' else 'model'}.layers.1.mlp.gate.bias"]
    assert torch.equal(model.model.layers[1].mlp.gate.bias, gate.float())


@pytest.mark.vllm
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="Humming experts: Hopper"
)
@pytest.mark.parametrize("layout", ["mxfp8", "bf16"])
def test_real_humming_is_refreshed_in_place_on_hopper(tp, layout, tmp_path):
    """On H100/H200: vLLM's real ``HummingExperts`` after a sync hold the bytes a fresh load builds, at the addresses
    the captured CUDA graphs read. At the Hopper widths (``WIDE``): the trainer's real export at those widths."""
    tp(1, 2)
    # The checkpoints are built on CPU (seeded CPU generator, CPU encode) and moved; only the model is built on CUDA.
    old = {n: t.cuda() for n, t in _checkpoint(1, WIDE_HIDDEN, WIDE_INTER).items()}
    new = {n: t.cuda() for n, t in _wide_export("mxfp8", tmp_path) if ".experts." in n}
    with torch.device("cuda"):
        model = _fresh(old, process=True, hidden=WIDE_HIDDEN, inter=WIDE_INTER)
        expected = _served(_fresh(new, process=True, hidden=WIDE_HIDDEN, inter=WIDE_INTER))
    before = {key: value.data_ptr() for key, value in _served(model).items()}
    loader = Inkling2SyncLoader(model)
    for name, tensor in _wide_export(layout, tmp_path):
        if ".experts." in name:
            for first in range(0, EXPERTS, 3):
                loader.load(name, tensor[first : first + 3].cuda(), first)
    loader.finish()
    torch.cuda.synchronize()
    for key, value in _served(model).items():
        assert value.data_ptr() == before[key], key
        assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key


def test_weight_export_layout_is_asked_of_the_engine_workers(tp):
    """``InferenceWorker.weight_export_layout`` asks every engine worker (``WeightSyncExtension.weight_export_layout``,
    which reads the served model) and refuses workers that disagree."""
    import asyncio
    from types import SimpleNamespace

    receiver = pytest.importorskip("arctic_platform.inference.server.weight_sync.receiver")
    worker = pytest.importorskip("arctic_platform.inference.server.worker")
    tp(0, 1)
    engines = [SimpleNamespace(model_runner=SimpleNamespace(model=model)) for model in (_sampler_class()(), nn.Linear(2, 2))]
    answers = [receiver.WeightSyncExtension.weight_export_layout(engine) for engine in engines]
    assert answers == ["mxfp8", None]

    def actor(replies):
        async def collective_rpc(method):
            assert method == "weight_export_layout"
            return replies

        actor = worker.InferenceWorker.__new__(worker.InferenceWorker)
        actor.llm = SimpleNamespace(collective_rpc=collective_rpc, model_config=inkling2_config)
        return actor

    inkling2_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Inkling2ForConditionalGeneration"]), quantization="inkling2"
    )

    assert asyncio.run(actor(["mxfp8", "mxfp8"]).weight_export_layout()) == "mxfp8"
    assert asyncio.run(actor([None, None]).weight_export_layout()) is None
    with pytest.raises(RuntimeError, match="disagree"):
        asyncio.run(actor(["mxfp8", None]).weight_export_layout())
    # Any other model (or an unquantized Inkling 2) is not asked: no RPC, even on an engine without one.
    for model_config in (
        SimpleNamespace(model="qwen-vl"),
        SimpleNamespace(hf_config=SimpleNamespace(architectures=["Inkling2ForConditionalGeneration"]), quantization=None),
    ):
        other = worker.InferenceWorker.__new__(worker.InferenceWorker)
        other.llm = SimpleNamespace(model_config=model_config)
        assert asyncio.run(other.weight_export_layout()) is None
    # A quantized Inkling 2 whose engine cannot answer refuses.
    mute = worker.InferenceWorker.__new__(worker.InferenceWorker)
    mute.llm = SimpleNamespace(model_config=inkling2_config)
    with pytest.raises(RuntimeError, match="no collective_rpc"):
        asyncio.run(mute.weight_export_layout())


@pytest.mark.vllm
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="vLLM Inkling 2 on Hopper"
)
def test_real_inkling2_model_syncs_the_trainer_export_on_hopper(tmp_path):
    """vLLM's real ``Inkling2ForConditionalGeneration`` (tiny, TP1, all experts MXFP8) after its Humming repack: the
    trainer's MXFP8 export, received layer by layer, leaves Humming equal to a fresh load, in place. Not run off GPU
    (its attention ops need NVIDIA gluon)."""
    import os

    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.models.inkling2.configs import Inkling2MMConfig
    from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration
    from vllm.models.inkling2.quant_config import Inkling2QuantConfig

    port = os.environ.setdefault("ARCTIC_TEST_INKLING2_PORT", "29533")
    text = dict(
        vocab_size=64, hidden_size=WIDE_HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, d_rel=4, rel_extent=16, local_layer_ids=[0], sliding_window_size=8, n_layers_per_attn_res_block=1,
        n_routed_experts=EXPERTS, num_experts_per_tok=2, intermediate_size=WIDE_INTER, model_max_length=1024,
    )
    config = Inkling2MMConfig(text_config=text, architectures=["Inkling2ForConditionalGeneration"])
    tensors = [f"model.llm.layers.{i}.mlp.experts.{w}_weight" for i in range(LAYERS) for w in ("w13", "w2")]
    quant = Inkling2QuantConfig({"model": {"parameter_groups": [{"compute_dtype": "mxfp8", "tensors": tensors}]}})
    vllm_config, current = _vllm_configs(config, quant)
    with set_current_vllm_config(current):
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.init_distributed_environment(
                world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="nccl"
            )
            parallel_state.initialize_model_parallel(1, 1)
        _attach(current, vllm_config)
        export = [(n, t.cuda()) for n, t in _wide_export("mxfp8", tmp_path)]
        experts = {n: t for n, t in export if ".experts." in n}

        def build(checkpoint):
            _new_forward_context(current)
            with torch.device("cuda"), _default_dtype(vllm_config.model_config.dtype):
                model = Inkling2ForConditionalGeneration(vllm_config=vllm_config)
            params = dict(model.named_parameters())
            for name, tensor in checkpoint.items():
                param = params[name.replace("model.llm.", "model.")]
                param.weight_loader(param, tensor)
            for module in model.modules():
                if isinstance(module, moe.Inkling2Experts):
                    module.process_weights_after_loading()
            return model

        old = {n: t.cuda() for n, t in _checkpoint(1, WIDE_HIDDEN, WIDE_INTER).items() if not n.endswith("#bf16")}
        model, expected = build(old), _served(build(experts))
        before = {key: value.data_ptr() for key, value in _served(model).items()}
        loader = Inkling2SyncLoader(model)
        for name, tensor in export:
            for first in range(0, tensor.shape[0], 3 if ".experts." in name else tensor.shape[0]):
                loader.load(name, tensor[first : first + 3] if ".experts." in name else tensor, first)
        loader.finish()
        torch.cuda.synchronize()
        for key, value in _served(model).items():
            assert value.data_ptr() == before[key], key
            assert torch.equal(value.view(torch.uint8), expected[key].view(torch.uint8)), key
        gate = dict(export)["model.llm.layers.1.mlp.gate.bias"]
        # Exact in fp32: the bias parameter's dtype (fp32 or bf16) holds the bf16 wire value exactly either way.
        assert torch.equal(model.model.layers[1].mlp.gate.bias.float(), gate.float())


def test_worker_refusal_leads_the_reported_failure():
    """A worker's Ray task error carries its traceback first and the raise last; the pool's failure message leads
    with the raise, so the Inkling 2 refusal (tensor and reason) is inside the first 500 characters dss keeps
    (dss ``jobs/failures.py`` ``error_summary``)."""
    replica_pool = pytest.importorskip("arctic_platform.inference.server.replica_pool")
    refusal = (
        "ValueError: Inkling 2 weight sync: model.llm.layers.3.mlp.experts.w2_weight: expert shape (4608, 1152), the "
        "served model.layers.3.mlp.experts.w2_weight takes (4608, 2304) per expert"
    )
    traceback = "\n".join(f'  File "/worker/frame_{i}.py", line {i}, in call_{i}' for i in range(40))
    error = RuntimeError(f"ray::InferenceWorker.sync_weights_broadcast() (pid=1)\nTraceback:\n{traceback}\n{refusal}")
    message = f"Broadcast weight sync failed on workers [0]: {replica_pool._worker_error_messages([error], [0])}"
    assert refusal in message[:500]
    assert replica_pool._worker_error_messages([ValueError("one line")], [0]) == ["one line"]


def _full_export():
    """Every tensor the tiny trainer with a vision tower sends (``"mxfp8"`` layout), in send order."""
    return _trainer_export("full")


@pytest.fixture
def vllm_tp1(monkeypatch):
    """vLLM's TP group of one rank on CPU (gloo), which the real vision encoder's layers ask for. vLLM's group
    globals are cleared for the test and put back after it: other tests leave fakes or partial groups there."""
    import socket

    from vllm.config import DeviceConfig
    from vllm.config import VllmConfig
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state

    for name, annotation in vars(parallel_state).get("__annotations__", {}).items():
        if str(annotation).endswith("GroupCoordinator | None"):
            monkeypatch.setattr(parallel_state, name, None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    import torch.distributed as dist

    owns_dist = not dist.is_initialized()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
        )
        parallel_state.initialize_model_parallel(1, 1, backend="gloo")
        try:
            yield
        finally:
            parallel_state.destroy_model_parallel()
            if owns_dist:
                parallel_state.destroy_distributed_environment()


def test_visual_sync_through_the_real_vision_encoder(vllm_tp1):
    """vLLM's real ``Inkling2VisionEncoder``: every ``model.visual.*`` tensor the trainer exports (q/k/v shards of
    the fused qkv included), one per call as a sync sends them, leaves the encoder equal to a one-call load."""
    from vllm.models.inkling2.nvidia.vision import Inkling2VisionEncoder

    vision = dict(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, mlp_ratio=2.0, native_patch_size=4,
        adapter_merge_size=2, posemb_grid_size=4, projection_hidden_dim=48, projector_bias=False, layer_norm_eps=1e-5,
    )  # tests/model/test_inkling2_vision.py VISION, the tower the fixture was exported from
    visual = [(name, tensor) for name, tensor in _full_export() if name.startswith("model.visual.")]
    assert any(".self_attn.q_proj." in name for name, _ in visual)

    def sampler():
        model = _sampler_class()()
        with torch.device("cpu"):
            model.visual = Inkling2VisionEncoder(vision, HIDDEN).to(torch.bfloat16)
        return model

    synced, reference = sampler(), sampler()
    loader = Inkling2SyncLoader(synced)
    for name, tensor in visual:
        assert loader.load(name, tensor), name
    loaded = reference.visual.load_weights([(name.removeprefix("model.visual."), t) for name, t in visual])
    assert loaded == {name for name, _ in reference.visual.named_parameters()}
    for name, param in reference.visual.named_parameters():
        assert torch.equal(dict(synced.visual.named_parameters())[name], param), name


@pytest.mark.vllm
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="vLLM Inkling 2 on Hopper"
)
def test_real_inkling2_model_syncs_every_text_tensor_the_trainer_exports_on_hopper(tmp_path):
    """vLLM's real ``Inkling2ForConditionalGeneration`` on the trainer's tiny config: every text tensor of the
    trainer's export (embed, attention shards into ``qkvr`` and ``attn_norm``, ``attn_queries`` / ``mlp_queries``,
    norms, router, MXFP8 experts, lm_head), one per call, leaves every parameter and the Humming experts equal to
    vLLM's own one-call ``load_weights`` of the same tensors. At the Hopper widths (``WIDE``): the committed full fixture
    is 64 wide, which Humming does not serve, so the trainer's real text export at ``tiny_config(**WIDE)`` is made in a
    child process. Not run off GPU."""
    import os

    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.models.inkling2.configs import Inkling2MMConfig
    from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration
    from vllm.models.inkling2.quant_config import Inkling2QuantConfig

    export = [(n, t.cuda()) for n, t in _wide_export("text", tmp_path)]
    assert not any(n.startswith("model.visual.") for n, _ in export)
    # tests/model/test_inkling2_training.py tiny_config(**WIDE), which the export is made from (trainer-only keys out).
    text = dict(
        vocab_size=64, unpadded_vocab_size=61, hidden_size=WIDE_HIDDEN, num_hidden_layers=5, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, swa_num_attention_heads=2, swa_num_key_value_heads=1, sliding_window_size=8,
        local_layer_ids=[0, 1, 3, 4], d_rel=4, rel_extent=16, log_scaling_n_floor=4, qk_l2_clip_threshold=2.0,
        rel_l2_clip_threshold=1.0, sconv_kernel_size=4, n_layers_per_attn_res_block=2, n_routed_experts=8,
        num_experts_per_tok=2, intermediate_size=WIDE_INTER, mlp_gate_softcap=1.0, mlp_up_softcap=2.0, route_scale=2.0,
        final_logit_softcapping=3.0,
    )
    port = os.environ.setdefault("ARCTIC_TEST_INKLING2_PORT", "29534")
    config = Inkling2MMConfig(text_config=text, architectures=["Inkling2ForConditionalGeneration"])
    experts = [n for n, _ in export if n.endswith(("experts.w13_weight", "experts.w2_weight"))]
    quant = Inkling2QuantConfig({"model": {"parameter_groups": [{"compute_dtype": "mxfp8", "tensors": experts}]}})
    vllm_config, current = _vllm_configs(config, quant)
    with set_current_vllm_config(current):
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.init_distributed_environment(
                world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="nccl"
            )
            parallel_state.initialize_model_parallel(1, 1)
        _attach(current, vllm_config)

        def build(tensors):
            _new_forward_context(current)
            with torch.device("cuda"), _default_dtype(vllm_config.model_config.dtype):
                model = Inkling2ForConditionalGeneration(vllm_config=vllm_config)
            # vLLM's whole-checkpoint loader takes each tensor in its parameter's dtype (a real checkpoint's fp32
            # router bias; the bf16 trainer sends bf16, which the sync converts).
            params, names = dict(model.named_parameters()), Inkling2SyncLoader(model)
            served = []
            for name, tensor in tensors:
                dtype = params[names._vllm_name(name)[0]].dtype
                served.append((name, tensor if tensor.dtype in (torch.float8_e4m3fn, torch.uint8) else tensor.to(dtype)))
            model.load_weights(served)
            for module in model.modules():
                if isinstance(module, moe.Inkling2Experts):
                    module.process_weights_after_loading()
            return model

        reference = build(export)
        old = [(n, t if t.dtype == torch.uint8 else torch.zeros_like(t)) for n, t in export]
        model = build(old)
        before = {key: value.data_ptr() for key, value in _served(model).items()}
        loader = Inkling2SyncLoader(model)
        for name, tensor in export:
            loader.load(name, tensor)
        loader.finish()
        torch.cuda.synchronize()
        expected = dict(reference.named_parameters())
        for name, param in model.named_parameters():
            if param.numel():
                rows = _loaded_rows(model, name, param)
                assert torch.equal(param[:rows].view(torch.uint8), expected[name][:rows].view(torch.uint8)), name
        reference_served = _served(reference)
        for key, value in _served(model).items():
            assert value.data_ptr() == before[key], key
            assert torch.equal(value.view(torch.uint8), reference_served[key].view(torch.uint8)), key
