"""A weight sync must leave routed experts in the kernel layout vLLM gave them after loading.

vLLM 0.35's FlashInfer TRT-LLM MoE backend (the default for unquantized MoE on Blackwell) shuffles ``w13_weight`` /
``w2_weight`` in place after loading and keeps their checkpoint shapes. The receiver writes checkpoint-layout
experts, so without redoing that conversion the kernel reads scrambled experts while every sum of squares still
matches. The layer here stands in for that backend with its own row shuffle and runs on CPU. The last tests cover
the bookkeeping and pass/fail rules of the single-GPU check in
``tests/inference/weight_sync/test_expert_layout_after_sync.py``.
"""

import ast
import importlib.util
import logging
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arctic_platform.common.weight_checksum import tensor_l2_sq
from arctic_platform.debug import weight_sync as evidence

_ROOT = Path(__file__).resolve().parents[3]
_RECEIVER = _ROOT / "arctic_platform/inference/server/weight_sync/receiver.py"
_UTILS = _ROOT / "arctic_platform/inference/server/weight_sync/utils.py"
_CHECK = _ROOT / "tests/inference/weight_sync/test_expert_layout_after_sync.py"

EXPERTS, INTER, HIDDEN = 4, 4, 6
PREFIX = "layers.0.mlp.experts"


def _kernel_layout(w13: torch.Tensor, w2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave the w1/w3 halves of w13 and rotate w2's rows; neither is its own inverse."""
    rows = w13.shape[1]
    interleave = torch.arange(rows).view(2, rows // 2).t().reshape(-1)
    return w13[:, interleave], w2.roll(1, dims=1)


class _Backend:
    def __init__(self, name):
        self.name = name


class _Method:
    def __init__(self, backend: str, *, fp8: bool = False, converts: bool = True):
        if fp8:
            self.fp8_backend = _Backend(backend)
        else:
            self.unquantized_backend = _Backend(backend)
        self.converts = converts

    def process_weights_after_loading(self, layer):
        if self.converts:
            w13, w2 = _kernel_layout(layer.w13_weight.data, layer.w2_weight.data)
            layer.w13_weight.data.copy_(w13)
            layer.w2_weight.data.copy_(w2)


class _Experts(nn.Module):
    """Routed experts ``first`` .. ``first + local - 1`` of ``EXPERTS``, with vLLM's loader contract."""

    def __init__(self, method: _Method, *, first: int = 0, local: int = EXPERTS):
        super().__init__()
        self.w13_weight = nn.Parameter(torch.zeros(local, 2 * INTER, HIDDEN, dtype=torch.bfloat16), requires_grad=False)
        self.w2_weight = nn.Parameter(torch.zeros(local, HIDDEN, INTER, dtype=torch.bfloat16), requires_grad=False)
        self.w13_weight.weight_loader = self.weight_loader
        self.w2_weight.weight_loader = self.weight_loader
        self.moe_config = SimpleNamespace(is_act_and_mul=True)
        self.quant_method = method
        self._first, self._local = first, local

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        local = expert_id - self._first
        return local if 0 <= local < self._local else -1

    def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
        local = self._map_global_expert_id_to_local_expert_id(expert_id)
        if local == -1:
            return False if return_success else None
        rows = {"w1": slice(0, INTER), "w3": slice(INTER, 2 * INTER), "w2": slice(None)}[shard_id]
        param.data[local, rows].copy_(loaded_weight)
        return True if return_success else None


class _Model(nn.Module):
    def __init__(self, experts: _Experts):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].mlp = nn.Module()
        self.layers[0].mlp.experts = experts

    def load_weights(self, weights):
        weights = list(weights)
        params = dict(self.named_parameters())
        for name, tensor in weights:
            assert ".experts." not in name, "fused expert names load through the experts' weight_loader"
            params[name].data.copy_(tensor)
        return {name for name, _ in weights}


def _checkpoint(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    w13 = torch.randn(EXPERTS, 2 * INTER, HIDDEN, generator=generator).to(torch.bfloat16)
    w2 = torch.randn(EXPERTS, HIDDEN, INTER, generator=generator).to(torch.bfloat16)
    return w13, w2


def _load_experts(experts: _Experts, w13: torch.Tensor, w2: torch.Tensor) -> None:
    for expert in range(EXPERTS):
        experts.weight_loader(experts.w13_weight, w13[expert, :INTER], "w13_weight", "w1", expert)
        experts.weight_loader(experts.w13_weight, w13[expert, INTER:], "w13_weight", "w3", expert)
        experts.weight_loader(experts.w2_weight, w2[expert], "w2_weight", "w2", expert)


def _fresh(seed: int, backend: str = "FLASHINFER_TRTLLM", **kwargs) -> _Experts:
    """What a cold start of the checkpoint gives: load, then post-load processing."""
    experts = _Experts(_Method(backend), **kwargs)
    _load_experts(experts, *_checkpoint(seed))
    experts.quant_method.process_weights_after_loading(experts)
    return experts


def _assert_same_experts(actual: _Experts, expected: _Experts) -> None:
    assert torch.equal(actual.w13_weight, expected.w13_weight)
    assert torch.equal(actual.w2_weight, expected.w2_weight)


class _Engine:
    def __init__(self, items):
        self._items = items

    def receive_weights(self, in_row_blocks=None):
        yield from self._items

    def receive_weights_direct(self, param_views):
        for name, tensor in self._items:
            param_views.get(name).copy_(tensor)
        return {"params_loaded": len(self._items)}


@pytest.fixture
def receiver(monkeypatch):
    source = ast.parse(_RECEIVER.read_text())
    # The receiver's definitions, without importing the vLLM / NCCL package around them.
    source.body = [node for node in source.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    source.body.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
    namespace = {
        **{name: value for name, value in vars(evidence).items() if name.startswith("maybe_")},
        "__name__": __name__,
        "torch": torch,
        "logger": logging.getLogger(__name__),
        "os": os,
        "time": time,
        "_tensor_l2_sq": tensor_l2_sq,
    }
    ast.fix_missing_locations(source)
    exec(compile(source, str(_RECEIVER), "exec"), namespace)

    spec = importlib.util.spec_from_file_location("arctic_platform.inference.server.weight_sync.utils", _UTILS)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    oracle = ModuleType("vllm.model_executor.layers.fused_moe.oracle.unquantized")
    oracle.convert_to_unquantized_kernel_format = lambda backend, moe_config, w13, w2, layer=None: _kernel_layout(
        w13, w2
    )
    linear = ModuleType("vllm.model_executor.layers.linear")
    linear.QKVParallelLinear = type("QKVParallelLinear", (nn.Module,), {})
    linear.MergedColumnParallelLinear = type("MergedColumnParallelLinear", (nn.Module,), {})
    for module in (utils, oracle, linear):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return SimpleNamespace(**namespace)


def _worker(receiver, model):
    worker = receiver.WeightSyncExtension()
    worker.device = torch.device("cpu")
    worker.model_config = SimpleNamespace(dtype=torch.bfloat16, quantization=None)
    worker.model_runner = SimpleNamespace(model=model)
    return worker


def _sync_through_loader(receiver, model: _Model, seed: int):
    w13, w2 = _checkpoint(seed)
    experts = model.layers[0].mlp.experts
    with receiver._ExpertKernelLayouts(model, "cpu") as layouts:
        _load_experts(experts, w13, w2)
    return layouts


def test_the_bug_scrambles_experts_while_sums_of_squares_match():
    experts = _fresh(seed=0)
    _load_experts(experts, *_checkpoint(1))

    expected = _fresh(seed=1)
    assert not torch.equal(experts.w13_weight, expected.w13_weight)
    assert tensor_l2_sq(experts.w13_weight) == tensor_l2_sq(expected.w13_weight)
    assert tensor_l2_sq(experts.w2_weight) == tensor_l2_sq(expected.w2_weight)


def test_syncs_match_a_fresh_load_in_place_and_repeat_without_permuting_twice(receiver):
    model = _Model(_fresh(seed=0))
    experts = model.layers[0].mlp.experts
    addresses = (experts.w13_weight.data_ptr(), experts.w2_weight.data_ptr())

    for seed in (1, 1, 2):
        _sync_through_loader(receiver, model, seed)
        _assert_same_experts(experts, _fresh(seed))
    assert (experts.w13_weight.data_ptr(), experts.w2_weight.data_ptr()) == addresses


@pytest.mark.parametrize("backend", ["FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "FLASHINFER_CUTEDSL", "AITER"])
def test_every_backend_whose_layout_the_receiver_redoes_matches_a_fresh_load(receiver, backend):
    model = _Model(_fresh(seed=0, backend=backend))

    layouts = _sync_through_loader(receiver, model, seed=1)

    assert layouts.relaid_out == 1
    _assert_same_experts(model.layers[0].mlp.experts, _fresh(seed=1, backend=backend))


def test_loaders_are_restored_after_a_sync_and_after_a_failed_one(receiver):
    model = _Model(_fresh(seed=0))
    experts = model.layers[0].mlp.experts
    _sync_through_loader(receiver, model, seed=1)
    with pytest.raises(ValueError, match="receive failed"):
        with receiver._ExpertKernelLayouts(model, "cpu"):
            raise ValueError("receive failed")

    assert "weight_loader" not in experts.__dict__
    assert experts.w13_weight.weight_loader == experts.weight_loader
    assert experts.w2_weight.weight_loader == experts.weight_loader


def test_batched_fused_sync_in_expert_blocks_matches_a_fresh_load(receiver):
    model = _Model(_fresh(seed=0))
    w13, w2 = _checkpoint(3)
    engine = _Engine(
        [
            (f"{PREFIX}.w13_weight", w13[:2]),
            (f"{PREFIX}.w13_weight", w13[2:]),
            (f"{PREFIX}.w2_weight", w2),
        ]
    )

    loaded, *_ = _worker(receiver, model)._load_batched(model, engine)

    assert loaded == 2
    _assert_same_experts(model.layers[0].mlp.experts, _fresh(seed=3))


def test_expert_parallel_sync_redoes_the_layout_of_local_experts_only(receiver):
    model = _Model(_fresh(seed=0, first=2, local=2))
    w13, w2 = _checkpoint(4)
    engine = _Engine([(f"{PREFIX}.w13_weight", w13), (f"{PREFIX}.w2_weight", w2)])

    _worker(receiver, model)._load_batched(model, engine)

    _assert_same_experts(model.layers[0].mlp.experts, _fresh(seed=4, first=2, local=2))


@pytest.mark.parametrize("path", ["direct", "direct_zero_copy"])
def test_whole_parameter_writes_match_a_fresh_load(receiver, path):
    model = _Model(_fresh(seed=0))
    w13, w2 = _checkpoint(5)
    engine = _Engine([(f"{PREFIX}.w13_weight", w13), (f"{PREFIX}.w2_weight", w2)])

    getattr(_worker(receiver, model), f"_load_{path}")(model, engine)

    _assert_same_experts(model.layers[0].mlp.experts, _fresh(seed=5))


def _nccl_worker(receiver, monkeypatch, model, engine):
    """A TP=1 rank-0 receiver on CPU whose NCCL broadcast engine is *engine*."""
    parallel_state = ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 1
    parallel_state.get_world_group = lambda: SimpleNamespace(rank=0)
    monkeypatch.setitem(sys.modules, parallel_state.__name__, parallel_state)
    for name, value in (
        ("reset_peak_memory_stats", None), ("mem_get_info", (0, 0)), ("memory_allocated", 0), ("memory_reserved", 0)
    ):
        monkeypatch.setattr(torch.cuda, name, lambda *args, value=value: value)
    worker = _worker(receiver, model)
    worker._get_or_create_broadcast_engine = lambda *args: engine
    worker._build_result = lambda start, mem_before, path, loaded: {"path": path, "loaded": loaded}
    return worker


@pytest.mark.parametrize("weight_format", ["vllm", "hf"])
def test_a_verified_broadcast_sync_redoes_the_layout_after_the_verifier(receiver, monkeypatch, weight_format):
    """The verifier compares each destination with the checkpoint-layout bytes the loaders wrote, so the layout is
    redone after it finishes; redoing it first reads as a change after verification."""
    monkeypatch.setenv(evidence.VERIFY_ENV, "1")
    model = _Model(_fresh(seed=0))
    w13, w2 = _checkpoint(8)
    engine = _Engine([(f"{PREFIX}.w13_weight", w13), (f"{PREFIX}.w2_weight", w2)])
    worker = _nccl_worker(receiver, monkeypatch, model, engine)

    result = worker.sync_weights_broadcast("127.0.0.1", 1234, 0, 2, weight_format=weight_format)

    verification = result["weight_sync_verification"]
    assert verification["changed_after_verification"] == []
    assert verification["destinations"] == {
        f"{PREFIX}.{key}": {"uncovered": 0, "mismatched": 0} for key in ("w13_weight", "w2_weight")
    }
    _assert_same_experts(model.layers[0].mlp.experts, _fresh(seed=8))


@pytest.mark.parametrize("weight_format", ["vllm", "hf"])
def test_a_broadcast_sync_that_omits_the_experts_leaves_them_alone(receiver, monkeypatch, weight_format):
    """Nothing makes the sender send every expert, and redoing the layout of experts a sync did not write would
    permute them a second time."""
    model = _Model(_fresh(seed=0))
    model.norm = nn.Module()
    model.norm.weight = nn.Parameter(torch.zeros(HIDDEN, dtype=torch.bfloat16), requires_grad=False)
    norm = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(10)).to(torch.bfloat16)
    worker = _nccl_worker(receiver, monkeypatch, model, _Engine([("norm.weight", norm)]))

    worker.sync_weights_broadcast("127.0.0.1", 1234, 0, 2, weight_format=weight_format)

    assert torch.equal(model.norm.weight, norm)
    _assert_same_experts(model.layers[0].mlp.experts, _fresh(seed=0))


@pytest.mark.parametrize(
    "weight_format, sent, unwritten",
    [
        ("vllm", lambda w13, w2: [("w13_weight", w13)], lambda experts: experts.w2_weight),
        ("hf", lambda w13, w2: [("w13_weight", w13)], lambda experts: experts.w2_weight),
        ("hf", lambda w13, w2: [("w13_weight", w13[:2]), ("w2_weight", w2)], lambda experts: experts.w13_weight[2:]),
    ],
    ids=["vllm-missing-w2", "hf-missing-w2", "hf-missing-experts"],
)
def test_a_broadcast_sync_that_writes_part_of_a_layer_fails_before_the_redo(
    receiver, monkeypatch, weight_format, sent, unwritten
):
    """A missing shard passes the transfer checksum, which covers only what was sent."""
    model = _Model(_fresh(seed=0))
    items = [(f"{PREFIX}.{key}", tensor) for key, tensor in sent(*_checkpoint(11))]
    worker = _nccl_worker(receiver, monkeypatch, model, _Engine(items))

    with pytest.raises(RuntimeError, match="rewrote only some local experts"):
        worker.sync_weights_broadcast("127.0.0.1", 1234, 0, 2, weight_format=weight_format)

    assert torch.equal(unwritten(model.layers[0].mlp.experts), unwritten(_fresh(seed=0)))


def _placed_by_eplb(experts: _Experts, redundant: int) -> _Experts:
    experts.moe_config = SimpleNamespace(
        is_act_and_mul=True,
        num_experts=EXPERTS + redundant,
        num_logical_experts=EXPERTS,
        moe_parallel_config=SimpleNamespace(enable_eplb=True),
    )
    return experts


@pytest.mark.parametrize("redundant", [2, 0], ids=["redundant-slots", "no-redundant-slots"])
def test_a_sync_into_experts_placed_by_eplb_is_refused_before_anything_is_written(receiver, redundant):
    """vLLM sizes the experts by physical slots, replicas included, and EPLB moves experts between them, while a sync
    places checkpoint experts by their initial slots, so it cannot rewrite every local slot before the redo."""
    experts = _placed_by_eplb(_fresh(seed=0), redundant)
    model = _Model(experts)
    w13, w2 = _checkpoint(9)
    engine = _Engine([(f"{PREFIX}.w13_weight", w13), (f"{PREFIX}.w2_weight", w2)])

    with pytest.raises(RuntimeError, match=rf"does not support EPLB.*{redundant} redundant expert slot.*Nothing was"):
        _worker(receiver, model)._load_batched(model, engine)

    _assert_same_experts(experts, _fresh(seed=0))
    assert "weight_loader" not in experts.__dict__


@pytest.mark.parametrize("sync", ["sync_weights", "sync_weights_broadcast"])
def test_the_engine_setup_refuses_eplb_before_joining_the_nccl_group(receiver, monkeypatch, sync):
    model = _Model(_placed_by_eplb(_fresh(seed=0), redundant=2))
    worker = _nccl_worker(receiver, monkeypatch, model, engine=None)
    worker._get_or_create_engine = lambda *args, **kwargs: pytest.fail("joined the point-to-point group")
    worker._get_or_create_broadcast_engine = lambda *args: pytest.fail("joined the broadcast group")

    with pytest.raises(RuntimeError, match="does not support EPLB"):
        getattr(worker, sync)("127.0.0.1", 1234, 0, 2, engine_only=True)


def test_a_partial_sync_fails_instead_of_permuting_stale_rows_twice(receiver):
    model = _Model(_fresh(seed=0))
    experts = model.layers[0].mlp.experts
    w13, w2 = _checkpoint(6)

    with pytest.raises(RuntimeError, match=r"only some local experts.*w2_weight w2 0/4"):
        with receiver._ExpertKernelLayouts(model, "cpu"):
            for expert in range(EXPERTS):
                experts.weight_loader(experts.w13_weight, w13[expert, :INTER], "w13_weight", "w1", expert)
                experts.weight_loader(experts.w13_weight, w13[expert, INTER:], "w13_weight", "w3", expert)
    assert torch.equal(experts.w2_weight, _fresh(seed=0).w2_weight)


@pytest.mark.parametrize(
    "method",
    [
        _Method("MOONEP"),
        _Method("CPU"),
        _Method("FLASHINFER_TRTLLM", fp8=True),
        _Method("FLASHINFER_MOE_EP_CUTEDSL", fp8=True),
    ],
    ids=["moonep", "cpu", "fp8-flashinfer-trtllm", "fp8-flashinfer-moe-ep-cutedsl"],
)
def test_writing_experts_the_receiver_cannot_relay_out_fails(receiver, method):
    experts = _Experts(method)
    model = _Model(experts)

    with pytest.raises(RuntimeError, match="cannot redo.*moe_backend='triton'"):
        _sync_through_loader(receiver, model, seed=1)
    with pytest.raises(RuntimeError, match="Streamed CUDA IPC weight sync cannot redo"):
        receiver._ExpertKernelLayouts(model, "cpu").refuse("Streamed CUDA IPC")


@pytest.mark.parametrize("backend", ["TRITON", "BATCHED_TRITON"])
def test_backends_that_keep_the_checkpoint_layout_are_left_alone(receiver, backend):
    experts = _Experts(_Method(backend))
    model = _Model(experts)
    w13, w2 = _checkpoint(7)

    with receiver._ExpertKernelLayouts(model, "cpu") as layouts:
        _load_experts(experts, w13, w2)
    receiver._ExpertKernelLayouts(model, "cpu").refuse("Streamed CUDA IPC")

    assert layouts.relaid_out == 0
    assert torch.equal(experts.w13_weight, w13) and torch.equal(experts.w2_weight, w2)


def test_validation_catches_post_load_processing_that_did_not_run(receiver):
    model = _Model(_fresh(seed=0))
    model.layers[0].mlp.experts.quant_method.converts = False

    with pytest.raises(RuntimeError, match="does not hold the FLASHINFER_TRTLLM kernel layout"):
        _sync_through_loader(receiver, model, seed=1)


@pytest.fixture
def check(receiver, monkeypatch):
    """The single-GPU check, finding the receiver above where it finds it in a vLLM worker."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # the check sets it on import
    spec = importlib.util.spec_from_file_location("expert_layout_after_sync", _CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, module.RECEIVER, receiver)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    return module


def test_the_gpu_check_counts_relaid_out_layers_and_changed_bytes(receiver, check):
    model = _Model(_fresh(seed=0))
    worker = _worker(receiver, model)
    w13, w2 = _checkpoint(0)
    worker._layout_test_wire = {f"{PREFIX}.w13_weight": w13, f"{PREFIX}.w2_weight": w2}
    exit_layouts = receiver._ExpertKernelLayouts.__exit__
    before = check._worker_checksums(worker)

    def sync(eps):
        relaid_out = check._worker_sync(worker, eps, 0)["relaid_out"]
        return relaid_out, check._changed(before, check._worker_checksums(worker))

    assert sync(0.0) == (1, {"w13_weight": 0, "w2_weight": 0})
    assert sync(0.02) == (1, {"w13_weight": 1, "w2_weight": 1})
    assert sync(0.0) == (1, {"w13_weight": 0, "w2_weight": 0})
    assert check._worker_disable_relayout(worker)
    assert sync(0.0) == (0, {"w13_weight": 1, "w2_weight": 1})
    assert receiver._ExpertKernelLayouts.__exit__ is exit_layouts


def test_the_gpu_check_checksums_see_experts_move_across_chunks(check, monkeypatch):
    monkeypatch.setattr(check, "CHECKSUM_BYTES", 100)
    experts = _fresh(seed=0)
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=_Model(experts)))
    before = check._worker_checksums(worker)

    experts.w2_weight.data.copy_(experts.w2_weight.data.roll(1, dims=0))

    assert len(before[f"{PREFIX}.w2_weight"]) == 2
    assert check._changed(before, check._worker_checksums(worker)) == {"w13_weight": 0, "w2_weight": 1}


_STEPS = ("identity", "perturbed", "restored", "restored_again")


def _check_report(**changes) -> dict:
    """A passing report of the single-GPU check on a deterministic backend with 40 MoE layers, then *changes*."""
    report = {
        "backend": "FLASHINFER_TRTLLM",
        "relayout": True,
        "expert_layers": 40,
        "baseline": {"mean_prompt_logprob": -1.2859},
        "baseline_repeat_max_abs_diff_vs_baseline": 0.0,
    }
    for step in _STEPS:
        moved = 40 if step == "perturbed" else 0
        report[f"{step}_sync"] = {"loaded": 80, "relaid_out": 40}
        report[f"{step}_changed"] = {"w13_weight": moved, "w2_weight": moved}
        report[step] = {"mean_prompt_logprob": -1.2823 if moved else -1.2859}
        report[f"{step}_max_abs_diff_vs_baseline"] = 0.7408 if moved else 0.0
    return {**report, **changes}


_PER_TOKEN, _BYTES = "per-token prompt log-probs", "expert bytes and mean prompt log-prob"
# FlashInfer CUTLASS: the same weights score up to ~1 nat apart per token, and within 0.01 on the mean.
_NOISY = {
    "backend": "FLASHINFER_CUTLASS",
    "baseline_repeat_max_abs_diff_vs_baseline": 0.83,
    "identity_max_abs_diff_vs_baseline": 0.58,
    "restored_max_abs_diff_vs_baseline": 0.95,
    "identity": {"mean_prompt_logprob": -1.2893},
}
_SCRAMBLED = {"identity_changed": {"w13_weight": 40, "w2_weight": 0}, "identity": {"mean_prompt_logprob": -8.3}}
_NOT_RELAID = {f"{step}_sync": {"loaded": 80, "relaid_out": 0} for step in _STEPS}


@pytest.mark.parametrize(
    "changes, judged_by, failures",
    [
        ({}, _PER_TOKEN, []),
        ({"identity_max_abs_diff_vs_baseline": 0.06}, _PER_TOKEN, ["identity prompt log-probs moved 0.0600"]),
        ({"perturbed_max_abs_diff_vs_baseline": 0.04}, _PER_TOKEN, ["perturbed sync did not change the outputs"]),
        (_NOISY, _BYTES, []),
        (
            {**_NOISY, **_SCRAMBLED},
            _BYTES,
            [
                "identity sync changed expert bytes: {'w13_weight': 40, 'w2_weight': 0}",
                "identity mean prompt log-prob moved 7.0141",
            ],
        ),
        (
            {**_NOISY, "perturbed_changed": {"w13_weight": 40, "w2_weight": 39}},
            _BYTES,
            ["perturbed sync did not change every expert weight: {'w13_weight': 40, 'w2_weight': 39}"],
        ),
        (
            {"restored_sync": {"loaded": 80, "relaid_out": 39}},
            _PER_TOKEN,
            ["restored sync re-laid out 39 routed-expert layer(s), expected 40"],
        ),
        ({"backend": "TRITON", **_NOT_RELAID}, _PER_TOKEN, []),
        ({"relayout": False, **_NOT_RELAID}, _PER_TOKEN, []),
    ],
    ids=[
        "deterministic",
        "deterministic-token-moved",
        "deterministic-perturbation-invisible",
        "noisy",
        "noisy-scrambled",
        "noisy-perturbation-missed-a-layer",
        "a-layer-not-relaid-out",
        "triton-keeps-its-layout",
        "relayout-disabled",
    ],
)
def test_the_gpu_check_holds_only_a_deterministic_backend_to_per_token_log_probs(check, changes, judged_by, failures):
    assert check._judge(_check_report(**changes), tolerance=0.05) == (judged_by, failures)
