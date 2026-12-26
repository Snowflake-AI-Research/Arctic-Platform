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

"""SFT as planned calls (``execute_calls``) against a dense reference, on a tiny float64 HF model (CPU).

The reference calls ``run_sft_pipeline`` once per row chunk, on the unpacked rows. ``sft_ce`` matches it for any
partition. ``sft`` backpropagates the request's token mean, so its reference is one call over every row.
"""

import pytest
import torch

from arctic_platform.common.call_plan import CALL_PLAN_KEY
from arctic_platform.common.call_plan import CallPlanSettings
from arctic_platform.common.call_plan import plan_request_calls
from arctic_platform.common.call_plan import settings_for_loss
from arctic_platform.common.utils.batch import _split_batch
from arctic_platform.common.utils.batch import combine_metric_microbatches
from arctic_platform.common.utils.batch import combine_metric_shards
from arctic_platform.common.utils.batch import split_dict
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors.execute import execute_calls
from arctic_platform.sft.processor import run_sft_pipeline
from arctic_platform.sft.processor import sft_batching_callback
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close

VOCAB = 32
PAD = 0
# HF's causal-LM loss and sft_ce both upcast the float64 logits to float32, so the planned calls and the reference
# agree to float32 rounding of the CE, not to float64; a wrong scale or a cross-row target is orders larger.
ATOL = 1e-6
LENGTHS = (7, 3, 9, 5, 4, 8)
PROMPTS = (2, 1, 3, 1, 2, 4)


def _model():
    from transformers import Qwen3Config
    from transformers import Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="sdpa",
    )
    set_seed(0)
    return Qwen3ForCausalLM(config).double()


class Engine:
    def __init__(self):
        self.module = _model()
        self.boundaries: list[bool] = []
        self.backwards = 0
        self.forwards = 0

    def __call__(self, **kwargs):
        self.forwards += 1
        return self.module(**kwargs)

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def backward(self, loss, scale_wrt_gas=False):
        assert scale_wrt_gas is False
        self.backwards += 1
        loss.backward()

    def set_gradient_accumulation_boundary(self, boundary):
        self.boundaries.append(bool(boundary))

    def grads(self):
        return {name: p.grad.clone() for name, p in self.module.named_parameters() if p.grad is not None}


def _rows(lengths, prompts, seed=1):
    """Right-padded SFT rows: ``labels`` copy the tokens after a masked prompt of ``prompts[r]`` tokens."""
    generator = torch.Generator().manual_seed(seed)
    width = max(lengths)
    ids = torch.full((len(lengths), width), PAD)
    labels = torch.full((len(lengths), width), -100)
    mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for row, (length, prompt) in enumerate(zip(lengths, prompts)):
        ids[row, :length] = torch.randint(1, VOCAB, (length,), generator=generator)
        mask[row, :length] = 1
        labels[row, prompt:length] = ids[row, prompt:length]
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def _cat(microbatches):
    """Right-pad microbatches of different widths to one ``[B, S]`` batch."""
    width = max(int(mb["input_ids"].shape[1]) for mb in microbatches)
    fills = {"input_ids": PAD, "labels": -100, "attention_mask": 0}
    return {
        key: torch.cat(
            [torch.nn.functional.pad(mb[key], (0, width - mb[key].shape[1]), value=fill) for mb in microbatches]
        )
        for key, fill in fills.items()
    }


def _request(batch, loss_fn, config=None, **meta):
    return {
        "batch": batch,
        "meta": {"pad_token_id": PAD, **meta},
        "processing": {"loss_fn": loss_fn, "config": config or {}},
    }


def _dense_reference(chunks, loss_fn, config=None, backward=True):
    """The dense reference loop: one ``run_sft_pipeline`` call per chunk on the unpacked rows."""
    engine = Engine()
    meta = {"pad_token_id": PAD}
    if loss_fn == "sft_ce":
        targets = sum(int((chunk["labels"][:, 1:] != -100).sum()) for chunk in chunks)
        meta.update(global_num_tokens=targets, dp_size=1)
    processing = {"loss_fn": loss_fn, "config": config or {}}
    metrics = [
        run_sft_pipeline(engine, dict(chunk), dict(meta), processing, "cpu", backward=backward)["metrics"]
        for chunk in chunks
    ]
    return engine, combine_metric_shards([combine_metric_microbatches(metrics)])["loss"]


def _planned(request, num_workers=1, budget=None, gas=3, prefix_sharing=False, backward=True):
    """The server's batching callback, DP cut and plan, then each rank's ``execute_calls``."""
    request = dict(request)
    sft_batching_callback(request)
    settings = CallPlanSettings(
        gradient_accumulation_steps=gas, max_tokens_per_mb=budget, prefix_sharing=prefix_sharing
    )
    plan = settings_for_loss(settings, resolve_loss(request["processing"]["loss_fn"]))
    shards, _ = _split_batch(request, num_workers, call_plan=plan)
    engines, results, plans = [], [], []
    for shard in shards:
        calls = shard.pop(CALL_PLAN_KEY)
        engine = Engine()
        results.append(
            execute_calls(
                engine,
                shard["batch"],
                dict(shard["meta"]),
                shard["processing"],
                calls,
                backward=backward,
                device="cpu",
                budgeted=budget is not None,
            )
        )
        engines.append(engine)
        plans.append(calls)
    loss = combine_metric_shards([result["metrics"] for result in results])["loss"]
    return engines, loss, plans, request


def _assert_dp_grads(engines, reference):
    """DeepSpeed averages the ranks' gradients."""
    want = reference.grads()
    grads = [engine.grads() for engine in engines]
    assert all(g.keys() == want.keys() for g in grads)
    for name in want:
        torch_assert_close(sum(g[name] for g in grads) / len(grads), want[name], atol=ATOL, rtol=0, msg=name)


@pytest.mark.parametrize("budget", [None, 12])
@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_a_dict_request_matches_its_dense_reference(loss_fn, budget):
    batch = _rows(LENGTHS, PROMPTS)
    chunks = [batch] if loss_fn == "sft" else split_dict(batch, 3)
    reference, want_loss = _dense_reference(chunks, loss_fn)
    engines, loss, plans, _ = _planned(_request(batch, loss_fn), budget=budget)
    assert len(plans[0]) > 1
    assert engines[0].boundaries == [False] * (len(plans[0]) - 1) + [True]
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


@pytest.mark.parametrize("budget, gas", [(None, 1), (None, 3), (9, 3), (20, 2)])
def test_sft_trains_the_request_token_mean_however_the_calls_are_cut(budget, gas):
    batch = _rows(LENGTHS, PROMPTS)
    one_call, _ = _dense_reference([batch], "sft")
    engines, _, plans, _ = _planned(_request(batch, "sft"), budget=budget, gas=gas)
    assert len(plans[0]) == gas or budget is not None
    _assert_dp_grads(engines, one_call)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_a_microbatch_list_is_concatenated_and_replanned(loss_fn):
    microbatches = [_rows((7, 3, 9), (2, 1, 3)), _rows((5, 4), (1, 2), seed=2)]
    chunks = [_cat(microbatches)] if loss_fn == "sft" else microbatches
    reference, want_loss = _dense_reference(chunks, loss_fn)
    engines, loss, plans, request = _planned(_request(microbatches, loss_fn, gas_microbatches=True), budget=12)
    assert isinstance(request["batch"], dict) and "gas_microbatches" not in request["meta"]
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_dp_shards_with_padding_calls_and_a_row_without_targets_match_one_rank(loss_fn):
    batch = _rows((9, 9, 4, 5, 4), (3, 2, 4, 1, 2))
    reference, want_loss = _dense_reference([batch], loss_fn)
    # Arrival order cuts rows (9, 9, 4) and (5, 4); the third row has no targets. Calls of at most 9 tokens give the
    # first rank three calls and the second fewer real ones, padded to three.
    request = _request(batch, loss_fn, balance_batch=False)
    engines, loss, plans, request = _planned(request, num_workers=2, budget=9, gas=1)
    assert int(request["batch"]["input_ids"].shape[0]) == 5
    assert len(plans[0]) == len(plans[1])
    assert any(call.is_padding for plan in plans for call in plan)
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


def _packed(documents, width, marks):
    """Sample-packed rows: each row concatenates its documents, marked by ``position_ids`` that restart at each one,
    a segment-id ``attention_mask``, or both."""
    rows = {"input_ids": [], "labels": [], "position_ids": [], "attention_mask": []}
    for docs in documents:
        ids = torch.full((width,), PAD)
        labels = torch.full((width,), -100)
        positions = torch.zeros(width, dtype=torch.long)
        segments = torch.zeros(width, dtype=torch.long)
        at = 0
        for segment, (doc_ids, doc_labels) in enumerate(docs, start=1):
            n = int(doc_ids.numel())
            ids[at : at + n], labels[at : at + n] = doc_ids, doc_labels
            positions[at : at + n] = torch.arange(n)
            segments[at : at + n] = segment
            at += n
        for key, value in zip(rows, (ids, labels, positions, segments)):
            rows[key].append(value)
    batch = {key: torch.stack(values) for key, values in rows.items()}
    if marks == "positions":
        batch.pop("attention_mask")
    elif marks == "segments":
        batch.pop("position_ids")
    return batch


@pytest.mark.parametrize("flag", [{"sample_packing": True}, {"sample_packing": False}, {}])
@pytest.mark.parametrize("marks", ["positions", "segments", "both"])
@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_sample_packed_rows_train_as_their_documents_whatever_the_flag(loss_fn, marks, flag):
    docs = _rows((5, 3, 4, 6), (1, 1, 2, 1))
    split = [(docs["input_ids"][r, :n], docs["labels"][r, :n]) for r, n in enumerate((5, 3, 4, 6))]
    packed = _packed([split[:2], split[2:]], width=12, marks=marks)
    reference, want_loss = _dense_reference([docs] if loss_fn == "sft" else split_dict(docs, 2), loss_fn)
    engines, loss, _, request = _planned(_request(packed, loss_fn, **flag), budget=12)
    assert int(request["batch"]["input_ids"].shape[0]) == 4
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


def test_hidden_state_sft_ce_matches_the_full_logits_loop():
    batch = _rows(LENGTHS, PROMPTS)
    reference, want_loss = _dense_reference(split_dict(batch, 3), "sft_ce")
    config = {"logits_optimization": "compute", "logits_optimization_peak_mem_size_in_gib": 1e-6}
    engines, loss, plans, _ = _planned(_request(batch, "sft_ce", config=config), budget=12)
    assert len(plans[0]) > 1
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_forward_only_reports_the_dense_reference_loss_and_runs_no_backward(loss_fn):
    batch = _rows(LENGTHS, PROMPTS)
    _, want_loss = _dense_reference(split_dict(batch, 3), loss_fn, backward=False)
    engines, loss, _, _ = _planned(_request(batch, loss_fn), budget=12, backward=False)
    assert engines[0].backwards == 0 and not engines[0].grads()
    assert loss == pytest.approx(want_loss, abs=ATOL)


@pytest.mark.parametrize("mask_key", ["loss_mask", "assistant_mask"])
def test_the_loss_mask_that_would_share_an_sft_requests_prefixes_is_refused(mask_key):
    batch = _rows((9, 9, 9, 8), (4, 4, 4, 4))
    batch["input_ids"][1, :6] = batch["input_ids"][0, :6]
    batch["labels"][1, 4:9] = batch["input_ids"][1, 4:9]
    batch["prompt_group_ids"] = torch.tensor([0, 0, 1, 2])
    batch[mask_key] = (batch["labels"] != -100).long()
    settings = CallPlanSettings(max_tokens_per_mb=40, prefix_sharing=True)
    (calls,) = plan_request_calls([batch], {"pad_token_id": PAD}, settings)
    assert any(call.has_sharing for call in calls)
    with pytest.raises(ValueError, match=f"must not carry '{mask_key}'"):
        sft_batching_callback(_request(batch, "sft"))


@pytest.mark.parametrize(
    "short_documents, floor, refused",
    [(16, 0, True), (16, None, False), (8, 0, False)],
    ids=["past-both-bounds", "under-the-cell-floor", "under-the-growth-bound"],
)
def test_a_packed_request_is_refused_only_past_both_padding_bounds(monkeypatch, short_documents, floor, refused):
    from arctic_platform.sft import processor

    if floor is not None:
        monkeypatch.setattr(processor, "PADDED_CELLS_FLOOR", floor)
    long_document = (torch.arange(1, 33), torch.arange(1, 33))
    short = (torch.tensor([5, 6]), torch.tensor([5, 6]))
    request = _request(_packed([[long_document], [short] * short_documents], 32, "positions"), "sft")
    if not refused:
        sft_batching_callback(request)
        assert request["batch"]["input_ids"].shape == (1 + short_documents, 32)
        return
    with pytest.raises(ValueError, match="17 x 32 = 544 cells, 8.5x the 64 it arrived as"):
        sft_batching_callback(request)


def test_prompt_group_ids_without_a_loss_mask_never_share_an_sft_request():
    batch = _rows((9, 9, 9, 8), (4, 4, 4, 4))
    batch["input_ids"][1, :6] = batch["input_ids"][0, :6]
    reference, _, _, _ = _planned(_request({key: value.clone() for key, value in batch.items()}, "sft"), budget=40)
    batch["prompt_group_ids"] = torch.tensor([0, 0, 1, 2])
    engines, _, plans, _ = _planned(_request(batch, "sft"), budget=40, prefix_sharing=True)
    assert not any(call.has_sharing for shard in plans for call in shard)
    _assert_dp_grads(engines, reference[0])


def test_the_batching_callback_refuses_zorro_train_enable_before_dispatch():
    with pytest.raises(ValueError, match="got zorro_train_enable=True"):
        sft_batching_callback(_request(_rows(LENGTHS, PROMPTS), "sft", zorro_train_enable=True))


def test_the_batching_callback_refuses_logit_aligned_labels():
    with pytest.raises(ValueError, match="got labels_are_shifted=True"):
        sft_batching_callback(_request(_rows(LENGTHS, PROMPTS), "sft", labels_are_shifted=True))


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_a_request_count_below_a_calls_targets_is_refused_before_any_forward(loss_fn):
    batch = _rows(LENGTHS, PROMPTS)
    meta = {"pad_token_id": PAD, "global_num_tokens": 0, "dp_size": 1}
    (calls,) = plan_request_calls([batch], meta, CallPlanSettings(max_tokens_per_mb=12))
    engine = Engine()
    with pytest.raises(ValueError, match="targets but its request's global_num_tokens is 0"):
        execute_calls(engine, batch, meta, {"loss_fn": loss_fn}, calls, backward=True, device="cpu", budgeted=True)
    assert engine.forwards == 0


def test_a_request_without_the_servers_envelope_is_refused():
    with pytest.raises(ValueError, match="got keys \\['attention_mask', 'input_ids', 'labels', 'processing'\\]"):
        sft_batching_callback({**_rows((3,), (1,)), "processing": {"loss_fn": "sft"}})


def test_an_unmasked_row_start_is_refused_before_any_backward():
    batch = _rows(LENGTHS, PROMPTS)
    batch["labels"][1, 0] = batch["input_ids"][1, 0]
    meta = {"pad_token_id": PAD, "global_num_tokens": 30, "dp_size": 1}
    (calls,) = plan_request_calls([batch], meta, CallPlanSettings(max_tokens_per_mb=12))
    engine = Engine()
    with pytest.raises(ValueError, match="unmasked label at the first token of 1 of"):
        execute_calls(engine, batch, meta, {"loss_fn": "sft"}, calls, backward=True, device="cpu", budgeted=True)
    assert engine.forwards == 0


def test_the_batching_callback_makes_one_masked_row_per_document():
    first = {
        "input_ids": torch.tensor([[5, 6, 7, 8, 9, 0]]),
        "labels": torch.tensor([[5, 6, 7, 8, 9, -100]]),
        "position_ids": torch.tensor([[0, 1, 0, 1, 2, 0]]),
    }
    second = {
        "input_ids": torch.tensor([[3, 4, 0]]),
        "labels": torch.tensor([[-100, 4, -100]]),
        "attention_mask": torch.tensor([[1, 1, 0]]),
    }
    request = _request([first, second], "sft", sample_packing=True, gas_microbatches=True)
    sft_batching_callback(request)
    batch, meta = request["batch"], request["meta"]
    torch_assert_close(batch["input_ids"], torch.tensor([[5, 6, 0], [7, 8, 9], [3, 4, 0]]), atol=0, rtol=0)
    torch_assert_close(batch["labels"], torch.tensor([[-100, 6, -100], [-100, 8, 9], [-100, 4, -100]]), atol=0, rtol=0)
    torch_assert_close(batch["attention_mask"], torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 0]]), atol=0, rtol=0)
    assert "position_ids" not in batch
    assert meta["global_num_tokens"] == 4
    assert "sample_packing" not in meta and "gas_microbatches" not in meta


@pytest.mark.parametrize("batch_kind", ["list", "zorro"])
def test_the_worker_refuses_sft_off_the_planned_path(batch_kind):
    pytest.importorskip("ray")
    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)
    worker._accumulation_broken = None
    worker._device = torch.device("cpu")
    worker.rank = 0
    worker.sp_size = 1
    batch = _rows(LENGTHS, PROMPTS)
    meta = {"pad_token_id": PAD}
    if batch_kind == "list":
        batch = [batch]
    else:
        meta["zorro_train_enable"] = True
    request = {"batch": batch, "meta": meta, "processing": {"loss_fn": "sft"}}
    with pytest.raises(ValueError, match="'sft' runs its own model calls"):
        worker._forward_maybe_backward(request, backward=True)


def test_a_request_with_as_many_rows_as_workers_keeps_its_rows_without_targets():
    batch = _rows((7, 4, 5), (2, 4, 5))
    reference, _ = _dense_reference([batch], "sft")
    engines, _, _, request = _planned(_request(batch, "sft", balance_batch=False), num_workers=3)
    assert int(request["batch"]["input_ids"].shape[0]) == 3
    assert request["meta"]["global_num_tokens"] == 5
    _assert_dp_grads(engines, reference)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_a_request_without_targets_trains_nothing(loss_fn):
    batch = _rows((5, 3), (5, 3))
    engines, loss, _, request = _planned(_request(batch, loss_fn), budget=5)
    assert request["meta"]["global_num_tokens"] == 0
    grads = engines[0].grads()
    assert grads and all(not grad.any() for grad in grads.values())
    assert loss == 0.0


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_unmasked_first_labels_train_as_their_dense_reference(loss_fn):
    batch = _rows(LENGTHS, PROMPTS)
    batch["labels"] = torch.where(batch["attention_mask"] != 0, batch["input_ids"], -100)
    reference, want_loss = _dense_reference([batch] if loss_fn == "sft" else split_dict(batch, 3), loss_fn)
    engines, loss, _, request = _planned(_request(batch, loss_fn), budget=12)
    assert bool((request["batch"]["labels"][:, 0] == -100).all())
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


@pytest.mark.parametrize("lengths", [(5, 3), (1,)])
def test_a_zero_target_sft_call_stays_on_the_graph(lengths):
    engine = Engine()
    batch = _rows(lengths, lengths)
    result = run_sft_pipeline(engine, batch, {"pad_token_id": PAD}, {"loss_fn": "sft"}, "cpu", backward="loss_only")
    loss = result["loss_tensor"]
    assert loss.grad_fn is not None and float(loss.detach()) == 0.0
    loss.backward()
    grads = engine.grads()
    assert grads.keys() == {name for name, _ in engine.module.named_parameters()}
    assert all(not grad.any() for grad in grads.values())


def test_only_a_zero_target_sft_call_divides_the_models_loss_by_one():
    seen = []

    class Recording(Engine):
        def __call__(self, **kwargs):
            seen.append(kwargs.get("num_items_in_batch"))
            return super().__call__(**kwargs)

    for prompts in ((5, 3), (2, 1)):
        run_sft_pipeline(Recording(), _rows((5, 3), prompts), {}, {"loss_fn": "sft"}, "cpu", backward="loss_only")
    assert seen == [1, None]


def test_all_pad_rows_are_dropped():
    batch = _rows((7, 5, 4), (2, 1, 1))
    batch["attention_mask"][2] = 0
    batch["labels"][2] = -100
    reference, _ = _dense_reference([{key: value[:2] for key, value in batch.items()}], "sft")
    engines, _, _, request = _planned(_request(batch, "sft", balance_batch=False), num_workers=2)
    assert int(request["batch"]["input_ids"].shape[0]) == 2
    _assert_dp_grads(engines, reference)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_an_sft_call_without_dp_size_is_refused_before_any_forward(loss_fn):
    batch = _rows(LENGTHS, PROMPTS)
    meta = {"pad_token_id": PAD, "global_num_tokens": 30}
    (calls,) = plan_request_calls([batch], meta, CallPlanSettings(max_tokens_per_mb=12))
    engine = Engine()
    with pytest.raises(ValueError, match="an SFT call with global_num_tokens=.* needs the request's dp_size"):
        execute_calls(engine, batch, meta, {"loss_fn": loss_fn}, calls, backward=True, device="cpu", budgeted=True)
    assert engine.forwards == 0


def test_every_sft_call_opens_the_router_replay_call_its_backward_closes(monkeypatch):
    import arctic_platform.rl.processors.packed_reduction as packed_reduction
    import arctic_platform.sft.processor as processor

    events = []
    monkeypatch.setattr(processor, "maybe_begin_router_replay_call", lambda *a, **k: events.append("begin"))
    monkeypatch.setattr(packed_reduction, "maybe_complete_router_replay_call", lambda *a: events.append("complete"))
    monkeypatch.setattr(processor, "maybe_complete_router_replay_call", lambda *a: events.append("complete"))
    _, _, plans, _ = _planned(_request(_rows(LENGTHS, PROMPTS), "sft"), budget=12)
    assert events == ["begin", "complete"] * len(plans[0])


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_a_class_loss_under_another_name_runs_its_calls_through_its_sft_runner(loss_fn):
    from arctic_platform.common.registry import NORMALIZES_BY_REQUEST_TOKENS
    from arctic_platform.registry import RegistryMeta
    from arctic_platform.rl.processors import BaseLoss
    from arctic_platform.sft import processor

    original = RegistryMeta._registry
    RegistryMeta._registry = {family: dict(entries) for family, entries in original.items()}
    try:

        class ClassSft(BaseLoss):
            name = f"_class_{loss_fn}_probe"
            capabilities = frozenset({NORMALIZES_BY_REQUEST_TOKENS}) if loss_fn == "sft_ce" else frozenset()

            def batching_callback(self, request):
                processor.sft_batching_callback(request)

            def validation_callback(self, context, config):
                processor._validate_sft_call(context, config)

            def packed_reduction_callback(self, microbatches, config, loss_fn_name):
                if loss_fn == "sft":
                    return processor._sft_packed_reduction(microbatches, config, loss_fn_name)
                return None

            def model_call_runner(self):
                return processor._run_sft_call if loss_fn == "sft" else processor._run_sft_ce_call

            def loss(self, model_outputs, batch, meta, config, device):
                fn = processor.sft_loss if loss_fn == "sft" else processor.sft_ce_loss
                return fn(model_outputs, batch, meta, config, device)

        batch = _rows(LENGTHS, PROMPTS)
        reference, _ = _dense_reference([batch], loss_fn)
        request = _request(batch, ClassSft.name)
        loss_object = ClassSft()
        loss_object.batching_callback(request)
        settings = CallPlanSettings(gradient_accumulation_steps=1, max_tokens_per_mb=12)
        (shard,), _ = _split_batch(request, 1, call_plan=settings)
        engine = Engine()
        execute_calls(
            engine,
            shard["batch"],
            dict(shard["meta"]),
            shard["processing"],
            shard.pop(CALL_PLAN_KEY),
            backward=True,
            device="cpu",
            loss_object=loss_object,
            budgeted=True,
        )
        _assert_dp_grads([engine], reference)
    finally:
        RegistryMeta._registry = original


def test_an_sft_call_without_the_request_target_count_is_refused():
    batch = _rows(LENGTHS, PROMPTS)
    meta = {"pad_token_id": PAD, "dp_size": 1}
    (calls,) = plan_request_calls([batch], meta, CallPlanSettings(max_tokens_per_mb=12))
    engine = Engine()
    with pytest.raises(ValueError, match="needs meta\\['global_num_tokens'\\]"):
        execute_calls(engine, batch, meta, {"loss_fn": "sft"}, calls, backward=True, device="cpu", budgeted=True)
    assert engine.forwards == 0


def _left_pad_with_arange_positions(batch):
    for key in ("input_ids", "labels", "attention_mask"):
        batch[key] = batch[key].flip(-1)
    batch["position_ids"] = torch.arange(9).expand(6, 9)


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda b: b.update(labels=b["labels"][:, :-1]), "same shape, got input_ids \\(6, 9\\) and labels \\(6, 8\\)"),
        (lambda b: b.update(attention_mask=b["attention_mask"][:, :-1]), "attention_mask must be \\[B, S\\]"),
        (lambda b: b.update(weights=torch.ones(6, 3)), "neither \\[B, S, ...\\] nor \\[B\\]"),
        (lambda b: b.update(tag="x"), "'tag' is a str, not a tensor"),
        (lambda b: b.update(position_ids=torch.arange(9).expand(6, 9) + 1), "row 0's document at column 0 has"),
        (_left_pad_with_arange_positions, "row 0's document at column 2 has \\[2, 3, 4, 5\\]"),
        (
            lambda b: b["labels"].copy_(b["input_ids"]),
            "has 18 labels on cells .* padding, the first at row 0, column 7",
        ),
        (lambda b: b.update(loss_mask=b["attention_mask"]), "must not carry 'loss_mask'"),
        (lambda b: b.update(prompts=b["input_ids"][:, :2]), "must not carry 'prompts'"),
    ],
)
def test_the_batching_callback_refuses_a_malformed_request(change, match):
    batch = _rows(LENGTHS, PROMPTS)
    change(batch)
    with pytest.raises(ValueError, match=match):
        sft_batching_callback(_request(batch, "sft"))


def test_the_batching_callback_refuses_microbatches_with_different_tensors():
    first, second = _rows((7, 3), (2, 1)), _rows((5,), (1,), seed=2)
    second["weights"] = torch.ones(1)
    with pytest.raises(ValueError, match="microbatch 1 has \\['input_ids', 'labels', 'weights'\\]"):
        sft_batching_callback(_request([first, second], "sft", gas_microbatches=True))
