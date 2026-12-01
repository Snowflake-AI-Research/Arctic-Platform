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

"""SFT as planned calls (``execute_calls``) against the GAS loop it replaces, on a tiny float64 HF model (CPU).

The old loop is reproduced by calling ``run_sft_pipeline`` once per row chunk, as ``_run_gas_microbatches`` did.
``sft_ce`` matches it for any partition. ``sft`` now backpropagates the request's token mean, so its reference is the
old loop with one call over every row.
"""

import pytest
import torch

from arctic_platform.common.call_plan import CALL_PLAN_KEY
from arctic_platform.common.call_plan import CallPlanSettings
from arctic_platform.common.call_plan import plan_request_calls
from arctic_platform.common.utils.batch import _split_batch
from arctic_platform.common.utils.batch import combine_metric_microbatches
from arctic_platform.common.utils.batch import combine_metric_shards
from arctic_platform.common.utils.batch import split_dict
from arctic_platform.rl.processors.execute import execute_calls
from arctic_platform.sft.processor import count_valid_target_tokens
from arctic_platform.sft.processor import run_sft_pipeline
from arctic_platform.sft.processor import sft_batching_callback
from arctic_platform.testing_utils import torch_assert_close

VOCAB = 32
PAD = 0
# HF's causal-LM loss and sft_ce both upcast the float64 logits to float32, so the planned calls and the old loop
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
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config).double()


class Engine:
    def __init__(self):
        self.module = _model()
        self.boundaries: list[bool] = []
        self.backwards = 0

    def __call__(self, **kwargs):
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


def _old_loop(chunks, loss_fn, config=None, backward=True):
    """``_run_gas_microbatches``'s SFT branch: one ``run_sft_pipeline`` call per chunk on the unpacked rows."""
    engine = Engine()
    meta = {"pad_token_id": PAD}
    if loss_fn == "sft_ce":
        meta.update(global_num_tokens=count_valid_target_tokens(list(chunks)), dp_size=1)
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
    shards, _ = _split_batch(request, num_workers, call_plan=settings)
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
def test_a_dict_request_matches_the_gas_loop(loss_fn, budget):
    batch = _rows(LENGTHS, PROMPTS)
    chunks = [batch] if loss_fn == "sft" else split_dict(batch, 3)
    reference, want_loss = _old_loop(chunks, loss_fn)
    engines, loss, plans, _ = _planned(_request(batch, loss_fn), budget=budget)
    assert len(plans[0]) > 1
    assert engines[0].boundaries == [False] * (len(plans[0]) - 1) + [True]
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


def test_sft_no_longer_depends_on_the_partition():
    batch = _rows(LENGTHS, PROMPTS)
    one_call, _ = _old_loop([batch], "sft")
    three_calls, _ = _old_loop(split_dict(batch, 3), "sft")
    engines, _, _, _ = _planned(_request(batch, "sft"), budget=12)
    _assert_dp_grads(engines, one_call)
    grad = next(iter(one_call.grads()))
    assert not torch.allclose(one_call.grads()[grad], three_calls.grads()[grad], atol=1e-3)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_a_microbatch_list_is_concatenated_and_replanned(loss_fn):
    microbatches = [_rows((7, 3, 9), (2, 1, 3)), _rows((5, 4), (1, 2), seed=2)]
    chunks = [_cat(microbatches)] if loss_fn == "sft" else microbatches
    reference, want_loss = _old_loop(chunks, loss_fn)
    engines, loss, plans, request = _planned(_request(microbatches, loss_fn, gas_microbatches=True), budget=12)
    assert isinstance(request["batch"], dict) and "gas_microbatches" not in request["meta"]
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_dp_shards_with_padding_calls_and_a_row_without_targets_match_one_rank(loss_fn):
    batch = _rows((7, 3, 9, 5, 4, 4), (2, 1, 3, 1, 2, 4))
    trained = {key: value[:5] for key, value in batch.items()}
    reference, want_loss = _old_loop([trained], loss_fn)
    # The last row has no targets and is dropped; arrival order then cuts rows (7, 3, 9) and (5, 4), and calls of at
    # most 9 tokens give the second rank two real calls and one padding call.
    request = _request(batch, loss_fn, balance_batch=False)
    engines, loss, plans, request = _planned(request, num_workers=2, budget=9)
    assert int(request["batch"]["input_ids"].shape[0]) == 5
    assert len(plans[0]) == len(plans[1])
    assert any(call.is_padding for plan in plans for call in plan)
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


def _packed(documents, width, segment_ids):
    """Sample-packed rows: each row concatenates its documents, ``position_ids`` restart at each one."""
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
    if not segment_ids:
        batch.pop("attention_mask")
    return batch


@pytest.mark.parametrize("segment_ids", [False, True])
@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_sample_packed_rows_train_as_their_documents(loss_fn, segment_ids):
    docs = _rows((5, 3, 4, 6), (1, 1, 2, 1))
    split = [(docs["input_ids"][r, :n], docs["labels"][r, :n]) for r, n in enumerate((5, 3, 4, 6))]
    packed = _packed([split[:2], split[2:]], width=12, segment_ids=segment_ids)
    reference, want_loss = _old_loop([docs] if loss_fn == "sft" else split_dict(docs, 2), loss_fn)
    engines, loss, _, request = _planned(_request(packed, loss_fn, sample_packing=True), budget=12)
    assert int(request["batch"]["input_ids"].shape[0]) == 4
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


def test_hidden_state_sft_ce_matches_the_full_logits_loop():
    batch = _rows(LENGTHS, PROMPTS)
    reference, want_loss = _old_loop(split_dict(batch, 3), "sft_ce")
    config = {"logits_optimization": "compute", "logits_optimization_peak_mem_size_in_gib": 1e-6}
    engines, loss, plans, _ = _planned(_request(batch, "sft_ce", config=config), budget=12)
    assert len(plans[0]) > 1
    _assert_dp_grads(engines, reference)
    assert loss == pytest.approx(want_loss, abs=ATOL)


@pytest.mark.parametrize("loss_fn", ["sft", "sft_ce"])
def test_forward_only_reports_the_gas_loop_loss_and_runs_no_backward(loss_fn):
    batch = _rows(LENGTHS, PROMPTS)
    _, want_loss = _old_loop(split_dict(batch, 3), loss_fn, backward=False)
    engines, loss, _, _ = _planned(_request(batch, loss_fn), budget=12, backward=False)
    assert engines[0].backwards == 0 and not engines[0].grads()
    assert loss == pytest.approx(want_loss, abs=ATOL)


def test_prefix_sharing_never_shares_an_sft_request():
    _, _, plans, _ = _planned(_request(_rows(LENGTHS, PROMPTS), "sft"), budget=12, prefix_sharing=True)
    assert not any(call.has_sharing for call in plans[0])


def test_an_unmasked_row_start_is_refused_before_any_backward():
    batch = _rows(LENGTHS, PROMPTS)
    batch["labels"][1, 0] = batch["input_ids"][1, 0]
    meta = {"pad_token_id": PAD, "global_num_tokens": 30, "dp_size": 1}
    (calls,) = plan_request_calls([batch], meta, CallPlanSettings(max_tokens_per_mb=12))
    engine = Engine()
    with pytest.raises(ValueError, match="unmasked label at a row's first token"):
        execute_calls(engine, batch, meta, {"loss_fn": "sft"}, calls, backward=True, device="cpu", budgeted=True)
    assert engine.backwards == 0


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
    batch = _rows(LENGTHS, PROMPTS)
    meta = {"pad_token_id": PAD}
    if batch_kind == "list":
        batch = [batch]
    else:
        meta["zorro_train_enable"] = True
    request = {"batch": batch, "meta": meta, "processing": {"loss_fn": "sft"}}
    with pytest.raises(ValueError, match="an SFT request runs as planned calls"):
        worker._forward_maybe_backward(request, backward=True)
