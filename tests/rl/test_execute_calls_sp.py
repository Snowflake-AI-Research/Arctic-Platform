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

"""``execute_calls`` under sequence parallelism on CPU: gloo ranks form one SP group around a tiny float64 LM.

Each rank holds the whole DP shard and plan and runs its window of every call. The model gathers its window's
hidden states to attend over the whole call and keeps its window, as Ulysses does. The ranks' summed parameter
gradients (what ZeRO reduces over an SP group), the loss, the metrics and the per-token outputs must match one rank
running the whole call.
"""

import copy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import test_execute_calls_action_masks as masked
import torch
import torch.distributed as dist
from test_execute_calls import META
from test_execute_calls import PROCESSING
from test_execute_calls import PROMPTS
from test_execute_calls import RESPONSES
from test_execute_calls import VERL_PROCESSING
from test_execute_calls import Engine
from test_execute_calls import _plan
from test_execute_calls import _reference_flash_attn  # noqa: F401  # autouse fixture
from test_execute_calls import _shard
from test_execute_calls import _verl_request
from test_grouped_distillation import _CONTEXT as GROUPED_CONTEXT
from test_grouped_distillation import _Bigram
from test_grouped_distillation import _frame
from test_grouped_distillation import _grpo_config
from test_grouped_distillation import _kd_config
from torch import nn

from arctic_platform.common.packing import layout as layout_module
from arctic_platform.model.implementations.gpu.action_masks import action_mask_entries
from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries
from arctic_platform.model.implementations.gpu.sp.collectives import gather_sequence
from arctic_platform.rl.processors.compute_logprobs import compute_logprobs_post
from arctic_platform.rl.processors.execute import execute_calls
from arctic_platform.rl.processors.functional import agg_loss
from arctic_platform.rl.processors.functional import whole_sequence_loss
from arctic_platform.rl.processors.pipeline import _whole_call_outputs
from arctic_platform.rl.processors.sequence_window import NEXT_TOKEN_LABELS
from arctic_platform.rl.processors.sequence_window import SequenceWindow
from arctic_platform.rl.processors.sequence_window import assemble_windows
from arctic_platform.rl.processors.sequence_window import packed_rows
from arctic_platform.rl.processors.sequence_window import sequence_parallel_log_probs
from arctic_platform.rl.processors.sequence_window import unpack_rows
from arctic_platform.testing_utils import run_token_budget_calls
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

# The log-prob post works in float32, and a window's GEMMs may round a float64 logit apart from the whole call's, so
# a log-prob can move by a float32 ulp; the values derived from it move with it (a sum over tokens, relatively).
LOGPROB_ATOL = 1e-6
DERIVED_ATOL = 1e-7
DERIVED_RTOL = 1e-6
GRAD_ATOL = 1e-8
SIZES = (2, 3)
# (objective, call budget, backward): several calls whose windows need padding, then the whole shard in one call.
CASES = [(loss, budget, True) for loss in ("ap_grpo", "verl_grpo") for budget in (24, 4096)] + [
    ("ap_grpo", 24, False),
    ("cispo_m2", 4096, True),
    ("ap_grpo_entropy_post", 24, True),
]
# No log-prob post: ap_grpo scores the logits itself.
ENTROPY_PROCESSING = {**PROCESSING, "post": ["compute_entropy"]}
# M2 ranks a request's tokens in one model call, which under SP is the whole call gathered.
M2_PROCESSING = {
    **PROCESSING,
    "config": {**PROCESSING["config"], "use_cispo_loss": True, "is_weight_clip_max": 5.0, "ratio_m2_threshold": 1e-3},
}
# A ``compute_log_probs`` shard with left- and right-padded rows (0 is padding); 11 tokens, so every SP size pads.
LOG_PROB_IDS = torch.tensor([[0, 0, 5, 6, 7], [8, 9, 0, 0, 0], [1, 2, 3, 4, 5], [0, 3, 0, 0, 0]])


class SequenceParallelLM(nn.Module):
    """The tiny LM on one rank's window: attention runs over the whole gathered call and keeps the window."""

    def __init__(self, lm, group):
        super().__init__()
        self.lm, self.group = lm, group

    def forward(self, input_ids, position_ids, use_cache=False, **_kwargs):
        ids, pos = input_ids.reshape(-1), position_ids.reshape(-1)
        hidden = self.lm.embed(ids) + self.lm.pos(pos)
        whole = gather_sequence(hidden.unsqueeze(0), self.group)[0]
        whole_pos = gather_sequence(pos.unsqueeze(0), self.group)[0]
        start = dist.get_rank(self.group) * ids.numel()
        hidden = hidden + self.lm.attn(whole, whole_pos)[start : start + ids.numel()]
        return {"logits": self.lm.head(hidden).unsqueeze(0)}


class WindowBigram(_Bigram):
    """The grouped-head bigram on one rank's window, whose padding carries ignored (-100) labels."""

    def __call__(self, input_ids=None, labels=None, **kwargs):
        return super().__call__(input_ids=input_ids, labels=labels.clamp(min=0), **kwargs)


def _run_grouped_kd(sequence_group=None, *, grouped):
    """``grpo`` with its grouped KD term, read from the model's own ``group_log_probs`` or else its full logits."""
    frame = _frame()
    frame["attention_mask"][1, -1] = 0  # 11 tokens, so every SP size pads a call
    engine = WindowBigram(frame["table"], grouped=grouped)
    result = run_token_budget_calls(
        engine,
        {key: frame[key] for key in ("input_ids", "attention_mask", *GROUPED_CONTEXT)}
        | ({"dss_compute_logprobs": True} if grouped else {}),
        {"pad_token_id": 0},
        {
            "loss_fn": "grpo",
            "post": [] if grouped else ["compute_logprobs"],
            "config": _grpo_config(frame) | _kd_config(frame),
        },
        max_tokens_per_mb=6,
        sequence_group=sequence_group,
    )
    return {"grad": engine.table.grad, "avg_loss": result["avg_loss"], "metrics": result["metrics"]}


def _request(loss):
    batch, _, _ = _shard(PROMPTS, RESPONSES)
    processing = {"ap_grpo": PROCESSING, "cispo_m2": M2_PROCESSING, "ap_grpo_entropy_post": ENTROPY_PROCESSING}
    if loss in processing:
        return batch, META, processing[loss], batch["loss_mask"].bool()
    verl, meta = _verl_request(batch)
    return verl, meta, VERL_PROCESSING, verl["response_mask"].bool()


def _run(case, engine, sequence_group=None):
    loss, budget, backward = case
    batch, meta, processing, _ = _request(loss)
    plan = _plan(_shard(PROMPTS, RESPONSES)[0], budget=budget)
    result = execute_calls(
        engine,
        batch,
        meta,
        processing,
        plan,
        backward=backward,
        device="cpu",
        return_tensors=True,
        sequence_group=sequence_group,
    )
    return {
        "grads": {name.removeprefix("lm."): grad for name, grad in engine.grads().items()},
        "backwards": engine.backwards,
        "avg_loss": result.get("avg_loss"),
        "metrics": result.get("metrics", {}),
        # The post's per-token output. Under SP the entropy-only case also returns the log-probs ap_grpo scored.
        "per_token": result["batch"]["entropy" if "entropy" in result["batch"] else "logprobs"],
    }


def _run_action_masked(sequence_group=None) -> dict:
    """The action-mask shard's calls through the chunked head: each call's masks and log-probs as the head saw them."""
    engine = masked._Engine()
    shard, plan = masked._masked_shard(), masked._two_call_plan()
    execute_calls(
        engine,
        shard,
        masked.META,
        masked.PROCESSING,
        plan,
        backward=False,
        device="cpu",
        sequence_group=sequence_group,
    )
    return {"masks": [kwargs.get("action_masks") for kwargs in engine.calls], "logprobs": engine.logprobs}


def _rank_main(rank, size, rendezvous, out_dir):
    import deepspeed.comm
    from deepspeed.utils import groups

    layout_module._installed_version = {"flash_attn": (2, 8)}.get
    deepspeed.comm.init_distributed(
        "gloo",
        auto_mpi_discovery=False,
        init_method=rendezvous,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=120),
    )
    # The loss's own SP reductions read DeepSpeed's group, as on the worker once Ulysses registers.
    groups.mpu = SimpleNamespace(
        get_sequence_parallel_group=lambda: dist.group.WORLD,
        get_sequence_parallel_world_size=lambda: size,
        get_sequence_parallel_rank=lambda: rank,
    )
    try:
        calls = []
        for case in CASES:
            engine = Engine()
            engine.module = SequenceParallelLM(copy.deepcopy(engine.module), dist.group.WORLD)
            calls.append(_run(case, engine, dist.group.WORLD))
        model = SequenceParallelLM(Engine().module, dist.group.WORLD)
        log_probs = sequence_parallel_log_probs(
            lambda **kwargs: SimpleNamespace(**model(**kwargs)), LOG_PROB_IDS, LOG_PROB_IDS != 0, dist.group.WORLD
        )
        grouped_kd = {grouped: _run_grouped_kd(dist.group.WORLD, grouped=grouped) for grouped in (True, False)}
        torch.save(
            {
                "calls": calls,
                "log_probs": log_probs,
                "grouped_kd": grouped_kd,
                "action_masked": _run_action_masked(dist.group.WORLD),
            },
            f"{out_dir}/rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _prompt_mean_rank_main(rank, rendezvous, out_dir):
    """Two DP shards on SP groups ``{0, 1}`` and ``{2, 3}``: each rank holds its shard's whole call, one prompt."""
    import deepspeed.comm
    from deepspeed.utils import groups

    # On a CUDA host DeepSpeed's own init binds a device, and gloo's new_group then fails on the split.
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=120))
    deepspeed.comm.init_distributed("gloo", auto_mpi_discovery=False)
    sequence_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    groups.mpu = SimpleNamespace(
        get_sequence_parallel_group=lambda: sequence_groups[rank // 2],
        get_sequence_parallel_world_size=lambda: 2,
        get_sequence_parallel_rank=lambda: rank % 2,
    )
    try:
        with whole_sequence_loss():
            loss = agg_loss(
                torch.tensor([4.0, 8.0][rank // 2]).reshape(1),
                torch.ones(1, dtype=torch.bool),
                "prompt-mean",
                dp_size=2,
                prompt_group_ids=torch.tensor([rank // 2]),
            )
        torch.save(loss, f"{out_dir}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_prompt_mean_counts_each_prompt_once_over_dp_and_sp(tmp_path):
    torch.multiprocessing.spawn(
        _prompt_mean_rank_main, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=4
    )
    # Two prompts in the step; each shard's loss is its prompt's mean / 2, times dp_size.
    assert [float(torch.load(tmp_path / f"rank{rank}.pt")) for rank in range(4)] == [4.0, 4.0, 8.0, 8.0]


@pytest.fixture(scope="module", params=SIZES, ids=lambda size: f"sp{size}")
def sp_ranks(request, tmp_path_factory):
    size = request.param
    out_dir = tmp_path_factory.mktemp(f"sp{size}")
    rendezvous = (out_dir / "rendezvous").as_uri()
    torch.multiprocessing.spawn(_rank_main, args=(size, rendezvous, str(out_dir)), nprocs=size, join=True)
    return [torch.load(out_dir / f"rank{rank}.pt") for rank in range(size)]


def test_every_sp_size_pads_some_call():
    plans = [_plan(_shard(PROMPTS, RESPONSES)[0], budget=budget) for budget in {budget for _, budget, _ in CASES}]
    for size in SIZES:
        assert any(call.tokens % size for plan in plans for call in plan), size


@pytest.mark.parametrize("index", range(len(CASES)), ids=lambda i: "-".join(map(str, CASES[i])))
def test_sp_calls_match_one_rank(sp_ranks, index):
    case = CASES[index]
    want = _run(case, Engine())
    weighted = _request(case[0])[3]
    ranks = [outputs["calls"][index] for outputs in sp_ranks]
    if case[2]:
        summed = {name: sum(rank["grads"][name] for rank in ranks) for name in ranks[0]["grads"]}
        assert summed.keys() == want["grads"].keys()
        for name, grad in want["grads"].items():
            torch_assert_close(summed[name], grad, atol=GRAD_ATOL, rtol=0, msg=name)
    else:
        assert all(rank["backwards"] == 0 and not rank["grads"] for rank in ranks)
    for rank in ranks:
        if case[2]:
            assert rank["avg_loss"] == pytest.approx(want["avg_loss"], rel=DERIVED_RTOL, abs=DERIVED_ATOL)
        assert rank["metrics"].keys() == want["metrics"].keys()
        for key, value in want["metrics"].items():
            assert rank["metrics"][key] == pytest.approx(value, rel=DERIVED_RTOL, abs=DERIVED_ATOL), key
        torch_assert_close(rank["per_token"][weighted], want["per_token"][weighted], atol=LOGPROB_ATOL, rtol=0)
    for rank in ranks[1:]:
        assert rank["avg_loss"] == ranks[0]["avg_loss"] and rank["metrics"] == ranks[0]["metrics"]
        torch_assert_equal(rank["per_token"], ranks[0]["per_token"])


@pytest.mark.parametrize("grouped", [True, False], ids=["group_head", "logits"])
def test_sp_grouped_kd_matches_one_rank(sp_ranks, grouped):
    want = _run_grouped_kd(grouped=grouped)
    summed = sum(outputs["grouped_kd"][grouped]["grad"] for outputs in sp_ranks)
    torch_assert_close(summed, want["grad"], atol=1e-6, rtol=0)
    for outputs in sp_ranks:
        got = outputs["grouped_kd"][grouped]
        assert got["avg_loss"] == pytest.approx(want["avg_loss"], rel=DERIVED_RTOL, abs=DERIVED_ATOL)
        assert got["metrics"].keys() == want["metrics"].keys()
        for key, value in want["metrics"].items():
            assert got["metrics"][key] == pytest.approx(value, rel=DERIVED_RTOL, abs=DERIVED_ATOL), key


def test_sp_log_probs_score_each_rows_next_tokens(sp_ranks):
    lm = Engine().module
    want = torch.zeros(LOG_PROB_IDS.shape, dtype=torch.float64)
    for row, ids in enumerate(LOG_PROB_IDS):
        valid = ids != 0
        logits = lm(input_ids=ids[valid], position_ids=torch.arange(int(valid.sum())))["logits"][0]
        targets = torch.cat([ids[1:], ids[-1:]])[valid]
        want[row, valid] = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    for outputs in sp_ranks:
        torch_assert_close(outputs["log_probs"], want[:, :-1], atol=LOGPROB_ATOL, rtol=0)


def test_logprob_post_reads_request_labels_in_every_window():
    tokens = 7
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(1, 32, (1, tokens), generator=generator)
    logits = torch.randn(1, tokens, 32, dtype=torch.float64, generator=generator)
    labels = torch.tensor([3, -100, 1, 4, -100, 0, 2])
    context = {"input_ids": input_ids[0], "labels": labels}
    want = compute_logprobs_post({"logits": logits}, {}, context, "cpu")["logprobs"][0]
    assert bool((want[labels == -100] == 0).all())
    windows = []
    for rank in range(2):
        window = SequenceWindow(None, 2, rank, tokens)
        windowed = window.context(context, input_ids, pad_token_id=0)
        windows.append(compute_logprobs_post({"logits": window.cut(logits, 1, 0)}, {}, windowed, "cpu")["logprobs"][0])
    torch_assert_equal(assemble_windows(windows, tokens), want)


def test_sp_refuses_prefix_sharing_calls(monkeypatch):
    group = object()
    world_size = dist.get_world_size
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2 if g is group else world_size(g))
    batch, groups, first_weighted = _shard(PROMPTS, RESPONSES)
    plan = _plan(batch, groups, first_weighted, budget=24)
    assert any(call.has_sharing for call in plan)
    with pytest.raises(ValueError, match="prefix-sharing calls under sequence parallelism"):
        execute_calls(Engine(), batch, META, PROCESSING, plan, backward=True, device="cpu", sequence_group=group)


def test_sp_windows_get_their_projection_of_each_calls_action_masks(sp_ranks):
    whole = _run_action_masked()
    for call, (call_masks, call_logprobs) in enumerate(zip(whole["masks"], whole["logprobs"])):
        tokens = int(call_logprobs.shape[1])
        reassembled = []
        for rank, out in enumerate(sp_ranks):
            start = rank * SequenceWindow(None, len(sp_ranks), rank, tokens).window_tokens
            local = action_mask_entries(out["action_masked"]["masks"][call])
            reassembled += [(position + start, mode, ids) for position, mode, ids in local]
        assert reassembled == action_mask_entries(call_masks)
        windows = torch.cat([out["action_masked"]["logprobs"][call] for out in sp_ranks], dim=1)
        torch_assert_close(windows[:, :tokens], call_logprobs)


@pytest.mark.parametrize("size", [2, 3])
def test_window_action_masks_go_to_the_window_holding_each_source(size):
    tokens = 7
    entries = [(position, position % 2 == 0, (position, position + 1)) for position in range(1, tokens + 1)]
    call = action_masks_from_entries(seq_len=tokens + 1, vocab_size=masked.VOCAB, entries=entries)
    windows = [SequenceWindow(None, size, rank, tokens) for rank in range(size)]
    projected = [window.action_masks(call) for window in windows]
    reassembled = []
    for window, masks in zip(windows, projected):
        start = window.rank * window.window_tokens
        assert masks["seq_len"] == window.window_tokens + 1
        local = action_mask_entries(masks)
        # Every source is this window's and a real token, never the pad tail.
        assert all(
            0 <= position - 1 < window.window_tokens and start + position - 1 < tokens for position, *_ in local
        )
        reassembled += [(position + start, mode, ids) for position, mode, ids in local]
    assert reassembled == action_mask_entries(call)
    # Window 0's last token predicts window 1's first, and its constraint stays on rank 0.
    assert action_mask_entries(projected[0])[-1][0] == windows[0].window_tokens
    first_only = action_masks_from_entries(seq_len=tokens + 1, vocab_size=masked.VOCAB, entries=entries[:1])
    assert windows[1].action_masks(first_only) is None
    with pytest.raises(ValueError, match="span 7 targets"):
        windows[0].action_masks(
            action_masks_from_entries(seq_len=tokens, vocab_size=masked.VOCAB, entries=entries[:-1])
        )


class ScalarLossLM(nn.Module):
    """The tiny LM, also returning a scalar loss over its window, as Hugging Face models do when given labels."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, *args, **kwargs):
        outputs = self.lm(*args, **kwargs)
        return {**outputs, "loss": outputs["logits"].mean()}


def test_sp_loss_refuses_window_local_logits_and_scalars(monkeypatch):
    sp_group = object()
    world_size, get_rank = dist.get_world_size, dist.get_rank
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 if group is sp_group else world_size(group))
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0 if group is sp_group else get_rank(group))
    engine = Engine()
    engine.module = ScalarLossLM(engine.module)
    batch, meta, processing, _ = _request("verl_grpo")
    with pytest.raises(ValueError, match="none but logits and scalars"):
        execute_calls(
            engine,
            batch,
            meta,
            {**processing, "post": []},
            _plan(_shard(PROMPTS, RESPONSES)[0], budget=24),
            backward=True,
            device="cpu",
            sequence_group=sp_group,
        )


def test_sp_gathers_only_per_token_tensors():
    window = SimpleNamespace(gather=lambda value: torch.cat([value, value]))
    outputs = {
        "logits": torch.ones(2, 3),
        "loss": torch.tensor(1.0),
        "window_tokens": 2.0,
        "logprobs": torch.ones(2),
    }
    gathered = _whole_call_outputs(outputs, window)
    assert gathered.keys() == {"logprobs"}
    torch_assert_equal(gathered["logprobs"], torch.ones(4))


@pytest.mark.parametrize("tokens, size", [(1, 2), (7, 2), (8, 2), (10, 3), (13, 4)])
def test_windows_cover_the_call_once_in_rank_order(tokens, size):
    values = torch.arange(tokens * 3).view(tokens, 3)
    windows = [SequenceWindow(None, size, rank, tokens) for rank in range(size)]
    cuts = [window.cut(values, 0, -1) for window in windows]
    assert {cut.shape[0] for cut in cuts} == {windows[0].window_tokens}
    torch_assert_equal(assemble_windows(cuts, tokens), values)
    padding = torch.cat(cuts)[tokens:]
    assert padding.numel() == 3 * (windows[0].padded_tokens - tokens) and bool((padding == -1).all())


def test_window_labels_are_the_whole_calls_next_tokens():
    tokens = 7
    input_ids = torch.arange(10, 10 + tokens).unsqueeze(0)
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 3]])
    batch = {"input_ids": input_ids, "position_ids": position_ids, "use_cache": False}
    context = {
        "input_ids": input_ids[0],
        "advantages": torch.ones(tokens),
        "cu_seqlens": torch.tensor([0, 3, tokens]),
        "pad_token_id": 0,
    }
    labels, ids, positions = [], [], []
    for rank in range(2):
        window = SequenceWindow(None, 2, rank, tokens)
        model_batch = window.model_batch(batch, 0, context["cu_seqlens"])
        windowed = window.context(context, input_ids, pad_token_id=0)
        assert model_batch["use_cache"] is False and windowed["pad_token_id"] == 0
        torch_assert_equal(model_batch["cu_seq_lens_q"], torch.tensor([0, 3, 7, 8], dtype=torch.int32))
        torch_assert_equal(model_batch["cu_seq_lens_k"], model_batch["cu_seq_lens_q"])
        assert model_batch["max_length_q"] == model_batch["max_length_k"] == 4
        torch_assert_equal(windowed["cu_seqlens"], context["cu_seqlens"])
        torch_assert_equal(windowed["input_ids"], model_batch["input_ids"][0])
        labels.append(windowed[NEXT_TOKEN_LABELS][0])
        ids.append(model_batch["input_ids"][0])
        positions.append(model_batch["position_ids"][0])
    torch_assert_equal(assemble_windows(labels, tokens), torch.roll(input_ids[0], -1))
    torch_assert_equal(torch.cat(ids), torch.tensor([10, 11, 12, 13, 14, 15, 16, 0]))
    torch_assert_equal(torch.cat(positions), torch.tensor([0, 1, 2, 0, 1, 2, 3, 0]))


def test_unpadded_window_keeps_the_calls_boundaries():
    kwargs = SequenceWindow(None, 2, 1, 8).varlen_kwargs(torch.tensor([0, 8]))
    torch_assert_equal(kwargs["cu_seq_lens_q"], torch.tensor([0, 8], dtype=torch.int32))
    assert kwargs["max_length_q"] == 8
    with pytest.raises(ValueError, match="not at the call's 8 tokens"):
        SequenceWindow(None, 2, 1, 8).varlen_kwargs(torch.tensor([0, 7]))


def test_window_gather_refuses_an_output_without_the_window_axis():
    window = SequenceWindow(None, 2, 0, 7)
    with pytest.raises(ValueError, match="must be per-token"):
        window.gather(torch.zeros(3, 5))


def test_packed_rows_round_trip_left_and_right_padding():
    input_ids = torch.tensor([[0, 0, 5, 6, 7], [8, 9, 0, 0, 0], [1, 2, 3, 4, 5]])
    attention_mask = (input_ids != 0).long()
    tokens, positions = packed_rows(input_ids, attention_mask)
    torch_assert_equal(tokens, torch.tensor([5, 6, 7, 8, 9, 1, 2, 3, 4, 5]))
    torch_assert_equal(positions, torch.tensor([0, 1, 2, 0, 1, 0, 1, 2, 3, 4]))
    torch_assert_equal(unpack_rows(tokens, attention_mask), input_ids)
