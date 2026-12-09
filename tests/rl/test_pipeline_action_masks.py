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

"""Vocabulary ``action_masks`` on the worker's unpadded pipeline: packed into the call, or refused."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import arctic_platform.rl.processors  # noqa: F401  # populate registries
from arctic_platform.common.utils.batch import split_dict
from arctic_platform.model.implementations.gpu.action_masks import action_mask_entries
from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries
from arctic_platform.model.implementations.gpu.action_masks import model_applies_action_masks
from arctic_platform.model.implementations.gpu.lm_head import enable_chunked_lm_head_logprobs
from arctic_platform.rl.processors.pipeline import check_request_action_masks
from arctic_platform.rl.processors.pipeline import register_post_processor
from arctic_platform.rl.processors.pipeline import run_pipeline

VOCAB = 8
_SEEN_POST_BATCHES: list[dict] = []


@register_post_processor("_action_masks_record_batch")
def _record_batch(model_outputs: dict, batch: dict, meta: dict, device: str) -> dict:
    _SEEN_POST_BATCHES.append(dict(batch))
    return {}


class _RecordingEngine:
    def __init__(self):
        self.calls: list[dict] = []
        self.global_rank = 0

    def train(self):
        pass

    def eval(self):
        pass

    def __call__(self, *args, **kwargs):
        self.calls.append(dict(kwargs))
        ids = kwargs["input_ids"]
        outputs = {"logits": torch.zeros(*ids.shape[:2], VOCAB)}
        if kwargs.get("dss_compute_logprobs"):
            outputs["logprobs"] = torch.zeros(*ids.shape[:2])
        return outputs


class _LogitsOnlyEngine(_RecordingEngine):
    """A forward without the chunked LM head: it takes the masks and the flag as extra kwargs and ignores them."""

    def __call__(self, *args, **kwargs):
        return {"logits": super().__call__(*args, **kwargs)["logits"]}


def _mask(seq_len: int, positions: list[int], token_ids: tuple[int, ...] = (1, 2), vocab_size: int = VOCAB) -> dict:
    return action_masks_from_entries(
        seq_len=seq_len, vocab_size=vocab_size, entries=[(position, True, token_ids) for position in positions]
    )


def _batch(action_masks, **extra) -> dict:
    # Row 0 holds 3 valid tokens behind one left pad; row 1 holds 4.
    attention_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    return {
        "input_ids": torch.tensor([[0, 5, 6, 7], [1, 2, 3, 4]]),
        "attention_mask": attention_mask,
        "position_ids": (attention_mask.cumsum(-1) - 1).clamp(min=0),
        "labels": torch.tensor([[-100, 6, 7, -100], [2, 3, 4, -100]]),
        "action_masks": action_masks,
        "dss_compute_logprobs": True,
        **extra,
    }


def _empty_mask(seq_len: int) -> dict:
    return action_masks_from_entries(seq_len=seq_len, vocab_size=VOCAB, entries=[])


def _without(batch: dict, key: str) -> dict:
    return {name: value for name, value in batch.items() if name != key}


def _run(
    batch: dict,
    meta: dict | None = None,
    *,
    pack: bool = False,
    post: list[str] | None = None,
    engine: _RecordingEngine | None = None,
):
    engine = engine or _RecordingEngine()
    run_pipeline(
        engine,
        (),
        batch,
        {"pad_token_id": 0, **(meta or {})},
        {"loss_fn": None, "post": post or [], "config": {}},
        "cpu",
        backward=False,
        pack=pack,
    )
    return engine


def _positions(masks: dict) -> list[int]:
    return [position for position, _, _ in action_mask_entries(masks)]


def test_row_masks_are_packed_at_each_rows_unpadded_offset():
    engine = _run(_batch([_mask(3, [1, 2]), _mask(4, [0, 2, 3], token_ids=(3,))]))

    (kwargs,) = engine.calls
    assert tuple(kwargs["input_ids"].shape) == (1, 7)
    packed = kwargs["action_masks"]
    assert isinstance(packed, dict)
    # Row 1 starts at packed token 3; its position 0 has no source logit in the row and is dropped.
    assert _positions(packed) == [1, 2, 5, 6]
    assert [ids for _, _, ids in action_mask_entries(packed)] == [(1, 2), (1, 2), (3,), (3,)]


class _TokenwiseCausalLM(torch.nn.Module):
    """A backbone without attention, so a row scores the same packed as alone."""

    def __init__(self) -> None:
        super().__init__()

        class _Backbone(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(VOCAB, 4)

            def forward(self, input_ids=None, **_kwargs):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))

        self.model = _Backbone()
        self.lm_head = torch.nn.Linear(4, VOCAB, bias=False)
        self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace())

    def forward(self, input_ids=None, **_kwargs):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids=input_ids).last_hidden_state))


def test_only_a_chunked_lm_head_applies_action_masks():
    from arctic_platform.model.implementations.moe.layers.lm_head import FusedOutputLinear

    dense = _TokenwiseCausalLM()
    assert not model_applies_action_masks(dense)
    enable_chunked_lm_head_logprobs(dense, token_chunk_size=2, vocab_chunk_size=3, fp32_lm_head=True)
    assert model_applies_action_masks(dense)
    moe = _TokenwiseCausalLM()
    moe.lm_head = FusedOutputLinear(4, VOCAB, chunk_size=2)
    assert model_applies_action_masks(moe)


@pytest.mark.parametrize(
    "row_masks",
    [
        # Each constraint allows the token its row holds at that position: 7 in row 0, and 2 and 4 in row 1.
        [_mask(3, [2], token_ids=(7, 0)), _mask(4, [1, 3], token_ids=(2, 4))],
        # A deny set with no tokens still masks the tokens at or past the mask's vocab_size.
        [
            None,
            {
                "seq_len": 4,
                "vocab_size": 6,
                "positions": [2],
                "set_indices": [0],
                "set_modes_allow": [False],
                "set_offsets": [0, 0],
                "token_ids": [],
            },
        ],
    ],
    ids=["allow-sets", "empty-deny-set"],
)
def test_chunked_head_scores_packed_rows_as_it_scores_each_row_alone(row_masks):
    torch.manual_seed(3)
    model = _TokenwiseCausalLM()
    enable_chunked_lm_head_logprobs(model, token_chunk_size=2, vocab_chunk_size=3, fp32_lm_head=True)
    outputs = []

    class _ModelEngine(_RecordingEngine):
        def __call__(self, *args, **kwargs):
            kwargs.pop("attention_mask", None)
            kwargs.pop("position_ids", None)
            out = model(**kwargs)
            outputs.append(out["logprobs"])
            return out

    run_pipeline(
        _ModelEngine(),
        (),
        _batch(row_masks),
        {"pad_token_id": 0},
        {"loss_fn": None, "post": [], "config": {}},
        "cpu",
        backward=False,
        pack=False,
    )

    batch = _batch(None)
    expected = []
    for row, masks in enumerate(row_masks):
        valid = batch["attention_mask"][row].bool()
        alone = model(
            input_ids=batch["input_ids"][row][valid].unsqueeze(0),
            labels=batch["labels"][row][valid].unsqueeze(0),
            action_masks=masks,
            dss_compute_logprobs=True,
        )["logprobs"]
        unmasked = model(
            input_ids=batch["input_ids"][row][valid].unsqueeze(0),
            labels=batch["labels"][row][valid].unsqueeze(0),
            dss_compute_logprobs=True,
        )["logprobs"]
        assert torch.allclose(alone, unmasked) == (masks is None)
        expected.append(alone)
    torch.testing.assert_close(outputs[0], torch.cat(expected, dim=1))


def test_unconstrained_rows_keep_their_offsets():
    engine = _run(_batch([None, _mask(4, [1, 3])]))

    assert _positions(engine.calls[0]["action_masks"]) == [4, 6]


def test_all_rows_unconstrained_send_no_masks():
    engine = _run(_batch([None, None]))

    assert engine.calls[0].get("action_masks") is None


@pytest.mark.parametrize(
    "masks, extra, pack",
    [
        ([None, None], {"dss_compute_logprobs": False}, False),
        ([None, None], {}, True),
        ([_empty_mask(3), None], {"dss_compute_logprobs": False}, False),
    ],
    ids=["flag-off", "pack-true", "empty-mask"],
)
def test_an_unconstrained_row_list_is_not_refused(masks, extra, pack):
    engine = _run(_batch(masks, **extra), pack=pack)

    assert engine.calls and all("action_masks" not in call for call in engine.calls)


def test_an_unconstrained_row_list_on_meta_is_not_refused():
    engine = _run(_batch(None), {"action_masks": [None, None]})

    assert engine.calls


@pytest.mark.parametrize("masks", [[_mask(3, [1]), None], [None, None]], ids=["constrained", "unconstrained-slice"])
def test_a_forward_that_returns_no_log_probs_is_refused(masks):
    engine = _LogitsOnlyEngine()
    with pytest.raises(ValueError, match="no log-probs"):
        _run(_batch(masks), engine=engine)
    assert len(engine.calls) == 1


def test_posts_and_loss_context_see_the_packed_mapping():
    _SEEN_POST_BATCHES.clear()
    _run(_batch([_mask(3, [2]), None]), post=["_action_masks_record_batch"])

    (seen,) = _SEEN_POST_BATCHES
    assert _positions(seen["action_masks"]) == [2]


def test_gas_split_keeps_masks_with_their_rows():
    first, second = _mask(3, [1]), _mask(4, [2])
    shards = split_dict(_batch([first, second]), 2)

    assert [shard["action_masks"] for shard in shards] == [[first], [second]]


@pytest.mark.parametrize(
    "batch, meta, pack, message",
    [
        (_batch([_mask(3, [1]), None], dss_compute_logprobs=False), {}, False, "send dss_compute_logprobs=True"),
        (_without(_batch([_mask(3, [1]), None]), "labels"), {}, False, "need labels"),
        (_batch(None), {"action_masks": [_mask(3, [1]), None]}, False, "not on meta"),
        (_batch(None), {"action_masks": _mask(7, [1]), "cu_seqlens": torch.tensor([0, 7])}, False, "not on meta"),
        (_batch([_mask(3, [1]), None]), {"zorro_train_enable": True}, False, "zorro_train_enable"),
        (_batch([_mask(3, [1]), None]), {}, True, "pack=True"),
        (_batch(_mask(3, [1])), {}, False, "row-aligned list"),
        (_batch([_mask(3, [1])]), {}, False, "1 entries for 2 rows"),
        (_batch([_mask(4, [3]), None]), {}, False, "seq_len 4 for a row of 3 valid tokens"),
        (_batch([_mask(9, [1]), None]), {}, False, "seq_len 9 for a row of 3 valid tokens"),
    ],
    ids=[
        "flag-off",
        "no-labels",
        "on-meta",
        "on-meta-packed",
        "zorro",
        "pack-true",
        "not-a-list",
        "row-count",
        "past-row-end",
        "seq-len",
    ],
)
def test_masks_the_forward_would_drop_or_misplace_are_refused_before_it(batch, meta, pack, message):
    engine = _RecordingEngine()
    with pytest.raises(ValueError, match=message):
        run_pipeline(
            engine,
            (),
            batch,
            {"pad_token_id": 0, **meta},
            {"loss_fn": None, "post": [], "config": {}},
            "cpu",
            backward=False,
            pack=pack,
        )
    assert not engine.calls


@pytest.mark.parametrize("on", ["batch", "meta"])
def test_sft_refuses_masks_it_would_drop(on):
    from arctic_platform.sft.processor import run_sft_pipeline

    engine = _RecordingEngine()
    batch = _batch(None)
    del batch["action_masks"]
    masks = {"action_masks": [_mask(3, [1]), None]}
    with pytest.raises(ValueError, match="run_sft_pipeline"):
        run_sft_pipeline(
            engine,
            {**batch, **masks} if on == "batch" else batch,
            masks if on == "meta" else {},
            {"loss_fn": "sft", "config": {}},
            "cpu",
            backward=False,
        )
    assert not engine.calls


def test_already_packed_call_takes_one_mapping():
    packed = _mask(5, [2])
    batch = {
        "input_ids": torch.arange(4).view(1, 4),
        "position_ids": torch.arange(4).view(1, 4),
        "labels": torch.tensor([[1, 2, 3, -100]]),
        "action_masks": packed,
        "dss_compute_logprobs": True,
    }
    meta = {"cu_seqlens": torch.tensor([0, 4], dtype=torch.int32)}

    assert _run(dict(batch), meta).calls[0]["action_masks"] == packed
    with pytest.raises(ValueError, match="one mapping"):
        _run({**batch, "action_masks": [packed]}, meta)


def _request(batch: dict, meta: dict | None = None) -> dict:
    return {"batch": batch, "meta": {"pad_token_id": 0, **(meta or {})}, "processing": {"loss_fn": None}}


def test_the_request_is_checked_as_a_whole_before_the_split():
    rows = _batch([_mask(3, [1], token_ids=(6,)), _mask(4, [1])])
    rows = {key: torch.cat([value, value]) if torch.is_tensor(value) else value for key, value in rows.items()}

    with pytest.raises(ValueError, match="2 entries for 4 rows"):
        check_request_action_masks(_request(rows), loss_object=None, applies_action_masks=True)
    rows["action_masks"] = [_mask(3, [1], token_ids=(6,)), _mask(4, [1]), None, _mask(5, [1])]
    with pytest.raises(ValueError, match=r"action_masks\[3\] has seq_len 5 for a row of 4"):
        check_request_action_masks(_request(rows), loss_object=None, applies_action_masks=True)


def test_the_request_check_drops_masks_that_constrain_nothing():
    constrained = _request(_batch([_mask(3, [1], token_ids=(6,)), None]))
    unconstrained = _request(_batch([_empty_mask(3), None]), {"action_masks": [None, None]})
    del unconstrained["batch"]["dss_compute_logprobs"]

    check_request_action_masks(constrained, loss_object=None, applies_action_masks=True)
    check_request_action_masks(unconstrained, loss_object=None, applies_action_masks=True)
    assert "action_masks" in constrained["batch"]
    assert "action_masks" not in unconstrained["batch"] and "action_masks" not in unconstrained["meta"]


def test_the_request_check_refuses_a_label_its_mask_rejects():
    # Row 0's unpadded labels are [6, 7, -100]: position p constrains label p - 1. Unpadded, its label 0 is -100.
    check_request_action_masks(
        _request(_batch([_mask(3, [1, 2], token_ids=(6, 7)), None])),
        loss_object=None,
        applies_action_masks=True,
    )
    check_request_action_masks(
        _request(_batch([_mask(4, [1], token_ids=(1,)), None], attention_mask=torch.ones(2, 4, dtype=torch.long))),
        loss_object=None,
        applies_action_masks=True,
    )
    for masks in ([_mask(3, [1], token_ids=(5,)), None], [None, _mask(4, [2], token_ids=(4,))]):
        with pytest.raises(ValueError, match="rejects label"):
            check_request_action_masks(_request(_batch(masks)), loss_object=None, applies_action_masks=True)
    # The second deny mask's vocab_size is below the model's; the head rejects the labels past it too.
    for deny in (
        action_masks_from_entries(seq_len=3, vocab_size=VOCAB, entries=[(1, False, (6,))]),
        action_masks_from_entries(seq_len=3, vocab_size=6, entries=[(1, False, (1,))]),
    ):
        with pytest.raises(ValueError, match=r"action_masks\[0\] rejects label 6 at position 1"):
            check_request_action_masks(_request(_batch([deny, None])), loss_object=None, applies_action_masks=True)


def test_the_label_check_reads_labels_shaped_b_s_1():
    batch = _batch([_mask(3, [1], token_ids=(5,)), None])
    batch["labels"] = batch["labels"].unsqueeze(-1)
    with pytest.raises(ValueError, match="rejects label 6"):
        check_request_action_masks(_request(batch), loss_object=None, applies_action_masks=True)


def test_labels_that_do_not_cover_the_batch_are_refused():
    batch = _batch([_mask(3, [1], token_ids=(6,)), None])
    batch["labels"] = batch["labels"][:, :-1]
    with pytest.raises(ValueError, match=r"labels of shape \(2, 3\) do not cover"):
        check_request_action_masks(_request(batch), loss_object=None, applies_action_masks=True)


def test_labels_set_to_none_are_refused():
    with pytest.raises(ValueError, match="labels on every microbatch"):
        check_request_action_masks(
            _request(_batch([_mask(3, [1], token_ids=(6,)), None], labels=None)),
            loss_object=None,
            applies_action_masks=True,
        )


def test_a_negative_position_is_refused():
    mask = {**_mask(3, [1], token_ids=(6,)), "positions": [-1, 1], "set_indices": [0, 0]}
    with pytest.raises(ValueError, match="positions must not be negative"):
        check_request_action_masks(_request(_batch([mask, None])), loss_object=None, applies_action_masks=True)


def test_the_no_chunked_head_refusal_names_keys_the_workers_read(tmp_path):
    import json

    from arctic_platform.model import ds_worker_moe_model_spec
    from arctic_platform.model.dense_spec import ds_worker_dense_model_spec

    with pytest.raises(ValueError, match="no chunked LM head") as refusal:
        check_request_action_masks(
            _request(_batch([_mask(3, [1], token_ids=(6,)), None])), loss_object=None, applies_action_masks=False
        )
    keys = ("fused_lm_head_token_chunk_size", "fused_lm_head_vocab_chunk_size")
    assert all(key in str(refusal.value) for key in keys)
    config = {"attn_implementation": "sdpa", **dict.fromkeys(keys, 64)}
    spec = ds_worker_dense_model_spec("unused", config, dtype="bfloat16", sequence_parallel=1)
    assert spec.patches.lm_head.token_chunk_size == 64
    lm_head = {"token_chunk_size": 64, "cross_entropy": False}
    assert all(f"model_options.lm_head.{key}" in str(refusal.value) for key in lm_head)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
    config = {"attn_implementation": "eager", "ep_size": 2, "model_options": {"lm_head": lm_head}}
    spec = ds_worker_moe_model_spec(str(tmp_path), config)
    assert spec.loader_options["fused_lm_head_token_chunk_size"] == 64


@pytest.mark.parametrize("set_index", [1, -1])
def test_a_set_index_outside_the_sets_is_refused(set_index):
    mask = {**_mask(3, [1], token_ids=(6,)), "set_indices": [set_index]}
    with pytest.raises(ValueError, match="set_indices must be in"):
        check_request_action_masks(_request(_batch([mask, None])), loss_object=None, applies_action_masks=True)


def test_a_loss_that_refuses_masks_is_asked_before_the_split():
    from arctic_platform.rl.processors.base_loss import resolve_loss

    request = _request(_batch([_mask(3, [1], token_ids=(6,)), None]))
    with pytest.raises(ValueError, match="causal_cross_entropy does not support vocabulary action_masks"):
        check_request_action_masks(
            request, loss_object=resolve_loss("causal_cross_entropy"), applies_action_masks=True
        )
    check_request_action_masks(request, loss_object=resolve_loss("ap_grpo"), applies_action_masks=True)


def test_masks_on_context_are_refused_for_their_place_first():
    request = {
        "kwargs": _without(_without(_batch(None), "action_masks"), "dss_compute_logprobs"),
        "context": {"pad_token_id": 0, "action_masks": [_mask(3, [1], token_ids=(6,)), None]},
        "processing": {"loss_fn": None},
    }
    with pytest.raises(ValueError, match="not on meta/context"):
        check_request_action_masks(request, loss_object=None, applies_action_masks=False)


def test_a_microbatch_list_keeps_every_microbatchs_masks():
    request = _request(split_dict(_batch([None, _mask(4, [1])]), 2))

    check_request_action_masks(request, loss_object=None, applies_action_masks=True)
    assert [microbatch["action_masks"] for microbatch in request["batch"]] == [[None], [_mask(4, [1])]]
    del request["batch"][0]["dss_compute_logprobs"]
    with pytest.raises(ValueError, match="every microbatch"):
        check_request_action_masks(request, loss_object=None, applies_action_masks=True)
    request = _request(split_dict(_batch([None, _mask(4, [1])]), 2))
    del request["batch"][0]["labels"]
    with pytest.raises(ValueError, match="labels on every microbatch"):
        check_request_action_masks(request, loss_object=None, applies_action_masks=True)


@pytest.mark.parametrize(
    "batch, meta, message",
    [
        (
            _without(_batch(None), "action_masks"),
            {"action_masks": [_mask(3, [1], token_ids=(6,)), None]},
            "not on meta",
        ),
        (_batch([_mask(3, [1], token_ids=(6,)), None]), {"zorro_train_enable": True}, "zorro_train_enable"),
        (
            _batch([_mask(3, [1], token_ids=(6,)), None], dss_compute_logprobs=False),
            {},
            "send dss_compute_logprobs=True",
        ),
        (_batch([_mask(3, [1], token_ids=(6,)), _mask(4, [1], vocab_size=VOCAB + 1)]), {}, "disagree on vocab_size"),
    ],
    ids=["on-meta", "zorro", "flag-off", "vocab-size"],
)
def test_the_request_check_refuses_what_the_worker_refuses(batch, meta, message):
    with pytest.raises(ValueError, match=message):
        check_request_action_masks(_request(batch, meta), loss_object=None, applies_action_masks=True)


def test_an_sft_request_refuses_constrained_masks():
    from arctic_platform.rl.processors.base_loss import resolve_loss

    for loss_fn in ("sft", "sft_ce"):
        with pytest.raises(ValueError, match=f"{loss_fn} does not support vocabulary action_masks"):
            check_request_action_masks(
                _request(_batch([None, _mask(4, [1])])), loss_object=resolve_loss(loss_fn), applies_action_masks=True
            )
        check_request_action_masks(
            _request(_batch([None, _empty_mask(4)])), loss_object=resolve_loss(loss_fn), applies_action_masks=True
        )
    with pytest.raises(ValueError, match="no chunked LM head"):
        check_request_action_masks(
            _request(_batch([None, _mask(4, [1])])), loss_object=None, applies_action_masks=False
        )
    check_request_action_masks(_request(_batch([None, _empty_mask(4)])), loss_object=None, applies_action_masks=False)


def test_a_mask_on_position_0_only_constrains_nothing():
    request = _request(_batch([_mask(3, [0]), None]))

    check_request_action_masks(request, loss_object=None, applies_action_masks=False)
    assert "action_masks" not in request["batch"]


@pytest.mark.parametrize(
    "op, method, loss_fn, masks, applies, message, sp_size",
    [
        ("forward_backward", "forward_backward", None, [_mask(3, [1]), _mask(4, [1]), None], True, "3 entries", 1),
        ("forward", "forward_no_grad", None, [_mask(3, [1]), _mask(4, [1]), None], True, "3 entries", 1),
        ("forward_backward", "forward_backward", "sft", [None, _mask(4, [1])], True, "sft does not support", 1),
        ("forward_backward", "forward_backward", None, [None, _mask(4, [1])], False, "no chunked LM head", 1),
        ("forward_backward", "forward_backward", None, [None, _mask(4, [1])], True, "sequence parallelism", 2),
        ("forward", "forward_no_grad", None, [None, _mask(4, [1])], True, "sequence parallelism", 2),
    ],
    ids=["forward-backward", "forward", "sft", "no-chunked-head", "sp-forward-backward", "sp-forward"],
)
def test_the_server_refuses_masks_before_any_worker_runs(op, method, loss_fn, masks, applies, message, sp_size):
    import asyncio

    ray_server = pytest.importorskip("arctic_platform.common.ray_server")
    calls = []

    class _Remote:
        def remote(self, shard):
            calls.append(shard)
            raise AssertionError("a worker ran")

    server = object.__new__(ray_server.ArcticRLRayServer)
    server._training_op_lock = asyncio.Lock()
    server._training_failed = False
    server._training_failure = None
    server.jobs = {1: {"job_type": "training", "sp_size": sp_size, "applies_action_masks": applies}}
    server.training_workers = [type("Worker", (), {method: _Remote()})() for _ in range(2)]
    request = {
        "kwargs": _batch(masks),
        "context": {"pad_token_id": 0},
        "processing": {"loss_fn": loss_fn, "config": {}},
    }

    with pytest.raises(ValueError, match=message):
        asyncio.run(getattr(server, op)(1, request))
    assert not calls and not server._training_failed


def _tensor_mask(masks: dict) -> dict:
    """The spec's recommended form: every array field a tensor."""
    return {
        key: torch.tensor(value, dtype=torch.long) if isinstance(value, list) else value
        for key, value in masks.items()
    }


def test_each_row_mask_is_normalized_once_by_the_server_and_once_by_the_worker(monkeypatch):
    from arctic_platform.model.implementations.gpu import action_masks as action_masks_module

    rows = [_tensor_mask(_mask(3, [1, 2], token_ids=(6, 7))), _tensor_mask(_mask(4, [1, 3], token_ids=(2, 4)))]
    seen: list[int] = []
    normalize = action_masks_module.normalize_action_masks

    def counting(raw, **kwargs):
        seen.append(id(raw))
        return normalize(raw, **kwargs)

    monkeypatch.setattr(action_masks_module, "normalize_action_masks", counting)
    request = _request(_batch(rows))
    # The server's check is the one place the request's masks are normalized, tensors read into Python lists.
    check_request_action_masks(request, loss_object=None, applies_action_masks=True)
    assert seen == [id(row) for row in rows]
    normalized = request["batch"]["action_masks"]
    assert all(isinstance(value, list) for row in normalized for value in row.values() if not isinstance(value, int))

    # The worker normalizes the request's rows once, then packs and checks them without normalizing again: the whole
    # trace is the two rows, then the one packed mask the packer builds.
    seen.clear()
    _run(request["batch"], request["meta"])
    assert seen[:2] == [id(row) for row in normalized] and len(seen) == 3


def test_tensor_masks_pack_like_list_masks():
    list_rows = [_mask(3, [1, 2]), _mask(4, [0, 2, 3], token_ids=(3,))]
    from_lists = _run(_batch(list_rows)).calls[0]["action_masks"]
    from_tensors = _run(_batch([_tensor_mask(row) for row in list_rows])).calls[0]["action_masks"]

    assert from_tensors == from_lists


def test_the_worker_keeps_action_masks_off_the_device():
    from arctic_platform.common import deepspeed_worker

    worker = object.__new__(deepspeed_worker.DeepSpeedWorker.__ray_metadata__.modified_class)
    mask = _tensor_mask(_mask(3, [1]))
    batch = {"input_ids": torch.zeros(1, 3, dtype=torch.long), "action_masks": [mask]}

    moved = worker._move_batch_to_device(batch, "meta", deepspeed_worker._HOST_BATCH_KEYS)

    assert moved["input_ids"].device.type == "meta"
    assert moved["action_masks"][0]["positions"].device.type == "cpu"


def test_a_refused_request_keeps_its_masks_as_sent():
    rows = [_tensor_mask(_mask(3, [1], token_ids=(6, 7))), None]
    request = _request(_batch(rows))

    with pytest.raises(ValueError, match="no chunked LM head"):
        check_request_action_masks(request, loss_object=None, applies_action_masks=False)

    assert request["batch"]["action_masks"][0] is rows[0] and torch.is_tensor(rows[0]["positions"])


def test_an_explicit_none_is_removed_from_an_unmasked_request():
    request = {
        "kwargs": _without(_batch(None), "dss_compute_logprobs"),
        "context": {"pad_token_id": 0, "action_masks": None},
        "processing": {"loss_fn": None},
    }
    request["kwargs"]["action_masks"] = None

    check_request_action_masks(request, loss_object=None, applies_action_masks=False)

    assert "action_masks" not in request["kwargs"] and "action_masks" not in request["context"]


def test_action_masks_from_entries_keeps_an_empty_allow_set():
    masks = action_masks_from_entries(seq_len=4, vocab_size=VOCAB, entries=[(1, True, ()), (2, False, ())])

    assert masks is not None
    assert masks["positions"] == [1, 2]
    assert masks["set_modes_allow"] == [True, False]
    assert masks["set_offsets"] == [0, 0, 0]
    assert masks["token_ids"] == []


def test_an_empty_allow_set_rejects_every_label_but_an_ignored_one():
    # Row 0's unpadded labels are [6, 7, -100]: position 1 constrains label 6, position 3 would constrain -100.
    empty_allow = action_masks_from_entries(seq_len=3, vocab_size=VOCAB, entries=[(1, True, ())])
    with pytest.raises(ValueError, match=r"action_masks\[0\] rejects label 6 at position 1"):
        check_request_action_masks(_request(_batch([empty_allow, None])), loss_object=None, applies_action_masks=True)

    # With row 0's label 7 ignored, an empty allow set at position 2, which constrains it, rejects nothing.
    labels = torch.tensor([[-100, 6, -100, -100], [2, 3, 4, -100]])
    on_ignored = action_masks_from_entries(seq_len=3, vocab_size=VOCAB, entries=[(2, True, ())])
    check_request_action_masks(
        _request(_batch([on_ignored, None], labels=labels)), loss_object=None, applies_action_masks=True
    )


def _inference_action_masks():
    """The inference server's mask module, loaded by path: its package imports vLLM, which this suite lacks."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "arctic_platform" / "inference" / "server" / "action_masks.py"
    spec = importlib.util.spec_from_file_location("_inference_server_action_masks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_replay_keeps_an_empty_deny_set_when_the_grammar_allows_every_token():
    import numpy as np

    inference = _inference_action_masks()
    # The grammar allows every token below the tokenizer's 40; the sampler's bitmask spans the model's padded
    # vocabulary, so the tokens past 40 were masked at this position and the replayed mask must keep it.
    words = np.full(2, 0xFFFFFFFF, dtype=np.uint32)
    entry = inference.action_mask_entry_from_bitmask_words(words, position=3, vocab_size=40)
    assert entry == (3, False, ())

    masks = inference.action_masks_from_entries(seq_len=5, vocab_size=40, entries=[entry])
    assert masks is not None
    assert masks["positions"] == [3]
    assert masks["set_modes_allow"] == [False]
    assert masks["set_offsets"] == [0, 0]


def test_inference_action_masks_from_entries_keeps_empty_allow_and_deny_sets():
    inference = _inference_action_masks()

    masks = inference.action_masks_from_entries(seq_len=4, vocab_size=VOCAB, entries=[(1, True, ()), (2, False, ())])

    assert masks is not None
    assert masks["positions"] == [1, 2]
    assert masks["set_modes_allow"] == [True, False]
    assert masks["token_ids"] == []
