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

"""Vocabulary ``action_masks`` on the worker's unpadded pipeline: packed into the call, or refused before the forward."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import arctic_platform.rl.processors  # noqa: F401  # populate registries
from arctic_platform.common.utils.batch import split_dict
from arctic_platform.model.implementations.gpu.action_masks import action_mask_entries
from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries
from arctic_platform.model.implementations.gpu.lm_head import enable_chunked_lm_head_logprobs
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
        return {"logits": torch.zeros(*ids.shape[:2], VOCAB)}


def _mask(seq_len: int, positions: list[int], token_ids: tuple[int, ...] = (1, 2)) -> dict:
    return action_masks_from_entries(
        seq_len=seq_len, vocab_size=VOCAB, entries=[(position, True, token_ids) for position in positions]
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


def _run(batch: dict, meta: dict | None = None, *, pack: bool = False, post: list[str] | None = None):
    engine = _RecordingEngine()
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


def test_chunked_head_scores_packed_rows_as_it_scores_each_row_alone():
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

    # Each constraint allows the token its row holds at that position: 7 in row 0, and 2 and 4 in row 1.
    row_masks = [_mask(3, [2], token_ids=(7, 0)), _mask(4, [1, 3], token_ids=(2, 4))]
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
        assert not torch.allclose(alone, unmasked)
        expected.append(alone)
    torch.testing.assert_close(outputs[0], torch.cat(expected, dim=1))


def test_unconstrained_rows_keep_their_offsets():
    engine = _run(_batch([None, _mask(4, [1, 3])]))

    assert _positions(engine.calls[0]["action_masks"]) == [4, 6]


def test_all_rows_unconstrained_send_no_masks():
    engine = _run(_batch([None, None]))

    assert engine.calls[0].get("action_masks") is None


@pytest.mark.parametrize(
    "extra, pack",
    [({"dss_compute_logprobs": False}, False), ({}, True)],
    ids=["no-chunked-head", "pack-true"],
)
def test_an_unconstrained_row_list_is_not_refused(extra, pack):
    engine = _run(_batch([None, None], **extra), pack=pack)

    assert engine.calls and all("action_masks" not in call for call in engine.calls)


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
        (_batch([_mask(3, [1]), None], dss_compute_logprobs=False), {}, False, "chunked LM head"),
        (_batch(None), {"action_masks": [_mask(3, [1]), None]}, False, "not on meta"),
        (_batch([_mask(3, [1]), None]), {"zorro_train_enable": True}, False, "zorro_train_enable"),
        (_batch([_mask(3, [1]), None]), {}, True, "pack=True"),
        (_batch(_mask(3, [1])), {}, False, "row-aligned list"),
        (_batch([_mask(3, [1])]), {}, False, "1 entries for 2 rows"),
        (_batch([_mask(4, [3]), None]), {}, False, "past the row's 3 valid tokens"),
    ],
    ids=["no-chunked-head", "on-meta", "zorro", "pack-true", "not-a-list", "row-count", "past-row-end"],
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


class _LogitsEngine(_RecordingEngine):
    def __call__(self, *args, **kwargs):
        return SimpleNamespace(**super().__call__(*args, **kwargs))


def _log_probs_worker():
    worker_module = pytest.importorskip("arctic_platform.common.deepspeed_worker")
    worker = object.__new__(worker_module.DeepSpeedWorker.__ray_metadata__.modified_class)
    worker._device = torch.device("cpu")
    worker.engine = _LogitsEngine()
    return worker


def test_full_sequence_log_probs_refuse_masks_before_the_forward():
    worker = _log_probs_worker()
    batch = _batch([_mask(3, [1]), None])

    with pytest.raises(ValueError, match="compute_log_probs"):
        worker.compute_log_probs({"batch": batch, "meta": {}, "processing": {}})
    assert not worker.engine.calls


def test_full_sequence_log_probs_run_with_unconstrained_rows():
    worker = _log_probs_worker()

    log_probs = worker.compute_log_probs({"batch": _batch([None, None]), "meta": {}, "processing": {}})
    assert tuple(log_probs.shape) == (2, 3)
    assert "action_masks" not in worker.engine.calls[-1]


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
