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
"""The packed-rows frame is lossless for every layout a request can have, and much smaller than the dense rows."""

from __future__ import annotations

import pickle

import pytest
import torch

from arctic_platform import wire
from arctic_platform.common import packed_rows
from arctic_platform.common.packed_rows import is_packed
from arctic_platform.common.packed_rows import pack_request
from arctic_platform.common.packed_rows import pack_rows
from arctic_platform.common.packed_rows import pack_shard_rows
from arctic_platform.common.packed_rows import tensor_nbytes
from arctic_platform.common.packed_rows import unpack_request
from arctic_platform.common.packed_rows import unpack_rows
from arctic_platform.common.packed_rows import unpack_shard_rows
from arctic_platform.common.utils.batch import split_dict

PAD = 151643
VOCAB = 150000


def assert_same(got: dict, want: dict) -> None:
    assert list(got) == list(want)
    for key, value in want.items():
        if torch.is_tensor(value):
            assert torch.is_tensor(got[key]), key
            assert got[key].dtype == value.dtype, (key, got[key].dtype, value.dtype)
            assert got[key].shape == value.shape, (key, got[key].shape, value.shape)
            a, b = got[key], value
            if b.dtype.is_floating_point:
                # Bit for bit (a NaN must survive), except that a zero compares as +0.0: the padding of a float tensor
                # is whatever zero a mask multiplied it into.
                size = {2: torch.int16, 4: torch.int32, 8: torch.int64}[b.element_size()]
                a, b = (torch.where(x == 0, torch.zeros_like(x), x).view(size) for x in (a, b))
            assert torch.equal(a, b), key
        else:
            assert got[key] == value, key


def round_trip(tensors: dict) -> dict:
    packed = pack_rows(tensors)
    assert is_packed(packed)
    assert_same(unpack_rows(packed), tensors)
    # Through the wire too, as a request travels.
    assert_same(unpack_rows(wire.loads(wire.dumps(packed))), tensors)
    return packed


def verl_batch(
    groups: int, samples: int, prompt_width: int, response_width: int, *, seed: int = 0, position_fill: int = 1
) -> dict:
    """The on-prem layout: a left-padded prompt block, then a right-padded response block, as verl and SkyRL build it."""
    g = torch.Generator().manual_seed(seed)
    rows = groups * samples
    width = prompt_width + response_width
    prompts = torch.full((rows, prompt_width), PAD, dtype=torch.int64)
    prompt_mask = torch.zeros(rows, prompt_width, dtype=torch.int64)
    for group in range(groups):
        length = int(torch.randint(prompt_width // 3, prompt_width + 1, (1,), generator=g))
        tokens = torch.randint(0, VOCAB, (length,), generator=g)
        lo, hi = group * samples, (group + 1) * samples
        prompts[lo:hi, prompt_width - length :] = tokens
        prompt_mask[lo:hi, prompt_width - length :] = 1
    responses = torch.full((rows, response_width), PAD, dtype=torch.int64)
    response_mask = torch.zeros(rows, response_width, dtype=torch.int64)
    for row in range(rows):
        length = int(torch.randint(1, response_width + 1, (1,), generator=g))
        responses[row, :length] = torch.randint(0, VOCAB, (length,), generator=g)
        response_mask[row, :length] = 1
    input_ids = torch.cat([prompts, responses], dim=1)
    attention_mask = torch.cat([prompt_mask, response_mask], dim=1)
    position_ids = (attention_mask.cumsum(1) - 1).masked_fill(attention_mask == 0, position_fill)
    # Token-aligned frame: the logit at column c scores token c + 1, so the loss mask starts one column early.
    loss_mask = torch.zeros(rows, width, dtype=torch.int64)
    loss_mask[:, prompt_width - 1 : width - 1] = response_mask
    advantages = torch.randn(rows, 1, generator=g).expand(rows, width).clone() * loss_mask
    old_log_probs = -torch.rand(rows, width, generator=g) * loss_mask
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "prompts": prompts,
        "responses": responses,
        "position_ids": position_ids,
        "response_mask": torch.cat([torch.zeros_like(prompt_mask), response_mask], dim=1),
        "loss_mask": loss_mask,
        "advantages": advantages.to(torch.float32),
        "old_log_probs": old_log_probs.to(torch.float32),
        "prompt_group_ids": torch.arange(rows) // samples,
    }


def left_aligned_batch(groups: int, samples: int, width: int, *, seed: int = 0) -> dict:
    """The Cortex layout of a request without ZoRRo: every row's tokens in its leading columns."""
    g = torch.Generator().manual_seed(seed)
    rows = groups * samples
    input_ids = torch.full((rows, width), PAD, dtype=torch.int64)
    attention_mask = torch.zeros(rows, width, dtype=torch.int64)
    loss_mask = torch.zeros(rows, width, dtype=torch.bool)
    for group in range(groups):
        prompt_len = int(torch.randint(width // 4, width // 2, (1,), generator=g))
        prompt = torch.randint(0, VOCAB, (prompt_len,), generator=g)
        for row in range(group * samples, (group + 1) * samples):
            response_len = int(torch.randint(1, width - prompt_len + 1, (1,), generator=g))
            input_ids[row, :prompt_len] = prompt
            input_ids[row, prompt_len : prompt_len + response_len] = torch.randint(
                0, VOCAB, (response_len,), generator=g
            )
            attention_mask[row, : prompt_len + response_len] = 1
            loss_mask[row, prompt_len - 1 : prompt_len + response_len - 1] = True
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        # _left_align_batch pads position_ids with 0.
        "position_ids": (attention_mask.cumsum(1) - 1).masked_fill(attention_mask == 0, 0),
        "advantages": torch.randn(rows, width, generator=g) * loss_mask,
        "loss_mask": loss_mask,
        "old_log_probs_shifted": -torch.rand(rows, width, generator=g) * loss_mask,
    }


@pytest.mark.parametrize("seed", range(4))
def test_the_on_prem_layout_round_trips_bit_for_bit(seed):
    round_trip(verl_batch(groups=5, samples=4, prompt_width=40, response_width=24, seed=seed))


def test_every_prompt_group_is_stored_once_and_the_derived_tensors_are_not_stored():
    batch = verl_batch(groups=6, samples=8, prompt_width=64, response_width=32)
    packed = round_trip(batch)
    fields = packed["fields"]
    assert fields["input_ids"]["kind"] == "ids"
    prefix = fields["input_ids"]["prefix_len"]
    assert bool((prefix >= 1).all())  # every group shares at least its prompt
    for derived in ("position_ids", "prompts", "responses"):
        assert "data" not in fields[derived], derived
    # The prompt tokens are stored once per group, not once per row.
    real_prompt_tokens = int(batch["attention_mask"][:, :64].sum())
    assert fields["input_ids"]["prefix"].numel() <= real_prompt_tokens // 8 + 6 * 32
    assert tensor_nbytes(packed) < tensor_nbytes(batch) / 8


def test_per_token_tensors_are_stored_over_the_loss_mask_only():
    batch = verl_batch(groups=3, samples=4, prompt_width=32, response_width=16)
    fields = round_trip(batch)["fields"]
    for name in ("advantages", "old_log_probs"):
        assert fields[name]["kind"] == "packed"
        assert fields[name]["support"] == "loss_mask"
        assert fields[name]["data"].numel() == int(batch["loss_mask"].sum())


@pytest.mark.parametrize("seed", range(4))
def test_the_left_aligned_cortex_layout_round_trips(seed):
    batch = left_aligned_batch(groups=4, samples=4, width=96, seed=seed)
    batch["prompt_group_ids"] = torch.arange(16) // 4
    packed = round_trip(batch)
    assert packed["fields"]["input_ids"]["prefix_len"].min() > 0
    assert packed["fields"]["position_ids"]["kind"] == "positions"
    assert tensor_nbytes(packed) < tensor_nbytes(batch) / 2


def test_grouping_is_derived_from_the_prompts_when_no_ids_are_sent():
    batch = verl_batch(groups=4, samples=4, prompt_width=32, response_width=16)
    del batch["prompt_group_ids"]
    packed = round_trip(batch)
    assert int(packed["fields"]["input_ids"]["group"].max()) == 3


def test_wrong_group_ids_cost_bytes_never_correctness():
    batch = verl_batch(groups=4, samples=4, prompt_width=32, response_width=16)
    batch["prompt_group_ids"] = torch.zeros(16, dtype=torch.int64)  # one group of unrelated rows
    packed = round_trip(batch)
    assert int(packed["fields"]["input_ids"]["prefix_len"][0]) < 32 + 16


def test_rows_that_share_nothing_are_still_packed_without_padding():
    batch = verl_batch(groups=8, samples=1, prompt_width=64, response_width=16)
    packed = round_trip(batch)
    assert tensor_nbytes(packed) < tensor_nbytes(batch) / 2


def test_a_row_with_no_valid_tokens_and_identical_rows_round_trip():
    batch = verl_batch(groups=2, samples=3, prompt_width=8, response_width=4)
    batch["attention_mask"][1] = 0
    batch["response_mask"][1] = 0
    batch["loss_mask"][1] = 0
    batch["position_ids"][1] = 1
    batch["input_ids"][1] = PAD
    batch["advantages"][1] = 0
    batch["old_log_probs"][1] = 0
    round_trip(batch)
    same = {key: value[:1].repeat(3, 1) if value.ndim == 2 else value[:3] for key, value in batch.items()}
    round_trip(same)


def test_a_single_row_round_trips():
    round_trip(verl_batch(groups=1, samples=1, prompt_width=8, response_width=4))


def test_padding_that_is_not_one_value_falls_back_to_dense_for_that_tensor_only():
    batch = verl_batch(groups=3, samples=2, prompt_width=16, response_width=8)
    batch["input_ids"][batch["attention_mask"] == 0] = torch.randint(
        0, 9, (int((batch["attention_mask"] == 0).sum()),)
    )
    batch["old_log_probs"] = batch["old_log_probs"] - 0.5  # nonzero outside the loss mask
    packed = round_trip(batch)
    assert packed["fields"]["input_ids"]["kind"] == "dense"
    assert packed["fields"]["old_log_probs"]["kind"] in ("dense", "packed")
    assert packed["fields"]["advantages"]["kind"] == "packed"


def test_position_ids_that_are_not_the_running_count_are_stored():
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    batch["position_ids"] = batch["position_ids"] + 3
    packed = round_trip(batch)
    assert packed["fields"]["position_ids"]["kind"] != "positions"


def test_prompts_that_are_not_the_ids_prefix_are_stored():
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    batch["prompts"] = batch["prompts"].flip(1)
    packed = round_trip(batch)
    assert packed["fields"]["prompts"]["kind"] != "slice"


def test_a_mask_that_is_not_zero_one_is_kept_dense():
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    batch["loss_mask"] = batch["loss_mask"] * 3
    packed = round_trip(batch)
    assert packed["fields"]["loss_mask"]["kind"] == "dense"
    assert packed["fields"]["advantages"]["kind"] == "packed"


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.int64, torch.float32])
def test_a_mask_comes_back_in_its_dtype(dtype):
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    batch["attention_mask"] = batch["attention_mask"].to(dtype)
    batch["loss_mask"] = batch["loss_mask"].to(dtype)
    round_trip(batch)


def test_floats_survive_exactly_including_nan_negative_zero_and_other_widths():
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    inside = batch["loss_mask"] != 0
    batch["advantages"][inside] = torch.tensor([float("nan"), -0.0, float("inf"), 1e-38, -3.5] * 100)[
        : int(inside.sum())
    ]
    batch["bf16"] = (torch.randn(4, 24) * inside).to(torch.bfloat16)
    batch["f64"] = torch.randn(4, 24, dtype=torch.float64) * inside
    packed = round_trip(batch)
    assert packed["fields"]["advantages"]["kind"] == "packed"
    got = unpack_rows(packed)["advantages"][inside]
    assert torch.equal(got.view(torch.int32), batch["advantages"][inside].view(torch.int32))  # inside the mask: bits


def test_a_nan_in_the_padding_keeps_the_tensor_dense():
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    batch["advantages"][batch["loss_mask"] == 0] = float("nan")
    packed = round_trip(batch)
    assert packed["fields"]["advantages"]["kind"] in ("dense", "packed")
    assert packed["fields"]["advantages"].get("support") != "loss_mask"


def test_padding_that_is_mostly_one_value_packs_with_its_exceptions_stored_exactly():
    # SkyRL pads old_log_probs with the pad token id, except a zero in column 0 and stray cells.
    batch = verl_batch(groups=3, samples=4, prompt_width=32, response_width=16)
    valid = batch["attention_mask"] != 0
    pad = float(151643)
    batch["old_log_probs"] = torch.where(valid, -torch.rand(valid.shape), torch.full(valid.shape, pad))
    batch["old_log_probs"][:, 0] = 0.0
    batch["old_log_probs"][1, 2] = float("nan")
    batch["old_log_probs"][2, 3] = -0.0
    packed = round_trip(batch)
    spec = packed["fields"]["old_log_probs"]
    assert spec["kind"] == "packed" and spec["support"] == "attention_mask"
    assert float(spec["fill"]) == pad
    assert spec["exceptions"]["index"].numel() <= 12 + 2
    restored = unpack_rows(packed)["old_log_probs"]
    assert bool(restored[1, 2].isnan()) and torch.signbit(restored[2, 3]) and restored[0, 0] == 0


def test_the_cheapest_support_wins_when_a_smaller_mask_needs_too_many_exceptions():
    batch = verl_batch(groups=2, samples=4, prompt_width=32, response_width=16)
    valid = batch["attention_mask"] != 0
    batch["old_log_probs"] = torch.where(valid, -torch.rand(valid.shape), torch.zeros(valid.shape))
    packed = round_trip(batch)
    assert packed["fields"]["old_log_probs"]["support"] == "attention_mask"
    assert "exceptions" not in packed["fields"]["old_log_probs"]


def test_tokens_beyond_int32_stay_int64():
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    batch["input_ids"][batch["attention_mask"] != 0] += 2**40
    packed = round_trip(batch)
    assert packed["fields"]["input_ids"]["suffix"].dtype == torch.int64


def test_tokens_that_fit_are_sent_as_int32():
    packed = round_trip(verl_batch(groups=2, samples=2, prompt_width=16, response_width=8))
    assert packed["fields"]["input_ids"]["suffix"].dtype == torch.int32


def test_non_row_values_are_carried_and_keep_their_place():
    batch = verl_batch(groups=2, samples=2, prompt_width=8, response_width=4)
    batch = {"first": 7, **batch, "name": "step-3", "vector": torch.arange(5.0), "nested": {"a": [1, 2]}}
    round_trip(batch)


def test_a_request_needs_input_ids_and_attention_mask():
    with pytest.raises(ValueError):
        pack_rows({"input_ids": torch.zeros(2, 3, dtype=torch.int64)})
    with pytest.raises(ValueError):
        pack_rows({"input_ids": torch.zeros(2, 3), "attention_mask": torch.zeros(2, 4)})


def test_an_unpacked_request_is_refused_by_unpack_rows():
    with pytest.raises(ValueError):
        unpack_rows({"fields": {}})


# ── whole requests ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_an_on_prem_request_round_trips_and_keeps_its_meta_and_processing():
    batch = verl_batch(groups=3, samples=4, prompt_width=32, response_width=16)
    body = {
        "batch": batch,
        "meta": {"temperature": 1.0, "max_prompt_len": 32, "zorro_train_enable": True},
        "processing": {"post": ["compute_logprobs"], "loss_fn": "grpo", "config": {"clip": 0.2}},
    }
    packed = pack_request(body)
    assert packed[packed_rows.KEY] == packed_rows.FORMAT
    assert "batch" not in packed and packed["meta"] == body["meta"] and packed["processing"] == body["processing"]
    restored = unpack_request(wire.loads(wire.dumps(packed)))
    assert_same(restored["batch"], batch)
    assert restored["meta"] == body["meta"] and restored["processing"] == body["processing"]
    assert tensor_nbytes(packed) < tensor_nbytes(body) / 8


def test_a_cortex_request_stores_the_input_ids_both_sections_carry_once():
    base = left_aligned_batch(groups=3, samples=4, width=80)
    body = {
        "args": (),
        "kwargs": {
            "input_ids": base["input_ids"],
            "attention_mask": base["attention_mask"],
            "position_ids": base["position_ids"],
        },
        "context": {
            "input_ids": base["input_ids"],
            "advantages": base["advantages"],
            "loss_mask": base["loss_mask"],
            "old_log_probs_shifted": base["old_log_probs_shifted"],
            "prompt_group_ids": torch.arange(12) // 4,
            "temperature": 1.0,
        },
        "processing": {"post": ["compute_logprobs"], "loss_fn": "grpo"},
    }
    packed = pack_request(body)
    fields = packed["frame"]["fields"]
    assert fields["context.input_ids"]["kind"] == "alias"
    assert fields["context.advantages"]["support"] == "context.loss_mask"
    restored = unpack_request(packed)
    assert_same(restored["kwargs"], body["kwargs"])
    assert_same(restored["context"], body["context"])
    assert restored["processing"] == body["processing"] and restored["args"] == ()
    assert tensor_nbytes(packed) < tensor_nbytes(body) / 3


def test_a_cortex_zorro_request_keeps_its_prompts_block_for_free():
    batch = verl_batch(groups=3, samples=4, prompt_width=32, response_width=16)
    body = {
        "kwargs": {k: batch[k] for k in ("input_ids", "attention_mask", "prompts", "position_ids", "response_mask")},
        "context": {
            "input_ids": batch["input_ids"],
            "advantages": batch["advantages"],
            "loss_mask": batch["loss_mask"],
            "old_log_probs_shifted": batch["old_log_probs"],
            "prompt_group_ids": batch["prompt_group_ids"],
        },
    }
    packed = pack_request(body)
    fields = packed["frame"]["fields"]
    assert fields["kwargs.prompts"]["kind"] == "slice"
    restored = unpack_request(wire.loads(wire.dumps(packed)))
    assert_same(restored["kwargs"], body["kwargs"])
    assert_same(restored["context"], body["context"])


def test_a_request_keeps_its_key_order_and_its_empty_sections():
    base = left_aligned_batch(groups=2, samples=2, width=24)
    body = {
        "meta": {"temperature": 1.0},
        "kwargs": {"input_ids": base["input_ids"], "attention_mask": base["attention_mask"]},
        "args": (),
        "context": {},
    }
    restored = unpack_request(wire.loads(wire.dumps(pack_request(body))))
    assert list(restored) == list(body)
    assert restored["context"] == {} and restored["args"] == ()
    assert_same(restored["kwargs"], body["kwargs"])


# ── server -> worker shards ──────────────────────────────────────────────────────────────────────────────────────────
def test_split_shards_round_trip_and_stop_carrying_the_whole_request():
    batch = verl_batch(groups=4, samples=4, prompt_width=48, response_width=24)
    batch["uids"] = [f"uid-{row}" for row in range(16)]
    shards = split_dict(batch, 4)
    for shard in shards:
        packed = pack_shard_rows(shard)
        assert is_packed(packed)
        restored = unpack_shard_rows(pickle.loads(pickle.dumps(packed)))
        assert list(restored) == list(shard) and restored["uids"] == shard["uids"]
        assert_same(
            {k: v for k, v in restored.items() if k != "uids"}, {k: v for k, v in shard.items() if k != "uids"}
        )
        # A row view pickles its whole storage; the packed shard pickles only its own rows.
        assert len(pickle.dumps(packed)) < len(pickle.dumps(shard)) / 8


def test_a_dense_fallback_field_of_a_shard_does_not_carry_the_other_rows():
    batch = verl_batch(groups=2, samples=4, prompt_width=16, response_width=8)
    batch["noise"] = torch.randn(batch["input_ids"].shape)
    shard = split_dict(batch, 2)[1]
    packed = pack_shard_rows(shard)
    data = packed["fields"]["noise"]["data"]
    assert packed["fields"]["noise"]["kind"] == "dense"
    assert data.untyped_storage().nbytes() == data.numel() * data.element_size()
    assert_same(unpack_shard_rows(packed), shard)


def test_microbatch_lists_pack_entry_by_entry_and_unpackable_batches_pass_through():
    batch = verl_batch(groups=2, samples=2, prompt_width=16, response_width=8)
    microbatches = [dict(batch), {"input_ids": batch["input_ids"], "labels": batch["input_ids"]}]
    packed = pack_shard_rows(microbatches)
    assert is_packed(packed[0]) and packed[1] is microbatches[1]
    restored = unpack_shard_rows(packed)
    assert_same(restored[0], microbatches[0])
    assert restored[1] is microbatches[1]
    assert pack_shard_rows(packed[0]) is packed[0]
    assert pack_shard_rows(None) is None and unpack_shard_rows(None) is None


def test_a_request_with_nothing_to_pack_is_returned_unchanged():
    body = {"prompts": [[1, 2]], "sampling_params": {"max_tokens": 4}}
    assert pack_request(body) == body
    assert unpack_request(body) == body


def test_unpack_if_packed_decodes_a_packed_body_and_passes_any_other_body_through():
    body = {"batch": verl_batch(2, 3, 12, 8), "meta": {"max_prompt_len": 4}}
    assert_same(packed_rows.unpack_if_packed(pack_request(body))["batch"], body["batch"])
    assert packed_rows.unpack_if_packed(body) is body
    assert packed_rows.unpack_if_packed(b"raw") == b"raw"


@pytest.mark.parametrize(
    "value, expected",
    [("1", True), ("true", True), (" Yes ", True), ("0", False), ("Off", False), ("", None), ("maybe", None)],
)
def test_requested_by_env_reads_the_shared_switch(monkeypatch, value, expected):
    monkeypatch.setenv(packed_rows.ENV_REQUESTED, value)
    assert packed_rows.requested_by_env() is expected
    monkeypatch.delenv(packed_rows.ENV_REQUESTED)
    assert packed_rows.requested_by_env() is None


@pytest.mark.parametrize("default", [True, False])
def test_resolve_requested_prefers_the_setting_then_the_env_then_the_backend_default(monkeypatch, default):
    monkeypatch.delenv(packed_rows.ENV_REQUESTED, raising=False)
    assert packed_rows.resolve_requested(None, default=default) is default
    monkeypatch.setenv(packed_rows.ENV_REQUESTED, "1")
    assert packed_rows.resolve_requested(None, default=default) is True
    monkeypatch.setenv(packed_rows.ENV_REQUESTED, "0")
    assert packed_rows.resolve_requested(None, default=default) is False
    assert packed_rows.resolve_requested(True, default=default) is True
    monkeypatch.setenv(packed_rows.ENV_REQUESTED, "1")
    assert packed_rows.resolve_requested(False, default=default) is False


# ── a shard in the Cortex head's layout: tensors at the top level and in ``context`` ───────────────────────────────

FLAT_ROWS, FLAT_COLUMNS = 3, 48


def _flat_rows() -> dict:
    lengths = torch.tensor([5, 48, 20])
    mask = (torch.arange(FLAT_COLUMNS) < lengths[:, None]).long()
    input_ids = torch.randint(1, 1000, (FLAT_ROWS, FLAT_COLUMNS)).masked_fill(mask == 0, 0)
    position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    return {"input_ids": input_ids, "attention_mask": mask, "position_ids": position_ids, "loss_mask": mask.clone()}


def _assert_flat_same(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            _assert_flat_same(actual[key], expected[key])
    elif isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype and torch.equal(actual, expected)
    else:
        assert actual == expected


def _flat_shard() -> dict:
    rows = _flat_rows()
    advantages = torch.randn(FLAT_ROWS, FLAT_COLUMNS) * rows["loss_mask"]
    return {
        "input_ids": rows["input_ids"],
        "dss_call_plan": [("call", 0, [0, 1])],
        "attention_mask": rows["attention_mask"],
        "prompt_group_ids": torch.tensor([7, 7, 9]),
        "context": {
            "input_ids": rows["input_ids"].clone(),
            "temperature": torch.tensor(1.0),
            "advantages": advantages,
            "loss_mask": rows["loss_mask"],
            "tag": "rl",
        },
        "processing": {"loss_fn": "ppo", "scale": torch.tensor([0.5])},
        "position_ids": rows["position_ids"],
        "dss_shard_rows": FLAT_ROWS,
        "rr_sample_ids": ["a", "b", "c"],
    }


def test_a_flat_shard_crosses_to_its_worker_packed_and_arrives_as_it_left():
    shard = _flat_shard()
    packed = packed_rows.pack_flat_shard(shard)
    assert not any(torch.is_tensor(value) for value in packed.values())
    assert set(packed["context"]) == {"tag"}
    assert packed["processing"] is shard["processing"]
    assert len(pickle.dumps(packed)) < len(pickle.dumps(shard))
    _assert_flat_same(packed_rows.unpack_flat_shard(pickle.loads(pickle.dumps(packed))), shard)


def test_a_flat_shard_of_views_stops_carrying_the_whole_request():
    whole = {key: torch.cat([value] * 50) for key, value in _flat_rows().items()}
    shard = {key: value[:FLAT_ROWS] for key, value in whole.items()}
    packed = packed_rows.pack_flat_shard(shard)
    assert len(pickle.dumps(packed)) * 20 < len(pickle.dumps(shard))
    _assert_flat_same(packed_rows.unpack_flat_shard(packed), shard)


@pytest.mark.parametrize(
    "shard",
    [
        {"packed_microbatches": [torch.arange(10)], "dss_shard_rows": 2},
        {"input_ids": torch.ones(2, 4, dtype=torch.long), "context": None},
    ],
    ids=["dispatch-packed", "no-attention-mask"],
)
def test_a_flat_shard_without_rows_to_pack_crosses_as_it_is(shard):
    assert packed_rows.pack_flat_shard(shard) is shard
    assert packed_rows.unpack_flat_shard(shard) is shard


def test_a_flat_shard_without_context_keeps_none():
    shard = {**_flat_rows(), "context": None}
    _assert_flat_same(packed_rows.unpack_flat_shard(packed_rows.pack_flat_shard(shard)), shard)


# ── prompts of left-aligned rows ───────────────────────────────────────────────────────────────────────────────────


def left_aligned_with_prompts(groups: int, samples: int, prompt_width: int, response_width: int) -> dict:
    """``verl_batch`` rows moved to the start of their columns, as the Cortex adapter sends a request that does not
    use ZoRRo layout: ``input_ids`` and the mask are left-aligned (padded with 0), ``prompts`` is left as it was, so it
    is no longer the left slice of ``input_ids``."""
    batch = verl_batch(groups, samples, prompt_width, response_width)
    ids, mask, old_prompts = batch["input_ids"], batch["attention_mask"], batch["prompts"]
    new_ids = torch.zeros_like(ids)
    new_mask = torch.zeros_like(mask)
    for row in range(ids.shape[0]):
        real = ids[row][mask[row] != 0]
        new_ids[row, : real.numel()] = real
        new_mask[row, : real.numel()] = 1
    position_ids = (new_mask.cumsum(1) - 1).masked_fill(new_mask == 0, 1)
    return {"input_ids": new_ids, "attention_mask": new_mask, "prompts": old_prompts, "position_ids": position_ids}


def test_right_aligned_prompts_of_left_aligned_rows_pack_to_their_lengths_and_round_trip():
    tensors = left_aligned_with_prompts(5, 4, 48, 16)
    assert not torch.equal(tensors["prompts"], tensors["input_ids"][:, :48])
    frame = pack_rows(tensors)
    assert frame["fields"]["prompts"]["kind"] == "tail"
    assert tensor_nbytes(frame["fields"]["prompts"]) < 20 * 4 + 16  # a length per row, not the 20 x 48 tokens
    assert_same(unpack_rows(pickle.loads(pickle.dumps(frame))), tensors)


def test_prompts_that_are_not_the_leading_ids_stay_dense_and_exact():
    tensors = left_aligned_with_prompts(3, 4, 32, 8)
    tensors["prompts"] = torch.randint(0, VOCAB, tensors["prompts"].shape)
    frame = pack_rows(tensors)
    assert frame["fields"]["prompts"]["kind"] == "dense"
    assert_same(unpack_rows(frame), tensors)


def test_right_aligned_prompts_with_a_full_width_row_round_trip():
    tensors = left_aligned_with_prompts(2, 3, 24, 6)
    tensors["prompts"][0] = tensors["input_ids"][0, :24]  # one row's prompt fills every column
    frame = pack_rows(tensors)
    assert frame["fields"]["prompts"]["kind"] in {"tail", "dense"}
    assert_same(unpack_rows(frame), tensors)


# ── ARCTIC_PACKED_VERIFY ───────────────────────────────────────────────────────────────────────────────────────────


def test_pack_for_wire_packs_like_pack_request_and_verifies_when_asked(monkeypatch):
    body = {"batch": verl_batch(2, 3, 12, 8), "meta": {"max_prompt_len": 12}}
    monkeypatch.delenv(packed_rows.ENV_VERIFY, raising=False)
    assert is_packed(packed_rows.pack_for_wire(body))
    monkeypatch.setenv(packed_rows.ENV_VERIFY, "1")
    assert is_packed(packed_rows.pack_for_wire(body))
    left_aligned = {"kwargs": left_aligned_with_prompts(3, 4, 24, 6), "context": {}}
    assert is_packed(packed_rows.pack_for_wire(left_aligned))


def test_verification_stops_a_run_whose_decode_differs(monkeypatch):
    body = {"batch": verl_batch(2, 3, 12, 8)}
    monkeypatch.setenv(packed_rows.ENV_VERIFY, "1")
    real_unpack = packed_rows.unpack_request

    def corrupt(packed):
        out = real_unpack(packed)
        out["batch"]["advantages"] = out["batch"]["advantages"] + 1
        return out

    monkeypatch.setattr(packed_rows, "unpack_request", corrupt)
    with pytest.raises(RuntimeError, match="batch.advantages"):
        packed_rows.pack_for_wire(body)


def test_differences_names_what_does_not_match():
    a = {"x": torch.tensor([0.0, 1.0]), "y": [torch.tensor([1]), 2], "z": "s"}
    assert packed_rows.differences(dict(a), a) == []
    assert (
        packed_rows.differences({**a, "x": torch.tensor([-0.0, 1.0])}, a) == []
    )  # a zero of either sign is one value
    assert packed_rows.differences({**a, "x": torch.tensor([0.0, 2.0])}, a) == ["x"]
    assert packed_rows.differences({**a, "y": [torch.tensor([1]), 3]}, a) == ["y[1]"]
    assert packed_rows.differences({**a, "x": torch.tensor([0, 1])}, a) == ["x"]  # dtype
