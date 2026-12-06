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


"""``update_to_predict_next``: verl's update payload moves onto the logits that score each token, and declares it."""

import pytest
import torch

from arctic_platform.integrations.verl.update_frame import left_pad_response_tensors
from arctic_platform.integrations.verl.update_frame import update_to_predict_next


def _payload(**meta):
    # Row 0: prompt [5, 6, 7] then response [8, 9] then one pad; row 1: left pad, prompt [5, 6], response [8].
    ids = torch.tensor([[5, 6, 7, 8, 9, 0], [0, 5, 6, 8, 0, 0]])
    response = torch.tensor([[0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 0, 0]])
    values = torch.arange(1, 13, dtype=torch.float32).reshape(2, 6) * response
    batch = {
        "input_ids": ids,
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0]]),
        "response_mask": response,
        "loss_mask": response.clone(),
        "advantages": values.clone(),
        "old_log_probs": values.clone(),
    }
    return {"batch": batch, "meta": dict(meta)}


def test_every_token_tensor_moves_one_column_left_and_the_request_declares_it():
    payload = _payload()
    before = {key: value.clone() for key, value in payload["batch"].items()}
    update_to_predict_next(payload)
    batch = payload["batch"]
    assert payload["meta"]["loss_frame"] == "predict_next"
    assert "old_log_probs" not in batch  # a predict-next snapshot goes by its own name
    for key in ("response_mask", "loss_mask", "advantages", "old_log_probs_shifted"):
        source = "old_log_probs" if key == "old_log_probs_shifted" else key
        assert torch.equal(batch[key][:, :-1], before[source][:, 1:]) and not batch[key][:, -1].any(), key
    # The first response token is scored by the last prompt token's logit.
    assert batch["response_mask"].tolist() == [[0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0]]
    assert torch.equal(batch["input_ids"], before["input_ids"])
    assert torch.equal(batch["attention_mask"], before["attention_mask"])


def test_the_same_tensor_under_two_names_is_not_moved_twice():
    payload = _payload()
    payload["batch"]["loss_mask"] = payload["batch"]["response_mask"]
    update_to_predict_next(payload)
    assert torch.equal(payload["batch"]["loss_mask"], payload["batch"]["response_mask"])
    assert payload["batch"]["loss_mask"].sum() == 3


def test_a_zorro_update_stays_token_aligned_and_declares_nothing():
    payload = _payload(zorro_train_enable=True)
    before = {key: value.clone() for key, value in payload["batch"].items()}
    update_to_predict_next(payload)
    assert "loss_frame" not in payload["meta"]
    assert all(torch.equal(payload["batch"][key], before[key]) for key in before)


def test_a_tensor_that_does_not_span_the_row_is_refused():
    payload = _payload()
    payload["batch"]["old_log_probs"] = payload["batch"]["old_log_probs"][:, 3:]
    with pytest.raises(ValueError, match="old_log_probs must span the full sequence"):
        update_to_predict_next(payload)


def test_every_response_tensor_is_padded_and_then_moved_so_none_is_left_in_the_token_frame():
    # verl's tensors are response-only [B, R]; rollout_is_weights and ref_log_prob ride the same path.
    rows, width, response = 2, 6, 3
    batch = {"input_ids": torch.zeros(rows, width, dtype=torch.long)}
    for index, name in enumerate(
        ("old_log_probs", "advantages", "response_mask", "ref_log_prob", "rollout_is_weights")
    ):
        batch[name] = torch.full((rows, response), float(index + 1))
    payload = {"batch": batch, "meta": {}}
    left_pad_response_tensors(batch, width)
    assert batch["loss_mask"] is batch["response_mask"]
    assert all(batch[name].shape == (rows, width) for name in ("old_log_probs", "ref_log_prob", "rollout_is_weights"))
    update_to_predict_next(payload)
    for name, value in (
        ("old_log_probs_shifted", 1.0),
        ("advantages", 2.0),
        ("response_mask", 3.0),
        ("loss_mask", 3.0),
        ("ref_log_prob", 4.0),
        ("rollout_is_weights", 5.0),
    ):
        # The response sat in columns 3-5; one column left it sits in columns 2-4.
        assert batch[name][0].tolist() == [0.0, 0.0, value, value, value, 0.0], name
