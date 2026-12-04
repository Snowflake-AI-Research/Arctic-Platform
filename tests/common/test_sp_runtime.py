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

"""Independent packed dispatch and SFT scheduling parity checks."""

import pytest
import torch
import torch.nn.functional as F

from arctic_platform.common.packing import select_rows
from arctic_platform.common.sp_runtime.data_plane import PACKED_MICROBATCHES_KEY
from arctic_platform.common.sp_runtime.data_plane import dispatch_batch
from arctic_platform.common.sp_runtime.sft import build_sft_microbatch_steps
from arctic_platform.common.sp_runtime.sft import pop_sft_request_config
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal


class _BalancedBatch:
    """Two unequal DP shards to exercise request-wide padding."""

    def __init__(self, batch, num_shards):
        assert num_shards == 2
        self.batch = batch

    def row_groups(self):
        return [[0, 1, 2], [3]]

    def shards(self):
        return [select_rows(self.batch, torch.tensor(rows), 4) for rows in self.row_groups()]

    def attach_global_loss_counts(self, **kwargs):
        pass


def test_packed_sp_sft_matches_unsharded_loss_gradient_and_update():
    set_seed(2)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 0], [2, 5, 7, 9, 0, 0], [3, 4, 8, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]])
    labels = ids.masked_fill(mask == 0, -100)
    weights = torch.tensor(
        [[1, 0.5, 1, 0.25, 1, 0], [0.5, 1, 0, 1, 0, 0], [1, 0.25, 1, 0, 0, 0], [1, 0.5, 0, 0, 0, 0]],
        dtype=torch.float64,
    )
    initial = torch.randn(12, 12, dtype=torch.float64)
    reference = initial.clone().requires_grad_()
    prediction = reference[ids[:, :-1]]
    target = labels[:, 1:]
    effective = weights[:, :-1] * (target != -100)
    reference_loss = (
        F.cross_entropy(prediction.reshape(-1, 12), target.reshape(-1), reduction="none").reshape_as(effective)
        * effective
    ).sum() / effective.sum()
    reference_loss.backward()

    dispatch = dispatch_batch(
        {"input_ids": ids, "attention_mask": mask, "labels": labels, "loss_mask": weights},
        4,
        2,
        attach_global_loss_counts=True,
        sft_labels_are_shifted=False,
        max_tokens_per_mb=8,
        batch_factory=_BalancedBatch,
    )
    candidate = initial.clone().requires_grad_()
    worker_losses = []
    all_steps = []
    for shard in dispatch.shards:
        config = pop_sft_request_config(dict(shard))
        steps = build_sft_microbatch_steps(shard[PACKED_MICROBATCHES_KEY], config)
        all_steps.append(steps)
        loss = candidate.sum() * 0
        for step in steps:
            tokens = step.batch["input_ids"]
            targets = step.batch["labels"]
            token_weights = step.batch["loss_mask"].to(torch.float64)
            logits = candidate[tokens]
            token_loss = F.cross_entropy(logits.reshape(-1, 12), targets.reshape(-1), reduction="none").reshape_as(
                targets
            )
            denominator = token_weights.sum()
            if denominator.item():
                loss = loss + (token_loss * token_weights).sum() / denominator * step.loss_weight
        worker_losses.append(loss)
    actual_loss = sum(worker_losses) / 2
    actual_loss.backward()
    assert [len(steps) for steps in all_steps] == [3, 3, 3, 3]
    assert [step.is_padding for step in all_steps[2]] == [False, True, True]
    assert all(
        [step.is_gradient_accumulation_boundary for step in steps] == [False, False, True] for steps in all_steps
    )
    torch_assert_close(actual_loss, reference_loss, rtol=0, atol=1e-12)
    torch_assert_close(candidate.grad, reference.grad, rtol=0, atol=1e-12)
    torch_assert_close(candidate - 0.1 * candidate.grad, reference - 0.1 * reference.grad, rtol=0, atol=1e-12)


def test_sft_loss_mask_canonicalizes_weights_and_excludes_ignored_labels():
    from arctic_platform.common.sp_runtime.loss import canonicalize_sft_loss_mask

    batch = {
        "labels": torch.tensor([[1, 2, -100, 4]]),
        "loss_mask": torch.tensor([[0.0, 0.01, 0.5, 1.0]]),
    }

    weights = canonicalize_sft_loss_mask(batch)

    assert weights is batch["loss_mask"]
    assert weights.dtype == torch.float32
    torch_assert_equal(weights, torch.tensor([[0.0, 0.01, 0.0, 1.0]]))


def test_sft_loss_mask_defaults_to_valid_label_mask():
    from arctic_platform.common.sp_runtime.loss import canonicalize_sft_loss_mask

    batch = {"labels": torch.tensor([[1, -100, 3]])}

    assert canonicalize_sft_loss_mask(batch).tolist() == [[1.0, 0.0, 1.0]]


def test_unshifted_sft_labels_align_weights_to_predicting_logits():
    from arctic_platform.common.sp_runtime.loss import canonicalize_sft_loss_mask

    batch = {
        "labels": torch.tensor([[1, 2, 3]]),
        "loss_mask": torch.tensor([[1.0, 0.5, 1.0]]),
    }

    weights = canonicalize_sft_loss_mask(batch, labels_are_shifted=False)

    torch_assert_equal(weights, torch.tensor([[1.0, 0.5, 0.0]]))


def test_unshifted_sft_labels_apply_target_ignore_mask_at_logit_positions():
    from arctic_platform.common.sp_runtime.loss import canonicalize_sft_loss_mask

    batch = {
        "labels": torch.tensor([[1, 2, -100, 4]]),
        "loss_mask": torch.ones(1, 4),
    }

    weights = canonicalize_sft_loss_mask(batch, labels_are_shifted=False)

    torch_assert_equal(weights, torch.tensor([[1.0, 0.0, 1.0, 0.0]]))


@pytest.mark.parametrize(
    "loss_mask,error",
    [
        (torch.ones(1, 2), "same shape"),
        (torch.tensor([[0.0, -0.1, 1.0]]), "non-negative"),
        (torch.tensor([[0.0, float("nan"), 1.0]]), "finite"),
        (torch.tensor([[0.0, float("inf"), 1.0]]), "finite"),
    ],
)
def test_sft_loss_mask_rejects_invalid_values(loss_mask, error):
    from arctic_platform.common.sp_runtime.loss import canonicalize_sft_loss_mask

    with pytest.raises(ValueError, match=error):
        canonicalize_sft_loss_mask(
            {
                "labels": torch.tensor([[1, 2, 3]]),
                "loss_mask": loss_mask,
            }
        )


def test_shift_sft_labels_for_logits_preserves_cross_shard_targets():
    from arctic_platform.common.sp_runtime.loss import shift_sft_labels_for_logits

    batch = {"labels": torch.tensor([[10, 11, -100, 13]])}

    shift_sft_labels_for_logits(batch)

    assert batch["labels"].tolist() == [[11, -100, 13, -100]]
