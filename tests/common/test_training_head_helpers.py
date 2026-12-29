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

"""Cross-coordinator request normalization and metric pooling."""

import pytest
import torch

from arctic_platform.common.training_batch import attach_global_loss_counts
from arctic_platform.common.training_batch import loss_scale_context_wins
from arctic_platform.common.training_batch import reconcile_duplicate_request_keys
from arctic_platform.common.training_metrics import action_mask_logprob_agreement_sums
from arctic_platform.common.training_metrics import logprob_agreement_metrics
from arctic_platform.common.training_metrics import merge_logprob_agreement_metrics
from arctic_platform.common.training_metrics import merge_worker_loss_metrics
from arctic_platform.common.training_metrics import pool_loss_object_metrics
from arctic_platform.common.utils.batch import combine_metric_shards
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors.base_loss import CONTEXT_WINS_LOSS_SCALE
from arctic_platform.rl.processors.base_loss import BaseLoss
from arctic_platform.testing_utils import require_torch_gpu


def test_weighted_counts_follow_worker_tensor_precedence_and_preserve_explicit_config():
    mask = torch.tensor([[0.5, 1.0], [1.0, 0.0], [0.0, 2.0]])
    ids = torch.tensor([10, 10, 20])
    batch = {
        "loss_mask": mask,
        "context": {"loss_mask": torch.ones_like(mask), "prompt_group_ids": ids},
        "processing": {"loss_fn": "ap_grpo", "config": {"loss_agg_mode": "prompt-mean", "batch_num_tokens": 9}},
    }
    reconcile_duplicate_request_keys(batch)
    attach_global_loss_counts(batch, 2, preserve_explicit_processing_loss_scale=True)
    assert batch["context"]["loss_mask"] is mask
    assert batch["batch_num_tokens"] == 4.5
    assert batch["processing"]["config"]["batch_num_tokens"] == 9
    assert batch["global_batch_size"] == 2 and batch["dp_size"] == 2
    torch.testing.assert_close(batch["context"]["prompt_token_counts"], torch.tensor([2.5, 2.5, 2.0]), rtol=0, atol=0)


@pytest.mark.parametrize("loss_fn", ["ap_grpo", "grpo"])
def test_reconcile_null_context_mask_before_grpo_callback(loss_fn):
    mask = torch.ones(2, 4)
    batch = {
        "input_ids": torch.arange(8).reshape(2, 4),
        "attention_mask": mask,
        "loss_mask": mask,
        "context": {"loss_mask": None, "advantages": mask, "old_log_probs": torch.zeros_like(mask)},
        "processing": {"loss_fn": loss_fn, "config": {}},
    }

    reconcile_duplicate_request_keys(batch)
    resolve_loss(loss_fn).batching_callback(batch)

    assert batch["context"]["loss_mask"] is mask


def test_reconcile_preserves_null_and_missing_flat_values():
    batch = {
        "flat_null": None,
        "false_value": False,
        "context": {"flat_null": None, "missing": None, "false_value": None, "context": None},
    }

    reconcile_duplicate_request_keys(batch)

    assert batch["context"] == {"flat_null": None, "missing": None, "false_value": False, "context": None}
    assert "missing" not in batch


def test_context_wins_losses_reject_conflicting_client_count():
    batch = {"loss_mask": torch.ones(2, 3), "batch_num_tokens": 5, "processing": {"loss_fn": "grpo"}}
    assert loss_scale_context_wins(resolve_loss("grpo"))
    assert not loss_scale_context_wins(resolve_loss("ap_grpo"))
    with pytest.raises(ValueError, match="top-level batch_num_tokens=5 conflicts"):
        attach_global_loss_counts(batch, 2, reject_conflicting_client_loss_scale=True)


def test_custom_loss_declares_its_own_scale_precedence():
    class CustomLoss(BaseLoss):
        _skip_registry_registration = True
        name = "custom"
        capabilities = frozenset({CONTEXT_WINS_LOSS_SCALE})

        def loss(self, model_outputs, batch, meta, config, device):
            raise NotImplementedError

    assert loss_scale_context_wins(CustomLoss())


def test_both_metric_policies_share_weighted_pairs_and_keep_their_sample_policy():
    workers = [
        {"rank": 0, "rate": 2.0, "loss.sum": 4.0, "loss.tokens": 2.0, "items_count": 2},
        {"rank": 1, "rate": 8.0, "loss.sum": 8.0, "loss.tokens": 1.0, "items_count": 3, "late": "ok"},
    ]
    onprem = combine_metric_shards(workers)
    cortex = merge_worker_loss_metrics(workers)
    assert cortex["rate"] == 2.0 and onprem["rate"] == 5.0
    assert cortex["items_count"] == onprem["items_count"] == 5.0
    assert "late" not in cortex
    pool_loss_object_metrics(workers, cortex)
    assert cortex["loss"] == onprem["loss"] == 4.0
    assert cortex["late"] == "ok"
    assert "loss.sum" not in cortex and "loss.tokens" not in cortex
    assert combine_metric_shards([None, {"x.sum": 0.0, "x.tokens": 0.0}])["x"] == 0.0
    assert combine_metric_shards([{1: "sample"}]) == {1: "sample"}


def test_logprob_agreement_pools_unequal_counts_and_extrema():
    first = logprob_agreement_metrics({"count": 1, "abs_delta_sum": 1, "abs_delta_max": 1})
    second = logprob_agreement_metrics({"count": 3, "abs_delta_sum": 9, "abs_delta_max": 5})
    metrics = merge_logprob_agreement_metrics([first, {}, second])
    assert metrics["action_mask_logprob_count_all"] == 4
    assert metrics["action_mask_logprob_abs_delta_mean_all"] == 2.5
    assert metrics["action_mask_logprob_abs_delta_max_all"] == 5


def test_logprob_statistics_apply_mask_to_source_positions():
    stats = action_mask_logprob_agreement_sums(
        train_logprobs=torch.tensor([[0.5, -0.25, 0.125, float("nan")]]),
        vllm_logprobs=torch.zeros(1, 4),
        loss_mask=torch.ones(1, 4),
        action_masks={"positions": [0, 1, 3, 99]},
    )
    assert stats["count"] == 2 and stats["trainable_count"] == 3
    assert stats["abs_delta_sum"] == 0.625
    assert stats["trainable_abs_delta_sum"] == 0.875


def test_logprob_agreement_counts_the_tokens_whose_logprobs_are_equal():
    sampler = torch.linspace(-6.0, -0.01, 8).reshape(1, -1)
    one_ulp_away = torch.nextafter(sampler, torch.zeros_like(sampler))
    train = torch.where(torch.arange(8) < 6, sampler, one_ulp_away)
    stats = action_mask_logprob_agreement_sums(
        train_logprobs=train, vllm_logprobs=sampler, loss_mask=torch.ones(1, 8), action_masks=None
    )
    assert stats["trainable_exact_count"] == 6
    metrics = merge_logprob_agreement_metrics([logprob_agreement_metrics(stats), logprob_agreement_metrics(
        {"trainable_count": 8, "trainable_exact_count": 0})])  # fmt: skip
    assert metrics["trainable_logprob_frac_exact_all"] == 6 / 16


@require_torch_gpu
def test_logprob_statistics_match_cpu_on_cuda():
    train = torch.tensor([[0.5, -0.25, 0.125, float("nan")]])
    mask = torch.ones_like(train)

    def stats(device):
        return action_mask_logprob_agreement_sums(
            train_logprobs=train.to(device),
            vllm_logprobs=torch.zeros_like(train, device=device),
            loss_mask=mask.to(device),
            action_masks={"positions": [0, 1, 3, 99]},
        )

    assert stats("cuda") == pytest.approx(stats("cpu"), rel=0, abs=1e-7)
