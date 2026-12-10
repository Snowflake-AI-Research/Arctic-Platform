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

"""The processing block of Cortex's grpo loss for rl, ref_kl and mixed runs."""

from __future__ import annotations

import pytest
from prime_rl.configs.trainer import CISPOLossConfig
from prime_rl.configs.trainer import IPOLossConfig

from arctic_platform.integrations.prime_rl.config import CortexRefKLConfig
from arctic_platform.integrations.prime_rl.loss import grpo_processing
from arctic_platform.integrations.prime_rl.loss import with_teacher_tau

CISPO = CISPOLossConfig(ratio_low=0.0, ratio_high=3.0)
IPO = IPOLossConfig()
BASE = {"use_cispo_loss": True, "loss_agg_mode": "token-mean"}


def test_rl_processing_is_unchanged():
    assert grpo_processing(CISPO) == {
        "post": ["compute_logprobs"],
        "loss_fn": "grpo",
        "config": {**BASE, "is_weight_clip_max": 3.0},
    }
    assert grpo_processing(IPO)["config"] == {
        **BASE,
        "is_weight_clip_max": IPO.max_importance_ratio,
        "prob_diff_mask_max_pos": IPO.eps,
        "prob_diff_mask_max_neg": IPO.eps,
    }


@pytest.mark.parametrize("loss", [CISPO, IPO], ids=["cispo", "ipo"])
def test_ref_kl_processing(loss):
    """A pure-opd run ignores the rl loss: pinned ref_kl cap, no trust region, the teacher term on."""
    config = grpo_processing(loss, components=["ref_kl"], ref_kl=CortexRefKLConfig(adv_clip=5.0))["config"]
    assert config == {
        **BASE,
        "is_weight_clip_max": 1e4,
        "teacher_tau": 1.0,
        "teacher_clip": 5.0,
        "teacher_clip_negative": 5.0,
    }


def test_ref_kl_trust_region():
    ref_kl = CortexRefKLConfig(adv_clip=2.0, trust_region=True)
    config = grpo_processing(CISPO, components=["ref_kl"], ref_kl=ref_kl)["config"]
    assert config["prob_diff_mask_max_neg"] == 0.2
    assert config["log_ratio_sq_coef"] == 1e-3
    assert config["teacher_clip"] == config["teacher_clip_negative"] == 2.0


def test_mixed_processing_keeps_the_rl_loss():
    config = grpo_processing(CISPO, components=["rl", "ref_kl"], ref_kl=CortexRefKLConfig())["config"]
    assert config["is_weight_clip_max"] == 3.0
    assert config["teacher_tau"] == 1.0
    with pytest.raises(ValueError, match="already sets prob_diff_mask_max_neg"):
        grpo_processing(IPO, components=["rl", "ref_kl"], ref_kl=CortexRefKLConfig(trust_region=True))


def test_ref_kl_needs_its_mapping():
    with pytest.raises(ValueError, match="cortex.training.ref_kl"):
        grpo_processing(CISPO, components=["ref_kl"])


def test_with_teacher_tau_copies():
    processing = grpo_processing(CISPO, components=["rl", "ref_kl"], ref_kl=CortexRefKLConfig())
    weighted = with_teacher_tau(processing, 2.4)
    assert weighted["config"]["teacher_tau"] == 2.4
    assert processing["config"]["teacher_tau"] == 1.0
    with pytest.raises(ValueError, match="no teacher term"):
        with_teacher_tau(grpo_processing(CISPO), 2.0)
