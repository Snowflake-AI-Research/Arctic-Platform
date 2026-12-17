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

from arctic_platform.integrations.prime_rl._prime_rl import CISPOLossConfig
from arctic_platform.integrations.prime_rl._prime_rl import CustomLossConfig
from arctic_platform.integrations.prime_rl._prime_rl import IPOLossConfig
from arctic_platform.integrations.prime_rl.config import CortexRefKLConfig
from arctic_platform.integrations.prime_rl.loss import grpo_processing
from arctic_platform.integrations.prime_rl.loss import with_teacher_tau

CISPO = CISPOLossConfig(ratio_low=0.0, ratio_high=3.0) if CISPOLossConfig is not None else None
IPO = IPOLossConfig()
CUSTOM = CustomLossConfig(import_path="losses.cispo_ref_kl_loss") if CustomLossConfig is not None else None
# A loss of each type this prime-rl version has; a pure-opd run never calls it.
LOSSES = [loss for loss in (CISPO, IPO, CUSTOM) if loss is not None]
BASE = {"use_cispo_loss": True, "loss_agg_mode": "token-mean"}
requires_cispo = pytest.mark.skipif(CISPO is None, reason="this prime-rl version has no cispo loss")
IPO_SAMPLE_LINE = hasattr(IPO, "ipo_threshold")


@requires_cispo
def test_cispo_processing_is_unchanged():
    assert grpo_processing(CISPO) == {
        "post": ["compute_logprobs"],
        "loss_fn": "grpo",
        "config": {**BASE, "is_weight_clip_max": 3.0},
    }


def test_ipo_processing():
    if IPO_SAMPLE_LINE:
        # Uncapped ratio, the symmetric trust region, and kl_tau's squared log ratio.
        expected = {
            "is_weight_clip_max": 1e4,
            "prob_diff_mask_max_pos": IPO.ipo_threshold,
            "prob_diff_mask_max_neg": IPO.ipo_threshold,
            "log_ratio_sq_coef": IPO.kl_tau,
        }
    else:
        expected = {
            "is_weight_clip_max": IPO.max_importance_ratio,
            "prob_diff_mask_max_pos": IPO.eps,
            "prob_diff_mask_max_neg": IPO.eps,
        }
    assert grpo_processing(IPO)["config"] == {**BASE, **expected}


@pytest.mark.skipif(not IPO_SAMPLE_LINE, reason="the pinned ipo loss has no kl_tau")
def test_ipo_without_kl_tau_adds_no_drift_term():
    config = grpo_processing(IPOLossConfig(kl_tau=0.0))["config"]
    assert "log_ratio_sq_coef" not in config


@pytest.mark.skipif(CUSTOM is None, reason="this prime-rl version has no custom loss")
def test_the_custom_loss_cannot_train_rl_tokens():
    with pytest.raises(ValueError, match="custom loss of the rl component has no Cortex equivalent"):
        grpo_processing(CUSTOM, components=["rl", "ref_kl"], ref_kl=CortexRefKLConfig(adv_clip=5.0))


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: loss.type)
def test_ref_kl_processing(loss):
    """A pure-opd run ignores the rl loss: an effectively uncapped ratio, the teacher term on."""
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
    config = grpo_processing(LOSSES[-1], components=["ref_kl"], ref_kl=ref_kl)["config"]
    assert config["prob_diff_mask_max_neg"] == 0.2
    assert config["log_ratio_sq_coef"] == 1e-3
    assert config["teacher_clip"] == config["teacher_clip_negative"] == 2.0


def test_the_fall_mask_option_maps_the_trust_region_exactly():
    """prime-rl drops a ref_kl token whose probability fell by more than 0.2 whatever its advantage's sign."""
    ref_kl = CortexRefKLConfig(adv_clip=2.0, trust_region=True)
    config = grpo_processing(LOSSES[-1], components=["ref_kl"], ref_kl=ref_kl, engine_options=["prob_fall_mask_max"])[
        "config"
    ]
    assert config["prob_fall_mask_max"] == 0.2
    assert "prob_diff_mask_max_neg" not in config
    assert config["log_ratio_sq_coef"] == 1e-3
    # Without a trust region the option adds nothing.
    config = grpo_processing(
        LOSSES[-1],
        components=["ref_kl"],
        ref_kl=CortexRefKLConfig(adv_clip=2.0, trust_region=False),
        engine_options=["prob_fall_mask_max"],
    )["config"]
    assert not {"prob_fall_mask_max", "prob_diff_mask_max_neg"} & set(config)


def test_an_unresolved_ref_kl_mapping_clips_at_five_without_a_trust_region():
    config = grpo_processing(LOSSES[-1], components=["ref_kl"], ref_kl=CortexRefKLConfig())["config"]
    assert config["teacher_clip"] == config["teacher_clip_negative"] == 5.0
    assert "prob_diff_mask_max_neg" not in config


@requires_cispo
def test_mixed_processing_keeps_the_rl_loss():
    config = grpo_processing(CISPO, components=["rl", "ref_kl"], ref_kl=CortexRefKLConfig())["config"]
    assert config["is_weight_clip_max"] == 3.0
    assert config["teacher_tau"] == 1.0


def test_the_ipo_trust_region_excludes_the_ref_kl_one():
    with pytest.raises(ValueError, match="already sets prob_diff_mask_max_neg"):
        grpo_processing(IPO, components=["rl", "ref_kl"], ref_kl=CortexRefKLConfig(trust_region=True))


def test_ref_kl_needs_its_mapping():
    with pytest.raises(ValueError, match="cortex.training.ref_kl"):
        grpo_processing(LOSSES[-1], components=["ref_kl"])


def test_with_teacher_tau_copies():
    processing = grpo_processing(IPO, components=["rl", "ref_kl"], ref_kl=CortexRefKLConfig())
    weighted = with_teacher_tau(processing, 2.4)
    assert weighted["config"]["teacher_tau"] == 2.4
    assert processing["config"]["teacher_tau"] == 1.0
    with pytest.raises(ValueError, match="no teacher term"):
        with_teacher_tau(grpo_processing(IPO), 2.0)
