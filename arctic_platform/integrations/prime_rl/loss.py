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

"""The rl loss expressed as Cortex's server-side ``grpo`` loss.

Both supported losses are a policy gradient weighted by the detached, upper-capped
importance ratio ``pi_theta / pi_inference`` -- Cortex CISPO with
``is_weight_clip_max`` (``-sg(min(r, cap)) * A * log pi_theta``). With no
``prox_logp_shifted`` in the context the server takes the behavioral (inference)
log-probs as the proximal policy, so the decoupled correction is exactly 1.

IPO's trust region masks tokens whose probability moved more than ``eps`` (the sample
line's ``ipo_threshold``). Cortex masks probability differences per advantage sign: tokens
with ``A >= 0`` whose probability rose by more than ``eps``, and tokens with ``A < 0`` whose
probability fell by more than ``eps``. IPO also masks the opposite moves, which Cortex keeps.
Masked tokens stay in the token-mean denominator on both sides. The sample line's IPO
leaves the ratio uncapped (capped here at 1e4) and adds ``kl_tau`` times the squared log
ratio, which is Cortex's ``log_ratio_sq_coef``.

The sample line's ``custom`` loss is an imported function Cortex cannot run. It applies to
the rl component only, so a run whose envs all train the ref_kl component (``opd``) never
calls it and maps as the ref_kl-only loss below.

The ref_kl component (the ``opd`` algorithm) is the teacher term of the same loss, which
adds ``teacher_tau * clamp(log pi_teacher - sg(log pi_theta), -clip, clip)`` to a token's
advantage. With a zero task advantage on ref_kl tokens this is prime-rl's ref_kl policy
gradient ``-sg(log pi_teacher - log pi_theta) * r`` clipped to ``adv_clip``: below the cap,
the CISPO gradient ``-sg(r) * A * grad log pi_theta`` equals ``-sg(A) * grad r``. A run with
no rl env caps the ratio at 1e4 (the pinned ref_kl loss's cap; the sample line's is
uncapped) instead of the rl loss's cap, and runs none of the rl loss's trust region.
``adv_clip`` is ``trainer.ref_kl.adv_clip`` where prime-rl has it, else
``cortex.training.ref_kl.adv_clip``. Differences from prime-rl:

- prime-rl drops ref_kl tokens whose probability fell by more than 0.2 below the
  sampler's. ``trust_region`` maps this to ``prob_diff_mask_max_neg``, which drops only the
  tokens whose advantage (teacher term included) is negative: a token the teacher prefers
  is kept even when its probability fell. With the ``prob_fall_mask_max`` engine option
  (``cortex.engine_options``) it maps to ``prob_fall_mask_max``, which drops them whatever
  the advantage's sign, as prime-rl does. It is on by default on the sample line, whose
  ref_kl loss also has the drift term below, and off on the micro-batch line.
- ``trust_region`` also adds ``log_ratio_sq_coef = 1e-3``, MOPD's squared-log-ratio drift
  term (the sample line's ref_kl loss has it; the pinned release's does not). Cortex applies
  it to every loss token, rl tokens of a mixed run included, normalized by the union token count.
- Cortex needs a finite ``adv_clip``: a run whose ``trainer.ref_kl.adv_clip`` is unset
  (unclipped) clips at ``cortex.training.ref_kl.adv_clip``, 5 by default.
- In a mixed run the rl loss's importance-ratio cap (and ipo's trust region) also applies to
  the ref_kl tokens, where prime-rl uses 1e4 and its own trust region.
- prime-rl normalizes each component by its own token count; Cortex's token-mean divides by
  the union. The payload rescales rl advantages by ``N / n_rl`` and sets ``teacher_tau`` to
  ``N / n_ref_kl`` so each component keeps its own normalization (``teacher_tau`` is 1 when a
  batch has no rl token).
"""

import math
from collections.abc import Sequence
from typing import Any

from ._prime_rl import CISPOLossConfig
from ._prime_rl import IPOLossConfig
from .config import DEFAULT_REF_KL_ADV_CLIP
from .config import PROB_FALL_MASK_OPTION
from .config import CortexRefKLConfig
from .config import LossComponent

MAX_IMPORTANCE_RATIO = 1e4  # the pinned ref_kl loss's cap; Cortex caps every ratio
REF_KL_PROB_DIFF_MAX = 0.2  # prime-rl's ref_kl_loss_fn one-sided trust region
REF_KL_LOG_RATIO_SQ_COEF = 1e-3  # MOPD's mismatch-KL coefficient, the sample line's ref_kl drift term


def grpo_processing(
    loss: Any,
    *,
    components: Sequence[LossComponent] = ("rl",),
    ref_kl: CortexRefKLConfig | None = None,
    engine_options: Sequence[str] = (),
) -> dict[str, Any]:
    config: dict[str, Any] = {"use_cispo_loss": True, "loss_agg_mode": "token-mean"}
    if "rl" not in components:
        config["is_weight_clip_max"] = MAX_IMPORTANCE_RATIO
    elif isinstance(loss, IPOLossConfig):
        threshold = getattr(loss, "ipo_threshold", None)
        if threshold is None:
            config["is_weight_clip_max"] = loss.max_importance_ratio
            threshold = loss.eps
        else:
            config["is_weight_clip_max"] = MAX_IMPORTANCE_RATIO
            if loss.kl_tau > 0:
                config["log_ratio_sq_coef"] = loss.kl_tau
        config["prob_diff_mask_max_pos"] = threshold
        config["prob_diff_mask_max_neg"] = threshold
    elif CISPOLossConfig is not None and isinstance(loss, CISPOLossConfig):
        config["is_weight_clip_max"] = loss.ratio_high
    else:
        raise ValueError(f"The {loss.type} loss of the rl component has no Cortex equivalent.")
    if "ref_kl" in components:
        if ref_kl is None:
            raise ValueError("The ref_kl loss component needs its Cortex mapping (cortex.training.ref_kl).")
        adv_clip = DEFAULT_REF_KL_ADV_CLIP if ref_kl.adv_clip is None else ref_kl.adv_clip
        config["teacher_tau"] = 1.0
        config["teacher_clip"] = adv_clip
        config["teacher_clip_negative"] = adv_clip
        if ref_kl.trust_region:
            if "prob_diff_mask_max_neg" in config:
                raise ValueError("The ipo trust region already sets prob_diff_mask_max_neg; drop ref_kl.trust_region.")
            if config.get("log_ratio_sq_coef", REF_KL_LOG_RATIO_SQ_COEF) != REF_KL_LOG_RATIO_SQ_COEF:
                raise ValueError("The ipo kl_tau already sets log_ratio_sq_coef; drop ref_kl.trust_region.")
            if PROB_FALL_MASK_OPTION in engine_options:
                config["prob_fall_mask_max"] = REF_KL_PROB_DIFF_MAX
            else:
                config["prob_diff_mask_max_neg"] = REF_KL_PROB_DIFF_MAX
            config["log_ratio_sq_coef"] = REF_KL_LOG_RATIO_SQ_COEF
    return {"post": ["compute_logprobs"], "loss_fn": "grpo", "config": config}


def with_teacher_tau(processing: dict[str, Any], teacher_tau: float) -> dict[str, Any]:
    """``processing`` with this step's teacher-term weight (see ``payload.build_fwd_bwd_payload``)."""
    if "teacher_tau" not in processing["config"]:
        raise ValueError("The processing block has no teacher term to weight.")
    return {**processing, "config": {**processing["config"], "teacher_tau": teacher_tau}}


def check_teacher_term(metrics: dict[str, Any], expected_tokens: int) -> dict[str, float]:
    """Fail the step unless the server's teacher term covered exactly the ref_kl tokens.

    Returns the native trainer's ``ref_kl`` metric (mean ``log pi_teacher - log pi``) when the
    server reports it."""
    covered = metrics.get("teacher_term_token_count")
    covered = 0.0 if covered is None else float(covered)
    if covered != expected_tokens:
        raise RuntimeError(
            f"Cortex's teacher term covered {covered:g} tokens, expected the {expected_tokens} ref_kl tokens; "
            "stopping before the optimizer step."
        )
    log_ratio_sum = metrics.get("teacher_log_ratio_sum")
    if expected_tokens == 0 or not isinstance(log_ratio_sum, int | float) or not math.isfinite(log_ratio_sum):
        return {}
    return {"ref_kl": float(log_ratio_sum) / expected_tokens}
