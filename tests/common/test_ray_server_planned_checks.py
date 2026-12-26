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

"""The server refuses, before any worker runs, what a worker would refuse from its own shard's plan."""

import pytest

from arctic_platform.common.call_plan import CALL_PLAN_KEY
from arctic_platform.common.call_plan import CallPlanSettings
from arctic_platform.common.packing import CallGroup
from arctic_platform.common.packing import PlannedCall
from arctic_platform.common.ray_server import _check_planned_calls
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors.base_loss import NORMALIZES_BY_REQUEST_TOKENS
from arctic_platform.rl.processors.base_loss import BaseLoss
from arctic_platform.rl.processors.base_loss import _LegacyLossAdapter

BUDGET = CallPlanSettings(max_tokens_per_mb=16)


def _call(source, rows=(0, 1), shared=0, padding=False):
    return PlannedCall(
        groups=(CallGroup(rows=rows, shared=shared),), tokens=8, source_index=source, is_padding=padding
    )


def _shard(calls, action_masks=None):
    batch = {} if action_masks is None else {"action_masks": action_masks}
    return {"batch": batch, "meta": {}, CALL_PLAN_KEY: calls}


class _Undeclared:
    name = "undeclared"

    def __init__(self, capabilities=()):
        self.capabilities = frozenset(capabilities)

    def has_capability(self, capability):
        return capability in self.capabilities

    def declares_packed_reduction(self):
        return False


CONSTRAINING = {
    "seq_len": 4,
    "vocab_size": 8,
    "positions": [2],
    "set_indices": [0],
    "set_modes_allow": [True],
    "set_offsets": [0, 1],
    "token_ids": [3],
}


def test_a_budget_cut_shard_of_an_undeclared_loss_is_refused_before_dispatch():
    shards = [_shard([_call(0), _call(1)]), _shard([_call(0), _call(0, padding=True)])]
    with pytest.raises(ValueError, match="declares no packed reduction"):
        _check_planned_calls(shards, BUDGET, _Undeclared(), backward=True)


def test_what_a_worker_would_run_is_not_refused():
    one_call_each = [_shard([_call(0)]), _shard([_call(0)])]
    padded = [_shard([_call(0), _call(0, padding=True)])]
    cut = [_shard([_call(0), _call(1)])]
    _check_planned_calls(one_call_each, BUDGET, _Undeclared(), backward=True)
    _check_planned_calls(padded, BUDGET, _Undeclared(), backward=True)
    _check_planned_calls(cut, BUDGET, _Undeclared(), backward=False)
    _check_planned_calls(cut, BUDGET, _Undeclared({NORMALIZES_BY_REQUEST_TOKENS}), backward=True)
    _check_planned_calls(cut, CallPlanSettings(), _Undeclared(), backward=True)
    _check_planned_calls(cut, None, _Undeclared(), backward=True)
    _check_planned_calls(cut, BUDGET, None, backward=True)


def test_masks_that_constrain_a_shard_that_shares_are_refused_before_dispatch():
    sharing = _call(0, shared=3)
    with pytest.raises(ValueError, match="action_masks under prefix sharing"):
        _check_planned_calls([_shard([sharing], [CONSTRAINING, None])], BUDGET, None, backward=False)
    unconstrained = [_shard([sharing], [None, None])]
    _check_planned_calls(unconstrained, BUDGET, None, backward=False)
    _check_planned_calls([_shard([_call(0)], [CONSTRAINING, None])], BUDGET, None, backward=False)


def test_a_loss_declares_a_packed_reduction_only_when_it_supplies_one():
    def reduction(self, microbatches, config, loss_fn_name):
        return None

    class Plain(BaseLoss):
        name = "plain_loss_for_declares_test"
        _skip_registry_registration = True

        def loss(self, model_outputs, batch, meta, config, device):  # pragma: no cover - never run
            raise NotImplementedError

    class Declared(Plain):
        name = "declared_loss_for_declares_test"
        packed_reduction_callback = reduction

    assert not Plain.__new__(Plain).declares_packed_reduction()
    assert Declared.__new__(Declared).declares_packed_reduction()
    assert not resolve_loss("verl_grpo").declares_packed_reduction()
    assert _LegacyLossAdapter("bare", lambda *a, **k: None).declares_packed_reduction() is False


def test_a_padded_shard_of_an_undeclared_loss_is_refused_without_a_token_budget():
    no_budget = CallPlanSettings(gradient_accumulation_steps=2)
    padded = [_shard([_call(0), _call(1)]), _shard([_call(0), _call(0, padding=True)])]
    with pytest.raises(ValueError, match="fewer rows with tokens than gradient_accumulation_steps"):
        _check_planned_calls(padded, no_budget, _Undeclared(), backward=True)
    _check_planned_calls(padded, no_budget, _Undeclared(), backward=False)
    _check_planned_calls(padded, no_budget, _Undeclared({NORMALIZES_BY_REQUEST_TOKENS}), backward=True)
    _check_planned_calls([_shard([_call(0), _call(1)])], no_budget, _Undeclared(), backward=True)
