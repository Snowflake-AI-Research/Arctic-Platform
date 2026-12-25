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
"""The standalone verl and SkyRL long-context QA rewards must agree."""

from pathlib import Path
from runpy import run_path

import pytest

# Load the standalone scorers without registering environments or importing either training framework.
_RECIPES = Path(__file__).resolve().parents[2] / "recipes" / "rl"
_VERL = run_path(str(_RECIPES / "verl/long_context_qa/reward.py"))["compute_score"]
_SKYRL = run_path(str(_RECIPES / "skyrl/long_context_qa/arctic_rl/envs/long_context_qa_reward.py"))["compute_score"]


@pytest.mark.parametrize("mode", ["pure_exact_match", "format_exact_match"])
@pytest.mark.parametrize(
    "answer,ground_truth,expected",
    [
        ("", "Paris", 0.0),
        ("   ", ["Paris", "London"], 0.0),
        ("...", "Paris", 0.0),
        ("Rome", ["", "Paris"], 0.0),
        ("PARIS", ["", "Paris"], 1.0),
        ("New York", "New York City", 1.0),
        ("New York City", "New York", 1.0),
    ],
)
def test_long_context_qa_match(monkeypatch, mode, answer, ground_truth, expected):
    monkeypatch.setenv("REWARD_CALC_TYPE", mode)
    solution = rf"Final answer: \boxed{{{answer}}}"
    assert _VERL(solution_str=solution, ground_truth=ground_truth) == expected
    assert _SKYRL(solution_str=solution, ground_truth=ground_truth) == {"score": expected}
