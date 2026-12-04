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
"""An LLM judge's ``${ARCTIC_CORTEX_ENDPOINT_TOKEN}`` is minted fresh at each grading (#618 2f)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arctic_platform.client import credentials
from arctic_platform.integrations import _cortex_shared
from arctic_platform.integrations.harbor import adapter
from arctic_platform.integrations.harbor.adapter import ENDPOINT_TOKEN_PLACEHOLDER
from arctic_platform.integrations.harbor.adapter import EndpointTokenError

JUDGE_ENV = {"REWARDKIT_JUDGE": "openai/judge", "OPENAI_API_KEY": ENDPOINT_TOKEN_PLACEHOLDER, "OTHER": "kept"}


class FakeKeyPairProvider:
    """Counts the JWTs it mints; `fail` makes it behave like a profile without a key pair."""

    made: list[FakeKeyPairProvider] = []
    fail = False

    def __init__(self, connection: str) -> None:
        self.connection = connection
        self.minted = 0
        FakeKeyPairProvider.made.append(self)

    def endpoint_jwt(self, lifetime: int = 3600) -> str:
        if FakeKeyPairProvider.fail:
            raise ValueError("profile 'training' doesn't sign in with a key pair")
        assert lifetime == adapter.ENDPOINT_TOKEN_LIFETIME_S
        self.minted += 1
        return f"jwt-{self.minted}"


@pytest.fixture(autouse=True)
def fake_provider(monkeypatch):
    FakeKeyPairProvider.made, FakeKeyPairProvider.fail = [], False
    monkeypatch.setattr(credentials, "CortexTrainingProvider", FakeKeyPairProvider)
    monkeypatch.setattr(adapter, "_endpoint_providers", {})
    monkeypatch.setenv("ARCTIC_CORTEX_CONNECTION", "training")
    monkeypatch.delenv("ARCTIC_CORTEX_ENDPOINT_TOKEN", raising=False)


def fake_trial():
    """Records the verifier env each grading method sees, as Harbor's verifier would read it."""
    trial = SimpleNamespace(config=SimpleNamespace(verifier=SimpleNamespace(env=dict(JUDGE_ENV))), seen=[])

    async def shared(*, timeout_sec, user, env=None, step_name=None, step_cfg=None):
        trial.seen.append(("shared", dict(trial.config.verifier.env)))
        return "graded"

    async def separate(*, key, timeout_sec, artifacts_dir, **kwargs):
        trial.seen.append(("separate", dict(trial.config.verifier.env)))
        return "graded"

    trial._run_shared_verifier, trial._run_separate_verifier = shared, separate
    return trial


def test_harbors_private_grading_methods_are_still_there():
    """We wrap these two private methods (see mint_endpoint_token_at_grading). If an
    upgrade moves or renames them, fail here rather than grade with a stale token."""
    Trial = pytest.importorskip("harbor.trial.trial").Trial

    for name in ("_run_shared_verifier", "_run_separate_verifier"):
        method = getattr(Trial, name)
        assert inspect.iscoroutinefunction(method)
        assert "self.config.verifier.env" in inspect.getsource(method)
    assert {"timeout_sec", "user", "env"} <= set(inspect.signature(Trial._run_shared_verifier).parameters)


def test_each_grading_gets_a_fresh_token_and_puts_the_placeholder_back():
    trial = fake_trial()
    adapter.mint_endpoint_token_at_grading(trial, dict(JUDGE_ENV))
    assert asyncio.run(trial._run_shared_verifier(timeout_sec=600, user=None)) == "graded"
    assert asyncio.run(trial._run_separate_verifier(key="k", timeout_sec=600, artifacts_dir=Path("."))) == "graded"
    assert [(where, env["OPENAI_API_KEY"], env["OTHER"]) for where, env in trial.seen] == [
        ("shared", "jwt-1", "kept"),
        ("separate", "jwt-2", "kept"),
    ]
    assert trial.config.verifier.env == JUDGE_ENV  # nothing written later holds a token
    assert len(FakeKeyPairProvider.made) == 1  # one sign-in per process, a JWT per grading


def test_the_token_never_reaches_the_environment_or_the_logs(caplog):
    trial = fake_trial()
    adapter.mint_endpoint_token_at_grading(trial, dict(JUDGE_ENV))
    with caplog.at_level(logging.DEBUG):
        asyncio.run(trial._run_shared_verifier(timeout_sec=600, user=None))
    assert not any("jwt-" in value for value in os.environ.values())
    assert "jwt-" not in caplog.text


def test_the_placeholder_is_found_only_where_it_is_used():
    assert adapter.uses_endpoint_token(JUDGE_ENV)
    assert not adapter.uses_endpoint_token({"OPENAI_API_KEY": "${ARCTIC_CORTEX_PAT}"})
    assert not adapter.uses_endpoint_token(None)


def test_the_judge_token_needs_a_connection(monkeypatch):
    monkeypatch.delenv("ARCTIC_CORTEX_CONNECTION")
    with pytest.raises(
        EndpointTokenError, match="needs a key-pair Snowflake connection profile: set ARCTIC_CORTEX_CONNECTION"
    ):
        adapter.mint_endpoint_token()


def test_the_judge_token_needs_a_key_pair_profile():
    FakeKeyPairProvider.fail = True
    with pytest.raises(EndpointTokenError, match="signs in with a key pair.*keep using \\$\\{ARCTIC_CORTEX_PAT\\}"):
        adapter.mint_endpoint_token()


def test_a_ray_task_drops_the_pat_when_the_judge_uses_the_endpoint_token():
    env = {
        "ARCTIC_CORTEX_CONNECTION": "training",
        "ARCTIC_CORTEX_PAT": "synthetic-not-a-credential",
        "HARBOR_VERIFIER_ENV": '{"OPENAI_API_KEY": "${ARCTIC_CORTEX_ENDPOINT_TOKEN}"}',
    }
    assert "ARCTIC_CORTEX_PAT" not in _cortex_shared.ray_task_env(env)


@pytest.fixture
def check_module(monkeypatch):
    recipe = Path(__file__).resolve().parents[2] / "recipes" / "rl" / "harbor"
    monkeypatch.syspath_prepend(str(recipe))
    for name in [n for n in sys.modules if n == "harbor_rl" or n.startswith("harbor_rl.")]:
        monkeypatch.delitem(sys.modules, name)
    try:
        import harbor_rl.check as check
    except ImportError as exc:  # pragma: no cover - the recipe's own deps
        pytest.skip(f"harbor_rl.check needs {exc.name}")
    return check


@pytest.mark.parametrize("problem", ["no connection", "no key pair"])
def test_the_pre_gpu_check_stops_before_running_a_trial(check_module, monkeypatch, problem):
    if problem == "no connection":
        monkeypatch.delenv("ARCTIC_CORTEX_CONNECTION")
    else:
        FakeKeyPairProvider.fail = True
    monkeypatch.setattr(check_module, "first_task_dir", lambda *a, **k: pytest.fail("ran a trial"))
    with pytest.raises(SystemExit, match="ERROR: .*ARCTIC_CORTEX_ENDPOINT_TOKEN"):
        check_module.check_first_task(
            "train.parquet", env="host", env_kwargs={}, rollouts=1, prepare_task_fn=None, verifier_env=JUDGE_ENV
        )
