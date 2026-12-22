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
"""Switching the Harbor recipe between local environments and Harbor Hub with HARBOR_ENV."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from harbor_rl import entrypoint
from test_harbor_recipe import _load_prepare_data
from test_harbor_recipe import _make_sample_harbor_task


def _publish(task_dir: Path, name: str) -> None:
    (task_dir / "task.toml").write_text(f'version = "1.0"\n\n[task]\nname = "{name}"\n', encoding="utf-8")


def test_downloaded_registry_tasks_can_run_in_either_mode(tmp_path: Path) -> None:
    prep = _load_prepare_data()
    published = _make_sample_harbor_task(tmp_path, "fix-git")
    _publish(published, "terminal-bench/fix-git")
    _make_sample_harbor_task(tmp_path, "my-task")
    train_df, _ = prep.build(tmp_path)
    rows = train_df.set_index("instance_id")
    assert rows.loc["fix-git", "harbor_hub_task"] == "terminal-bench/fix-git"
    assert rows.loc["fix-git", "harbor_task_dir"] == str(published)
    assert pd.isna(rows.loc["my-task", "harbor_hub_task"])


def test_held_out_hub_tasks_are_evaluated_and_never_trained(monkeypatch) -> None:
    prep = _load_prepare_data()
    published = [dict(task=f"org/t{i}", ref=f"sha256:{i}") for i in range(20)]
    monkeypatch.setattr(prep, "hub_dataset_tasks", lambda dataset: list(published))
    train, val = prep.build_hub("org/set", num_eval_tasks=5, num_train_tasks=8, seed=3)
    assert len(val) == 5 and len(train) == 8
    assert not set(val["harbor_hub_task"]) & set(train["harbor_hub_task"])
    again, _ = prep.build_hub("org/set", num_eval_tasks=5, num_train_tasks=8, seed=3)
    assert list(again["harbor_hub_task"]) == list(train["harbor_hub_task"])
    with pytest.raises(SystemExit, match="not both"):
        prep.build_hub("org/set", "org/other", num_eval_tasks=5)


def test_hub_tasks_come_from_every_data_file(tmp_path: Path) -> None:
    train, val = tmp_path / "train.parquet", tmp_path / "val.parquet"
    pd.DataFrame(
        dict(harbor_hub_task=["a/x", "a/x", "a/y"], harbor_hub_ref=["sha256:1", "sha256:1", None])
    ).to_parquet(train)
    pd.DataFrame(dict(harbor_hub_task=["a/z"])).to_parquet(val)
    assert entrypoint._hub_tasks([str(train), str(val)]) == [("a/x", "sha256:1"), ("a/y", None), ("a/z", None)]


def test_hub_mode_refuses_unpublished_tasks(tmp_path: Path) -> None:
    unpublished, local_only = tmp_path / "unpublished.parquet", tmp_path / "local.parquet"
    pd.DataFrame(dict(harbor_hub_task=["a/x", None])).to_parquet(unpublished)
    pd.DataFrame(dict(harbor_task_dir=["/tasks/x"])).to_parquet(local_only)
    with pytest.raises(SystemExit, match="row 1 .* not a published Harbor task"):
        entrypoint._hub_tasks([str(unpublished)])
    with pytest.raises(SystemExit, match="names no Harbor Hub tasks"):
        entrypoint._hub_tasks([str(local_only)])


def test_local_modes_refuse_data_built_from_a_hub_dataset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HARBOR_ENV", "snowflake")
    hub_only, local = tmp_path / "hub.parquet", tmp_path / "local.parquet"
    pd.DataFrame(dict(harbor_hub_task=["a/x"])).to_parquet(hub_only)
    pd.DataFrame(dict(harbor_hub_task=["a/x"], harbor_task_dir=["/tasks/x"])).to_parquet(local)
    with pytest.raises(SystemExit, match="only HARBOR_ENV=hub"):
        entrypoint._require_local_tasks(str(hub_only))
    entrypoint._require_local_tasks(str(local))


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("HARBOR_ENV_KWARGS", '{"connection": "c"}', "picks the sandbox"),
        ("HARBOR_SKILL", "/skills/SKILL.md", "driver-side agent"),
        ("HARBOR_AGENT", "harbor_rl.agent:OpenHandsHarborAgent", "registered agents"),
        ("HARBOR_API_KEY", "", "HARBOR_API_KEY"),
    ],
)
def test_hub_mode_refuses_settings_it_cannot_honor(monkeypatch, name, value, message) -> None:
    monkeypatch.setenv("HARBOR_ENV", "hub")
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    for unset in ("HARBOR_ENV_KWARGS", "HARBOR_SKILL", "HARBOR_VERIFIER_ENV", "HARBOR_AGENT"):
        monkeypatch.delenv(unset, raising=False)
    monkeypatch.setenv(name, value)
    assert entrypoint.hub_mode()
    with pytest.raises(SystemExit, match=message):
        entrypoint.check_harbor_env()


def test_hub_runs_cap_rollouts_in_flight_unless_told_otherwise(monkeypatch) -> None:
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(policy=SimpleNamespace(model=SimpleNamespace(path="Qwen/Qwen3.5-4B"))),
        generator=SimpleNamespace(max_turns=4),
    )
    for unset in ("HARBOR_MAX_CONCURRENT_ROLLOUTS", "HARBOR_AGENT_TIMEOUT_MULTIPLIER", "HARBOR_AGENT"):
        monkeypatch.delenv(unset, raising=False)
    assert entrypoint.hub_settings(cfg).max_concurrent_rollouts == 64
    monkeypatch.setenv("HARBOR_MAX_CONCURRENT_ROLLOUTS", "16")
    assert entrypoint.hub_settings(cfg).max_concurrent_rollouts == 16


def test_hub_mode_accepts_a_registered_agent(monkeypatch) -> None:
    monkeypatch.setenv("HARBOR_ENV", "hub")
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    monkeypatch.setenv("HARBOR_AGENT", "terminus-2")
    for unset in ("HARBOR_ENV_KWARGS", "HARBOR_SKILL", "HARBOR_VERIFIER_ENV"):
        monkeypatch.delenv(unset, raising=False)
    entrypoint.check_harbor_env()
