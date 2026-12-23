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
"""Summarize a Harbor Hub training run from its log directory.

    python -m recipes.rl.harbor_hub.report ~/harbor-hub-runs/<run>

Prints the settings changed from the defaults, the Cortex job, and whether the
run is still going; each step's training metrics; each evaluation's share of
attempts fully solved (pass@1) with its standard error, pass@k over a task's
attempts, and the change from the first evaluation; and the commonest reasons
rollouts failed. Works on a run in progress.
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
from pathlib import Path

_CAUSE = re.compile(r"\(([^()]+)\)\. See ")
_JOB = re.compile(r"created cortex job (\S+)")


def steps(log_dir: Path) -> list[dict]:
    path = log_dir / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def attempts(directory: Path) -> tuple[dict[str, list[float]], collections.Counter]:
    """Each task's rewards in ``directory`` (named ``<task>_<index>_<repetition>``), and why the others failed."""
    rewards: dict[str, list[float]] = collections.defaultdict(list)
    failures: collections.Counter = collections.Counter()
    for path in sorted(directory.iterdir()):
        task = path.stem.rsplit("_", 2)[0]
        if path.suffix == ".error":
            text = path.read_text(encoding="utf-8")
            match = _CAUSE.search(text)
            failures[match.group(1) if match else text.strip().splitlines()[0][:80]] += 1
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            rewards[task].append(float(data["reward_dict"].get("reward", data["total_reward"])))
    return rewards, failures


def solved_share(rewards: dict[str, list[float]]) -> tuple[float, float, int]:
    """pass@1 over every attempt, its standard error, and the number of attempts."""
    flat = [r >= 1.0 for rs in rewards.values() for r in rs]
    p = sum(flat) / len(flat)
    return p, math.sqrt(p * (1 - p) / len(flat)), len(flat)


def describe(log_dir: Path, last_step: int | None) -> None:
    """The run's dataset, model, changed settings, Cortex job, and whether it is still going."""
    config_path = log_dir / "config.json"
    if config_path.exists():
        import chz

        from recipes.rl.harbor_hub.train import Config

        config = json.loads(config_path.read_text(encoding="utf-8"))
        defaults = chz.asdict(Config(dataset=config["dataset"]))
        changed = [
            f"{name}={value}"
            for name, value in config.items()
            if name not in ("dataset", "log_path", "cortex_config") and defaults.get(name, object()) != value
        ]
        print(
            f"{config['dataset']} on {config.get('model_name')}; changed from the defaults:"
            f" {' '.join(changed) or 'none'}"
        )
        if last_step is not None:
            print(f"Step {last_step} of {config.get('max_steps')}")
    job_path, log_path = log_dir / "cortex_job", log_dir / "run.log"
    logged = _JOB.search(log_path.read_text(encoding="utf-8")) if log_path.exists() else None
    if job_path.exists():
        print(f"Cortex job {job_path.read_text(encoding='utf-8').strip()}")
    elif logged:
        print(f"Cortex job {logged.group(1)}")
    else:
        print("No Cortex job recorded yet; the run logs it as 'created cortex job <id>'")
    pid_path = log_dir / "pid"
    if not pid_path.exists():
        print(f"No pid file in {log_dir}, so whether the run is still going is unknown")
    else:
        pid = int(pid_path.read_text().strip())
        try:
            os.kill(pid, 0)
            print(f"Process {pid} is running")
        except ProcessLookupError:
            print(f"Process {pid} has exited; the end of run.log says how")
        except PermissionError:
            print(f"Process {pid} is running as another user")


def main(log_dir: Path) -> None:
    rows = steps(log_dir)
    describe(log_dir, rows[-1]["step"] if rows else None)
    if rows:
        print()
        print("step  train/solved  train/reward  graded  sequences  eval/solved  minutes")
        for row in rows:
            cells = [row.get(k) for k in ("train/solved", "train/reward", "train/graded", "train/sequences")]
            cells = ["" if v is None else f"{v:.3g}" for v in cells]
            eval_solved = row.get("eval/solved")
            minutes = row.get("time/step", row.get("time/eval", 0)) / 60
            print(
                f"{row['step']:>4}  {cells[0]:>12}  {cells[1]:>12}  {cells[2]:>6}  {cells[3]:>9}  "
                f"{'' if eval_solved is None else f'{eval_solved:.3f}':>11}  {minutes:>7.1f}"
            )

    trajectories = log_dir / "trajectories"
    evals = sorted(trajectories.glob("step_*/eval"), key=lambda p: int(p.parent.name.split("_")[1]))
    base = None
    failures = {"eval": collections.Counter(), "train": collections.Counter()}
    if evals:
        print("\nHeld-out evaluation (fully solved = reward of 1 or more; k = attempts per task)")
    for directory in evals:
        rewards, eval_failures = attempts(directory)
        failures["eval"] += eval_failures
        if not rewards:
            continue
        p, se, n = solved_share(rewards)
        k = max(len(rs) for rs in rewards.values())
        pass_k = sum(any(r >= 1.0 for r in rs) for rs in rewards.values()) / len(rewards)
        line = f"  {directory.parent.name:>8}: pass@1 {p:.3f} ± {se:.3f} ({n} attempts)  pass@{k} {pass_k:.3f}"
        if base is None:
            base = (p, se)
        else:
            line += f"  change {p - base[0]:+.3f} ± {math.hypot(se, base[1]):.3f}"
        print(line + (f"  {sum(eval_failures.values())} failed" if eval_failures else ""))

    for directory in trajectories.glob("step_*/train"):
        failures["train"] += attempts(directory)[1]
    total = failures["eval"] + failures["train"]
    if total:
        print("\nWhy rollouts failed (Hub could not grade them)\n   eval  train  cause")
        for cause, _ in total.most_common(8):
            print(f"  {failures['eval'][cause]:>5}  {failures['train'][cause]:>5}  {cause}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).expanduser())
