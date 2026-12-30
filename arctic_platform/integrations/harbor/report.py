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
"""Summarize a Harbor Hub training run from its directory, while it runs or after.

    ct train-report ~/harbor-hub-runs/<run>
    python -m arctic_platform.integrations.harbor.report ~/harbor-hub-runs/<run> [~/harbor-hub-runs/<other>]

The summary has the settings changed from the defaults, whether the run is
still going, its Cortex job and checkpoints, each step's training metrics, each
evaluation's share of attempts fully solved (pass@1) with its standard error,
pass@k over a task's attempts, the change from the first evaluation, and the
commonest reasons rollouts failed. Given another run's directory, it also
compares their latest evaluations task by task.
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

_CAUSE = re.compile(r"\(([^()]+)\)\. See ")
_STEP_COLUMNS = ("train/solved", "train/reward", "train/graded", "train/sequences", "eval/solved")


def attempts(directory: Path) -> tuple[dict[str, list[float]], collections.Counter]:
    """Each task's rewards in ``directory``, by ``org/name``, and why its other rollouts failed."""
    rewards: dict[str, list[float]] = collections.defaultdict(list)
    failures: collections.Counter = collections.Counter()
    for path in sorted(directory.iterdir()):
        if path.suffix == ".error":
            text = path.read_text(encoding="utf-8")
            match = _CAUSE.search(text)
            failures[match.group(1) if match else text.strip().splitlines()[0][:80]] += 1
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            rewards[data["instance_id"]].append(float(data["reward_dict"].get("reward", data["total_reward"])))
    return rewards, failures


def solved_share(rewards: dict[str, list[float]]) -> tuple[float, float, int]:
    """pass@1 over every attempt, its standard error, and the number of attempts."""
    flat = [r >= 1.0 for rs in rewards.values() for r in rs]
    p = sum(flat) / len(flat)
    return p, math.sqrt(p * (1 - p) / len(flat)), len(flat)


def last_eval(run_dir: Path) -> tuple[int, dict[str, list[float]]]:
    """The step and rewards of the latest evaluation of the run in ``run_dir``. Raises ValueError if it has none."""
    for directory in reversed(_step_directories(run_dir, "eval")):
        if rewards := attempts(directory)[0]:
            return _step(directory), rewards
    raise ValueError(f"{run_dir} has no graded evaluation")


def paired_change(before: dict[str, list[float]], after: dict[str, list[float]]) -> tuple[float, float, int]:
    """How much more of each task's attempts ``after`` solved, averaged over the tasks both graded; its standard
    error; and the number of tasks.

    Tasks differ far more in difficulty than the two do in skill, so comparing task by task is what makes a small
    change visible.
    """
    changes = [
        solved_share({task: after[task]})[0] - solved_share({task: before[task]})[0]
        for task in before.keys() & after.keys()
    ]
    if len(changes) < 2:
        raise ValueError("they share fewer than two graded tasks")
    return statistics.mean(changes), statistics.stdev(changes) / math.sqrt(len(changes)), len(changes)


def compare(run_dir: Path, other: Path) -> dict[str, Any]:
    """The latest evaluation of the run in ``run_dir`` against that of the run in ``other``, on the tasks both ran."""
    step, after = last_eval(run_dir)
    other_step, before = last_eval(other)
    change, error, tasks = paired_change(before, after)
    return dict(other=str(other), step=step, other_step=other_step, change=change, standard_error=error, tasks=tasks)


def _step(directory: Path) -> int:
    return int(directory.parent.name.split("_")[1])


def _step_directories(run_dir: Path, kind: str) -> list[Path]:
    return sorted((run_dir / "trajectories").glob(f"step_*/{kind}"), key=_step)


def _by_dataset(run_dir: Path, rewards: dict[str, list[float]], per_task: int) -> dict[str, dict[str, float]]:
    """Each dataset's pass@1 and share of rollouts graded, if the run evaluates on several, ``per_task`` times."""
    path = run_dir / "tasks.json"
    split = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    datasets = {}
    for dataset, tasks in split.items():
        graded = {name: rewards[name] for name, _ in tasks["eval"] if name in rewards}
        attempted = len(tasks["eval"]) * per_task
        if attempted:
            p, _, n = solved_share(graded) if graded else (None, None, 0)
            datasets[dataset] = dict(pass_at_1=p, graded=n / attempted)
    return datasets if len(datasets) > 1 else {}


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def run_status(run_dir: Path) -> str:
    pid_path = run_dir / "pid"
    if not pid_path.exists():
        return "not started"
    try:
        os.kill(int(pid_path.read_text().strip()), 0)
    except ProcessLookupError:
        return "exited"
    except PermissionError:
        pass
    return "running"


def summarize(run_dir: Path) -> dict[str, Any]:
    """Everything the report shows, as JSON-ready values."""
    from arctic_platform.integrations.harbor.training import HubTrainingConfig

    if not (run_dir / "config.json").exists():
        raise ValueError(f"{run_dir} is not a Harbor Hub run directory: it has no config.json")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    defaults = HubTrainingConfig().model_dump(mode="json")
    steps = _lines(run_dir / "metrics.jsonl")
    job_path = run_dir / "cortex_job"

    evals, failures, base = [], {"eval": collections.Counter(), "train": collections.Counter()}, None
    for directory in _step_directories(run_dir, "eval"):
        rewards, eval_failures = attempts(directory)
        failures["eval"] += eval_failures
        if not rewards:
            continue
        p, se, n = solved_share(rewards)
        k = max(len(rs) for rs in rewards.values())
        row = dict(
            step=_step(directory),
            pass_at_1=p,
            standard_error=se,
            attempts=n,
            failed=sum(eval_failures.values()),
            k=k,
            pass_at_k=sum(any(r >= 1.0 for r in rs) for rs in rewards.values()) / len(rewards),
        )
        if by_dataset := _by_dataset(run_dir, rewards, config.get("eval_group_size", defaults["eval_group_size"])):
            row["by_dataset"] = by_dataset
        if base is None:
            base = rewards
        elif len(base.keys() & rewards.keys()) > 1:
            change, change_se, _ = paired_change(base, rewards)
            row.update(change=change, change_standard_error=change_se)
        evals.append(row)
    for directory in _step_directories(run_dir, "train"):
        failures["train"] += attempts(directory)[1]
    causes = (failures["eval"] + failures["train"]).most_common(8)

    return dict(
        run_dir=str(run_dir),
        dataset=config.get("dataset"),
        model_name=config.get("model_name"),
        changed_settings={k: v for k, v in config.items() if k in defaults and defaults[k] != v},
        status=run_status(run_dir),
        step=steps[-1]["step"] if steps else None,
        max_steps=config.get("max_steps"),
        cortex_job=job_path.read_text(encoding="utf-8").strip() if job_path.exists() else None,
        checkpoints=_lines(run_dir / "checkpoints.jsonl"),
        steps=[
            dict(step=row["step"], minutes=row.get("time/step", row.get("time/eval", 0)) / 60)
            | {name: row[name] for name in _STEP_COLUMNS if name in row}
            for row in steps
        ],
        evals=evals,
        failures=[
            dict(cause=cause, eval=failures["eval"][cause], train=failures["train"][cause]) for cause, _ in causes
        ],
    )


def format_report(summary: dict[str, Any]) -> str:
    """The summary as text for a person."""
    changed = " ".join(f"{k}={v}" for k, v in summary["changed_settings"].items()) or "none"
    lines = [
        f"{summary['dataset']} on {summary['model_name']}; changed from the defaults: {changed}",
        (
            f"Step {summary['step'] if summary['step'] is not None else '-'} of {summary['max_steps']}, "
            f"{summary['status']}; Cortex job {summary['cortex_job'] or 'not created yet'}"
        ),
    ]
    if summary["steps"]:
        lines += ["", "step  train/solved  train/reward  graded  sequences  eval/solved  minutes"]
        for row in summary["steps"]:
            cells = ["" if row.get(name) is None else f"{row[name]:.3g}" for name in _STEP_COLUMNS]
            lines.append(
                f"{row['step']:>4}  {cells[0]:>12}  {cells[1]:>12}  {cells[2]:>6}  {cells[3]:>9}  {cells[4]:>11}  "
                f"{row['minutes']:>7.1f}"
            )
    if summary["evals"]:
        lines += ["", "Held-out evaluation (fully solved = reward of 1 or more; k = attempts per task)"]
        for row in summary["evals"]:
            line = (
                f"  step {row['step']:>3}: pass@1 {row['pass_at_1']:.3f} ± {row['standard_error']:.3f} "
                f"({row['attempts']} attempts)  pass@{row['k']} {row['pass_at_k']:.3f}"
            )
            if "change" in row:
                line += f"  change {row['change']:+.3f} ± {row['change_standard_error']:.3f}"
            lines.append(line + (f"  {row['failed']} failed" if row["failed"] else ""))
            for name, part in row.get("by_dataset", {}).items():
                share = "  -  " if part["pass_at_1"] is None else f"{part['pass_at_1']:.3f}"
                lines.append(f"            pass@1 {share}, {part['graded']:.0%} graded: {name}")
    if comparison := summary.get("comparison"):
        lines += [
            "",
            (
                f"Step {comparison['step']} solves {comparison['change']:+.3f} ± {comparison['standard_error']:.3f}"
                f" more than step {comparison['other_step']} of {comparison['other']}, on {comparison['tasks']} tasks"
            ),
        ]
    if summary["failures"]:
        lines += ["", "Why rollouts failed (Hub could not grade them)", "   eval  train  cause"]
        lines += [f"  {row['eval']:>5}  {row['train']:>5}  {row['cause']}" for row in summary["failures"]]
    if summary["checkpoints"]:
        lines += ["", f"Last checkpoint: {json.dumps(summary['checkpoints'][-1])}"]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    runs = [Path(argument).expanduser() for argument in sys.argv[1:]]
    report = summarize(runs[0])
    if len(runs) == 2:
        report["comparison"] = compare(*runs)
    print(format_report(report))
