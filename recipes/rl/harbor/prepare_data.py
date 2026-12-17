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
# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Build train.parquet and validation.parquet from Harbor tasks.

The tasks come from either:
1. ``--train-tasks-dir`` and ``--eval-tasks-dir`` (defaults to the train
   directory): local task directories. Every ``HARBOR_ENV`` can run them;
   ``hub`` only those published to the Harbor registry, whose ``task.toml``
   has a ``[task] name``.
2. ``--hub-dataset ORG/NAME[@REF]`` and ``--hub-eval-dataset`` (defaults to
   the train dataset): a dataset on Harbor Hub, for ``HARBOR_ENV=hub`` only.
   Rows name each task and pin its content hash; nothing is downloaded. Needs
   ``HARBOR_API_KEY``.

Also supports ``--export-swe-smith-to DIR`` to export the SWE-smith code
localization dataset into Harbor task directories (``train/`` and ``eval/``)
so the exact code-localization task can be evaluated and trained as Harbor tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

DATASET = "OpenHands/SWE-smith-py-code-search"
REVISION = "b1e6864f1c847455ea64c7ebdb4164da2b902bb6"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/train-00000-of-00001.parquet"
VALIDATION_ROWS = 100
SEED = 42
HUB_API = "https://api.harborframework.com/functions/v1/api/v1"
HUB_API_VERSION = "2026-12-07.websocket-trial-summary-relay-url"


def hub_dataset_tasks(dataset: str) -> list[dict[str, str]]:
    """``[{task, ref}]`` for each task of Harbor Hub dataset ``org/name[@ref]``, in the dataset's order."""
    key = os.environ.get("HARBOR_API_KEY", "").strip()
    if not key:
        raise SystemExit("ERROR: --hub-dataset needs HARBOR_API_KEY, a Harbor Hub API key (sk-harbor-...).")
    name, _, ref = dataset.partition("@")
    org, _, package = name.partition("/")
    if not org or not package:
        raise SystemExit(
            f"ERROR: --hub-dataset takes ORG/NAME[@REF], like terminal-bench/terminal-bench-2; got {dataset!r}"
        )
    quoted = [urllib.parse.quote(part, safe="") for part in (org, package, ref or "latest")]
    request = urllib.request.Request(
        f"{HUB_API}/packages/{quoted[0]}/{quoted[1]}/versions/{quoted[2]}/manifest",
        # Hub's edge refuses urllib's default User-Agent.
        headers={
            "Authorization": f"Bearer {key}",
            "Harbor-API-Version": HUB_API_VERSION,
            "User-Agent": "arctic-platform",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            manifest = json.load(response)
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            f"ERROR: Harbor Hub has no dataset {dataset!r} visible to this key (HTTP {exc.code})."
        ) from exc
    tasks = [
        dict(task=f"{item['organization_name']}/{item['task_name']}", ref=f"sha256:{item['content_hash']}")
        for item in manifest.get("tasks") or []
    ]
    if not tasks:
        raise SystemExit(f"ERROR: Harbor Hub dataset {dataset!r} has no tasks.")
    return tasks


def _rows_from_hub_tasks(tasks: list[dict[str, str]]) -> list[dict[str, Any]]:
    names = [task["task"].rsplit("/", 1)[-1] for task in tasks]
    records = []
    for task, name in zip(tasks, names):
        # Hub sends the agent the task's instruction, so the prompt column only names the task in logs.
        instance_id = name if names.count(name) == 1 else task["task"].replace("/", "__")
        records.append(
            dict(
                instance_id=instance_id,
                problem_statement=task["task"],
                prompt=[{"role": "user", "content": task["task"]}],
                harbor_hub_task=task["task"],
                harbor_hub_ref=task["ref"],
            )
        )
    return records


def build_hub(
    dataset: str,
    eval_dataset: str | None = None,
    *,
    task_names: list[str] | None = None,
    repeat: int = 1,
    num_eval_tasks: int = 0,
    num_train_tasks: int = 0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ``(train_df, val_df)`` from Harbor Hub datasets. The eval dataset defaults to ``dataset``.

    ``num_eval_tasks`` holds that many tasks of ``dataset``, drawn with ``seed``, out of training to evaluate on;
    ``num_train_tasks`` keeps that many of the rest, for datasets too large to train on whole.
    """
    tasks = hub_dataset_tasks(dataset)
    if task_names:
        by_name = {t["task"]: t for t in tasks} | {t["task"].rsplit("/", 1)[-1]: t for t in tasks}
        unknown = [name for name in task_names if name not in by_name]
        if unknown:
            raise SystemExit(f"ERROR: {dataset} has no tasks named {', '.join(unknown)}")
        tasks = [by_name[name] for name in task_names]
    held_out: list[dict[str, str]] = []
    if num_eval_tasks or num_train_tasks:
        if num_eval_tasks and eval_dataset:
            raise SystemExit("ERROR: hold out eval tasks or name an eval dataset, not both")
        tasks = list(tasks)
        random.Random(seed).shuffle(tasks)
        held_out, tasks = tasks[:num_eval_tasks], tasks[num_eval_tasks:]
        if num_train_tasks:
            tasks = tasks[:num_train_tasks]
        if not tasks:
            raise SystemExit(f"ERROR: holding out {num_eval_tasks} eval tasks leaves none of {dataset} to train on")
    eval_tasks = hub_dataset_tasks(eval_dataset) if eval_dataset else held_out or tasks
    train_df = pd.DataFrame(_rows_from_hub_tasks(tasks) * max(int(repeat), 1)).reset_index(drop=True)
    return train_df, pd.DataFrame(_rows_from_hub_tasks(eval_tasks))


def discover_harbor_tasks(tasks_root: Path, task_names: list[str] | None = None) -> list[Path]:
    """Find Harbor task directories under ``tasks_root`` (each containing ``instruction.md`` and ``tests/test.sh``)."""
    root = tasks_root.expanduser().resolve()
    if (root / "instruction.md").is_file() and (root / "tests" / "test.sh").is_file():
        found = [root]
    else:
        found = sorted(
            {instr.parent for instr in root.rglob("instruction.md") if (instr.parent / "tests" / "test.sh").is_file()},
            key=lambda p: p.name,
        )
    if task_names:
        allow = {name.strip() for name in task_names if name.strip()}
        by_name = {p.name: p for p in found}
        ordered = [by_name[name] for name in task_names if name in by_name]
        return ordered if ordered else [p for p in found if p.name in allow]
    return found


def _registry_name(task_dir: Path) -> str | None:
    """The ``org/name`` Harbor Hub knows a downloaded task by, or None for an unpublished task."""
    try:
        config = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    name = (config.get("task") or {}).get("name")
    return name if isinstance(name, str) and "/" in name else None


def _rows_from_task_dirs(task_dirs: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task_dir in task_dirs:
        instruction = (task_dir / "instruction.md").read_text(encoding="utf-8").strip()
        if not instruction:
            continue
        row: dict[str, Any] = dict(
            instance_id=task_dir.name,
            problem_statement=instruction,
            prompt=[{"role": "user", "content": instruction}],
            harbor_task_dir=str(task_dir),
            harbor_hub_task=_registry_name(task_dir),
        )
        truth_path = task_dir / "tests" / "ground_truth.json"
        if truth_path.is_file():
            try:
                truth = json.loads(truth_path.read_text(encoding="utf-8"))
                if "file_changes" in truth:
                    row["file_changes"] = truth["file_changes"]
                    row["target"] = truth["file_changes"]
            except Exception:
                pass
        records.append(row)
    return records


def build(
    train_tasks_root: Path,
    eval_tasks_root: Path | None = None,
    *,
    task_names: list[str] | None = None,
    repeat: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ``(train_df, val_df)`` from ``train_tasks_root`` and ``eval_tasks_root``."""
    train_dirs = discover_harbor_tasks(train_tasks_root, task_names=task_names)
    if not train_dirs:
        raise ValueError(f"No Harbor tasks (with instruction.md and tests/test.sh) found under {train_tasks_root}")
    eval_root = eval_tasks_root if eval_tasks_root is not None else train_tasks_root
    eval_dirs = discover_harbor_tasks(eval_root, task_names=task_names)
    if not eval_dirs:
        raise ValueError(f"No Harbor tasks (with instruction.md and tests/test.sh) found under {eval_root}")

    train_records = _rows_from_task_dirs(train_dirs)
    eval_records = _rows_from_task_dirs(eval_dirs)
    if not train_records:
        raise ValueError(f"All Harbor tasks under {train_tasks_root} had empty instruction.md")
    if not eval_records:
        raise ValueError(f"All Harbor tasks under {eval_root} had empty instruction.md")

    train_df = pd.DataFrame(train_records * max(int(repeat), 1)).reset_index(drop=True)
    val_df = pd.DataFrame(eval_records).reset_index(drop=True)
    return train_df, val_df


def export_swe_smith_harbor_tasks(
    out_dir: Path,
    *,
    source_parquet_dir: Path | None = None,
    max_train_tasks: int = 800,
    max_eval_tasks: int = 32,
) -> tuple[Path, Path]:
    """Export SWE-smith code-localization rows into ``out_dir/train`` and ``out_dir/eval`` Harbor task directories."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harbor_rl.swe_smith_tasks import materialize_harbor_task_from_row

    if source_parquet_dir is not None and (source_parquet_dir / "train.parquet").is_file():
        train_df = pd.read_parquet(source_parquet_dir / "train.parquet")
        val_df = pd.read_parquet(source_parquet_dir / "validation.parquet")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.parquet"
            print(f"Downloading {DATASET}@{REVISION[:8]}")
            urllib.request.urlretrieve(URL, source)
            raw = pd.read_parquet(source)
        rows = raw[raw["problem_statement"].str.strip().astype(bool)].copy()
        rows["target"] = rows["file_changes"]
        rows["prompt"] = [[{"role": "user", "content": text}] for text in rows["problem_statement"]]
        rows["use_patch"] = True
        rows["base_commit"] = None
        rows = rows.sample(frac=1, random_state=SEED).reset_index(drop=True)
        train_df, val_df = rows.iloc[:-VALIDATION_ROWS], rows.iloc[-VALIDATION_ROWS:]

    train_dir = out_dir / "train"
    eval_dir = out_dir / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    for _, row in train_df.head(max_train_tasks).iterrows():
        materialize_harbor_task_from_row(row.to_dict(), train_dir)
    for _, row in val_df.head(max_eval_tasks).iterrows():
        materialize_harbor_task_from_row(row.to_dict(), eval_dir)

    return train_dir, eval_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--train-tasks-dir",
        "--harbor-tasks-dir",
        dest="train_tasks_dir",
        type=Path,
        default=None,
        help="Directory of training Harbor tasks (each with instruction.md and tests/test.sh).",
    )
    parser.add_argument(
        "--eval-tasks-dir",
        type=Path,
        default=None,
        help="Directory of evaluation Harbor tasks (defaults to --train-tasks-dir).",
    )
    parser.add_argument(
        "--hub-dataset",
        default=None,
        help=(
            "Harbor Hub dataset ORG/NAME[@REF] to train on with HARBOR_ENV=hub, e.g. terminal-bench/terminal-bench-2."
        ),
    )
    parser.add_argument(
        "--hub-eval-dataset",
        default=None,
        help="Harbor Hub dataset to evaluate on (defaults to --hub-dataset).",
    )
    parser.add_argument(
        "--hub-num-eval-tasks",
        type=int,
        default=0,
        help="Tasks of --hub-dataset held out of training and evaluated on (default: 0, evaluate on the train tasks).",
    )
    parser.add_argument(
        "--hub-num-train-tasks",
        type=int,
        default=0,
        help="Train on only this many tasks of --hub-dataset, drawn at random (default: 0, all of them).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for drawing the held-out and training tasks.")
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Optional comma-separated list of Harbor task names to include (in order).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of times to repeat the training task list in train.parquet (default: 1).",
    )
    parser.add_argument(
        "--export-swe-smith-to",
        type=Path,
        default=None,
        help="Export SWE-smith code localization tasks into <DIR>/train and <DIR>/eval Harbor task directories.",
    )
    parser.add_argument(
        "--swe-smith-parquet-dir",
        type=Path,
        default=None,
        help="Optional existing SWE-smith parquet directory to export from without downloading.",
    )
    parser.add_argument(
        "--max-train-tasks",
        type=int,
        default=800,
        help="SWE-smith training tasks to export (default: 800). A run makes one pass over them: 100 steps of 8.",
    )
    parser.add_argument("--max-eval-tasks", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path.home() / "data" / "harbor-rl")
    args = parser.parse_args()

    train_tasks_dir = args.train_tasks_dir
    eval_tasks_dir = args.eval_tasks_dir

    if args.export_swe_smith_to is not None:
        train_tasks_dir, eval_tasks_dir = export_swe_smith_harbor_tasks(
            args.export_swe_smith_to,
            source_parquet_dir=args.swe_smith_parquet_dir,
            max_train_tasks=args.max_train_tasks,
            max_eval_tasks=args.max_eval_tasks,
        )
        print(f"Exported SWE-smith Harbor tasks to {train_tasks_dir} and {eval_tasks_dir}")

    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    if args.hub_dataset is not None:
        if train_tasks_dir is not None:
            parser.error("Use --hub-dataset or --train-tasks-dir, not both")
        train, validation = build_hub(
            args.hub_dataset,
            args.hub_eval_dataset,
            task_names=task_names,
            repeat=args.repeat,
            num_eval_tasks=args.hub_num_eval_tasks,
            num_train_tasks=args.hub_num_train_tasks,
            seed=args.seed,
        )
    elif train_tasks_dir is None:
        parser.error("Provide --train-tasks-dir, --hub-dataset, or --export-swe-smith-to")
    else:
        train, validation = build(
            train_tasks_dir,
            eval_tasks_dir,
            task_names=task_names,
            repeat=args.repeat,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(args.out / "train.parquet")
    validation.to_parquet(args.out / "validation.parquet")
    print(f"Wrote {len(train)} train and {len(validation)} validation rows to {args.out}")


if __name__ == "__main__":
    main()
