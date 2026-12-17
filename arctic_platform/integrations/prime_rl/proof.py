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

"""An opt-in record of what a run sent and received (``cortex.proof_dir``), for offline checks of
its training data: which tokens each row trains, which sampler generation and policy version
produced them, which teacher scored them, which routing they replay, and the optimizer the
Cortex job runs.

Each process writes its own files under ``proof_dir`` as JSON lines:

- ``run.json`` (launcher): the run's env -> teacher routing, off-policy limit and requested optimizer.
- ``worker/job.json`` (worker): the optimizer and router-replay settings the Cortex job reports.
- ``worker/calls/v<version>.jsonl``: one line per generation of the token and chat routes that
  completed while policy v<version> was the latest synced. A prompt that extends the previous
  generation of its session is written as that generation's index (``base``) plus the new tokens.
- ``worker/steps/step_<step>.jsonl``: one line per training row (token ids, loss and teacher
  positions, replay id and record), then one line with the step's server metrics.
- ``worker/discards.jsonl``: the replay ids whose routing the worker discarded.
- ``teachers/<teacher>.jsonl`` (teacher proxies): one line per scored sequence: its fingerprint,
  length, the positions left unscored and the teacher's log-prob of every token. A proxy does
  not know the training step, so it keeps one file.

Log-probs are little-endian float32 arrays in base64. Nothing from a request's headers but its
session id is written, and no credential is.
"""

import base64
import os
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import orjson
from prime_rl.configs.algorithm import OPDAlgoConfig

from . import _prime_rl
from .replay import fingerprint

RUN_FILE = "run.json"
JOB_FILE = "worker/job.json"
CALLS_DIR = "worker/calls"
STEPS_DIR = "worker/steps"
DISCARDS_FILE = "worker/discards.jsonl"
TEACHERS_DIR = "teachers"
# Keys of the Cortex job record kept in job.json; the rest of the record is not written.
JOB_KEYS = frozenset({"optimizer", "router_replay", "model_options", "lr", "weight_decay", "betas", "eps"})
# Sessions whose last generation a later prompt may extend, kept to write that prompt as a delta.
SESSIONS_KEPT = 4096


def f32(values: Sequence[float] | np.ndarray) -> str:
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def from_f32(encoded: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(encoded), dtype="<f4")


def sequence_id(token_ids: Sequence[int] | np.ndarray) -> str:
    return fingerprint(token_ids).hex()


def check_fresh(proof_dir: Path) -> None:
    """A proof directory holds one run: appending to another run's files would mix them."""
    if proof_dir.exists() and any(proof_dir.iterdir()):
        raise ValueError(f"cortex.proof_dir {proof_dir} is not empty: point it at a new directory.")


def run_record(config: Any) -> dict[str, Any]:
    """What a ``CortexRLConfig`` asks for, as the checks read it."""
    orchestrator = config.orchestrator
    envs = {}
    for env in _prime_rl.train_envs(orchestrator):
        teacher = getattr(env.algo, "teacher", None)
        envs[env.resolved_name] = {
            "algo": env.algo.type,
            "loss": env.algo.action_loss_type,
            "teacher": teacher.name if isinstance(env.algo, OPDAlgoConfig) else None,
        }
    optim = config.trainer.optim
    renderer = getattr(orchestrator, "renderer", None)
    return {
        "model": config.trainer.model.name,
        "envs": envs,
        "teachers": {teacher.name: {"base_url": teacher.base_url} for teacher in config.cortex.teachers},
        "max_steps": config.trainer.max_steps,
        "batch_size": getattr(orchestrator, "batch_size", None),
        "max_off_policy_steps": orchestrator.max_off_policy_steps,
        "max_async_level": getattr(orchestrator, "max_async_level", None) or getattr(config, "max_async_level", None),
        "recompute_kv_on_update": getattr(orchestrator, "recompute_kv_on_update", False),
        "optimizer": {
            "lr": optim.lr,
            "betas": [optim.betas1, optim.betas2],
            "eps": _prime_rl.adamw_eps(optim),
            "weight_decay": optim.weight_decay,
        },
        "router_replay": {"enabled": config.trainer.enable_router_replay, "mode": config.cortex.router_replay.mode},
        "loss_components": config.loss_components,
        "renderer": renderer.model_dump(mode="json") if hasattr(renderer, "model_dump") else None,
    }


def job_settings(job: Any, path: str = "") -> dict[str, Any]:
    """The optimizer and router-replay settings anywhere in a Cortex job record, by their path."""
    found: dict[str, Any] = {}
    if isinstance(job, dict):
        for key, value in job.items():
            if key in JOB_KEYS:
                found[f"{path}/{key}"] = value
            else:
                found.update(job_settings(value, f"{path}/{key}"))
    elif isinstance(job, list):
        for index, value in enumerate(job):
            found.update(job_settings(value, f"{path}[{index}]"))
    return found


class ProofRecorder:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def append(self, name: str, record: dict[str, Any]) -> None:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as file:
            file.write(orjson.dumps(record, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n")

    def write_json(self, name: str, record: dict[str, Any]) -> None:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(orjson.dumps(record, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY))
        os.replace(tmp, path)


class WorkerProof(ProofRecorder):
    """The worker's records: generations, training steps, discards and the job's settings."""

    def __init__(self, directory: Path) -> None:
        super().__init__(directory)
        self.calls = 0
        self.last: OrderedDict[str, tuple[int, np.ndarray]] = OrderedDict()

    def job(self, job: dict[str, Any] | None, *, error: str | None = None, **facts: Any) -> None:
        self.write_json(
            JOB_FILE, {"settings": job_settings(job) if job is not None else None, "error": error, **facts}
        )

    def call(
        self,
        *,
        route: str,
        session: str | None,
        prompt_ids: Sequence[int],
        params: dict[str, Any],
        version_start: int,
        version_end: int,
        result: dict[str, Any] | None = None,
        completion: Sequence[int] | None = None,
        logprobs: Sequence[float] | None = None,
        turn: Any = None,
        replay_meta: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> int:
        """Record one generation; returns its index. ``turn`` is its router-replay ``Turn``, if any."""
        index = self.calls
        self.calls += 1
        prompt = np.asarray(prompt_ids, dtype=np.int64)
        base = None
        if session is not None and session in self.last:
            last_index, last_tokens = self.last[session]
            if len(last_tokens) <= len(prompt) and np.array_equal(prompt[: len(last_tokens)], last_tokens):
                base = (last_index, len(last_tokens))
        marker = (result or {}).get("router_replay") if isinstance(result, dict) else None
        record = {
            "call": index,
            "route": route,
            "session": session,
            "prompt_len": len(prompt),
            "base": None if base is None else base[0],
            "base_len": None if base is None else base[1],
            "prompt": (prompt[base[1] :] if base is not None else prompt).tolist(),
            "completion": None if completion is None else [int(token) for token in completion],
            "logprobs": None if logprobs is None else f32(logprobs),
            "finish_reason": (result or {}).get("finish_reason"),
            "params": {key: value for key, value in params.items() if key != "extra_args"},
            "replay_id": None if turn is None else turn.replay_id,
            "trajectory_id": None if turn is None else turn.trajectory_id,
            "prefix_id": None if turn is None else turn.prefix_id,
            "replay_meta": replay_meta,
            "sampler_prefix_len": marker.get("prefix_len") if isinstance(marker, dict) else None,
            "version_start": version_start,
            "version_end": version_end,
            "error": error,
        }
        self.append(f"{CALLS_DIR}/v{version_end:06d}.jsonl", record)
        if session is not None and completion is not None and error is None:
            self.last[session] = (index, np.concatenate([prompt, np.asarray(completion, dtype=np.int64)]))
            self.last.move_to_end(session)
            while len(self.last) > SESSIONS_KEPT:
                self.last.popitem(last=False)
        return index

    def rows(self, payload: dict[str, Any], env_names: Sequence[str | None]) -> list[dict[str, Any]]:
        """The training rows of a forward-backward payload, as the server sees them."""
        context = payload["context"]
        attention = payload["kwargs"]["attention_mask"].numpy()
        loss_mask = context["loss_mask"].numpy()
        old = context["old_log_probs_shifted"].numpy()
        teacher = context.get("teacher_log_probs_shifted")
        teacher = None if teacher is None else teacher.numpy()
        ids = context["input_ids"].numpy()
        replay_ids = payload.get("rr_sample_ids") or [None] * len(env_names)
        replay_metas = payload.get("rr_replay_meta") or [None] * len(env_names)
        rows = []
        for row, env_name in enumerate(env_names):
            length = int(attention[row].sum())
            loss = np.flatnonzero(loss_mask[row])
            scored = np.flatnonzero(np.isfinite(teacher[row])) if teacher is not None else np.zeros(0, dtype=np.int64)
            rows.append(
                {
                    "row": row,
                    "env": env_name,
                    "ids": ids[row, :length].tolist(),
                    "loss_positions": loss.tolist(),
                    "teacher_positions": scored.tolist(),
                    "teacher_logprobs": f32(teacher[row, scored]) if teacher is not None else None,
                    "sampler_logprobs": f32(old[row, loss]),
                    "replay_id": replay_ids[row],
                    "replay_meta": replay_metas[row],
                }
            )
        return rows

    def step(self, step: int, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
        path = f"{STEPS_DIR}/step_{step:06d}.jsonl"
        for row in rows:
            self.append(path, {"kind": "row", "step": step, **row})
        self.append(path, {"kind": "step", "step": step, **summary})

    def discard(self, replay_ids: Sequence[str], *, version: int, final: bool = False) -> None:
        self.append(DISCARDS_FILE, {"ids": list(replay_ids), "version": version, "final": final})


class TeacherProof(ProofRecorder):
    """A teacher proxy's record of every sequence it scored."""

    def __init__(self, directory: Path, teacher: str, job_id: str) -> None:
        super().__init__(directory)
        self.teacher = teacher
        self.job_id = job_id
        self.path = f"{TEACHERS_DIR}/{teacher.replace('/', '--')}.jsonl"

    def score(self, token_ids: Sequence[int], logprobs: Sequence[float | None]) -> None:
        self.append(
            self.path,
            {
                "teacher": self.teacher,
                "job_id": self.job_id,
                "sequence": sequence_id(token_ids),
                "length": len(token_ids),
                "unscored": [index for index, logprob in enumerate(logprobs) if logprob is None],
                "logprobs": f32([0.0 if logprob is None else logprob for logprob in logprobs]),
            },
        )
