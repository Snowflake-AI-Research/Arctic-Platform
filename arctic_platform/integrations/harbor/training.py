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
"""RL on a Harbor Hub dataset, trained on Cortex Training, from one JSON file of settings.

    ct train --harbor-hub-dataset reasoning-gym/reasoning-gym-easy --config config.json

Without the Cortex Training CLI, with the connection in the ``ARCTIC_CORTEX_*`` variables:

    python -m arctic_platform.integrations.harbor.training --harbor-hub-dataset ORG/NAME --config config.json

Harbor Hub runs each task's sandbox, agent, and verifier. The agent's model
calls come back over Hub's relay to a local OpenAI-compatible proxy, which
samples them from the Cortex job and keeps the sampled tokens. Each step runs
``group_size`` rollouts of ``groups_per_batch`` tasks and trains on their
tokens, weighted by each rollout's reward minus its group's mean.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import difflib
import json
import logging
import math
import os
import random
import re
import signal
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import ValidationError
from pydantic import model_validator

from arctic_platform.client import ArcticClientConfig
from arctic_platform.client import ArcticRLClient
from arctic_platform.client import AsyncArcticRLClient
from arctic_platform.client import CortexConfig
from arctic_platform.client.training_loop import IGNORE_INDEX
from arctic_platform.client.training_loop import TrainSequence
from arctic_platform.client.training_loop import client_config
from arctic_platform.client.training_loop import collate
from arctic_platform.client.training_loop import running_client
from arctic_platform.client.training_loop import sequence_from_rollout
from arctic_platform.client.training_loop import train_step
from arctic_platform.integrations.harbor.hub import HubError
from arctic_platform.integrations.harbor.hub import HubGroup
from arctic_platform.integrations.harbor.hub import HubRollout
from arctic_platform.integrations.harbor.hub import HubRunner
from arctic_platform.integrations.harbor.hub import HubSettings
from arctic_platform.integrations.harbor.hub import RewardNameError
from arctic_platform.integrations.harbor.hub import dataset_tasks
from arctic_platform.integrations.harbor.hub import preflight
from arctic_platform.integrations.harbor.hub import save_rollout
from arctic_platform.integrations.harbor.report import last_eval
from arctic_platform.integrations.harbor.report import run_status
from arctic_platform.integrations.harness.episodes import render_ids
from arctic_platform.integrations.harness.episodes import sequence_from_chain
from arctic_platform.integrations.harness.episodes import split_chains
from arctic_platform.integrations.harness.generator import Grade
from arctic_platform.integrations.harness.proxy import ChatCompletionsProxy
from arctic_platform.integrations.harness.tool_parser import ToolFormat
from arctic_platform.integrations.harness.tool_parser import find_tool_format

logger = logging.getLogger(__name__)

Task = tuple[str, str]
# Each dataset's ``train`` and ``eval`` tasks.
Split = dict[str, dict[str, list[Task]]]
GradedGroup = list[tuple[HubRollout, Grade]]

# Cortex returns about 18 bytes per token of a step's batch and refuses a response over 128 MiB, but only after
# provisioning the GPUs and running the step.
_RESPONSE_BYTES_PER_TOKEN = 18
_RESPONSE_CAP_BYTES = 128 * 1024 * 1024
# Placing a job's GPUs can take most of an hour when the pool is busy.
_JOB_READY_TIMEOUT_S = 3600.0
# Waits before rerunning a step Hub graded none of, as in an outage longer than Hub's own request retries.
_STEP_RETRY_DELAYS_S = (60.0, 300.0)
_HARDWARE = ("H200", "B200", "B300")
_MODULE_NAMES = re.compile(r"[\w.]+(,[\w.]+)*")
# The settings a resumed run may change: they don't affect what the steps behind it trained on.
_CHANGEABLE_ON_RESUME = {
    "max_steps",
    "save_every",
    "eval_every",
    "hardware",
    "sampling_gpus",
    "max_concurrent_rollouts",
    "idle_timeout_minutes",
    "wandb_project",
    "wandb_name",
}
# A save's result names its checkpoint only inside the stage path.
_CHECKPOINT_ID = re.compile(r"/checkpoints/(cp_[0-9a-fA-F-]+)/")


class Checkpoint(BaseModel):
    """A checkpoint a Cortex job saved, such as a line of a run's ``checkpoints.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    job: str
    checkpoint: str
    step: int | None = None


class HubTrainingConfig(BaseModel):
    """Every setting of a run. A config file holds any of them; the rest keep these defaults."""

    model_config = ConfigDict(extra="forbid")

    # Held-out evaluation: num_eval_tasks of each dataset's tasks, or every task of eval_dataset.
    num_eval_tasks: int = Field(0, ge=0)
    eval_dataset: str | None = None
    # Tasks left out of training and evaluation, by name. The held-out tasks are drawn before these are removed, so
    # the rest of the held-out set stays the same.
    exclude_tasks: list[str] = []
    # Train only on the tasks the run in this directory solved some of the times it tried, but not all. A task the
    # model always or never solves gives GRPO nothing to learn from.
    screened_by: str | None = None
    # Before RL, train once on the rollouts that solved their task in the run in this directory, such as a stronger
    # model's. Rollouts of this run's held-out tasks are left out.
    imitate: str | None = None

    # The Hub agent, and the Hub organization billed (default: your personal workspace).
    harbor_agent: str = "pi"
    harbor_organization: str | None = None
    # Ignored for agents that have no turn limit, such as codex.
    max_turns: int = Field(10, ge=1)
    # Scales each task's agent timeout, which is usually set for a fast API model.
    agent_timeout_multiplier: float = Field(2.0, gt=0)
    # Hub's relay refuses model calls once about 130 are pending; whole jobs wait for room under this cap.
    max_concurrent_rollouts: int = Field(64, ge=1)
    enable_thinking: bool = False

    model_name: str = "Qwen/Qwen3.5-4B"
    # Start from these weights instead of model_name's: a run directory (its last checkpoint) or a job's checkpoint.
    # The optimizer starts fresh.
    start_from: str | Checkpoint | None = None
    # 0 trains the full weights. Targets are all-linear, comma-separated module names, or a pattern.
    lora_rank: int = Field(32, ge=0)
    lora_target_modules: str = "all-linear"
    learning_rate: float = Field(5e-5, gt=0)
    # The GPU type, such as "b300" (default: Cortex's, H200).
    hardware: str | None = None
    # 0 only for a run that just evaluates the model: max_steps=0 without start_from.
    training_gpus: int = Field(2, ge=0)
    sampling_gpus: int = Field(4, ge=1)
    # Cortex reclaims a job after this long without a call, which is all the time Hub can queue rollouts without
    # sampling, and how long a driver killed with `kill -9` leaves its GPUs held.
    idle_timeout_minutes: int = Field(120, ge=5, le=10080)

    groups_per_batch: int = Field(8, ge=1)
    # Each rollout is scored against its group's mean, so a group needs two.
    group_size: int = Field(8, ge=2)
    max_steps: int = Field(50, ge=0)
    # Tokens per model call, and per training sequence (a rollout's whole conversation).
    max_tokens: int = Field(4096, ge=1)
    max_seq_len: int = Field(32768, ge=1)
    # 0 turns evaluation off; otherwise it runs before training, every eval_every steps, and after the last.
    eval_every: int = Field(5, ge=0)
    eval_group_size: int = Field(2, ge=1)
    # 0 saves only after the last step.
    save_every: int = Field(5, ge=0)
    # Orders the training tasks. The held-out tasks don't depend on it, so held-out reward compares across runs.
    seed: int = 0

    wandb_project: str | None = None
    wandb_name: str | None = None

    @property
    def lora(self) -> tuple[int, str | list[str] | None]:
        """``(rank, target modules)`` as Cortex reports a job's adapter; ``(0, None)`` for full weights."""
        if self.lora_rank == 0:
            return 0, None
        targets = self.lora_target_modules
        names_modules = targets != "all-linear" and _MODULE_NAMES.fullmatch(targets)
        return self.lora_rank, targets.split(",") if names_modules else targets

    @property
    def template_kwargs(self) -> dict[str, Any]:
        """What the model's chat template is rendered with."""
        return dict(enable_thinking=self.enable_thinking)

    @model_validator(mode="after")
    def _refuse_what_would_fail_on_the_gpus(self) -> HubTrainingConfig:
        if self.max_tokens >= self.max_seq_len:
            raise ValueError(f"max_tokens ({self.max_tokens}) must be below max_seq_len ({self.max_seq_len})")
        response_bytes = self.groups_per_batch * self.group_size * self.max_seq_len * _RESPONSE_BYTES_PER_TOKEN
        if self.max_steps and response_bytes > _RESPONSE_CAP_BYTES:
            raise ValueError(
                f"{self.groups_per_batch} x {self.group_size} sequences of up to {self.max_seq_len} tokens can "
                "exceed Cortex's 128 MiB response cap; lower groups_per_batch, group_size, or max_seq_len"
            )
        if self.eval_dataset and self.num_eval_tasks:
            raise ValueError("hold out num_eval_tasks or name an eval_dataset, not both")
        if self.max_steps == 0 and not ((self.num_eval_tasks or self.eval_dataset) and self.eval_every):
            raise ValueError("max_steps=0 only evaluates the model; set num_eval_tasks or eval_dataset")
        if self.max_steps == 0 and self.imitate:
            raise ValueError("max_steps=0 only evaluates the model, so there is nothing to imitate for; set max_steps")
        if self.training_gpus == 0 and (self.max_steps or self.start_from is not None):
            raise ValueError("training_gpus=0 can only evaluate the model as it is: max_steps=0, and no start_from")
        return self


def load_config(path: str | Path) -> HubTrainingConfig:
    """The settings in the JSON file at ``path``. Raises ValueError naming every setting that is wrong."""
    try:
        raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read the config {path}: {exc}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"the config {path} must hold a JSON object of settings")
    try:
        return HubTrainingConfig.model_validate(raw)
    except ValidationError as exc:
        problems = "\n".join(f"  {_describe(error)}" for error in exc.errors())
        raise ValueError(f"the config {path} has settings Cortex can't train with:\n{problems}") from None


def _describe(error: dict) -> str:
    name = ".".join(str(part) for part in error["loc"])
    if error["type"] == "extra_forbidden":
        close = difflib.get_close_matches(name, HubTrainingConfig.model_fields, n=1)
        return f"{name}: not a setting" + (f"; did you mean {close[0]}?" if close else "")
    message = error["msg"].removeprefix("Value error, ")
    return f"{name}: {message}" if name else message


def default_run_dir(dataset: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.home() / "harbor-hub-runs" / f"{re.sub('[/@,]', '-', dataset)}-{stamp}"


def split_tasks(tasks: list[Task], num_eval_tasks: int) -> tuple[list[Task], list[Task]]:
    """``(train, eval)``, holding out the same ``num_eval_tasks`` tasks on every run, whatever its seed."""
    shuffled = list(tasks)
    random.Random(0).shuffle(shuffled)
    return shuffled[num_eval_tasks:], shuffled[:num_eval_tasks]


def without(tasks: list[Task], excluded: list[str]) -> list[Task]:
    """``tasks`` but those named in ``excluded``, by ``org/name`` or ``name``."""
    drop = set(excluded)
    return [(name, ref) for name, ref in tasks if name not in drop and name.rsplit("/", 1)[-1] not in drop]


def solved_sometimes(tasks: list[Task], run_dir: str) -> list[Task]:
    """``tasks`` the latest evaluation of the run in ``run_dir`` solved at least once and failed at least once."""
    try:
        _, rewards = last_eval(Path(run_dir).expanduser())
    except ValueError as exc:
        raise ValueError(f"screened_by: {exc}") from None
    sometimes = {name for name, scores in rewards.items() if 0 < sum(s >= 1.0 for s in scores) < len(scores)}
    kept = [task for task in tasks if task[0] in sometimes]
    if not kept:
        raise ValueError(f"screened_by: {run_dir} solved none of these {len(tasks)} tasks only some of the time")
    return kept


def dataset_split(dataset: str, config: HubTrainingConfig) -> Split:
    """The ``train`` and ``eval`` tasks of each dataset in ``dataset``, a comma-separated list. A task that several
    datasets list belongs to the first."""
    split, seen = {}, set()
    for name in dataset.split(","):
        tasks = [task for task in asyncio.run(dataset_tasks(name.strip())) if task[0] not in seen]
        seen |= {task for task, _ in tasks}
        train_tasks, eval_tasks = split_tasks(tasks, config.num_eval_tasks)
        split[name.strip()] = dict(train=train_tasks, eval=eval_tasks)
    if config.eval_dataset:
        split.setdefault(config.eval_dataset, dict(train=[], eval=[]))
        split[config.eval_dataset]["eval"] = asyncio.run(dataset_tasks(config.eval_dataset))
    listed = {name for part in split.values() for tasks in part.values() for name, _ in tasks}
    if unknown := sorted(set(config.exclude_tasks) - listed - {name.rsplit("/", 1)[-1] for name in listed}):
        raise ValueError(f"exclude_tasks names tasks the dataset doesn't have: {', '.join(unknown)}")
    return {
        name: {part: without(tasks, config.exclude_tasks) for part, tasks in parts.items()}
        for name, parts in split.items()
    }


def batches(tasks: list[Task], size: int, seed: int) -> Iterator[list[Task]]:
    """Endless batches of ``size`` tasks, in a fresh shuffle on every pass over ``tasks``."""
    rng = random.Random(seed)
    order: list[Task] = []
    while True:
        while len(order) < size:
            order += rng.sample(tasks, len(tasks))
        yield order[:size]
        order = order[size:]


def sequences_for(groups: list[GradedGroup]) -> list[TrainSequence]:
    """The sequences a step trains on, each with its rollout's reward minus its group's mean as the advantage.

    A rollout is one sequence as long as each model call's prompt continues the
    last. A chat template that rewrites earlier turns, as Qwen3's does without
    thinking, starts another one, so every turn trains on the prompt it was
    sampled from.

    Rollouts of a group with equal rewards are kept at advantage 0: the loss
    averages over the step's tokens, so dropping them would scale the update
    with the number of groups solved or failed outright. A rollout the runner
    masked out adds no sequence.
    """
    sequences = []
    for group in groups:
        rewards = [grade.reward for _, grade in group]
        mean = sum(rewards) / len(rewards)
        for rollout, grade in group:
            if grade.exhausted:
                continue
            for chain in split_chains(rollout.episodes):
                prompt, response, mask = sequence_from_chain(chain)
                if any(mask):
                    sequence = sequence_from_rollout(prompt, response, grade.reward - mean, loss_mask=mask)
                    # The last call's prompt and response are the whole sequence, so its routing covers every token.
                    sequences.append(replace(sequence, sample_id=chain[-1].sample_id))
    return sequences


def imitation_sequences(
    run_dir: str, held_out: set[str], tokenizer: Any, template_kwargs: dict[str, Any], max_seq_len: int
) -> list[TrainSequence]:
    """The solved rollouts of the run in ``run_dir``, but those of ``held_out`` tasks, as sequences that train this
    model to write what their assistant turns say.

    At advantage 1 the GRPO loss has the gradient of the negative log-likelihood.
    """
    sequences: list[TrainSequence] = []
    for path in sorted((Path(run_dir).expanduser() / "trajectories").glob("step_*/*/*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["total_reward"] < 1.0 or saved["instance_id"] in held_out:
            continue
        rollout: list[TrainSequence] = []
        for index, message in enumerate(saved["messages"]):
            if message["role"] != "assistant":
                continue
            before, through = saved["messages"][:index], saved["messages"][: index + 1]
            prompt = render_ids(tokenizer, before, saved.get("tools"), template_kwargs, True)
            ids = render_ids(tokenizer, through, saved.get("tools"), template_kwargs, False)
            if ids[: len(prompt)] != prompt or len(ids) > max_seq_len:
                continue
            labels = [IGNORE_INDEX] * len(prompt) + ids[len(prompt) :]
            if rollout and prompt[: len(rollout[-1].input_ids)] == rollout[-1].input_ids:
                earlier = rollout.pop().labels
                labels[: len(earlier)] = earlier
            rollout.append(TrainSequence(ids, labels, advantage=1.0))
        sequences += rollout
    if not sequences:
        raise ValueError(f"imitate: {run_dir} has no solved rollout of a task that isn't held out")
    return sequences


def minibatches(sequences: list[TrainSequence], ranks: int) -> list[list[TrainSequence]]:
    """``sequences`` in as few batches as Cortex's response cap allows, each with a sequence for every rank.

    One batch, unless rollouts split into many sequences. A batch with fewer
    sequences than data-parallel ranks is filled with copies that carry no loss.
    """
    width = max(len(sequence.input_ids) for sequence in sequences)
    limit = max(1, _RESPONSE_CAP_BYTES // (width * _RESPONSE_BYTES_PER_TOKEN))
    count = math.ceil(len(sequences) / limit)
    if count > 1:
        # Neighbors come from one rollout; a shuffle gives each batch a mix of tasks.
        sequences = random.Random(0).sample(sequences, len(sequences))
    batches = [sequences[index::count] for index in range(count)]
    for batch in batches:
        filler = replace(batch[0], labels=[IGNORE_INDEX] * len(batch[0].labels), advantage=0.0)
        batch.extend([filler] * (ranks - len(batch)))
    return batches


def grpo_processing(global_batch_size: int) -> dict:
    """Cortex's clipped GRPO loss, averaged over the step's tokens."""
    return dict(
        # The loss needs per-token log-probs, and Cortex refuses to rebuild them from packed windows.
        post=["compute_logprobs"],
        loss_fn="grpo",
        config=dict(eps_clip=0.2, loss_agg_mode="token-mean", entropy_coeff=0.0, global_batch_size=global_batch_size),
    )


def rollout_metrics(prefix: str, groups: list[GradedGroup]) -> dict[str, float]:
    rewards = [rollout.reward for group in groups for rollout, _ in group if rollout.reward is not None]
    total = sum(len(group) for group in groups)
    return {
        f"{prefix}/reward": sum(rewards) / len(rewards),
        f"{prefix}/solved": sum(reward >= 1.0 for reward in rewards) / len(rewards),
        f"{prefix}/graded": len(rewards) / total,
    }


def cortex_metrics(*results: dict) -> dict[str, float]:
    """The numeric metrics Cortex reported for a step, under ``cortex/``."""
    return {
        f"cortex/{name}": float(value)
        for result in results
        for name, value in (result.get("metrics") or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def build_client_config(
    config: HubTrainingConfig,
    backend: CortexConfig,
    job: dict[str, Any] | None = None,
    *,
    load_optimizer: bool = True,
) -> ArcticClientConfig:
    """The client of a run's Cortex job: ``job`` as it is, or one with the settings Qwen3.5's dense models train with.

    ``load_optimizer`` is whether a checkpoint it loads brings its optimizer state, which only loads at the GPU
    count it was saved with.
    """
    if job is not None:
        job = deepcopy(job)
        if not load_optimizer:
            for sub_job in job["sub_job_configs"]:
                if sub_job["job_type"] == "training":
                    sub_job["training_config"]["load_optimizer_states"] = False
        return ArcticClientConfig(
            model_name=config.model_name,
            max_seq_len=config.max_seq_len,
            training_gpus=config.training_gpus,
            sampling_gpus=config.sampling_gpus,
            backend=backend.model_copy(update={"job_ready_timeout": _JOB_READY_TIMEOUT_S}),
            cortex_job=job,
        )
    rank, targets = config.lora
    worker: dict[str, Any] = {"attn_implementation": "flash_attention_3", "enable_gradient_checkpointing": True}
    if not load_optimizer:
        worker["load_optimizer_states"] = False
    built = client_config(
        backend=backend,
        model_name=config.model_name,
        max_seq_len=config.max_seq_len,
        seed=config.seed,
        dtype="bfloat16",
        training_gpus=config.training_gpus,
        sampling_gpus=config.sampling_gpus,
        gpu_memory_utilization=0.8,
        lora_rank=rank,
        lora_target_modules=targets or "all-linear",
        ds_config={
            "train_batch_size": config.training_gpus,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "zero_optimization": {"stage": 2},
            "bf16": {"enabled": True},
            "gradient_clipping": 1.0,
            "optimizer": {
                "type": "AdamW",
                "params": {"lr": config.learning_rate, "betas": [0.9, 0.999], "weight_decay": 0.01},
            },
        },
        ds_worker_config=worker,
    )
    if config.hardware is None:
        return built
    job = dict(hardware=config.hardware.upper(), sub_job_configs=built.to_cortex())
    return built.model_copy(update=dict(cortex_job=job))


def queue_warning(free: dict[str, int], config: HubTrainingConfig) -> str:
    """What to know if fewer GPUs are ``free`` than the run needs: that it will wait, and what is free instead."""
    needed, hardware = config.training_gpus + config.sampling_gpus, (config.hardware or "h200").upper()
    if hardware not in free or free[hardware] >= needed:
        return ""
    enough = [f"{count} {name}s are free" for name, count in sorted(free.items()) if count >= needed]
    instead = f" {' and '.join(enough)}; set hardware to use them." if enough else ""
    return f" The job will wait for GPUs: it needs {needed} {hardware}s and {free[hardware]} are free.{instead}"


def data_parallel_ranks(client: ArcticRLClient) -> int:
    """How many sequences the training job takes at once; each of its ranks needs at least one."""
    (training,) = (sub for sub in client.config.to_cortex() if sub["job_type"] == "training")
    settings = training["training_config"]
    return max(1, settings["n_gpus"] // (settings.get("sp_size") or 1))


class RouterReplay:
    """Trains an MoE model with the expert routing its rollouts were sampled with.

    The sampler keeps each generate call's routing under an id until a training
    batch uses it, so ids no batch used are discarded after every step.
    """

    def __init__(self, client: ArcticRLClient, tokenizer: Any) -> None:
        self._client = client
        self._tokenizer = tokenizer
        self._held: set[str] = set()
        (training,) = (sub for sub in client.config.to_cortex() if sub["job_type"] == "training")
        settings = training["training_config"].get("router_replay") or {}
        self.enabled = bool(settings.get("enabled"))
        if self.enabled:
            client.bootstrap_router_replay(settings.get("max_cache_bytes"))

    def tag(self, sampling_params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        """``sampling_params`` that file the call's routing under a new id, and the id."""
        if not self.enabled:
            return sampling_params, None
        sample_id = uuid.uuid4().hex
        self._held.add(sample_id)
        params = dict(sampling_params, dss_sample_id=sample_id)
        stops = params.get("stop") or []
        if stops := [stops] if isinstance(stops, str) else stops:
            params["dss_stop_token_sequences"] = [
                self._tokenizer.encode(stop, add_special_tokens=False) for stop in stops
            ]
        return params, sample_id

    def sample_ids(self, batch: list[TrainSequence]) -> list[str] | None:
        if not self.enabled:
            return None
        ids = [str(sequence.sample_id) for sequence in batch]
        self._held.difference_update(ids)
        return ids

    def discard_unused(self) -> None:
        held, self._held = sorted(self._held), set()
        if held:
            self._client.router_replay_discard(held)


def checkpoint_id(saved: dict) -> str:
    """The id of the checkpoint a save returned, as ``start_from`` and Cortex's checkpoint list name it."""
    if saved.get("checkpoint_id"):
        return saved["checkpoint_id"]
    if match := _CHECKPOINT_ID.search(str(saved.get("stage_path", ""))):
        return match.group(1)
    raise ValueError(f"Cortex saved a checkpoint without naming it: {saved}")


def resolve_start(start_from: str | Checkpoint) -> Checkpoint:
    """The checkpoint ``start_from`` names: itself, or the last one in a run directory's ``checkpoints.jsonl``."""
    if isinstance(start_from, Checkpoint):
        return start_from
    path = Path(start_from).expanduser() / "checkpoints.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if not lines:
        raise ValueError(f"start_from: {path} lists no checkpoints; is {start_from} a finished run's directory?")
    return Checkpoint.model_validate_json(lines[-1])


@dataclass
class Progress:
    """How far the run in a directory got: the last checkpoint it can continue from, or step 0 without one."""

    step: int = 0
    checkpoint: Checkpoint | None = None


def saved_progress(run_dir: Path, dataset: str, config: HubTrainingConfig) -> Progress:
    """What ``resume`` continues from. Raises ValueError if the run is going, or is not the run ``config`` describes."""
    if not (run_dir / "config.json").exists():
        return Progress()
    if run_status(run_dir) == "running":
        pid = (run_dir / "pid").read_text(encoding="utf-8").strip()
        raise ValueError(
            f"resume: process {pid} is still running {run_dir}; if it is something else, delete its pid file"
        )
    before = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    now = dict(dataset=dataset, **config.model_dump(mode="json"))
    changed = sorted(name for name in now if before.get(name) != now[name] and name not in _CHANGEABLE_ON_RESUME)
    if changed:
        raise ValueError(f"resume: {', '.join(changed)} changed since {run_dir} started; start a new run instead")
    path = run_dir / "checkpoints.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if not lines:
        return Progress()
    checkpoint = Checkpoint.model_validate_json(lines[-1])
    if checkpoint.step is None:
        raise ValueError(f"resume: {path} does not say which step its checkpoint is of; use start_from instead")
    return Progress(checkpoint.step, checkpoint)


def set_aside_after(run_dir: Path, progress: Progress) -> None:
    """Take the steps that will run again out of the run's metrics and trajectories."""
    # Without a checkpoint, the evaluation before the first step runs again too.
    step = progress.step if progress.checkpoint else -1
    metrics = run_dir / "metrics.jsonl"
    if metrics.exists():
        rows = metrics.read_text(encoding="utf-8").splitlines(keepends=True)
        metrics.write_text("".join(row for row in rows if json.loads(row)["step"] <= step), encoding="utf-8")
    aside = run_dir / "set-aside" / datetime.now().strftime("%Y%m%d-%H%M%S")
    for directory in (run_dir / "trajectories").glob("step_*"):
        if int(directory.name.removeprefix("step_")) > step:
            aside.mkdir(parents=True, exist_ok=True)
            directory.rename(aside / directory.name)


def cancel_left_behind(run_dir: Path, backend: CortexConfig) -> None:
    """Cancel the run's previous Cortex job if it is still up, as after a crash that gave the run no time to."""
    from arctic_platform.client.requests import cancel_job_request
    from arctic_platform.client.requests import get_job_request
    from arctic_platform.client.transports.cortex import _JOB_TERMINAL
    from arctic_platform.client.transports.cortex import CortexTransport

    path = run_dir / "cortex_job"
    if not path.exists():
        return
    job_id = path.read_text(encoding="utf-8").strip()
    transport = CortexTransport(backend)
    try:
        if str(transport.call(get_job_request(job_id)).get("status")).lower() not in _JOB_TERMINAL:
            transport.call(cancel_job_request(job_id))
            logger.info("Cancelled Cortex job %s, which the run left behind", job_id)
    finally:
        transport.shutdown()


def check_cortex(backend: CortexConfig, config: HubTrainingConfig) -> str:
    """Check, without requesting GPUs, that Cortex accepts the connection and ``start_from`` fits this run."""
    from arctic_platform.client.requests import capacity_request
    from arctic_platform.client.requests import get_job_request
    from arctic_platform.client.requests import list_checkpoints_request
    from arctic_platform.client.requests import list_jobs_request
    from arctic_platform.client.transports.cortex import CortexTransport

    transport = CortexTransport(backend)
    try:
        transport.call(list_jobs_request("RUNNING"))
        free = {}
        for hardware in _HARDWARE:
            with contextlib.suppress(aiohttp.ClientError):  # The account doesn't have this type.
                free[hardware] = transport.call(capacity_request(hardware))["available_gpus"]
        queue = queue_warning(free, config)
        if config.start_from is None:
            return f"Cortex accepts the connection to {backend.database}.{backend.schema_}.{queue}"
        start = resolve_start(config.start_from)
        try:
            job = transport.call(get_job_request(start.job))
            saved = transport.call(list_checkpoints_request(start.job))
        except aiohttp.ClientResponseError as exc:
            raise ValueError(f"start_from: Cortex has no job {start.job} in this schema ({exc.status})") from None
        if start.checkpoint not in {item.get("checkpoint_id") for item in saved}:
            raise ValueError(f"start_from: job {start.job} has no checkpoint {start.checkpoint}")
        training = next(
            (sub for sub in job.get("sub_jobs") or [] if str(sub.get("job_type")).lower() == "training"), None
        )
        if training is None:
            raise ValueError(f"start_from: job {start.job} has no training sub-job")
        if training.get("model_name") != config.model_name:
            raise ValueError(
                f"start_from: checkpoint {start.checkpoint} is of {training.get('model_name')}; set model_name to it"
            )
        peft = (training.get("training_config") or {}).get("peft_config") or {}
        saved_lora = (peft.get("r", 0), peft.get("target_modules")) if peft else (0, None)
        if saved_lora != config.lora:
            raise ValueError(
                f"start_from: checkpoint {start.checkpoint} was trained with lora_rank={saved_lora[0]} "
                f"lora_target_modules={saved_lora[1]}; set the same"
            )
        return f"Cortex accepts the connection, and checkpoint {start.checkpoint} of job {start.job} fits this run."
    except aiohttp.ClientResponseError as exc:
        raise ValueError(f"Cortex refused the connection ({exc.status}: {exc.message})") from None
    finally:
        transport.shutdown()


class MetricsLog:
    """Writes each step's metrics to ``metrics.jsonl`` and W&B, and a summary to the log."""

    def __init__(self, run_dir: Path, dataset: str, config: HubTrainingConfig) -> None:
        self._file = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        self._wandb = None
        if config.wandb_project:
            import wandb

            self._wandb = wandb.init(
                project=config.wandb_project,
                name=config.wandb_name,
                config=dict(dataset=dataset, **config.model_dump()),
            )

    def log(self, step: int, metrics: dict[str, float]) -> None:
        self._file.write(json.dumps(dict(step=step, **metrics)) + "\n")
        self._file.flush()
        summary = " ".join(f"{k}={v:.4g}" for k, v in sorted(metrics.items()) if not k.startswith("cortex/"))
        logger.info("step %d: %s", step, summary)
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)


def run_groups(
    runner: HubRunner,
    tasks: list[Task],
    n: int,
    name: str,
    traj_dir: Path,
    retry_delays_s: tuple[float, ...] = _STEP_RETRY_DELAYS_S,
) -> list[GradedGroup]:
    """Run ``n`` rollouts of each task and save them, running all of them again if Hub graded none."""
    for delay in (*retry_delays_s, None):
        try:
            groups = runner.submit([HubGroup(task, n, ref) for task, ref in tasks], name).result()
            break
        except HubError as exc:
            if delay is None or isinstance(exc, RewardNameError):
                raise
            logger.warning("%s\nRunning %s again in %.0f seconds.", exc, name, delay)
            time.sleep(delay)
    for index, ((task, _), group) in enumerate(zip(tasks, groups)):
        for repetition, (rollout, grade) in enumerate(group):
            stem = f"{task.rsplit('/', 1)[-1]}_{index}_{repetition}"
            save_rollout(traj_dir, stem, task, rollout, grade)
    return groups


def train(
    config: HubTrainingConfig,
    client: ArcticRLClient,
    runner: HubRunner,
    pad_token_id: int,
    plan: Plan,
    run_dir: Path,
    ranks: int = 1,
    replay: RouterReplay | None = None,
    done: int = 0,
    imitation: list[TrainSequence] | None = None,
) -> dict[str, float]:
    """Evaluate, then train up to step ``max_steps``; return the last step's metrics.

    ``ranks`` is how many data-parallel ranks the training job has, ``done`` how
    many steps a resumed run has behind it, and ``imitation`` the sequences a
    new run trains on before its first evaluation.
    """
    logged = run_dir / "metrics.jsonl"
    evaluated = done > 0 and any(json.loads(row)["step"] == done for row in logged.read_text().splitlines())
    metrics_log = MetricsLog(run_dir, plan.dataset, config)
    traj_root = run_dir / "trajectories"

    def update(batch: list[TrainSequence], sample_ids: list[str] | None = None) -> tuple[dict, dict]:
        kwargs, context = collate(batch, pad_token_id, max_seq_len=config.max_seq_len, with_rl_context=True)
        return train_step(
            client,
            kwargs,
            context=context,
            learning_rate=config.learning_rate,
            processing=grpo_processing(len(batch)),
            sample_ids=sample_ids,
        )

    def evaluate(step: int) -> dict[str, float]:
        if not plan.eval_tasks or not config.eval_every:
            return {}
        if step % config.eval_every and step != config.max_steps:
            return {}
        start = time.time()
        traj_dir = traj_root / f"step_{step}" / "eval"
        try:
            groups = run_groups(runner, plan.eval_tasks, config.eval_group_size, f"arctic-eval-step{step}", traj_dir)
        except RewardNameError:
            raise
        except HubError:
            logger.exception("Step %d: skipping eval, which Hub could not grade", step)
            return {}
        return {**rollout_metrics("eval", groups), "time/eval": time.time() - start}

    if imitation and not done:
        random.Random(config.seed).shuffle(imitation)
        size = max(ranks, config.groups_per_batch * config.group_size)
        # A last batch too small to give every rank a sequence joins the one before.
        starts = [start for start in range(0, len(imitation), size) if start == 0 or len(imitation) - start >= ranks]
        for start, end in zip(starts, [*starts[1:], len(imitation)]):
            update(imitation[start:end])
            logger.info("Imitated %d of %d sequences", end, len(imitation))
        client.sync_weights()

    metrics = {} if evaluated else evaluate(done)
    if metrics:
        metrics_log.log(done, metrics)
    task_batches = batches(plan.train_tasks, config.groups_per_batch, config.seed)
    for _ in range(done):
        next(task_batches)
    for step in range(done + 1, config.max_steps + 1):
        start = time.time()
        traj_dir = traj_root / f"step_{step}" / "train"
        groups = run_groups(runner, next(task_batches), config.group_size, f"arctic-step{step}", traj_dir)
        metrics = {**rollout_metrics("train", groups), "time/rollouts": time.time() - start}

        sequences = sequences_for(groups)
        metrics["train/sequences"] = len(sequences)
        metrics["train/updates"] = 0
        if any(sequence.advantage for sequence in sequences):
            train_start = time.time()
            for batch in minibatches(sequences, ranks):
                fwd_bwd, optim = update(batch, replay.sample_ids(batch) if replay else None)
                metrics["train/updates"] += 1
            client.sync_weights()
            metrics.update(cortex_metrics(fwd_bwd, optim))
            metrics["train/loss"] = float(fwd_bwd["avg_loss"])
            metrics["time/train"] = time.time() - train_start
        else:
            logger.warning("Step %d: every group's rewards were equal, so there is nothing to train on", step)

        if replay:
            replay.discard_unused()
        if (config.save_every and step % config.save_every == 0) or step == config.max_steps:
            saved = checkpoint_id(client.save_checkpoint())
            line = Checkpoint(job=client.transport.job_id, checkpoint=saved, step=step)
            with (run_dir / "checkpoints.jsonl").open("a", encoding="utf-8") as file:
                file.write(line.model_dump_json() + "\n")
            logger.info("Step %d: saved checkpoint %s", step, line.checkpoint)
        metrics.update(evaluate(step))
        metrics["time/step"] = time.time() - start
        metrics_log.log(step, metrics)
    return metrics


@dataclass
class Plan:
    """What a run will do, worked out before any GPUs are requested."""

    dataset: str
    settings: HubSettings
    split: Split
    train_tasks: list[Task]
    eval_tasks: list[Task]
    hub: str
    cortex: str
    tokenizer: Any
    tool_format: ToolFormat
    imitation: list[TrainSequence] = field(default_factory=list)

    def summary(self, config: HubTrainingConfig) -> dict[str, Any]:
        return dict(
            dataset=self.dataset,
            train_tasks=len(self.train_tasks),
            eval_tasks=len(self.eval_tasks),
            imitation_sequences=len(self.imitation),
            hub=self.hub,
            cortex=self.cortex,
            config=config.model_dump(mode="json"),
        )


def plan(dataset: str, config: HubTrainingConfig, backend: CortexConfig, split: Split | None = None) -> Plan:
    """Check the model's chat format, the dataset, the Hub agent and secrets, and the Cortex connection.

    ``split`` is the tasks of a run being resumed, whose dataset may have changed since. Raises ValueError if any
    check fails.
    """
    tokenizer = load_tokenizer(config.model_name)
    try:
        tool_format = find_tool_format(tokenizer, config.template_kwargs)
    except ValueError as exc:
        raise ValueError(f"can't run agents on {config.model_name}: {exc}") from None
    settings = HubSettings(
        model_name=config.model_name,
        organization=config.harbor_organization,
        agent=config.harbor_agent,
        max_turns=config.max_turns,
        agent_timeout_multiplier=config.agent_timeout_multiplier,
        max_concurrent_rollouts=config.max_concurrent_rollouts,
        context_window=config.max_seq_len,
    )
    try:
        split = split or dataset_split(dataset, config)
        train_tasks = [task for part in split.values() for task in part["train"]]
        eval_tasks = [task for part in split.values() for task in part["eval"]]
        if config.max_steps == 0:
            train_tasks = []
        elif config.screened_by:
            train_tasks = solved_sometimes(train_tasks, config.screened_by)
        if config.max_steps and not train_tasks:
            raise ValueError(f"no task of {dataset} is left to train on; lower num_eval_tasks or exclude fewer tasks")
        hub = asyncio.run(preflight(settings, train_tasks + eval_tasks, config.group_size))
    except HubError as exc:
        raise ValueError(str(exc)) from None
    cortex = check_cortex(backend, config)
    imitation = []
    if config.imitate:
        held_out = {name for name, _ in eval_tasks}
        imitation = imitation_sequences(
            config.imitate, held_out, tokenizer, config.template_kwargs, config.max_seq_len
        )
    return Plan(dataset, settings, split, train_tasks, eval_tasks, hub, cortex, tokenizer, tool_format, imitation)


def run(
    dataset: str,
    config: HubTrainingConfig,
    backend: CortexConfig,
    run_dir: Path | None = None,
    *,
    check: bool = False,
    resume: bool = False,
    job: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train on ``dataset``, or with ``check`` only plan the run; return a summary.

    ``dataset`` may name several datasets, separated by commas, to train on all of their tasks.

    ``resume`` continues the run in ``run_dir`` from its last checkpoint, with
    the optimizer state, or starts it if it has none.

    ``job`` is the Cortex job to create, which ``ct train`` takes from the model
    catalog; ``config`` must agree with it. Without one, the job has settings
    that suit Qwen3.5's dense models.

    Everything that can be checked without GPUs is checked first, and a mistake
    raises ValueError. The run writes its settings, log, metrics, checkpoints,
    Cortex job, and every rollout to ``run_dir`` (default
    ``~/harbor-hub-runs/<dataset>-<time>``). Ctrl-C or SIGTERM stops it and
    cancels its Hub and Cortex jobs.
    """
    if backend.job_comment is None:
        # The comment is how people sharing a Cortex schema tell whose job is whose.
        backend = backend.model_copy(update={"job_comment": f"harbor hub {dataset} {config.model_name}"})
    if backend.idle_timeout_seconds is None:
        backend = backend.model_copy(update={"idle_timeout_seconds": config.idle_timeout_minutes * 60})
    progress, split = Progress(), None
    if resume:
        if run_dir is None:
            raise ValueError("resume: name the directory of the run to continue")
        progress = saved_progress(run_dir.expanduser(), dataset, config)
        if progress.checkpoint is not None:
            split = json.loads((run_dir.expanduser() / "tasks.json").read_text(encoding="utf-8"))
    elif run_dir is not None and (run_dir.expanduser() / "config.json").exists():
        raise ValueError(f"{run_dir} already holds a run; resume it, or choose another directory")
    the_plan = plan(dataset, config, backend, split)
    if check:
        return the_plan.summary(config)

    run_dir = (run_dir or default_run_dir(dataset)).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    log_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger("arctic_platform").addHandler(log_file)
    restore_sigterm = None
    if threading.current_thread() is threading.main_thread():
        # A plain `kill` unwinds like Ctrl-C, so the run still cancels its Hub jobs and its Cortex job.
        restore_sigterm = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        (run_dir / "config.json").write_text(
            json.dumps(dict(dataset=dataset, **config.model_dump(mode="json")), indent=2), encoding="utf-8"
        )
        (run_dir / "tasks.json").write_text(json.dumps(the_plan.split), encoding="utf-8")
        (run_dir / "pid").write_text(str(os.getpid()), encoding="utf-8")
        logger.info(the_plan.hub)
        logger.info(the_plan.cortex)
        logger.info(
            "Training on %d tasks, evaluating on %d; writing to %s",
            len(the_plan.train_tasks),
            len(the_plan.eval_tasks),
            run_dir,
        )
        if resume:
            cancel_left_behind(run_dir, backend)
            set_aside_after(run_dir, progress)
            logger.info("Resuming after step %d", progress.step)
        last = _train_on_cortex(config, backend, the_plan, run_dir, job, progress)
        return dict(the_plan.summary(config), run_dir=str(run_dir), last_step=last)
    except Exception:
        logger.exception("The run stopped. Once the cause is fixed, resume continues it from its last checkpoint")
        raise
    finally:
        if restore_sigterm is not None:
            signal.signal(signal.SIGTERM, restore_sigterm)
        logging.getLogger("arctic_platform").removeHandler(log_file)
        log_file.close()


def load_tokenizer(model_name: str) -> Any:
    """``model_name``'s tokenizer, with a chat template. Raises ValueError if the model has none to load."""
    # Imported late: it takes seconds, and a mistake in the settings should be reported at once.
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError
    from transformers import AutoTokenizer

    problem = "it has no chat template"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.chat_template:
            return tokenizer
    except Exception as exc:  # noqa: BLE001 - transformers raises many kinds, and the fallback may still load
        gated = isinstance(exc, GatedRepoError) or "gated repo" in str(exc)
        if gated:
            raise ValueError(
                f"{model_name} is gated on Hugging Face: accept its terms there and set HF_TOKEN"
            ) from None
        problem = str(exc).splitlines()[0]
    # Qwen4 renders prompts with its own code, and publishes the same tokenizer and template in standard form here.
    folder = Path(snapshot_download(model_name, allow_patterns=["tokenizer-compat/*"])) / "tokenizer-compat"
    if not folder.is_dir():
        raise ValueError(f"cannot load the tokenizer of {model_name}: {problem}")
    return AutoTokenizer.from_pretrained(folder)


def _train_on_cortex(
    config: HubTrainingConfig,
    backend: CortexConfig,
    plan: Plan,
    run_dir: Path,
    job: dict[str, Any] | None,
    progress: Progress,
) -> dict[str, float]:
    tokenizer = plan.tokenizer
    start = progress.checkpoint
    # A new run takes only the weights of the checkpoint it starts from; a resumed one also takes its optimizer.
    load_optimizer = start is not None or config.start_from is None
    if start is None and config.start_from is not None:
        start = resolve_start(config.start_from)
    client_settings = build_client_config(config, backend, job, load_optimizer=load_optimizer)
    with running_client(client_settings, ArcticRLClient) as client:
        (run_dir / "cortex_job").write_text(client.transport.job_id, encoding="utf-8")
        if start is not None:
            client.load_checkpoint(checkpoint_id=start.checkpoint, source_job_id=start.job)
            client.sync_weights()
            logger.info("Started from checkpoint %s of job %s", start.checkpoint, start.job)
        # The proxy samples on its own event loop, through a second client on the same job.
        sampler = AsyncArcticRLClient(client.reconnect_config())

        replay = RouterReplay(client, tokenizer) if config.training_gpus else None

        async def generate(prompt_ids: list[int], sampling_params: dict[str, Any], routing_key: str | None) -> dict:
            params, sample_id = replay.tag(sampling_params) if replay else (sampling_params, None)
            (result,) = await sampler.generate([list(prompt_ids)], params, routing_key)
            return dict(result, sample_id=sample_id)

        proxy = ChatCompletionsProxy(
            generate_fn=generate,
            tokenizer=tokenizer,
            model_name=config.model_name,
            max_model_len=config.max_seq_len,
            default_max_tokens=config.max_tokens,
            template_kwargs=config.template_kwargs,
            tool_format=plan.tool_format,
        )
        proxy.start()
        runner = HubRunner(proxy, plan.settings)
        try:
            runner.start()
            pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            ranks = data_parallel_ranks(client) if config.training_gpus else 1
            return train(
                config, client, runner, pad_token_id, plan, run_dir, ranks, replay, progress.step, plan.imitation
            )
        finally:
            runner.close()
            proxy.stop()
            asyncio.run(sampler.shutdown())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m arctic_platform.integrations.harbor.training",
        description=(
            "RL on a Harbor Hub dataset with Cortex Training. The connection comes from the ARCTIC_CORTEX_* "
            "variables; `ct train` takes the same arguments and uses your `ct login` profile instead."
        ),
    )
    parser.add_argument("--harbor-hub-dataset", required=True, metavar="ORG/NAME[@VERSION]")
    parser.add_argument("--config", required=True, help="JSON file of settings; {} keeps every default.")
    parser.add_argument("--check", action="store_true", help="Check everything without requesting GPUs, then exit.")
    parser.add_argument(
        "--run-dir", type=Path, help="Where the run writes (default ~/harbor-hub-runs/<dataset>-<time>)."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue the run in --run-dir from its last checkpoint, if it has one."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("arctic_platform").setLevel(logging.INFO)
    try:
        config = load_config(args.config)
        try:
            backend = CortexConfig()
        except ValidationError:
            raise ValueError(
                "no Cortex connection: export ARCTIC_CORTEX_HOST, _DATABASE, _SCHEMA, and _PAT, or use `ct train`"
            ) from None
        summary = run(args.harbor_hub_dataset, config, backend, args.run_dir, check=args.check, resume=args.resume)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
