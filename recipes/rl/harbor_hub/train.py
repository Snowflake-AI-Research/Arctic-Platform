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
"""RL on Harbor Hub tasks, trained on Cortex Training.

Harbor Hub runs each task's sandbox, agent, and verifier. The agent's model
calls come back over Hub's relay to a local OpenAI-compatible proxy, which
samples them from the Cortex job and keeps the sampled tokens. Each step runs
``group_size`` rollouts of ``groups_per_batch`` tasks and trains on their
tokens, weighted by each rollout's reward minus its group's mean.

    python -m recipes.rl.harbor_hub.train dataset=reasoning-gym/reasoning-gym-easy num_eval_tasks=48
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import signal
import sys
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
import chz
from pydantic import ValidationError

from arctic_platform.client import ArcticClientConfig
from arctic_platform.client import ArcticRLClient
from arctic_platform.client import AsyncArcticRLClient
from arctic_platform.client import CortexConfig
from arctic_platform.integrations.harbor.hub import HubError
from arctic_platform.integrations.harbor.hub import HubGroup
from arctic_platform.integrations.harbor.hub import HubRollout
from arctic_platform.integrations.harbor.hub import HubRunner
from arctic_platform.integrations.harbor.hub import HubSettings
from arctic_platform.integrations.harbor.hub import dataset_tasks
from arctic_platform.integrations.harbor.hub import preflight
from arctic_platform.integrations.harbor.hub import save_rollout
from arctic_platform.integrations.harness.episodes import training_sequences
from arctic_platform.integrations.harness.generator import Grade
from arctic_platform.integrations.harness.proxy import ChatCompletionsProxy
from recipes.recipe_utils import TrainSequence
from recipes.recipe_utils import client_config
from recipes.recipe_utils import collate
from recipes.recipe_utils import load_backend
from recipes.recipe_utils import running_client
from recipes.recipe_utils import sequence_from_rollout
from recipes.recipe_utils import train_step

logger = logging.getLogger(__name__)

Task = tuple[str, str]
GradedGroup = list[tuple[HubRollout, Grade]]

# Cortex returns about 18 bytes per token of a step's batch and refuses a response over 128 MiB, but only after
# provisioning the GPUs and running the step.
_RESPONSE_BYTES_PER_TOKEN = 18
_RESPONSE_CAP_BYTES = 128 * 1024 * 1024
# Waits before rerunning a step Hub graded none of, as in an outage longer than Hub's own request retries.
_STEP_RETRY_DELAYS_S = (60.0, 300.0)


@chz.chz
class Config:
    # Tasks: a Harbor Hub dataset, org/name[@version]. Evaluate on num_eval_tasks of its tasks, held out of training,
    # or on eval_dataset.
    dataset: str
    num_eval_tasks: int = 0
    eval_dataset: str | None = None

    # The Hub agent, which must call the OpenAI Chat Completions API, and the Hub organization billed (default: your
    # personal workspace).
    harbor_agent: str = "pi"
    harbor_organization: str | None = None
    max_turns: int = 10
    # Scales each task's agent timeout, which is usually set for a fast API model.
    agent_timeout_multiplier: float = 2.0
    # Hub's relay refuses model calls once about 130 are pending; whole jobs wait for room under this cap.
    max_concurrent_rollouts: int = 64
    enable_thinking: bool = False

    model_name: str = "Qwen/Qwen3.5-4B"
    # 0 trains the full weights. Targets are all-linear or comma-separated module names.
    lora_rank: int = 32
    lora_target_modules: str = "all-linear"
    learning_rate: float = 5e-5
    training_gpus: int = 2
    sampling_gpus: int = 4

    groups_per_batch: int = 8
    group_size: int = 8
    max_steps: int = 50
    # Tokens per model call, and per training sequence (a rollout's whole conversation).
    max_tokens: int = 4096
    max_seq_len: int = 32768
    # 0 turns evaluation off; otherwise it runs before training, every eval_every steps, and after the last.
    eval_every: int = 5
    eval_group_size: int = 2
    # 0 saves only after the last step.
    save_every: int = 10
    # Orders the training tasks. The held-out tasks don't depend on it, so held-out reward compares across runs.
    seed: int = 0

    # Check the settings, the dataset on Hub, and the Cortex connection, then exit without requesting GPUs.
    dry_run: bool = False
    # Cortex connection JSON (host, pat, database, schema). Default: the ARCTIC_CORTEX_* variables.
    cortex_config: str | None = None
    # Default: ~/harbor-hub-runs/<dataset>-<time>.
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None


def check(config: Config) -> None:
    """Refuse settings that would fail only after the GPUs are provisioned."""
    if config.group_size < 2:
        raise ValueError("group_size must be at least 2: each rollout is scored against its group's mean")
    if config.max_tokens >= config.max_seq_len:
        raise ValueError(f"max_tokens ({config.max_tokens}) must be below max_seq_len ({config.max_seq_len})")
    response_bytes = config.groups_per_batch * config.group_size * config.max_seq_len * _RESPONSE_BYTES_PER_TOKEN
    if response_bytes > _RESPONSE_CAP_BYTES:
        raise ValueError(
            f"{config.groups_per_batch} x {config.group_size} sequences of up to {config.max_seq_len} tokens can "
            "exceed Cortex's 128 MiB response cap; lower groups_per_batch, group_size, or max_seq_len"
        )
    if config.eval_dataset and config.num_eval_tasks:
        raise ValueError("hold out num_eval_tasks or name an eval_dataset, not both")
    if config.max_steps == 0 and not ((config.num_eval_tasks or config.eval_dataset) and config.eval_every):
        raise ValueError("max_steps=0 only evaluates the base model; set num_eval_tasks or eval_dataset")


def split_tasks(tasks: list[Task], num_eval_tasks: int) -> tuple[list[Task], list[Task]]:
    """``(train, eval)``, holding out the same ``num_eval_tasks`` tasks on every run, whatever its seed."""
    shuffled = list(tasks)
    random.Random(0).shuffle(shuffled)
    held_out, train = shuffled[:num_eval_tasks], shuffled[num_eval_tasks:]
    if not train:
        raise ValueError(
            f"holding out {num_eval_tasks} eval tasks leaves none of {len(tasks)} to train on; lower num_eval_tasks"
        )
    return train, held_out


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
    """One sequence per rollout, with its reward minus its group's mean as the advantage.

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
            for prompt, response, mask in training_sequences(rollout.episodes, step_wise=False):
                if any(mask):
                    sequences.append(sequence_from_rollout(prompt, response, grade.reward - mean, loss_mask=mask))
    return sequences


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


def build_client_config(config: Config, backend: CortexConfig) -> ArcticClientConfig:
    targets = config.lora_target_modules
    return client_config(
        backend=backend,
        model_name=config.model_name,
        max_seq_len=config.max_seq_len,
        seed=config.seed,
        dtype="bfloat16",
        training_gpus=config.training_gpus,
        sampling_gpus=config.sampling_gpus,
        gpu_memory_utilization=0.8,
        lora_rank=config.lora_rank,
        lora_target_modules=targets if targets == "all-linear" else targets.split(","),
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
        ds_worker_config={"attn_implementation": "flash_attention_3", "enable_gradient_checkpointing": True},
    )


def cortex_connection(path: str | None) -> CortexConfig:
    """The Cortex connection in the JSON file at ``path``, or else in the ``ARCTIC_CORTEX_*`` variables."""
    if path:
        return load_backend(path)
    try:
        return CortexConfig()
    except ValidationError as exc:
        raise SystemExit(
            "No Cortex connection. Export ARCTIC_CORTEX_HOST, ARCTIC_CORTEX_DATABASE, ARCTIC_CORTEX_SCHEMA, and "
            "ARCTIC_CORTEX_PAT, or pass cortex_config=<connection JSON>."
        ) from exc


def check_cortex(backend: CortexConfig) -> str:
    """Ask Cortex for its running jobs, which needs the connection to work but requests no GPUs."""
    from arctic_platform.client.requests import list_jobs_request
    from arctic_platform.client.transports.cortex import CortexTransport

    transport = CortexTransport(backend)
    try:
        transport.call(list_jobs_request("RUNNING"))
    except aiohttp.ClientResponseError as exc:
        raise SystemExit(f"Not starting: Cortex refused the connection ({exc.status}: {exc.message})") from None
    finally:
        transport.shutdown()
    return f"Cortex accepts the connection to {backend.database}.{backend.schema_}."


def cortex_backend(config: Config) -> CortexConfig:
    backend = cortex_connection(config.cortex_config)
    if backend.job_comment is None:
        # The comment is how people sharing a Cortex schema tell whose job is whose.
        backend = backend.model_copy(update={"job_comment": f"harbor hub {config.dataset} {config.model_name}"})
    return backend


class MetricsLog:
    """Writes each step's metrics to ``metrics.jsonl`` and W&B, and a summary to the log."""

    def __init__(self, log_dir: Path, config: Config) -> None:
        self._file = (log_dir / "metrics.jsonl").open("a", encoding="utf-8")
        self._wandb = None
        if config.wandb_project:
            import wandb

            self._wandb = wandb.init(project=config.wandb_project, name=config.wandb_name, config=chz.asdict(config))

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
            if delay is None:
                raise
            logger.warning("%s\nRunning %s again in %.0f seconds.", exc, name, delay)
            time.sleep(delay)
    for index, ((task, _), group) in enumerate(zip(tasks, groups)):
        for repetition, (rollout, grade) in enumerate(group):
            stem = f"{task.rsplit('/', 1)[-1]}_{index}_{repetition}"
            save_rollout(traj_dir, stem, task, rollout, grade)
    return groups


def train(
    config: Config,
    client: ArcticRLClient,
    runner: HubRunner,
    pad_token_id: int,
    train_tasks: list[Task],
    eval_tasks: list[Task],
    log_dir: Path,
) -> None:
    metrics_log = MetricsLog(log_dir, config)
    traj_root = log_dir / "trajectories"

    def evaluate(step: int) -> dict[str, float]:
        if not eval_tasks or not config.eval_every:
            return {}
        if step % config.eval_every and step != config.max_steps:
            return {}
        start = time.time()
        traj_dir = traj_root / f"step_{step}" / "eval"
        try:
            groups = run_groups(runner, eval_tasks, config.eval_group_size, f"arctic-eval-step{step}", traj_dir)
        except HubError:
            logger.exception("Step %d: skipping eval, which Hub could not grade", step)
            return {}
        return {**rollout_metrics("eval", groups), "time/eval": time.time() - start}

    if metrics := evaluate(0):
        metrics_log.log(0, metrics)
    task_batches = batches(train_tasks, config.groups_per_batch, config.seed)
    for step in range(1, config.max_steps + 1):
        start = time.time()
        traj_dir = traj_root / f"step_{step}" / "train"
        groups = run_groups(runner, next(task_batches), config.group_size, f"arctic-step{step}", traj_dir)
        metrics = {**rollout_metrics("train", groups), "time/rollouts": time.time() - start}

        sequences = sequences_for(groups)
        metrics["train/sequences"] = len(sequences)
        if any(sequence.advantage for sequence in sequences):
            train_start = time.time()
            kwargs, context = collate(sequences, pad_token_id, max_seq_len=config.max_seq_len, with_rl_context=True)
            fwd_bwd, optim = train_step(
                client,
                kwargs,
                context=context,
                learning_rate=config.learning_rate,
                processing=grpo_processing(len(sequences)),
            )
            client.sync_weights()
            metrics.update(cortex_metrics(fwd_bwd, optim))
            metrics["train/loss"] = float(fwd_bwd["avg_loss"])
            metrics["time/train"] = time.time() - train_start
        else:
            logger.warning("Step %d: every group's rewards were equal, so there is nothing to train on", step)

        if (config.save_every and step % config.save_every == 0) or step == config.max_steps:
            checkpoint = client.save_checkpoint()
            logger.info("Step %d: saved checkpoint %s", step, checkpoint.get("stage_path") or checkpoint)
        metrics.update(evaluate(step))
        metrics["time/step"] = time.time() - start
        metrics_log.log(step, metrics)


def prepare(config: Config) -> tuple[CortexConfig, HubSettings, list[Task], list[Task]]:
    """Everything that can fail before GPUs are requested: the settings, the dataset, and a Hub dry run."""
    check(config)
    backend = cortex_backend(config)
    settings = HubSettings(
        model_name=config.model_name,
        organization=config.harbor_organization,
        agent=config.harbor_agent,
        max_turns=config.max_turns,
        agent_timeout_multiplier=config.agent_timeout_multiplier,
        max_concurrent_rollouts=config.max_concurrent_rollouts,
    )
    tasks = asyncio.run(dataset_tasks(config.dataset))
    if config.eval_dataset:
        train_tasks, eval_tasks = tasks, asyncio.run(dataset_tasks(config.eval_dataset))
    else:
        train_tasks, eval_tasks = split_tasks(tasks, config.num_eval_tasks)
    logger.info(asyncio.run(preflight(settings, train_tasks + eval_tasks, config.group_size)))
    return backend, settings, train_tasks, eval_tasks


def main(config: Config) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in (__name__, "arctic_platform"):
        logging.getLogger(name).setLevel(logging.INFO)
    # A plain `kill` unwinds like Ctrl-C, so the run still cancels its Hub jobs and its Cortex job.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        backend, settings, train_tasks, eval_tasks = prepare(config)
    except (HubError, ValueError) as exc:
        raise SystemExit(f"Not starting: {exc}") from None
    if config.dry_run:
        logger.info(check_cortex(backend))
        logger.info("Dry run: would train on %d tasks and evaluate on %d", len(train_tasks), len(eval_tasks))
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    default_dir = Path.home() / "harbor-hub-runs" / f"{config.dataset.replace('/', '-')}-{stamp}"
    log_dir = Path(config.log_path or default_dir).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(chz.asdict(config), indent=2), encoding="utf-8")
    logger.info("Training on %d tasks, evaluating on %d; logs in %s", len(train_tasks), len(eval_tasks), log_dir)

    # Imported late: it takes seconds, and a mistake in the settings should be reported at once.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    with running_client(build_client_config(config, backend), ArcticRLClient) as client:
        (log_dir / "cortex_job").write_text(client.transport.job_id, encoding="utf-8")
        # The proxy samples on its own event loop, through a second client on the same job.
        sampler = AsyncArcticRLClient(client.reconnect_config())

        async def generate(prompt_ids: list[int], sampling_params: dict[str, Any], routing_key: str | None) -> dict:
            (result,) = await sampler.generate([list(prompt_ids)], sampling_params, routing_key)
            return result

        proxy = ChatCompletionsProxy(
            generate_fn=generate,
            tokenizer=tokenizer,
            model_name=config.model_name,
            max_model_len=config.max_seq_len,
            default_max_tokens=config.max_tokens,
            template_kwargs=dict(enable_thinking=config.enable_thinking),
        )
        proxy.start()
        runner = HubRunner(proxy, settings)
        try:
            runner.start()
            pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            train(config, client, runner, pad_token_id, train_tasks, eval_tasks, log_dir)
        finally:
            runner.close()
            proxy.stop()
            asyncio.run(sampler.shutdown())


if __name__ == "__main__":
    chz.nested_entrypoint(main)
