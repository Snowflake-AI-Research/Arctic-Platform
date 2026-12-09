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

"""Launch an RL run whose trainer and policy inference run on Snowflake Cortex.

The orchestrator and env servers run locally exactly as under ``rl``; the Cortex worker
(``arctic_platform.integrations.prime_rl.worker``) stands in for the trainer and the
inference server, and one teacher proxy (``arctic_platform.integrations.prime_rl.teacher``)
per ``[[cortex.teachers]]`` serves the frozen teacher of the ``opd`` envs. The launcher owns
the Cortex jobs: it creates them, waits for them to run, and cancels them on exit.
"""

import json
import os
import signal
import sys
import time
import uuid
from pathlib import Path

import httpx
from huggingface_hub import snapshot_download
from prime_rl.entrypoints.dashboard import ensure_dashboard
from prime_rl.entrypoints.dashboard import log_dashboard_url
from prime_rl.entrypoints.rl import ENVS_DIR
from prime_rl.entrypoints.rl import ORCHESTRATOR_CONFIG
from prime_rl.entrypoints.rl import env_server_names
from prime_rl.entrypoints.rl import env_servers
from prime_rl.entrypoints.rl import rl_config_components
from prime_rl.entrypoints.rl import write_subconfigs
from prime_rl.utils.config import cli
from prime_rl.utils.config import dump_resolved_config
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import clean_future_steps
from prime_rl.utils.pathing import format_config_message
from prime_rl.utils.pathing import format_log_message
from prime_rl.utils.pathing import prepare_attempt_dirs
from prime_rl.utils.pathing import validate_run_dir
from prime_rl.utils.pathing import write_launch_artifacts
from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS
from prime_rl.utils.process import ProcessGroup
from prime_rl.utils.process import set_proc_title

from .config import CortexRLConfig
from .config import CortexTeacherConfig
from .config import CortexTeacherProxyConfig
from .config import CortexWorkerConfig
from .jobs import CortexJobs
from .jobs import job_body
from .jobs import teacher_job_body

WORKER_MODULE = "arctic_platform.integrations.prime_rl.worker"
TEACHER_MODULE = "arctic_platform.integrations.prime_rl.teacher"
CORTEX_WORKER_CONFIG = "cortex.json"
CORTEX_JOB_BODY = "cortex_job_body.json"
CORTEX_JOB = "cortex_job.json"
TEACHERS_DIR = "teachers"


def write_worker_config(config: CortexRLConfig, job_id: str, config_dir: Path) -> Path:
    worker = CortexWorkerConfig(
        cortex=config.cortex,
        job_id=job_id,
        trainer=config.trainer,
        max_model_len=config.orchestrator.seq_len,
        renderer=config.orchestrator.renderer,
        loss_components=config.loss_components,
    )
    path = config_dir / CORTEX_WORKER_CONFIG
    path.write_text(json.dumps(dump_resolved_config(worker), indent=2))
    return path


def teacher_file(teacher: CortexTeacherConfig, suffix: str) -> str:
    return f"{teacher.name.replace('/', '--')}{suffix}"


def teacher_body_path(config_dir: Path, teacher: CortexTeacherConfig) -> Path:
    return config_dir / TEACHERS_DIR / teacher_file(teacher, "_job_body.json")


def write_teacher_config(config: CortexRLConfig, teacher: CortexTeacherConfig, job_id: str, config_dir: Path) -> Path:
    proxy = CortexTeacherProxyConfig(
        cortex=config.cortex,
        teacher=teacher,
        job_id=job_id,
        max_model_len=config.teacher_max_seq_len(teacher),
        log_level=config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
    )
    path = config_dir / TEACHERS_DIR / teacher_file(teacher, ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dump_resolved_config(proxy), indent=2))
    return path


def wait_for_teachers(processes: ProcessGroup, teachers: list[CortexTeacherConfig], timeout: float) -> None:
    """Block until every teacher proxy reports healthy, which it does after its first score."""
    pending = {teacher.name: f"http://{teacher.host}:{teacher.port}/health" for teacher in teachers}
    deadline = time.monotonic() + timeout
    while pending:
        if processes.error_queue:
            raise processes.error_queue[0]
        for name, url in list(pending.items()):
            if processes.stop_events[f"teacher {name}"].is_set():
                raise RuntimeError(f"Teacher proxy {name} exited before serving")
            try:
                if httpx.get(url, timeout=5.0).status_code == 200:
                    del pending[name]
            except httpx.HTTPError:
                pass
        if pending and time.monotonic() > deadline:
            raise TimeoutError(f"Teacher proxies {sorted(pending)} did not become healthy within {timeout:.0f}s")
        if pending:
            time.sleep(2.0)


def cortex_rl(config: CortexRLConfig) -> None:
    os.environ.setdefault("PRL_RUN_ID", uuid.uuid4().hex)
    assert config.run.name is not None  # resolved at construction
    os.environ["PRL_RUN_NAME"] = config.run.name
    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
        json_logging=config.log.json_logging,
    )

    clean = config.clean and not os.environ.get("NEVER_CLEAN")
    validate_run_dir(config.run_dir, output_dir=config.output_dir, resuming=False, clean=clean)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    clean_future_steps(config.run_dir, -1)

    config_dir, log_dir = prepare_attempt_dirs(config.run_dir)
    write_launch_artifacts(config_dir, "cortex-rl")
    write_subconfigs(config, config_dir)
    body = job_body(config)
    (config_dir / CORTEX_JOB_BODY).write_text(json.dumps(body, indent=2))
    components = [*rl_config_components(config, config_dir), ("Cortex job", config_dir / CORTEX_JOB_BODY)]
    teacher_bodies = {}
    for teacher in config.cortex.teachers:
        if teacher.job_id is None:
            teacher_bodies[teacher.name] = teacher_job_body(config, teacher)
            path = teacher_body_path(config_dir, teacher)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(teacher_bodies[teacher.name], indent=2))
    if teacher_bodies:
        components.append(("Teacher jobs", config_dir / TEACHERS_DIR / "*_job_body.json"))
    logger.info(f"Configs:\n{format_config_message(config_dir, 'cortex-rl', components)}")
    if config.dry_run:
        logger.success("Dry run complete. To start the run, remove --dry-run from your command.")
        return

    # Config and tokenizer only: the weights live on Cortex.
    snapshot_download(
        repo_id=config.trainer.model.name,
        repo_type="model",
        allow_patterns=["*.json", "*.txt", "tokenizer*", "*.jinja"],
    )

    # A plain SIGTERM would skip the cleanup below and leave the job holding its GPUs.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(1))
    jobs = CortexJobs(config.cortex.connection, config.cortex.request_timeout)
    created_jobs: list[str] = []

    def create_or_attach(label: str, body: dict | None, job_id: str | None) -> str:
        if job_id is None:
            job_id = jobs.create(body)
            created_jobs.append(job_id)
        logger.info(f"{'Created' if job_id in created_jobs else 'Attached to'} Cortex job {job_id} ({label})")
        return job_id

    try:
        # Create every job before waiting on any, so they are placed in parallel.
        job_id = create_or_attach("policy", body, config.cortex.job_id)
        teacher_jobs = {
            teacher.name: create_or_attach(f"teacher {teacher.name}", teacher_bodies.get(teacher.name), teacher.job_id)
            for teacher in config.cortex.teachers
        }
        record = {
            "job_id": job_id,
            "created": job_id in created_jobs,
            "teachers": {
                name: {"job_id": teacher_job, "created": teacher_job in created_jobs}
                for name, teacher_job in teacher_jobs.items()
            },
        }
        (config.run_dir / CORTEX_JOB).write_text(json.dumps(record, indent=2))
        for each_job in [job_id, *teacher_jobs.values()]:
            jobs.wait_running(each_job, config.cortex.job_ready_timeout)
        worker_config = write_worker_config(config, job_id, config_dir)
        teacher_configs = {
            teacher.name: write_teacher_config(config, teacher, teacher_jobs[teacher.name], config_dir)
            for teacher in config.cortex.teachers
        }
        logger.info(
            format_log_message(
                log_dir=log_dir,
                trainer=False,
                orchestrator=True,
                inference=False,
                env_names={split: env_server_names(config, split) for split in ("train", "eval")},
            )
            + f"\n  {'Cortex worker:':<18}tail -F {log_dir / 'cortex.log'}"
            + (f"\n  {'Teacher proxies:':<18}tail -F {log_dir / TEACHERS_DIR}/*.log" if config.cortex.teachers else "")
        )
        dashboard_url = ensure_dashboard(config.output_dir, logger) if config.dashboard else None

        # Shared W&B mode, as under `rl`: the worker logs the trainer side of one run.
        wandb_shared_env = {"WANDB_SHARED_MODE": "1", "WANDB_RUN_ID": os.environ["PRL_RUN_ID"]}
        with ProcessGroup() as processes:
            for split, source in env_servers(config):
                name = source.resolved_name
                logger.info(f"Starting {name} server")
                processes.start(
                    f"{split} env server {name}",
                    ["env-server", "@", (config_dir / ENVS_DIR / split / f"{name}.json").as_posix()],
                    env={**os.environ, **DEFAULT_COMMON_ENV_VARS, **config.env_vars, **config.orchestrator.env_vars},
                    log_path=log_dir / ENVS_DIR / split / f"{name}.log",
                )

            logger.info(f"Starting the Cortex worker at {config.cortex.base_url}")
            processes.start(
                "cortex",
                [sys.executable, "-m", WORKER_MODULE, "@", worker_config.as_posix()],
                env={
                    **os.environ,
                    **DEFAULT_COMMON_ENV_VARS,
                    "LOGURU_FORCE_COLORS": "1",
                    **config.env_vars,
                    **config.trainer.env_vars,
                    **wandb_shared_env,
                    "WANDB_SHARED_LABEL": "trainer",
                },
                log_path=log_dir / "cortex.log",
            )

            for teacher in config.cortex.teachers:
                logger.info(f"Starting the teacher proxy of {teacher.name} at {teacher.base_url}")
                processes.start(
                    f"teacher {teacher.name}",
                    [sys.executable, "-m", TEACHER_MODULE, "@", teacher_configs[teacher.name].as_posix()],
                    env={**os.environ, **DEFAULT_COMMON_ENV_VARS, "LOGURU_FORCE_COLORS": "1", **config.env_vars},
                    log_path=log_dir / TEACHERS_DIR / teacher_file(teacher, ".log"),
                )
            wait_for_teachers(processes, config.cortex.teachers, config.cortex.poll_timeout)

            logger.info("Starting orchestrator")
            processes.start(
                "orchestrator",
                ["orchestrator", "@", (config_dir / ORCHESTRATOR_CONFIG).as_posix()],
                env={
                    **os.environ,
                    **DEFAULT_COMMON_ENV_VARS,
                    "LOGURU_FORCE_COLORS": "1",
                    "WANDB_PROGRAM": f"python -m {__package__}.rl",
                    "WANDB_ARGS": json.dumps(sys.argv),
                    **config.env_vars,
                    **config.orchestrator.env_vars,
                    **wandb_shared_env,
                    "WANDB_SHARED_LABEL": "orchestrator",
                },
                log_path=log_dir / "orchestrator.log",
            )

            logger.success("Launcher complete")
            log_dashboard_url(logger, dashboard_url)
            # The worker serves the policy until the orchestrator is done; its failure still ends the run.
            processes.wait("orchestrator")
            logger.success("Training finished!")
    finally:
        if not config.cortex.keep_job:
            for each_job in created_jobs:
                logger.info(f"Cancelling Cortex job {each_job}")
                try:
                    jobs.cancel(each_job)
                except Exception as error:
                    # Keep cancelling the others: each holds GPUs until cancelled.
                    logger.error(f"Could not cancel Cortex job {each_job}, which may still hold GPUs: {error!r}")
        jobs.close()


def main():
    set_proc_title("Launcher")
    cortex_rl(cli(CortexRLConfig))


if __name__ == "__main__":
    main()
