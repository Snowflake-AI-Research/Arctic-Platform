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

The orchestrator and env servers run locally exactly as under ``rl`` (the launcher starts the
env servers where ``rl`` does, the orchestrator starts them on the sample line); the Cortex worker
(``arctic_platform.integrations.prime_rl.worker``) stands in for the trainer and the
inference server, and one teacher proxy (``arctic_platform.integrations.prime_rl.teacher``)
per ``[[cortex.teachers]]`` serves the frozen teacher of the ``opd`` envs. The launcher owns
the Cortex jobs: it creates them, waits for them to run, and cancels them on exit.

A resume (``[cortex.resume]``) picks a record of ``cortex_checkpoints.jsonl`` (see
``checkpoint.py``), drops the state past it, and hands the checkpoint to the worker, which loads
it before serving, and the record's orchestrator state to the orchestrator: as ``resume.dir`` on
the micro-batch line, and restored into the orchestrator's checkpoint of the step for
``ckpt.resume_step`` on the sample line.
"""

import json
import os
import shutil
import signal
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import snapshot_download
from prime_rl.configs.orchestrator import CheckpointConfig as OrchestratorCheckpointConfig
from prime_rl.utils.config import cli
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import clean_future_steps
from prime_rl.utils.pathing import get_all_ckpt_steps
from prime_rl.utils.pathing import get_broadcast_dir
from prime_rl.utils.pathing import get_step_path
from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS
from prime_rl.utils.process import set_proc_title

from . import _prime_rl
from ._prime_rl import ORCHESTRATOR_DONE_MARKER
from ._prime_rl import SAMPLE_LINE
from ._prime_rl import ProcessGroup
from ._prime_rl import keep_previous_logs
from .checkpoint import CHECKPOINTS_FILE
from .checkpoint import CheckpointRecordError
from .checkpoint import check_record
from .checkpoint import clean_orphaned_snapshots
from .checkpoint import clean_orphaned_state
from .checkpoint import read_records
from .checkpoint import restore_orchestrator_state
from .checkpoint import select_record
from .checkpoint import snapshot_dir
from .checkpoint import supersede_records
from .checkpoint import training_shape
from .config import TRAINING_FINISHED
from .config import CortexRLConfig
from .config import CortexTeacherConfig
from .config import CortexTeacherProxyConfig
from .config import CortexWorkerConfig
from .config import CortexWorkerResume
from .jobs import CortexJobs
from .jobs import job_body
from .jobs import sub_job_table
from .jobs import teacher_job_body
from .jobs import teacher_sub_job_indices
from .proof import RUN_FILE
from .proof import ProofRecorder
from .proof import check_fresh
from .proof import run_record

WORKER_MODULE = "arctic_platform.integrations.prime_rl.worker"
TEACHER_MODULE = "arctic_platform.integrations.prime_rl.teacher"
CORTEX_WORKER_CONFIG = "cortex.json"
CORTEX_JOB_BODY = "cortex_job_body.json"
CORTEX_JOB = "cortex_job.json"
# Every launch's jobs, appended; CORTEX_JOB holds the latest launch's.
CORTEX_JOBS = "cortex_jobs.jsonl"
TEACHERS_DIR = "teachers"

if SAMPLE_LINE:
    import tomli_w
    from prime_rl.utils.config import to_toml_dict
    from prime_rl.utils.pathing import get_log_dir
    from prime_rl.utils.pathing import get_rollout_dir
    from prime_rl.utils.pathing import validate_output_dir

    ORCHESTRATOR_CONFIG = "orchestrator.toml"
else:
    from prime_rl.configs.shared import ResumeConfig
    from prime_rl.entrypoints.dashboard import ensure_dashboard
    from prime_rl.entrypoints.dashboard import log_dashboard_url
    from prime_rl.entrypoints.rl import ENVS_DIR
    from prime_rl.entrypoints.rl import ORCHESTRATOR_CONFIG
    from prime_rl.entrypoints.rl import env_server_names
    from prime_rl.entrypoints.rl import env_servers
    from prime_rl.entrypoints.rl import rl_config_components
    from prime_rl.entrypoints.rl import write_subconfigs
    from prime_rl.utils.config import dump_resolved_config
    from prime_rl.utils.pathing import format_config_message
    from prime_rl.utils.pathing import format_log_message
    from prime_rl.utils.pathing import prepare_attempt_dirs
    from prime_rl.utils.pathing import validate_run_dir
    from prime_rl.utils.pathing import write_launch_artifacts


@dataclass(frozen=True)
class ResumePlan:
    record: dict[str, Any]
    restores_optimizer: bool

    @property
    def step(self) -> int:
        return self.record["step"]

    def worker_resume(self, job_id: str) -> CortexWorkerResume:
        source_job_id = self.record["job_id"]
        return CortexWorkerResume(
            step=self.step,
            checkpoint_id=self.record["checkpoint_id"],
            source_job_id=None if source_job_id == job_id else source_job_id,
            restores_optimizer=self.restores_optimizer,
            probe=self.record.get("probe"),
        )


def plan_resume(config: CortexRLConfig) -> ResumePlan | None:
    """The checkpoint record ``cortex.resume`` selects, checked against this run's config."""
    resume = config.cortex.resume
    if resume is None:
        return None
    run_dir = _prime_rl.run_dir(config)
    records = read_records(run_dir)
    if not records:
        raise CheckpointRecordError(
            f"No Cortex checkpoint records in {run_dir / CHECKPOINTS_FILE}: resume a run (same output dir and "
            "run.name) that saved checkpoints (cortex.checkpoint.interval)."
        )
    record = select_record(records, resume.checkpoint)
    restores_optimizer = check_record(
        record,
        run_dir,
        shape=training_shape(config.cortex, config.trainer),
        max_steps=config.trainer.max_steps,
        allow_weights_only=resume.allow_weights_only,
        new_job=resume.job == "new",
        require_train_source=SAMPLE_LINE,
    )
    return ResumePlan(record, restores_optimizer)


def drop_steps_past(directory: Path, step: int) -> None:
    for old_step in get_all_ckpt_steps(directory):
        if old_step > step:
            shutil.rmtree(get_step_path(directory, old_step), ignore_errors=True)


def drop_state_past(run_dir: Path, step: int, output_dir: Path | None = None) -> tuple[list[int], list[int]]:
    """Drop what the interrupted run left past the resume point: its rollouts and broadcasts, the
    orchestrator checkpoints it ran ahead with, and the Cortex records the resumed run retrains.
    Returns the steps of the dropped orchestrator checkpoints and Cortex records.

    On the sample line the broadcast of the resume step goes too: the worker commits it anew once it
    has loaded the checkpoint. ``output_dir`` is the run's ``output_dir``, by default the run dir's parent."""
    if SAMPLE_LINE:
        clean_future_steps(output_dir or run_dir.parent, step, clean_current_broadcast=True)
        drop_steps_past(get_rollout_dir(run_dir), step)
        drop_steps_past(get_broadcast_dir(run_dir), step - 1)
    else:
        clean_future_steps(run_dir, step)
    orphaned = clean_orphaned_state(run_dir, step)
    superseded = supersede_records(run_dir, step)
    return orphaned, [record["step"] for record in superseded]


def read_job_record(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / CORTEX_JOB
    return json.loads(path.read_text()) if path.exists() else None


def previous_job(entry: dict[str, Any] | None) -> tuple[str | None, bool]:
    """A previous launch's job that may still run, and whether that launch owned it."""
    if entry is None or entry.get("cancelled"):
        return None, False
    return entry["job_id"], bool(entry.get("created"))


def teacher_entry(job_id: str, created: bool, sub_job_index: int | None) -> dict[str, Any]:
    """A teacher's entry in ``cortex_job.json``: its job, and under ``same_job`` its sub-job of the policy's."""
    if sub_job_index is None:
        return {"job_id": job_id, "created": created}
    return {"job_id": job_id, "sub_job": f"sampling:{sub_job_index}", "created": created}


def check_attached_layout(config: CortexRLConfig, previous: dict[str, Any] | None) -> None:
    """An attaching resume serves the teachers where the previous launch did: from the policy's job's
    sub-jobs under ``same_job``, from jobs of their own under ``separate``."""
    indices = teacher_sub_job_indices(config)
    entries = (previous or {}).get("teachers") or {}
    for teacher in config.cortex.teachers:
        entry = entries.get(teacher.name)
        if entry is None:
            continue
        expected = f"sampling:{indices[teacher.name]}" if teacher.name in indices else None
        if entry.get("sub_job") != expected:
            where = f"sub-job {entry['sub_job']} of the policy's job" if entry.get("sub_job") else "a job of its own"
            raise ValueError(
                f"cortex.resume.job = 'attach': the previous launch served teacher {teacher.name!r} from {where}, "
                f"which teacher_layout = {config.cortex.teacher_layout!r} with this teacher order does not; keep "
                "the previous launch's layout and teachers, or resume with job = 'new'."
            )


def configure_orchestrator(config: CortexRLConfig, plan: ResumePlan | None) -> None:
    """Checkpoint the orchestrator with the Cortex checkpoints, and resume it from the record's state."""
    orchestrator = config.orchestrator
    if config.cortex.checkpoint.interval is not None:
        # The startup broadcast of a resume follows the worker's Cortex load and weight sync.
        orchestrator.ckpt = OrchestratorCheckpointConfig(
            interval=config.cortex.checkpoint.interval, wait_for_weights_timeout=int(config.cortex.poll_timeout)
        )
    if plan is not None and SAMPLE_LINE:
        if orchestrator.ckpt is None:
            orchestrator.ckpt = OrchestratorCheckpointConfig(wait_for_weights_timeout=int(config.cortex.poll_timeout))
        orchestrator.ckpt.resume_step = plan.step
    elif plan is not None:
        orchestrator.resume = ResumeConfig(dir=snapshot_dir(config.run_dir, plan.step))
        if orchestrator.ckpt is None:
            orchestrator.ckpt = OrchestratorCheckpointConfig(wait_for_weights_timeout=int(config.cortex.poll_timeout))


def resolved(config: Any) -> dict[str, Any]:
    """A config as JSON its CLI parses back to the same config."""
    return config.model_dump(mode="json") if SAMPLE_LINE else dump_resolved_config(config)


def write_worker_config(
    config: CortexRLConfig, job_id: str, config_dir: Path, resume: CortexWorkerResume | None = None
) -> Path:
    tokenizer = getattr(config.orchestrator, "tokenizer", None)
    worker = CortexWorkerConfig(
        cortex=config.cortex,
        job_id=job_id,
        trainer=config.trainer,
        max_model_len=config.orchestrator.seq_len,
        renderer=config.orchestrator.renderer,
        chat_template=getattr(tokenizer, "chat_template", None),
        loss_components=config.loss_components,
        run_dir=_prime_rl.run_dir(config),
        router_replay_horizon=config.router_replay_horizon,
        recompute_kv_on_update=getattr(config.orchestrator, "recompute_kv_on_update", False),
        resume=resume,
    )
    path = config_dir / CORTEX_WORKER_CONFIG
    path.write_text(json.dumps(resolved(worker), indent=2))
    return path


def teacher_file(teacher: CortexTeacherConfig, suffix: str) -> str:
    return f"{teacher.name.replace('/', '--')}{suffix}"


def teacher_body_path(config_dir: Path, teacher: CortexTeacherConfig) -> Path:
    return config_dir / TEACHERS_DIR / teacher_file(teacher, "_job_body.json")


def write_teacher_config(
    config: CortexRLConfig, teacher: CortexTeacherConfig, job_id: str, config_dir: Path, sub_job_index: int = 0
) -> Path:
    proxy = CortexTeacherProxyConfig(
        cortex=config.cortex,
        teacher=teacher,
        job_id=job_id,
        sub_job_index=sub_job_index,
        max_model_len=config.teacher_max_seq_len(teacher),
        log_level=config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
    )
    path = config_dir / TEACHERS_DIR / teacher_file(teacher, ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(resolved(proxy), indent=2))
    return path


def wait_for_teachers(processes: Any, teachers: list[CortexTeacherConfig], timeout: float) -> None:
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


def wait_for_training(processes: Any, marker: Path, timeout: float) -> None:
    """Block until the worker marks the last step trained, which follows its final checkpoint."""
    deadline = time.monotonic() + timeout
    while not marker.exists():
        if processes.error_queue:
            raise processes.error_queue[0]
        if processes.stop_events["cortex"].is_set():
            raise RuntimeError("The Cortex worker exited before training the last step")
        if time.monotonic() > deadline:
            raise TimeoutError(f"The Cortex worker did not train the last step within {timeout:.0f}s")
        time.sleep(1.0)


def prepare_launch(config: CortexRLConfig, plan: ResumePlan | None, logger) -> tuple[Path, Path]:
    """Check and clean the run directory and write the run's configs. Returns the config and log dirs."""
    run_dir = _prime_rl.run_dir(config)
    if SAMPLE_LINE:
        clean = config.clean_output_dir and not os.environ.get("NEVER_CLEAN")
        validate_output_dir(config.output_dir, resuming=plan is not None, clean=clean)
        run_dir.mkdir(parents=True, exist_ok=True)
        if plan is None:
            if read_records(run_dir):
                raise FileExistsError(
                    f"{run_dir / CHECKPOINTS_FILE} holds the Cortex checkpoint records of a previous launch: resume "
                    "it (--cortex.resume.checkpoint latest), set clean_output_dir to start over, or use another "
                    "output_dir."
                )
            clean_future_steps(run_dir, -1)
        configure_orchestrator(config, plan)
        config_dir, log_dir = config.output_dir / "configs", get_log_dir(config.output_dir)
        config_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(config_dir / ORCHESTRATOR_CONFIG, "wb") as file:
            tomli_w.dump(to_toml_dict(config.orchestrator), file)
        return config_dir, log_dir

    clean = config.clean and not os.environ.get("NEVER_CLEAN")
    validate_run_dir(run_dir, output_dir=config.output_dir, resuming=plan is not None, clean=clean)
    run_dir.mkdir(parents=True, exist_ok=True)
    if plan is None:
        clean_future_steps(run_dir, -1)
    configure_orchestrator(config, plan)
    config_dir, log_dir = prepare_attempt_dirs(run_dir)
    write_launch_artifacts(config_dir, "cortex-rl")
    write_subconfigs(config, config_dir)
    return config_dir, log_dir


def config_message(config: CortexRLConfig, config_dir: Path, components: list[tuple[str, Path | str]]) -> str:
    if SAMPLE_LINE:
        components = [("Orchestrator", config_dir / ORCHESTRATOR_CONFIG), *components]
        return "\n".join(f"  {label + ':':<18}{path}" for label, path in components)
    return format_config_message(config_dir, "cortex-rl", [*rl_config_components(config, config_dir), *components])


def log_message(config: CortexRLConfig, log_dir: Path) -> str:
    if SAMPLE_LINE:
        message = f"  {'Orchestrator:':<18}tail -F {log_dir / 'orchestrator.log'}"
    else:
        message = format_log_message(
            log_dir=log_dir,
            trainer=False,
            orchestrator=True,
            inference=False,
            env_names={split: env_server_names(config, split) for split in ("train", "eval")},
        )
    message += f"\n  {'Cortex worker:':<18}tail -F {log_dir / 'cortex.log'}"
    if config.cortex.teachers:
        message += f"\n  {'Teacher proxies:':<18}tail -F {log_dir / TEACHERS_DIR}/*.log"
    return message


def sub_job_message(config: CortexRLConfig) -> str:
    rows = sub_job_table(config)
    lines = [f"  {job:<28}{sub_job:<13}{serves:<28}{gpus:>3} GPUs" for job, sub_job, serves, gpus in rows]
    total, count = sum(row[3] for row in rows), len({row[0] for row in rows})
    header = f"GPUs by sub-job ({count} jobs, {total} GPUs, teacher_layout = {config.cortex.teacher_layout}):"
    return "\n".join([header, *lines])


def shared_wandb_env(config: CortexRLConfig) -> dict[str, str]:
    """Shared W&B mode, as under ``rl``: the worker logs the trainer side of one run."""
    if SAMPLE_LINE:
        if config.wandb is None:
            return {}
        return {"WANDB_SHARED_MODE": "1", "WANDB_SHARED_RUN_ID": os.environ["PRL_RUN_ID"]}
    return {"WANDB_SHARED_MODE": "1", "WANDB_RUN_ID": os.environ["PRL_RUN_ID"]}


def cortex_rl(config: CortexRLConfig) -> None:
    logger = setup_logger(
        config.log.level or os.environ.get("PRIME_LOG_LEVEL", "info"),
        json_logging=config.log.json_logging,
    )
    run_dir = _prime_rl.run_dir(config)
    plan = plan_resume(config)
    previous = read_job_record(run_dir) if plan is not None else None
    if previous is not None and previous.get("run_id"):
        # The same W&B run: the worker and the orchestrator log under $PRL_RUN_ID.
        os.environ.setdefault("PRL_RUN_ID", previous["run_id"])
    os.environ.setdefault("PRL_RUN_ID", uuid.uuid4().hex)
    if not SAMPLE_LINE:
        assert config.run.name is not None  # resolved at construction
        os.environ["PRL_RUN_NAME"] = config.run.name

    if plan is not None:
        record = plan.record
        logger.info(
            f"Resuming from the {record['checkpoint_type']} Cortex checkpoint {record['checkpoint_id']} of step "
            f"{plan.step} (job {record['job_id']})"
        )
        if not plan.restores_optimizer:
            logger.warning(
                f"Resuming step {plan.step} without the optimizer state: AdamW restarts from zero moments, so the "
                "run departs from its trajectory."
                + (
                    " Cortex documents starting training only from resumable checkpoints; loading a weights-only "
                    "one into the training sub-job is unverified."
                    if record["checkpoint_type"] != "resumable"
                    else ""
                )
            )
    config_dir, log_dir = prepare_launch(config, plan, logger)

    # Jobs a previous launch of this run created and an attaching resume takes over, cancelling them on exit.
    inherited: list[str] = []
    attach = plan is not None and config.cortex.resume.job == "attach"
    policy_job = config.cortex.job_id
    if attach and policy_job is None:
        policy_job, owned = previous_job(previous)
        if policy_job is None:
            raise ValueError(
                "cortex.resume.job = 'attach' found no job of a previous launch left running in "
                f"{run_dir / CORTEX_JOB}: set cortex.job_id, or resume with job = 'new'."
            )
        if owned:
            inherited.append(policy_job)
    # Teachers are frozen: a resume re-creates them, or attaches to them as the policy job. Under same_job
    # they are sub-jobs of the policy's job, and come with it.
    indices = teacher_sub_job_indices(config)
    separate = [teacher for teacher in config.cortex.teachers if teacher.name not in indices]
    # An explicit cortex.job_id, not the previous launch, names the job same_job teachers come with.
    if attach and not (indices and config.cortex.job_id is not None):
        check_attached_layout(config, previous)
    teacher_job_ids: dict[str, str | None] = {}
    for teacher in separate:
        teacher_job = teacher.job_id
        if teacher_job is None and attach:
            teacher_job, owned = previous_job(((previous or {}).get("teachers") or {}).get(teacher.name))
            if owned:
                inherited.append(teacher_job)
        teacher_job_ids[teacher.name] = teacher_job
    if plan is not None and not attach and previous is not None:
        left = list(
            dict.fromkeys(
                entry["job_id"]
                for entry in [previous, *(previous.get("teachers") or {}).values()]
                if entry.get("created") and not entry.get("cancelled")
            )
        )
        if left:
            logger.warning(f"The previous launch did not cancel its Cortex jobs {left}, which may still hold GPUs")

    proof_dir = config.cortex.proof_dir
    if proof_dir is not None:
        check_fresh(proof_dir)
    body = job_body(config, load_optimizer_states=plan is None or plan.restores_optimizer)
    (config_dir / CORTEX_JOB_BODY).write_text(json.dumps(body, indent=2))
    label = "Cortex job (with teachers)" if indices else "Cortex job"
    components: list[tuple[str, Path | str]] = [(label, config_dir / CORTEX_JOB_BODY)]
    teacher_bodies = {}
    for teacher in separate:
        if teacher_job_ids[teacher.name] is None:
            teacher_bodies[teacher.name] = teacher_job_body(config, teacher)
            path = teacher_body_path(config_dir, teacher)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(teacher_bodies[teacher.name], indent=2))
    if teacher_bodies:
        components.append(("Teacher jobs", config_dir / TEACHERS_DIR / "*_job_body.json"))
    logger.info(f"Configs:\n{config_message(config, config_dir, components)}")
    logger.info(sub_job_message(config))
    if config.dry_run:
        logger.success("Dry run complete. To start the run, remove --dry-run from your command.")
        return
    if proof_dir is not None:
        ProofRecorder(proof_dir).write_json(RUN_FILE, run_record(config))
        logger.info(f"Recording the run's generations, teacher scores and training rows in {proof_dir}")

    if SAMPLE_LINE and (attempt_dir := keep_previous_logs(log_dir)) is not None:
        logger.info(f"Moved the previous launch's logs to {attempt_dir}")
    if plan is not None:
        orphaned, superseded = drop_state_past(run_dir, plan.step, config.output_dir)
        if orphaned or superseded:
            logger.info(
                f"Dropped the orchestrator checkpoints of steps {orphaned} and the Cortex checkpoint records of steps "
                f"{superseded} past step {plan.step}"
            )
        if SAMPLE_LINE:
            restored = restore_orchestrator_state(run_dir, plan.record, ORCHESTRATOR_DONE_MARKER)
            logger.info(f"Restored the orchestrator state of step {plan.step} to {restored}")
    elif SAMPLE_LINE:
        # No record references them (a fresh launch refuses a run dir with records), and the worker must
        # not copy one in place of this run's state of the step.
        clean_orphaned_state(run_dir, 0)
    removed = clean_orphaned_snapshots(run_dir)
    if removed:
        logger.info(f"Removed orchestrator state copies no Cortex checkpoint record references: {removed}")

    # Config and tokenizer only: the weights live on Cortex.
    snapshot_download(
        repo_id=config.trainer.model.name,
        repo_type="model",
        allow_patterns=["*.json", "*.txt", "tokenizer*", "*.jinja"],
    )

    # A plain SIGTERM would skip the cleanup below and leave the job holding its GPUs.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(1))
    jobs = CortexJobs(config.cortex.connection, config.cortex.request_timeout)
    created_jobs: list[str] = list(inherited)
    record: dict[str, Any] = {}

    def create_or_attach(label: str, body: dict | None, job_id: str | None) -> str:
        if job_id is None:
            job_id = jobs.create(body)
            created_jobs.append(job_id)
            logger.info(f"Created Cortex job {job_id} ({label})")
        else:
            owned = " (created by this run's previous launch)" if job_id in created_jobs else ""
            logger.info(f"Attached to Cortex job {job_id} ({label}){owned}")
        return job_id

    try:
        # Create every job before waiting on any, so they are placed in parallel.
        job_id = create_or_attach("policy", body, policy_job)
        teacher_jobs = {
            teacher.name: (
                job_id
                if teacher.name in indices
                else create_or_attach(
                    f"teacher {teacher.name}", teacher_bodies.get(teacher.name), teacher_job_ids[teacher.name]
                )
            )
            for teacher in config.cortex.teachers
        }
        record = {
            "job_id": job_id,
            "created": job_id in created_jobs,
            "teachers": {
                name: teacher_entry(teacher_job, teacher_job in created_jobs, indices.get(name))
                for name, teacher_job in teacher_jobs.items()
            },
            "run_id": os.environ["PRL_RUN_ID"],
            "resumed_from": (
                None if plan is None else {"step": plan.step, "checkpoint_id": plan.record["checkpoint_id"]}
            ),
        }
        (run_dir / CORTEX_JOB).write_text(json.dumps(record, indent=2))
        with open(run_dir / CORTEX_JOBS, "a") as file:
            file.write(json.dumps({**record, "launched_at": time.time()}) + "\n")
        for each_job in dict.fromkeys([job_id, *teacher_jobs.values()]):
            jobs.wait_running(each_job, config.cortex.job_ready_timeout)
        worker_resume = plan.worker_resume(job_id) if plan is not None else None
        worker_config = write_worker_config(config, job_id, config_dir, worker_resume)
        teacher_configs = {
            teacher.name: write_teacher_config(
                config, teacher, teacher_jobs[teacher.name], config_dir, indices.get(teacher.name, 0)
            )
            for teacher in config.cortex.teachers
        }
        logger.info(log_message(config, log_dir))
        dashboard_url = ensure_dashboard(config.output_dir, logger) if not SAMPLE_LINE and config.dashboard else None

        wandb_shared_env = shared_wandb_env(config)
        with ProcessGroup() as processes:
            for split, source in [] if SAMPLE_LINE else env_servers(config):
                name = source.resolved_name
                logger.info(f"Starting {name} server")
                processes.start(
                    f"{split} env server {name}",
                    ["env-server", "@", (config_dir / ENVS_DIR / split / f"{name}.json").as_posix()],
                    env={**os.environ, **DEFAULT_COMMON_ENV_VARS, **config.env_vars, **config.orchestrator.env_vars},
                    log_path=log_dir / ENVS_DIR / split / f"{name}.log",
                )

            logger.info(f"Starting the Cortex worker at {config.cortex.base_url}")
            (run_dir / TRAINING_FINISHED).unlink(missing_ok=True)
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
                [*orchestrator_command(), "@", (config_dir / ORCHESTRATOR_CONFIG).as_posix()],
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
            if dashboard_url is not None:
                log_dashboard_url(logger, dashboard_url)
            # The worker serves the policy until the orchestrator is done; its failure still ends the run.
            processes.wait("orchestrator")
            # The orchestrator exits once it ships the last batch, which the worker may still be training.
            wait_for_training(processes, run_dir / TRAINING_FINISHED, config.cortex.poll_timeout)
            logger.success("Training finished!")
    finally:
        if not config.cortex.keep_job:
            entries = [record, *record.get("teachers", {}).values()] if record else []
            for each_job in dict.fromkeys(created_jobs):
                logger.info(f"Cancelling Cortex job {each_job}")
                try:
                    jobs.cancel(each_job)
                except Exception as error:
                    # Keep cancelling the others: each holds GPUs until cancelled.
                    logger.error(f"Could not cancel Cortex job {each_job}, which may still hold GPUs: {error!r}")
                    continue
                for entry in entries:
                    if entry["job_id"] == each_job:
                        entry["cancelled"] = True
            if record:
                # A later attaching resume must not pick a cancelled job.
                (run_dir / CORTEX_JOB).write_text(json.dumps(record, indent=2))
        jobs.close()


def orchestrator_command() -> list[str]:
    return [sys.executable, "-m", "prime_rl.orchestrator.orchestrator"] if SAMPLE_LINE else ["orchestrator"]


def main():
    set_proc_title("Launcher")
    cortex_rl(cli(CortexRLConfig))


if __name__ == "__main__":
    main()
