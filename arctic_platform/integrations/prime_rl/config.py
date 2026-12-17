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

import math
import os
from pathlib import Path
from typing import Any
from typing import Literal

from prime_rl.configs.algorithm import OPDAlgoConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.trainer import AdamWConfig
from prime_rl.configs.trainer import ConstantSchedulerConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.config import BaseConfig
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator
from renderers import RendererConfig

from . import _prime_rl
from ._prime_rl import CISPOLossConfig
from ._prime_rl import CustomLossConfig
from ._prime_rl import IPOLossConfig
from .checkpoint import CHECKPOINT_ID

DEFAULT_REF_KL_ADV_CLIP = 5.0  # MOPD's A_max (arXiv:2606.30406)
# Default router-replay cache sizes, per worker.
ROUTER_REPLAY_TRAINING_CACHE_BYTES = 5 * 1024**3
ROUTER_REPLAY_SAMPLING_CACHE_BYTES = 20 * 1024**3
# Model settings whose native meaning Cortex training cannot reproduce.
FROZEN_MODEL_PARTS = ("freeze_moe_router", "freeze_attention")
# Training-engine options that only newer Cortex builds accept; a run opts in with cortex.engine_options.
FREEZE_ROUTER_OPTION = "moe.freeze_router"
PROB_FALL_MASK_OPTION = "prob_fall_mask_max"
EngineOption = Literal["moe.freeze_router", "prob_fall_mask_max"]


class CortexConnectionConfig(BaseConfig):
    """SnowAPI coordinates of the Cortex training endpoint. The PAT never enters a
    config: it is read from the environment variable named by ``pat_env_var``."""

    host: str | None = Field(default_factory=lambda: os.environ.get("ARCTIC_CORTEX_HOST"))
    """Snowflake account host. Defaults to ``$ARCTIC_CORTEX_HOST``."""

    database: str | None = Field(default_factory=lambda: os.environ.get("ARCTIC_CORTEX_DATABASE"))
    """Database holding the endpoint. Defaults to ``$ARCTIC_CORTEX_DATABASE``."""

    schema_name: str | None = Field(default_factory=lambda: os.environ.get("ARCTIC_CORTEX_SCHEMA"))
    """Schema holding the endpoint. Defaults to ``$ARCTIC_CORTEX_SCHEMA``."""

    endpoint: str = Field(default_factory=lambda: os.environ.get("ARCTIC_CORTEX_ENDPOINT", "cortex-training"))
    """SnowAPI endpoint name. Defaults to ``$ARCTIC_CORTEX_ENDPOINT``, else ``cortex-training``."""

    pat_env_var: str = "ARCTIC_CORTEX_PAT"
    """Environment variable holding the programmatic access token."""

    max_retries: int = Field(90, ge=0)
    """Retries of one Cortex HTTP call on connection errors and 429/5xx, backing off to 10 s apart.
    90 rides out a control-plane outage of about 15 minutes; any request still failing ends the run."""

    @model_validator(mode="after")
    def validate_complete(self):
        missing = [name for name in ("host", "database", "schema_name") if getattr(self, name) is None]
        if missing:
            raise ValueError(
                f"Cortex connection is missing {missing}: set them under [cortex.connection] or export "
                "ARCTIC_CORTEX_HOST / ARCTIC_CORTEX_DATABASE / ARCTIC_CORTEX_SCHEMA."
            )
        return self


LossComponent = Literal["rl", "ref_kl"]
TeacherLayout = Literal["separate", "same_job"]


class CortexRefKLConfig(BaseConfig):
    """How the ``ref_kl`` loss component (the ``opd`` algorithm) maps onto the teacher term of
    Cortex's ``grpo`` loss. See ``loss.py`` for the mapping and how it differs from prime-rl's."""

    adv_clip: float | None = Field(None, gt=0, allow_inf_nan=False)
    """Two-sided clip on the per-token advantage ``log pi_teacher - log pi`` (``teacher_clip`` and
    ``teacher_clip_negative``). Defaults to ``trainer.ref_kl.adv_clip`` where prime-rl has it, else 5,
    MOPD's ``A_max`` (arXiv:2606.30406): Cortex requires a finite clip, and the pinned prime-rl ref_kl
    loss has none."""

    trust_region: bool | None = None
    """Approximate prime-rl's ref_kl trust region and MOPD's drift regularizer with Cortex's CISPO ratio
    controls: ``prob_diff_mask_max_neg = 0.2`` and ``log_ratio_sq_coef = 1e-3``. Defaults to on where
    prime-rl's ref_kl loss has both (``trainer.ref_kl``), else off."""


class CortexRouterReplayConfig(BaseConfig):
    """Router replay (``trainer.enable_router_replay``): the training forward routes every token
    through the experts the sampler chose for it. See ``replay.py`` for the protocol."""

    mode: Literal["strict", "best_effort"] = "strict"
    """``strict`` fails a step whose rows lack captured routing; ``best_effort`` routes those rows with
    the trainer's own gate (Cortex reports the split in its ``router_replay/rows_*`` metrics)."""

    training_cache_bytes: int = Field(ROUTER_REPLAY_TRAINING_CACHE_BYTES, ge=1)
    """Per-worker routing cache of the training sub-job."""

    sampling_cache_bytes: int = Field(ROUTER_REPLAY_SAMPLING_CACHE_BYTES, ge=1)
    """Per-worker routing cache of the sampling sub-job. It holds the routing of every generation
    until its row trains or is discarded: size it for the in-flight rollouts plus the ones waiting
    to train, at full length."""


class CortexTrainingConfig(BaseConfig):
    num_gpus: int = Field(8, ge=1)
    """GPUs of the training sub-job."""

    sp_size: int = Field(1, ge=1)
    """Ulysses sequence-parallel degree of the training sub-job (the Cortex counterpart of the trainer's cp)."""

    model_provider: str | None = "arctic"
    """Cortex training model provider. ``arctic`` runs the MoE provider (expert parallelism, grouped
    MoE matmul, DeepEP, chunked LM head); ``prime_rl`` is its deprecated name, which Cortex reads as
    ``arctic``. Anything else — ``None`` for the plain default provider, or e.g. ``liger`` — runs a dense
    model through the default provider, with no MoE/ep/sp block."""

    zero_stage: Literal[1, 2] = 1
    """DeepSpeed ZeRO stage of the training sub-job. Stage 2 also shards the gradients (the Cortex
    catalog's MoE training shapes use it); Cortex rejects stage 3."""

    max_tokens_per_mb: int | None = Field(None, ge=1)
    """Token budget of one packed training micro batch. Defaults to ``seq_len``."""

    prime_rl: dict[str, Any] = {}
    """Overrides merged over the training sub-job's ``prime_rl`` model-provider block."""

    extra: dict[str, Any] = {}
    """Extra keys merged into the training sub-job's ``training_config``."""

    ref_kl: CortexRefKLConfig = CortexRefKLConfig()
    """The ref_kl (on-policy distillation) loss mapping. Read only when a train env runs ``opd``."""

    @field_validator("model_provider")
    @classmethod
    def validate_model_provider(cls, model_provider: str | None) -> str | None:
        return "arctic" if model_provider == "prime_rl" else model_provider

    @property
    def moe(self) -> bool:
        """Whether the training sub-job runs the MoE (``arctic``) provider."""
        return self.model_provider == "arctic"

    @model_validator(mode="after")
    def validate_sp_size(self):
        if self.num_gpus % self.sp_size != 0:
            raise ValueError(f"sp_size ({self.sp_size}) must divide num_gpus ({self.num_gpus}).")
        return self


class CortexSamplingConfig(BaseConfig):
    num_gpus: int = Field(8, ge=1)
    """GPUs of the sampling sub-job."""

    gpu_memory_utilization: float = Field(0.85, gt=0, le=1)
    """vLLM GPU memory fraction of the sampling sub-job."""

    vllm_config: dict[str, Any] = {}
    """vLLM engine settings of the sampling sub-job (e.g. ``tensor_parallel_size``)."""


class CortexTeacherConfig(BaseConfig):
    """A frozen teacher served from a Cortex sampling sub-job (its own job's, or one of the policy's job
    under ``cortex.teacher_layout = "same_job"``), behind a local proxy that answers the prefill-scoring
    requests of prime-rl's ``opd`` algorithm. Point an env's ``algo.teacher`` at it with ``name`` and
    ``base_url``."""

    name: str
    """Served model name: the ``algo.teacher.name`` of the envs this teacher scores."""

    port: int
    """Port the teacher proxy serves on."""

    host: str = "localhost"
    """Host the teacher proxy serves on."""

    job_id: str | None = None
    """Attach to this running Cortex sampling job instead of creating one. An attached job is never cancelled.
    Only under the ``separate`` teacher layout."""

    model: str | None = None
    """Cortex catalog model of the created sampling job (e.g. ``Qwen/Qwen3.8-27B``). It must share the
    policy's tokenizer: the teacher scores the policy's token ids."""

    external_stage_path: str | None = None
    """Start the created job from these weights (``source_checkpoint_info.external_stage_path``, a fully
    qualified ``@DB.SCHEMA.STAGE/path`` of a safetensors model of ``model``'s architecture)."""

    checkpoint_id: str | None = None
    """Start the created job from this Cortex checkpoint (``cp_<uuid>``) of the training job
    ``source_job_id``, e.g. a fine-tune of ``model`` into a domain specialist. Cortex starts a sampling
    job only from a ``weights-only`` checkpoint. Excludes ``external_stage_path``."""

    source_job_id: str | None = None
    """Cortex job whose checkpoint store holds ``checkpoint_id``. It may have been cancelled since."""

    num_gpus: int = Field(8, ge=1)
    """GPUs of the created sampling job."""

    gpu_memory_utilization: float = Field(0.85, gt=0, le=1)
    """vLLM GPU memory fraction of the created sampling job."""

    vllm_config: dict[str, Any] = {}
    """vLLM engine settings of the created sampling job (e.g. ``tensor_parallel_size``)."""

    max_seq_len: int | None = Field(None, ge=2)
    """Context of the created sampling job. Defaults to the orchestrator's ``seq_len`` + 1: Cortex scores
    a prompt only when it is shorter than the window, and a scored sample can be ``seq_len`` long."""

    max_concurrency: int = Field(64, ge=1)
    """Prefill-scoring requests the proxy keeps in flight on the sampling job."""

    @model_validator(mode="after")
    def validate_job(self):
        if (self.job_id is None) == (self.model is None):
            raise ValueError(f"Teacher {self.name!r}: set exactly one of job_id (attach) and model (create).")
        if self.external_stage_path is not None:
            if self.model is None:
                raise ValueError(f"Teacher {self.name!r}: external_stage_path needs model (the created job's model).")
            if not self.external_stage_path.startswith("@"):
                raise ValueError(
                    f"Teacher {self.name!r}: external_stage_path must be a fully qualified stage path starting "
                    f"with '@', got {self.external_stage_path!r}."
                )
        if (self.checkpoint_id is None) != (self.source_job_id is None):
            raise ValueError(f"Teacher {self.name!r}: set checkpoint_id and source_job_id together.")
        if self.checkpoint_id is not None:
            if self.model is None:
                raise ValueError(f"Teacher {self.name!r}: checkpoint_id needs model (the created job's model).")
            if self.external_stage_path is not None:
                raise ValueError(f"Teacher {self.name!r}: set at most one of checkpoint_id and external_stage_path.")
            if CHECKPOINT_ID.fullmatch(self.checkpoint_id) is None:
                raise ValueError(
                    f"Teacher {self.name!r}: checkpoint_id must be a cp_<uuid> Cortex checkpoint id, "
                    f"got {self.checkpoint_id!r}."
                )
        return self

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


class CortexCheckpointConfig(BaseConfig):
    interval: int | None = Field(None, ge=1)
    """Save a checkpoint of the training sub-job, with the orchestrator's state, every this many
    steps and after the last step. None saves none."""

    checkpoint_type: Literal["weights-only", "resumable"] = "resumable"
    """``resumable`` saves the weights with the optimizer and training state, which a run resumes
    from. ``weights-only`` saves Hugging Face model files that a Cortex sampling job can start from;
    a run resumes from one only with ``cortex.resume.allow_weights_only``."""

    keep_last: int | None = Field(None, ge=1)
    """Keep the Cortex checkpoints of the latest this many resumable records, and delete older ones from
    their job's checkpoint store once a newer record is committed. None deletes nothing. A resumable
    checkpoint holds the optimizer state, several times the size of the weights."""

    keep_interval: int | None = Field(None, ge=1)
    """With ``keep_last``, never delete the checkpoints of steps that are multiples of this."""

    probe_tolerance: float | None = Field(0.02, gt=0)
    """Each record keeps the sampler's log-probs of a fixed token sequence under the saved policy (a
    probe). A resume repeats the probe after loading the checkpoint and syncing it to the sampler, and
    fails when the mean absolute log-prob difference exceeds this. None skips the comparison."""

    @model_validator(mode="after")
    def validate_keep(self):
        if self.keep_interval is not None and self.keep_last is None:
            raise ValueError("cortex.checkpoint.keep_interval needs keep_last: without it nothing is deleted.")
        return self


class CortexResumeConfig(BaseConfig):
    """Resume the run (same ``run.name``) from a checkpoint in its ``cortex_checkpoints.jsonl``."""

    checkpoint: int | str = "latest"
    """``latest``, the step of a checkpoint, or its Cortex checkpoint id (``cp_<uuid>``)."""

    job: Literal["new", "attach"] = "new"
    """``new`` creates a Cortex job and loads the checkpoint from the job that saved it (``source_job_id``).
    ``attach`` loads it into ``cortex.job_id``, else into the previous launch's job, which must still run."""

    allow_weights_only: bool = False
    """Resume without the optimizer state: from a ``weights-only`` checkpoint, or from a ``resumable`` one
    into a training sub-job of another GPU count (a ``new`` job). AdamW restarts from zero moments, so the
    run departs from the trajectory it would have taken."""

    @field_validator("checkpoint")
    @classmethod
    def validate_checkpoint(cls, checkpoint: int | str) -> int | str:
        if isinstance(checkpoint, str) and checkpoint.isdigit():
            checkpoint = int(checkpoint)
        if isinstance(checkpoint, int):
            if checkpoint < 1:
                raise ValueError(f"cortex.resume.checkpoint step must be >= 1, got {checkpoint}.")
            return checkpoint
        if checkpoint != "latest" and CHECKPOINT_ID.fullmatch(checkpoint) is None:
            raise ValueError(
                f"cortex.resume.checkpoint must be 'latest', a step, or a cp_<uuid> checkpoint id, got {checkpoint!r}."
            )
        return checkpoint


class CortexWorkerResume(BaseConfig):
    """The checkpoint the worker loads before it serves, resolved by the launcher."""

    step: int = Field(ge=1)
    """Step of the checkpoint: the worker offers policy v{step} and trains from step + 1."""

    checkpoint_id: str

    source_job_id: str | None = None
    """Job whose checkpoint store holds the checkpoint, when it is not the worker's job."""

    restores_optimizer: bool = True
    """Whether the load restores the optimizer and step counter: the first step must then report step + 1."""

    probe: dict[str, Any] | None = None
    """The record's log-prob probe (``token_ids``, ``logprobs``), repeated after the load."""


class CortexConfig(BaseConfig):
    connection: CortexConnectionConfig = Field(default_factory=CortexConnectionConfig)

    training: CortexTrainingConfig = CortexTrainingConfig()

    sampling: CortexSamplingConfig = CortexSamplingConfig()

    teachers: list[CortexTeacherConfig] = []
    """Frozen teachers of the ``opd`` envs, one Cortex sampling sub-job and one local proxy each."""

    teacher_layout: TeacherLayout = "separate"
    """Where the teachers' sampling sub-jobs run. ``separate``: each in a sampling-only job of its own.
    ``same_job``: in the policy's job, after its sampler (``sampling:0``), in ``teachers`` order
    (``sampling:1``, ``sampling:2``, ...), each with its own GPUs, context and vLLM settings. The
    launcher then creates, waits for and cancels one job, whose GPUs Cortex places together; a teacher
    cannot attach to a job of its own (``job_id``), and ``job_id`` / an attaching resume must name a
    policy job created with this layout and these teachers. Every sub-job of a job runs on its
    ``hardware``. Weight syncs update ``sampling:0`` only."""

    checkpoint: CortexCheckpointConfig = CortexCheckpointConfig()
    """Periodic checkpoints of the training sub-job, kept in the Cortex job's checkpoint store."""

    router_replay: CortexRouterReplayConfig = CortexRouterReplayConfig()
    """The router-replay caches and mode. Read only with ``trainer.enable_router_replay``."""

    resume: CortexResumeConfig | None = None
    """Resume the run from one of its checkpoints. None starts from scratch."""

    job_id: str | None = None
    """Attach to this running Cortex job instead of creating one. An attached job is never cancelled."""

    keep_job: bool = False
    """Leave the created Cortex jobs (the policy's and the teachers') running when the launcher exits."""

    image_tag: str | None = None
    """Pin the job's zones to this Cortex backend build (the create body's ``debug.job.image_tag``).
    None runs the endpoint's default build."""

    hardware: str | None = None
    """GPU type of every job the launcher creates, the policy's and each teacher's (the create body's
    ``hardware``, e.g. ``"B300"``), and so of every sub-job in them. None uses the endpoint's default."""

    mamba_cache_dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    """Recurrent-state cache dtype of the policy's sampling sub-job and of every created teacher job, for
    hybrid models (e.g. the Gated DeltaNet layers of Qwen3.5/3.6): prime-rl's ``inference.mamba_cache_dtype``,
    sent as vLLM's ``mamba_cache_dtype`` engine argument (``vllm_config.extra_engine_kwargs``). ``auto``
    sends nothing, so the state follows the model dtype; ``float32`` keeps it in fp32 between decode steps,
    as the trainer's chunked kernel does within a sequence."""

    engine_options: list[EngineOption] = []
    """Training-engine options the Cortex build accepts, which older builds reject. ``moe.freeze_router``
    reproduces ``trainer.model.freeze_moe_router`` (the training sub-job's ``model_options.moe.freeze_router``);
    ``prob_fall_mask_max`` maps the ref_kl trust region exactly (``prob_fall_mask_max``, see ``loss.py``).
    Without them, ``freeze_moe_router`` is rejected and the trust region is approximated."""

    job_ready_timeout: float = Field(3600.0, gt=0)
    """Seconds to wait for the Cortex job to reach RUNNING."""

    idle_timeout_seconds: int | None = None
    """Seconds a created Cortex job may see no request before Cortex reclaims it (0 never reclaims it, else
    300-604800). Nothing sends requests until every job is running, so a job placed early sits idle while the
    others queue. None uses ``job_ready_timeout`` plus 30 minutes; ``keepalive`` covers the run after that."""

    @field_validator("idle_timeout_seconds")
    @classmethod
    def _idle_timeout_range(cls, value: int | None) -> int | None:
        if value is not None and value != 0 and not 300 <= value <= 604_800:
            raise ValueError("idle_timeout_seconds must be 0 or between 300 and 604800")
        return value

    def job_idle_timeout(self) -> int:
        if self.idle_timeout_seconds is not None:
            return self.idle_timeout_seconds
        return min(604_800, math.ceil(self.job_ready_timeout) + 1800)

    request_timeout: float = Field(600.0, gt=0)
    """Seconds one SnowAPI HTTP call may take."""

    poll_timeout: float = Field(14400.0, gt=0)
    """Seconds one Cortex request (generate, forward-backward, step, weight sync) may take to complete."""

    keepalive: float | None = Field(600.0, gt=0)
    """Send a one-token generation after this many seconds without a Cortex request. Cortex reaps a job
    that sees no request on any of its sub-jobs for its idle timeout. None disables it."""

    host: str = "localhost"
    """Host the Cortex worker serves the policy inference API on."""

    port: int = 8000
    """Port the Cortex worker serves the policy inference API on."""

    proof_dir: Path | None = None
    """Record every generation, teacher score and training row of the run in this new directory, for
    offline checks of the training data (see ``proof.py``). It writes every token: for test runs.
    None records nothing."""

    @field_validator("proof_dir")
    @classmethod
    def validate_proof_dir(cls, proof_dir: Path | None) -> Path | None:
        return None if proof_dir is None else proof_dir.expanduser().absolute()

    @model_validator(mode="after")
    def validate_teacher_layout(self):
        attached = [teacher.name for teacher in self.teachers if teacher.job_id is not None]
        if self.teacher_layout == "same_job" and attached:
            raise ValueError(
                "cortex.teacher_layout = 'same_job' serves every teacher from the policy's job, so teachers "
                f"{attached} cannot attach to a job of their own (job_id): give them a model, or use "
                "teacher_layout = 'separate'."
            )
        return self

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


TRAINING_FINISHED = "cortex_training.finished"
"""Marker the Cortex worker writes to the run directory once it has trained (and checkpointed) the last step."""


class CortexWorkerConfig(BaseConfig):
    """The Cortex worker stands in for the trainer and the inference server: it trains on the
    orchestrator's batches through the Cortex training sub-job and serves the policy from the
    sampling sub-job."""

    cortex: CortexConfig

    job_id: str
    """Cortex job the worker attaches to."""

    trainer: TrainerConfig

    max_model_len: int
    """Context length of the sampling sub-job (the orchestrator's ``seq_len``)."""

    renderer: RendererConfig
    """Renderer for the chat-completions route (evals), matching the orchestrator's."""

    chat_template: str | None = None
    """The orchestrator's ``tokenizer.chat_template`` (a template, or the path of one), which the
    renderer of the chat-completions route renders with, as the orchestrator's does."""

    loss_components: list[LossComponent] = ["rl"]
    """Loss components the train envs' algorithms route tokens to."""

    run_dir: Path | None = None
    """The orchestrator's output directory, where the batches and broadcasts live. Defaults to the
    trainer's output directory."""

    router_replay_horizon: int = Field(8, ge=1)
    """With router replay, discard the routing of a generation no row has trained this many steps
    after it was sampled: the orchestrator has dropped its rollout as too off-policy, or never
    trains it (evals, filtered or failed rollouts)."""

    recompute_kv_on_update: bool = False
    """The orchestrator's ``recompute_kv_on_update``: fail on a weight sync that keeps the sampler's prefix cache."""

    resume: CortexWorkerResume | None = None
    """Load this checkpoint and sync it to the sampler before serving. None serves the job's initial policy."""


class CortexTeacherProxyConfig(BaseConfig):
    """One teacher proxy: prime-rl's prefill-scoring route in front of a Cortex sampling job."""

    cortex: CortexConfig

    teacher: CortexTeacherConfig

    job_id: str
    """Cortex job the proxy attaches to."""

    sub_job_index: int = Field(0, ge=0)
    """The job's sampling sub-job serving the teacher: 0 for a job of its own, the teacher's place in
    ``cortex.teachers`` (from 1) under the ``same_job`` layout."""

    max_model_len: int
    """Context of the sampling job: a scored sequence must be shorter."""

    log_level: str = "info"


class CortexRLConfig(RLConfig):
    cortex: CortexConfig = Field(default_factory=CortexConfig)

    @model_validator(mode="before")
    @classmethod
    def default_to_the_filesystem_transport(cls, data: Any) -> Any:
        """prime-rl versions with ``prime_rl.transport`` default to zmq rollouts; the worker reads them
        from the filesystem, so a config that picks no transport gets that one."""
        if not _prime_rl.SAMPLE_LINE or not isinstance(data, dict) or data.get("rollout_transport") is not None:
            return data
        if any("rollout_transport" in (data.get(part) or {}) for part in ("trainer", "orchestrator")):
            return data
        return {**data, "rollout_transport": {"type": "filesystem"}}

    @model_validator(mode="after")
    def validate_cortex(self):
        if self.inference is not None:
            raise ValueError("Cortex serves the policy: remove the [inference] block.")
        if self.deployment.type != "single_node" or self.slurm is not None:
            raise ValueError("Cortex runs launch locally: use the single_node deployment without [slurm].")
        if getattr(self, "remote", None) is not None:
            raise ValueError("Cortex runs launch locally: remove the [remote] block.")
        if self.orchestrator.num_train_workers != 1:
            raise ValueError("Cortex trains from one batch stream: orchestrator.num_train_workers must be 1.")
        if self.trainer.weight_broadcast.type != "filesystem":
            raise ValueError("Cortex runs hand weights over through the filesystem broadcast handshake.")
        if _prime_rl.SAMPLE_LINE and self.trainer.rollout_transport.type != "filesystem":
            raise ValueError(
                "The Cortex worker receives rollouts through the filesystem transport: drop rollout_transport "
                'or set its type to "filesystem".'
            )
        if self.ckpt is not None or getattr(self, "resume", None) is not None:
            raise ValueError(
                "Cortex runs checkpoint with [cortex.checkpoint] and resume with [cortex.resume], which also "
                "checkpoint and resume the orchestrator: remove [ckpt] and [resume]."
            )
        resume = self.cortex.resume
        if resume is not None and _prime_rl.SAMPLE_LINE:
            if _prime_rl.ORCHESTRATOR_DONE_MARKER is None:
                raise ValueError(
                    "cortex.resume needs a prime-rl version whose orchestrator marks a complete step checkpoint "
                    "(prime_rl.orchestrator.ckpt.DONE_MARKER): this one writes its two state files without it, so "
                    "the copy a resume loads may pair a torn or newer train source with the step."
                )
            if self.clean_output_dir:
                raise ValueError("cortex.resume keeps the run's checkpoints: unset clean_output_dir.")
        if resume is not None and resume.job == "new" and self.cortex.job_id is not None:
            raise ValueError("cortex.resume.job = 'new' creates the Cortex job: unset cortex.job_id, or attach.")
        if getattr(self.orchestrator, "kv_admission", None) is not None:
            raise ValueError(
                "orchestrator.kv_admission polls the inference server's KV-cache metrics, which the Cortex worker "
                "does not serve: remove it."
            )
        model = self.trainer.model
        if model.lora is not None:
            raise ValueError("LoRA is not supported on Cortex.")
        if model.vlm is not None:
            raise ValueError("Multimodal training is not supported on Cortex.")
        if model.cp != 1:
            raise ValueError("Use cortex.training.sp_size for sequence parallelism; trainer.model.cp must be 1.")
        # The router freeze is a no-op on a dense model, which the default provider trains.
        frozen = [
            name
            for name in FROZEN_MODEL_PARTS
            if getattr(model, name, False) is True
            and (
                name != "freeze_moe_router"
                or (self.cortex.training.moe and FREEZE_ROUTER_OPTION not in self.cortex.engine_options)
            )
        ]
        if frozen == ["freeze_moe_router"]:
            raise ValueError(
                "trainer.model.freeze_moe_router needs a Cortex build whose training engine can freeze the MoE "
                f'router: add "{FREEZE_ROUTER_OPTION}" to cortex.engine_options where it can, else set '
                "trainer.model.freeze_moe_router = false (some prime-rl versions freeze it in RL by default)."
            )
        if frozen:
            name = next(name for name in frozen if name != "freeze_moe_router")
            raise ValueError(
                f"Cortex training updates every parameter, so it cannot reproduce trainer.model.{name}: "
                f"set trainer.model.{name} = false."
            )
        if not isinstance(model.ep, int):
            raise ValueError("Set trainer.model.ep explicitly: it becomes the Cortex training sub-job's ep_size.")
        if not self.cortex.training.moe:
            # Dense model on Cortex's default provider: no MoE expert/sequence parallelism.
            if model.ep != 1:
                raise ValueError("The default provider has no expert parallelism: set trainer.model.ep = 1.")
            if self.cortex.training.sp_size != 1:
                raise ValueError("The default provider has no sequence parallelism: set cortex.training.sp_size = 1.")
            if self.trainer.enable_router_replay:
                raise ValueError("Router replay replays MoE routing: it needs the MoE (arctic) model provider.")
        else:
            if self.cortex.training.num_gpus % model.ep != 0:
                raise ValueError(
                    f"trainer.model.ep ({model.ep}) must divide cortex.training.num_gpus "
                    f"({self.cortex.training.num_gpus})."
                )
            if model.reduce_dtype != "float32":
                raise ValueError(
                    "Cortex always reduces gradients in fp32: set trainer.model.reduce_dtype = 'float32'."
                )

        loss = self.trainer.loss
        rl_losses = tuple(cls for cls in (IPOLossConfig, CISPOLossConfig) if cls is not None)
        if CustomLossConfig is not None and isinstance(loss, CustomLossConfig):
            if "rl" in self.loss_components:
                raise ValueError(
                    "The custom loss is an imported function Cortex cannot run, and a train env trains the rl "
                    "component with it: use the ipo loss, or train only opd envs (ref_kl), which do not call it."
                )
        elif not isinstance(loss, rl_losses):
            names = " or ".join(cls.model_fields["type"].default for cls in rl_losses)
            raise ValueError(f"The {loss.type} loss has no Cortex equivalent; use the {names} loss.")
        if CISPOLossConfig is not None and isinstance(loss, CISPOLossConfig) and loss.ratio_low > 0:
            raise ValueError("Cortex CISPO caps the importance weight from above only: set ratio_low = 0.")
        if not isinstance(self.trainer.optim, AdamWConfig):
            raise ValueError("Cortex trains with AdamW only.")
        if not isinstance(self.trainer.scheduler, ConstantSchedulerConfig):
            raise ValueError("Cortex runs use a constant learning rate.")

        max_tokens_per_mb = self.cortex.training.max_tokens_per_mb
        if max_tokens_per_mb is not None and max_tokens_per_mb < model.seq_len:
            raise ValueError(
                f"cortex.training.max_tokens_per_mb ({max_tokens_per_mb}) must fit one sequence ({model.seq_len})."
            )

        client = self.orchestrator.model.client
        if "base_url" in client.model_fields_set and _prime_rl.base_urls(client.base_url) != [self.cortex.base_url]:
            raise ValueError(
                f"orchestrator.model.client.base_url ({client.base_url}) must be the Cortex worker "
                f"({self.cortex.base_url})."
            )
        if client.admin_base_url is not None:
            raise ValueError("The Cortex worker serves the admin routes itself: unset admin_base_url.")
        if getattr(client, "dp_rank_count", 1) != 1 or getattr(client, "router_url", None) is not None:
            raise ValueError("The Cortex worker is one endpoint: unset dp_rank_count and router_url.")
        if getattr(client, "elastic", None) is not None:
            raise ValueError("The Cortex worker is one fixed endpoint: unset elastic.")
        _prime_rl.set_base_url(client, self.cortex.base_url)
        return self

    @model_validator(mode="after")
    def validate_cortex_algorithms(self):
        """Every train env's algorithm must route its tokens to a loss Cortex runs, and every
        ``opd`` teacher must be one of the Cortex teacher proxies."""
        teachers = {teacher.base_url: teacher for teacher in self.cortex.teachers}
        names = [teacher.name for teacher in self.cortex.teachers]
        ports = [teacher.port for teacher in self.cortex.teachers]
        if len(set(names)) != len(names):
            raise ValueError(f"cortex.teachers names must be unique, got {names}.")
        if len(set(ports)) != len(ports) or self.cortex.port in ports:
            raise ValueError(
                f"cortex.teachers ports ({ports}) must be unique and differ from the Cortex worker's"
                f" ({self.cortex.port})."
            )
        for teacher in self.cortex.teachers:
            if self.teacher_max_seq_len(teacher) <= self.orchestrator.seq_len:
                raise ValueError(
                    f"Teacher {teacher.name!r}: max_seq_len ({teacher.max_seq_len}) must exceed the orchestrator's "
                    f"seq_len ({self.orchestrator.seq_len}) to score a full-length sample."
                )

        used = set()
        for env in _prime_rl.train_envs(self.orchestrator):
            algo = env.algo
            if algo.action_loss_type not in ("rl", "ref_kl") or algo.type == "echo":
                raise ValueError(
                    f"Train env {env.resolved_name!r} runs {algo.type}, which trains with the "
                    f"{algo.action_loss_type} loss component: Cortex's grpo loss has no {algo.action_loss_type} term."
                )
            if algo.type == "opsd":
                raise ValueError(
                    f"Train env {env.resolved_name!r} runs opsd, which prefill-scores against the live policy: "
                    "the Cortex worker does not serve prompt log-probs. Use opd with a cortex.teachers proxy."
                )
            if not isinstance(algo, OPDAlgoConfig):
                continue
            urls = _prime_rl.base_urls(algo.teacher.base_url)
            matched = {teachers[url].name for url in urls if url in teachers}
            if len(matched) != 1 or any(url not in teachers for url in urls):
                raise ValueError(
                    f"Train env {env.resolved_name!r}: algo.teacher.base_url ({algo.teacher.base_url}) is not a Cortex"
                    " teacher proxy (every URL must be the base_url of the same proxy); configured proxies: "
                    f"{sorted(teachers) or 'none (set [[cortex.teachers]])'}."
                )
            teacher = teachers[urls[0]]
            if algo.teacher.name != teacher.name:
                raise ValueError(
                    f"Train env {env.resolved_name!r}: algo.teacher.name ({algo.teacher.name!r}) must be the name "
                    f"of the proxy at {teacher.base_url} ({teacher.name!r})."
                )
            used.add(teacher.name)
        unused = [name for name in names if name not in used]
        if unused:
            raise ValueError(f"cortex.teachers {unused} score no train env: remove them or point an opd env at them.")

        ref_kl = self.cortex.training.ref_kl
        trainer_clip = _prime_rl.ref_kl_adv_clip(self.trainer)
        if trainer_clip is not None and ref_kl.adv_clip is not None and ref_kl.adv_clip != trainer_clip:
            raise ValueError(
                f"cortex.training.ref_kl.adv_clip ({ref_kl.adv_clip}) differs from trainer.ref_kl.adv_clip "
                f"({trainer_clip}): set one."
            )
        if ref_kl.adv_clip is None:
            ref_kl.adv_clip = trainer_clip if trainer_clip is not None else DEFAULT_REF_KL_ADV_CLIP
        if ref_kl.trust_region is None:
            ref_kl.trust_region = getattr(self.trainer, "ref_kl", None) is not None
        if (
            "ref_kl" in self.loss_components
            and "rl" in self.loss_components
            and ref_kl.trust_region
            and isinstance(self.trainer.loss, IPOLossConfig)
        ):
            alternative = "use the cispo loss or " if CISPOLossConfig is not None else ""
            raise ValueError(
                "cortex.training.ref_kl.trust_region (on by default where prime-rl's ref_kl loss has a trust region) "
                "sets prob_diff_mask_max_neg, which the ipo loss's trust region already sets for every token of a "
                f"mixed rl + ref_kl run: {alternative}drop trust_region (set it to false)."
            )
        return self

    @model_validator(mode="after")
    def validate_cortex_numerics(self):
        """``trainer.model.fp32_lm_head`` and ``cortex.mamba_cache_dtype`` set the LM head and the recurrent-state
        cache of every sub-job the launcher creates: a sub-job setting of its own must agree."""
        lm_head = {
            "cortex.training.prime_rl.fp32_lm_head": self.cortex.training.prime_rl.get("fp32_lm_head"),
            "cortex.training.extra.fp32_lm_head": self.cortex.training.extra.get("fp32_lm_head"),
        }
        vllm_configs = {"cortex.sampling": self.cortex.sampling.vllm_config}
        vllm_configs.update(
            {f"cortex.teachers {t.name!r}": t.vllm_config for t in self.cortex.teachers if t.model is not None}
        )
        for owner, vllm_config in vllm_configs.items():
            lm_head[f"{owner} vllm_config.fp32_lm_head"] = vllm_config.get("fp32_lm_head")
            if "mamba_cache_dtype" in vllm_config:
                raise ValueError(
                    f"{owner} vllm_config.mamba_cache_dtype is not a Cortex sampling key (other vLLM engine "
                    "arguments go in vllm_config.extra_engine_kwargs): set cortex.mamba_cache_dtype."
                )
            dtype = (vllm_config.get("extra_engine_kwargs") or {}).get("mamba_cache_dtype")
            if self.cortex.mamba_cache_dtype != "auto" and dtype not in (None, self.cortex.mamba_cache_dtype):
                raise ValueError(
                    f"{owner} vllm_config.extra_engine_kwargs.mamba_cache_dtype ({dtype!r}) differs from "
                    f"cortex.mamba_cache_dtype ({self.cortex.mamba_cache_dtype!r}): set one."
                )
        for name, value in lm_head.items():
            if value is not None and value != self.fp32_lm_head:
                raise ValueError(
                    f"{name} ({value!r}) differs from trainer.model.fp32_lm_head ({self.fp32_lm_head}), which sets "
                    "the LM head of the training sub-job, the policy's sampling sub-job and every created teacher job."
                )
        return self

    @property
    def fp32_lm_head(self) -> bool:
        """Whether every created sub-job computes the LM head in fp32 (``model_options.lm_head.fp32``)."""
        return getattr(self.trainer.model, "fp32_lm_head", False) is True

    @property
    def loss_components(self) -> list[LossComponent]:
        """The loss components the train envs route their action tokens to."""
        components = {env.algo.action_loss_type for env in _prime_rl.train_envs(self.orchestrator)}
        return [component for component in ("rl", "ref_kl") if component in components]

    @property
    def freeze_router(self) -> bool:
        """Whether the training sub-job freezes the MoE router (``model_options.moe.freeze_router``)."""
        return (
            getattr(self.trainer.model, "freeze_moe_router", False) is True
            and self.cortex.training.moe
            and FREEZE_ROUTER_OPTION in self.cortex.engine_options
        )

    @property
    def router_replay_horizon(self) -> int:
        """Steps after which no row can still train a generation (see ``CortexWorkerConfig``)."""
        orchestrator = self.orchestrator
        lag = getattr(orchestrator, "max_async_level", None) or getattr(self, "max_async_level", None) or 1
        return orchestrator.max_off_policy_steps + lag + 2

    def teacher_max_seq_len(self, teacher: CortexTeacherConfig) -> int:
        return teacher.max_seq_len or self.orchestrator.seq_len + 1
