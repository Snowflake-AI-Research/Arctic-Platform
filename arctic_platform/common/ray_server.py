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

"""Local RL server using Ray to manage DeepSpeed workers and ArcticInference ReplicaPools."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import logging
import math
import os
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Union

import ray
import torch
from ray.util.placement_group import placement_group
from ray.util.placement_group import remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from transformers import AutoTokenizer

from arctic_platform._dependency_groups import require_any_dep_group
from arctic_platform.common.deepspeed_worker import DeepSpeedWorker
from arctic_platform.common.deepspeed_worker import spawn_and_initialize_workers
from arctic_platform.common.ray_cluster import init_ray_cluster
from arctic_platform.common.server import ArcticRLServerState
from arctic_platform.common.utils import finalize_fwd_bwd_metrics
from arctic_platform.common.utils import log_dp_shard_tokens
from arctic_platform.common.utils import merge_dict_shards
from arctic_platform.common.utils import ray_split_batch
from arctic_platform.common.utils import unpack_batch
from arctic_platform.common.utils.batch import contains_media
from arctic_platform.common.utils.batch import restore_batch_order
from arctic_platform.common.utils.checkpoint import resolve_checkpoint_save_paths
from arctic_platform.common.utils.debug import ProfilerContext
from arctic_platform.common.utils.debug import pr0
from arctic_platform.common.utils.ray_pg import ColocatePlacement
from arctic_platform.common.utils.ray_pg import create_colocate_placement
from arctic_platform.common.utils.ray_pg import pg_scheduling_options
from arctic_platform.common.utils.server_models import GenerateRequest
from arctic_platform.common.utils.server_models import JobConfig
from arctic_platform.common.utils.server_models import LogProbsRequest
from arctic_platform.common.utils.server_models import WeightSyncRequest
from arctic_platform.common.utils.server_models import build_model_config
from arctic_platform.common.utils.server_models import resolve_parallelism_degree
from arctic_platform.model.implementations.gpu.sp.utils import collect_sequence_parallel_results
from arctic_platform.model.implementations.gpu.sp.utils import validate_sequence_parallel_grpo

if TYPE_CHECKING:
    from arctic_platform.inference.server.replica_pool import ReplicaPool


def _replica_pool_cls():
    """Lazy import — training-only servers do not need Arctic Inference / vLLM."""
    require_any_dep_group("rl")
    from arctic_platform.inference.server.replica_pool import ReplicaPool

    return ReplicaPool


def _transfer_schedule_cls():
    require_any_dep_group("rl")
    from arctic_platform.inference.server.weight_sync.schedule import TransferSchedule

    return TransferSchedule


def _arctic_sampling_env(job_config) -> dict[str, str]:
    """Env for vLLM workers when the job asked for the in-tree Arctic Inference plugin.

    The plugin accepts vLLM 0.31 only.
    """
    if not getattr(job_config, "arctic_inference_config", None):
        return {}
    return {
        "ARCTIC_INFERENCE_ENABLED": "1",
        "VLLM_DISABLE_COMPILE_CACHE": "0",
        "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY": "ARCTIC_INFERENCE_",
    }


logger = logging.getLogger(__name__)


def _finished_task_error(task: asyncio.Task) -> BaseException | None:
    """Exception from a finished task. A cancellation is reported, not raised."""
    if task.cancelled():
        return asyncio.CancelledError()
    return task.exception()


# PROFILER_TYPE = "c"
# PROFILER_TYPE = "torch"
PROFILER_TYPE = "none"

ENABLE_TIMERS = False
if ENABLE_TIMERS:
    from arctic_platform.common.utils.debug import SynchronizedWallClockTimerSimple

    timers = SynchronizedWallClockTimerSimple(wall_clock_breakdown=True)
else:
    from arctic_platform.common.utils.debug import SynchronizedWallClockTimerSimpleDummy

    timers = SynchronizedWallClockTimerSimpleDummy(wall_clock_breakdown=True)


# Honor ARL_WEIGHT_SYNC_PORT when set so back-to-back / concurrent training jobs on one host (e.g. repeated
# pytest-flakefinder iterations or parallel xdist workers) get a fresh NCCL rendezvous port instead of all reusing
# 29600, where a SIGKILL-reaped sender from a prior job can still squat the port and deadlock the next sync.
_WEIGHT_SYNC_BASE_PORT = int(os.environ.get("ARL_WEIGHT_SYNC_PORT", 29600))
_WEIGHT_SYNC_BUCKET_SIZE = 256 * 1024 * 1024
# Debug-only comparison of the two engines' live-parameter norms. The transport checksum is what proves a sync.
_WEIGHT_NORM_RTOL = 1e-3


def _weight_norms_agree(training: float, sampling: float) -> bool:
    if not (math.isfinite(training) and math.isfinite(sampling) and training > 0 and sampling > 0):
        return False
    return abs(training - sampling) / max(training, sampling) <= _WEIGHT_NORM_RTOL


def _check_request_action_masks(
    request: dict, loss_object: object | None, job_info: dict, *, plans_calls: bool = False
) -> None:
    """Refuse the whole request's ``action_masks`` once, before it is split across the workers.

    A sequence-parallel job takes them only when its workers run planned calls (``plans_calls``).
    """
    from arctic_platform.rl.processors.pipeline import check_request_action_masks

    check_request_action_masks(
        request,
        loss_object=loss_object,
        applies_action_masks=job_info.get("applies_action_masks", False),
        sequence_parallel=resolve_parallelism_degree(job_info.get("sp_size"), "sp_size") > 1 and not plans_calls,
    )


def _check_planned_calls(shards: list[dict], settings, loss_object: object | None, *, backward: bool) -> None:
    """Refuse, before any worker runs, what the workers would refuse from their own shard's plan.

    ``execute_calls`` makes the same checks per shard, and a rank that refuses alone is a rank its peers wait
    for, so the server makes them from the plans it just built. A shard with no plan (SFT, sequence parallel) has
    nothing to check.

    * A loss that neither declares a packed reduction nor divides by the request's token count cannot run split by
      a token budget: its gradient would scale with the call count.
    * With no token budget, that same loss cannot run on a shard whose plan has padding calls (fewer rows with tokens than
      ``gradient_accumulation_steps``): its rows would weigh unevenly against a fuller shard's.
    * Vocabulary ``action_masks`` are not applied under prefix sharing.
    """
    from arctic_platform.common.call_plan import CALL_PLAN_KEY
    from arctic_platform.common.call_plan import call_budget
    from arctic_platform.model.implementations.gpu.action_masks import constrains_any_row
    from arctic_platform.rl.processors.base_loss import NORMALIZES_BY_REQUEST_TOKENS

    if settings is None:
        return
    plans = [shard.get(CALL_PLAN_KEY) for shard in shards]
    if any(
        plan and constrains_any_row(shard["batch"].get("action_masks")) and any(call.has_sharing for call in plan)
        for shard, plan in zip(shards, plans)
    ):
        raise ValueError("vocabulary action_masks under prefix sharing are not supported yet; turn prefix sharing off")
    if not backward or loss_object is None:
        return
    if loss_object.declares_packed_reduction() or loss_object.has_capability(NORMALIZES_BY_REQUEST_TOKENS):
        return
    if call_budget(settings, shards[0]["meta"])[0] is None:
        if any(call.is_padding for plan in plans for call in plan or ()):
            raise ValueError(
                f"loss_fn {loss_object.name!r} declares no packed reduction, and a shard has fewer rows with tokens"
                " than gradient_accumulation_steps, so it would run padding calls and weigh its rows unevenly against"
                " a fuller shard's; send at least one row per gradient-accumulation step to every rank, register the"
                " loss with packed_loss_reduction=, or declare NORMALIZES_BY_REQUEST_TOKENS"
            )
        return
    if any(sum(not call.is_padding for call in plan or ()) > 1 for plan in plans):
        raise ValueError(
            f"loss_fn {loss_object.name!r} declares no packed reduction, so its gradient would scale with the number "
            "of model calls a token budget cuts a shard into; register it with packed_loss_reduction=, or declare "
            "NORMALIZES_BY_REQUEST_TOKENS if it divides by a request-wide token count, or drop the token budget"
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def create_arctic_rl_ray_server_state(**kwargs):
    # Capture MASTER_PORT on the *driver* and pass it into the actor. Ray workers
    # inherit the raylet's env from ``ray start`` time; if a leftover cluster is
    # still up and ``address="auto"`` attaches to it, actor ``os.environ`` can be
    # a stale MASTER_PORT (classic EADDRINUSE on 29501 across the RL suite).
    if "ds_master_port" not in kwargs:
        env_port = os.environ.get("MASTER_PORT")
        kwargs["ds_master_port"] = int(env_port) if env_port else None
    sched_pg = placement_group([{"GPU": 0, "CPU": 1}])
    kwargs["_server_placement_group"] = sched_pg
    state = None
    try:
        state = ray.remote(
            num_cpus=0,
            num_gpus=0,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=sched_pg,
                # Must be False: InferenceWorker / DeepSpeed actors need real GPU
                # bundles; inheriting this CPU-only PG would raise ValueError at spawn.
                placement_group_capture_child_tasks=False,
            ),
        )(ArcticRLRayServerState).remote(**kwargs)
        # Actor construction is asynchronous. Surface __init__ failures while
        # the driver still has the scheduler PG handle needed to clean up.
        ray.get(state.__ray_ready__.remote())
        return state
    except BaseException:
        if state is not None:
            try:
                ray.kill(state)
            except Exception:
                logger.warning("Failed to kill partially constructed Ray server state", exc_info=True)
        try:
            remove_placement_group(sched_pg)
        except Exception:
            logger.warning("Failed to remove partial Ray server placement group", exc_info=True)
        raise


# TODO: add remote decorator
class ArcticRLRayServerState(ArcticRLServerState):
    def __init__(
        self,
        training_gpus: int,
        sampling_gpus: int,
        log_prob_gpus: int,
        log_prob_engine: str,
        colocate: bool,
        ds_master_port: int | None = None,
        _server_placement_group: Any | None = None,
    ):
        total_gpus = training_gpus + sampling_gpus + log_prob_gpus
        if total_gpus == 0:
            raise ValueError("At least one of --training-gpus, --sampling-gpus, --log-prob-gpus must be > 0")

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

        pr0("[ArcticRLRayServer] initializing ray cluster")
        # This server-state object runs as a Ray actor *inside* the cluster the
        # driver already created, so it must attach to that cluster (auto_attach
        # resolves to its own cluster), not start a fresh head. (Previously this
        # passed auto_attach=False but the flag was ignored by a hardcoded branch
        # in init_ray_cluster, so the effective behavior was always to attach.)
        init_ray_cluster(auto_attach=True)
        pr0("[ArcticRLRayServer] ray cluster initialized")

        self.training_gpus = training_gpus
        self.sampling_gpus = sampling_gpus
        self.log_prob_gpus = log_prob_gpus
        self.log_prob_engine = log_prob_engine
        self.colocate = colocate
        # Driver-captured DeepSpeed rendezvous port (see create_arctic_rl_ray_server_state).
        self.ds_master_port = ds_master_port
        self._server_placement_group = _server_placement_group
        self._shutdown_lock = asyncio.Lock()
        self._shutdown_complete = False

        # In colocated mode, create one STRICT_PACK placement group per Ray
        # node so each TP=tp group is guaranteed to live on a single physical
        # node (see :mod:`arctic_platform.common.utils.ray_pg`).
        self.placement: ColocatePlacement = ColocatePlacement()
        if self.colocate:
            n_bundles = max(self.training_gpus, self.sampling_gpus, self.log_prob_gpus)
            self.placement = create_colocate_placement(n_bundles)
            # Back-compat: callers that still read `self.placement_group` /
            # `self.placement_groups` / `self.n_bundles` get a meaningful view
            # of the new layout.
            self.placement_groups = self.placement.placement_groups
            self.gpus_per_node = self.placement.gpus_per_node
            self.n_bundles = self.placement.n_bundles
            self.placement_group = (
                self.placement.placement_groups[0] if len(self.placement.placement_groups) == 1 else None
            )
        else:
            self.placement_groups = []
            self.gpus_per_node = 0
            self.n_bundles = 0
            self.placement_group = None

        if self.colocate:
            assert self.placement, "Placement groups must be created when colocate=True"

        self.training_workers = []
        # ReplicaPool pulls in arctic_platform.inference → vLLM; only build it when a
        # sampling / vLLM-log-prob job is actually requested so training-only
        # SFT servers start without the inference stack.
        self.sampling_pool = _replica_pool_cls()() if self.sampling_gpus > 0 else None
        if self.log_prob_gpus > 0 and self.log_prob_engine == "vllm":
            self.log_prob_pool = _replica_pool_cls()()
        else:
            self.log_prob_pool = None
        self.log_prob_workers = []
        self.log_prob_tokenizer = None
        self.jobs = {}
        self.next_job_id = 1
        self.weight_sync_ready = False
        self.weight_sync_bucket_size = _WEIGHT_SYNC_BUCKET_SIZE

        pr0("[ArcticRLRayServerState] initialized")

    async def get_jobs(self) -> dict[str, Any]:
        return self.jobs

    async def get_training_workers(self) -> list[DeepSpeedWorker]:
        return self.training_workers

    async def get_sampling_pool(self) -> ReplicaPool:
        return self.sampling_pool

    async def get_log_prob_pool(self) -> ReplicaPool:
        return self.log_prob_pool

    async def get_log_prob_workers(self) -> list[DeepSpeedWorker]:
        return self.log_prob_workers

    async def get_log_prob_tokenizer(self) -> AutoTokenizer:
        return self.log_prob_tokenizer

    async def get_next_job_id(self) -> int:
        return self.next_job_id

    async def get_weight_sync_ready(self) -> bool:
        return self.weight_sync_ready

    async def get_weight_sync_bucket_size(self) -> int:
        return self.weight_sync_bucket_size

    async def get_server_placement_group(self):
        """Return the CPU placement group that owns this state actor."""
        return self._server_placement_group

    async def get_colocate(self) -> bool:
        return self.colocate

    async def sleep_inference(self, job_id: int, level: int) -> dict[str, Any]:
        colocate = self.colocate
        results = {}
        pool: ReplicaPool = self.sampling_pool
        results["sampling"] = await pool.sleep(level=level)
        lp_pool: ReplicaPool | None = self.log_prob_pool
        if lp_pool is not None and lp_pool._config is not None and not lp_pool.sleeping:
            results["log_prob"] = await lp_pool.sleep(level=level)
        if colocate:
            await pool.close_weight_sync()
            if lp_pool is not None and lp_pool._config is not None:
                await lp_pool.close_weight_sync()
        return {"job_id": job_id, **results}

    async def _empty_training_cache(self, workers: list[DeepSpeedWorker]):
        loop = asyncio.get_running_loop()
        refs = [w.empty_cache.remote() for w in workers]
        results = await asyncio.gather(*[loop.run_in_executor(None, ray.get, ref) for ref in refs])
        return results

    async def wake_inference(self, tags: list[str] | None = None, empty_training_cache: bool = True):
        """Wake all inference engines, restoring GPU memory.

        The in-tree pool wakes by tag (``weights``, then ``kv_cache``). Weight
        bytes come from the following sync, so this does not copy a CPU
        checkpoint back onto the GPU.
        """
        if self.colocate and empty_training_cache:
            # Release cached GPU pages so cumem can remap.
            await self._empty_training_cache(self.training_workers)
        results = {}
        pool: ReplicaPool = self.sampling_pool
        results["sampling"] = await pool.wake_up(tags=tags)
        lp_pool: ReplicaPool | None = self.log_prob_pool
        if lp_pool is not None and lp_pool._config is not None and lp_pool.sleeping:
            results["log_prob"] = await lp_pool.wake_up(tags=tags)
        return results

    async def reset_prefix_cache(self, job_id: int) -> dict[str, Any]:
        """Reset the prefix cache on the sampling inference engines."""
        results = {}
        pool: ReplicaPool = self.sampling_pool
        results["sampling"] = await pool.reset_prefix_cache()
        lp_pool: ReplicaPool | None = self.log_prob_pool
        if lp_pool is not None and lp_pool._config is not None:
            results["log_prob"] = await lp_pool.reset_prefix_cache()
        return {"job_id": job_id, **results}

    async def initialize(self, job_config: dict[str, Any]) -> dict[str, Any]:
        job_config = JobConfig(**job_config)
        pr0(f"[ArcticRLRayServer] initialize: {job_config=}")
        job_type = job_config.job_type
        job_id = self.next_job_id
        self.next_job_id += 1

        colocate = self.colocate
        placement: ColocatePlacement = getattr(self, "placement", ColocatePlacement())

        # Fractional GPU fractions within each PG bundle.  Each bundle owns 1
        # physical GPU; fractions let multiple actors share that bundle while
        # Ray still sets CUDA_VISIBLE_DEVICES so each actor can see the GPU.
        # These are *Ray scheduling accounting* only (not memory caps): real
        # VRAM is time-shared via sleep/wake/offload.  All actors that share a
        # bundle must sum to <= 1.0, so with full 3-way colocation:
        #   training (0.34) + sampling (0.33) + log_prob (0.33) = 1.0
        _COLOCATE_GPU_FRACTIONS = {"sampling": 0.33, "log_prob": 0.33, "training": 0.34}

        def _pg_options(bundle_index: int, fraction_key: str) -> dict:
            """PG-pinned scheduling: fractional GPU claim inside a specific bundle."""
            return pg_scheduling_options(
                placement,
                bundle_index,
                _COLOCATE_GPU_FRACTIONS[fraction_key],
            )

        # n_bundles = placement.n_bundles
        # n_sample = self.sampling_gpus
        # n_logprob = self.log_prob_gpus

        # Bundle layout (deterministic), full 3-way colocation:
        #   training pins rank r        → bundle r            [0 .. training_gpus-1]
        #   sampling replica r (TP=tp)  → bundles [r*tp .. r*tp+tp-1]
        #   log_prob pins rank r        → bundle r            [0 .. log_prob_gpus-1]
        # All three overlap on the same bundles (offset 0), so each physical
        # GPU hosts a training rank, a sampling worker, and a log_prob rank.
        # n_bundles = max(training_gpus, sampling_gpus, log_prob_gpus).

        applies_action_masks = False
        if job_type == "training":
            gpus = self.training_gpus
            if gpus == 0:
                raise ValueError("No training GPUs configured")
            if self.training_workers:
                raise ValueError("Training job already running")
            if job_config.checkpoint_path is None:
                raise ValueError("checkpoint_path is required for training jobs")
            # Prefer the driver-captured port (avoids stale raylet env); fall back
            # to actor env / default. All ranks of THIS job share the same value.
            master_port = (
                self.ds_master_port if self.ds_master_port is not None else int(os.environ.get("MASTER_PORT", 29500))
            )

            def actor_options(rank):
                if colocate and placement:
                    return _pg_options(bundle_index=rank, fraction_key="training")
                return dict(num_gpus=1)

            self.training_workers, applies_action_masks = await spawn_and_initialize_workers(
                gpus, master_port, job_config.model_dump(), actor_options
            )

        elif job_type == "sampling":
            gpus = self.sampling_gpus
            if gpus == 0:
                raise ValueError("No sampling GPUs configured")
            pool: ReplicaPool = self.sampling_pool
            if pool._config is not None:
                raise ValueError("Sampling job already running")
            vllm_cfg = dict(job_config.vllm_config or {})
            if colocate:
                vllm_cfg["enable_sleep_mode"] = True
            model_cfg = build_model_config(
                job_config.model_name, vllm_cfg, arctic_inference_config=job_config.arctic_inference_config
            )
            tp = model_cfg.tensor_parallel_size
            num_replicas = gpus // tp
            if colocate and placement:
                per_replica_pgs, bundle_indices = placement.tp_layout(num_replicas, tp)
                extra_env = {}
                if tp > 1:
                    extra_env["VLLM_RAY_PER_WORKER_GPUS"] = str(_COLOCATE_GPU_FRACTIONS["sampling"])
                    vllm_cfg["distributed_executor_backend"] = "ray"
                    model_cfg = build_model_config(
                        job_config.model_name, vllm_cfg, arctic_inference_config=job_config.arctic_inference_config
                    )
                extra_env.update(_arctic_sampling_env(job_config))
                # set env variables before initialize
                model_cfg.extra_env = dict(extra_env)
                await pool.initialize(
                    model_cfg,
                    num_replicas=num_replicas,
                    ray_num_gpus=_COLOCATE_GPU_FRACTIONS["sampling"],
                    placement_groups=per_replica_pgs,
                    bundle_indices=bundle_indices,
                    extra_env=extra_env if extra_env else None,
                )
            else:
                extra_env = _arctic_sampling_env(job_config)
                if extra_env:
                    model_cfg.extra_env = dict(extra_env)
                await pool.initialize(
                    model_cfg,
                    num_replicas=num_replicas,
                )

        elif job_type == "log_prob":
            gpus = self.log_prob_gpus
            if gpus == 0:
                raise ValueError("No log-prob GPUs configured")

            # Full 3-way colocation: log_prob ranks share the same bundles as
            # training (and sampling), so offset 0. The reference engine is
            # offloaded right after init and only woken for the ref-logprob
            # pass, so it does not contend for VRAM with training/sampling.
            lp_bundle_offset = 0

            if job_config.ds_config is not None:
                if self.log_prob_workers:
                    raise ValueError("Log-prob job already running")
                # Prefer driver-captured port (see training branch); default 29501
                # only when unset so log-prob does not collide with training's 29500.
                master_port = (
                    self.ds_master_port
                    if self.ds_master_port is not None
                    else int(os.environ.get("MASTER_PORT", 29501))
                )
                workers = []
                config_dict = job_config.model_dump()
                for rank in range(gpus):
                    if colocate and placement:
                        opts = _pg_options(bundle_index=lp_bundle_offset + rank, fraction_key="log_prob")
                    else:
                        opts = dict(num_gpus=1)
                    w = DeepSpeedWorker.options(**opts).remote(rank, gpus, master_port)
                    workers.append(w)
                master_addr = await workers[0].get_ip.remote()
                await asyncio.gather(*[w.initialize.remote(master_addr, config_dict) for w in workers])
                applies_action_masks = await workers[0].applies_action_masks.remote()
                self.log_prob_workers = workers
                self.log_prob_tokenizer = AutoTokenizer.from_pretrained(job_config.model_name)
                engine = "deepspeed"
                # The reference engine starts resident on GPU. Whether it is
                # offloaded between ref-logprob passes is decided by the client
                # (ArcticRLClientWrapper, via ref.fsdp_config.param_offload),
                # which drives wake_log_prob/sleep_log_prob on demand.
            else:
                pool: ReplicaPool = self.log_prob_pool
                if pool._config is not None:
                    raise ValueError("Log-prob job already running")
                lp_vllm_cfg = dict(job_config.vllm_config or {})
                if colocate:
                    lp_vllm_cfg["enable_sleep_mode"] = True
                model_cfg = build_model_config(
                    job_config.model_name, lp_vllm_cfg, arctic_inference_config=job_config.arctic_inference_config
                )
                lp_tp = model_cfg.tensor_parallel_size
                num_replicas = gpus // lp_tp
                if colocate and placement:
                    per_replica_pgs, bundle_indices = placement.tp_layout(
                        num_replicas,
                        lp_tp,
                        bundle_offset=lp_bundle_offset,
                    )
                    lp_extra_env = {}
                    if lp_tp > 1:
                        lp_extra_env["VLLM_RAY_PER_WORKER_GPUS"] = str(_COLOCATE_GPU_FRACTIONS["log_prob"])
                        # NOTE: ReplicaPool overrides VLLM_RAY_BUNDLE_INDICES
                        # per-worker using bundle_indices[i]*tp+t, so it doesn't
                        # need to be set here.
                        lp_extra_env.pop("CUDA_VISIBLE_DEVICES", None)
                        lp_vllm_cfg["distributed_executor_backend"] = "ray"
                        model_cfg = build_model_config(
                            job_config.model_name,
                            lp_vllm_cfg,
                            arctic_inference_config=job_config.arctic_inference_config,
                        )
                    lp_extra_env.update(_arctic_sampling_env(job_config))
                    # set env variables before initialize
                    model_cfg.extra_env = dict(lp_extra_env)
                    await pool.initialize(
                        model_cfg,
                        num_replicas=num_replicas,
                        ray_num_gpus=_COLOCATE_GPU_FRACTIONS["log_prob"],
                        placement_groups=per_replica_pgs,
                        bundle_indices=bundle_indices,
                        extra_env=lp_extra_env if lp_extra_env else None,
                    )
                else:
                    lp_extra_env = _arctic_sampling_env(job_config)
                    if lp_extra_env:
                        model_cfg.extra_env = dict(lp_extra_env)
                    await pool.initialize(
                        model_cfg,
                        num_replicas=num_replicas,
                    )
                engine = "vllm"

        else:
            raise ValueError(f"Unknown job type: {job_type}")

        job_info: dict[str, Any] = {
            "job_id": job_id,
            "job_type": job_type,
            "model_name": job_config.model_name,
            "status": "RUNNING",
            "checkpoint_path": None,
            "sync_path": None,
            "sp_size": job_config.sp_size,
            "applies_action_masks": applies_action_masks,
        }

        if job_type == "log_prob":
            job_info["engine"] = engine

        if job_type == "training":
            job_info["checkpoint_path"] = os.path.join(job_config.checkpoint_path, f"arctic_rl_job_{job_id}")
            job_info["media_job"] = bool((job_config.ds_worker_config or {}).get("media_job", False))
            os.makedirs(job_info["checkpoint_path"], exist_ok=True)
            job_info["sync_path"] = os.path.join(job_info["checkpoint_path"], "weight_sync.pt")
            # Weight-sync strategy is static per run: record it on the job so weight_sync need not resend it each call
            # (per-call override still wins).
            job_info["cuda_ipc"] = job_config.cuda_ipc
            job_info["low_memory"] = job_config.low_memory

        self.jobs[job_id] = job_info
        return {"job_id": job_id, "job_type": job_type, "running": True}

    async def destroy(self, job_id: int, job_type: str) -> dict[str, Any]:
        info = self.jobs.pop(job_id, None)
        if info is None:
            raise ValueError(f"Job {job_id} not found")

        if info["job_type"] == "training":
            await self._destroy_deepspeed_workers(self.training_workers)
        elif info["job_type"] == "sampling":
            await self.sampling_pool.shutdown()
        elif info["job_type"] == "log_prob":
            if info.get("engine") == "deepspeed":
                await self._destroy_deepspeed_workers(self.log_prob_workers)
                self.log_prob_tokenizer = None
            else:
                await self.log_prob_pool.shutdown()

        return {"job_id": job_id}

    async def _destroy_deepspeed_workers(self, workers: list[Any]) -> None:
        """Gracefully release process groups, then terminate every Ray actor."""
        owned = list(workers)
        try:
            if owned:
                timeout_s = float(os.environ.get("ARCTIC_DEEPSPEED_WORKER_SHUTDOWN_TIMEOUT_S", "30"))
                try:
                    results = await asyncio.wait_for(
                        asyncio.gather(
                            *[worker.destroy.remote() for worker in owned],
                            return_exceptions=True,
                        ),
                        timeout=timeout_s,
                    )
                    failures = [result for result in results if isinstance(result, BaseException)]
                    if failures:
                        logger.warning("DeepSpeed worker destroy failed: %s", failures)
                except TimeoutError:
                    logger.warning(
                        "Timed out after %.3fs gracefully shutting down %d DeepSpeed worker(s)",
                        timeout_s,
                        len(owned),
                    )
        finally:
            for worker in owned:
                try:
                    ray.kill(worker)
                except Exception:
                    logger.warning("Failed to kill DeepSpeed worker", exc_info=True)
            workers.clear()

    async def _shutdown_pool_if_initialized(self, pool: ReplicaPool | None) -> None:
        # ReplicaPool has no public initialized predicate. Throughout this
        # server module, _config is its established lifecycle contract:
        # initialize sets it first and shutdown resets it to None.
        if pool is not None and pool._config is not None:
            await pool.shutdown()

    def _remove_colocate_placement_groups(self) -> None:
        placement = getattr(self, "placement", ColocatePlacement())
        groups = list(placement.placement_groups)
        try:
            for group in groups:
                try:
                    remove_placement_group(group)
                except Exception:
                    logger.warning("Failed to remove colocated placement group", exc_info=True)
        finally:
            # Clear both the canonical owner and legacy compatibility aliases.
            # Repeated shutdown must not attempt removal again.
            self.placement = ColocatePlacement()
            self.placement_groups = []
            self.gpus_per_node = 0
            self.n_bundles = 0
            self.placement_group = None

    async def shutdown(self) -> dict[str, Any]:
        """Release all workers and colocated placement groups owned by this state."""
        async with self._shutdown_lock:
            if self._shutdown_complete:
                return {"shutdown": True, "failures": 0}

            failures: list[BaseException] = []
            try:
                # Failed client initialization may have registered only a
                # prefix of its jobs. Destroy every registered job first.
                for job_id, info in list(self.jobs.items()):
                    try:
                        await self.destroy(job_id, info["job_type"])
                    except BaseException as exc:
                        failures.append(exc)

                # Also cover partial initialization or destroy() having popped
                # a job before one of its cleanup operations failed.
                for workers in (self.training_workers, self.log_prob_workers):
                    try:
                        await self._destroy_deepspeed_workers(workers)
                    except BaseException as exc:
                        failures.append(exc)
                self.log_prob_tokenizer = None

                for pool in (self.sampling_pool, self.log_prob_pool):
                    try:
                        await self._shutdown_pool_if_initialized(pool)
                    except BaseException as exc:
                        failures.append(exc)
            finally:
                self.jobs.clear()
                self._remove_colocate_placement_groups()
                self._shutdown_complete = True

            if failures:
                logger.warning(
                    "Ray server state shutdown completed with %d failure(s): %s",
                    len(failures),
                    failures,
                )
            return {"shutdown": True, "failures": len(failures)}


class ArcticRLRayServer:
    # def __init__(self,
    #             training_gpus: int,
    #             sampling_gpus: int,
    #             log_prob_gpus: int,
    #             log_prob_engine: str,
    #             colocate: bool,
    #             ):
    #     total_gpus = training_gpus + sampling_gpus + log_prob_gpus
    #     if total_gpus == 0:
    #         raise ValueError("At least one of --training-gpus, --sampling-gpus, --log-prob-gpus must be > 0")

    #     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    #     pr0(f"[ArcticRLRayServer] initializing ray cluster")
    #     init_ray_cluster(auto_attach=False)
    #     pr0(f"[ArcticRLRayServer] ray cluster initialized")

    #     self.training_gpus = training_gpus
    #     self.sampling_gpus = sampling_gpus
    #     self.log_prob_gpus = log_prob_gpus
    #     self.log_prob_engine = log_prob_engine
    #     self.colocate = colocate

    #     # In colocated mode, create a placement group with one bundle per
    #     # physical GPU (like native SkyRL).  All workers are pinned to specific
    #     # bundles so training ranks get unique GPUs while still sharing them
    #     # with inference workers.
    #     self.placement_group = None
    #     if self.colocate:
    #         n_bundles = max(self.training_gpus, self.sampling_gpus, self.log_prob_gpus)  # num_ray_gpus
    #         pg = placement_group(
    #             [{"GPU": 1, "CPU": 4}] * n_bundles,
    #             strategy="STRICT_PACK",
    #         )
    #         ray.get(pg.ready())
    #         logger.info("Created colocate placement group with %d bundles", n_bundles)
    #         self.placement_group = pg
    #         self.n_bundles = n_bundles

    #     if self.colocate:
    #         assert self.placement_group is not None, \
    #             "Placement group must be created when colocate=True"

    #     self.training_workers = []
    #     self.sampling_pool = ReplicaPool()
    #     if self.log_prob_engine == "vllm":
    #         self.log_prob_pool = ReplicaPool()
    #     else:
    #         self.log_prob_pool = None
    #     self.log_prob_workers = []
    #     self.log_prob_tokenizer = None
    #     self.jobs = {}
    #     self.next_job_id = 1
    #     self.weight_sync_ready = False
    #     self.weight_sync_bucket_size = _WEIGHT_SYNC_BUCKET_SIZE

    #     pr0(f"[ArcticRLRayServer] initialized")

    def __init__(self, arctic_rl_ray_server_state: ArcticRLRayServerState):
        self.arctic_rl_ray_server_state = arctic_rl_ray_server_state

        # Alias shared state via ray remote object
        pr0(f"[ArcticRLRayServer] initializing ray cluster {type(arctic_rl_ray_server_state)=}")

        self.jobs = ray.get(arctic_rl_ray_server_state.get_jobs.remote())  # type: ignore
        self.training_workers = ray.get(arctic_rl_ray_server_state.get_training_workers.remote())  # type: ignore
        self.log_prob_workers = ray.get(arctic_rl_ray_server_state.get_log_prob_workers.remote())  # type: ignore
        self.log_prob_tokenizer = ray.get(arctic_rl_ray_server_state.get_log_prob_tokenizer.remote())  # type: ignore
        self.next_job_id = ray.get(arctic_rl_ray_server_state.get_next_job_id.remote())  # type: ignore
        self.weight_sync_ready = ray.get(arctic_rl_ray_server_state.get_weight_sync_ready.remote())  # type: ignore
        self.weight_sync_bucket_size = ray.get(arctic_rl_ray_server_state.get_weight_sync_bucket_size.remote())  # type: ignore
        self.sampling_pool = ray.get(arctic_rl_ray_server_state.get_sampling_pool.remote())  # type: ignore
        self.log_prob_pool = ray.get(arctic_rl_ray_server_state.get_log_prob_pool.remote())  # type: ignore
        self.colocate = ray.get(arctic_rl_ray_server_state.get_colocate.remote())  # type: ignore
        self._server_placement_group = ray.get(
            arctic_rl_ray_server_state.get_server_placement_group.remote()  # type: ignore
        )
        self._shutdown_complete = False
        # Serializes every RPC that drives ``training_workers``. Awaiting ObjectRefs
        # (instead of blocking ``ray.get``) lets the transport loop keep serving
        # generation, so two ops could otherwise overlap a DP collective.
        # ``_gather_training_refs`` covers forward / step / load. weight_sync,
        # sleep/wake, empty-cache, and the training half of weight_norm take the
        # same lock directly. ``save`` takes the lock but is allowed after a
        # failure so a checkpoint can still be written. Sampling refs do not
        # latch ``_training_failed``.
        self._training_op_lock = asyncio.Lock()
        self._training_failed = False
        self._training_failure: BaseException | None = None
        self._training_workers_aborted = False
        # Set to the reason ``weight_norm`` stopped. A later call returns that reason and does not touch the workers.
        self._weight_norm_disabled: str | None = None

    def _raise_if_training_failed(self) -> None:
        if self._training_failed:
            raise RuntimeError(
                "training workers failed and did not finish; refusing further training ops"
            ) from self._training_failure

    def _cancel_training_ref(self, ref: Any, task: asyncio.Task) -> None:
        task.cancel()
        if isinstance(ref, ray.ObjectRef):
            try:
                ray.cancel(ref, force=False)
            except Exception:
                logger.warning("could not cancel training worker ref", exc_info=True)

    def _reject_non_awaitable_refs(self, refs: list[Any]) -> None:
        """Raise before any ref is scheduled. ``submit_refs`` has already returned."""
        rejected = [type(ref).__name__ for ref in refs if not inspect.isawaitable(ref)]
        if not rejected:
            return
        for ref in refs:
            if inspect.iscoroutine(ref):
                ref.close()
        kinds = ", ".join(sorted(set(rejected)))
        raise TypeError(f"training worker RPC must return an awaitable ObjectRef, got {kinds}")

    def _mark_training_failed(self, error: BaseException | None) -> None:
        self._training_failed = True
        if self._training_failure is None:
            self._training_failure = error or asyncio.CancelledError()

    def _abort_sequence_parallel_workers(self, error: BaseException) -> None:
        """Cancellation cannot interrupt a worker thread blocked in a distributed collective."""
        if getattr(self, "_training_workers_aborted", False) or not any(
            job.get("job_type") == "training" and resolve_parallelism_degree(job.get("sp_size"), "sp_size") > 1
            for job in self.jobs.values()
        ):
            return
        self._mark_training_failed(error)
        self._training_workers_aborted = True
        for worker in self.training_workers:
            try:
                ray.kill(worker, no_restart=True)
            except Exception:
                # Keep the request's failure as the primary exception even if Ray is already disconnected.
                logger.exception("could not terminate failed sequence-parallel worker")

    async def _await_training_refs(
        self, submit_refs, *, latch: bool = True, check_failed: bool = True, abort_on_failure: bool = False
    ):
        """Await refs. Caller must already hold ``_training_op_lock`` for training refs.

        The first failure cancels every ref still running, on the worker and in
        this process, and marks the workers failed. The step result is
        discarded, and a later training op is refused while a data-parallel
        collective may still be running. Cancelling this await (client
        disconnect, timeout) does the same. Only model requests with
        ``abort_on_failure=True`` terminate SP actors after execution failures.
        Collective admission rejections leave the actors and training state usable.

        ``latch=False`` is the sampling-worker path: a sampler error is raised
        and does not block later ``step`` / ``weight_sync``. ``check_failed=False``
        is the checkpoint recovery path: ``save`` may run after the latch is set.
        """
        if check_failed:
            self._raise_if_training_failed()
        refs = list(submit_refs())
        self._reject_non_awaitable_refs(refs)
        paired: list[tuple[Any, asyncio.Task]] = []
        for ref in refs:

            async def _consume(awaitable=ref):
                return await awaitable

            paired.append((ref, asyncio.ensure_future(_consume())))
        tasks = [task for _, task in paired]
        cancelled_collective = False
        preflight_rejected = False

        def is_preflight(error):
            from arctic_platform.model.implementations.gpu.sp.utils import SequenceParallelPreflightError

            return isinstance(error, SequenceParallelPreflightError) or isinstance(
                getattr(error, "cause", None), SequenceParallelPreflightError
            )

        def _cancel_unfinished() -> None:
            nonlocal cancelled_collective
            for ref, task in paired:
                if not task.done():
                    self._cancel_training_ref(ref, task)
                    cancelled_collective = True

        try:
            if tasks:
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            else:
                done, pending = set(), set()
            errors = [task.exception() for task in done if not task.cancelled() and task.exception() is not None]
            if errors and all(is_preflight(error) for error in errors):
                # These workers have already completed the global admission collective.
                # Drain rejections, but stop as soon as any peer reports an execution failure.
                while pending and all(is_preflight(error) for error in errors):
                    completed, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
                    errors.extend(
                        task.exception() for task in completed if not task.cancelled() and task.exception() is not None
                    )
                preflight_rejected = not pending and all(is_preflight(error) for error in errors)
                if preflight_rejected:
                    raise errors[0]
            # An execution failure must not be hidden by another rank's admission rejection.
            errors.sort(key=is_preflight)
            if errors and pending:
                _cancel_unfinished()
            if latch and (cancelled_collective or (errors and pending)):
                self._mark_training_failed(errors[0] if errors else None)
            if errors and pending:
                raise errors[0]
            if errors:
                raise errors[0]
        except asyncio.CancelledError:
            cancelled_collective = True
            if latch and abort_on_failure and not preflight_rejected:
                self._abort_sequence_parallel_workers(asyncio.CancelledError())
            raise
        except BaseException as error:
            if latch and abort_on_failure and not is_preflight(error):
                self._abort_sequence_parallel_workers(error)
            raise
        finally:
            _cancel_unfinished()
            if latch and cancelled_collective and not preflight_rejected:
                self._mark_training_failed(None)
        return [task.result() for _, task in paired]

    async def _await_sampling_refs(self, submit_refs):
        """Await sampler refs. A sampler failure does not latch training workers."""
        return await self._await_training_refs(submit_refs, latch=False, check_failed=False)

    async def _gather_training_refs(self, submit_refs, *, abort_on_failure: bool = False, job_id: int | None = None):
        """Submit and await worker ObjectRefs without blocking the transport loop.

        ``submit_refs`` runs inside the lock so one op's ``.remote()`` calls stay
        contiguous and cannot overlap another training-worker op.
        """
        self._raise_if_training_failed()
        async with self._training_op_lock:
            if job_id is not None:
                self._verify_job(job_id, "training")
            self._raise_if_training_failed()
            return await self._await_training_refs(submit_refs, abort_on_failure=abort_on_failure)

    def _verify_job(self, job_id: int, expected_types: Union[str, list[str]]) -> None:
        info = self.jobs.get(job_id)
        if isinstance(expected_types, str):
            expected_types = [expected_types]
        if info is None:
            raise ValueError(f"Job {job_id} not found")
        if info["job_type"] not in expected_types:
            raise ValueError(f"Job {job_id} is not a {', '.join(expected_types)} job")

    async def _call_plan_settings(self, job_id: int, workers: list[Any]):
        """The job's call-planning settings, asked of rank 0 once; ``None`` for workers that plan nothing."""
        from arctic_platform.common.call_plan import CallPlanSettings

        info = self.jobs[job_id]
        if "call_plan_settings" not in info:
            report = getattr(workers[0], "call_plan_settings", None)
            settings = None if report is None else await report.remote()
            info["call_plan_settings"] = None if settings is None else dataclasses.asdict(settings)
        settings = info["call_plan_settings"]
        return None if settings is None else CallPlanSettings(**settings)

    async def _request_call_plan(self, job_id: int, workers: list[Any], batch: dict, loss_object):
        """The settings to plan one request's calls with; ``None`` for an SFT request or a job that plans none.

        A sequence-parallel job plans only when its workers run planned calls (they report no settings otherwise).
        """
        from arctic_platform.sft.processor import takes_sft_pipeline

        processing = batch.get("processing")
        loss_fn = processing.get("loss_fn") if isinstance(processing, dict) else None
        if takes_sft_pipeline(loss_fn, loss_object):
            return None
        return await self._call_plan_settings(job_id, workers)

    async def health(self):
        return {"status": "OK"}

    async def destroy(self, job_id: int, job_type: str) -> dict[str, Any]:
        self._verify_job(job_id, job_type)
        if job_type != "training":
            result = await self.arctic_rl_ray_server_state.destroy.remote(job_id, job_type)
            self.jobs.pop(job_id, None)
            return result
        async with self._training_op_lock:
            self._verify_job(job_id, "training")
            result = await self.arctic_rl_ray_server_state.destroy.remote(job_id, job_type)
            self.training_workers = []
            self.jobs.pop(job_id, None)
            self._training_failed = False
            self._training_failure = None
            self._training_workers_aborted = False
            self._weight_norm_disabled = None
            self.weight_sync_ready = False
            return result

    async def _split_model_batch(self, batch: dict, workers, *, sp_size: int, backward: bool, call_plan=None):
        worker_sp_info = None
        planned = call_plan is not None
        if sp_size > 1:
            if not planned:
                _, _, meta, processing = unpack_batch(batch)
                validate_sequence_parallel_grpo(meta, processing, backward=backward)
            worker_sp_info = await asyncio.gather(*[worker.get_sequence_parallel_info.remote() for worker in workers])

        def split_and_validate():
            shards, reorder = ray_split_batch(
                batch, len(workers), sp_size=sp_size, call_plan=call_plan, worker_sp_info=worker_sp_info
            )
            if worker_sp_info is not None and not planned:
                from arctic_platform.model.implementations.gpu.sp.utils import validate_sequence_parallel_microbatches

                groups = set()
                for shard, info in zip(shards, worker_sp_info):
                    group = tuple(info["sp_ranks"])
                    if group in groups:
                        continue
                    groups.add(group)
                    _, shard_batch, _, _ = unpack_batch(shard)
                    validate_sequence_parallel_microbatches(
                        shard_batch if isinstance(shard_batch, list) else [shard_batch], sp_info=info
                    )
            return shards, reorder

        if sp_size > 1:
            shards, reorder = await asyncio.to_thread(split_and_validate)
        else:
            shards, reorder = split_and_validate()
        return shards, reorder, worker_sp_info

    @staticmethod
    def _logical_model_results(results, worker_sp_info, *, sp_size: int):
        if worker_sp_info is None:
            return results
        return collect_sequence_parallel_results(results, worker_sp_info=worker_sp_info, sp_size=sp_size)

    async def shutdown(self) -> None:
        """Release state-owned resources, then terminate the state actor."""
        if self._shutdown_complete:
            return
        try:
            # Ray ObjectRefs are awaitable; keeping this asynchronous avoids
            # blocking the driver's transport loop during state cleanup.
            await self.arctic_rl_ray_server_state.shutdown.remote()
        finally:
            try:
                ray.kill(self.arctic_rl_ray_server_state)
            except Exception:
                logger.warning("Failed to kill ArcticRLRayServerState", exc_info=True)
            if self._server_placement_group is not None:
                try:
                    remove_placement_group(self._server_placement_group)
                except Exception:
                    logger.warning("Failed to remove Ray server placement group", exc_info=True)
                self._server_placement_group = None
            self._shutdown_complete = True

    async def forward_backward(self, job_id: int, batch: dict) -> dict[str, Any]:
        from arctic_platform.rl.processors import prepare_request_loss
        from arctic_platform.rl.processors.base_loss import _attach_loss_object_to_shards

        tname_e2e = timers.start("xyz fwd_bwd e2e")

        tname = timers.start("xyz fwd_bwd: _verify_job")
        self._verify_job(job_id, "training")
        self._validate_training_media(job_id, batch)
        workers = self.training_workers
        timers.stop_and_print_elapsed(tname)

        # tname = timers.start("xyz fwd_bwd: decompress")
        # import zlib
        # body = zlib.decompress(body)
        # timers.stop_and_print_elapsed(tname)

        loss_object = prepare_request_loss(batch)
        plans_calls = await self._call_plan_settings(job_id, workers) is not None
        _check_request_action_masks(batch, loss_object, self.jobs[job_id], plans_calls=plans_calls)
        tname = timers.start("xyz fwd_bwd: ray_split_batch")
        sp_size = resolve_parallelism_degree(self.jobs[job_id].get("sp_size"), "sp_size")
        call_plan = await self._request_call_plan(job_id, workers, batch, loss_object)
        shards, reorder_indices, worker_sp_info = await self._split_model_batch(
            batch, workers, sp_size=sp_size, backward=True, call_plan=call_plan
        )
        _check_planned_calls(shards, call_plan, loss_object, backward=True)
        _attach_loss_object_to_shards(shards, loss_object)
        # The verl driver's ``update_actor`` only consumes ``metrics`` from the
        # fwd_bwd response (see arctic_rl_client.update_actor) -- the per-token
        # ``batch`` (logprobs/entropy) is never read. Keep the worker output as
        # tensors so ``run_pipeline`` skips the per-microbatch detensorize()
        # ``.tolist()``, and omit ``batch`` from the response so it is never
        # passed back through the Ray object store. The TRL server-side-loss path
        # opts in via ``meta["return_fwd_batch"]`` (it needs logprobs/entropy for
        # its metrics block).
        return_fwd_batch = bool(shards[0]["meta"].get("return_fwd_batch", False))
        shards[0]["meta"]["worker_return_tensors"] = True
        timers.stop_and_print_elapsed(tname)
        for shard_rank, shard in enumerate(shards):
            _, shard_batch, shard_meta, _ = unpack_batch(shard)
            log_dp_shard_tokens(shard_rank, "ray_split_batch", shard_batch, shard_meta)

        tname = timers.start("xyz fwd_bwd: gather + forward_backward")
        prof = ProfilerContext(type=PROFILER_TYPE, name="GATHER")
        with prof():
            results = await self._gather_training_refs(
                lambda: [w.forward_backward.remote(s) for w, s in zip(workers, shards)],
                abort_on_failure=sp_size > 1,
                job_id=job_id,
            )

        timers.stop_and_print_elapsed(tname)
        prof.report()
        pr0(f"[DeepSpeedWorker] fwd_bwd: {len(results)=}")

        tname = timers.start("xyz fwd_bwd: epilogue")
        results = self._logical_model_results(results, worker_sp_info, sp_size=sp_size)
        metrics, avg_loss = finalize_fwd_bwd_metrics(results)
        if loss_object is not None:
            worker_metrics = [result.get("metrics") or {} for result in results]
            avg_loss = loss_object.reporting_callback(worker_metrics, metrics, avg_loss)
            loss_object.metrics_callback(worker_metrics, metrics)
        # ``batch`` is omitted by default (the verl driver does not consume it);
        # opt in via ``return_fwd_batch`` for the TRL server-side-loss path.
        merged = dict(
            job_id=job_id,
            metrics=metrics,
            avg_loss=avg_loss,
        )
        if return_fwd_batch:
            fwd_batch = merge_dict_shards([r["batch"] for r in results])
            if reorder_indices is not None:
                fwd_batch = restore_batch_order(fwd_batch, reorder_indices)
            merged["batch"] = fwd_batch
        timers.stop_and_print_elapsed(tname)

        timers.stop_and_print_elapsed(tname_e2e)

        return merged

    # losses = [r["avg_loss"] for r in results]
    # avg_loss = sum(losses) / len(losses)
    # post_process_outputs = merge_metrics(
    #     [r.get("post_process_outputs", {}) for r in results]
    # )
    # return {"job_id": job_id, "avg_loss": avg_loss, "post_process_outputs": post_process_outputs}

    async def forward(self, job_id: int, batch: dict) -> dict[str, Any]:
        from arctic_platform.rl.processors import prepare_request_loss
        from arctic_platform.rl.processors.base_loss import _attach_loss_object_to_shards

        info = self.jobs[job_id]
        self._verify_job(job_id, ["training", "log_prob"])
        job_type = info["job_type"]
        if job_type == "training":
            self._validate_training_media(job_id, batch)
        if job_type == "log_prob":
            workers = self.log_prob_workers
        else:
            workers = self.training_workers
        if not workers:
            raise ValueError(f"Job {job_id} ({job_type}) has no DeepSpeed workers")

        loss_object = prepare_request_loss(batch)
        plans_calls = await self._call_plan_settings(job_id, workers) is not None
        _check_request_action_masks(batch, loss_object, info, plans_calls=plans_calls)
        sp_size = resolve_parallelism_degree(info.get("sp_size"), "sp_size")
        call_plan = await self._request_call_plan(job_id, workers, batch, loss_object)
        shards, reorder_indices, worker_sp_info = await self._split_model_batch(
            batch, workers, sp_size=sp_size, backward=False, call_plan=call_plan
        )
        _check_planned_calls(shards, call_plan, loss_object, backward=False)
        _attach_loss_object_to_shards(shards, loss_object)
        shards[0]["meta"]["worker_return_tensors"] = True

        def _submit_forward():
            return [w.forward_no_grad.remote(s) for w, s in zip(workers, shards)]

        if job_type == "training":
            results = await self._gather_training_refs(_submit_forward, abort_on_failure=sp_size > 1, job_id=job_id)
        else:
            results = await asyncio.gather(*_submit_forward())

        pr0(f"[ArcticRLRayServer] fwd_no_grad: {len(results)=}")

        results = self._logical_model_results(results, worker_sp_info, sp_size=sp_size)
        batch = merge_dict_shards([r["batch"] for r in results])
        if reorder_indices is not None:
            batch = restore_batch_order(batch, reorder_indices)

        metrics, avg_loss = finalize_fwd_bwd_metrics(results)
        if loss_object is not None:
            worker_metrics = [result.get("metrics") or {} for result in results]
            avg_loss = loss_object.reporting_callback(worker_metrics, metrics, avg_loss)
            loss_object.metrics_callback(worker_metrics, metrics)
        merged = dict(
            job_id=job_id,
            batch=batch,
            metrics=metrics,
            avg_loss=avg_loss,
        )

        return merged

    def _validate_training_media(self, job_id: int, batch: dict) -> None:
        if not self.jobs[job_id].get("media_job", False):
            _, batch_data, _, _ = unpack_batch(batch)
            if contains_media(batch_data):
                raise ValueError("training job was initialized without media; set ds_worker_config.media_job=True")

    async def step(self, job_id: int, body: dict[str, Any] | None = None) -> dict[str, Any]:
        # `body` is unused; accepted so the client can call with (job_id, body).
        self._verify_job(job_id, "training")
        results = await self._gather_training_refs(
            lambda: [w.step.remote() for w in self.training_workers], job_id=job_id
        )
        merged = dict(
            job_id=job_id,
            metrics=merge_dict_shards([r["metrics"] for r in results]),
            batch=merge_dict_shards([r["batch"] for r in results]),
        )
        return merged

    async def empty_training_cache(self, job_id: int):
        """Release ZeRO partition cache and PyTorch cached memory on all workers."""
        self._verify_job(job_id, "training")
        workers = self.training_workers
        async with self._training_op_lock:
            self._verify_job(job_id, "training")
            results = (
                await self._await_training_refs(
                    lambda: [self.arctic_rl_ray_server_state._empty_training_cache.remote(workers)]
                )
            )[0]
        logger.info("Empty training cache: %s", results)
        return {"job_id": job_id, "workers": results}

    async def save(self, job_id: int, body: dict[str, Any] | None = None):
        # `checkpoint_id`/`checkpoint_type` in `body` are accepted for Cortex
        # parity; on-prem saves to the job's configured checkpoint_path (or SFT
        # path/step override).
        self._verify_job(job_id, "training")
        info = self.jobs[job_id]
        body = body or {}
        root = body.get("path") or info.get("checkpoint_path", None)
        assert root is not None, f"checkpoint_path is required for training jobs {job_id}"
        step = body.get("step")
        path, prune_root = resolve_checkpoint_save_paths(root, step)
        os.makedirs(path, exist_ok=True)
        export_hf = bool(body.get("export_hf", False))
        limit = body.get("save_total_limit")
        async with self._training_op_lock:
            self._verify_job(job_id, "training")
            results = await self._await_training_refs(
                lambda: [w.save_checkpoint.remote(path, export_hf) for w in self.training_workers],
            )
            if step is not None:
                with open(os.path.join(prune_root, "latest"), "w", encoding="utf-8") as f:
                    f.write(str(int(step)))
            if limit is not None and int(limit) > 0 and self.training_workers:
                await self._await_training_refs(
                    lambda: [self.training_workers[0].prune_checkpoint_dirs.remote(prune_root, int(limit))],
                )
        hf_path = results[0].get("hf_path") if results and isinstance(results[0], dict) else None
        global_step = results[0].get("global_step") if results and isinstance(results[0], dict) else None
        return {"job_id": job_id, "path": path, "hf_path": hf_path, "global_step": global_step}

    async def load_checkpoint(self, job_id: int, body: dict[str, Any] | None = None):
        self._verify_job(job_id, "training")
        info = self.jobs[job_id]
        body = body or {}
        path = body.get("path") or info.get("checkpoint_path", None)
        assert path is not None, f"checkpoint_path is required for training jobs {job_id}"
        step = body.get("step")
        if step is not None:
            path = os.path.join(path, f"checkpoint-{int(step)}")
        elif body.get("path") is None:
            latest = os.path.join(path, "latest")
            if os.path.isfile(latest):
                try:
                    with open(latest, encoding="utf-8") as f:
                        path = os.path.join(path, f"checkpoint-{int(f.read().strip())}")
                except ValueError:
                    pass
        resize = bool(body.get("universal_checkpoint_resize", False))
        conversion = body.get("universal_checkpoint_conversion") or {}
        steps = await self._gather_training_refs(
            lambda: [
                w.load_checkpoint.remote(
                    path,
                    resize,
                    extract_workers=conversion.get("extract_workers"),
                    merge_workers=conversion.get("merge_workers"),
                )
                for w in self.training_workers
            ],
            job_id=job_id,
        )
        return {"job_id": job_id, "path": path, "global_step": int(steps[0]) if steps else 0}

    async def sleep_inference(self, job_id: int, body: dict[str, Any] | int | None = None):
        """Put all inference engines to sleep, freeing GPU memory."""
        self._verify_job(job_id, "sampling")
        if isinstance(body, int):
            level = body
        elif isinstance(body, dict):
            level = int(body.get("level", 1))
        else:
            level = 1
        return await self.arctic_rl_ray_server_state.sleep_inference.remote(job_id, level)

    async def wake_inference(self, job_id: int, body: Any = None):
        """Wake all inference engines, restoring GPU memory.

        ``body`` may be a tag list (legacy) or ``{"tags": [...]}``.
        """
        self._verify_job(job_id, "sampling")
        tags = body.get("tags") if isinstance(body, dict) else body
        # Empty-cache is the only training-worker operation in a public
        # colocated wake. Guard just that RPC, then wake vLLM outside the lock.
        # A latched training failure skips empty-cache so inference can still
        # drain rollouts or shut down cleanly. The gap is acceptable because
        # colocated async RL is not supported. A synchronous caller waits
        # inside this wake and does not submit a training op until it returns.
        if self.colocate:
            async with self._training_op_lock:
                if not self._training_failed:
                    await self._await_training_refs(
                        lambda: [self.arctic_rl_ray_server_state._empty_training_cache.remote(self.training_workers)]
                    )
            results = await self.arctic_rl_ray_server_state.wake_inference.remote(tags, empty_training_cache=False)
        else:
            results = await self.arctic_rl_ray_server_state.wake_inference.remote(tags)
        return {"job_id": job_id, **results}

    async def reset_prefix_cache(self, job_id: int, body: dict[str, Any] | None = None):
        """Reset the prefix cache on the sampling inference engines."""
        # `body` is unused; accepted so the client can call with (job_id, body).
        self._verify_job(job_id, "sampling")
        return await self.arctic_rl_ray_server_state.reset_prefix_cache.remote(job_id)

    async def operation(self, job_id: int, body: dict[str, Any]) -> dict[str, Any]:
        """Generic data-plane operation, matching Cortex's operation envelope.

        Dispatches on operation_type to the typed handlers; no logic duplicated.
        """
        op_type = body.get("operation_type")
        payload = body.get("payload") or {}
        if op_type == "weight-sync":
            return await self.weight_sync(job_id, payload)
        if op_type == "reset-prefix-cache":
            return await self.reset_prefix_cache(job_id, payload)
        if op_type == "sleep-inference":
            return await self.sleep_inference(job_id, payload.get("level", 1))
        if op_type == "wake-inference":
            return await self.wake_inference(job_id, payload.get("tags"))
        raise ValueError(f"unknown operation_type {op_type!r}")

    async def sleep_training(self, job_id: int, body: dict[str, Any] | str | None = None):
        """Offload training state to CPU (sleep training workers).

        mode='all':       Offload everything (for training → inference transition)
        mode='non_lp':    Keep bf16 params on GPU, offload rest (before CUDA IPC sync)
        mode='lp_params': Offload bf16 params only (after CUDA IPC sync)
        """
        self._verify_job(job_id, "training")
        if isinstance(body, str):
            mode = body
        elif isinstance(body, dict):
            mode = str(body.get("mode", "all"))
        else:
            mode = "all"
        workers = self.training_workers
        if mode == "non_lp":
            results = await self._gather_training_refs(
                lambda: [w.offload_non_lp_states.remote() for w in workers], job_id=job_id
            )
        elif mode == "lp_params":
            results = await self._gather_training_refs(
                lambda: [w.offload_lp_params.remote() for w in workers], job_id=job_id
            )
        else:
            results = await self._gather_training_refs(
                lambda: [w.offload_to_cpu.remote() for w in workers], job_id=job_id
            )
        logger.info("Offload training (mode=%s): %s", mode, results)
        return {"job_id": job_id, "workers": results}

    async def wake_training(self, job_id: int, body: dict[str, Any] | None = None):
        """Reload all training state to GPU (wake training workers)."""
        self._verify_job(job_id, "training")
        workers = self.training_workers
        results = await self._gather_training_refs(
            lambda: [w.backload_to_gpu.remote() for w in workers], job_id=job_id
        )
        logger.info("Wake training: %s", results)
        return {"job_id": job_id, "workers": results}

    async def sleep_log_prob(self, job_id: int):
        """Offload the reference (log-prob) DeepSpeed engine to CPU.

        No-op when the log-prob engine is vLLM (those replicas are handled by
        sleep_inference) or when no separate log-prob job exists.
        """
        self._verify_job(job_id, "log_prob")
        workers = self.log_prob_workers
        if not workers:
            return {"job_id": job_id, "workers": []}
        loop = asyncio.get_running_loop()
        refs = [w.offload_to_cpu.remote() for w in workers]
        results = await asyncio.gather(*[loop.run_in_executor(None, ray.get, ref) for ref in refs])
        logger.info("Offload log_prob: %s", results)
        return {"job_id": job_id, "workers": results}

    async def wake_log_prob(self, job_id: int):
        """Reload the reference (log-prob) DeepSpeed engine to GPU.

        No-op when the log-prob engine is vLLM or no separate log-prob job
        exists (see sleep_log_prob).
        """
        self._verify_job(job_id, "log_prob")
        workers = self.log_prob_workers
        if not workers:
            return {"job_id": job_id, "workers": []}
        loop = asyncio.get_running_loop()
        refs = [w.backload_to_gpu.remote() for w in workers]
        results = await asyncio.gather(*[loop.run_in_executor(None, ray.get, ref) for ref in refs])
        logger.info("Wake log_prob: %s", results)
        return {"job_id": job_id, "workers": results}

    async def generate(self, job_id: int, request: dict[str, Any]) -> dict[str, Any]:
        request = GenerateRequest(**request)
        self._verify_job(job_id, "sampling")
        pool: ReplicaPool = self.sampling_pool
        # Strict routing keys group affinity on the prompt hash and balances
        # rollout groups across engines via round-robin.
        results = await pool.generate(
            request.prompts,
            request.sampling_params,
            strict=request.strict,
        )

        return {"job_id": job_id, "results": results}

    async def weight_sync(self, job_id: int, body: dict[str, Any]) -> dict[str, Any]:
        """Sync training model weights to the sampling engine.

        Matches Cortex's `weight_sync(job_id, source_sub_job_id, target_sub_job_ids)`;
        on-prem treats a sub_job_id as its plain job id (source == training, target == sampling).

        Uses NCCL for non-colocated mode (separate GPUs).  In colocated mode:
        - cuda_ipc=True: CUDA IPC (zero-copy, requires training weights on GPU)
        - cuda_ipc=False: CPU file path (slower, works when offloaded)

        The result proves the sync: ``sent_l2_sq`` is the sum of squares of the full tensors the trainer shipped,
        ``recv_l2_sq`` maps every sampler TP rank to the sum of squares of the full tensors it received (before vLLM
        shards, fuses or quantizes them), and ``checksum_match`` says whether all of them agree within
        ``checksum_rtol`` (see ``WEIGHT_CHECKSUM_RTOL``). A mismatch or a missing value is reported with
        ``checksum_error`` and logged, not raised: the sampler has already been written by then, so raising cannot
        restore its weights, and the caller decides whether a wrong-weights sampler should stop the run.
        """
        request = WeightSyncRequest(**body)
        training_job_id = request.source_sub_job_id
        sampling_job_id = request.target_sub_job_ids[0]
        self._verify_job(training_job_id, "training")
        self._verify_job(sampling_job_id, "sampling")

        workers = self.training_workers
        pool: ReplicaPool = self.sampling_pool
        # colocate is a server-launch property, never a per-call arg.
        colocate = self.colocate
        # Strategy comes from the training job (set at init); a non-None request value overrides it.
        training_job_info = self.jobs.get(training_job_id) or {}
        cuda_ipc = request.cuda_ipc if request.cuda_ipc is not None else training_job_info.get("cuda_ipc", False)
        low_memory = (
            request.low_memory if request.low_memory is not None else training_job_info.get("low_memory", False)
        )

        async with self._training_op_lock:
            self._verify_job(training_job_id, "training")
            self._verify_job(sampling_job_id, "sampling")
            self._raise_if_training_failed()
            if colocate:
                lp_pool = self.log_prob_pool
                if cuda_ipc:
                    if low_memory:
                        # Slower, memory-efficient path: stream one gathered param
                        # at a time so peak extra GPU memory is one full param per
                        # GPU instead of the whole model (avoids OOM on big models).
                        results = await self._sync_weights_cuda_ipc_low_mem(workers, pool, lp_pool)
                    else:
                        results = await self._sync_weights_cuda_ipc(workers, pool, lp_pool)
                else:
                    sync_path = training_job_info.get("sync_path", None)
                    assert sync_path is not None, f"sync_path is required for training job {training_job_id}"
                    results = await self._sync_weights_ipc(sync_path, workers, pool, lp_pool)
            else:
                results = await self._sync_weights_nccl(workers, pool)

        await self.arctic_rl_ray_server_state.reset_prefix_cache.remote(sampling_job_id)

        if results.get("checksum_match") is not True:
            logger.warning(
                "Weight sync from training job %s did not prove delivery: %s",
                training_job_id,
                results.get("checksum_error", "no checksum reported"),
            )
        return {"job_id": training_job_id, **results}

        # schedule = TransferSchedule.build(
        #     training_sharding="dp",
        #     training_gpus=len(workers),
        #     inference_replicas=pool.num_replicas,
        #     inference_tp=pool.tp_size,
        # )

        # sender_ranks = [g.sender_train_rank for g in schedule.groups]
        # sender_ips = await asyncio.gather(
        #     *[workers[r].get_ip.remote() for r in sender_ranks]
        # )
        # group_master_addrs = {g.group_id: ip for g, ip in zip(schedule.groups, sender_ips)}

        # if not self.weight_sync_ready:
        #     max_param = await workers[0].max_param_bytes.remote()
        #     bucket_size = max(max_param, _WEIGHT_SYNC_BUCKET_SIZE)
        #     self.weight_sync_bucket_size = bucket_size

        #     await asyncio.gather(
        #         *[
        #             workers[g.sender_train_rank].init_weight_sender.remote(
        #                 g,
        #                 schedule,
        #                 group_master_addrs[g.group_id],
        #                 _WEIGHT_SYNC_BASE_PORT,
        #                 bucket_size,
        #             )
        #             for g in schedule.groups
        #         ]
        #     )
        #     self.weight_sync_ready = True
        #     logger.info(
        #         "Weight sync initialized: %d training GPUs -> %d replicas (tp=%d), %d NCCL group(s); sender IPs=%s",
        #         len(workers),
        #         pool.num_replicas,
        #         pool.tp_size,
        #         len(schedule.groups),
        #         group_master_addrs,
        #     )

        # bucket_size = self.weight_sync_bucket_size

        # groups = [
        #     {
        #         "group_id": g.group_id,
        #         "master_addr": group_master_addrs[g.group_id],
        #         "master_port": _WEIGHT_SYNC_BASE_PORT,
        #         "world_size": g.world_size,
        #         "replica_ids": g.replica_ids,
        #     }
        #     for g in schedule.groups
        # ]

        # send_tasks = [workers[g.sender_train_rank].send_weights.remote() for g in schedule.groups]
        # receive_task = pool.sync_weights(
        #     groups=groups,
        #     bucket_size=bucket_size,
        # )

        # t0 = time.monotonic()
        # await asyncio.gather(receive_task, *send_tasks)
        # logger.info("Weight sync complete in %.3fs (%d group(s))", time.monotonic() - t0, len(schedule.groups))
        # return {"status": "ok"}

    def _disable_weight_norm(self, reason: str) -> dict[str, str]:
        """Turn the debug check off for the rest of the run and report why."""
        self._weight_norm_disabled = reason
        logger.warning("disabling weight_norm: %s", reason)
        return {"error_code": "weight_norm_unavailable", "error": reason}

    def _weight_norm_error(self, reason: str) -> dict[str, str]:
        logger.warning("weight norm unavailable: %s", reason)
        return {"error_code": "weight_norm_unavailable", "error": reason}

    async def _weight_norm_sample_and_train(self) -> dict[str, Any]:
        """One sampling + training norm read. Terminal outcomes carry ``error_code``; see ``weight_norm``.

        The sampling read runs outside ``_training_op_lock`` (a sleeping sampler must not block other training
        RPCs), and the training read takes the lock only for its own gather. The two reads are therefore not
        atomic with a concurrent ``weight_sync`` or training step; ``weight_norm`` retries once before treating a
        divergence between them as real.
        """
        pool = self.sampling_pool
        if getattr(pool, "tp_size", 1) > 1:
            return self._disable_weight_norm(
                "compute_weight_norm is exact only at tensor_parallel_size=1, and this "
                f"engine runs tensor_parallel_size={pool.tp_size}"
            )
        try:
            sampling = (await self._await_sampling_refs(lambda: [pool._workers[0].compute_weight_norm.remote()]))[0]
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._weight_norm_error(f"{type(exc).__name__}: {exc}")
        if sampling.get("disable"):
            reason = sampling.get("error") or sampling.get("error_code") or "weight norm returned no norm"
            return self._disable_weight_norm(str(reason))
        if sampling.get("error_code") or "norm" not in sampling:
            reason = sampling.get("error") or sampling.get("error_code") or "weight norm returned no norm"
            return self._weight_norm_error(str(reason))
        try:
            async with self._training_op_lock:
                training_results = await self._await_training_refs(
                    lambda: [worker.weight_norm.remote() for worker in self.training_workers]
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._weight_norm_error(f"{type(exc).__name__}: {exc}")
        if not training_results or "norm" not in training_results[0]:
            return self._weight_norm_error("weight norm returned no norm")
        training = training_results[0]
        return {
            "training_norm": training["norm"],
            "sampling_norm": sampling["norm"],
            "training_num_params": training["num_params"],
            "sampling_num_params": sampling["num_params"],
        }

    async def weight_norm(self, training_job_id: int, sampling_job_id: int) -> dict[str, Any]:
        """Global L2 weight norm of the training (DeepSpeed) and sampling (vLLM) engines.

        A debug check only: ``weight_sync``'s ``checksum_match`` is what verifies a sync. The sampling side walks
        vLLM's live parameters, which is exact only at ``tensor_parallel_size=1`` and for unquantized engines. A
        structural refusal, or a mismatch beyond ``_WEIGHT_NORM_RTOL`` that survives one retry (see
        ``_weight_norm_sample_and_train``), disables the check on this client and returns ``{error_code, error}``
        with no norm fields. A later call on this client returns that result and does not touch the workers. A
        sleeping sampler or a raised worker error is temporary: it returns the same shape and the next call tries
        again. Every training rank joins the ZeRO-3 gather; reading only rank 0 would leave the others blocked
        inside ``GatheredParameters``. A cancelled call still latches the training failure. A bad job id, or a call
        after training has already failed, does not disable the check.
        """
        if self._weight_norm_disabled is not None:
            return {"error_code": "weight_norm_unavailable", "error": self._weight_norm_disabled}
        try:
            self._verify_job(training_job_id, "training")
            self._verify_job(sampling_job_id, "sampling")
        except Exception as exc:
            return self._weight_norm_error(f"{type(exc).__name__}: {exc}")

        result = await self._weight_norm_sample_and_train()
        if "error_code" in result or _weight_norms_agree(result["training_norm"], result["sampling_norm"]):
            return result

        # A step or sync landing between the two (non-atomic) reads above can make them
        # diverge even though the engines agree. Re-read both before disabling the check.
        result = await self._weight_norm_sample_and_train()
        if "error_code" in result or _weight_norms_agree(result["training_norm"], result["sampling_norm"]):
            return result
        training_norm, sampling_norm = result["training_norm"], result["sampling_norm"]
        rel = abs(training_norm - sampling_norm) / max(abs(training_norm), abs(sampling_norm), 1e-30)
        return self._disable_weight_norm(
            f"weight norms diverge training={training_norm} sampling={sampling_norm} rel={rel:.2e}"
        )

    async def _sync_weights_cuda_ipc(self, workers, pool: ReplicaPool, lp_pool: ReplicaPool | None = None) -> dict:
        """Colocated weight sync via CUDA IPC (zero-copy, same GPU)."""
        from arctic_platform.common.utils.weight_sync import sync_weights_cuda_ipc

        async def _wake(tags, **kwargs):
            await self.arctic_rl_ray_server_state.wake_inference.remote(tags=tags, **kwargs)

        return await sync_weights_cuda_ipc(workers, pool, lp_pool, wake_inference=_wake)

    async def _sync_weights_cuda_ipc_low_mem(
        self, workers, pool: ReplicaPool, lp_pool: ReplicaPool | None = None
    ) -> dict:
        """Memory-efficient (slower) colocated weight sync via CUDA IPC."""
        from arctic_platform.common.utils.weight_sync import sync_weights_cuda_ipc_low_mem

        async def _wake(tags, **kwargs):
            await self.arctic_rl_ray_server_state.wake_inference.remote(tags=tags, **kwargs)

        return await sync_weights_cuda_ipc_low_mem(workers, pool, lp_pool, wake_inference=_wake)

    async def _sync_weights_ipc(
        self, sync_path: str, workers, pool: ReplicaPool, lp_pool: ReplicaPool | None = None
    ) -> dict:
        """Colocated weight sync via CPU file."""
        from arctic_platform.common.utils.weight_sync import sync_weights_cpu_file

        async def _wake(tags, **kwargs):
            await self.arctic_rl_ray_server_state.wake_inference.remote(tags=tags, **kwargs)

        return await sync_weights_cpu_file(sync_path, workers, pool, lp_pool, wake_inference=_wake)

    async def _sync_weights_nccl(self, workers, pool: ReplicaPool) -> dict:
        """Non-colocated weight sync via NCCL (original path)."""
        await self.arctic_rl_ray_server_state.wake_inference.remote()
        schedule = _transfer_schedule_cls().build(
            training_sharding="dp",
            training_gpus=len(workers),
            inference_replicas=pool.num_replicas,
            inference_tp=pool.tp_size,
        )
        sender_ranks = [g.sender_train_rank for g in schedule.groups]
        sender_ips = await self._await_training_refs(lambda: [workers[r].get_ip.remote() for r in sender_ranks])
        group_master_addrs = {g.group_id: ip for g, ip in zip(schedule.groups, sender_ips)}

        if not self.weight_sync_ready:
            max_param = (await self._await_training_refs(lambda: [workers[0].max_param_bytes.remote()]))[0]
            bucket_size = max(max_param, _WEIGHT_SYNC_BUCKET_SIZE)
            self.weight_sync_bucket_size = bucket_size

            await self._await_training_refs(
                lambda: [
                    workers[g.sender_train_rank].init_weight_sender.remote(
                        g,
                        schedule,
                        group_master_addrs[g.group_id],
                        _WEIGHT_SYNC_BASE_PORT,
                        bucket_size,
                    )
                    for g in schedule.groups
                ]
            )
            self.weight_sync_ready = True
            logger.info(
                "Weight sync initialized: %d training GPUs -> %d replicas (tp=%d), %d NCCL group(s); sender IPs=%s",
                len(workers),
                pool.num_replicas,
                pool.tp_size,
                len(schedule.groups),
                group_master_addrs,
            )

        bucket_size = self.weight_sync_bucket_size

        groups = [
            {
                "group_id": g.group_id,
                "master_addr": group_master_addrs[g.group_id],
                "master_port": _WEIGHT_SYNC_BASE_PORT,
                "world_size": g.world_size,
                "replica_ids": g.replica_ids,
            }
            for g in schedule.groups
        ]

        # One sender rank per NCCL group (as assigned by TransferSchedule).
        # Broadcasting send_weights from every DP rank breaks the intended
        # topology and can hang / duplicate / corrupt transfers for
        # non-colocated runs.
        send_tasks = [workers[g.sender_train_rank].send_weights.remote() for g in schedule.groups]
        receive_task = pool.sync_weights(
            groups=groups,
            bucket_size=bucket_size,
        )

        t0 = time.monotonic()
        # Send and receive run together. A training-send failure latches the
        # workers. A sampler-side receive error cancels any send still running,
        # which latches as well.
        training_await = asyncio.ensure_future(self._await_training_refs(lambda: send_tasks, check_failed=False))
        sampling_await = asyncio.ensure_future(self._await_sampling_refs(lambda: [receive_task]))
        try:
            done, _pending = await asyncio.wait({training_await, sampling_await}, return_when=asyncio.FIRST_EXCEPTION)
            sampling_error = _finished_task_error(sampling_await) if sampling_await in done else None
            training_error = _finished_task_error(training_await) if training_await in done else None
            if training_error is not None:
                if not sampling_await.done():
                    sampling_await.cancel()
                raise training_error
            if sampling_error is not None:
                if not training_await.done():
                    training_await.cancel()
                    try:
                        await training_await
                    except (asyncio.CancelledError, Exception):
                        pass
                raise sampling_error
            send_results = await training_await
            (pool_response,) = await sampling_await
        finally:
            for pending_await in (training_await, sampling_await):
                if not pending_await.done():
                    pending_await.cancel()
        logger.info("Weight sync complete in %.3fs (%d group(s))", time.monotonic() - t0, len(schedule.groups))
        from arctic_platform.common.utils.weight_sync import received_checksums
        from arctic_platform.common.weight_checksum import compare_weight_checksums

        workers_results = pool_response.get("workers", [])
        checksum = compare_weight_checksums(
            {
                f"training rank {g.sender_train_rank}": r.get("sent_l2_sq")
                for g, r in zip(schedule.groups, send_results)
            },
            received_checksums([f"sampling replica {i}" for i in range(len(workers_results))], workers_results),
        )
        return {"status": "ok", **checksum}

    async def log_probs(self, job_id: int, request: dict[str, Any]) -> dict[str, Any]:
        self._verify_job(job_id, "log_prob")
        request = LogProbsRequest(**request)
        info = self.jobs[job_id]

        if request.completions is not None:
            full_texts = [p + c for p, c in zip(request.prompts, request.completions)]
        else:
            full_texts = request.prompts

        if info.get("engine") == "deepspeed":
            sp_size = resolve_parallelism_degree(info.get("sp_size"), "sp_size")
            if sp_size > 1:
                raise ValueError(
                    "log_probs does not support sequence-parallel DeepSpeed jobs; use forward with "
                    "loss_fn='grpo', post=['compute_logprobs'], and the supported token-mean GRPO payload; "
                    "pure log-probability forward requests are not supported"
                )
            tokenizer = self.log_prob_tokenizer
            encoded = tokenizer(full_texts, return_tensors="pt", padding=True)
            workers = self.log_prob_workers
            # Wrap the encoded batch as the {"batch","meta","processing"} payload unpack_batch expects (the same
            # shape fwd_no_grad sends), split it across DP workers, and forward each dict shard.
            # balance_batch false keeps request order; torch.cat does not undo a reorder.
            wrapper = dict(batch=dict(encoded), meta={"balance_batch": False}, processing={})
            shards, _ = ray_split_batch(wrapper, len(workers), sp_size=sp_size)
            raw = await asyncio.gather(*[w.compute_log_probs.remote(s) for w, s in zip(workers, shards)])
            results = torch.cat([r.cpu() for r in raw], dim=0)
        else:
            pool: ReplicaPool = self.log_prob_pool
            results = await pool.generate(
                full_texts,
                {"max_tokens": 1, "temperature": 0, "prompt_logprobs": request.top_k},
            )

        return {"job_id": job_id, "results": results}

    async def status(self):
        return {
            "training_gpus": self.training_gpus,
            "sampling_gpus": self.sampling_gpus,
            "log_prob_gpus": self.log_prob_gpus,
            "jobs": {jid: info for jid, info in self.jobs.items()},
        }

    async def get_job_status(self, job_id: int):
        info = self.jobs.get(job_id)
        if info is None:
            raise ValueError(f"Job {job_id} not found")
        return info


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
