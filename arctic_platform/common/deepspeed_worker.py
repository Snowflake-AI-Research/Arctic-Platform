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

"""DeepSpeed Ray worker actor used by the on-prem RL server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import numbers
import os
import socket
import time
from copy import deepcopy
from types import MappingProxyType
from types import SimpleNamespace
from typing import Any
from typing import Callable
from typing import Mapping

import deepspeed
import ray
import torch
import torch.distributed as dist
from deepspeed.accelerator import get_accelerator

from arctic_platform.common.call_plan import CALL_PLAN_KEY
from arctic_platform.common.call_plan import CallPlanSettings
from arctic_platform.common.call_plan import call_budget
from arctic_platform.common.call_plan import plan_request_calls
from arctic_platform.common.call_plan import require_unpacked_request
from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
from arctic_platform.common.deepspeed_engine import apply_default_grad_accum_dtype
from arctic_platform.common.deepspeed_engine import build_deepspeed_config
from arctic_platform.common.deepspeed_engine import initialize_training_engine
from arctic_platform.common.packing import prefix_sharing_alignment
from arctic_platform.common.packing import require_bottom_right_causal_flash
from arctic_platform.common.packing import require_prefix_continuation
from arctic_platform.common.ray_cluster import primary_ip
from arctic_platform.common.utils import combine_metric_microbatches
from arctic_platform.common.utils import dp_sp_world_size
from arctic_platform.common.utils import log_dp_shard_tokens
from arctic_platform.common.utils import merge_dict_shards
from arctic_platform.common.utils import sp_size_from_job_config
from arctic_platform.common.utils import split_dict
from arctic_platform.common.utils import unpack_batch
from arctic_platform.common.utils.batch import contains_media
from arctic_platform.common.utils.bf16_zero_norm import is_bf16_zero_norm_assert
from arctic_platform.common.utils.debug import enable_full_determinism
from arctic_platform.common.utils.debug import legacy_determinism_worker_env
from arctic_platform.common.utils.debug import pr0
from arctic_platform.common.utils.debug import see_memory_usage
from arctic_platform.common.weight_checksum import tensor_l2_sq
from arctic_platform.debug.training import maybe_cleanup_router_replay_on_failure
from arctic_platform.debug.training import maybe_configure_router_replay_trace
from arctic_platform.debug.training import maybe_finish_router_replay_after_destroy
from arctic_platform.debug.weight_sync import maybe_annotate_weight_sync_result
from arctic_platform.debug.weight_sync import maybe_configure_broadcast_training
from arctic_platform.debug.weight_sync import maybe_observe_weight_send
from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model import ds_worker_dense_model_spec
from arctic_platform.model import ds_worker_moe_model_spec
from arctic_platform.model import preserve_fp8_params_through_ds_cast
from arctic_platform.model.debug import configure_fp32_precision
from arctic_platform.model.debug import configure_full_determinism
from arctic_platform.model.debug import configure_matmul_precision
from arctic_platform.model.debug import determinism_worker_env
from arctic_platform.model.debug import full_determinism_enabled
from arctic_platform.model.debug import maybe_partial_determinism_support
from arctic_platform.model.debug import resolve_seed
from arctic_platform.model.implementations.debug.gpu_memory import gpu_memory_debug_config
from arctic_platform.model.implementations.gpu.sp.utils import run_sequence_parallel_grpo
from arctic_platform.model.implementations.gpu.sp.utils import validate_sequence_parallel_microbatches
from arctic_platform.model.implementations.gpu.sp.utils import verify_sequence_parallel_reduction

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request / response models (mirrors dss-platform sftp_server)
# ---------------------------------------------------------------------------

ENABLE_TIMERS = False
if ENABLE_TIMERS:
    from arctic_platform.common.utils.debug import SynchronizedWallClockTimerSimple

    timers = SynchronizedWallClockTimerSimple(wall_clock_breakdown=True)
else:
    from arctic_platform.common.utils.debug import SynchronizedWallClockTimerSimpleDummy

    timers = SynchronizedWallClockTimerSimpleDummy(wall_clock_breakdown=True)


# ---------------------------------------------------------------------------
# DeepSpeed training actor
# ---------------------------------------------------------------------------


_SP_PLANNED_MODEL_TYPES = frozenset({"qwen3"})
_SP_PLANNED_ATTN_IMPLEMENTATIONS = frozenset({"flash_attention_2", "flash_attention_3"})


def _prefix_sharing_flag(ds_worker_config: dict) -> bool:
    value = ds_worker_config.get("prefix_sharing", False)
    if not isinstance(value, bool):
        raise ValueError(f"ds_worker_config.prefix_sharing must be a bool, got {value!r}")
    return value


class _BackwardWatch:
    started = False
    boundary_lowered = False


@contextlib.contextmanager
def _watch_backward(engine):
    """Yield an object that records, inside the block, the first ``engine.backward`` call and any boundary lowering.

    ``started`` turns True when ``engine.backward`` is first called; ``boundary_lowered`` when
    ``engine.set_gradient_accumulation_boundary(False)`` is. The gradient-accumulation loops run their backwards
    inside ``run_pipeline``, ``run_sft_pipeline``, ``apply_packed_loss_reduction`` and the sequence-parallel adapter;
    watching the engine tells whether any gradient has started to accumulate, and whether the boundary flag needs
    putting back, wherever the failure came from.
    """
    watch = _BackwardWatch()
    names = [name for name in ("backward", "set_gradient_accumulation_boundary") if hasattr(engine, name)]
    originals = {name: getattr(engine, name) for name in names}
    had_own = {name: name in vars(engine) for name in names}

    def watched_backward(*args, **kwargs):
        watch.started = True
        return originals["backward"](*args, **kwargs)

    def watched_boundary(value, *args, **kwargs):
        if not value:
            watch.boundary_lowered = True
        return originals["set_gradient_accumulation_boundary"](value, *args, **kwargs)

    if "backward" in names:
        engine.backward = watched_backward
    if "set_gradient_accumulation_boundary" in names:
        engine.set_gradient_accumulation_boundary = watched_boundary
    try:
        yield watch
    finally:
        for name in names:
            if had_own[name]:
                setattr(engine, name, originals[name])
            else:
                delattr(engine, name)


def _job_max_tokens_per_mb(job_config: dict) -> Any:
    """The job's ``mb_spec.max_tokens_per_mb`` (training config first, then worker config), or ``None``.

    Returned as configured: ``CallPlanSettings`` refuses one that is not a whole positive number rather than
    planning with a truncated budget.
    """
    for block in (job_config.get("training_config"), job_config.get("ds_worker_config")):
        budget = ((block or {}).get("mb_spec") or {}).get("max_tokens_per_mb")
        if budget is not None:
            return budget
    return None


async def spawn_and_initialize_workers(gpus, master_port, config_dict, actor_options):
    """Create DeepSpeed ranks and initialize them. Destroy every spawned actor if any step fails.

    ``actor_options(rank)`` is the kwargs for ``DeepSpeedWorker.options``. Rank 0's host is the
    distributed rendezvous master so off-node ranks do not hang on their own localhost. Returns the
    workers and whether their model applies vocabulary action masks; every rank loads the same model.
    """
    training_config = config_dict.get("training_config") or {}
    if config_dict.get("full_determinism", False):
        worker_env = legacy_determinism_worker_env(config_dict.get("seed", 42))
    elif full_determinism_enabled(training_config):
        worker_env = determinism_worker_env(training_config, resolve_seed(config_dict.get("seed"), training_config))
    else:
        worker_env = {}
    workers = []
    try:
        for rank in range(gpus):
            options = actor_options(rank)
            if worker_env:
                options = deepcopy(options)
                options.setdefault("runtime_env", {}).setdefault("env_vars", {}).update(worker_env)
            workers.append(DeepSpeedWorker.options(**options).remote(rank, gpus, master_port))
        master_addr = await workers[0].get_ip.remote()
        await asyncio.gather(*[w.initialize.remote(master_addr, config_dict) for w in workers])
        applies_action_masks = await workers[0].applies_action_masks.remote()
    except Exception:
        await asyncio.gather(*[w.destroy.remote() for w in workers], return_exceptions=True)
        raise
    return workers, applies_action_masks


def _configure_training_debug(job_config: dict, rank: int) -> dict:
    training_config = job_config.get("training_config") or {}
    if job_config.get("full_determinism", False):
        enable_full_determinism(seed=job_config.get("seed", 42))
    elif full_determinism_enabled(training_config):
        from transformers.trainer_utils import set_seed

        configure_full_determinism(training_config)
        seed = resolve_seed(job_config.get("seed"), training_config)
        assert seed is not None
        set_seed(seed + rank)
    configure_matmul_precision(training_config)
    configure_fp32_precision(training_config)
    return training_config


@ray.remote
class DeepSpeedWorker:
    """Single-GPU worker for DeepSpeed training."""

    # The job's ``CallPlanSettings`` fields other than the engine's gradient accumulation steps.
    _call_plan: Mapping = MappingProxyType({})
    # Set once a failed request's backward has started: its gradients are partial, so no later backward or step may
    # run on this engine.
    _accumulation_broken: str | None = None
    # True when this sequence-parallel job runs the server's planned calls through Ulysses attention.
    _sp_planned: bool = False

    def __init__(self, rank: int, world_size: int, master_port: int):
        self.rank = rank
        self.world_size = world_size
        self.my_addr = socket.gethostname()
        self.master_addr = primary_ip()
        self.master_port = master_port
        self.engine = None
        self._gpu_mem_preallocation = None
        self.sp_size = 1
        self.sp_group = None
        self.sp_rank = 0
        self.mpu = None
        self.ep_group = None
        self._weight_sender = None
        self._on_gpu = True

    def get_ip(self) -> str:
        return self.my_addr

    @maybe_cleanup_router_replay_on_failure(runtime=True)
    def initialize(self, master_addr: str, job_config: dict) -> bool:
        self.master_addr = master_addr
        os.environ.update(
            {
                "RANK": str(self.rank),
                "LOCAL_RANK": "0",
                "WORLD_SIZE": str(self.world_size),
                "MASTER_ADDR": self.master_addr,
                "MASTER_PORT": str(self.master_port),
            }
        )

        training_config = _configure_training_debug(job_config, self.rank)

        # aws-ofi-nccl generates a per-process topology and hands it to NCCL by setting NCCL_TOPO_FILE to a
        # /proc/self/fd/<N> path (an in-memory fd). That handle is only valid in the process that created it: once
        # inherited by a child, fd <N> resolves to an unrelated file, and because the plugin skips regenerating when
        # NCCL_TOPO_FILE is already set, NCCL loads a bogus topology and the multi-rank rendezvous deadlocks. This
        # worker has not run OFI yet, so any value present here is necessarily inherited and stale -- drop it.
        #
        # Dropping it does NOT cost performance: the plugin sets NCCL_TOPO_FILE only as an in-process mechanism to
        # pass its generated topology to NCCL, and it regenerates that topology during OFI init whenever the var is
        # unset. So popping the stale handle simply makes the plugin produce a fresh, correct, platform-optimal
        # topology for this process -- exactly what happens on a clean first init -- instead of reusing a poisoned
        # one. The narrow /proc/self/fd/ check also leaves an admin-provided static topology path untouched.
        topo_file = os.environ.get("NCCL_TOPO_FILE", "")
        if topo_file.startswith("/proc/self/fd/"):
            logger.warning(f"dropping inherited stale NCCL_TOPO_FILE={topo_file}; OFI will regenerate per-process")
            os.environ.pop("NCCL_TOPO_FILE", None)

        deepspeed.init_distributed()

        model_name = job_config["model_name"]
        ds_config = deepcopy(job_config.get("ds_config") or {})
        self.job_type = job_config.get("job_type")
        pr0(f"{self.job_type=} {job_config=}")
        pr0(f"ds_worker[before_modify]: {self.job_type=} {ds_config=}")

        ds_worker_config = deepcopy(job_config.get("ds_worker_config") or {})
        ds_worker_config["world_size"] = self.world_size
        if ds_worker_config.get("sp_size") is not None:
            if (
                ds_worker_config.get("sequence_parallel") is not None
                and ds_worker_config["sequence_parallel"] != ds_worker_config["sp_size"]
            ):
                raise ValueError("worker sp_size conflicts with sequence_parallel")
            ds_worker_config["sequence_parallel"] = ds_worker_config["sp_size"]
        self.ds_worker_config = ds_worker_config
        self.sp_size = sp_size_from_job_config({**job_config, "ds_worker_config": ds_worker_config})
        if self.job_type == "log_prob" and self.sp_size > 1:
            raise ValueError("Sequence-parallel log_prob jobs are not supported by the forward-only DeepSpeed engine")

        # Build the DeepSpeed config per job type. Training engines get an
        # optimizer; the reference/log-prob engine is forward-only and is
        # configured from log_prob_config with no optimizer state.
        if self.job_type == "log_prob":
            log_prob_config = job_config.get("log_prob_config") or {}
            ds_config = self.ds_inference_config(log_prob_config, ds_worker_config)
            self._has_optimizer = False
        else:
            ds_config = self.ds_training_config(job_config, ds_config, ds_worker_config)
            self._has_optimizer = True

        pr0(f"ds_worker[after_modify]: {self.job_type=} {ds_config=} {ds_worker_config=}")

        debug_config = job_config.get("training_config")
        debug = gpu_memory_debug_config(debug_config if debug_config is not None else ds_worker_config)
        ep_size = int(ds_worker_config.get("ep_size", 1))
        self._expert_parallel = ep_size > 1
        if ep_size > 1:
            spec = ds_worker_moe_model_spec(model_name, {**ds_worker_config, "debug": debug})
        else:
            model_provider = ds_worker_config.get("model_provider", "huggingface")
            if model_provider not in {"huggingface", "liger"}:
                raise ValueError(f"on-prem dense training does not support model_provider={model_provider!r}")
            spec = ds_worker_dense_model_spec(
                model_name,
                ds_worker_config,
                dtype=str(job_config.get("dtype") or "bfloat16"),
                sequence_parallel=self.sp_size,
                debug=debug,
            )
        if spec.parallelism.sequence_parallel != self.sp_size:
            raise ValueError("worker sp_size disagrees with the resolved ModelSpec")
        if not job_config.get("full_determinism", False) and full_determinism_enabled(training_config):
            maybe_partial_determinism_support(model_name, spec.attn_implementation, training_config)
        parallel_groups = self._setup_model_parallel_groups(spec, ds_config, ds_worker_config)
        if self.sp_size > 1:
            self._sp_planned = self._register_planned_sequence_parallel(spec, ds_worker_config)
        loaded = (
            build_model(spec, parallel_groups=parallel_groups) if parallel_groups is not None else build_model(spec)
        )
        model = loaded.model
        from arctic_platform.common.packing import media_spec_for

        model_type = getattr(getattr(model, "config", None), "model_type", "")
        self._text_only_media_guard = (
            self._has_optimizer
            and not bool(ds_worker_config.get("media_job", False))
            and media_spec_for(model_type) is not None
        )
        self._gpu_mem_preallocation = getattr(model, "_arctic_gpu_mem_preallocation", None)

        zorro_train_enable = ds_worker_config.get("zorro_train_enable", False)
        self.dedup_actor_model_once_patcher = getattr(model, "_arctic_zorro_once_patcher", None)
        self._call_plan = {
            "max_tokens_per_mb": _job_max_tokens_per_mb(job_config),
            "sequence_parallel_size": self.sp_size,
        }
        if _prefix_sharing_flag(ds_worker_config):
            if zorro_train_enable:
                raise ValueError("prefix_sharing replaces zorro_train_enable; set only one of them")
            require_prefix_continuation(model)
            require_bottom_right_causal_flash(model)
            if self.sp_size > 1:
                raise ValueError("prefix_sharing is not supported with sp_size > 1 yet")
            prefix_chunk, min_shared = prefix_sharing_alignment(model)
            self._call_plan.update(prefix_sharing=True, prefix_chunk=prefix_chunk, min_shared=min_shared)
        CallPlanSettings(**self._call_plan)  # a bad budget fails the load, not every later request

        if self._has_optimizer:
            engine_spec = TrainingEngineSpec.from_deepspeed_config(
                ds_config,
                dtype=str(job_config.get("dtype") or "bfloat16"),
                world_size=self.world_size,
                sequence_parallel=self.sp_size,
                seed=job_config.get("seed"),
            )
            ds_config = build_deepspeed_config(engine_spec)
            self.engine, _, self.optimizer_choice = initialize_training_engine(
                model,
                ds_config,
                optimizer=engine_spec.optimizer,
                ep_size=ep_size,
                mpu=self.mpu,
                model_path=model_name,
                rank=self.rank,
                adam_w_mode=engine_spec.adam_w_mode,
                media_job=bool(ds_worker_config.get("media_job", False)),
            )
        else:
            # Forward-only/log-prob remains a separate no-optimizer contract.
            if ep_size > 1:
                preserve_fp8_params_through_ds_cast(model)
            init_kwargs = {"mpu": self.mpu} if self.mpu is not None else {}
            ds_config = maybe_configure_broadcast_training(ds_config)
            ds_config = maybe_configure_router_replay_trace(ds_config, model, self.rank)
            self.engine, _, _, _ = deepspeed.initialize(model=model, config=ds_config, **init_kwargs)
        self._device = get_accelerator().device_name(self.engine.local_rank)

        gpu_id = torch.cuda.current_device()
        gpu_uuid = torch.cuda.get_device_properties(gpu_id).uuid
        logger.info("Rank %d initialized on GPU %d (uuid=%s, device=%s)", self.rank, gpu_id, gpu_uuid, self._device)
        self.cpu_device = torch.device("cpu")

        pr0(
            "ds_worker[after_initialize]:"
            f" {self.job_type=} {self.engine.global_steps=} {zorro_train_enable=} {model_name=}"
        )

        return True

    def _register_planned_sequence_parallel(self, spec: ModelSpec, ds_worker_config: dict) -> bool:
        """Register Ulysses attention on this job's SP groups when it can run the server's planned calls.

        Planned calls need a dense Qwen3 through the Hugging Face provider with flash attention, unshared calls and no
        ZoRRo. Any other sequence-parallel job keeps the model-specific route (``_forward_sequence_parallel``) and the
        server plans none of its calls. Must run after ``_setup_model_parallel_groups`` and before the model loads.
        """
        from transformers import AutoConfig

        from arctic_platform.model.parallel.groups import register_hf_ulysses

        if self._expert_parallel or ds_worker_config.get("model_provider", "huggingface") != "huggingface":
            return False
        if spec.patches.liger or spec.attn_implementation not in _SP_PLANNED_ATTN_IMPLEMENTATIONS:
            return False
        config = AutoConfig.from_pretrained(spec.model_path_or_name).get_text_config()
        if config.model_type not in _SP_PLANNED_MODEL_TYPES:
            return False
        if ds_worker_config.get("zorro_train_enable", False):
            return False
        if _prefix_sharing_flag(ds_worker_config):
            raise ValueError(
                f"prefix_sharing does not support sequence parallelism (sp_size={self.sp_size}) yet; "
                "Ulysses attention cannot continue a shared prefix"
            )
        register_hf_ulysses(
            SimpleNamespace(config=config),
            core_attn_implementation=spec.attn_implementation,
            sp_size=self.sp_size,
            micro_batch_size=1,
        )
        return True

    def call_plan_settings(self) -> CallPlanSettings | None:
        """What the server needs to plan this job's model calls; the same on every rank.

        ``None`` for a sequence-parallel job that does not run planned calls.
        """
        if self.sp_size > 1 and not self._sp_planned:
            return None
        return self._planned_call_settings()

    def _planned_call_settings(self) -> CallPlanSettings:
        return CallPlanSettings(
            gradient_accumulation_steps=int(self.engine.gradient_accumulation_steps()), **self._call_plan
        )

    def get_sequence_parallel_info(self) -> dict:
        """Return the initialized rank's actual ordered SP membership for batch routing."""
        if self.engine is None or not dist.is_initialized():
            raise RuntimeError("sequence-parallel routing requires an initialized worker")
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if (rank, world_size) != (self.rank, self.world_size):
            raise RuntimeError("worker rank/world size disagrees with its process group")
        if self.sp_size > 1:
            if self.sp_group is None:
                raise RuntimeError("sequence-parallel worker has no SP group")
            ranks = list(dist.get_process_group_ranks(self.sp_group))
            size, sp_rank = dist.get_world_size(self.sp_group), dist.get_rank(self.sp_group)
        else:
            ranks, size, sp_rank = [rank], 1, 0
        if (
            size != self.sp_size
            or sp_rank != self.sp_rank
            or len(ranks) != size
            or len(set(ranks)) != size
            or not 0 <= sp_rank < size
            or ranks[sp_rank] != rank
            or any(not 0 <= peer < world_size for peer in ranks)
        ):
            raise RuntimeError("sequence-parallel membership disagrees with the initialized worker")
        return {"rank": rank, "world_size": world_size, "sp_size": size, "sp_rank": sp_rank, "sp_ranks": ranks}

    def _setup_model_parallel_groups(self, spec: ModelSpec, ds_config: dict, worker_config: dict):
        from arctic_platform.model.parallel.groups import expert_parallel_group
        from arctic_platform.model.parallel.groups import setup_parallel_groups
        from arctic_platform.model.parallel.validation import validate_expert_parallel

        ep_size = spec.parallelism.expert_parallel
        sp_size = spec.parallelism.sequence_parallel
        if ep_size > 1 and sp_size > 1:
            raise ValueError("SP GRPO currently requires ep_size=1; EP>1 gradient parity is not established")
        if sp_size > 1 and (ds_config.get("zero_optimization") or {}).get("stage") != 2:
            raise ValueError("SP GRPO requires ZeRO stage 2 before model initialization")
        self.mpu, self.sp_group, self.sp_rank, self.ep_group = None, None, 0, None
        if ep_size == sp_size == 1:
            return None
        validate_expert_parallel(
            ep_size, self.world_size, zero_stage=(ds_config.get("zero_optimization") or {}).get("stage")
        )
        dp_sp_world_size(self.world_size, sp_size)
        gpus_per_node = None
        if sp_size > 1:
            if ds_config.get("sequence_parallel_size", sp_size) != sp_size:
                raise ValueError("ds_config.sequence_parallel_size disagrees with worker sp_size")
            # Ray can expose one device per actor. Derive rank placement from all participating hosts.
            hosts = [None] * self.world_size
            dist.all_gather_object(hosts, socket.gethostname())
            if any(not isinstance(host, str) or not host for host in hosts):
                raise ValueError("incomplete training-rank host placement")
            counts = {host: hosts.count(host) for host in hosts}
            if len(set(counts.values())) != 1:
                raise ValueError("sequence parallelism requires uniform training ranks per host")
            gpus_per_node = next(iter(counts.values()))
            blocks = [hosts[start : start + gpus_per_node] for start in range(0, len(hosts), gpus_per_node)]
            if any(len(set(block)) != 1 for block in blocks):
                raise ValueError("sequence parallelism requires contiguous training-rank host blocks")
            ds_config["sequence_parallel_size"] = sp_size
        groups = setup_parallel_groups(
            sp_size,
            ep_size,
            world_size=self.world_size,
            gpus_per_node=gpus_per_node,
            **({"ep_group_layout": worker_config["ep_group_layout"]} if "ep_group_layout" in worker_config else {}),
        )
        self.mpu, self.sp_group, _, self.sp_rank = groups
        self.ep_group = expert_parallel_group(ep_size) if ep_size > 1 else None
        return {"ep_group": self.ep_group, "sp_group": self.sp_group}

    def ds_training_config(self, job_config: dict, ds_config: dict, ds_worker_config: dict) -> dict:
        """Build the DeepSpeed config for a trainable engine (with optimizer).

        Prefer the high-level training_config when provided (the framework sends
        training_config and the server owns the DeepSpeed details); otherwise
        fall back to a default AdamW optimizer.
        """
        training_config = job_config.get("training_config")
        if training_config is not None:
            opt_cfg = training_config.get("optimizer", {})
            betas = opt_cfg.get("betas")
            if betas is None:
                betas = [opt_cfg.get("beta1", 0.9), opt_cfg.get("beta2", 0.999)]
            # Forward DeepSpeed-recognized AdamW knobs (torch_adam selects
            # torch.optim.AdamW instead of FusedAdam — required for Axolotl
            # adamw_torch parity).
            opt_params: dict[str, Any] = {
                "lr": opt_cfg.get("lr", 1e-5),
                "betas": list(betas),
                "eps": opt_cfg.get("eps", 1e-8),
                "weight_decay": opt_cfg.get("weight_decay", 0.0),
            }
            if opt_cfg.get("torch_adam"):
                opt_params["torch_adam"] = True
            if "adam_w_mode" in opt_cfg:
                opt_params["adam_w_mode"] = opt_cfg["adam_w_mode"]
            ds_config["optimizer"] = {
                "type": "AdamW",
                "params": opt_params,
            }
            if "gradient_accumulation_steps" in training_config:
                ds_config["gradient_accumulation_steps"] = training_config["gradient_accumulation_steps"]
            # Prefer explicit optimizer.gradient_clipping; accept top-level alias.
            if "gradient_clipping" in opt_cfg:
                ds_config["gradient_clipping"] = opt_cfg["gradient_clipping"]
            elif "gradient_clipping" in training_config:
                ds_config["gradient_clipping"] = training_config["gradient_clipping"]
            elif "max_grad_norm" in opt_cfg:
                ds_config["gradient_clipping"] = opt_cfg["max_grad_norm"]

            sched_cfg = training_config.get("lr_scheduler", None)
            horizon = training_config.get("training_horizon", 0)
            if sched_cfg is not None and horizon > 0:
                lr = opt_cfg.get("lr", 1e-5)
                # DeepSpeed's WarmupLR/WarmupCosineLR require warmup_num_steps to
                # be an integer; warmup_ratio * horizon (or an explicit fractional
                # warmup_steps override) is generally fractional.
                if "warmup_steps" in sched_cfg:
                    warmup_steps = round(float(sched_cfg["warmup_steps"]))
                else:
                    warmup_steps = round(sched_cfg.get("warmup_ratio", 0.0) * horizon)
                if sched_cfg.get("type", "constant") == "cosine":
                    ds_config["scheduler"] = {
                        "type": "WarmupCosineLR",
                        "params": {
                            "total_num_steps": horizon,
                            "warmup_num_steps": warmup_steps,
                            "warmup_min_ratio": 0.0,
                            "cos_min_ratio": sched_cfg.get("min_lr_ratio") or 0.0,
                            "warmup_type": "linear",
                        },
                    }
                elif warmup_steps > 0:
                    ds_config["scheduler"] = {
                        "type": "WarmupLR",
                        "params": {
                            "warmup_min_lr": 0.0,
                            "warmup_max_lr": lr,
                            "warmup_num_steps": warmup_steps,
                            "warmup_type": "linear",
                        },
                    }
                else:
                    # No LR scheduler, use constant LR
                    pass

        # Set reasonable defaults as fallbacks
        ds_config.setdefault("train_micro_batch_size_per_gpu", 1)
        fp16_on = bool((ds_config.get("fp16") or {}).get("enabled"))
        if not fp16_on:
            ds_config.setdefault("bf16", {"enabled": True})
        ds_config.setdefault(
            "optimizer",
            {
                "type": "AdamW",
                "params": {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8},
            },
        )
        ds_config.setdefault("torch_autocast", {"enabled": True, "dtype": "bfloat16"})
        ds_config.setdefault("communication_data_type", "fp32")
        apply_default_grad_accum_dtype(ds_config)

        return ds_config

    def ds_inference_config(self, log_prob_config: dict, ds_worker_config: dict) -> dict:
        """Build a forward-only DeepSpeed config (no optimizer state).

        Used for the reference / log-prob engine. Keeps ZeRO param sharding
        (stage + offload_param) and bf16, but omits the optimizer, gradient
        accumulation, gradient clipping, train_batch_size, and any
        offload_optimizer so DeepSpeed allocates no optimizer state.
        """
        src = dict(log_prob_config or {})
        zero = dict(src.get("zero_optimization", {}) or {})
        zero.pop("offload_optimizer", None)

        cfg: dict = {
            "train_micro_batch_size_per_gpu": src.get("train_micro_batch_size_per_gpu", 1),
        }
        if zero:
            cfg["zero_optimization"] = zero
        if "sequence_parallel_size" in src:
            cfg["sequence_parallel_size"] = src["sequence_parallel_size"]
        if ds_worker_config.get("use_autocast", False):
            cfg["torch_autocast"] = {"enabled": True, "dtype": "bfloat16"}
        cfg["bf16"] = {"enabled": True}
        return cfg

    # move batch to device
    def _split_for_gradient_accumulation(self, batch_data: dict, steps: int) -> list[dict]:
        """``batch_data`` as ``steps`` microbatches of its rows, each with its own rows' images and videos.

        A batch with no top-level media leaves is cut as before. With media, the engine's media spec says which
        leaves are media and which row owns each item; a model without one cannot say, so more than one
        microbatch of its media is refused rather than cut by patch and item counts.
        """
        from arctic_platform.common.packing import MediaBatchError
        from arctic_platform.common.packing import media_spec_for
        from arctic_platform.common.packing import registered_media_keys
        from arctic_platform.common.utils.batch import split_media_batch

        if steps <= 1 or not any(batch_data.get(key) is not None for key in registered_media_keys()):
            return split_dict(batch_data, steps)
        config = getattr(getattr(self.engine, "module", self.engine), "config", None)
        model_type = getattr(config, "model_type", None)
        spec = media_spec_for(model_type or "")
        if spec is None:
            raise MediaBatchError(
                f"model_type {model_type!r} has no media spec to say which row owns each image, so its media"
                f" batch cannot be split into {steps} gradient accumulation microbatches; send them as a list"
                " of microbatches, or use gradient_accumulation_steps=1"
            )
        return split_media_batch(batch_data, steps, spec, spec.spatial_merge_size(config))

    def _move_batch_to_device(self, batch: Any, device: torch.device):
        if isinstance(batch, dict):
            return {k: self._move_batch_to_device(v, device) for k, v in batch.items()}
        elif isinstance(batch, (list, tuple)):
            return [self._move_batch_to_device(v, device) for v in batch]
        elif isinstance(batch, torch.Tensor):
            # Pin + non_blocking H2D: copy overlaps with subsequent CPU work on the
            # default stream; the next CUDA kernel that consumes the tensor waits.
            # ``device`` may be a str ("cuda:0") or a torch.device.
            dev = torch.device(device) if not isinstance(device, torch.device) else device
            if dev.type == "cuda" and batch.device.type == "cpu":
                if not batch.is_pinned():
                    try:
                        batch = batch.pin_memory()
                    except RuntimeError:
                        pass  # non-pageable / shared storage — fall through
                return batch.to(dev, non_blocking=True)
            return batch.to(dev)
        return batch

    def _inject_sft_global_token_meta(self, loss_fn: str, batch_data, meta_data: dict) -> None:
        """All-reduce valid-target count into ``meta["global_num_tokens"]`` + ``dp_size``.

        ``dp_size`` is ``world_size`` while shards stay disjoint. ``sp_size`` is
        still validated against ``world_size``.
        Opt-in via ``SFT_GLOBAL_TOKEN_LOSS_FNS``. No-op when labels are absent.
        """
        from arctic_platform.sft.processor import SFT_GLOBAL_TOKEN_LOSS_FNS
        from arctic_platform.sft.processor import count_valid_target_tokens

        if loss_fn not in SFT_GLOBAL_TOKEN_LOSS_FNS:
            return

        local_tokens = count_valid_target_tokens(batch_data)
        if local_tokens is None:
            return

        global_tokens = local_tokens
        if torch.distributed.is_available() and torch.distributed.is_initialized() and self.world_size > 1:
            tok = torch.tensor([local_tokens], device=self._device, dtype=torch.long)
            torch.distributed.all_reduce(tok, op=torch.distributed.ReduceOp.SUM)
            global_tokens = int(tok.item())
        meta_data["global_num_tokens"] = global_tokens
        dp_sp_world_size(self.world_size, self.sp_size)
        meta_data["dp_size"] = self.world_size

    def _forward_maybe_backward(self, batch: dict, backward: bool) -> dict:
        self._validate_text_only_media(batch)
        # torch.autograd.set_detect_anomaly(True)

        if self.sp_size > 1 and not self._sp_planned:
            return self._guard_accumulation(backward, lambda: self._forward_sequence_parallel(batch, backward))
        sp_info = self.get_sequence_parallel_info() if self.sp_size > 1 else None
        if sp_info is not None and backward:
            verify_sequence_parallel_reduction(self.engine, sp_info=sp_info, sp_group=self.sp_group)
        pr0(f"_forward_maybe_backward mode: {backward=}")
        PROFILE = False
        # if backward:
        #     PROFILE = True
        if PROFILE:
            torch.cuda.memory._record_memory_history(max_entries=int(1e12))
        see_memory_usage("_forward_maybe_backward start", force=True)

        from arctic_platform import sft_profile
        from arctic_platform.rl.processors.base_loss import _pop_loss_object

        loss_object = _pop_loss_object(batch)
        calls = batch.pop(CALL_PLAN_KEY, None)
        args, batch_data, meta_data, processing = unpack_batch(batch)
        with sft_profile.timed("h2d"):
            if isinstance(batch_data, list):
                batch_data = [self._move_batch_to_device(mb, self._device) for mb in batch_data]
            else:
                batch_data = self._move_batch_to_device(batch_data, self._device)
            if sft_profile.enabled() and torch.cuda.is_available():
                torch.cuda.synchronize()

        tag = "forward_only" if not backward else "forward_backward"

        if isinstance(batch_data, list):
            for i, mb in enumerate(batch_data):
                log_dp_shard_tokens(self.rank, f"{tag} shard mb{i}", mb, meta_data)
            pr0(f"[DeepSpeedWorker] {tag}: gas_list={len(batch_data)} {meta_data.keys()=} {processing.keys()=}")
        else:
            log_dp_shard_tokens(self.rank, f"{tag} shard", batch_data, meta_data)
            pr0(f"[DeepSpeedWorker] {tag}: {batch_data.keys()=} {meta_data.keys()=} {processing.keys()=}")
            for k, v in batch_data.items():
                pr0(f"[DeepSpeedWorker] {tag}: {k=}: shape={getattr(v, 'shape', type(v).__name__)}")

        return_tensors = meta_data.get("worker_return_tensors", False)

        # Resolve before selecting a specialized pipeline so class registry
        # precedence applies equally to SFT and RL names. Do not fill a missing
        # loss_fn: a backward pass requires the name in processing.
        loss_fn = processing.get("loss_fn")
        from arctic_platform.rl.processors import resolve_loss
        from arctic_platform.sft.processor import takes_sft_pipeline

        if loss_object is None and loss_fn is not None:
            loss_object = resolve_loss(loss_fn)
        use_sft_pipeline = takes_sft_pipeline(loss_fn, loss_object)

        if not use_sft_pipeline and isinstance(batch_data, dict) and meta_data.get("zorro_train_enable") is not True:
            pipeline_outputs = self._execute_planned_calls(
                batch_data, meta_data, processing, calls, backward, loss_object, return_tensors
            )
        else:
            pipeline_outputs = self._run_gas_microbatches(
                tag, args, batch_data, meta_data, processing, backward, loss_object, loss_fn, use_sft_pipeline
            )
        outputs = self._finish_forward(tag, pipeline_outputs, PROFILE)
        if sp_info is not None:
            if self.get_sequence_parallel_info() != sp_info:
                raise RuntimeError("SP worker membership changed during model execution")
            # Every rank of an SP group returns the group's whole result; the server keeps one per group.
            outputs["_sequence_parallel_info"] = sp_info
        return outputs

    def _execute_planned_calls(
        self, batch_data, meta_data, processing, calls, backward, loss_object, return_tensors
    ) -> dict:
        """Run the server's planned calls for this shard; a failure once a backward has started breaks the engine."""
        from arctic_platform.rl.processors import execute_calls

        require_unpacked_request(meta_data)
        settings = self._planned_call_settings()
        budgeted = call_budget(settings, meta_data)[0] is not None
        if calls is None:
            if budgeted:
                raise ValueError("a token-budget request needs the server's call plan on every shard")
            try:
                (calls,) = plan_request_calls([batch_data], meta_data, settings)
            except Exception as err:
                # The server plans every shard before dispatch; a worker planning for itself must still refuse
                # with its peers, who are at the pre-forward agreement by now.
                from arctic_platform.rl.processors.execute import agree_no_failure

                agree_no_failure(err, self._device)  # re-raises ``err``, here and on the ranks that did not fail
        pr0(f"[DeepSpeedWorker] model calls {len(calls)}: {[call.tokens for call in calls]}")
        backward_started = False

        def on_backward_start():
            nonlocal backward_started
            backward_started = True

        try:
            return execute_calls(
                self.engine,
                batch_data,
                meta_data,
                processing,
                calls,
                backward=backward,
                device=self._device,
                loss_object=loss_object,
                return_tensors=return_tensors,
                on_backward_start=on_backward_start,
                budgeted=budgeted,
                sequence_group=self.sp_group,
                refusal=self._accumulation_broken if backward else None,
            )
        except BaseException as err:
            if backward and backward_started:
                self._accumulation_broken = (
                    f"a forward_backward failed after its gradients started to accumulate ({type(err).__name__}: "
                    f"{err}); this engine holds partial gradients, so reload the job"
                )
            raise

    def _run_gas_microbatches(self, tag, args, batch_data, meta_data, processing, backward, *rest) -> dict:
        """The SFT, ``zorro_train_enable`` and microbatch-list loop: ``gradient_accumulation_steps`` chunks, one each.

        A failure once any microbatch's backward has started leaves partial gradients, so it breaks the engine as on
        the planned path; one before every backward leaves it usable, with the boundary flag a step() expects.
        """
        return self._guard_accumulation(
            backward, lambda: self._microbatch_loop(tag, args, batch_data, meta_data, processing, backward, *rest)
        )

    def _guard_accumulation(self, backward: bool, run: Callable[[], dict]) -> dict:
        """Run a gradient-accumulation request, keeping the engine's accumulation state honest if it fails.

        A failure once any backward has started leaves partial gradients, so it breaks the engine as on the planned
        path; one before every backward leaves it usable, with the boundary flag a step() expects. Peers' broken
        engines are refused first, on every rank together.
        """
        if backward:
            self._agree_not_broken()
        with _watch_backward(self.engine) as watch:
            try:
                return run()
            except BaseException as err:
                if backward and watch.started:
                    self._accumulation_broken = (
                        f"a forward_backward failed after its gradients started to accumulate ({type(err).__name__}: "
                        f"{err}); this engine holds partial gradients, so reload the job"
                    )
                elif backward and watch.boundary_lowered:
                    # Nothing has accumulated; a non-boundary flag left behind would make the next step() skip the
                    # optimizer update without an error.
                    self.engine.set_gradient_accumulation_boundary(True)
                raise

    def _microbatch_loop(
        self, tag, args, batch_data, meta_data, processing, backward, loss_object, loss_fn, use_sft_pipeline
    ) -> dict:
        if self.sp_size > 1:
            raise ValueError(
                f"sequence parallelism (sp_size={self.sp_size}) runs planned calls only; SFT, ZoRRo and "
                "microbatch-list requests are not supported there yet"
            )
        from arctic_platform.rl.processors.execute import reports_call_shares
        from arctic_platform.rl.processors.execute import sum_loss_metric

        grad_accum_steps = self.engine.gradient_accumulation_steps()
        # H3: list-of-microbatches from the client skips concat→split_dict.
        if isinstance(batch_data, list):
            micro_batch_data = batch_data
            if len(micro_batch_data) != grad_accum_steps:
                raise ValueError(
                    f"Received {len(micro_batch_data)} GAS microbatches but "
                    f"engine.gradient_accumulation_steps()={grad_accum_steps}"
                )
        else:
            micro_batch_data = self._split_for_gradient_accumulation(batch_data, grad_accum_steps)
        num_micro_batches = len(micro_batch_data)
        pipeline_micro_batch_outputs = []
        return_tensors = meta_data.get("worker_return_tensors", False)
        if loss_object is not None:
            loss_object.model_call_count_callback(
                [num_micro_batches],
                processing.get("config") or {},
            )

        if use_sft_pipeline:
            self._inject_sft_global_token_meta(loss_fn, batch_data, meta_data)

        loss_reduction = None
        if not use_sft_pipeline:
            from arctic_platform.rl.processors import resolve_packed_loss_reduction

            loss_reduction = resolve_packed_loss_reduction(
                processing,
                [{**meta_data, **micro_batch} for micro_batch in micro_batch_data],
                require_declared=False,
                loss_object=loss_object,
            )

        pr0(f"mbs {len(micro_batch_data)=} {grad_accum_steps=}")

        for i, micro_batch in enumerate(micro_batch_data):

            # time.sleep(1)
            # pr0(f"{i=}")
            # pr0(f"{micro_batch.keys()=}")

            log_dp_shard_tokens(
                self.rank,
                f"{tag} micro_batch {i}/{num_micro_batches}",
                micro_batch,
                meta_data,
            )

            DEBUG = False
            if DEBUG:
                from arctic_platform.rl.zorro_train import analyze_normal_batch_via_attention_mask

                analyze_normal_batch_via_attention_mask(
                    micro_batch["input_ids"], micro_batch["attention_mask"], response_len=meta_data["max_response_len"]
                )

            # die
            see_memory_usage(f"_forward_maybe_backward mb {i=}", force=True)
            if i == 0:
                pr0(f"[DeepSpeedWorker] {tag}: {i=}/{num_micro_batches=} {meta_data.keys()=} {processing.keys()=}")

            if use_sft_pipeline:
                from arctic_platform.sft.processor import run_sft_pipeline

                # Match the GRPO packed path: only the last microbatch is an
                # accumulation boundary so DeepSpeed does not all-reduce grads
                # (or run optimizer bookkeeping) on every microbatch when gas>1.
                if backward and hasattr(self.engine, "set_gradient_accumulation_boundary"):
                    self.engine.set_gradient_accumulation_boundary(i == num_micro_batches - 1)

                micro_batch_output = run_sft_pipeline(
                    self.engine,
                    micro_batch,
                    meta_data,
                    processing,
                    device=self._device,
                    backward=backward,
                )
            else:
                from arctic_platform.rl.processors import apply_packed_loss_reduction
                from arctic_platform.rl.processors import run_pipeline

                # A planned request leaves the engine's boundary flag set, so this loop sets it too.
                if backward and hasattr(self.engine, "set_gradient_accumulation_boundary"):
                    self.engine.set_gradient_accumulation_boundary(i == num_micro_batches - 1)

                pipeline_backward = "loss_only" if backward and loss_reduction is not None else backward
                micro_batch_output = run_pipeline(
                    self.engine,
                    args,
                    micro_batch,
                    meta_data,
                    processing,
                    device=self._device,
                    backward=pipeline_backward,
                    return_tensors=return_tensors,
                    loss_object=loss_object,
                )
                if backward and loss_reduction is not None:
                    apply_packed_loss_reduction(
                        self.engine,
                        micro_batch_output.pop("loss_tensor"),
                        loss_reduction.loss_scales[i],
                        backward=True,
                    )

            if i == 0:
                pr0(f"[DeepSpeedWorker] {tag}: {i=}/{num_micro_batches=} {micro_batch_output.keys()=}")
            pipeline_micro_batch_outputs.append(micro_batch_output)

            # DS requires matching steps for backward pass
            if backward and i < num_micro_batches - 1:
                self._engine_step()

        pipeline_outputs = dict()
        for k, v in pipeline_micro_batch_outputs[0].items():
            if k == "metrics" and isinstance(v, dict):
                if loss_reduction is None:
                    # Legacy losses without packed metadata retain the
                    # historical GAS metric combiner.
                    pipeline_outputs[k] = combine_metric_microbatches([r[k] for r in pipeline_micro_batch_outputs])
                else:
                    from arctic_platform.rl.processors import combine_packed_metrics

                    pipeline_outputs[k] = combine_packed_metrics(
                        [r[k] for r in pipeline_micro_batch_outputs],
                        loss_reduction.reporting_weights,
                    )
            elif isinstance(v, dict):
                pipeline_outputs[k] = merge_dict_shards([r[k] for r in pipeline_micro_batch_outputs])
            elif isinstance(v, numbers.Number):
                values = [r[k] for r in pipeline_micro_batch_outputs]
                if k == "avg_loss" and loss_reduction is not None:
                    from arctic_platform.rl.processors import combine_packed_losses

                    pipeline_outputs[k] = combine_packed_losses(values, loss_reduction)
                else:
                    pipeline_outputs[k] = sum(values) / len(values)
        if loss_reduction is None and "avg_loss" in pipeline_outputs and reports_call_shares(loss_object):
            # As on planned calls: each microbatch reports its share of the request's loss, so the loss is their sum.
            pipeline_outputs["avg_loss"] = sum(r["avg_loss"] for r in pipeline_micro_batch_outputs)
            if isinstance(pipeline_outputs.get("metrics"), dict):
                sum_loss_metric(pipeline_outputs["metrics"], pipeline_outputs["avg_loss"])
        return pipeline_outputs

    def _finish_forward(self, tag: str, pipeline_outputs: dict, PROFILE: bool) -> dict:
        pipeline_outputs = self._move_batch_to_device(pipeline_outputs, self.cpu_device)

        see_memory_usage("_forward_maybe_backward end", force=True)
        if PROFILE:
            dir = "/tmp/mem-prof"
            rank = 0  # torch.distributed.get_rank()
            from pathlib import Path

            Path(dir).mkdir(exist_ok=True)
            torch.cuda.memory._dump_snapshot(f"{dir}/rank-{rank}.pickle")
            exit()

        pr0(f"[DeepSpeedWorker] {tag}: {pipeline_outputs.keys()=}")
        from arctic_platform import sft_profile

        if sft_profile.enabled():
            metrics = pipeline_outputs.get("metrics")
            if not isinstance(metrics, dict):
                metrics = {}
            metrics = sft_profile.merge_into_metrics(metrics)
            pipeline_outputs["metrics"] = metrics
            sft_profile.maybe_print(f"worker rank{self.rank} {tag}", metrics.get("_profile_ms"))
        return pipeline_outputs

    def _forward_sequence_parallel(self, batch: dict, backward: bool) -> dict:
        """The ``sp_size > 1`` request: collective admission, then one SP call per gradient-accumulation chunk.

        Planned model calls do not apply here; the server plans none for a sequence-parallel job that does not run
        them (``_sp_planned``).
        """
        # torch.autograd.set_detect_anomaly(True)

        PROFILE = False

        from arctic_platform import sft_profile
        from arctic_platform.rl.processors.base_loss import _pop_loss_object

        tag = "forward_only" if not backward else "forward_backward"
        loss_object = None
        args, meta_data, processing = {}, {}, {}
        batch_data = None
        grad_accum_steps = None
        micro_batch_data = []

        def prepare_request():
            nonlocal loss_object, args, batch_data, grad_accum_steps
            pr0(f"_forward_maybe_backward mode: {backward=}")
            if PROFILE:
                torch.cuda.memory._record_memory_history(max_entries=int(1e12))
            see_memory_usage("_forward_maybe_backward start", force=True)
            loss_object = _pop_loss_object(batch)
            args, batch_data, request_meta, request_processing = unpack_batch(batch)
            # Keep the dictionaries passed to collective admission populated in place.
            meta_data.update(request_meta)
            processing.update(request_processing)
            if args:
                raise ValueError("SP model route requires named token inputs, not positional arguments")
            with sft_profile.timed("h2d"):
                if isinstance(batch_data, list):
                    batch_data = [self._move_batch_to_device(mb, self._device) for mb in batch_data]
                else:
                    batch_data = self._move_batch_to_device(batch_data, self._device)
                if sft_profile.enabled() and torch.cuda.is_available():
                    torch.cuda.synchronize()

            if isinstance(batch_data, list):
                for i, mb in enumerate(batch_data):
                    log_dp_shard_tokens(self.rank, f"{tag} shard mb{i}", mb, meta_data)
                pr0(f"[DeepSpeedWorker] {tag}: gas_list={len(batch_data)} {meta_data.keys()=} {processing.keys()=}")
            else:
                log_dp_shard_tokens(self.rank, f"{tag} shard", batch_data, meta_data)
                pr0(f"[DeepSpeedWorker] {tag}: {batch_data.keys()=} {meta_data.keys()=} {processing.keys()=}")
                for k, v in batch_data.items():
                    pr0(f"[DeepSpeedWorker] {tag}: {k=}: shape={getattr(v, 'shape', type(v).__name__)}")

            grad_accum_steps = self.engine.gradient_accumulation_steps()
            if isinstance(batch_data, list):
                if len(batch_data) != grad_accum_steps:
                    raise ValueError(
                        f"Received {len(batch_data)} GAS microbatches but "
                        f"engine.gradient_accumulation_steps()={grad_accum_steps}"
                    )
                micro_batch_data.extend(batch_data)
            else:
                micro_batch_data.extend(self._split_for_gradient_accumulation(batch_data, grad_accum_steps))

        sp_info = validate_sequence_parallel_microbatches(
            micro_batch_data,
            sp_info=self.get_sequence_parallel_info,
            synchronize=True,
            device=self._device,
            meta=meta_data,
            processing=processing,
            backward=backward,
            ep_group=getattr(self, "ep_group", None),
            sp_group=self.sp_group,
            request_check=prepare_request,
        )
        num_micro_batches = len(micro_batch_data)
        pipeline_micro_batch_outputs = []

        # Resolve before selecting a specialized pipeline so class registry
        # precedence applies equally to SFT and RL names. Do not fill a missing
        # loss_fn: a backward pass requires the name in processing.
        loss_fn = processing.get("loss_fn")
        from arctic_platform.rl.processors import resolve_loss
        from arctic_platform.sft.processor import takes_sft_pipeline

        use_sft_pipeline = False
        loss_reduction = None

        def prepare_loss():
            nonlocal loss_object, use_sft_pipeline, loss_reduction
            if backward:
                verify_sequence_parallel_reduction(self.engine, sp_info=sp_info, sp_group=self.sp_group)
            if loss_object is None and loss_fn is not None:
                loss_object = resolve_loss(loss_fn)
            if loss_object is not None:
                loss_object.model_call_count_callback([num_micro_batches], processing.get("config") or {})
            use_sft_pipeline = takes_sft_pipeline(loss_fn, loss_object)
            if use_sft_pipeline:
                self._inject_sft_global_token_meta(loss_fn, batch_data, meta_data)
            else:
                from arctic_platform.rl.processors import resolve_packed_loss_reduction

                loss_reduction = resolve_packed_loss_reduction(
                    processing,
                    [{**meta_data, **micro_batch} for micro_batch in micro_batch_data],
                    require_declared=False,
                    loss_object=loss_object,
                )

        pr0(f"mbs {len(micro_batch_data)=} {grad_accum_steps=}")

        validate_sequence_parallel_microbatches(
            micro_batch_data,
            sp_info=sp_info,
            synchronize=True,
            device=self._device,
            request_check=prepare_loss,
            loss_scales=lambda: loss_reduction.loss_scales if loss_reduction is not None else None,
            sp_group=self.sp_group,
            meta=meta_data,
            processing=processing,
            backward=backward,
        )

        for i, micro_batch in enumerate(micro_batch_data):

            # time.sleep(1)
            # pr0(f"{i=}")
            # pr0(f"{micro_batch.keys()=}")

            log_dp_shard_tokens(
                self.rank,
                f"{tag} micro_batch {i}/{num_micro_batches}",
                micro_batch,
                meta_data,
            )

            DEBUG = False
            if DEBUG:
                from arctic_platform.rl.zorro_train import analyze_normal_batch_via_attention_mask

                analyze_normal_batch_via_attention_mask(
                    micro_batch["input_ids"], micro_batch["attention_mask"], response_len=meta_data["max_response_len"]
                )

            # die
            see_memory_usage(f"_forward_maybe_backward mb {i=}", force=True)
            if i == 0:
                pr0(f"[DeepSpeedWorker] {tag}: {i=}/{num_micro_batches=} {meta_data.keys()=} {processing.keys()=}")

            if use_sft_pipeline:
                from arctic_platform.sft.processor import run_sft_pipeline

                # Match the GRPO packed path: only the last microbatch is an
                # accumulation boundary so DeepSpeed does not all-reduce grads
                # (or run optimizer bookkeeping) on every microbatch when gas>1.
                if backward and hasattr(self.engine, "set_gradient_accumulation_boundary"):
                    self.engine.set_gradient_accumulation_boundary(i == num_micro_batches - 1)

                micro_batch_output = run_sft_pipeline(
                    self.engine,
                    micro_batch,
                    meta_data,
                    processing,
                    device=self._device,
                    backward=backward,
                )
            else:
                if backward:
                    self.engine.set_gradient_accumulation_boundary(i == num_micro_batches - 1)
                micro_batch_output = run_sequence_parallel_grpo(
                    self.engine,
                    micro_batch,
                    meta_data,
                    processing,
                    self._device,
                    sp_info=sp_info,
                    sp_group=self.sp_group,
                    backward=backward,
                    loss_object=loss_object,
                    loss_scale=1.0 if loss_reduction is None else loss_reduction.loss_scales[i],
                )

            if i == 0:
                pr0(f"[DeepSpeedWorker] {tag}: {i=}/{num_micro_batches=} {micro_batch_output.keys()=}")
            pipeline_micro_batch_outputs.append(micro_batch_output)

            # DS requires matching steps for backward pass
            if backward and i < num_micro_batches - 1:
                self._engine_step()

        pipeline_outputs = dict()
        for k, v in pipeline_micro_batch_outputs[0].items():
            if k == "metrics" and isinstance(v, dict):
                if loss_reduction is None:
                    # Legacy losses without packed metadata retain the
                    # historical GAS metric combiner.
                    pipeline_outputs[k] = combine_metric_microbatches([r[k] for r in pipeline_micro_batch_outputs])
                else:
                    from arctic_platform.rl.processors import combine_packed_metrics

                    pipeline_outputs[k] = combine_packed_metrics(
                        [r[k] for r in pipeline_micro_batch_outputs],
                        loss_reduction.reporting_weights,
                    )
            elif isinstance(v, dict):
                pipeline_outputs[k] = merge_dict_shards([r[k] for r in pipeline_micro_batch_outputs])
            elif isinstance(v, numbers.Number):
                values = [r[k] for r in pipeline_micro_batch_outputs]
                if k == "avg_loss" and loss_reduction is not None:
                    from arctic_platform.rl.processors import combine_packed_losses

                    pipeline_outputs[k] = combine_packed_losses(values, loss_reduction)
                else:
                    pipeline_outputs[k] = sum(values) / len(values)

        pipeline_outputs = self._finish_forward(tag, pipeline_outputs, PROFILE)
        if self.get_sequence_parallel_info() != sp_info:
            raise RuntimeError("SP worker membership changed during model execution")
        if backward:
            verify_sequence_parallel_reduction(self.engine, sp_info=sp_info, sp_group=self.sp_group)
        pipeline_outputs["_sequence_parallel_info"] = sp_info
        return pipeline_outputs

    def _validate_text_only_media(self, batch: dict) -> None:
        if not getattr(self, "_text_only_media_guard", False):
            return
        data = batch.get("kwargs") if "kwargs" in batch else batch.get("batch")
        present = torch.tensor(int(contains_media(data)), dtype=torch.int32, device=self._device)
        if self.world_size > 1:
            dist.all_reduce(present, op=dist.ReduceOp.MAX)
        if present.item():
            raise ValueError("training job was initialized without media; set ds_worker_config.media_job=True")

    def forward_backward(self, batch: dict) -> dict:
        tname = timers.start("forward_backward")
        results = self._forward_maybe_backward(batch, backward=True)
        timers.stop_and_print_elapsed(tname)
        return results

    def forward_no_grad(self, batch: dict) -> dict:
        tname = timers.start("forward_no_grad")
        results = self._forward_maybe_backward(batch, backward=False)
        timers.stop_and_print_elapsed(tname)
        return results

    def _is_bf16_zero_norm_assert(self, exc: BaseException) -> bool:
        """True only for BF16_Optimizer's bare ``assert all_groups_norm > 0.``."""
        return is_bf16_zero_norm_assert(exc, getattr(self.engine, "optimizer", None))

    def _engine_step(self) -> None:
        """``engine.step()`` with a skip for DeepSpeed BF16_Optimizer's zero-norm assert.

        ZeRO-1/2 use ``BF16_Optimizer``, which asserts ``all_groups_norm > 0``.
        GRPO can produce an all-zero grad batch (identical group rewards). ZeRO-3
        does not assert; skip the optimizer update instead of crashing.
        Only that BF16 assert is skipped; every other ``AssertionError`` re-raises.
        """
        try:
            self.engine.step()
        except AssertionError as err:
            if self._is_bf16_zero_norm_assert(err):
                pr0("[DeepSpeedWorker] skip optimizer.step: global grad norm is 0")
                return
            raise

    def _agree_not_broken(self) -> None:
        """Refuse on every rank when any rank's engine holds partial gradients (see ``_accumulation_broken``)."""
        from arctic_platform.rl.processors.execute import agree_no_failure

        error = None if self._accumulation_broken is None else RuntimeError(self._accumulation_broken)
        agree_no_failure(error, self._device)

    def step(self) -> dict:
        from arctic_platform import sft_profile

        self._agree_not_broken()
        with sft_profile.timed("step"):
            self._engine_step()
            if sft_profile.enabled() and torch.cuda.is_available():
                torch.cuda.synchronize()
        # Pull grad_norm out of DeepSpeed so it can be logged by the trainer.
        # rename_dict in ray_trainer turns "grad_norm" -> "actor/grad_norm",
        # matching the FSDP baseline path in verl/workers/actor/dp_actor.py.
        grad_norm = self.engine.get_global_grad_norm()
        if isinstance(grad_norm, torch.Tensor):
            grad_norm = grad_norm.item()
        metrics = dict(
            last_lr=self.engine.get_lr()[0],
        )
        if grad_norm is not None:
            metrics["grad_norm"] = grad_norm
        metrics = sft_profile.merge_into_metrics(metrics)
        if sft_profile.enabled():
            sft_profile.maybe_print(f"worker rank{self.rank} step", metrics.get("_profile_ms"))
        return dict(metrics=metrics, batch=dict())

    def save_checkpoint(self, path: str, export_hf: bool = False) -> dict:
        """Save DeepSpeed checkpoint; optionally export HF weights to ``{path}/hf/`` (rank 0).

        Expert parallelism saves in the format of ``expert_parallel_checkpoint``, which loads at another DP size.
        """
        from arctic_platform.common.utils.checkpoint import omit_frozen_parameters

        # Frozen weights reload from the base model: rank 0's module state cannot hold other ranks' expert shards,
        # and a LoRA base needs no copy.
        exclude_frozen = self._frozen_weights_reload_from_base()
        with omit_frozen_parameters(self.engine.module) if exclude_frozen else contextlib.nullcontext():
            if self._expert_parallel:
                from arctic_platform.common.utils.expert_parallel_checkpoint import save_expert_parallel_checkpoint

                save_expert_parallel_checkpoint(self.engine, path, exclude_frozen_parameters=exclude_frozen)
            else:
                self.engine.save_checkpoint(path, exclude_frozen_parameters=exclude_frozen)
        hf_path = None
        if export_hf:
            hf_path = self.export_hf_checkpoint(path)
        return {
            "path": path,
            "hf_path": hf_path,
            "global_step": int(self.engine.global_steps),
        }

    def load_checkpoint(
        self,
        path: str,
        universal_checkpoint_resize: bool = False,
        extract_workers: int | None = None,
        merge_workers: int | None = None,
    ) -> int:
        """Restore DeepSpeed state. Returns restored ``global_steps``, or 0 if none found.

        With ``universal_checkpoint_resize``, a ZeRO-1/2 checkpoint saved at another DP size is converted to a
        DeepSpeed universal checkpoint under ``path`` and loaded from there. ``extract_workers`` and
        ``merge_workers`` fix the worker counts of that conversion (``None``: sized per node).
        """
        from arctic_platform.common.utils.checkpoint import load_module_state_skipping_ep_shards
        from arctic_platform.common.utils.checkpoint import restore_trainable_ep_shards
        from arctic_platform.common.utils.expert_parallel_checkpoint import load_deepspeed_checkpoint
        from arctic_platform.common.utils.universal_checkpoint import load_checkpoint_with_dp_resize

        custom_load_fn = None
        if self._frozen_weights_reload_from_base():
            custom_load_fn = load_module_state_skipping_ep_shards
        if universal_checkpoint_resize:
            # A universal copy takes the weights from its optimizer fragments, so it reads no module state.
            load_path, _ = load_checkpoint_with_dp_resize(
                self.engine, path, extract_workers=extract_workers, merge_workers=merge_workers
            )
        else:
            load_path, _ = load_deepspeed_checkpoint(self.engine, path, custom_load_fn=custom_load_fn)
        if load_path is None:
            return 0
        if custom_load_fn is not None and not universal_checkpoint_resize:
            restore_trainable_ep_shards(self.engine)
        return int(self.engine.global_steps)

    def _frozen_weights_reload_from_base(self) -> bool:
        """Whether checkpoints leave frozen weights out, for expert-parallel models and LoRA below ZeRO-3 (whose
        module state holds partitioned placeholders)."""
        from arctic_platform.common.utils.checkpoint import has_ep_sharded_parameters
        from arctic_platform.model.weight_export import is_peft_model

        module = self.engine.module
        return has_ep_sharded_parameters(module) or (
            is_peft_model(module) and self.engine.zero_optimization_stage() < 3
        )

    def export_hf_checkpoint(self, checkpoint_dir: str) -> str | None:
        """Convert a DeepSpeed checkpoint dir to HF ``save_pretrained`` under ``hf/``.

        Rank 0 only; other ranks return None after a barrier. Prefer DeepSpeed's
        ``get_fp32_state_dict_from_zero_checkpoint``; fall back to gathering live params.
        """
        import os

        hf_dir = os.path.join(checkpoint_dir, "hf")
        if self.rank == 0:
            os.makedirs(hf_dir, exist_ok=True)
            model = self.engine.module
            state_dict = None
            try:
                from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

                state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir)
            except Exception:
                logger.exception("zero_to_fp32 export failed; falling back to live gather")
            if state_dict is None:
                state_dict = {n: p.detach().cpu() for n, p in model.named_parameters()}
            try:
                model.save_pretrained(hf_dir, state_dict=state_dict, safe_serialization=True)
            except TypeError:
                # Older transformers: no state_dict kwarg — load then save.
                missing, unexpected = model.load_state_dict(state_dict, strict=False)
                if missing or unexpected:
                    logger.warning("HF export load_state_dict missing=%s unexpected=%s", missing, unexpected)
                model.save_pretrained(hf_dir, safe_serialization=True)
            logger.info("Exported HF checkpoint to %s", hf_dir)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        return hf_dir if self.rank == 0 else None

    @staticmethod
    def prune_checkpoint_dirs(parent_dir: str, keep: int) -> int:
        """Keep the newest ``keep`` ``checkpoint-*`` dirs under ``parent_dir``; remove older."""
        from arctic_platform.common.utils.checkpoint import prune_checkpoint_dirs

        return prune_checkpoint_dirs(parent_dir, keep)

    def compute_log_probs(self, batch: dict) -> torch.Tensor:
        """Full-sequence per-token log-probs for a ``{"batch","meta","processing"}`` DP shard.

        Takes a dict shard (like ``forward_no_grad``) -- ``unpack_batch`` pulls the encoded ``{input_ids,
        attention_mask}`` out of ``batch["batch"]`` -- runs a forward-only pass, and returns the shifted-label
        per-token log-probs ``[shard_B, S-1]`` on CPU. The DeepSpeed engine ignores ``top_k`` (unlike the vLLM path).
        """
        _, kwargs, _, _ = unpack_batch(batch)
        kwargs = {k: v.to(self._device) if torch.is_tensor(v) else v for k, v in kwargs.items()}
        with torch.no_grad():
            logits = self.engine(**kwargs).logits
        log_probs = torch.log_softmax(logits, dim=-1)
        shifted_ids = kwargs["input_ids"][:, 1:]
        token_log_probs = log_probs[:, :-1].gather(-1, shifted_ids.unsqueeze(-1)).squeeze(-1)
        return token_log_probs.cpu()

    def applies_action_masks(self) -> bool:
        from arctic_platform.model.implementations.gpu.action_masks import model_applies_action_masks

        return model_applies_action_masks(self.engine.module)

    def max_param_bytes(self) -> int:
        max_bytes = 0
        for p in self.engine.module.parameters():
            elem_size = p.data.element_size()
            numel = p.ds_numel if hasattr(p, "ds_id") else p.data.numel()
            max_bytes = max(max_bytes, numel * elem_size)
        return max_bytes

    def init_weight_sender(self, group, schedule, master_addr, base_port, bucket_size) -> bool:
        from arctic_platform.inference.server.weight_sync.sender import WeightSender

        self._weight_sender = WeightSender(
            group=group,
            schedule=schedule,
            master_addr=master_addr,
            base_port=base_port,
            device=torch.device(self._device),
            bucket_size=bucket_size,
        )
        return True

    def get_weights(self) -> list[tuple[str, torch.Tensor]]:
        weights = []
        for n, p in self.engine.module.named_parameters():
            if hasattr(p, "ds_id"):
                with deepspeed.zero.GatheredParameters([p], enabled=True):
                    weights.append((n, p.data))
            else:
                weights.append((n, p.data))
        return weights

    def weight_norm(self) -> dict:
        """Global L2 norm of the model's parameters (sum of squares + count).

        ZeRO-3 partitions each param across ranks, so ``GatheredParameters``
        materializes the full param on every rank; the resulting sum of
        squares is therefore the whole-model value (the server reads rank 0).
        Summing squares is layout-invariant, so it compares directly against
        the vLLM engine's norm despite vLLM fusing params differently. A debug
        check: a weight sync proves itself with its ``sent_l2_sq`` checksum.
        """
        sq_sum = torch.zeros((), dtype=torch.float64, device=self._device)
        num_params = 0
        for _, p in self.engine.module.named_parameters():
            if hasattr(p, "ds_id"):
                with deepspeed.zero.GatheredParameters([p], enabled=True):
                    sq_sum.add_(tensor_l2_sq(p.data).to(sq_sum.device))
            else:
                sq_sum.add_(tensor_l2_sq(p.data).to(sq_sum.device))
            num_params += 1
        sq_sum = sq_sum.item()
        return {"norm": sq_sum**0.5, "sq_sum": sq_sum, "num_params": num_params}

    def _weights_l2_sq(self, weights: list[tuple[str, torch.Tensor]]) -> float:
        total = torch.zeros((), dtype=torch.float64, device=self._device)
        for _, weight in weights:
            total.add_(tensor_l2_sq(weight).to(total.device))
        return total.item()

    def send_weights(self) -> dict:
        """Send the full model to this rank's NCCL group.

        ``sent_l2_sq`` is the sum of squares of the full tensors handed to the sender. Every sender rank gathers the
        whole model, so each one's value is authoritative for the replicas in its own group.
        """
        weights = self.get_weights()
        if self._weight_sender is not None:
            sent_l2_sq = self._weights_l2_sq(weights)
            with maybe_observe_weight_send(self, weights) as evidence:
                result = self._weight_sender.send(weights)
            result["sent_l2_sq"] = sent_l2_sq
            return maybe_annotate_weight_sync_result(result, evidence)
        return {"status": "not_initialized"}

    def get_cuda_ipc_handles(self) -> dict:
        """Create CUDA IPC handles for all model parameters.

        Returns a dict with names, dtypes, shapes and pickled IPC handles
        that can be opened by another process on the same GPU.

        For ZeRO-2 this reads p.data directly (full params on every rank).
        For ZeRO-3 this is incorrect — use gather_cuda_ipc_handles instead.
        """
        import base64
        import pickle

        from torch.multiprocessing.reductions import reduce_tensor

        gpu_uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)

        names, dtype_names, shapes = [], [], []
        handles = []
        self._ipc_tensor_refs = []

        for name, p in self.engine.module.named_parameters():
            weight = p.data.detach().contiguous()
            self._ipc_tensor_refs.append(weight)
            handle = reduce_tensor(weight)
            handles.append({gpu_uuid: handle})
            names.append(name)
            dtype_names.append(str(weight.dtype).split(".")[-1])
            shapes.append(list(weight.shape))

        torch.cuda.synchronize()
        pickled = base64.b64encode(pickle.dumps(handles)).decode("utf-8")
        return {
            "names": names,
            "dtype_names": dtype_names,
            "shapes": shapes,
            "ipc_handles_pickled": pickled,
            "num_params": len(names),
        }

    def gather_cuda_ipc_handles(self) -> dict:
        """Gather ZeRO-3 partitioned params and create CUDA IPC handles.

        All ranks must call this collectively (GatheredParameters is a
        collective op).  Inside the context manager the full param lives
        on every rank's GPU — each rank clones it and creates an IPC handle
        keyed by its own GPU UUID before the context manager frees the
        gathered tensor.  Every rank returns its payload; the server merges
        them so each colocated inference replica finds a handle for its GPU.

        ``sent_l2_sq`` is the sum of squares of the full tensors behind this
        rank's handles, so each rank's value is authoritative for the replicas
        on its own GPU.
        """
        import base64
        import pickle

        import deepspeed
        from torch.multiprocessing.reductions import reduce_tensor

        gpu_uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)

        t0 = time.monotonic()
        names, dtype_names, shapes = [], [], []
        handles = []
        self._ipc_tensor_refs = []
        model = self.engine.module
        sent_l2_sq = torch.zeros((), dtype=torch.float64, device=self._device)

        # Every rank builds IPC handles for the full (gathered) weight on its
        # OWN physical GPU, keyed by that GPU's UUID. With colocated multi-GPU
        # inference, each vLLM replica lives on a distinct physical GPU (bundle
        # r == training rank r), so it needs a handle for *its* GPU. The server
        # merges these per-rank dicts so each replica finds its GPU's handle.
        # (Previously only rank 0 produced handles, which only worked when a
        # single sampling GPU was colocated with rank 0.)
        for name, p in model.named_parameters():
            if hasattr(p, "ds_id"):
                with deepspeed.zero.GatheredParameters([p], enabled=True):
                    weight = p.data.detach().clone().contiguous()
                    self._ipc_tensor_refs.append(weight)
                    handle = reduce_tensor(weight)
                    handles.append({gpu_uuid: handle})
                    names.append(name)
                    dtype_names.append(str(weight.dtype).split(".")[-1])
                    shapes.append(list(weight.shape))
            else:
                weight = p.data.detach().contiguous()
                self._ipc_tensor_refs.append(weight)
                handle = reduce_tensor(weight)
                handles.append({gpu_uuid: handle})
                names.append(name)
                dtype_names.append(str(weight.dtype).split(".")[-1])
                shapes.append(list(weight.shape))
            sent_l2_sq.add_(tensor_l2_sq(weight).to(sent_l2_sq.device))

        if hasattr(self.engine, "empty_partition_cache"):
            self.engine.empty_partition_cache()
        torch.cuda.synchronize()

        elapsed = time.monotonic() - t0
        pickled = base64.b64encode(pickle.dumps(handles)).decode("utf-8")
        logger.info(
            "Rank %d gathered IPC handles in %.2fs (%d params, gpu=%s)", self.rank, elapsed, len(names), gpu_uuid
        )
        return {
            "names": names,
            "dtype_names": dtype_names,
            "shapes": shapes,
            "ipc_handles_pickled": pickled,
            "num_params": len(names),
            "gpu_uuid": gpu_uuid,
            "sent_l2_sq": sent_l2_sq.item(),
        }

    def release_ipc_handles(self) -> bool:
        """Release tensor references held for IPC handles."""
        self._ipc_tensor_refs = []
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        return True

    def get_parameter_names(self) -> list:
        """Return the model's parameter names in deterministic order.

        Used to drive the low-memory streaming weight sync one parameter at a
        time. Only names cross the Ray boundary; the live parameter is resolved
        on each rank inside ``get_cuda_ipc_handle`` so ZeRO-3 ``ds_id`` / live
        storage is preserved.
        """
        return [name for name, _ in self.engine.module.named_parameters()]

    def _param_by_name(self, name: str):
        """Resolve this rank's live module parameter for ``name`` (cached)."""
        cache = getattr(self, "_param_name_cache", None)
        if cache is None:
            cache = dict(self.engine.module.named_parameters())
            self._param_name_cache = cache
        return cache[name]

    def get_cuda_ipc_handle(self, name: str) -> dict:
        """Create a CUDA IPC handle payload for a single parameter on this
        rank's GPU.

        Memory-efficient counterpart to ``gather_cuda_ipc_handles``: only ONE
        full parameter is materialized at a time instead of the whole model.
        For ZeRO-3 params all ranks must call this collectively with the same
        ``name`` (``GatheredParameters`` is a collective op). The caller must
        invoke ``release_ipc_handles`` between params so peak extra GPU memory
        stays at one full parameter per GPU.

        ``sent_l2_sq`` covers this one parameter; the caller streaming the
        parameters adds them up per rank.
        """
        import base64
        import pickle

        import deepspeed
        from torch.multiprocessing.reductions import reduce_tensor

        p = self._param_by_name(name)

        gpu_uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)

        if hasattr(p, "ds_id"):
            with deepspeed.zero.GatheredParameters([p], enabled=True):
                weight = p.data.detach().clone().contiguous()
        else:
            weight = p.data.detach().contiguous()

        # Hold exactly one source tensor alive until release_ipc_handles().
        self._ipc_tensor_refs = [weight]
        handle = reduce_tensor(weight)
        torch.cuda.synchronize()

        return {
            "names": [name],
            "dtype_names": [str(weight.dtype).split(".")[-1]],
            "shapes": [list(weight.shape)],
            "ipc_handles_pickled": base64.b64encode(pickle.dumps([{gpu_uuid: handle}])).decode("utf-8"),
            "num_params": 1,
            "gpu_uuid": gpu_uuid,
            "sent_l2_sq": tensor_l2_sq(weight).item(),
        }

    def save_state_dict_to_path(self, path: str) -> dict:
        """Save model state dict to a file.

        Works for both ZeRO-2 (params are full) and ZeRO-3 (params are
        partitions — we just save whatever is local).  For ZeRO-3, the
        caller must ensure all ranks call this collectively and only
        rank 0's output is used.
        """
        t0 = time.monotonic()
        weights = [(n, p.data.cpu()) for n, p in self.engine.module.named_parameters()]
        if self.rank == 0:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(weights, path)
        num_params = len(weights)
        del weights
        import gc

        gc.collect()
        elapsed = time.monotonic() - t0
        logger.info("Rank %d saved state dict to %s in %.2fs (%d params)", self.rank, path, elapsed, num_params)
        return {"num_params": num_params, "elapsed": elapsed}

    def gather_and_save_state_dict(self, path: str) -> dict:
        """Gather ZeRO-3 partitioned params and save full state dict.

        All ranks must call this collectively.  Every parameter is wrapped
        in GatheredParameters so the all-gather runs on all ranks.  Only
        rank 0 copies the full tensor and writes to disk.

        Only rank 0 reports ``sent_l2_sq``, squared on the GPU over the tensors
        it writes: the file is the only copy the sampler reads.
        """
        import deepspeed

        t0 = time.monotonic()
        model = self.engine.module
        weights = []
        sent_l2_sq = torch.zeros((), dtype=torch.float64, device=self._device)
        for n, p in model.named_parameters():
            if hasattr(p, "ds_id"):
                with deepspeed.zero.GatheredParameters([p], enabled=True):
                    if self.rank == 0:
                        sent_l2_sq.add_(tensor_l2_sq(p.data).to(sent_l2_sq.device))
                        weights.append((n, p.data.cpu()))
            else:
                if self.rank == 0:
                    sent_l2_sq.add_(tensor_l2_sq(p.data).to(sent_l2_sq.device))
                    weights.append((n, p.data.cpu()))
        if self.rank == 0:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(weights, path)
        num_params = len(weights)
        del weights
        import gc

        gc.collect()
        if hasattr(self.engine, "empty_partition_cache"):
            self.engine.empty_partition_cache()
        torch.cuda.empty_cache()
        elapsed = time.monotonic() - t0
        logger.info("Rank %d gathered+saved state dict in %.2fs (%d params)", self.rank, elapsed, num_params)
        if self.rank != 0:
            return {"num_params": num_params, "elapsed": elapsed}
        return {"num_params": num_params, "elapsed": elapsed, "sent_l2_sq": sent_l2_sq.item()}

    def _log_mem(self, label):
        from deepspeed.runtime.utils import see_memory_usage

        see_memory_usage(f"[Rank {self.rank}] {label}", force=True)

    def _ds_offload(self, include):
        """Offload states using DeepSpeed native API.

        engine.offload_states works for ZeRO-3/ZeRO-2 without
        offload_optimizer.  When offload_optimizer is configured,
        DeepSpeed raises AssertionError ("Moving states across devices
        is not supported"); fall back to optimizer.offload_states which
        bypasses the engine assertion (see DeepSpeed issue #6596).
        """
        from deepspeed.runtime.zero.config import OffloadDeviceEnum

        try:
            self.engine.offload_states(include=include)
        except AssertionError as e:
            if "Moving states across devices" not in str(e):
                raise
            opt = getattr(self.engine, "optimizer", None)
            if opt is None:
                # Forward-only (inference) engine has no optimizer to fall back
                # to; the engine-level assertion only fires with offload_optimizer.
                raise
            opt.offload_states(
                include=include,
                device=OffloadDeviceEnum.cpu,
                pin_memory=True,
            )

    def _ds_reload(self):
        """Reload state to GPU.

        engine.reload_states works for most configs.  When
        offload_optimizer is configured, falls back to optimizer
        directly.  ZeRO-2 reload_states requires .grad on fp32 param
        partitions; create zero grads if missing.  Forward-only engines
        have no optimizer, so the optimizer-specific handling is skipped.
        """
        opt = getattr(self.engine, "optimizer", None)
        if opt is not None and hasattr(opt, "single_partition_of_fp32_groups"):
            for fp32_group in opt.single_partition_of_fp32_groups:
                if fp32_group.grad is None:
                    fp32_group.grad = torch.zeros_like(fp32_group)
        try:
            self.engine.reload_states()
        except AssertionError as e:
            if "Moving states across devices" not in str(e):
                raise
            if opt is None:
                raise
            opt.reload_states()

    def _move_params(self, device) -> None:
        """Move model parameters to ``device`` for a forward-only engine.

        DeepSpeed's offload_states/reload_states require a real optimizer, so a
        no-optimizer (inference) engine can't use them. Instead move each
        parameter's storage directly. Under ZeRO-3 the local shard lives in
        ``param.ds_tensor``; otherwise it is ``param.data``. This is only ever
        called while the engine is idle (the client wakes it before any forward
        and sleeps it after), so it never races a parameter all-gather.
        """
        for p in self.engine.module.parameters():
            shard = getattr(p, "ds_tensor", None)
            if shard is not None:
                shard.data = shard.data.to(device, non_blocking=True)
            else:
                p.data = p.data.to(device, non_blocking=True)

    def offload_to_cpu(self) -> dict:
        """Offload engine state to CPU using DeepSpeed native API.

        Trainable engines offload optimizer/grad states plus model params via
        the DeepSpeed offload_states API. A forward-only (no-optimizer) engine
        has no optimizer for that API, so it moves only its model params.
        """
        if not self._on_gpu:
            return {"status": "already_offloaded"}
        t0 = time.monotonic()
        self._log_mem("before offload_to_cpu")

        if getattr(self, "_has_optimizer", True):
            from deepspeed.runtime.zero.offload_states import OffloadStateTypeEnum

            self._ds_offload(
                include=[
                    OffloadStateTypeEnum.hp_params,
                    OffloadStateTypeEnum.lp_params,
                    OffloadStateTypeEnum.lp_grads,
                    OffloadStateTypeEnum.contiguous_grad_buffer,
                ]
            )
        else:
            self._move_params(self.cpu_device)

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self._on_gpu = False
        elapsed = time.monotonic() - t0
        mem_mb = torch.cuda.memory_allocated() / 1e6
        logger.info("Rank %d offloaded to CPU in %.2fs (%.0f MB GPU remaining)", self.rank, elapsed, mem_mb)
        return {"status": "offloaded", "elapsed": elapsed, "gpu_mb": mem_mb}

    def backload_to_gpu(self) -> dict:
        """Reload engine state to GPU using DeepSpeed native API.

        Forward-only engines move only their model params back (no optimizer
        state to reload)."""
        if self._on_gpu:
            return {"status": "already_on_gpu"}
        t0 = time.monotonic()
        self._log_mem("before reload_states")

        if getattr(self, "_has_optimizer", True):
            self._ds_reload()
        else:
            self._move_params(torch.device(self._device))
        torch.cuda.empty_cache()
        self._log_mem("after reload_states + empty_cache")

        torch.cuda.synchronize()
        self._on_gpu = True
        elapsed = time.monotonic() - t0
        logger.info("Rank %d backloaded to GPU in %.2fs", self.rank, elapsed)
        return {"status": "on_gpu", "elapsed": elapsed}

    def offload_non_lp_states(self) -> dict:
        """Offload everything except bf16 params (for CUDA IPC sync)."""
        t0 = time.monotonic()
        self._log_mem("before offload_non_lp")

        from deepspeed.runtime.zero.offload_states import OffloadStateTypeEnum

        self._ds_offload(
            include=[
                OffloadStateTypeEnum.hp_params,
                OffloadStateTypeEnum.lp_grads,
                OffloadStateTypeEnum.contiguous_grad_buffer,
            ]
        )

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        elapsed = time.monotonic() - t0
        mem_mb = torch.cuda.memory_allocated() / 1e6
        logger.info("Rank %d offloaded non-lp states in %.2fs (%.0f MB GPU)", self.rank, elapsed, mem_mb)
        return {"status": "offloaded_non_lp", "elapsed": elapsed, "gpu_mb": mem_mb}

    def offload_lp_params(self) -> dict:
        """Offload bf16 model params to CPU (after CUDA IPC sync)."""
        t0 = time.monotonic()

        from deepspeed.runtime.zero.offload_states import OffloadStateTypeEnum

        self._ds_offload(include=[OffloadStateTypeEnum.lp_params])

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self._on_gpu = False
        elapsed = time.monotonic() - t0
        mem_mb = torch.cuda.memory_allocated() / 1e6
        logger.info("Rank %d offloaded lp_params in %.2fs (%.0f MB GPU remaining)", self.rank, elapsed, mem_mb)
        return {"status": "offloaded_lp", "elapsed": elapsed, "gpu_mb": mem_mb}

    def empty_cache(self) -> dict:
        """Release ZeRO-3 partition cache and PyTorch cached memory."""
        if hasattr(self.engine, "empty_partition_cache"):
            self.engine.empty_partition_cache()
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        mem_mb = torch.cuda.memory_allocated() / 1e6
        logger.info("Rank %d empty_cache: %.0f MB GPU remaining", self.rank, mem_mb)
        return {"gpu_mb": mem_mb}

    @maybe_finish_router_replay_after_destroy
    def destroy(self) -> bool:
        try:
            if self._weight_sender is not None:
                self._weight_sender.destroy()
        finally:
            self._weight_sender = None
            try:
                if dist.is_initialized():
                    dist.destroy_process_group()
            finally:
                self.engine = None
                self._gpu_mem_preallocation = None
        return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
