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

"""Run a packed SFT wall probe for one model and arm.

Example::

    CUDA_VISIBLE_DEVICES=0 python -m arctic_platform.sft.eval \
        --model Qwen/Qwen3-8B --arm gc --start-length 262144 \
        --out /data-fast/tmp/ap-sft-eval/qwen3-8b-gc.json
"""

from __future__ import annotations

import argparse
import math
import os
import socket
import time
from pathlib import Path

import ray
import torch
from transformers import AutoTokenizer

from arctic_platform.common.deepspeed_worker import DeepSpeedWorker
from arctic_platform.common.worker_cpus import worker_cpu_options
from arctic_platform.sft.eval import arms as eval_arms
from arctic_platform.sft.eval.arms import PROBE_STEPS
from arctic_platform.sft.eval.arms import WARMUP_STEPS
from arctic_platform.sft.eval.arms import job_config
from arctic_platform.sft.eval.packing import load_ultrachat_texts
from arctic_platform.sft.eval.packing import pack_exact_length
from arctic_platform.sft.eval.wall import ProbeResult
from arctic_platform.sft.eval.wall import at_wall
from arctic_platform.sft.eval.wall import climb_then_bisect
from arctic_platform.sft.eval.wall import timed_steps
from arctic_platform.sft.eval.wall import write_history


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def _reset_stats(_self) -> None:
    # Runs inside the DeepSpeedWorker actor via __ray_call__, so the counters are the worker's own.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _reset_host_peak_rss()


def _reset_host_peak_rss() -> None:
    """Reset this process's peak RSS (VmHWM). Linux only; a no-op where /proc/self/clear_refs is not writable."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def _host_peak_rss_gib() -> float | None:
    """Peak RSS since the last reset, from /proc/self/status (VmHWM, kB); None where unavailable."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        return None
    return None


def _worker_stats(_self) -> dict:
    import psutil

    return {
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
        "host_rss_gib": psutil.Process().memory_info().rss / 2**30,
        "host_peak_rss_gib": _host_peak_rss_gib(),
    }


def _worker_stats_or_none(worker: "ray.actor.ActorHandle") -> dict | None:
    try:
        return ray.get(worker.__ray_call__.remote(_worker_stats))
    except Exception:
        return None


_REBUILD_ATTEMPTS = 20
_REBUILD_WAIT_S = 15


def _restart_worker(holder: dict, model_name: str, arm: str) -> None:
    # An OOM or assertion inside forward_backward leaves the actor unusable for later probes.
    try:
        ray.get(holder["worker"].destroy.remote())
    except Exception as exc:
        print(f"restart_worker destroy failed: {type(exc).__name__}: {exc}")
    ray.kill(holder["worker"])
    # ray.kill returns before the old actor's process has exited and released its GPU memory, so the replacement's
    # initialize can fail with a CUDA out-of-memory error until it has.
    for attempt in range(1, _REBUILD_ATTEMPTS + 1):
        try:
            holder["worker"] = _build_worker(model_name, arm)
            return
        except Exception as exc:
            # Only an out-of-memory error is the old actor's GPU memory not yet released; anything else is real.
            if attempt == _REBUILD_ATTEMPTS or not _is_oom(exc):
                raise
            print(
                f"restart_worker build attempt {attempt} failed: {type(exc).__name__}; retrying in {_REBUILD_WAIT_S}s"
            )
            time.sleep(_REBUILD_WAIT_S)


def _is_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is a CUDA out-of-memory error, directly or as an explicit cause.

    Ray wraps a worker's error in a RayTaskError that keeps the cause's class, so the class name is matched across the
    MRO of each error in the chain, not the message text. Only explicit causes are followed (``raise ... from`` and
    Ray's ``cause``), not ``__context__``: an unrelated error raised while handling an out-of-memory error is not one.
    """
    pending_errors = [exc]
    seen = set()
    while pending_errors:
        error = pending_errors.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        if any(cls.__name__ == "OutOfMemoryError" for cls in type(error).__mro__):
            return True
        pending_errors.extend([error.__cause__, getattr(error, "cause", None)])
    return False


def _step_loss(out) -> float:
    """The step's average loss from the worker's ``forward_backward`` result; a missing one breaks the worker contract."""
    if not isinstance(out, dict) or out.get("avg_loss") is None:
        raise RuntimeError(f"forward_backward returned no avg_loss (got {type(out).__name__})")
    return out["avg_loss"]


def _needs_worker_rebuild(failure: str | None) -> bool:
    """Whether a failed probe leaves the worker unusable. Over-cap and non-finite-loss probes ran to completion."""
    return failure is not None and failure not in ("over_cap", "non_finite_loss")


def _all_finite(losses: list) -> bool:
    return bool(losses) and all(x is not None and math.isfinite(x) for x in losses)


def _probe_failure(failure: str | None, losses: list, stats: dict | None, max_peak_gib: float | None) -> str | None:
    """The probe's failure class: the step failure if any, else a non-finite loss, else a peak over the cap."""
    if failure is not None:
        return failure
    if not _all_finite(losses):
        return "non_finite_loss"
    if max_peak_gib is not None and stats is not None and stats["peak_gpu_mib"] > max_peak_gib * 1024:
        return "over_cap"
    return None


def _build_worker(model_name: str, arm: str) -> "ray.actor.ActorHandle":
    # DeepSpeedWorker is a Ray actor. The Ray server creates it with num_gpus=1 per rank.
    ray.init(ignore_reinit_error=True, log_to_driver=True)
    config = job_config(model_name, arm, world_size=1)
    worker = DeepSpeedWorker.options(num_gpus=1, **worker_cpu_options(config, 1)).remote(
        rank=0, world_size=1, master_port=_free_port()
    )
    try:
        ray.get(worker.initialize.remote(socket.gethostname(), config))
    except Exception:
        ray.kill(worker)  # a failed actor still holds the GPU resource the next build needs
        raise
    return worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True, choices=["gc", "tiling", "offload", "tiling_offload"])
    parser.add_argument("--start-length", type=int, default=None, help="defaults to the AT wall for this arm")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-probes", type=int, default=40, help="probe budget for the climb and the bisection")
    parser.add_argument(
        "--max-peak-gib",
        type=float,
        default=None,
        help="count a probe whose peak allocated GPU memory exceeds this many GiB as failed (over_cap)",
    )
    parser.add_argument(
        "--offload-engine",
        choices=["arctic", "framework"],
        default="arctic",
        help=(
            "offload arms: activation_offload.engine (Arctic Platform hooks or the training framework's own"
            " checkpoint)"
        ),
    )
    parser.add_argument(
        "--pin-memory-backend",
        choices=["torch", "framework"],
        default="torch",
        help="job pin_memory_backend: PyTorch's caching host allocator or the training framework's own pinning",
    )
    parser.add_argument(
        "--worker-cpus",
        default="auto",
        help=(
            "job worker_cpus: CPUs each worker claims from Ray and runs its CPU optimizer on. auto (default) claims"
            " its GPU's share of the node, an integer sets the count, inherit claims none and keeps the environment"
        ),
    )
    parser.add_argument(
        "--cpu-binding",
        choices=["numa", "none"],
        default="numa",
        help="job cpu_binding: pin each worker to its cores on its GPU's NUMA node, or leave it unbound",
    )
    parser.add_argument(
        "--tile-forward",
        action="store_true",
        help="tiling arms: also tile the first, no-grad mixer forward (tiled_remat.tile_forward)",
    )
    parser.add_argument("--hf-home", default=os.environ.get("HF_HOME", "/data/hf_cache"))
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", args.hf_home)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(args.hf_home) / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(Path(args.hf_home) / "hub"))

    start = args.start_length if args.start_length is not None else at_wall(args.model, args.arm)
    eval_arms.OFFLOAD_ENGINE = args.offload_engine
    eval_arms.PIN_MEMORY_BACKEND = args.pin_memory_backend
    eval_arms.WORKER_CPUS = int(args.worker_cpus) if args.worker_cpus.isdigit() else args.worker_cpus
    eval_arms.CPU_BINDING = args.cpu_binding
    if args.tile_forward:
        eval_arms.TILED_REMAT_TILE_FORWARD = True  # job_config reads it when it builds the worker config
    print(
        f"eval_start model={args.model} arm={args.arm} start_length={start} "
        f"tile_forward={eval_arms.TILED_REMAT_TILE_FORWARD} offload_engine={eval_arms.OFFLOAD_ENGINE}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    texts = load_ultrachat_texts(seed=42)
    holder = {"worker": _build_worker(args.model, args.arm)}

    def probe(length: int) -> ProbeResult:
        print(f"probe_begin length={length}")
        worker = holder["worker"]
        ray.get(worker.__ray_call__.remote(_reset_stats))
        batch = pack_exact_length(tokenizer, texts, length, pad_token_id=int(tokenizer.pad_token_id))

        losses: list[float | None] = []

        def one_step() -> None:
            out = ray.get(worker.forward_backward.remote(batch))
            ray.get(worker.step.remote())
            losses.append(_step_loss(out))

        times, failure = timed_steps(one_step, warmup=WARMUP_STEPS, steps=PROBE_STEPS)
        stats = _worker_stats_or_none(worker)
        failure = _probe_failure(failure, losses, stats, args.max_peak_gib)
        result = ProbeResult(
            length=length,
            passed=failure is None,
            failure=failure,
            step_s=times,
            peak_gpu_mib=stats["peak_gpu_mib"] if stats else None,
            host_rss_gib=stats["host_rss_gib"] if stats else None,
            host_peak_rss_gib=stats.get("host_peak_rss_gib") if stats else None,
        )
        finite = _all_finite(losses)
        # Printed before any restart so a failure is logged even if the restart fails.
        print(
            f"probe_end length={length} passed={result.passed} failure={result.failure} "
            f"peak_gpu_mib={result.peak_gpu_mib} host_rss_gib={result.host_rss_gib} "
            f"host_peak_rss_gib={result.host_peak_rss_gib} "
            f"step_s={[round(t, 1) for t in times]} losses={losses} finite={finite}",
            flush=True,
        )
        if _needs_worker_rebuild(failure):
            _restart_worker(holder, args.model, args.arm)
        return result

    wall, history = climb_then_bisect(start, probe, max_probes=args.max_probes)
    settings = {
        "max_peak_gib": args.max_peak_gib,
        "max_probes": args.max_probes,
        "tile_forward": eval_arms.TILED_REMAT_TILE_FORWARD,
        "offload_engine": eval_arms.OFFLOAD_ENGINE,
        "pin_memory_backend": eval_arms.PIN_MEMORY_BACKEND,
        "worker_cpus": eval_arms.WORKER_CPUS,
        "cpu_binding": eval_arms.CPU_BINDING,
        "tiled_remat_token_budget": eval_arms.TILED_REMAT_TOKEN_BUDGET,
    }
    write_history(args.out, args.model, args.arm, wall, history, settings=settings)
    print(f"eval_done wall={wall} probes={len(history)} out={args.out}")
    ray.get(holder["worker"].destroy.remote())


if __name__ == "__main__":
    main()
