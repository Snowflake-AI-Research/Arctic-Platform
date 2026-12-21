"""Profile one replica's engine for a window of engine steps with vLLM's own torch profiler.

``ModelConfig.engine_step_profile`` reaches replica 0 only (``ReplicaPool._initialize_workers``). That replica's
``InferenceWorker`` sets vLLM's ``profiler_config`` (:func:`profiler_config`) and starts one session on rank 0
(:func:`start`). vLLM's worker profiler counts engine steps from there: it records steps ``start_step`` to
``start_step + num_steps - 1`` and stops itself, writing a Chrome trace and its kernel table into the session's
directory. :func:`take` reads those files until acknowledged; ``InferenceWorker.drain_metrics`` returns them as
``engine_step_profile`` in that replica's payload.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger("arctic_platform.inference.server")

# A larger file stays in the rank-0 process's directory (path logged) instead of travelling through drain_metrics.
MAX_SHIPPED_BYTES = 512 * 1024**2
# How often the profiled replica asks rank 0 whether its session has ended.
POLL_S = 10.0
TAKE_RETRIES = 3


def profiler_config(directory: str) -> Any:
    """vLLM's profiler settings for a session: CPU and CUDA activity, no stacks or shapes, plain JSON, engine only."""
    from vllm.config import ProfilerConfig

    return ProfilerConfig(
        profiler="torch",
        torch_profiler_dir=directory,
        torch_profiler_activities=["CPU", "CUDA"],
        torch_profiler_with_stack=False,
        # Plain text, so a reader that decodes every log file as UTF-8 can carry it.
        torch_profiler_use_gzip=False,
        ignore_frontend=True,
    )


def start(worker: Any, start_step: int, num_steps: int) -> bool:
    """On rank 0, start vLLM's profiler for steps ``start_step .. start_step + num_steps - 1``; other ranks do nothing."""
    # With data parallelism every engine core has its own rank 0.
    if worker.rank != 0 or worker.parallel_config.data_parallel_index != 0:
        return False
    worker.profile(True, "engine_steps", delay_iterations=start_step, max_iterations=num_steps)
    return True


def take(worker: Any) -> dict[str, bytes] | None:
    """On rank 0 once the session has ended, return its files by name without removing them.

    ``None`` on other ranks and while the session waits for its first step or is still recording.
    """
    if worker.rank != 0 or worker.parallel_config.data_parallel_index != 0:
        return None
    profiler = worker.profiler
    if profiler is not None and profiler._active:
        # take runs between engine steps. vLLM stops only at the step after the window, so end a window whose last
        # step has run (an idle engine takes no further step) and a session whose start failed at step K.
        if profiler.is_running and profiler._profiling_for_iters == profiler._max_iters:
            profiler.stop()
        elif not profiler.is_running and profiler._active_iteration_count >= profiler._delay_iters:
            profiler.stop()
        else:
            return None
    worker.profiler = None  # frees the recorded events; later steps run unprofiled
    directory = worker.profiler_config.torch_profiler_dir
    if not os.path.isdir(directory):
        return {}
    files: dict[str, bytes] = {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        size = os.path.getsize(path)
        if size > MAX_SHIPPED_BYTES:
            logger.warning("engine step profile: %s is %d bytes, over %d; left on this host", path, size,
                           MAX_SHIPPED_BYTES)
            continue
        with open(path, "rb") as file:
            files[name] = file.read()
    return files


def ack(worker: Any, names: list[str]) -> None:
    """Remove files only after the frontend has received them."""
    if worker.rank != 0 or worker.parallel_config.data_parallel_index != 0:
        return
    directory = worker.profiler_config.torch_profiler_dir
    if not os.path.isdir(directory):
        return
    for name in names:
        if os.path.basename(name) != name or name in ("", ".", ".."):
            raise ValueError("invalid profile filename")
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            os.remove(path)
    if not os.listdir(directory):
        os.rmdir(directory)
