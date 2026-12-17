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

"""The two prime-rl lines this integration runs on, behind one surface.

- The micro-batch line (``prime_rl.transports``, the pinned release): the orchestrator packs
  micro batches for the trainer, trainer and inference server hand a policy over with the
  ready/started/finished broadcast markers, ``rl`` starts one env server per env, and a run
  lives in ``run_dir``.
- The sample line (``prime_rl.transport``): the orchestrator ships one ``TrainingSample`` per
  branch and the trainer packs them, a filesystem broadcast is committed by its ``STABLE``
  marker, the orchestrator starts its own env servers, and a run lives in
  ``orchestrator.output_dir``. Its trainer config adds ``trainer.ref_kl``, AdamW ``eps``, the
  ``custom`` loss and frozen models reachable through several base URLs. Its orchestrator resumes
  with ``ckpt.resume_step`` from ``checkpoints/step_N/orchestrator/``; versions that mark a complete
  step checkpoint with ``prime_rl.orchestrator.ckpt.DONE_MARKER`` can be resumed by the launcher.
"""

import importlib.util
import re
import shutil
from pathlib import Path
from typing import Any

import prime_rl.configs.trainer as _trainer_configs

SAMPLE_LINE = importlib.util.find_spec("prime_rl.transport") is not None


def _orchestrator_done_marker() -> str | None:
    if not SAMPLE_LINE:
        return None
    try:
        from prime_rl.orchestrator import ckpt
    except ImportError:
        return None
    return getattr(ckpt, "DONE_MARKER", None)


ORCHESTRATOR_DONE_MARKER = _orchestrator_done_marker()
"""The file the sample line's orchestrator writes last into a step checkpoint, once its files are complete.
None on the micro-batch line, whose single ``progress.pt`` is atomic, and on versions without it."""
ATTEMPT_DIR = re.compile(r"^attempt_(\d+)$")

CISPOLossConfig = getattr(_trainer_configs, "CISPOLossConfig", None)
CustomLossConfig = getattr(_trainer_configs, "CustomLossConfig", None)
IPOLossConfig = _trainer_configs.IPOLossConfig

STABLE_MARKER = "STABLE"


def train_envs(orchestrator: Any) -> list[Any]:
    """The orchestrator's train envs (``train.source`` or ``train.env``)."""
    train = orchestrator.train
    return list(train.env if SAMPLE_LINE else train.source)


def base_urls(value: str | list[str]) -> list[str]:
    """A client's base URLs without trailing slashes: one URL, or the sample line's list."""
    return [url.rstrip("/") for url in ([value] if isinstance(value, str) else value)]


def set_base_url(client: Any, url: str) -> None:
    client.base_url = [url] if SAMPLE_LINE else url


def run_dir(config: Any) -> Path:
    """Where the orchestrator writes its rollouts, broadcasts, checkpoints and logs."""
    return config.orchestrator.output_dir if SAMPLE_LINE else config.run_dir


def keep_previous_logs(log_dir: Path) -> Path | None:
    """Move a previous launch's logs into ``log_dir/attempt_<k>/`` (k = 1, 2, ...), so a relaunch, which
    reopens every log, keeps them. Returns the attempt dir, or None when there were none."""
    previous = [path for path in log_dir.iterdir() if ATTEMPT_DIR.match(path.name) is None] if log_dir.exists() else []
    if not previous:
        return None
    attempts = [int(match.group(1)) for path in log_dir.iterdir() if (match := ATTEMPT_DIR.match(path.name))]
    attempt_dir = log_dir / f"attempt_{max(attempts, default=0) + 1}"
    attempt_dir.mkdir()
    for path in previous:
        shutil.move(path, attempt_dir / path.name)
    return attempt_dir


def adamw_eps(optim: Any) -> float:
    """The AdamW eps of the trainer config, else torch.optim.AdamW's default, which the native trainer uses."""
    return float(getattr(optim, "eps", 1e-8))


def ref_kl_adv_clip(trainer: Any) -> float | None:
    """``trainer.ref_kl.adv_clip``: the sample line's clip on the ref_kl advantage. None when unset or absent."""
    ref_kl = getattr(trainer, "ref_kl", None)
    return None if ref_kl is None else ref_kl.adv_clip


def adv_tau(loss: Any) -> float:
    """The loss's scale of the rl advantage. The custom loss has none: it scales by 1."""
    return float(getattr(loss, "adv_tau", 1.0))


def trainer_monitors(trainer: Any) -> tuple[Any, Any]:
    """The trainer's W&B and file monitor configs."""
    if SAMPLE_LINE:
        return trainer.wandb, trainer.file_monitor
    return trainer.monitors.wandb, trainer.monitors.file


class Monitors:
    """The trainer-side metric monitors of either line."""

    async def setup(self, trainer: Any, *, output_dir: Path, run_config: Any) -> None:
        wandb, file = trainer_monitors(trainer)
        if SAMPLE_LINE:
            from prime_rl.utils.monitor import setup_monitor

            self.monitor = setup_monitor(
                wandb_config=wandb,
                output_dir=output_dir,
                run_config=run_config,
                snowflake_config=trainer.snowflake,
                file_config=file,
                component="trainer",
            )
        else:
            from prime_rl import monitors

            await monitors.setup(
                producer="trainer", wandb=wandb, file=file, output_dir=output_dir, run_config=run_config
            )

    async def log(self, metrics: dict[str, Any], step: int) -> None:
        if SAMPLE_LINE:
            self.monitor.log(metrics, step=step)
        else:
            from prime_rl import monitors

            await monitors.log(metrics, step=step)

    async def finalize(self) -> None:
        if SAMPLE_LINE:
            if getattr(self, "monitor", None) is not None:
                self.monitor.close()
        else:
            from prime_rl import monitors

            await monitors.finalize()


class SampleBatchReceiver:
    """The sample line's filesystem rollouts of one run: ``rollouts/step_<N>/train_rollouts.bin``.

    prime-rl's own receiver reads every run of a multi-run trainer; the worker trains exactly one."""

    def __init__(self, run_dir: Path, step: int) -> None:
        from prime_rl.transport.types import training_batch_decoder

        self.rollout_dir = run_dir / "rollouts"
        self.step = step
        self.decoder = training_batch_decoder(False)

    def path(self) -> Path:
        return self.rollout_dir / f"step_{self.step}" / "train_rollouts.bin"

    def can_receive(self) -> bool:
        return self.path().exists()

    def receive(self) -> list[Any]:
        from prime_rl.transport.types import decode_training_batch

        batch = decode_training_batch(self.decoder, self.path().read_bytes())
        if batch.step != self.step:
            raise RuntimeError(f"The rollouts of step {self.step} carry step {batch.step}")
        self.step += 1
        return list(batch.examples)


class _ProcessGroup:
    """Launcher subprocesses, each logging to its own file and watched by a monitor thread; leaving
    the context terminates them all."""

    def __init__(self) -> None:
        self.processes: list[Any] = []
        self.monitor_threads: list[Any] = []
        self.error_queue: list[Exception] = []
        self.stop_events: dict[str, Any] = {}

    def __enter__(self) -> "_ProcessGroup":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        from prime_rl.utils.process import cleanup_processes
        from prime_rl.utils.process import cleanup_threads

        cleanup_threads(self.monitor_threads)
        cleanup_processes(self.processes)

    def start(self, name: str, cmd: list[str], env: dict[str, str], log_path: Path) -> None:
        from subprocess import Popen
        from threading import Event
        from threading import Thread

        from prime_rl.utils.process import monitor_process

        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as log_file:
            process = Popen(cmd, env=env, stdout=log_file, stderr=log_file)
        self.processes.append(process)
        stop_event = Event()
        self.stop_events[name] = stop_event
        thread = Thread(target=monitor_process, args=(process, stop_event, self.error_queue, name), daemon=True)
        thread.start()
        self.monitor_threads.append(thread)

    def wait(self, *names: str) -> None:
        events = [self.stop_events[name] for name in names]
        while True:
            if self.error_queue:
                raise self.error_queue[0]
            pending = [event for event in events if not event.is_set()]
            if not pending:
                return
            pending[0].wait(timeout=1)


if SAMPLE_LINE:
    ProcessGroup: type = _ProcessGroup
else:
    from prime_rl.utils.process import ProcessGroup  # noqa: F401


def batch_receiver(run_dir: Path, step: int, transport: Any) -> Any:
    """Receives the orchestrator's batch of each step, from ``step`` on: micro batches on the
    micro-batch line, training samples on the sample line (filesystem rollout transport only)."""
    if SAMPLE_LINE:
        if transport is not None and transport.type != "filesystem":
            raise ValueError("Cortex runs of this prime-rl version receive rollouts through the filesystem transport.")
        return SampleBatchReceiver(run_dir, step)
    from prime_rl.transports.batch import setup_batch_receiver

    return setup_batch_receiver(run_dir, 0, step, transport)
