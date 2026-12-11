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

"""ArcticRLRayClient -- in-process Ray client for RL training.

All jobs (training, sampling, log-prob) are initialized automatically at
construction time.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import ray
from ray.util.placement_group import remove_placement_group

from arctic_platform.common import packed_rows
from arctic_platform.rl.config import ArcticRLClientConfig
from arctic_platform.rl.ray_server import ArcticRLRayServer
from arctic_platform.rl.ray_server import ArcticRLRayServerState
from arctic_platform.rl.ray_server import create_arctic_rl_ray_server_state
from arctic_platform.rl.utils.debug import pr0

ENABLE_TIMERS = False
if ENABLE_TIMERS:
    from arctic_platform.rl.utils.debug import SynchronizedWallClockTimerSimple

    timers = SynchronizedWallClockTimerSimple(wall_clock_breakdown=True)
else:
    from arctic_platform.rl.utils.debug import SynchronizedWallClockTimerSimpleDummy

    timers = SynchronizedWallClockTimerSimpleDummy(wall_clock_breakdown=True)

logger = logging.getLogger(__name__)


def _trace_call(op: str, batch: dict, started: float) -> None:
    """``ARCTIC_TRACE=1``: one ``arctic-trace`` line per call, same fields as the transports print, so the on-prem and
    Cortex clients can be compared. The call here hands the batch to the Ray server, so there is no upload or poll."""
    if os.environ.get("ARCTIC_TRACE", "").lower() not in {"1", "true", "yes"}:
        return
    from arctic_platform.client import trace

    trace.emit(f"call op={op} total={time.monotonic() - started:.1f}s {trace.describe(batch)}")


class ArcticRLRayClient:
    """In-process Ray client for RL training.

    Jobs are created automatically during ``__init__`` for each engine type.

    Parameters
    ----------
    config : ArcticRLClientConfig
        Connection parameters, model name, and GPU allocation.
    """

    def __init__(self, config: ArcticRLClientConfig, rl_server_state: ArcticRLRayServerState) -> None:
        self.config = config

        pr0(f"[ArcticRLRayClient] entry: config: {config=} {rl_server_state=}")

        if config.training_job_id is not None:
            # Reconnect mode: attach to pre-existing jobs without calling /initialize.
            # Populated by reconnect_config(); used when passing a client across Ray
            # process boundaries where the live object cannot be serialized.
            # The other process owns the state actor and its placement group.
            self._owns_server_state = False
            self._training_job_id = config.training_job_id
            self._sampling_job_id = config.sampling_job_id
            self._log_prob_job_id = config.log_prob_job_id

            self._arctic_rl_ray_server_state = rl_server_state
        else:
            self._owns_server_state = True
            self._training_job_id: int | None = None
            self._sampling_job_id: int | None = None
            self._log_prob_job_id: int | None = None
            self._arctic_rl_ray_server_state = create_arctic_rl_ray_server_state(
                training_gpus=config.training_gpus,
                sampling_gpus=config.sampling_gpus,
                log_prob_gpus=config.log_prob_gpus,
                log_prob_engine=config.log_prob_engine,
                colocate=config.colocate,
            )
            try:
                self._initialize_jobs(config)
            except BaseException:
                try:
                    self._cleanup_failed_initialization()
                except BaseException:
                    # Initialization's exception is the actionable root cause.
                    # Cleanup is best-effort and must never replace it.
                    logger.warning("Unexpected partial-state cleanup failure", exc_info=True)
                raise

        self._arctic_rl_ray_server = ArcticRLRayServer(self._arctic_rl_ray_server_state)
        pr0(
            "[ArcticRLRayClient] exit: created arctic_rl_ray_server:"
            f" {self._arctic_rl_ray_server=} {self._arctic_rl_ray_server_state=}"
        )

    def _request_body(self, batch: dict) -> dict:
        """``batch`` as the server is sent it: one packed-rows frame when ``config.packed_requests`` is on, as the
        unified client does for every backend (the server decodes either). Unset, it is off here: the server is in
        this process, so packing saves no transfer."""
        packed = packed_rows.resolve_requested(self.config.packed_requests, default=False)
        return packed_rows.pack_for_wire(batch) if packed else batch

    def reconnect_config(self) -> ArcticRLClientConfig:
        """Return a serializable config that reconnects to the same pre-existing jobs.

        The returned config can be passed to ``ArcticRLClient()`` in another
        process (e.g. a Ray actor) to connect to the same jobs without calling
        ``initialize`` again.

        Example::

            # driver
            client = ArcticRLClient(config)
            rc = client.reconnect_config()   # plain Pydantic model — Ray-serializable

            # Ray actor
            actor_client = ArcticRLClient(rc)   # reconnects, no /initialize
        """
        return ArcticRLClientConfig(
            model_name=self.config.model_name,
            training_job_id=self._training_job_id,
            sampling_job_id=self._sampling_job_id,
            log_prob_job_id=self._log_prob_job_id,
        )

    def get_server_state(self) -> ArcticRLRayServerState:
        return self._arctic_rl_ray_server_state

    # ------------------------------------------------------------------
    # Job initialization
    # ------------------------------------------------------------------

    def _initialize_jobs(self, config: ArcticRLClientConfig) -> None:
        if self.config.training_gpus > 0:
            data = self._post_initialize("training")
            self._training_job_id = data["job_id"]

        if self.config.sampling_gpus > 0:
            data = self._post_initialize("sampling")
            self._sampling_job_id = data["job_id"]

        if self.config.log_prob_gpus > 0:
            data = self._post_initialize("log_prob")
            self._log_prob_job_id = data["job_id"]

    def _post_initialize(self, job_type: str) -> dict[str, Any]:
        job_config: dict[str, Any] = {
            "model_name": self.config.model_name,
            "job_type": job_type,
            "arctic_inference_config": self.config.arctic_inference_config,
            "full_determinism": self.config.full_determinism,
            "seed": self.config.seed,
        }
        use_deepspeed = job_type == "training" or (
            job_type == "log_prob" and self.config.log_prob_engine == "deepspeed"
        )

        if use_deepspeed:
            if self.config.ds_config:
                job_config["ds_config"] = self.config.ds_config
            if job_type == "training" and self.config.training_config is not None:
                job_config["training_config"] = self.config.training_config
                job_config["ds_config"] = self.config.ds_config
            elif job_type == "log_prob":
                # Treat log_prob like training: send the base ds_config plus a
                # dedicated log_prob_config. The worker builds a forward-only
                # (no-optimizer) engine from log_prob_config.
                job_config["ds_config"] = self.config.ds_config
                if self.config.log_prob_ds_config is not None:
                    job_config["log_prob_config"] = self.config.log_prob_ds_config
            else:
                job_config["ds_config"] = self.config.ds_config
            # this config is usually the same for any DeepspeedWorker job type - e.g. activating zorro - but it could be made job-type-specific as well, similar to do `ds_config`
            job_config["ds_worker_config"] = self.config.ds_worker_config
            if job_type == "training":
                job_config["checkpoint_path"] = self.config.checkpoint_path
                job_config["cuda_ipc"] = self.config.cuda_ipc
                job_config["low_memory"] = self.config.low_memory
        else:
            if self.config.arctic_inference_config:
                job_config["arctic_inference_config"] = self.config.arctic_inference_config
            if self.config.vllm_config:
                job_config["vllm_config"] = self.config.vllm_config

        resp = ray.get(self._arctic_rl_ray_server_state.initialize.remote(job_config))
        return resp

    def _cleanup_failed_initialization(self) -> None:
        """Release state resources when construction fails after actor creation."""
        server_pg = None
        try:
            server_pg = ray.get(self._arctic_rl_ray_server_state.get_server_placement_group.remote())
        except BaseException:
            logger.warning("Failed to read partial Ray server placement group", exc_info=True)
        try:
            ray.get(self._arctic_rl_ray_server_state.shutdown.remote())
        except BaseException:
            logger.warning("Failed to clean up partially initialized Ray server state", exc_info=True)
        finally:
            try:
                ray.kill(self._arctic_rl_ray_server_state)
            except Exception:
                logger.warning("Failed to kill partially initialized Ray server state", exc_info=True)
            if server_pg is not None:
                try:
                    remove_placement_group(server_pg)
                except Exception:
                    logger.warning("Failed to remove partial Ray server placement group", exc_info=True)

    async def _destroy_job(self, job_id: int, job_type: str) -> None:
        response = await self._arctic_rl_ray_server.destroy(job_id, job_type)
        print(f"[ArcticRLRayClient] destroy_job OUTPUT: {response.keys()=}")

    # ------------------------------------------------------------------
    # Job ID properties
    # ------------------------------------------------------------------

    @property
    def training_job_id(self) -> int:
        if self._training_job_id is None:
            raise ValueError("No training job initialized.")
        return self._training_job_id

    @property
    def sampling_job_id(self) -> int:
        if self._sampling_job_id is None:
            raise ValueError("No sampling job initialized.")
        return self._sampling_job_id

    @property
    def log_prob_job_id(self) -> int | None:
        return self._log_prob_job_id

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    async def fwd_bwd(
        self,
        batch: dict,
        processing: dict | None = None,
    ) -> dict[str, Any]:
        """Forward-backward pass on the training engine.

        Parameters
        ----------
        batch:
            AP ``{"batch", "meta", "processing"}``. Model inputs and batch-dim
            RL tensors (``advantages``, ``loss_mask``, shifted log-probs, …)
            live in ``batch`` so DP shards them. Scalars stay in ``meta``.
            Cortex ``{"kwargs", "context"}`` is accepted and rewritten at unpack.

            **Log-prob convention (``_shifted`` suffix contract):**
            All log-prob tensors in ``batch`` must follow the roll(-1)
            convention — ``tensor[i]`` is the log-prob of *the next token*
            (``input_ids[i+1]``), matching how the server computes current
            log-probs (``labels = torch.roll(input_ids, shifts=-1)``).
            The ``_shifted`` suffix encodes this:

            - ``old_log_probs_shifted`` — behavioral policy log-probs after roll
            - ``prox_logp_shifted``     — proximal log-probs after roll
            - ``ref_log_probs_shifted`` — reference policy log-probs after roll

            Framework adapters are responsible for applying the roll before
            setting these keys.  Adapters that get logprobs from
            ``fwd_no_grad`` (VERL, SkyRL) receive them pre-shifted from the
            server.  Adapters using vLLM rollout logprobs directly (AReaL)
            must apply ``torch.roll(logprobs, shifts=-1)`` client-side first.

        processing:
            Optional processing descriptor::

                {
                    "loss_fn": "arctic_platform.rl.processors.grpo_loss",
                    "config": {"eps_clip": 0.2, ...},   # per-step, can change
                    "post": [],                          # post-forward processors
                }

            When provided the server uses ``run_pipeline`` with the named loss
            function instead of the hardcoded loss_config baked in at job init.
            Pass ``None`` (default) to use the server's legacy loss_config path.
        """
        pr0(f"[ArcticRLRayClient] fwd_bwd INPUT: {batch.keys()=} {processing=}")
        tname_e2e = timers.start("xyz arctic_rl.ray_client fwd_bwd")
        tname = timers.start("xyz arctic_rl.ray_client incoming processing 1")
        if processing is not None:
            batch = {**batch, "processing": processing}
        timers.stop_and_print_elapsed(tname)
        started = time.monotonic()
        sent = self._request_body(batch)
        response = await self._arctic_rl_ray_server.forward_backward(self.training_job_id, sent)
        _trace_call("forward-backward", sent, started)
        # tname = timers.start("xyz arctic_rl.ray_client outgoing processing 2")
        # response["batch"] = tensorize(response["batch"])
        # timers.stop_and_print_elapsed(tname)
        pr0(f"[ArcticRLRayClient] fwd_bwd OUTPUT: {response.keys()=}")
        timers.stop_and_print_elapsed(tname_e2e)
        return response

    async def fwd_no_grad(self, batch: dict, reference_model: bool) -> dict[str, Any]:
        """Forward-only pass (no gradient) on the training engine."""
        job_id = self.log_prob_job_id if reference_model else self.training_job_id
        pr0(f"[ArcticRLRayClient] fwd_no_grad INPUT: {batch.keys()=} {reference_model=} {job_id=}")
        started = time.monotonic()
        sent = self._request_body(batch)
        response = await self._arctic_rl_ray_server.forward(job_id, sent)
        _trace_call("forward", sent, started)
        pr0(f"[ArcticRLRayClient] fwd_no_grad OUTPUT: {response.keys()=}")
        # response["batch"] = tensorize(response["batch"])
        return response

    async def step(self) -> dict[str, Any]:
        """Optimizer step on the training engine."""
        job_id = self.training_job_id
        pr0(f"[ArcticRLRayClient] step INPUT: {job_id=}")
        response = await self._arctic_rl_ray_server.step(job_id)
        pr0(f"[ArcticRLRayClient] step OUTPUT: {response.keys()=}")
        return response

    async def save_checkpoint(self) -> dict[str, Any]:
        """Save training checkpoint."""
        response = await self._arctic_rl_ray_server.save(self.training_job_id)
        pr0(f"[ArcticRLClient] save_checkpoint OUTPUT: {response.keys()=}")
        return response

    # TODO: implement this
    async def save_weights(self, path: str) -> dict[str, Any]:
        """Tell the sampling engine to reload weights from a checkpoint path.

        Note: disk-based weight sync is not yet fully implemented on the server
        side — this call will warn if the endpoint returns an error.
        """
        raise NotImplementedError("save_weights is not implemented")

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    async def generate(
        self,
        prompts: list[str],
        sampling_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        request = dict(
            prompts=prompts,
            sampling_params=sampling_params,
        )
        resp = await self._arctic_rl_ray_server.generate(self.sampling_job_id, request)

        # import torch
        # path = "/code/users/stas/github/sf/arctic-verl/generate.pickle"
        # torch.save(resp, path)
        # exit()
        # #resp = torch.load(path, weights_only=False)

        return resp["results"]

    # ------------------------------------------------------------------
    # Colocated lifecycle
    # ------------------------------------------------------------------
    # TODO: implement this
    async def sleep_inference(self, level: int = 1) -> dict[str, Any]:
        """Put the sampling inference engine to sleep (free GPU memory)."""
        job_id = self.sampling_job_id
        print(f"ArcticRLRayClient: sleep_inference INPUT: {job_id=} {level=}")
        response = await self._arctic_rl_ray_server.sleep_inference(job_id, level)
        print(f"ArcticRLRayClient: sleep_inference OUTPUT: {response.keys()=}")
        return response

    async def wake_inference(self, tags: list[str] | None = None) -> dict[str, Any]:
        """Wake the sampling inference engine."""
        job_id = self.sampling_job_id
        print(f"ArcticRLRayClient: wake_inference INPUT: {job_id=} {tags=}")
        response = await self._arctic_rl_ray_server.wake_inference(job_id, tags)
        print(f"ArcticRLRayClient: wake_inference OUTPUT: {response.keys()=}")
        return response

    async def reset_prefix_cache(self) -> dict[str, Any]:
        """Reset the prefix cache on the sampling inference engine."""
        job_id = self.sampling_job_id
        print(f"ArcticRLRayClient: reset_prefix_cache INPUT: {job_id=}")
        response = await self._arctic_rl_ray_server.reset_prefix_cache(job_id)
        print(f"ArcticRLRayClient: reset_prefix_cache OUTPUT: {response.keys()=}")
        return response

    async def sleep_training(self, mode: str = "all") -> dict[str, Any]:
        """Offload training state to CPU (sleep training workers).

        mode='all':       Everything (training → inference transition)
        mode='non_lp':    Keep bf16 params, offload rest (before CUDA IPC)
        mode='lp_params': Offload bf16 params only (after CUDA IPC)
        """
        job_id = self.training_job_id
        print(f"ArcticRLRayClient: sleep_training INPUT: {job_id=} {mode=}")
        response = await self._arctic_rl_ray_server.sleep_training(job_id, mode)
        print(f"ArcticRLRayClient: sleep_training OUTPUT: {response.keys()}")
        return response

    async def wake_training(self) -> dict[str, Any]:
        """Reload all training state to GPU (wake training workers)."""
        job_id = self.training_job_id
        print(f"ArcticRLRayClient: wake_training INPUT: {job_id=}")
        response = await self._arctic_rl_ray_server.wake_training(job_id)
        print(f"ArcticRLRayClient: wake_training OUTPUT: {response.keys()=}")
        return response

    async def sleep_log_prob(self) -> dict[str, Any]:
        """Offload the reference (log-prob) DeepSpeed engine to CPU."""
        job_id = self.log_prob_job_id
        if job_id is None:
            return {"status": "no_log_prob_job"}
        print(f"ArcticRLRayClient: sleep_log_prob INPUT: {job_id=}")
        response = await self._arctic_rl_ray_server.sleep_log_prob(job_id)
        print(f"ArcticRLRayClient: sleep_log_prob OUTPUT: {response.keys()=}")
        return response

    async def wake_log_prob(self) -> dict[str, Any]:
        """Reload the reference (log-prob) DeepSpeed engine to GPU."""
        job_id = self.log_prob_job_id
        if job_id is None:
            return {"status": "no_log_prob_job"}
        print(f"ArcticRLRayClient: wake_log_prob INPUT: {job_id=}")
        response = await self._arctic_rl_ray_server.wake_log_prob(job_id)
        print(f"ArcticRLRayClient: wake_log_prob OUTPUT: {response.keys()=}")
        return response

    async def empty_training_cache(self) -> dict[str, Any]:
        """Release PyTorch cached GPU memory on all training workers."""
        job_id = self.training_job_id
        print(f"ArcticRLRayClient: empty_training_cache INPUT: {job_id=}")
        response = await self._arctic_rl_ray_server.empty_training_cache(job_id)
        print(f"ArcticRLRayClient: empty_training_cache OUTPUT: {response.keys()=}")
        return response

    # ------------------------------------------------------------------
    # Weight sync
    # ------------------------------------------------------------------

    async def sync_weights(
        self,
        cuda_ipc: bool | None = None,
        low_memory: bool | None = None,
        strict_checksum: bool = True,
    ) -> dict[str, Any]:
        """Sync training model weights to the sampling engine.

        In non-colocated mode, uses NCCL.  In colocated mode:
        - cuda_ipc=True: zero-copy CUDA IPC (training weights must be on GPU)
        - cuda_ipc=False: CPU file path (works when training is offloaded)

        low_memory only applies to the cuda_ipc path: stream one gathered param
        at a time so peak extra GPU memory is one full param per GPU instead of
        the whole model (avoids OOM on big models, at the cost of round-trips).

        ``cuda_ipc`` / ``low_memory`` default to the training job's config; pass a value to override this call.

        ``checksum_match`` in the response says whether every sampler rank received the trainer's weights (see
        ``ArcticRLRayServer.weight_sync``). ``strict_checksum`` (default ``True``) raises when it is ``False``: a
        sampler with stale or corrupt weights must not keep training silently. Pass ``False`` to only get the dict
        back (see ``checksum_error``) and decide for yourself.
        """
        request: dict[str, Any] = dict(
            source_sub_job_id=self.training_job_id,
            target_sub_job_ids=[self.sampling_job_id],
        )
        if cuda_ipc is not None:
            request["cuda_ipc"] = cuda_ipc
        if low_memory is not None:
            request["low_memory"] = low_memory
        response = await self._arctic_rl_ray_server.weight_sync(self.training_job_id, request)
        pr0(f"[ArcticRLClient] sync_weights OUTPUT: {response.keys()=}")
        if strict_checksum and response.get("checksum_match") is False:
            raise RuntimeError(
                "weight sync did not prove delivery: "
                f"{response.get('checksum_error', 'no detail reported')} "
                f"(sent={response.get('sent_l2_sq')!r} recv={response.get('recv_l2_sq')!r})"
            )
        return response

    async def weight_norm(self) -> dict[str, Any]:
        """Global L2 weight norm of the training and sampling engines.

        Returns ``{"training_norm", "sampling_norm", ...}``. A debug check: ``sync_weights``'s ``checksum_match`` is
        what verifies a sync. A structural refusal or a mismatch disables the check on this client: the response then
        contains ``error_code`` and ``error`` and no norm fields, and a later call returns that without recomputing.
        A sleeping sampler or a raised worker error is reported the same way and the next call tries again.
        """
        response = await self._arctic_rl_ray_server.weight_norm(self.training_job_id, self.sampling_job_id)
        pr0(f"[ArcticRLClient] weight_norm OUTPUT: {response=}")
        return response

    # ------------------------------------------------------------------
    # Log probabilities
    # ------------------------------------------------------------------

    async def log_probs(
        self,
        prompts: list[str],
        completions: list[str] | None = None,
        top_k: int = 1,
    ) -> dict[str, Any]:
        """Compute per-token log probabilities via the log-prob engine."""
        job_id = self.log_prob_job_id
        print(f"[ArcticRLClient] log_probs INPUT: {job_id=} {prompts=} {completions=} {top_k=}")
        request = dict(
            prompts=prompts,
            completions=completions,
            top_k=top_k,
        )
        response = await self._arctic_rl_ray_server.log_probs(job_id, request)
        print(f"[ArcticRLClient] log_probs OUTPUT: {response.keys()=}")
        return response

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def shutdown(self) -> None:
        """Destroy this client's jobs. Only the owner releases the state actor.

        A reconnected client (``config.training_job_id`` set) attaches to a state
        actor another process created. ``destroy`` on that client still tears down
        the jobs, but killing the actor or removing its scheduler placement group
        would take the owner's server down mid-run.
        """
        try:
            for job_type, job_id in [
                ("training", self._training_job_id),
                ("sampling", self._sampling_job_id),
                ("log_prob", self._log_prob_job_id),
            ]:
                if job_id is not None:
                    await self._destroy_job(job_id, job_type)
        finally:
            try:
                if self._owns_server_state:
                    await self._arctic_rl_ray_server.shutdown()
            finally:
                self._owns_server_state = False
                self._training_job_id = None
                self._sampling_job_id = None
                self._log_prob_job_id = None
