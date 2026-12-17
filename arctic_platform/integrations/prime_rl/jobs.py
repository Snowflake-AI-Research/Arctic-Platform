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

"""Cortex job lifecycle over SnowAPI: create, wait for RUNNING, cancel.

The create body is built here rather than through ``arctic_platform``'s config
adapter, which cannot express the ``prime_rl`` model provider the training
sub-job runs on.
"""

import os
import time
from typing import Any

import httpx
from prime_rl.utils.logger import get_logger
from tenacity import Retrying
from tenacity import retry_if_exception
from tenacity import stop_after_attempt
from tenacity import wait_exponential_jitter

from arctic_platform.client.credentials import CredentialProvider
from arctic_platform.client.credentials import CredentialRefreshError
from arctic_platform.client.credentials import StaticPatProvider
from arctic_platform.client.credentials import is_auth_expired
from arctic_platform.client.credentials import json_body
from arctic_platform.client.credentials import worth_checking_for_expiry

from . import _prime_rl
from .config import CortexConnectionConfig
from .config import CortexRLConfig
from .config import CortexTeacherConfig

JOB_TERMINAL_STATES = ("failed", "done", "completed", "terminated", "cancelled", "canceled")
SUB_JOB_TYPES = ("training", "sampling")


def short_state(status: Any) -> str:
    """``JOB_STATE_RUNNING`` -> ``running``."""
    return str(status or "").lower().removeprefix("job_state_")


def sub_job_id(job_id: str, job_type: str, index: int = 0) -> str:
    return f"{job_id}:{job_type}:{index}"


def teacher_sub_job_indices(config: CortexRLConfig) -> dict[str, int]:
    """Each teacher's sampling sub-job in the policy's job under ``same_job``: the policy's sampler is
    ``sampling:0``, the teachers follow in config order. Empty under ``separate``."""
    if config.cortex.teacher_layout != "same_job":
        return {}
    return {teacher.name: index for index, teacher in enumerate(config.cortex.teachers, start=1)}


def training_sub_job(config: CortexRLConfig) -> dict[str, Any]:
    model = config.trainer.model
    optim = config.trainer.optim
    training = config.cortex.training
    dp_size = training.num_gpus // training.sp_size
    training_config: dict[str, Any] = {
        "max_seq_len": model.seq_len,
        "train_batch_size": dp_size,
        "n_gpus": training.num_gpus,
        "mb_spec": {"max_tokens_per_mb": training.max_tokens_per_mb or model.seq_len},
        "optimizer": {
            "name": "AdamW",
            "lr": optim.lr,
            "weight_decay": optim.weight_decay,
            "betas": [optim.betas1, optim.betas2],
            "eps": _prime_rl.adamw_eps(optim),
        },
        "ds_config": {
            "train_micro_batch_size_per_gpu": 1,
            "train_batch_size": dp_size,
            "gradient_accumulation_steps": 1,
            "bf16": {"enabled": True},
            "zero_optimization": {"stage": training.zero_stage, "reduce_scatter": True},
        },
    }
    if model.attn != "auto":
        training_config["attn_implementation"] = model.attn
    if optim.max_norm is not None:
        training_config["gradient_clipping"] = optim.max_norm

    if training.moe:
        # MoE provider: expert parallelism, grouped MoE matmul, DeepEP, and the chunked LM head
        # (the fused cross-entropy head returns only a loss, never the logprobs GRPO needs; the
        # chunked head computes them token chunk by token chunk, as the native trainer does).
        # Cortex rejects a reduce_dtype here: it always reduces gradients in fp32.
        training_config["model_provider"] = "arctic"
        training_config["ep_size"] = model.ep
        training_config["prime_rl"] = {
            "seq_len": model.seq_len,
            "ep_comm_backend": "deepep",
            "optimization_dtype": model.optimization_dtype,
            "moe_use_grouped_mm": True,
            "fused_lm_head_token_chunk_size": model.fused_lm_head_token_chunk_size,
            "fp32_lm_head": getattr(model, "fp32_lm_head", False),
            "fused_cross_entropy": False,
            **training.prime_rl,
        }
        if model.ep == 1:
            # Without expert parallelism Cortex reads the LM head settings at the top level only.
            for key in ("fp32_lm_head", "fused_lm_head_token_chunk_size"):
                if training_config["prime_rl"][key] is not None:
                    training_config[key] = training_config["prime_rl"][key]
        if model.attn != "auto":
            training_config["attn_impl"] = model.attn
        if training.sp_size > 1:
            training_config["sp_size"] = training.sp_size
        if model.ac is not None:
            ac_config: dict[str, Any] = {"mode": model.ac.mode, "freq": model.ac.freq}
            if model.ac_offloading is not None:
                ac_config["offload_config"] = {"enabled": True}
            training_config["ac_config"] = ac_config
    else:
        # Dense model on Cortex's default provider: the model forward returns logits, so GRPO's
        # compute_logprobs needs no MoE/ep/sp block, no chunked LM head, and no per-token temperature.
        if training.model_provider not in (None, "default"):
            training_config["model_provider"] = training.model_provider
        if model.ac is not None:
            training_config["activation_checkpointing"] = True
        if config.fp32_lm_head:
            training_config["fp32_lm_head"] = True
    model_options: dict[str, Any] = {}
    if config.freeze_router:
        model_options["moe"] = {"freeze_router": True}
    if config.fp32_lm_head:
        # Cortex builds without model_options read the fp32_lm_head fields set above instead.
        model_options["lm_head"] = {"fp32": True}
    if model_options:
        training_config["model_options"] = model_options
    if config.trainer.enable_router_replay:
        training_config["router_replay"] = {
            "enabled": True,
            "mode": config.cortex.router_replay.mode,
            "max_cache_bytes": config.cortex.router_replay.training_cache_bytes,
        }
    training_config.update(training.extra)
    return {
        "job_type": "training",
        "model_name": model.name,
        "dtype": "bfloat16",
        "training_config": training_config,
    }


def _sampling_sub_job(
    config: CortexRLConfig,
    model_name: str,
    seq_len: int,
    num_gpus: int,
    gpu_memory_utilization: float,
    vllm_config: dict[str, Any],
) -> dict[str, Any]:
    """A sampling sub-job with the run's LM head and recurrent-state cache: Cortex copies neither from the
    training sub-job, and a teacher's job has none."""
    inference_config: dict[str, Any] = {
        "max_seq_len": seq_len,
        "n_gpus": num_gpus,
        "gpu_memory_utilization": gpu_memory_utilization,
        "vllm_config": {
            "max_model_len": seq_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            **vllm_config,
        },
    }
    if config.fp32_lm_head:
        # vllm_config.fp32_lm_head is the spelling of Cortex builds without model_options.
        inference_config["model_options"] = {"lm_head": {"fp32": True}}
        inference_config["vllm_config"]["fp32_lm_head"] = True
    if config.cortex.mamba_cache_dtype != "auto":
        inference_config["vllm_config"]["extra_engine_kwargs"] = {
            **(vllm_config.get("extra_engine_kwargs") or {}),
            "mamba_cache_dtype": config.cortex.mamba_cache_dtype,
        }
    return {
        "job_type": "sampling",
        "model_name": model_name,
        "dtype": "bfloat16",
        "inference_config": inference_config,
    }


def sampling_sub_job(config: CortexRLConfig) -> dict[str, Any]:
    sampling = config.cortex.sampling
    sub_job = _sampling_sub_job(
        config,
        config.orchestrator.model.name,
        config.orchestrator.seq_len,
        sampling.num_gpus,
        sampling.gpu_memory_utilization,
        sampling.vllm_config,
    )
    if config.trainer.enable_router_replay:
        sub_job["inference_config"]["router_replay"] = {
            "enabled": True,
            "max_cache_bytes": config.cortex.router_replay.sampling_cache_bytes,
        }
    return sub_job


def _with_job_settings(body: dict[str, Any], config: CortexRLConfig) -> dict[str, Any]:
    body["idle_timeout_seconds"] = config.cortex.job_idle_timeout()
    if config.cortex.hardware is not None:
        body["hardware"] = config.cortex.hardware
    if config.cortex.image_tag is not None:
        body["debug"] = {"job": {"image_tag": config.cortex.image_tag}}
    return body


def job_body(config: CortexRLConfig, *, load_optimizer_states: bool = True) -> dict[str, Any]:
    """``load_optimizer_states=False`` makes a load of a resumable checkpoint restore the weights only,
    which a checkpoint of another training GPU count needs; Cortex fixes it at creation. Under
    ``same_job`` the teachers' sampling sub-jobs follow the policy's (see ``teacher_sub_job_indices``)."""
    training = training_sub_job(config)
    if not load_optimizer_states:
        training["training_config"]["load_optimizer_states"] = False
    sub_jobs = [training, sampling_sub_job(config)]
    if config.cortex.teacher_layout == "same_job":
        sub_jobs.extend(teacher_sub_job(config, teacher) for teacher in config.cortex.teachers)
    return _with_job_settings({"sub_job_configs": sub_jobs}, config)


def teacher_job_body(config: CortexRLConfig, teacher: CortexTeacherConfig) -> dict[str, Any]:
    """A sampling-only job serving a frozen teacher (the ``separate`` layout)."""
    return _with_job_settings({"sub_job_configs": [teacher_sub_job(config, teacher)]}, config)


def teacher_sub_job(config: CortexRLConfig, teacher: CortexTeacherConfig) -> dict[str, Any]:
    """The sampling sub-job serving a frozen teacher, from the catalog model, a Cortex checkpoint or
    imported weights."""
    assert teacher.model is not None, "an attached teacher has no job body"
    sub_job = _sampling_sub_job(
        config,
        teacher.model,
        config.teacher_max_seq_len(teacher),
        teacher.num_gpus,
        teacher.gpu_memory_utilization,
        teacher.vllm_config,
    )
    if teacher.external_stage_path is not None:
        sub_job["source_checkpoint_info"] = {"external_stage_path": teacher.external_stage_path}
    if teacher.checkpoint_id is not None:
        sub_job["source_checkpoint_info"] = {
            "checkpoint_id": teacher.checkpoint_id,
            "source_job_id": teacher.source_job_id,
        }
    return sub_job


def sub_job_table(config: CortexRLConfig) -> list[tuple[str, str, str, int]]:
    """``(job, sub-job, serves, GPUs)`` of every sub-job of the job bodies, in job and sub-job order."""
    rows = [
        ("policy", "training:0", "training", config.cortex.training.num_gpus),
        ("policy", "sampling:0", "policy", config.cortex.sampling.num_gpus),
    ]
    indices = teacher_sub_job_indices(config)
    for teacher in config.cortex.teachers:
        if teacher.name in indices:
            rows.append(("policy", f"sampling:{indices[teacher.name]}", teacher.name, teacher.num_gpus))
        elif teacher.job_id is None:
            rows.append((f"teacher {teacher.name}", "sampling:0", teacher.name, teacher.num_gpus))
    return rows


def _is_transient(error: BaseException) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)


class CortexJobs:
    """SnowAPI control plane of one Cortex endpoint, authenticated with a PAT."""

    def __init__(self, connection: CortexConnectionConfig, request_timeout: float):
        pat = os.environ.get(connection.pat_env_var)
        if not pat:
            raise ValueError(f"Cortex needs a programmatic access token in ${connection.pat_env_var}.")
        self.credentials: CredentialProvider = StaticPatProvider(pat)
        self.prefix = (
            f"https://{connection.host}/api/v2/databases/{connection.database}"
            f"/schemas/{connection.schema_name}/{connection.endpoint}"
        )
        # Auth headers go on each request, from the provider, not on the client.
        self.client = httpx.Client(timeout=request_timeout)

    def _send(self, method: str, path: str, *, retry_on=_is_transient, **kwargs: Any) -> dict[str, Any]:
        # An expired token is a sign-in rejection before the request reaches the
        # training service, so the server did no work and one auth retry is safe on
        # every call, create included. It is separate from the transient retries
        # below and happens at most once per call, so it can never loop.
        refreshed = False

        def exchange(auth: dict[str, str]) -> httpx.Response:
            headers = {**(kwargs.get("headers") or {}), **auth}
            return self.client.request(method, f"{self.prefix}{path}", **{**kwargs, "headers": headers})

        def attempt() -> dict[str, Any]:
            nonlocal refreshed
            sent = self.credentials.headers()
            response = exchange(sent)
            if (
                not refreshed
                and worth_checking_for_expiry(self.credentials, response.status_code, len(response.content))
                and is_auth_expired(
                    response.status_code, json_body(response.headers.get("content-type"), response.content)
                )
            ):
                refreshed = True
                try:
                    response = exchange(self.credentials.refresh(sent))
                except CredentialRefreshError:
                    pass  # nothing else to try: the original answer stands
            if response.is_error:
                # Carry the server's reason (e.g. a model-catalog rejection) into the error.
                raise httpx.HTTPStatusError(
                    f"Cortex {method} {path} returned {response.status_code}: {response.text[:2000]}",
                    request=response.request,
                    response=response,
                )
            return response.json() if response.content.strip() else {}

        retrying = Retrying(
            retry=retry_if_exception(retry_on),
            stop=stop_after_attempt(8),
            wait=wait_exponential_jitter(initial=1.0, max=30.0),
            reraise=True,
        )
        return retrying(attempt)

    def create(self, body: dict[str, Any]) -> str:
        # A create is only retried when it provably never reached the server, so a retry
        # cannot leave a duplicate job holding GPUs.
        created = self._send("POST", "", json=body, retry_on=lambda e: isinstance(e, httpx.ConnectError))
        return created["job_id"]

    def get(self, job_id: str) -> dict[str, Any]:
        job = self._send("GET", f"/{job_id}")
        return job.get("job", job)

    def cancel(self, job_id: str) -> None:
        # Cortex refuses to cancel a session that already ended (409); it holds no GPUs then.
        if short_state(self.get(job_id).get("status")) in JOB_TERMINAL_STATES:
            return
        self._send("POST", f"/{job_id}:cancel")

    def delete_checkpoint(self, job_id: str, checkpoint_id: str) -> None:
        """Delete a checkpoint from a job's store; the job may have ended. One already gone (404) is done."""
        try:
            self._send("DELETE", f"/{job_id}/checkpoints/{checkpoint_id}")
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise

    def wait_running(self, job_id: str, timeout: float) -> dict[str, Any]:
        logger = get_logger()
        deadline = time.monotonic() + timeout
        last_state = None
        while time.monotonic() < deadline:
            job = self.get(job_id)
            state = short_state(job.get("status"))
            if state != last_state:
                logger.info(f"Cortex job {job_id} is {state}")
                last_state = state
            if state == "running":
                return job
            if state in JOB_TERMINAL_STATES:
                sub_jobs = ", ".join(
                    f"{short_state(sub.get('job_type')).removeprefix('job_type_')}={short_state(sub.get('status'))}"
                    for sub in job.get("sub_jobs") or []
                )
                raise RuntimeError(
                    f"Cortex job {job_id} ended {state} before running (reason={job.get('reason')!r}, "
                    f"sub_jobs=[{sub_jobs}])"
                )
            time.sleep(10)
        raise TimeoutError(f"Cortex job {job_id} did not reach RUNNING within {timeout:.0f}s")

    def close(self) -> None:
        self.client.close()
