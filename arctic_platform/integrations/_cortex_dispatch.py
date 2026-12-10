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
"""A Cortex client behind the surface SkyRL's Arctic integration expects.

Translates the ``arctic_platform.rl`` config SkyRL hands us into a unified
client config with a ``CortexConfig`` backend, wraps ``AsyncArcticRLClient``,
and rewrites the two calls whose shapes diverge on Cortex: ``fwd_bwd`` and
``fwd_no_grad``. Both send the on-prem ``{batch, meta}`` payload through the
Cortex wire. ``fwd_no_grad`` returns the server logprobs under the names
SkyRL reads.

The legacy config is consumed as an input shape only; nothing here extends the
legacy client. Reached via
:mod:`arctic_platform.integrations.skyrl.entrypoint`.
"""

from __future__ import annotations

import asyncio
import warnings
from typing import Any

from arctic_platform.integrations._cortex_shared import restore_left_aligned_logprobs
from arctic_platform.integrations._cortex_shared import to_cortex_fwd_bwd_payload
from arctic_platform.integrations._cortex_shared import to_cortex_fwd_payload
from arctic_platform.rl.config import ArcticRLClientConfig as _LegacyConfig

__all__ = ["create_cortex_client", "legacy_max_seq_len", "placement_timeout"]


def legacy_max_seq_len(legacy: Any) -> int | None:
    """Sequence length for the unified client, or ``None`` to keep its default.

    ``to_cortex`` sizes both sub-jobs from ``max_seq_len`` and drops vLLM's
    ``max_model_len``, so SkyRL's length is carried over here. ``max_model_len``
    wins and the training ``max_length`` is the fallback.
    """
    vllm = getattr(legacy, "vllm_config", None) or {}
    training = getattr(legacy, "training_config", None) or {}
    length = vllm.get("max_model_len")
    if length is None:
        length = training.get("max_length")
    if length is None:
        return None
    return int(length)


def placement_timeout(job_ready_timeout: float, startup_timeout: float | None) -> float:
    """SkyRL's ``startup_timeout`` when it is longer than the client default.

    The client waits ``job_ready_timeout`` (600s). SkyRL's own knob defaults
    lower than that, so a shorter value must not shrink GSM8K's wait.
    """
    if startup_timeout is not None and float(startup_timeout) > float(job_ready_timeout):
        return float(startup_timeout)
    return float(job_ready_timeout)


def _to_unified_config(legacy: _LegacyConfig):
    """Legacy config -> unified client config. Optimizer is merged into
    ``training.ds_config`` so Cortex's sub-job builder can lift it."""
    from arctic_platform.client.config import ArcticClientConfig as U
    from arctic_platform.client.config import CortexConfig
    from arctic_platform.client.config import SamplingConfig
    from arctic_platform.client.config import TrainingConfig

    ds_config = dict(legacy.ds_config or {})
    tc_in = dict(legacy.training_config or {})
    if "optimizer" in tc_in and "optimizer" not in ds_config:
        ds_config["optimizer"] = tc_in["optimizer"]

    # The token budget of a model call (SkyRL's trainer.arctic_rl.max_tokens_per_mb) is a legacy training_config key;
    # Cortex reads it from the training sub-job, which to_cortex fills from ds_worker_config.
    worker_config = dict(legacy.ds_worker_config or {})
    if "mb_spec" in tc_in and "mb_spec" not in worker_config:
        worker_config["mb_spec"] = tc_in["mb_spec"]

    fields: dict[str, Any] = {
        "model_name": legacy.model_name,
        "seed": legacy.seed,
        "training_gpus": legacy.training_gpus,
        "sampling_gpus": legacy.sampling_gpus,
        "log_prob_gpus": legacy.log_prob_gpus,
        "backend": CortexConfig(job_ready_timeout=legacy.job_ready_timeout),
        "packed_requests": legacy.packed_requests,
        "training": TrainingConfig(
            ds_config=ds_config or None,
            ds_worker_config=worker_config or None,
            checkpoint_path=legacy.checkpoint_path,
            full_determinism=legacy.full_determinism,
        ),
        "sampling": SamplingConfig(
            vllm=dict(legacy.vllm_config or {}),
            arctic_inference_config=legacy.arctic_inference_config or None,
        ),
    }
    for k in ("training_job_id", "sampling_job_id", "log_prob_job_id"):
        v = getattr(legacy, k, None)
        if v is not None:
            fields[k] = v
    max_seq_len = legacy_max_seq_len(legacy)
    if max_seq_len is not None:
        fields["max_seq_len"] = max_seq_len
    return U(**fields)


def _warn_when_sharing_without_a_call_budget(unified) -> None:
    worker = unified.training.ds_worker_config or {}
    if worker.get("prefix_sharing") is True and "mb_spec" not in worker:
        warnings.warn(
            "prefix_sharing without trainer.arctic_rl.max_tokens_per_mb: Cortex plans each model call against the "
            "server's default token budget (the request's own max_token_len_per_gpu is not used there). A prompt "
            "group whose prompt and responses exceed it is split across calls and each piece stores the prompt "
            "again, so the speedup shrinks with the split. Set max_tokens_per_mb to at least one group's token "
            "count.",
            stacklevel=3,
        )


def _declaring_skyrl_frame(batch: dict) -> dict:
    """``batch`` declaring ``loss_frame='token_aligned'`` unless it declares a frame itself.

    SkyRL builds ``loss_mask`` (``response_mask``), ``advantages`` and ``old_log_probs`` on the token each belongs to,
    as verl does, and never says so. Cortex scores in the predict-next frame, so a batch that does not declare its
    frame has those tensors read one token off: the first response token is never trained and the last mask cell
    scores the token after the row. Declared, the payload moves all three one column left together.

    ``old_log_probs`` is token-aligned only on a SkyRL that moves it onto the token before sending (the fork's
    ``_align_predict_next_log_probs``, commit ``e8d3ad63``), so the Cortex recipe pins that fork and its launcher
    refuses a checkout without the commit; the upstream ``skyrl-v0.3.0`` trainer sends it predict-next.
    """
    from arctic_platform.common.loss_frame import LOSS_FRAME_KEY
    from arctic_platform.common.loss_frame import TOKEN_ALIGNED

    declared = dict(batch)
    wrapped = isinstance(declared.get("batch"), dict)
    key = "meta" if wrapped else "context"
    bag = dict(declared.get(key) or {})
    if bag.get(LOSS_FRAME_KEY) is None:
        bag[LOSS_FRAME_KEY] = TOKEN_ALIGNED
    declared[key] = bag
    return declared


class _CortexClientShim:
    """Async facade over ``AsyncArcticRLClient`` for the legacy SkyRL adapter.
    Unified-client calls are delegated via ``__getattr__``; only the two
    shape mismatches and ``reconnect_config()`` live here."""

    def __init__(self, legacy_config: _LegacyConfig, *, wait: bool = True) -> None:
        # Must be the async client: this shim's callers await every op.
        from arctic_platform.client import AsyncArcticRLClient

        self._legacy_config = legacy_config
        self._unified_config = _to_unified_config(legacy_config)
        _warn_when_sharing_without_a_call_budget(self._unified_config)
        self._client = AsyncArcticRLClient(self._unified_config, wait=wait)

    @property
    def config(self) -> _LegacyConfig:
        return self._legacy_config

    @property
    def training_job_id(self) -> Any:
        return self._client.jobs.training

    @property
    def sampling_job_id(self) -> Any:
        return self._client.jobs.sampling

    @property
    def log_prob_job_id(self) -> Any:
        return self._client.jobs.log_prob

    def reconnect_config(self) -> _LegacyConfig:
        # Forwarder workers reconnect via the legacy-shaped config, not the
        # unified one.
        return self._legacy_config.model_copy(
            update={
                "training_job_id": self._client.jobs.training,
                "sampling_job_id": self._client.jobs.sampling,
                "log_prob_job_id": self._client.jobs.log_prob,
            }
        )

    def get_server_state(self) -> Any:
        return None  # Cortex has no in-process state

    def shutdown(self):
        # SkyRL calls this synchronously: inside a running loop hand back the
        # coroutine, otherwise drive it so a sync caller doesn't leak the job.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._client.shutdown())
            return None
        return self._client.shutdown()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    async def fwd_bwd(self, batch: dict, **legacy_kwargs: Any) -> dict:
        processing = legacy_kwargs.pop("processing", None)
        legacy_kwargs.pop("router_replay", None)
        worker = (self._unified_config.training.ds_worker_config) or {}
        shares = worker.get("prefix_sharing") is True
        return await self._client.fwd_bwd(
            to_cortex_fwd_bwd_payload(
                _declaring_skyrl_frame(batch), processing=processing, share_prompt_prefixes=shares
            )
        )

    async def fwd_no_grad(self, batch: dict, **kwargs: Any) -> dict:
        # A reference model would need the log-prob sub-job. Zeros there would
        # turn a KL term into a function of the live policy.
        if kwargs.get("reference_model"):
            raise NotImplementedError(
                "cortex backend cannot serve reference-model log-probs: it has no "
                "reference forward, and substituting zeros would silently corrupt "
                "the KL term. Disable KL (e.g. SkyRL "
                "trainer.algorithm.use_kl_loss=false, use_kl_in_reward=false).\n\n"
                "See docs/cortex-integration.md#supported-recipes."
            )
        payload = to_cortex_fwd_payload(batch)
        result = await self._client.fwd_no_grad(payload)
        logprobs = result.get("logprobs") if isinstance(result, dict) else None
        if logprobs is None and isinstance(result, dict):
            body = result.get("batch")
            if isinstance(body, dict):
                logprobs = body.get("logprobs", body.get("log_probs"))
        if logprobs is None:
            raise RuntimeError(
                "cortex forward returned no logprobs; "
                f"got keys={list(result) if isinstance(result, dict) else type(result).__name__}"
            )
        # Restore only when the sent mask differs from the caller's. ZoRRo and an
        # already left-aligned row keep the caller layout, including a flat batch
        # whose meta lives under context.
        body = batch.get("batch") if isinstance(batch, dict) and isinstance(batch.get("batch"), dict) else batch
        sent_mask = payload["kwargs"].get("attention_mask") if isinstance(payload, dict) else None
        caller_mask = body.get("attention_mask") if isinstance(body, dict) else None
        import torch

        if torch.is_tensor(sent_mask) and torch.is_tensor(caller_mask) and not torch.equal(sent_mask, caller_mask):
            logprobs = restore_left_aligned_logprobs(logprobs, caller_mask)
        # SkyRL reads logprobs and log_probs at different call sites.
        return {"batch": {"logprobs": logprobs, "log_probs": logprobs}}

    async def save_weights(self, path: str) -> dict:
        # Cortex sub-jobs don't share disk; a silent no-op would leave
        # sampling on stale weights.
        raise NotImplementedError(
            "Cortex has no disk-based weight reload; use sync_weights() (NCCL) "
            f"or save_checkpoint() instead. Called with path={path!r}."
        )


def create_cortex_client(config: _LegacyConfig, *, wait: bool = True) -> _CortexClientShim:
    return _CortexClientShim(config, wait=wait)
