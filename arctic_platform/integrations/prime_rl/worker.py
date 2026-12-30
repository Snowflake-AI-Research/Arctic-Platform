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

"""The Cortex worker: the trainer and the policy inference server of a Cortex run.

The orchestrator and env servers run unchanged. Towards them this process looks like
a vLLM server (``/inference/v1/generate``, ``/v1/chat/completions`` and the admin
routes) and like a trainer: it consumes the orchestrator's batches and offers every
policy version through the filesystem broadcast handshake. Behind it, generations run
on the Cortex sampling sub-job, and each step is one forward-backward plus an
optimizer step on the training sub-job, followed by a weight sync to the sampler.

A weight sync pauses the sampler's in-flight generations (``pause`` strategy, ``keep``
mode), swaps the weights and resumes them. The pause also clears the sampler's prefix
cache, which preempts the in-flight generations: each keeps the tokens it has generated
and re-prefills them under the new weights before it continues. That is what the native
inference server does under ``orchestrator.recompute_kv_on_update``; the worker reports
the sampler's ``clear_cache`` as ``weight_sync/clear_cache`` and fails a run that sets it
when the sampler reports a sync that kept the cache. The orchestrator's own
pause/update/resume sequence is only a barrier here: its ``/update_weights`` returns once
the offered version is live on the sampler.

With router replay (``trainer.enable_router_replay``) every generation of the token route
is captured under its own replay id, each turn of a rollout continuing the capture of the
previous one, and each training row replays the capture of its last turn (see ``replay.py``).
The chat-completions route serves evals and captures nothing.

A checkpoint step pairs the Cortex save with the orchestrator's state of the step and a log-prob
probe of the policy (see ``checkpoint.py``), then deletes the checkpoints the retention settings
let go. A resumed worker loads the checkpoint, syncs it to the sampler and repeats the probe before
it serves, and checks that its first step brings the training sub-job to the next global step.
"""

import asyncio
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import orjson
from aiohttp import web
from prime_rl.utils.config import cli
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.pathing import get_all_ckpt_steps
from prime_rl.utils.pathing import get_broadcast_dir
from prime_rl.utils.pathing import get_step_path
from prime_rl.utils.process import set_proc_title
from renderers import Renderer
from renderers import ToolCallParseStatus
from renderers import create_renderer
from renderers.base import load_tokenizer

from arctic_platform.client import ArcticClientConfig
from arctic_platform.client import ArcticRLClient
from arctic_platform.client import AsyncArcticRLClient
from arctic_platform.client.requests import sync_weights_request

from ._prime_rl import ORCHESTRATOR_DONE_MARKER
from ._prime_rl import SAMPLE_LINE
from ._prime_rl import STABLE_MARKER
from ._prime_rl import Monitors
from ._prime_rl import adv_tau
from ._prime_rl import batch_receiver
from .checkpoint import OrchestratorStateChanged
from .checkpoint import append_record
from .checkpoint import checkpoint_due
from .checkpoint import checkpoint_record
from .checkpoint import drop_pruned_record
from .checkpoint import orchestrator_state_dir
from .checkpoint import orchestrator_state_ready
from .checkpoint import probe_drift
from .checkpoint import prune_candidates
from .checkpoint import read_records
from .checkpoint import snapshot_orchestrator_state
from .checkpoint import training_shape
from .config import TRAINING_FINISHED
from .config import CortexWorkerConfig
from .jobs import CortexJobs
from .loss import check_teacher_term
from .loss import grpo_processing
from .loss import with_teacher_tau
from .payload import build_fwd_bwd_payload
from .payload import split_batch
from .payload import trainable
from .proof import WorkerProof
from .replay import REPLAY_ID_PREFIX
from .replay import REPLAY_MARKER_KEY
from .replay import RouterReplayLedger
from .replay import Turn
from .replay import replay_meta
from .serving import CortexActivity
from .serving import arctic_client_config
from .teacher import CORTEX_SCORING_PARAMS
from .teacher import prompt_logprobs

if not SAMPLE_LINE:
    from prime_rl.transports.weights.base import FINISHED_MARKER
    from prime_rl.transports.weights.base import RECEIVER_READY_MARKER
    from prime_rl.transports.weights.base import SENDER_READY_MARKER
    from prime_rl.transports.weights.base import STARTED_MARKER
    from prime_rl.transports.weights.base import prune_broadcasts_beyond

SESSION_ID_HEADER = "X-Session-ID"
WEIGHT_DIR_PATTERN = re.compile(r"^step_(\d+)$")
# The orchestrator saves its state of a step right after shipping the batch, long before the
# worker has trained it. Orchestrators that save the last step only when they exit, after filling
# a batch past it, miss this wait, and the last checkpoint cannot resume.
ORCHESTRATOR_STATE_TIMEOUT = 600.0
# The probe a checkpoint records: the sampler's log-probs of this text's first PROBE_TOKENS tokens.
PROBE_TEXT = (
    "The committee met on a cold morning to review the river survey. Each member read the measurements "
    "aloud, compared them with last year's notes, and agreed that the northern bank had moved about two "
    "meters since the spring floods. They asked the engineer to repeat the soundings before the bridge work."
)
PROBE_TOKENS = 64
# Sampling-param keys of vLLM's token generate route that are request options, not
# SamplingParams fields; Cortex forwards sampling params to SamplingParams verbatim.
DROPPED_SAMPLING_KEYS = frozenset(
    {"return_token_ids", "return_tokens_as_token_ids", "routed_experts_prompt_start", "cache_salt", "priority"}
)
# Generations whose routing one discard request drops.
DISCARD_CHUNK = 1024
# Discard superseded captures as soon as this many are pending, rather than at the end of the step.
DISCARD_EAGERLY = 64
CHAT_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "max_tokens",
    "max_completion_tokens",
)


def completion_token_ids(result: dict[str, Any]) -> list[int]:
    token_ids = result.get("token_ids", result.get("output_token_ids"))
    if not isinstance(token_ids, list):
        raise RuntimeError(f"Cortex generate result carries no completion token ids (keys: {sorted(result)})")
    return [int(token_id) for token_id in token_ids]


def sampled_logprobs(result: dict[str, Any], token_ids: list[int]) -> list[float]:
    """The sampled token's log-prob at every completion position. Cortex reports a
    position as a float, as one log-prob record, or as records keyed by token id."""
    positions = result.get("logprobs")
    if not isinstance(positions, list) or len(positions) != len(token_ids):
        raise RuntimeError(
            f"Cortex generate returned {len(positions) if isinstance(positions, list) else 'no'} log-probs "
            f"for {len(token_ids)} completion tokens"
        )
    logprobs = []
    for position, token_id in zip(positions, token_ids):
        if isinstance(position, dict) and "logprob" in position:
            position = position["logprob"]
        elif isinstance(position, dict):
            entry = position.get(token_id, position.get(str(token_id)))
            if entry is None:
                raise RuntimeError(f"Cortex log-probs at a position omit the sampled token {token_id}")
            position = entry["logprob"] if isinstance(entry, dict) else entry
        logprobs.append(float(position))
    return logprobs


def finish_reason(result: dict[str, Any]) -> str:
    reason = result.get("finish_reason")
    if not reason:
        raise RuntimeError("Cortex generate result carries no finish_reason")
    return str(reason)


def sanitize_sampling_params(sampling_params: dict[str, Any], *, prompt_len: int, max_model_len: int) -> dict:
    params = dict(sampling_params)
    params = {**(params.pop("extra_body", None) or {}), **params}
    for key in DROPPED_SAMPLING_KEYS:
        params.pop(key, None)
    max_completion_tokens = params.pop("max_completion_tokens", None)
    max_tokens = params.get("max_tokens")
    if max_tokens is None:
        max_tokens = max_completion_tokens
    # Like vLLM's serving layer: completions are bounded by the remaining context.
    budget = max_model_len - prompt_len
    params["max_tokens"] = budget if max_tokens is None else min(int(max_tokens), budget)
    return params


def replay_stop_params(params: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """A routing capture ends at a token boundary: Cortex stops a replayed generation at the token
    sequences of its string stops (``dss_stop_token_sequences``)."""
    stops = params.get("stop")
    stops = [stops] if isinstance(stops, str) else [stop for stop in stops or [] if isinstance(stop, str)]
    if not stops:
        return {}
    return {"dss_stop_token_sequences": [tokenizer.encode(stop, add_special_tokens=False) for stop in stops]}


def cleared_cache(result: Any) -> bool | None:
    """Whether a weight sync's pause cleared the sampler's prefix cache: the ``clear_cache`` the sampler
    reports for each of its targets. None when the result reports none."""
    found: list[bool] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("clear_cache"), bool):
                found.append(value["clear_cache"])
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(result)
    return all(found) if found else None


def unmatched_replay(length: int) -> tuple[str, dict[str, Any]]:
    """The replay id and capture record of a best-effort row the sampler holds no capture for: Cortex
    finds no routing under the id and routes the row with the trainer's gate."""
    replay_id = f"{REPLAY_ID_PREFIX}{uuid.uuid4().hex}-unmatched"
    meta = {
        "sample_id": replay_id,
        "replay_id": replay_id,
        "trajectory_id": replay_id,
        "request_id": "unmatched",
        "replica": "unmatched",
        "prompt_len": length,
        "generation_len": 0,
        "capture_len": length - 1,
    }
    return replay_id, meta


class CortexWorker:
    def __init__(self, config: CortexWorkerConfig) -> None:
        self.config = config
        self.cortex = config.cortex
        self.trainer = config.trainer
        self.model_name = self.trainer.model.name
        self.output_dir = config.run_dir or self.trainer.output_dir
        self.logger = setup_logger(self.trainer.log.level, json_logging=self.trainer.log.json_logging)
        self.monitors = Monitors()
        self.replay = RouterReplayLedger(config.router_replay_horizon) if self.trainer.enable_router_replay else None
        self.discarding: asyncio.Task | None = None
        self.discard_lock = asyncio.Lock()

        # The first step this worker trains: a resumed worker serves the checkpoint's policy from the start.
        self.start_step = config.resume.step + 1 if config.resume is not None else 1
        self.training_lock = asyncio.Lock()
        self.synced = asyncio.Condition()
        self.last_synced_step = 0
        self.reported_clear_cache = False
        self.activity = CortexActivity()
        self.renderer_lock = asyncio.Lock()
        self.proof = WorkerProof(self.cortex.proof_dir) if self.cortex.proof_dir is not None else None
        self.jobs: CortexJobs | None = None

    def client_config(self) -> ArcticClientConfig:
        return arctic_client_config(
            self.cortex,
            job_id=self.config.job_id,
            model_name=self.model_name,
            max_seq_len=self.config.max_model_len,
            training_gpus=self.cortex.training.num_gpus,
            sampling_gpus=self.cortex.sampling.num_gpus,
        )

    def cortex_request(self):
        return self.activity.request()

    # ── sampling ─────────────────────────────────────────────────────────

    async def generate(
        self,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        routing_key: str | None,
        *,
        replay: bool = False,
        route: str | None = None,
    ) -> dict:
        """One generation. ``replay`` captures its routing for router replay, when the run replays.
        A run with a proof directory records it under ``route``, unless that is None."""
        session, version_start = routing_key, self.last_synced_step
        if len(prompt_ids) >= self.config.max_model_len:
            raise web.HTTPBadRequest(
                text=(
                    f"Prompt of {len(prompt_ids)} tokens leaves no room under max_model_len"
                    f" {self.config.max_model_len}"
                )
            )
        params = sanitize_sampling_params(
            sampling_params, prompt_len=len(prompt_ids), max_model_len=self.config.max_model_len
        )
        turn = None
        if replay and self.replay is not None:
            turn = self.replay.start(prompt_ids, routing_key)
            params["dss_sample_id"] = turn.trajectory_id
            params["dss_router_replay_id"] = turn.replay_id
            if turn.prefix_id is not None:
                params["extra_args"] = {
                    **(params.get("extra_args") or {}),
                    "dss_router_replay_prefix_id": turn.prefix_id,
                }
            params.update(replay_stop_params(params, self.tokenizer))
            # The prefix capture lives on the replica that served the trajectory's previous turn.
            routing_key = turn.trajectory_id
        # One prompt per request: the sampler schedules prompts individually, so a request carrying
        # several would hold its finished generations until the last one is scheduled and done.
        try:
            async with self.cortex_request():
                results = await self.sampler.generate(
                    [prompt_ids], sampling_params=[params], routing_key=[routing_key]
                )
            if len(results) != 1:
                raise RuntimeError(f"Cortex generate returned {len(results)} results for one prompt")
        except BaseException as error:
            if turn is not None:
                self.replay.forget(turn)
            if self.proof is not None and route is not None:
                self.proof.call(
                    route=route,
                    session=session,
                    prompt_ids=prompt_ids,
                    params=params,
                    version_start=version_start,
                    version_end=self.last_synced_step,
                    turn=turn,
                    error=type(error).__name__,
                )
            raise
        meta = self.record_capture(turn, prompt_ids, results[0]) if turn is not None else None
        if self.proof is not None and route is not None:
            self.record_call(route, session, prompt_ids, params, version_start, results[0], turn, meta)
        return results[0]

    def record_call(
        self,
        route: str,
        session: str | None,
        prompt_ids: list[int],
        params: dict[str, Any],
        version_start: int,
        result: dict[str, Any],
        turn: Turn | None,
        meta: dict[str, Any] | None,
    ) -> None:
        assert self.proof is not None
        completion = completion_token_ids(result)
        try:
            logprobs = sampled_logprobs(result, completion)
        except RuntimeError:
            logprobs = None
        self.proof.call(
            route=route,
            session=session,
            prompt_ids=prompt_ids,
            params=params,
            version_start=version_start,
            version_end=self.last_synced_step,
            result=result,
            completion=completion,
            logprobs=logprobs,
            turn=turn,
            replay_meta=meta,
        )

    def record_capture(self, turn: Turn, prompt_ids: list[int], result: dict[str, Any]) -> dict[str, Any] | None:
        """Keep the sampler's capture of a generation for the row that will replay it, and return the
        sampler's record of it. A result without a valid capture record leaves its row without routing
        (see ``match_replay``)."""
        assert self.replay is not None
        completion = completion_token_ids(result)
        try:
            meta = replay_meta(result, turn.replay_id, len(prompt_ids), len(completion))
        except ValueError as error:
            if not self.replay.missing_records:
                self.logger.warning(f"Router replay cannot replay a generation: {error}")
            self.replay.missing_records += 1
            self.replay.forget(turn)
            return None
        prefix_len = result[REPLAY_MARKER_KEY].get("prefix_len")
        self.replay.record(turn, prompt_ids, completion, meta, step=self.last_synced_step, prefix_len=prefix_len)
        if len(self.replay.discarded) >= DISCARD_EAGERLY and self.discarding is None:
            self.discarding = asyncio.create_task(self.discard_pending(), name="router-replay-discard")
        return meta

    async def handle_generate(self, request: web.Request) -> web.Response:
        body = await request.json(loads=orjson.loads)
        if body.get("features") is not None or body.get("content_parts") is not None:
            raise web.HTTPBadRequest(text="Cortex sampling serves text-only prompts.")
        prompt_ids = [int(token_id) for token_id in body["token_ids"]]
        result = await self.generate(
            prompt_ids,
            body.get("sampling_params") or {},
            request.headers.get(SESSION_ID_HEADER),
            replay=True,
            route="token",
        )
        token_ids = completion_token_ids(result)
        logprobs = sampled_logprobs(result, token_ids)
        response = {
            "request_id": f"cortex-{uuid.uuid4().hex}",
            "choices": [
                {
                    "index": 0,
                    "token_ids": token_ids,
                    "logprobs": {
                        "content": [
                            {"token": f"token_id:{token_id}", "logprob": logprob}
                            for token_id, logprob in zip(token_ids, logprobs)
                        ]
                    },
                    "finish_reason": finish_reason(result),
                    "routed_experts": None,
                    "sampling_mask": None,
                }
            ],
            "prompt_token_ids": None,
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(token_ids),
                "total_tokens": len(prompt_ids) + len(token_ids),
            },
        }
        return web.Response(body=orjson.dumps(response), content_type="application/json")

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.json(loads=orjson.loads)
        if body.get("n", 1) != 1:
            raise web.HTTPBadRequest(text="Cortex chat completions serve n=1.")
        messages, tools = body["messages"], body.get("tools")
        sampling_params = {key: body[key] for key in CHAT_SAMPLING_KEYS if body.get(key) is not None}
        sampling_params.update(body.get("extra_body") or {})
        renderer = self.renderer_for(
            sampling_params.pop("chat_template_kwargs", None) or body.get("chat_template_kwargs")
        )
        async with self.renderer_lock:
            rendered = await asyncio.to_thread(renderer.render, messages, tools=tools, add_generation_prompt=True)
        prompt_ids = list(rendered.token_ids)
        sampling_params.update(stop_token_ids=renderer.get_stop_token_ids(), skip_special_tokens=False)
        result = await self.generate(prompt_ids, sampling_params, request.headers.get(SESSION_ID_HEADER), route="chat")
        token_ids = completion_token_ids(result)
        async with self.renderer_lock:
            parsed = await asyncio.to_thread(renderer.parse_response, token_ids, prompt_ids=prompt_ids, tools=tools)

        message: dict[str, Any] = {"role": "assistant", "content": parsed.content}
        if parsed.reasoning_content is not None:
            message["reasoning_content"] = parsed.reasoning_content
        tool_calls = [
            {
                "id": call.id or f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": (
                        call.arguments
                        if isinstance(call.arguments, str)
                        else orjson.dumps(call.arguments or {}).decode()
                    ),
                },
            }
            for call in parsed.tool_calls
            if call.status == ToolCallParseStatus.OK and call.name
        ]
        if tool_calls:
            message["tool_calls"] = tool_calls
        reason = finish_reason(result)
        if tool_calls and reason == "stop":
            reason = "tool_calls"
        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(token_ids),
            "total_tokens": len(prompt_ids) + len(token_ids),
        }
        completion = {
            "id": f"chatcmpl-cortex-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", self.model_name),
            "choices": [{"index": 0, "message": message, "finish_reason": reason}],
            "usage": usage,
        }
        if not body.get("stream"):
            return web.Response(body=orjson.dumps(completion), content_type="application/json")

        # One delta carries the whole message; streaming clients only need the protocol.
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        delta = dict(message)
        if tool_calls:
            delta["tool_calls"] = [{"index": index, **call} for index, call in enumerate(tool_calls)]
        chunk = {key: completion[key] for key in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
        for choice, extra in (
            ({"index": 0, "delta": delta, "finish_reason": None}, {}),
            ({"index": 0, "delta": {}, "finish_reason": reason}, {"usage": usage}),
        ):
            await response.write(b"data: " + orjson.dumps(chunk | {"choices": [choice]} | extra) + b"\n\n")
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    def renderer_for(self, chat_template_kwargs: dict[str, Any] | None) -> Renderer:
        """The run's renderer, built once per distinct ``chat_template_kwargs``."""
        key = orjson.dumps(chat_template_kwargs or {}, option=orjson.OPT_SORT_KEYS)
        if key not in self.renderers:
            self.renderers[key] = create_renderer(
                self.tokenizer, self.config.renderer, chat_template_kwargs=chat_template_kwargs or None
            )
        return self.renderers[key]

    async def handle_models(self, request: web.Request) -> web.Response:
        model = {
            "id": self.model_name,
            "object": "model",
            "root": self.model_name,
            "owned_by": "cortex",
            "max_model_len": self.config.max_model_len,
        }
        return web.json_response({"object": "list", "data": [model]})

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def handle_barrier(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def handle_update_weights(self, request: web.Request) -> web.Response:
        weight_dir = (await request.json()).get("weight_dir")
        match = WEIGHT_DIR_PATTERN.match(Path(weight_dir).name) if weight_dir else None
        if match is None:
            raise web.HTTPBadRequest(text=f"weight_dir must name a broadcast step_<N> directory, got {weight_dir!r}")
        step = int(match.group(1))
        async with self.synced:
            await self.synced.wait_for(lambda: self.last_synced_step >= step)
        return web.json_response({"status": "ok", "step": step})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=256 * 1024**2)
        app.add_routes(
            [
                web.get("/health", self.handle_health),
                web.get("/v1/models", self.handle_models),
                web.post("/pause", self.handle_barrier),
                web.post("/resume", self.handle_barrier),
                web.post("/update_weights", self.handle_update_weights),
                web.post("/inference/v1/generate", self.handle_generate),
                web.post("/v1/chat/completions", self.handle_chat_completions),
            ]
        )
        return app

    # ── training ─────────────────────────────────────────────────────────

    async def training_op(self, fn, *args, **kwargs) -> dict[str, Any]:
        async with self.cortex_request():
            return await asyncio.to_thread(fn, *args, **kwargs)

    async def sync_weights(self) -> dict[str, float]:
        """Push the training weights to the sampler. Caller holds the training lock.

        Only the weight-sync operation: the client's sync_weights() also resets the prefix
        cache, which first waits for every in-flight generation to finish. The operation's own
        pause already clears it (see the module docstring)."""
        request = sync_weights_request(self.training.jobs)
        payload = request.body["payload"]
        self.logger.info(
            f"Weight sync from {payload['source_sub_job_id']} to {', '.join(payload['target_sub_job_ids'])}"
        )
        start = time.perf_counter()
        result = await self.training_op(self.training.transport.call, request)
        metrics = {"time/sync_weights": time.perf_counter() - start}
        cleared = cleared_cache(result)
        if cleared is not None:
            metrics["weight_sync/clear_cache"] = float(cleared)
        if not self.reported_clear_cache:
            self.reported_clear_cache = True
            if cleared is not None:
                self.logger.info(f"The weight sync {'cleared' if cleared else 'kept'} the sampler's prefix cache")
            elif self.config.recompute_kv_on_update:
                self.logger.warning(
                    "The weight sync does not report whether it cleared the sampler's prefix cache, so "
                    "orchestrator.recompute_kv_on_update cannot be checked"
                )
        if cleared is False and self.config.recompute_kv_on_update:
            raise RuntimeError(
                "orchestrator.recompute_kv_on_update is set, but the sampler kept its prefix cache across the "
                "weight sync, so in-flight generations continue on KV of the previous policy: unset it, or run "
                "a Cortex build whose weight sync clears the cache."
            )
        return metrics

    async def offer(self, step: int, *, sync: bool) -> dict[str, float]:
        """Run the trainer side of the broadcast handshake for policy v{step}."""
        step_dir = get_step_path(get_broadcast_dir(self.output_dir), step)
        shutil.rmtree(step_dir, ignore_errors=True)
        step_dir.mkdir(parents=True)
        if SAMPLE_LINE:
            # The orchestrator waits for the committed step, then runs pause / update / resume.
            timings = await self.sync_weights() if sync else {}
            async with self.synced:
                self.last_synced_step = step
                self.synced.notify_all()
            if step > 0:
                (step_dir / STABLE_MARKER).touch()
            self.prune_broadcasts(step)
            return timings
        (step_dir / SENDER_READY_MARKER).touch()
        deadline = time.monotonic() + self.trainer.weight_broadcast.timeout
        while not (step_dir / RECEIVER_READY_MARKER).exists():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"No receiver acknowledged policy v{step} within {self.trainer.weight_broadcast.timeout}s"
                )
            await asyncio.sleep(0.1)
        (step_dir / STARTED_MARKER).touch()
        timings = await self.sync_weights() if sync else {}
        async with self.synced:
            self.last_synced_step = step
            self.synced.notify_all()
        (step_dir / FINISHED_MARKER).touch()
        self.prune_broadcasts(step)
        return timings

    def prune_broadcasts(self, step: int) -> None:
        broadcast_dir = get_broadcast_dir(self.output_dir)
        for old_step in get_all_ckpt_steps(broadcast_dir):
            if old_step < step - 1 or old_step > step:
                shutil.rmtree(get_step_path(broadcast_dir, old_step), ignore_errors=True)

    async def receive_batch(self) -> list[Any]:
        # Poll rather than block a thread on the transport, so shutdown never waits on it.
        while not self.receiver.can_receive():
            await asyncio.sleep(0.2)
        return await asyncio.to_thread(self.receiver.receive)

    async def save_checkpoint(self, step: int) -> dict[str, float]:
        """Save the training sub-job after policy v{step}, and record it with the orchestrator's state
        of the step and the sampler's probe of the policy. Caller holds the training lock."""
        start = time.perf_counter()
        checkpoint_type = self.cortex.checkpoint.checkpoint_type
        result = await self.training_op(self.training.save_checkpoint, checkpoint_type=checkpoint_type)
        try:
            probe = await self.probe()
        except Exception as error:
            self.logger.warning(
                f"Could not probe policy v{step} for its checkpoint, which a resume then cannot check: {error!r}"
            )
            probe = None
        orchestrator = await self.snapshot_orchestrator(step)
        record = checkpoint_record(
            step,
            checkpoint_type,
            result,
            job_id=self.config.job_id,
            shape=training_shape(self.cortex, self.trainer),
            orchestrator=orchestrator,
            probe=probe,
        )
        await asyncio.to_thread(append_record, self.output_dir, record)
        self.logger.info(f"Saved a {checkpoint_type} Cortex checkpoint of step {step}: {record['checkpoint_id']}")
        if self.cortex.checkpoint.keep_last is not None:
            await self.prune_checkpoints()
        return {"time/save_checkpoint": time.perf_counter() - start}

    async def snapshot_orchestrator(self, step: int) -> dict[str, Any] | None:
        """Copy the orchestrator's state of ``step`` once it is complete. Without it the record cannot
        resume the run."""
        deadline = time.monotonic() + ORCHESTRATOR_STATE_TIMEOUT
        while True:
            if orchestrator_state_ready(self.output_dir, step, ORCHESTRATOR_DONE_MARKER):
                try:
                    return await asyncio.to_thread(
                        snapshot_orchestrator_state, self.output_dir, step, ORCHESTRATOR_DONE_MARKER
                    )
                except OrchestratorStateChanged as error:
                    self.logger.info(f"{error}: copying it again once it is complete")
            if time.monotonic() > deadline:
                self.logger.warning(
                    f"The orchestrator saved no complete state of step {step} within "
                    f"{ORCHESTRATOR_STATE_TIMEOUT:.0f}s ({orchestrator_state_dir(self.output_dir, step)}): its Cortex "
                    "checkpoint cannot resume the run"
                )
                return None
            await asyncio.sleep(0.5)

    async def probe(self, token_ids: list[int] | None = None) -> dict[str, Any]:
        """The sampler's log-prob of each token of a fixed sequence under the policy it serves. The
        sampler gets its weights from the training sub-job, so equal probes before a checkpoint is saved
        and after it is loaded and synced show the training sub-job holds the saved weights."""
        if token_ids is None:
            token_ids = list(self.tokenizer.encode(PROBE_TEXT, add_special_tokens=False))[:PROBE_TOKENS]
        async with self.cortex_request():
            results = await self.sampler.generate(
                [token_ids], sampling_params=[dict(CORTEX_SCORING_PARAMS)], routing_key=[None]
            )
        if len(results) != 1:
            raise RuntimeError(f"Cortex generate returned {len(results)} results for one prompt")
        return {"token_ids": token_ids, "logprobs": prompt_logprobs(results[0], token_ids)}

    async def check_probe(self) -> None:
        """Repeat the record's probe on the loaded policy and fail when it drifts past the tolerance."""
        resume = self.config.resume
        assert resume is not None
        if resume.probe is None:
            self.logger.warning(f"The checkpoint of step {resume.step} recorded no probe: its weights go unchecked")
            return
        current = await self.probe(resume.probe["token_ids"])
        mean, worst = probe_drift(resume.probe["logprobs"], current["logprobs"])
        drift = (
            f"mean |log-prob difference| {mean:.3g} (max {worst:.3g}) over the {len(current['token_ids'])}-token "
            f"probe of step {resume.step}"
        )
        tolerance = self.cortex.checkpoint.probe_tolerance
        if tolerance is not None and mean > tolerance:
            raise RuntimeError(
                f"The sampler does not serve the checkpoint's policy after the load and weight sync: {drift} exceeds "
                f"cortex.checkpoint.probe_tolerance ({tolerance})"
            )
        self.logger.info(f"The loaded policy matches its checkpoint's probe: {drift}")

    def check_resumed_step(self, step: int, optim_step: dict[str, Any]) -> None:
        """The first step after loading a checkpoint with its optimizer state must continue its step count."""
        resume = self.config.resume
        if resume is None or not resume.restores_optimizer or step != self.start_step:
            return
        global_steps = optim_step.get("global_steps")
        if not isinstance(global_steps, int | float):
            self.logger.warning("The Cortex step reports no global_steps, so the restored step counter goes unchecked")
            return
        if int(global_steps) != step:
            raise RuntimeError(
                f"The first step after resuming from step {resume.step} brought the training sub-job to global step "
                f"{int(global_steps)}, not {step}: the checkpoint's optimizer and step state did not load"
            )

    async def prune_checkpoints(self) -> None:
        """Delete the Cortex checkpoints ``keep_last`` / ``keep_interval`` let go, then retire their
        records. A failed delete keeps its record, to retry after the next save."""
        checkpoint = self.cortex.checkpoint
        candidates = prune_candidates(read_records(self.output_dir), checkpoint.keep_last, checkpoint.keep_interval)
        for record in candidates:
            checkpoint_id, job_id = record.get("checkpoint_id"), record.get("job_id")
            if checkpoint_id and job_id:
                if self.jobs is None:
                    self.jobs = CortexJobs(self.cortex.connection, self.cortex.request_timeout)
                try:
                    await asyncio.to_thread(self.jobs.delete_checkpoint, job_id, checkpoint_id)
                except Exception as error:
                    self.logger.warning(
                        f"Could not delete the Cortex checkpoint {checkpoint_id} of job {job_id}: {error!r}"
                    )
                    continue
            await asyncio.to_thread(drop_pruned_record, self.output_dir, record)
            self.logger.info(f"Deleted the Cortex checkpoint {checkpoint_id} of step {record['step']} (job {job_id})")

    async def restore(self) -> None:
        """Load the resume checkpoint into the training sub-job, sync it to the sampler and check it
        against the record's probe, so the first generation served already samples policy v{step}."""
        resume = self.config.resume
        assert resume is not None
        source = f" of job {resume.source_job_id}" if resume.source_job_id else ""
        self.logger.info(f"Loading Cortex checkpoint {resume.checkpoint_id}{source} (step {resume.step})")
        async with self.training_lock:
            await self.training_op(
                self.training.load_checkpoint, checkpoint_id=resume.checkpoint_id, source_job_id=resume.source_job_id
            )
            await self.sync_weights()
            await self.check_probe()
        async with self.synced:
            self.last_synced_step = resume.step
            self.synced.notify_all()

    async def train(self) -> None:
        components = self.config.loss_components
        teacher_term = "ref_kl" in components
        processing = grpo_processing(
            self.trainer.loss,
            components=components,
            ref_kl=self.cortex.training.ref_kl,
            engine_options=self.cortex.engine_options,
        )
        min_rows = self.cortex.training.num_gpus // self.cortex.training.sp_size
        # Only the MoE provider's chunked LM head takes a per-token temperature kwarg.
        include_temperature = self.cortex.training.moe
        # Per-request replay ids ("rr1:...") need the version-1 identity protocol.
        router_replay = (
            {"sampling_job_id": self.training.jobs.sampling, "identity_version": 1}
            if self.replay is not None
            else None
        )
        startup_version = self.start_step - 1
        # Like the native trainer: stale broadcasts of a longer crashed run would steer the orchestrator.
        if SAMPLE_LINE:
            self.prune_broadcasts(startup_version)
        else:
            prune_broadcasts_beyond(self.output_dir, startup_version)
        self.logger.info(f"Offering the startup policy (v{startup_version}), which the sampler already serves")
        await self.offer(startup_version, sync=False)

        step = self.start_step
        while self.trainer.max_steps is None or step <= self.trainer.max_steps:
            step_start = time.perf_counter()
            batch = await self.receive_batch()
            wait_for_batch = time.perf_counter() - step_start

            t0 = time.perf_counter()
            rows = trainable(await asyncio.to_thread(split_batch, batch))
            del batch
            replay_stats = self.match_replay(rows) if self.replay is not None else {}
            payload, batch_stats = await asyncio.to_thread(
                build_fwd_bwd_payload,
                rows,
                adv_tau=adv_tau(self.trainer.loss),
                min_rows=min_rows,
                include_temperature=include_temperature,
                teacher_term=teacher_term,
                router_replay=self.replay is not None,
            )
            proof_rows = (
                await asyncio.to_thread(self.proof.rows, payload, [row.env_name for row in rows])
                if self.proof is not None
                else None
            )
            del rows
            payload_time = time.perf_counter() - t0
            step_processing = (
                with_teacher_tau(processing, batch_stats["loss/teacher_tau"]) if teacher_term else processing
            )

            async with self.training_lock:
                t0 = time.perf_counter()
                fwd_bwd = await self.training_op(
                    self.training.fwd_bwd, payload, processing=step_processing, router_replay=router_replay
                )
                fwd_bwd_time = time.perf_counter() - t0
                del payload
                teacher_metrics = (
                    check_teacher_term(fwd_bwd.get("metrics") or {}, int(batch_stats["batch/num_ref_kl_tokens"]))
                    if teacher_term
                    else {}
                )
                t0 = time.perf_counter()
                optim_step = await self.training_op(self.training.step)
                optim_step_time = time.perf_counter() - t0
                self.check_resumed_step(step, optim_step)
                t0 = time.perf_counter()
                sync_timings = await self.offer(step, sync=True)
                broadcast_time = time.perf_counter() - t0
                if checkpoint_due(step, self.cortex.checkpoint.interval, self.trainer.max_steps):
                    sync_timings.update(await self.save_checkpoint(step))

            if self.replay is not None:
                await self.discard_replay(self.replay.take_discards(step))
            metrics = step_metrics(fwd_bwd, optim_step)
            metrics.update(teacher_metrics)
            metrics.update(batch_stats)
            metrics.update(replay_stats)
            metrics.update(sync_timings)
            metrics.update(
                {
                    "time/step": time.perf_counter() - step_start,
                    "time/wait_for_batch": wait_for_batch,
                    "time/build_payload": payload_time,
                    "time/forward_backward": fwd_bwd_time,
                    "time/optim_step": optim_step_time,
                    "time/broadcast_weights": broadcast_time,
                    "step": step,
                }
            )
            if self.proof is not None:
                self.proof.step(
                    step,
                    proof_rows,
                    {
                        "trained_on": step - 1,
                        "metrics": metrics,
                        "optim_step": {key: optim_step.get(key) for key in ("grad_norm", "last_lr")},
                        "router_replay": router_replay,
                        "processing": step_processing,
                    },
                )
            await self.monitors.log(metrics, step=step)
            self.logger.success(
                f"Step {step} | {metrics['time/step']:.1f}s | Loss {metrics.get('loss/mean', float('nan')):.4f} | Grad"
                f" norm {metrics.get('optim/grad_norm', float('nan')):.4f} |"
                f" {int(batch_stats['batch/num_samples'])} samples, {int(batch_stats['batch/num_loss_tokens'])} loss"
                " tokens"
            )
            step += 1

    # ── router replay ────────────────────────────────────────────────────

    def match_replay(self, rows: list) -> dict[str, float]:
        """Give every row the capture it replays. A strict run fails on a row no capture of this
        worker covers; a best-effort one routes it with the trainer's gate."""
        assert self.replay is not None
        matched = self.replay.match([row.input_ids for row in rows])
        unmatched = sum(capture is None for capture in matched)
        if unmatched and self.cortex.router_replay.mode == "strict":
            records = (
                f" {self.replay.missing_records} generation(s) came back without a valid router-replay record."
                if self.replay.missing_records
                else ""
            )
            raise RuntimeError(
                f"{unmatched} of {len(rows)} training samples match no capture of the sampler, so router replay "
                "has no routing for them: their tokens are not the prompt plus completion of one generation of "
                f"the token route, or its capture expired.{records} Set cortex.router_replay.mode = 'best_effort' "
                "to route such samples with the trainer's own gate."
            )
        for row, capture in zip(rows, matched):
            if capture is not None:
                row.replay_id, row.replay_meta = capture.replay_id, capture.meta
            else:
                row.replay_id, row.replay_meta = unmatched_replay(len(row.input_ids))
        return {
            "router_replay/unmatched_samples": float(unmatched),
            "router_replay/prefix_misses": float(self.replay.prefix_misses),
            "router_replay/missing_records": float(self.replay.missing_records),
        }

    async def discard_pending(self) -> None:
        """Discard the captures no row replays any more (superseded or failed generations)."""
        assert self.replay is not None
        try:
            await self.discard_replay(self.replay.take_discards())
        except Exception as error:
            self.logger.warning(f"Could not discard superseded router-replay routing: {error!r}")
        finally:
            self.discarding = None

    async def discard_remaining(self) -> None:
        """Discard every capture the sampler may still hold: the run is done."""
        assert self.replay is not None
        if self.discarding is not None:
            self.discarding.cancel()
        try:
            await self.discard_replay(self.replay.take_all(), final=True)
        except Exception as error:
            self.logger.warning(f"Could not discard the remaining router-replay routing: {error!r}")
            return
        if self.proof is not None:
            self.proof.discard([], version=self.last_synced_step, final=True)

    async def discard_replay(self, sample_ids: list[str], *, final: bool = False) -> None:
        async with self.discard_lock:
            for start in range(0, len(sample_ids), DISCARD_CHUNK):
                chunk = sample_ids[start : start + DISCARD_CHUNK]
                async with self.cortex_request():
                    await self.sampler.router_replay_discard(chunk)
                if self.proof is not None:
                    self.proof.discard(chunk, version=self.last_synced_step, final=final)

    # ── keepalive ────────────────────────────────────────────────────────

    async def keepalive(self, interval: float) -> None:
        """Rollouts and training steps keep the job busy; when both pause, a one-token generation does."""
        await self.activity.keepalive(
            interval,
            lambda: self.generate([0], {"max_tokens": 1, "temperature": 0.0}, routing_key=None),
            self.logger,
        )

    # ── lifecycle ────────────────────────────────────────────────────────

    async def record_job(self) -> None:
        """The proof's copy of the job's optimizer and router-replay settings, as Cortex reports them."""
        assert self.proof is not None
        try:
            job, error = await self.training_op(self.training.get_job), None
        except Exception as caught:
            job, error = None, type(caught).__name__
            self.logger.warning(f"Could not read the Cortex job's settings back for the proof: {caught!r}")
        self.proof.job(
            job,
            error=error,
            job_id=self.config.job_id,
            sampling_job_id=self.training.jobs.sampling,
            start_step=self.start_step,
            max_model_len=self.config.max_model_len,
            router_replay_horizon=self.config.router_replay_horizon if self.replay is not None else None,
            think_token_ids=[special_token_id(self.tokenizer, token) for token in ("<think>", "</think>")],
        )

    async def run(self) -> None:
        client_config = self.client_config()
        self.logger.info(f"Attaching to Cortex job {self.config.job_id}")
        self.training = await asyncio.to_thread(ArcticRLClient, client_config)
        self.sampler = await asyncio.to_thread(AsyncArcticRLClient, client_config)
        self.tokenizer = await asyncio.to_thread(load_tokenizer, self.model_name)
        if self.config.chat_template is not None:
            self.tokenizer.chat_template = read_chat_template(self.config.chat_template)
        self.renderers: dict[bytes, Renderer] = {}
        self.renderer_for(None)
        self.receiver = batch_receiver(self.output_dir, self.start_step, self.trainer.rollout_transport)
        if self.replay is not None:
            self.logger.info("Bootstrapping router replay from the sampling sub-job")
            await self.training_op(
                self.training.bootstrap_router_replay, self.cortex.router_replay.training_cache_bytes
            )
        if self.config.resume is not None:
            await self.restore()
        if self.proof is not None:
            await self.record_job()
        await self.monitors.setup(self.trainer, output_dir=self.output_dir, run_config=self.config)

        runner = web.AppRunner(self.app(), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, self.cortex.host, self.cortex.port).start()
        self.logger.info(f"Serving {self.model_name} from Cortex at {self.cortex.base_url}")

        background = []
        if self.cortex.keepalive is not None:
            background.append(asyncio.create_task(self.keepalive(self.cortex.keepalive), name="keepalive"))
        train = asyncio.create_task(self.train(), name="train")
        try:
            try:
                done, _ = await asyncio.wait([train, *background], return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                if train not in done:
                    raise RuntimeError(f"Cortex worker task {next(iter(done)).get_name()} exited")
                (self.output_dir / TRAINING_FINISHED).touch()
                self.logger.success("Training finished!")
            finally:
                for task in [train, *background]:
                    task.cancel()
                await self.monitors.finalize()
            # Like a native run's inference server, keep serving until the launcher stops this
            # process after the orchestrator exits: the orchestrator applies the final policy here.
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()
            if self.replay is not None:
                await self.discard_remaining()
            # Close the HTTP sessions only: the clients' shutdown() cancels the Cortex job,
            # which belongs to the launcher.
            await asyncio.to_thread(self.sampler.transport.close)
            self.training.transport.close()
            if self.jobs is not None:
                self.jobs.close()


def read_chat_template(chat_template: str) -> str:
    """A chat template, or the file holding one, as prime-rl's tokenizer setup reads it."""
    path = Path(chat_template)
    try:
        return path.read_text() if path.is_file() else chat_template
    except OSError:
        return chat_template


def special_token_id(tokenizer: Any, token: str) -> int | None:
    """The id of a single-token special like ``</think>``, else None."""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    token_id = convert(token) if convert is not None else None
    if not isinstance(token_id, int) or token_id == getattr(tokenizer, "unk_token_id", None):
        return None
    return token_id


def step_metrics(fwd_bwd: dict[str, Any], optim_step: dict[str, Any]) -> dict[str, float]:
    """Cortex step telemetry, under the native trainer's names where one exists."""
    metrics = {
        f"cortex/{name}": float(value)
        for name, value in (fwd_bwd.get("metrics") or {}).items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    if isinstance(fwd_bwd.get("avg_loss"), int | float):
        metrics["loss/mean"] = float(fwd_bwd["avg_loss"])
    if isinstance(mismatch_kl := (fwd_bwd.get("metrics") or {}).get("trainable_logprob_lowvar_all/mean"), int | float):
        metrics["mismatch_kl/all/mean"] = float(mismatch_kl)
    if isinstance(optim_step.get("grad_norm"), int | float):
        metrics["optim/grad_norm"] = float(optim_step["grad_norm"])
    lr = optim_step.get("last_lr")
    if isinstance(lr, list) and lr:
        lr = lr[0]
    if isinstance(lr, int | float):
        metrics["optim/lr"] = float(lr)
    # With training_config.step_peak_memory_log, the max over ranks, in bytes, of the allocator's high-water
    # mark since the previous /step (gpu_peak) and of the host RSS when the step ends (cpu_peak, not a peak).
    peak = optim_step.get("peak_memory")
    if isinstance(peak, dict):
        for name, metric in (("gpu_peak", "cortex/peak_memory/gpu_gib"), ("cpu_peak", "cortex/host_rss_gib")):
            if isinstance(peak.get(name), int | float):
                metrics[metric] = float(peak[name]) / 2**30
    return metrics


def main() -> None:
    set_proc_title("Cortex")
    config = cli(CortexWorkerConfig)
    asyncio.run(CortexWorker(config).run())


if __name__ == "__main__":
    main()
