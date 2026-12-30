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

"""A teacher proxy: the frozen-teacher endpoint of prime-rl's ``opd`` algorithm, served from a
Cortex sampling job.

prime-rl scores a sample under its teacher with one prefill request (``prefill_logprobs`` in
``prime_rl/orchestrator/clients.py``): ``POST /inference/v1/generate`` with the sample's token
ids and ``prompt_logprobs``, answered by a vLLM ``GenerateResponse`` whose ``prompt_logprobs``
holds ``None`` for the first token and ``{token_id: Logprob}`` for every other one, the scored
token first. Before scoring, ``connect_frozen_client`` waits for ``GET /health`` and for the
teacher's name in ``GET /v1/models``.

The proxy answers each scoring request with one Cortex generation of ``max_tokens: 1`` and
``prompt_logprobs: 0`` (the scored token's own log-prob only), and serves nothing else: the
teacher only scores.
"""

import asyncio
import hashlib
import math
import time
import uuid
from typing import Any

import orjson
from aiohttp import web
from prime_rl.utils.config import cli
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.process import set_proc_title

from arctic_platform.client import AsyncArcticRLClient

from .config import CortexTeacherProxyConfig
from .proof import TeacherProof
from .serving import CortexActivity
from .serving import arctic_client_config

CORTEX_SCORING_PARAMS = {"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0}


def prompt_logprobs(result: dict[str, Any], token_ids: list[int]) -> list[float | None]:
    """The log-prob of every token of ``token_ids`` under the teacher from a Cortex generation,
    ``None`` for the first. A missing or malformed position raises: OPD subtracts these from the
    policy's log-probs token by token."""
    per_position = result.get("prompt_logprobs")
    if not isinstance(per_position, list) or len(per_position) != len(token_ids):
        found = len(per_position) if isinstance(per_position, list) else per_position
        raise RuntimeError(f"Cortex returned {found} prompt log-prob positions for {len(token_ids)} tokens")
    out: list[float | None] = []
    for index, (position, token_id) in enumerate(zip(per_position, token_ids)):
        if index == 0:
            if position is not None:
                raise RuntimeError("Cortex scored the first prompt token, which has no context")
            out.append(None)
            continue
        if not isinstance(position, dict):
            raise RuntimeError(f"Cortex omitted the prompt log-prob at position {index}")
        entry = position.get(str(token_id), position.get(token_id))
        if entry is None:
            raise RuntimeError(f"Cortex omitted the log-prob of prompt token {token_id} at position {index}")
        logprob = float(entry["logprob"] if isinstance(entry, dict) else entry)
        if not math.isfinite(logprob) or logprob > 0:
            raise RuntimeError(f"Cortex returned log-prob {logprob} for prompt token {token_id} at position {index}")
        out.append(logprob)
    return out


def sequence_fingerprint(token_ids: list[int]) -> str:
    """A short id of a token sequence, to match a scored sequence to its rollout."""
    return hashlib.sha1(",".join(map(str, token_ids)).encode()).hexdigest()[:12]


def generate_response(model: str, token_ids: list[int], logprobs: list[float | None], result: dict) -> dict:
    """The vLLM ``GenerateResponse`` (vLLM 0.31 ``token_in_token_out.protocol``) prime-rl parses."""
    completion = [int(token_id) for token_id in result.get("token_ids") or []]
    return {
        "request_id": f"cortex-teacher-{uuid.uuid4().hex}",
        "model": model,
        "created": int(time.time()),
        "choices": [
            {
                "index": 0,
                "token_ids": completion,
                "logprobs": None,
                "finish_reason": result.get("finish_reason") or "length",
                "routed_experts": None,
                "sampling_mask": None,
            }
        ],
        "usage": {
            "prompt_tokens": len(token_ids),
            "completion_tokens": len(completion),
            "total_tokens": len(token_ids) + len(completion),
        },
        "prompt_token_ids": token_ids,
        "prompt_logprobs": [
            None if logprob is None else {str(token_id): {"logprob": logprob, "rank": None, "decoded_token": None}}
            for token_id, logprob in zip(token_ids, logprobs)
        ],
    }


class TeacherProxy:
    def __init__(self, config: CortexTeacherProxyConfig, sampler: AsyncArcticRLClient | None = None) -> None:
        self.config = config
        self.teacher = config.teacher
        self.logger = setup_logger(config.log_level)
        self.activity = CortexActivity()
        self.slots = asyncio.Semaphore(self.teacher.max_concurrency)
        self.sampler = sampler
        proof_dir = config.cortex.proof_dir
        self.proof = TeacherProof(proof_dir, self.teacher.name, config.job_id) if proof_dir is not None else None

    async def score(self, token_ids: list[int]) -> tuple[dict[str, Any], list[float | None]]:
        """The Cortex generation of ``token_ids`` and the teacher's log-prob of each token."""
        if len(token_ids) < 2:
            raise web.HTTPBadRequest(text="A teacher scores sequences of at least 2 tokens.")
        if len(token_ids) >= self.config.max_model_len:
            raise web.HTTPBadRequest(
                text=(
                    f"Teacher {self.teacher.name} scores sequences shorter than its max_model_len "
                    f"{self.config.max_model_len}, got {len(token_ids)} tokens"
                )
            )
        async with self.slots, self.activity.request():
            results = await self.sampler.generate(
                [token_ids], sampling_params=[dict(CORTEX_SCORING_PARAMS)], routing_key=[None]
            )
        if len(results) != 1:
            raise RuntimeError(f"Cortex generate returned {len(results)} results for one prompt")
        return results[0], prompt_logprobs(results[0], token_ids)

    async def handle_generate(self, request: web.Request) -> web.Response:
        body = await request.json(loads=orjson.loads)
        if body.get("model") not in (None, self.teacher.name):
            raise web.HTTPNotFound(text=f"This proxy serves teacher {self.teacher.name!r}, not {body.get('model')!r}")
        if body.get("features") is not None or body.get("content_parts") is not None:
            raise web.HTTPBadRequest(text="Cortex teachers score text-only sequences.")
        if (body.get("sampling_params") or {}).get("prompt_logprobs") is None:
            raise web.HTTPBadRequest(text="A teacher proxy only prefill-scores: set sampling_params.prompt_logprobs.")
        token_ids = [int(token_id) for token_id in body["token_ids"]]
        result, logprobs = await self.score(token_ids)
        if self.proof is not None:
            self.proof.score(token_ids, logprobs)
        self.logger.debug(
            f"Teacher {self.teacher.name} scored {len(token_ids)} tokens (sequence {sequence_fingerprint(token_ids)},"
            f" mean log-prob {sum(logprobs[1:]) / (len(logprobs) - 1):.4f})"
        )
        response = generate_response(self.teacher.name, token_ids, logprobs, result)
        return web.Response(body=orjson.dumps(response), content_type="application/json")

    async def handle_models(self, request: web.Request) -> web.Response:
        model = {
            "id": self.teacher.name,
            "object": "model",
            "owned_by": "cortex",
            "root": self.teacher.model or self.teacher.name,
            "max_model_len": self.config.max_model_len,
        }
        return web.json_response({"object": "list", "data": [model]})

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=256 * 1024**2)
        app.add_routes(
            [
                web.get("/health", self.handle_health),
                web.get("/v1/models", self.handle_models),
                web.post("/inference/v1/generate", self.handle_generate),
            ]
        )
        return app

    async def keepalive(self, interval: float) -> None:
        """Rollouts can leave a teacher without scoring requests for longer than the idle timeout."""
        await self.activity.keepalive(interval, lambda: self.score([0, 0]), self.logger)

    async def run(self) -> None:
        cortex = self.config.cortex
        if self.sampler is None:
            client_config = arctic_client_config(
                cortex,
                job_id=self.config.job_id,
                model_name=self.teacher.model or self.teacher.name,
                max_seq_len=self.config.max_model_len,
                sampling_gpus=self.teacher.num_gpus,
                sampling_index=self.config.sub_job_index,
            )
            self.logger.info(
                f"Attaching teacher {self.teacher.name} to Cortex sub-job {client_config.sampling_job_id}"
            )
            self.sampler = await asyncio.to_thread(AsyncArcticRLClient, client_config)
        # Check the scoring path end to end before reporting healthy.
        await self.score([0, 0])

        runner = web.AppRunner(self.app(), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, self.teacher.host, self.teacher.port).start()
        self.logger.info(f"Serving teacher {self.teacher.name} from Cortex at {self.teacher.base_url}")
        try:
            if cortex.keepalive is None:
                await asyncio.Event().wait()
            await self.keepalive(cortex.keepalive)
        finally:
            await runner.cleanup()
            # Close the HTTP session only: the client's shutdown() cancels the Cortex job,
            # which belongs to the launcher.
            await asyncio.to_thread(self.sampler.transport.close)


def main() -> None:
    config = cli(CortexTeacherProxyConfig)
    set_proc_title(f"Teacher-{config.teacher.name}")
    asyncio.run(TeacherProxy(config).run())


if __name__ == "__main__":
    main()
