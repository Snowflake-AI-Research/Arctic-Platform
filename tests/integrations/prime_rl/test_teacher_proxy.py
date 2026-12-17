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

"""The teacher proxy, scored through the pinned prime-rl client the ``opd`` algorithm uses.

The proxy serves for real on a local port; only its Cortex sampler is a fake that answers
``prompt_logprobs`` the way a Cortex sampling job does (one ``{token_id: {logprob, rank}}``
per position, keyed by the token id as a string, ``None`` first).
"""

from __future__ import annotations

import asyncio

import aiohttp
import openai
import orjson
import pytest
from aiohttp import web
from prime_rl.configs.algorithm import FrozenModelConfig

from arctic_platform.integrations.prime_rl._prime_rl import SAMPLE_LINE
from arctic_platform.integrations.prime_rl.config import CortexConfig
from arctic_platform.integrations.prime_rl.config import CortexTeacherConfig
from arctic_platform.integrations.prime_rl.config import CortexTeacherProxyConfig
from arctic_platform.integrations.prime_rl.teacher import TeacherProxy
from arctic_platform.integrations.prime_rl.teacher import generate_response
from arctic_platform.integrations.prime_rl.teacher import sequence_fingerprint
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import reserve_free_port


async def connect_frozen_client(config: FrozenModelConfig):
    """prime-rl's client of a frozen teacher, as its opd algorithm connects one."""
    if SAMPLE_LINE:
        from prime_rl.orchestrator.algo.base import connect_frozen_pool

        return await connect_frozen_pool(config)
    from prime_rl.orchestrator.clients import connect_frozen_client as connect

    return await connect(config)


async def close(client) -> None:
    await (client.stop() if SAMPLE_LINE else client.aclose())


pytestmark = pytest.mark.usefixtures("cortex_env")

TEACHER = "Qwen/Qwen3.8-27B"


def teacher_logprob(position: int, token_id: int) -> float:
    return -((token_id * 7 + position) % 50) / 10.0 - 0.01


class FakeCortexSampler:
    """``AsyncArcticRLClient.generate`` of a Cortex sampling job, with a JSON roundtrip."""

    def __init__(self, *, drop_position: int | None = None) -> None:
        self.calls: list[tuple[list, list, list]] = []
        self.drop_position = drop_position

    async def generate(self, prompts, sampling_params, routing_key):
        self.calls.append((prompts, sampling_params, routing_key))
        [prompt] = prompts
        prompt_logprobs = [None] + [
            {str(token_id): {"logprob": teacher_logprob(position, token_id), "rank": 3}}
            for position, token_id in enumerate(prompt[1:], start=1)
        ]
        if self.drop_position is not None:
            prompt_logprobs[self.drop_position] = None
        result = {"token_ids": [11], "finish_reason": "length", "prompt_logprobs": prompt_logprobs}
        return [orjson.loads(orjson.dumps(result))]

    @property
    def transport(self):
        sampler = self

        class Transport:
            async def aclose(self) -> None:
                sampler.closed = True

        return Transport()


class ProxyServer:
    def __init__(self, sampler: FakeCortexSampler, max_model_len: int = 64) -> None:
        port = reserve_free_port(get_unique_port_number())
        self.config = CortexTeacherProxyConfig(
            cortex=CortexConfig(keepalive=None),
            teacher=CortexTeacherConfig(name=TEACHER, model=TEACHER, port=port, host="127.0.0.1"),
            job_id="TEACHER_JOB",
            max_model_len=max_model_len,
        )
        self.proxy = TeacherProxy(self.config, sampler=sampler)

    async def __aenter__(self) -> "ProxyServer":
        self.runner = web.AppRunner(self.proxy.app(), access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.config.teacher.port).start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.runner.cleanup()

    @property
    def frozen_model(self) -> FrozenModelConfig:
        base_url = self.config.teacher.base_url
        return FrozenModelConfig(
            name=TEACHER, base_url=[base_url] if SAMPLE_LINE else base_url, wait_for_ready_timeout=10
        )


@pytest.fixture
def no_retries(monkeypatch):
    """Fail fast on an error response instead of the OpenAI SDK's retry backoff."""
    original = openai.AsyncOpenAI.__init__

    def init(self, *args, **kwargs):
        kwargs["max_retries"] = 0
        original(self, *args, **kwargs)

    monkeypatch.setattr(openai.AsyncOpenAI, "__init__", init)


def test_prime_rl_scores_through_the_proxy(generate_response_model):
    token_ids = [5, 17, 3, 3, 900, 42]
    sampler = FakeCortexSampler()

    async def roundtrip():
        async with ProxyServer(sampler) as server:
            client = await connect_frozen_client(server.frozen_model)
            try:
                return await client.score(token_ids)
            finally:
                await close(client)

    scores = asyncio.run(roundtrip())

    # One per token, the leading token's 0.0 as prime-rl's parser fills it: what
    # assign_reference_logprobs checks before projecting them onto the branch.
    assert len(scores) == len(token_ids)
    assert scores[0] == 0.0
    for position, (score, token_id) in enumerate(zip(scores[1:], token_ids[1:]), start=1):
        assert score == pytest.approx(teacher_logprob(position, token_id))
    [(prompts, params, routing)] = sampler.calls
    assert prompts == [token_ids]
    assert params == [{"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0}]
    assert routing == [None]


def test_sequence_fingerprint():
    """The scoring log's id of a sequence, which a rollout's token ids reproduce."""
    assert sequence_fingerprint([5, 17, 3]) == sequence_fingerprint([5, 17, 3])
    assert sequence_fingerprint([5, 17, 3]) != sequence_fingerprint([5, 173])
    assert len(sequence_fingerprint([5, 17, 3])) == 12


def test_response_matches_vllm_generate_response(generate_response_model):
    token_ids = [5, 17, 3]
    logprobs = [None, -0.5, -1.25]
    response = generate_response(TEACHER, token_ids, logprobs, {"token_ids": [9], "finish_reason": "length"})
    assert set(response) <= set(generate_response_model.model_fields)
    parsed = generate_response_model.model_validate_json(orjson.dumps(response))
    assert parsed.prompt_logprobs[0] is None
    assert [next(iter(entry.values())).logprob for entry in parsed.prompt_logprobs[1:]] == [-0.5, -1.25]
    assert [next(iter(entry)) for entry in parsed.prompt_logprobs[1:]] == [17, 3]
    assert parsed.choices[0].token_ids == [9]


def test_models_and_health(generate_response_model):
    async def query():
        async with ProxyServer(FakeCortexSampler()) as server:
            async with aiohttp.ClientSession() as session:
                base = f"http://127.0.0.1:{server.config.teacher.port}"
                async with session.get(f"{base}/health") as health:
                    status = health.status
                async with session.get(f"{base}/v1/models") as models:
                    return status, await models.json()

    status, models = asyncio.run(query())
    assert status == 200
    assert [model["id"] for model in models["data"]] == [TEACHER]
    assert models["data"][0]["max_model_len"] == 64


def test_run_scores_once_before_serving_and_closes_only_its_session():
    sampler = FakeCortexSampler()
    server = ProxyServer(sampler)

    async def serve():
        task = asyncio.create_task(server.proxy.run())
        url = f"http://127.0.0.1:{server.config.teacher.port}/health"
        async with aiohttp.ClientSession() as session:
            for _ in range(100):
                try:
                    async with session.get(url) as health:
                        if health.status == 200:
                            break
                except aiohttp.ClientConnectionError:
                    await asyncio.sleep(0.05)
            else:
                raise AssertionError("the proxy never served")
        calls_when_healthy = list(sampler.calls)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return calls_when_healthy

    calls = asyncio.run(serve())
    assert [prompts for prompts, _, _ in calls] == [[[0, 0]]]
    assert sampler.closed


def test_a_missing_teacher_position_fails_the_score(generate_response_model, no_retries):
    async def roundtrip():
        async with ProxyServer(FakeCortexSampler(drop_position=2)) as server:
            client = await connect_frozen_client(server.frozen_model)
            try:
                return await client.score([5, 17, 3, 4])
            finally:
                await close(client)

    with pytest.raises(openai.InternalServerError):
        asyncio.run(roundtrip())


def test_a_sequence_too_long_for_the_teacher_is_rejected(generate_response_model, no_retries):
    async def roundtrip():
        async with ProxyServer(FakeCortexSampler(), max_model_len=4) as server:
            client = await connect_frozen_client(server.frozen_model)
            try:
                return await client.score([1, 2, 3, 4])
            finally:
                await close(client)

    with pytest.raises(openai.BadRequestError) as error:
        asyncio.run(roundtrip())
    # Some prime-rl versions read the score as a raw response, so the message omits the body.
    assert "shorter than its max_model_len 4" in error.value.response.text
