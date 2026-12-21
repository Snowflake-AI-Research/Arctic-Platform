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

"""The reranker proxy, called the way a client of vLLM's ``/v1/rerank`` calls it.

The proxy serves for real on a local port; its Cortex sampler is a fake that answers one-token
generations with ``logprob_token_ids`` the way a Cortex sampling job on vLLM 0.35 does: the sampled
token, then each asked token, as ``{token_id: {logprob, rank}}`` keyed by the token id as a string.
"""

from __future__ import annotations

import asyncio
import math
import os
import signal

import aiohttp
import jinja2
import orjson
import pytest

from arctic_platform.integrations.prime_rl.config import CortexConfig
from arctic_platform.integrations.prime_rl.reranker import CHAT_TEMPLATE
from arctic_platform.integrations.prime_rl.reranker import CortexRerankerConfig
from arctic_platform.integrations.prime_rl.reranker import CortexRerankerProxyConfig
from arctic_platform.integrations.prime_rl.reranker import RerankerProxy
from arctic_platform.integrations.prime_rl.reranker import RerankRenderer
from arctic_platform.integrations.prime_rl.reranker import RerankRequestError
from arctic_platform.integrations.prime_rl.reranker import next_token_score
from arctic_platform.integrations.prime_rl.reranker import reranker_job_body
from arctic_platform.integrations.prime_rl.reranker import serve
from arctic_platform.integrations.prime_rl.reranker import sigmoid
from arctic_platform.integrations.prime_rl.reranker import truncate
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import reserve_free_port

pytestmark = pytest.mark.usefixtures("cortex_env")

RERANKER = "Qwen/Qwen3-Reranker-0.6B"
YES, NO = 9693, 2152
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
# The prompt format of the Qwen3-Reranker model card.
CARD = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


class FakeTokenizer:
    """Renders the chat template as transformers does (trim_blocks, lstrip_blocks) and tokenizes one id
    per character, above the ids of "yes" and "no"."""

    unk_token_id = None

    def __init__(self) -> None:
        self.env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"yes": YES, "no": NO}[token]

    def apply_chat_template(self, conversations, chat_template, tokenize, **kwargs):
        assert tokenize is False
        template = self.env.from_string(chat_template)
        return [template.render(messages=messages, **kwargs) for messages in conversations]

    def __call__(self, texts, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [[10_000 + ord(char) for char in text] for text in texts]}

    def decode(self, ids) -> str:
        return "".join(chr(token_id - 10_000) for token_id in ids)


def logit_gap(prompt: list[int]) -> float:
    """The fake model's logprob("yes") - logprob("no") for a prompt: larger for documents with "Paris"."""
    text = "".join(chr(token_id - 10_000) for token_id in prompt if token_id >= 10_000)
    return (4.0 if "Paris" in text else -3.0) + (len(prompt) % 7) / 10.0


class FakeCortexSampler:
    """``AsyncArcticRLClient.generate`` of a Cortex sampling job, with a JSON roundtrip."""

    def __init__(self, *, drop_no_for: str | None = None, fail: bool = False) -> None:
        self.calls: list[tuple[list, list, list]] = []
        self.drop_no_for = drop_no_for
        self.fail = fail
        self.closed = False

    async def generate(self, prompts, sampling_params, routing_key):
        self.calls.append((prompts, sampling_params, routing_key))
        if self.fail:
            raise RuntimeError("cortex request failed: job not running")
        results = []
        for prompt, params in zip(prompts, sampling_params):
            # Full-vocabulary log-probs: 0.5 of the mass is on other tokens, the sampled one among them.
            gap = logit_gap(prompt)
            logprobs = {YES: -math.log1p(math.exp(-gap)) - math.log(2), NO: -math.log1p(math.exp(gap)) - math.log(2)}
            position = {"13": {"logprob": -1.2, "rank": 4}}
            text = "".join(chr(token_id - 10_000) for token_id in prompt if token_id >= 10_000)
            for rank, token in enumerate(params["logprob_token_ids"], start=1):
                if not (token == NO and self.drop_no_for and self.drop_no_for in text):
                    position[str(token)] = {"logprob": logprobs[token], "rank": rank}
            results.append({"token_ids": [13], "finish_reason": "length", "logprobs": [position]})
        return orjson.loads(orjson.dumps(results))

    @property
    def transport(self):
        sampler = self

        class Transport:
            def close(self) -> None:
                sampler.closed = True

        return Transport()


class ProxyServer:
    def __init__(self, sampler: FakeCortexSampler, max_model_len: int = 8192) -> None:
        port = reserve_free_port(get_unique_port_number())
        self.config = CortexRerankerProxyConfig(
            cortex=CortexConfig(keepalive=None),
            reranker=CortexRerankerConfig(
                job_id="RERANKER_JOB", port=port, host="127.0.0.1", max_model_len=max_model_len
            ),
        )
        self.proxy = RerankerProxy(
            self.config,
            renderer=RerankRenderer(FakeTokenizer(), CHAT_TEMPLATE.read_text()),
            sampler=sampler,
            logger=_Logger(),
        )
        self.base = self.config.reranker.base_url

    async def __aenter__(self) -> "ProxyServer":
        from aiohttp import web

        self.runner = web.AppRunner(self.proxy.app(), access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.config.reranker.port).start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.runner.cleanup()


class _Logger:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def __getattr__(self, level):
        return self.lines.append


def client_payload(query: str, documents: list[str], top_n: int) -> dict:
    """A vLLM ``/v1/rerank`` request with a Qwen3 reranker ``instruction``."""
    return {
        "model": RERANKER,
        "query": query,
        "documents": documents,
        "instruction": INSTRUCTION,
        "truncate_prompt_tokens": -1,
        "top_n": top_n,
    }


async def post(server: ProxyServer, payload: dict, versioned: bool = True) -> tuple[int, dict | str]:
    root = server.base if versioned else server.base.removesuffix("/v1")
    async with aiohttp.ClientSession() as session:
        async with session.post(f"{root}/rerank", json=payload) as response:
            if response.status == 200:
                return response.status, await response.json()
            return response.status, await response.text()


def expected_score(server: ProxyServer, query: str, document: str) -> float:
    [ids] = server.proxy.renderer.render(query, [document], {"instruction": INSTRUCTION})
    return sigmoid(logit_gap(ids))


DOCS = [
    "Berlin is the capital and largest city of Germany.",
    "Paris is the capital and most populous city of France.",
    "The mitochondrion is an organelle.",
    "Paris hosts the Louvre.",
]


def test_a_rerank_client_payload_is_scored_in_one_cortex_request():
    sampler = FakeCortexSampler()

    async def roundtrip():
        async with ProxyServer(sampler) as server:
            status, body = await post(server, client_payload("What is the capital of France?", DOCS, top_n=3))
            return server, status, body

    server, status, body = asyncio.run(roundtrip())
    assert status == 200
    assert body["model"] == RERANKER
    indices = [item["index"] for item in body["results"]]
    assert indices[:2] in ([1, 3], [3, 1]) and len(indices) == 3
    for item in body["results"]:
        assert item["relevance_score"] == pytest.approx(
            expected_score(server, "What is the capital of France?", DOCS[item["index"]]), abs=1e-12
        )
        assert item["document"] == {"text": DOCS[item["index"]]}
    scores = [item["relevance_score"] for item in body["results"]]
    assert scores == sorted(scores, reverse=True)
    [(prompts, params, routing)] = sampler.calls
    assert len(prompts) == len(DOCS)
    assert params == [{"max_tokens": 1, "temperature": 1.0, "logprob_token_ids": [YES, NO]}] * len(DOCS)
    assert routing == [None] * len(DOCS)
    assert body["usage"]["total_tokens"] == sum(map(len, prompts))


def test_a_split_call_scores_as_one_request():
    sampler = FakeCortexSampler()
    documents = DOCS + ["Lyon is in France.", "Paris, Texas."]

    async def roundtrip():
        async with ProxyServer(sampler) as server:
            server.proxy.reranker.max_prompts_per_request = 4
            return server, *(await post(server, client_payload("What is the capital of France?", documents, 0)))

    server, status, body = asyncio.run(roundtrip())
    assert status == 200
    assert [len(prompts) for prompts, _, _ in sampler.calls] == [4, 2]
    for item in body["results"]:
        assert item["relevance_score"] == pytest.approx(
            expected_score(server, "What is the capital of France?", documents[item["index"]]), abs=1e-12
        )


def test_prompts_render_as_the_model_card():
    renderer = RerankRenderer(FakeTokenizer(), CHAT_TEMPLATE.read_text())
    query, document = "How do I create a stream?", "CREATE STREAM s ON TABLE t;"
    for kwargs, instruction in [({"instruction": "Find SQL."}, "Find SQL."), ({}, INSTRUCTION)]:
        [ids] = renderer.render(query, [document], kwargs)
        assert FakeTokenizer().decode(ids) == CARD.format(instruction=instruction, query=query, document=document)


def test_prompts_render_with_the_qwen3_tokenizer_as_the_model_card():
    """The real tokenizer's apply_chat_template, when a Qwen3 tokenizer is in the local Hub cache."""
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        pytest.skip("no local Qwen3 tokenizer")
    renderer = RerankRenderer(tokenizer, CHAT_TEMPLATE.read_text())
    assert (renderer.yes, renderer.no) == (YES, NO)
    query, documents = "What is the capital of France?", ["Paris is the capital of France.", "Berlin."]
    rendered = renderer.render(query, documents, {"instruction": INSTRUCTION})
    for ids, document in zip(rendered, documents):
        text = CARD.format(instruction=INSTRUCTION, query=query, document=document)
        assert ids == tokenizer(text, add_special_tokens=False)["input_ids"]


def test_a_result_without_a_label_log_prob_is_a_503():
    sampler = FakeCortexSampler(drop_no_for="Louvre")

    async def roundtrip():
        async with ProxyServer(sampler) as server:
            return await post(server, client_payload("Capital of France?", DOCS, top_n=len(DOCS)))

    status, text = asyncio.run(roundtrip())
    assert status == 503
    assert f"omitted the log-prob of token {NO}" in text
    assert len(sampler.calls) == 1


def test_top_n_zero_returns_every_document_and_ties_keep_document_order():
    sampler = FakeCortexSampler()
    documents = ["same", "same", "Paris", "same"]

    async def roundtrip():
        async with ProxyServer(sampler) as server:
            return await post(server, client_payload("q", documents, 0), versioned=False)

    status, body = asyncio.run(roundtrip())
    assert status == 200
    assert [item["index"] for item in body["results"]] == [2, 0, 1, 3]


def test_models_health_and_refusals():
    async def query():
        async with ProxyServer(FakeCortexSampler()) as server:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{server.base}/models") as models:
                    listed = await models.json()
                async with session.get(f"http://127.0.0.1:{server.config.reranker.port}/health") as health:
                    healthy = health.status
            wrong_model = await post(server, {**client_payload("q", ["d"], 1), "model": "other"})
            not_a_list = await post(server, {"model": RERANKER, "query": "q", "documents": "d"})
            empty = await post(server, client_payload("q", [], 0))
            return listed, healthy, wrong_model, not_a_list, empty

    listed, healthy, wrong_model, not_a_list, empty = asyncio.run(query())
    assert [model["id"] for model in listed["data"]] == [RERANKER]
    assert listed["data"][0]["max_model_len"] == 8192
    assert healthy == 200
    assert wrong_model[0] == 404
    assert not_a_list[0] == 400
    assert empty[0] == 200 and empty[1]["results"] == []


def test_a_cortex_failure_is_a_503_the_client_retries():
    async def roundtrip():
        async with ProxyServer(FakeCortexSampler(fail=True)) as server:
            return await post(server, client_payload("q", DOCS, 2))

    status, text = asyncio.run(roundtrip())
    assert status == 503
    assert "job not running" in text


def test_long_prompts_keep_their_last_tokens_as_vllm_truncates():
    ids = list(range(20))
    assert truncate(ids, -1, 8) == ids[-8:]
    assert truncate(ids, 5, 8) == ids[-5:]
    assert truncate(ids[:6], -1, 8) == ids[:6]
    assert truncate(ids[:8], None, 8) == ids[:8]
    with pytest.raises(RerankRequestError):
        truncate(ids, None, 8)
    with pytest.raises(RerankRequestError):
        truncate(ids, 9, 8)

    sampler = FakeCortexSampler()

    async def roundtrip():
        async with ProxyServer(sampler, max_model_len=300) as server:
            return await post(server, client_payload("q", ["x" * 1000], 1))

    status, _ = asyncio.run(roundtrip())
    assert status == 200
    [(prompts, _, _)] = sampler.calls
    assert len(prompts[0]) == 300


def test_next_token_score_reads_int_and_str_keys_and_refuses_bad_logprobs():
    top = {YES: {"logprob": -0.1, "rank": 1}, str(NO): {"logprob": -2.4, "rank": 2}}
    assert next_token_score({"logprobs": [top]}, YES, NO) == pytest.approx(sigmoid(2.3))
    with pytest.raises(RuntimeError, match=f"token {NO}"):
        next_token_score({"logprobs": [{str(YES): {"logprob": -0.1}}]}, YES, NO)
    with pytest.raises(RuntimeError):
        next_token_score({"logprobs": None}, YES, NO)
    with pytest.raises(RuntimeError):
        next_token_score({"logprobs": [{str(YES): {"logprob": float("nan")}, str(NO): {"logprob": -1.0}}]}, YES, NO)
    assert sigmoid(-800.0) == 0.0 and sigmoid(800.0) == 1.0


def test_job_body_serves_the_staged_weights_with_an_fp32_lm_head():
    reranker = CortexRerankerConfig(
        model="Qwen/Qwen3-0.6B",
        external_stage_path="@DB.SCHEMA.WEIGHTS/qwen3-reranker-0.6b",
        hardware="H200",
        vllm_config={"tensor_parallel_size": 1},
        comment="rerank-test",
    )
    body = reranker_job_body(CortexConfig(idle_timeout_seconds=3600), reranker)
    [sub_job] = body["sub_job_configs"]
    assert sub_job["job_type"] == "sampling"
    assert sub_job["model_name"] == "Qwen/Qwen3-0.6B"
    assert sub_job["source_checkpoint_info"] == {"external_stage_path": "@DB.SCHEMA.WEIGHTS/qwen3-reranker-0.6b"}
    inference = sub_job["inference_config"]
    assert inference["n_gpus"] == 1
    assert inference["max_seq_len"] == inference["vllm_config"]["max_model_len"] == 8193
    assert inference["model_options"] == {"lm_head": {"fp32": True}}
    assert inference["vllm_config"]["fp32_lm_head"] is True
    assert inference["vllm_config"]["tensor_parallel_size"] == 1
    assert body["hardware"] == "H200"
    assert body["idle_timeout_seconds"] == 3600
    assert body["comment"] == "rerank-test"
    # bf16 by default: the checkpoint's own dtype, as vLLM serves it by default.
    assert "extra_engine_kwargs" not in inference["vllm_config"]

    fp32 = reranker.model_copy(
        update={"dtype": "float32", "vllm_config": {"extra_engine_kwargs": {"max_num_batched_tokens": 32768}}}
    )
    vllm_config = reranker_job_body(CortexConfig(idle_timeout_seconds=3600), fp32)["sub_job_configs"][0][
        "inference_config"
    ]["vllm_config"]
    assert vllm_config["extra_engine_kwargs"] == {"max_num_batched_tokens": 32768, "dtype": "float32"}


def test_sigterm_stops_the_proxy_through_its_cleanup():
    cleaned_up = []

    class Proxy:
        async def run(self) -> None:
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)  # the job cancel awaits too
                cleaned_up.append(True)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(serve(Proxy()))
    assert cleaned_up == [True]


def test_config_needs_exactly_one_job_source():
    with pytest.raises(ValueError, match="exactly one"):
        CortexRerankerConfig()
    with pytest.raises(ValueError, match="exactly one"):
        CortexRerankerConfig(job_id="JOB", model="Qwen/Qwen3-0.6B")
    with pytest.raises(ValueError, match="starting with '@'"):
        CortexRerankerConfig(model="Qwen/Qwen3-0.6B", external_stage_path="DB.SCHEMA.STAGE/path")
    with pytest.raises(ValueError, match="needs model"):
        CortexRerankerConfig(job_id="JOB", external_stage_path="@DB.SCHEMA.STAGE/path")


def test_run_scores_once_before_serving_and_closes_only_its_session():
    sampler = FakeCortexSampler()
    server = ProxyServer(sampler)

    async def serve():
        task = asyncio.create_task(server.proxy.run())
        url = f"http://127.0.0.1:{server.config.reranker.port}/health"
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
    assert server.proxy.created_job_id is None
