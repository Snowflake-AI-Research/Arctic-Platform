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

"""A reranker proxy: vLLM's ``/v1/rerank`` for a Qwen3 reranker, served from a Cortex sampling job.

A Qwen3 reranker is a causal LM asked whether a document meets a query; vLLM serves it as a
sequence classifier (``Qwen3ForSequenceClassification`` with ``classifier_from_token = ["no", "yes"]``)
whose score is ``sigmoid(h . (w_yes - w_no))`` at the last prompt position, with the LM-head rows in
fp32 (``from_2_way_softmax`` in ``vllm/model_executor/models/adapters.py``). That equals
``sigmoid(logprob("yes") - logprob("no"))`` of the next token, because the softmax normalizer cancels.

Cortex has no pooling route, so the proxy renders each (query, document) pair with the reranker's chat
template, asks the sampling job for one token with the raw log-probs of "yes" and "no" at the next
position (``logprob_token_ids``), and computes the score from them. Top-k log-probs would not do: for an
irrelevant document "yes" is usually far outside the top 20. The job must run with the fp32 LM head:
bf16 logits are 0.06-0.125 apart at the magnitudes involved, up to about 0.025 in score.

One rerank call is one Cortex generate request with one prompt per document (or several, sent together, with
``max_prompts_per_request``); at most ``max_concurrency`` calls are in flight, the rest wait in arrival order.
"""

import asyncio
import math
import signal
import time
import uuid
from pathlib import Path
from typing import Any
from typing import Protocol

import orjson
from aiohttp import web
from prime_rl.utils.config import BaseConfig
from pydantic import Field
from pydantic import model_validator

from .config import CortexConfig
from .serving import CortexActivity

RERANKER_NAME = "Qwen/Qwen3-Reranker-0.6B"
CHAT_TEMPLATE = Path(__file__).with_name("qwen3_reranker.jinja")
YES_TOKEN = "yes"
NO_TOKEN = "no"


class CortexRerankerConfig(BaseConfig):
    """A Qwen3 reranker served from a Cortex sampling job, behind a local proxy that answers vLLM's
    ``/v1/rerank``. Point a vLLM rerank client's base URL (or the sandbox callback forward of
    its port) at ``base_url``, asking for model ``name``."""

    name: str = RERANKER_NAME
    """Served model name: the ``rerank_model`` the callers ask for."""

    port: int = 8086
    """Port the reranker proxy serves on."""

    host: str = "localhost"
    """Host the reranker proxy serves on."""

    job_id: str | None = None
    """Attach to this running Cortex sampling job instead of creating one. An attached job is never cancelled."""

    model: str | None = None
    """Cortex catalog model of the created sampling job, of the reranker's architecture
    (``Qwen/Qwen3-0.6B`` for ``Qwen/Qwen3-Reranker-0.6B``)."""

    external_stage_path: str | None = None
    """The reranker's weights and tokenizer (``source_checkpoint_info.external_stage_path``, a fully
    qualified ``@DB.SCHEMA.STAGE/path``)."""

    tokenizer: str = RERANKER_NAME
    """The reranker's tokenizer: a Hugging Face id, or a local directory where the Hub is out of reach."""

    chat_template: Path = CHAT_TEMPLATE
    """The reranker chat template: messages ``{"role": "query"}`` and ``{"role": "document"}``, and an
    ``instruction`` keyword. The default is the Qwen3-Reranker prompt format with its default instruction."""

    max_model_len: int = Field(8192, ge=8)
    """Longest rendered prompt scored, as vLLM's ``--max-model-len`` of the server this replaces.
    ``truncate_prompt_tokens = -1`` keeps the last ``max_model_len`` tokens, as vLLM does."""

    num_gpus: int = Field(1, ge=1)
    """GPUs of the created sampling job."""

    hardware: str | None = None
    """GPU type of the created job (``H200``, ``B200`` or ``B300``). None uses ``cortex.hardware``."""

    gpu_memory_utilization: float = Field(0.85, gt=0, le=1)
    """vLLM GPU memory fraction of the created sampling job."""

    vllm_config: dict[str, Any] = {}
    """Further vLLM engine settings of the created sampling job."""

    fp32_lm_head: bool = True
    """Compute the created job's logits in fp32. Without it scores drift by up to about 0.025."""

    dtype: str | None = None
    """Engine dtype of the created job (vLLM's ``dtype``). None runs the checkpoint's own bf16, as
    vLLM serves the reranker by default. ``float32`` scores about 10x closer to an fp32 model
    (within about 6e-3, against 0.07) at about a third of the throughput. The sampling sub-job's own
    ``dtype`` does not reach the engine."""

    max_concurrency: int = Field(32, ge=1)
    """Rerank calls the proxy keeps in flight on the sampling job."""

    max_prompts_per_request: int | None = Field(None, ge=1)
    """Split a rerank call into Cortex generate requests of at most this many prompts, sent together.
    None sends one request per call."""

    poll_interval: float | None = Field(None, gt=0)
    """Seconds before the first poll of a generate request; later polls back off 1.25x up to 6 s. None keeps
    the Cortex transport's 0.5 s. A call takes 0.3-2 s, so the first polls set most of its latency."""

    comment: str | None = None
    """Comment on the created job, to find it in job listings."""

    @model_validator(mode="after")
    def validate_job(self):
        if (self.job_id is None) == (self.model is None):
            raise ValueError("Reranker: set exactly one of job_id (attach) and model (create).")
        if self.external_stage_path is not None:
            if self.model is None:
                raise ValueError("Reranker: external_stage_path needs model (the created job's model).")
            if not self.external_stage_path.startswith("@"):
                raise ValueError(
                    "Reranker: external_stage_path must be a fully qualified stage path starting with '@', "
                    f"got {self.external_stage_path!r}."
                )
        return self

    @property
    def window(self) -> int:
        """Context of the sampling job: the longest prompt and one generated token. Cortex scores a prompt
        only when it is shorter than the window."""
        return self.max_model_len + 1

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


class CortexRerankerProxyConfig(BaseConfig):
    """The reranker proxy: vLLM's ``/v1/rerank`` in front of a Cortex sampling job."""

    cortex: CortexConfig = Field(default_factory=CortexConfig)
    """Connection, timeouts and keepalive. ``keep_job`` keeps a created job when the proxy exits."""

    reranker: CortexRerankerConfig

    log_level: str = "info"


def reranker_job_body(cortex: CortexConfig, reranker: CortexRerankerConfig) -> dict[str, Any]:
    """A sampling-only job serving the reranker's weights on its base architecture."""
    assert reranker.model is not None, "an attached reranker has no job body"
    window = reranker.window
    inference_config: dict[str, Any] = {
        "max_seq_len": window,
        "n_gpus": reranker.num_gpus,
        "gpu_memory_utilization": reranker.gpu_memory_utilization,
        "vllm_config": {
            "max_model_len": window,
            "gpu_memory_utilization": reranker.gpu_memory_utilization,
            **reranker.vllm_config,
        },
    }
    if reranker.fp32_lm_head:
        # Both spellings, as jobs._sampling_sub_job sends them: builds without model_options read vllm_config's.
        inference_config["model_options"] = {"lm_head": {"fp32": True}}
        inference_config["vllm_config"]["fp32_lm_head"] = True
    if reranker.dtype is not None:
        extra = dict(inference_config["vllm_config"].get("extra_engine_kwargs") or {})
        inference_config["vllm_config"]["extra_engine_kwargs"] = {**extra, "dtype": reranker.dtype}
    sub_job: dict[str, Any] = {
        "job_type": "sampling",
        "model_name": reranker.model,
        "dtype": "bfloat16",
        "inference_config": inference_config,
    }
    if reranker.external_stage_path is not None:
        sub_job["source_checkpoint_info"] = {"external_stage_path": reranker.external_stage_path}
    body: dict[str, Any] = {"sub_job_configs": [sub_job], "idle_timeout_seconds": cortex.job_idle_timeout()}
    hardware = reranker.hardware or cortex.hardware
    if hardware is not None:
        body["hardware"] = hardware
    if cortex.image_tag is not None:
        body["debug"] = {"job": {"image_tag": cortex.image_tag}}
    if reranker.comment is not None:
        body["comment"] = reranker.comment
    return body


class RerankRequestError(ValueError):
    """A rerank request vLLM would refuse with 400."""


class Sampler(Protocol):
    async def generate(self, prompts: list, sampling_params: list[dict], routing_key: list) -> list[dict]: ...


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _entry_logprob(position: Any, token_id: int) -> float | None:
    """A token's log-prob in one ``{token_id: {logprob, rank}}`` position, keyed by int or str."""
    if not isinstance(position, dict):
        return None
    entry = position.get(token_id, position.get(str(token_id)))
    if entry is None:
        return None
    logprob = float(entry["logprob"] if isinstance(entry, dict) else entry)
    if not math.isfinite(logprob) or logprob > 0:
        raise RuntimeError(f"Cortex returned log-prob {logprob} for token {token_id}")
    return logprob


def next_token_score(result: dict[str, Any], yes: int, no: int) -> float:
    """The score from the "yes" and "no" log-probs of a one-token generation."""
    positions = result.get("logprobs")
    if not isinstance(positions, list) or not positions:
        raise RuntimeError(f"Cortex returned no log-probs for the generated token: {positions!r}")
    yes_logprob, no_logprob = _entry_logprob(positions[0], yes), _entry_logprob(positions[0], no)
    if yes_logprob is None or no_logprob is None:
        raise RuntimeError(f"Cortex omitted the log-prob of token {yes if yes_logprob is None else no}")
    return sigmoid(yes_logprob - no_logprob)


def truncate(ids: list[int], truncate_prompt_tokens: int | None, max_model_len: int) -> list[int]:
    """vLLM's prompt truncation: ``-1`` keeps the last ``max_model_len`` tokens, ``k`` the last ``k``, and
    None refuses a prompt longer than ``max_model_len``."""
    if truncate_prompt_tokens is None:
        if len(ids) > max_model_len:
            raise RerankRequestError(
                f"This model's maximum context length is {max_model_len} tokens. However, a document's "
                f"prompt has {len(ids)} tokens. Set truncate_prompt_tokens or shorten the document."
            )
        return ids
    keep = max_model_len if truncate_prompt_tokens == -1 else truncate_prompt_tokens
    if keep < 1 or keep > max_model_len:
        raise RerankRequestError(
            f"truncate_prompt_tokens must be -1 or between 1 and max_model_len {max_model_len}, "
            f"got {truncate_prompt_tokens}"
        )
    return ids[-keep:] if len(ids) > keep else ids


def document_text(document: Any) -> str:
    if isinstance(document, str):
        return document
    if isinstance(document, dict) and isinstance(document.get("text"), str):
        return document["text"]
    raise RerankRequestError(f"documents must be strings or {{'text': ...}} objects, got {type(document).__name__}")


class RerankRenderer:
    """Token ids of the reranker prompts, rendered as vLLM renders a cross-encoder chat template."""

    def __init__(self, tokenizer: Any, chat_template: str) -> None:
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.yes = self._token_id(YES_TOKEN)
        self.no = self._token_id(NO_TOKEN)

    @classmethod
    def load(cls, tokenizer: str, chat_template: Path) -> "RerankRenderer":
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(tokenizer), Path(chat_template).read_text())

    def _token_id(self, token: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if not isinstance(token_id, int) or token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"The reranker tokenizer has no single token {token!r}")
        return token_id

    def render(self, query: str, documents: list[str], template_kwargs: dict[str, Any]) -> list[list[int]]:
        conversations = [
            [{"role": "query", "content": query}, {"role": "document", "content": document}] for document in documents
        ]
        texts = self.tokenizer.apply_chat_template(
            conversations, chat_template=self.chat_template, tokenize=False, **template_kwargs
        )
        return [list(ids) for ids in self.tokenizer(texts, add_special_tokens=False)["input_ids"]]


class RerankerProxy:
    def __init__(
        self,
        config: CortexRerankerProxyConfig,
        renderer: RerankRenderer | None = None,
        sampler: Sampler | None = None,
        logger: Any = None,
    ) -> None:
        self.config = config
        self.reranker = config.reranker
        if logger is None:
            from prime_rl.utils.logger import setup_logger

            logger = setup_logger(config.log_level)
        self.logger = logger
        self.renderer = renderer or RerankRenderer.load(self.reranker.tokenizer, self.reranker.chat_template)
        self.sampler = sampler
        self.activity = CortexActivity()
        self.slots = asyncio.Semaphore(self.reranker.max_concurrency)
        self.created_job_id: str | None = None

    @property
    def score_params(self) -> dict[str, Any]:
        # The engine's default logprobs_mode (raw_logprobs) reports these before any sampling parameter.
        return {"max_tokens": 1, "temperature": 1.0, "logprob_token_ids": [self.renderer.yes, self.renderer.no]}

    async def _generate(self, prompts: list[list[int]]) -> list[dict]:
        params = self.score_params
        results = await self.sampler.generate(
            prompts, sampling_params=[dict(params) for _ in prompts], routing_key=[None] * len(prompts)
        )
        if len(results) != len(prompts):
            raise RuntimeError(f"Cortex generate returned {len(results)} results for {len(prompts)} prompts")
        return results

    async def score_ids(self, prompts: list[list[int]]) -> list[float]:
        """The score of every rendered prompt, from one Cortex generate request (or several of at most
        ``max_prompts_per_request`` prompts)."""
        size = self.reranker.max_prompts_per_request or len(prompts)
        async with self.slots, self.activity.request():
            parts = await asyncio.gather(
                *(self._generate(prompts[start : start + size]) for start in range(0, len(prompts), size))
            )
        return [next_token_score(result, self.renderer.yes, self.renderer.no) for part in parts for result in part]

    def prompts(self, body: dict[str, Any]) -> tuple[list[str], list[list[int]]]:
        query = body.get("query")
        if not isinstance(query, str):
            raise RerankRequestError("query must be a string")
        documents = body.get("documents")
        if not isinstance(documents, list):
            raise RerankRequestError("documents must be a list")
        texts = [document_text(document) for document in documents]
        template_kwargs = dict(body.get("chat_template_kwargs") or {})
        if body.get("instruction") is not None:
            template_kwargs["instruction"] = body["instruction"]
        truncate_prompt_tokens = body.get("truncate_prompt_tokens")
        rendered = self.renderer.render(query, texts, template_kwargs) if texts else []
        return texts, [truncate(ids, truncate_prompt_tokens, self.reranker.max_model_len) for ids in rendered]

    async def handle_rerank(self, request: web.Request) -> web.Response:
        started = time.monotonic()
        try:
            body = await request.json(loads=orjson.loads)
        except ValueError as error:
            raise web.HTTPBadRequest(text=f"Invalid JSON body: {error}") from error
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="The body must be a JSON object")
        if body.get("model") not in (None, self.reranker.name):
            raise web.HTTPNotFound(text=f"The model `{body.get('model')}` does not exist.")
        try:
            texts, prompts = await asyncio.to_thread(self.prompts, body)
        except RerankRequestError as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        top_n = body.get("top_n") or 0
        if not isinstance(top_n, int) or top_n < 0:
            raise web.HTTPBadRequest(text=f"top_n must be a non-negative integer, got {top_n!r}")
        rendered = time.monotonic()
        scores: list[float] = []
        if prompts:
            try:
                scores = await self.score_ids(prompts)
            except Exception as error:
                self.logger.warning(f"Rerank of {len(prompts)} documents failed on Cortex: {error!r}")
                raise web.HTTPServiceUnavailable(text=f"Cortex reranker failed: {error}") from error
        # Stable, as vLLM's sort: equal scores keep the documents' order.
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        if 0 < top_n < len(order):
            order = order[:top_n]
        response = {
            "id": f"rerank-{uuid.uuid4().hex}",
            "model": self.reranker.name,
            "usage": {"total_tokens": sum(len(ids) for ids in prompts)},
            "results": [
                {"index": index, "document": {"text": texts[index]}, "relevance_score": scores[index]}
                for index in order
            ],
        }
        self.logger.debug(
            f"Reranked {len(prompts)} documents ({response['usage']['total_tokens']} tokens) "
            f"in {time.monotonic() - started:.3f}s (render {rendered - started:.3f}s)"
        )
        return web.Response(body=orjson.dumps(response), content_type="application/json")

    async def handle_models(self, request: web.Request) -> web.Response:
        model = {
            "id": self.reranker.name,
            "object": "model",
            "owned_by": "cortex",
            "root": self.reranker.model or self.reranker.name,
            "max_model_len": self.reranker.max_model_len,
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
                web.post("/rerank", self.handle_rerank),
                web.post("/v1/rerank", self.handle_rerank),
            ]
        )
        return app

    async def ping(self) -> None:
        await self.score_ids([[0, 0]])

    async def _attach(self) -> None:
        from arctic_platform.client import AsyncArcticRLClient

        from .jobs import CortexJobs
        from .serving import arctic_client_config

        cortex, job_id = self.config.cortex, self.reranker.job_id
        if job_id is None:
            jobs = CortexJobs(cortex.connection, cortex.request_timeout)
            try:
                job_id = self.created_job_id = await asyncio.to_thread(
                    jobs.create, reranker_job_body(cortex, self.reranker)
                )
                self.logger.info(f"Created Cortex job {job_id} (reranker {self.reranker.name})")
                await asyncio.to_thread(jobs.wait_running, job_id, cortex.job_ready_timeout)
            finally:
                jobs.close()
        client_config = arctic_client_config(
            cortex,
            job_id=job_id,
            model_name=self.reranker.model or self.reranker.name,
            max_seq_len=self.reranker.window,
            sampling_gpus=self.reranker.num_gpus,
        )
        self.logger.info(f"Attaching reranker {self.reranker.name} to Cortex sub-job {client_config.sampling_job_id}")
        self.sampler = await asyncio.to_thread(AsyncArcticRLClient, client_config)
        if self.reranker.poll_interval is not None:
            self.sampler.transport.poll_interval = self.reranker.poll_interval

    async def _cancel_created_job(self) -> None:
        if self.created_job_id is None or self.config.cortex.keep_job:
            return
        from .jobs import CortexJobs

        jobs = CortexJobs(self.config.cortex.connection, self.config.cortex.request_timeout)
        try:
            self.logger.info(f"Cancelling Cortex job {self.created_job_id}")
            await asyncio.to_thread(jobs.cancel, self.created_job_id)
        finally:
            jobs.close()

    async def run(self) -> None:
        try:
            if self.sampler is None:
                await self._attach()
            # Check the scoring path end to end before reporting healthy.
            await self.ping()
            runner = web.AppRunner(self.app(), access_log=None)
            await runner.setup()
            await web.TCPSite(runner, self.reranker.host, self.reranker.port).start()
            self.logger.info(f"Serving reranker {self.reranker.name} from Cortex at {self.reranker.base_url}")
            try:
                keepalive = self.config.cortex.keepalive
                if keepalive is None:
                    await asyncio.Event().wait()
                await self.activity.keepalive(keepalive, self.ping, self.logger)
            finally:
                await runner.cleanup()
        finally:
            transport = getattr(self.sampler, "transport", None)
            if transport is not None:
                # Close the HTTP session only: the client's shutdown() would cancel an attached job.
                await asyncio.to_thread(transport.close)
            await self._cancel_created_job()


async def serve(proxy: RerankerProxy) -> None:
    """Run the proxy until SIGINT or SIGTERM, then cancel the job it created."""
    # Installed here rather than left to Python: a process started in the background of a
    # non-interactive shell inherits SIGINT ignored, and SIGTERM would kill it without the cancel.
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, task.cancel)
    await proxy.run()


def main() -> None:
    from prime_rl.utils.config import cli
    from prime_rl.utils.process import set_proc_title

    config = cli(CortexRerankerProxyConfig)
    set_proc_title("Reranker")
    try:
        asyncio.run(serve(RerankerProxy(config)))
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    main()
