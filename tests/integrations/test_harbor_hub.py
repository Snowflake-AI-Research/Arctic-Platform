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
"""HARBOR_ENV=hub against a fake Harbor Hub that relays agent calls over a real WebSocket."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
from aiohttp import web

from arctic_platform.integrations.harbor.hub import HarborHubGenerator
from arctic_platform.integrations.harbor.hub import HubError
from arctic_platform.integrations.harbor.hub import HubGroup
from arctic_platform.integrations.harbor.hub import HubRunner
from arctic_platform.integrations.harbor.hub import HubSettings
from arctic_platform.integrations.harbor.hub import _Slots
from arctic_platform.integrations.harbor.hub import dataset_tasks
from arctic_platform.integrations.harbor.hub import job_config
from arctic_platform.integrations.harbor.hub import preflight
from arctic_platform.integrations.harbor.hub import relative_target
from arctic_platform.integrations.harbor.hub import trial_reward
from arctic_platform.integrations.harness.proxy import ChatCompletionsProxy

TOOL_CALL = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'


class _Tokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False, **kwargs):
        text = "".join(f"<{m['role']}>{m.get('content') or ''}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class FakeHub:
    """Each rollout plays the next behavior from ``behaviors``:

    ``tool`` calls the model and is graded 1 if the reply was a tool call, else 0; ``plain`` calls the
    model with no tools offered and is graded 0; ``compact`` is ``tool`` with a second call that starts
    over from a summary, as agents do when their context fills; ``nocall`` ends before any model call;
    ``noreward`` calls the model and ends ungraded; ``hang`` never ends.
    """

    def __init__(self, behaviors: list[str], secrets: list[dict] | None = None, refusal: str | None = None) -> None:
        self.behaviors = list(behaviors)
        self.secrets = secrets or []
        self.refusal = refusal
        self.submits = 0
        self.jobs: dict[str, dict] = {}
        self.rollouts: dict[str, dict] = {}
        self.cancelled: list[str] = []
        self.replies: list[str] = []
        self.manifest_versions: list[str] = []
        self._socket: web.WebSocketResponse | None = None
        self._waiters: dict[str, asyncio.Queue] = {}
        app = web.Application()
        app.router.add_get("/v1/organizations/by-name/{name}", self._org)
        app.router.add_post("/v1/sessions", self._session)
        app.router.add_get("/relay/s/abc/connect", self._connect)
        app.router.add_post("/v1/jobs/submit", self._submit)
        app.router.add_get("/v1/jobs/{job_id}", self._job)
        app.router.add_post("/v1/jobs/{job_id}/cancel", self._cancel)
        app.router.add_get("/v1/rollouts", self._list)
        app.router.add_post("/v1/secrets/preflight", self._preflight)
        app.router.add_get("/v1/packages/{org}/{name}/versions/{version}/manifest", self._manifest)
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()

        async def serve() -> None:
            self._runner = web.AppRunner(app)
            await self._runner.setup()
            await web.TCPSite(self._runner, "127.0.0.1", 0).start()
            self.url = f"http://127.0.0.1:{self._runner.addresses[0][1]}"
            ready.set()

        threading.Thread(
            target=lambda: (self.loop.run_until_complete(serve()), self.loop.run_forever()), daemon=True
        ).start()
        ready.wait(10)

    def stop(self) -> None:
        asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)

    @staticmethod
    def _check(request: web.Request) -> None:
        assert request.headers["Authorization"] == "Bearer sk-harbor-test"
        assert request.headers["Harbor-API-Version"]
        if request.method == "POST":
            assert request.headers["Idempotency-Key"]

    async def _org(self, request: web.Request) -> web.Response:
        self._check(request)
        if request.match_info["name"] == "missing":
            return web.json_response(dict(detail="Organization not found"), status=404)
        member = request.match_info["name"] == "labs"
        return web.json_response(dict(id="org-1", viewer_role="member" if member else None))

    async def _session(self, request: web.Request) -> web.Response:
        self._check(request)
        return web.json_response(dict(session_id=request.query["session_id"], relay_url=f"{self.url}/relay/s/abc"))

    async def _connect(self, request: web.Request) -> web.WebSocketResponse:
        assert request.headers["X-Harbor-Connector-Id"] and request.query["session_id"]
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        self._socket = socket
        async for message in socket:
            frame = json.loads(message.data)
            await self._waiters[frame["request_id"]].put(frame)
        return socket

    async def _submit(self, request: web.Request) -> web.Response:
        self._check(request)
        body = await request.json()
        assert body["relay_inference"] is True and body["session_id"]
        self.submits += 1
        if self.refusal and not body.get("dry_run"):
            return web.json_response(dict(status=409, detail=self.refusal), status=409)
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = body
        if not body.get("dry_run"):
            for index in range(body["config"]["n_attempts"]):
                rollout_id = f"{job_id[:8]}{index}"
                self.rollouts[rollout_id] = dict(id=rollout_id, job_id=job_id, state="running", rewards=None)
                asyncio.ensure_future(self._play(rollout_id, self.behaviors.pop(0), body["config"]))
        return web.json_response(dict(job_id=job_id))

    async def _play(self, rollout_id: str, behavior: str, config: dict) -> None:
        row = self.rollouts[rollout_id]
        if behavior == "hang":
            return
        if behavior == "nocall":
            row.update(state="finished", error_type="AgentSetupTimeoutError")
            return
        body = await self._call(rollout_id, config, behavior, "hi")
        if behavior == "compact":
            body = await self._call(rollout_id, config, behavior, "Earlier turns were compacted into this summary.")
        if behavior == "noreward":
            row.update(state="finished", error_type="VerifierTimeoutError")
        else:
            row.update(state="finished", rewards=dict(reward=1.0 if '"tool_calls"' in body else 0.0))

    async def _call(self, rollout_id: str, config: dict, behavior: str, content: str) -> str:
        payload = dict(
            model=config["agents"][0]["model_name"], stream=True, messages=[dict(role="user", content=content)]
        )
        if behavior != "plain":
            payload["tools"] = [dict(type="function", function=dict(name="bash", parameters={}))]
        request_id = str(uuid.uuid4())
        self._waiters[request_id] = queue = asyncio.Queue()
        await self._socket.send_str(
            json.dumps(
                dict(
                    type="request",
                    request_id=request_id,
                    rollout_id=rollout_id,
                    method="POST",
                    target="/v1/chat/completions",
                    headers=[["content-type", "application/json"], ["authorization", "Bearer rollout-token"]],
                    body_b64=base64.b64encode(json.dumps(payload).encode()).decode(),
                )
            )
        )
        start = await queue.get()
        assert start["type"] == "response_start" and start["status"] == 200, start
        body = b""
        while (frame := await queue.get())["type"] == "response_chunk":
            body += base64.b64decode(frame["body_b64"])
        assert frame["type"] == "response_end", frame
        self.replies.append(body.decode())
        return body.decode()

    async def _job(self, request: web.Request) -> web.Response:
        self._check(request)
        job_id = request.match_info["job_id"]
        rows = [r for r in self.rollouts.values() if r["job_id"] == job_id]
        state = "cancelled" if job_id in self.cancelled else "running"
        if state == "running" and all(r["state"] == "finished" for r in rows):
            state = "finished"
        return web.json_response(dict(job=dict(id=job_id, state=state)))

    async def _cancel(self, request: web.Request) -> web.Response:
        self._check(request)
        self.cancelled.append(request.match_info["job_id"])
        return web.json_response({})

    async def _list(self, request: web.Request) -> web.Response:
        self._check(request)
        items = [dict(r) for r in self.rollouts.values() if r["job_id"] == request.query["job_ids"]]
        return web.json_response(dict(items=items, next_cursor=None))

    async def _preflight(self, request: web.Request) -> web.Response:
        self._check(request)
        return web.json_response(dict(task_requirements=self.secrets))

    async def _manifest(self, request: web.Request) -> web.Response:
        self._check(request)
        if request.match_info["name"].startswith("archives"):
            names = ["ifeval_1.tar.gz"] + ["fix-git"] * (request.match_info["name"] == "archives-and-tasks")
            tasks = [dict(organization_name="nemotron", task_name=n, content_hash="c") for n in names]
            return web.json_response(dict(tasks=tasks))
        if request.match_info["name"] != "terminal-bench-2":
            return web.json_response(dict(detail="not found"), status=404)
        self.manifest_versions.append(request.match_info["version"])
        tasks = [
            dict(organization_name="terminal-bench", task_name=n, content_hash=n[:3]) for n in ("fix-git", "cobol")
        ]
        return web.json_response(dict(tasks=tasks))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    monkeypatch.setitem(
        sys.modules,
        "skyrl.train.generators.utils",
        SimpleNamespace(get_rollout_metrics=lambda *args, **kwargs: {}),
    )


@pytest.fixture
def proxy():
    async def generate(prompt_ids, params, routing_key):
        return dict(token_ids=[ord(ch) for ch in TOOL_CALL], finish_reason="stop")

    server = ChatCompletionsProxy(
        generate_fn=generate,
        tokenizer=_Tokenizer(),
        model_name="Qwen/Qwen3.5-4B",
        max_model_len=4096,
        default_max_tokens=64,
    )
    server.start()
    yield server
    server.stop()


def _batch(groups: dict[str, int] | list[tuple[str, int]], step: int = 1) -> dict:
    """SkyRL's batch for ``groups`` of ``(task, samples)``. Each group is one dataset row, numbered like SkyRL's."""
    env_extras, trajectory_ids = [], []
    for row, (task, n) in enumerate(groups.items() if isinstance(groups, dict) else groups):
        for repetition in range(n):
            env_extras.append(
                dict(instance_id=task, harbor_hub_task=f"terminal-bench/{task}", harbor_hub_ref="sha256:abc")
            )
            trajectory_ids.append(SimpleNamespace(instance_id=str(row), repetition_id=repetition))
    metadata = SimpleNamespace(training_phase="train", global_step=step)
    return dict(env_extras=env_extras, trajectory_ids=trajectory_ids, batch_metadata=metadata)


def _generator(proxy, hub, tmp_path, **kwargs):
    settings = HubSettings(model_name="Qwen/Qwen3.5-4B", organization="labs", hub_url=hub.url)
    kwargs = dict(dict(poll_interval_s=0.05, rerun_delays=(0,)), **kwargs)
    generator = HarborHubGenerator(_Tokenizer(), proxy, str(tmp_path), settings, **kwargs)
    generator.start()
    return generator


def _run(generator, batch, timeout=30):
    return asyncio.run(asyncio.wait_for(generator.generate(batch), timeout))


def test_each_prompt_group_runs_as_one_job_and_trains_on_hub_rewards(proxy, tmp_path):
    hub = FakeHub(["tool", "plain", "tool", "plain", "tool", "tool"])
    generator = _generator(proxy, hub, tmp_path)
    try:
        output = _run(generator, _batch({"fix-git": 4, "cobol": 2}))
    finally:
        generator.close()
        hub.stop()
    configs = [body["config"] for body in hub.jobs.values()]
    assert sorted(c["n_attempts"] for c in configs) == [2, 4]
    assert all(c["retry"] == dict(max_retries=0) and c["tasks"][0]["ref"] == "sha256:abc" for c in configs)
    assert all(body["organization_id"] == "org-1" for body in hub.jobs.values())
    assert sorted(output["rewards"][:4]) == [0.0, 0.0, 1.0, 1.0]
    assert output["rewards"][4:] == [1.0, 1.0]
    # Every rollout's sampled tokens were recorded under its Hub rollout id and are trained on.
    assert all(sum(mask) > 0 for mask in output["loss_masks"])
    assert output["rollout_metrics"]["harbor_hub/pass_rate"] == pytest.approx(4 / 6)
    reply = next(r for r in hub.replies if '"tool_calls"' in r)
    assert json.loads(reply.split("data: ")[1])["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "bash"
    assert reply.endswith("data: [DONE]\n\n")
    written = json.loads((tmp_path / "step_1" / "train" / "cobol_1_0.json").read_text())
    assert written["hub_url"].startswith("https://hub.harborframework.com/jobs/")
    assert [m["role"] for m in written["messages"]][-1] == "assistant"


def test_a_task_twice_in_one_step_saves_both_groups(proxy, tmp_path):
    hub = FakeHub(["tool", "plain", "tool", "plain"])
    generator = _generator(proxy, hub, tmp_path)
    try:
        _run(generator, _batch([("fix-git", 2), ("fix-git", 2)]))
    finally:
        generator.close()
        hub.stop()
    assert len(hub.jobs) == 2
    assert len(list((tmp_path / "step_1" / "train").glob("fix-git_*.json"))) == 4


def test_the_runner_grades_each_group_without_skyrl(proxy):
    hub = FakeHub(["tool", "plain", "tool", "noreward"])
    settings = HubSettings(model_name="Qwen/Qwen3.5-4B", hub_url=hub.url)
    runner = HubRunner(proxy, settings, poll_interval_s=0.05, rerun_delays=(0,))
    try:
        runner.start()
        (fix_git,) = runner.submit([HubGroup("terminal-bench/fix-git", 2, "sha256:abc")], "arctic-step1").result(30)
        (cobol,) = runner.submit([HubGroup("terminal-bench/cobol", 2)], "arctic-step2").result(30)
    finally:
        runner.close()
        hub.stop()
    assert sorted(grade.reward for _, grade in fix_git) == [0.0, 1.0]
    assert all(rollout.episodes and not grade.exhausted for rollout, grade in fix_git)
    # Half of cobol's rollouts were graded, under the 75% a group needs, so both carry the mean and are masked.
    assert [(grade.reward, grade.exhausted) for _, grade in cobol] == [(1.0, True), (1.0, True)]
    assert [body["config"]["job_name"] for body in hub.jobs.values()] == ["arctic-step1-fix-git", "arctic-step2-cobol"]


def test_a_rollout_is_scored_like_harbor_scores_a_trial():
    assert trial_reward(dict(reward=0.5, accuracy=1.0)) == 0.5
    assert trial_reward(dict(score=0.25)) == 0.25
    assert trial_reward(dict(accuracy=1.0, style=0.0)) is None
    assert trial_reward({}) is None


def test_a_dataset_lists_its_tasks_pinned_to_their_content():
    hub = FakeHub([])
    try:
        assert asyncio.run(dataset_tasks("terminal-bench/terminal-bench-2", hub.url)) == [
            ("terminal-bench/fix-git", "sha256:fix"),
            ("terminal-bench/cobol", "sha256:cob"),
        ]
        asyncio.run(dataset_tasks("terminal-bench/terminal-bench-2@2.0", hub.url))
        assert hub.manifest_versions == ["latest", "2.0"]
        with pytest.raises(HubError, match="no dataset 'terminal-bench/nope'"):
            asyncio.run(dataset_tasks("terminal-bench/nope", hub.url))
        with pytest.raises(HubError, match="org/name"):
            asyncio.run(dataset_tasks("terminal-bench-2", hub.url))
    finally:
        hub.stop()


def test_tasks_hub_refuses_to_run_are_left_out():
    hub = FakeHub([])
    try:
        assert asyncio.run(dataset_tasks("org/archives-and-tasks", hub.url)) == [("nemotron/fix-git", "sha256:c")]
        with pytest.raises(HubError, match="refuses 1 of org/archives's tasks for their names, like .*tar.gz"):
            asyncio.run(dataset_tasks("org/archives", hub.url))
    finally:
        hub.stop()


def test_a_compacted_rollout_trains_as_one_row(proxy, tmp_path):
    hub = FakeHub(["tool", "compact"])
    generator = _generator(proxy, hub, tmp_path)
    try:
        output = _run(generator, _batch({"fix-git": 2}))
    finally:
        generator.close()
        hub.stop()
    assert len(output["response_ids"]) == 2
    assert output["rewards"] == [1.0, 1.0] and all(sum(mask) > 0 for mask in output["loss_masks"])
    assert "summary" in _Tokenizer().decode(output["prompt_token_ids"][1])


def test_a_rollout_that_never_called_the_model_is_rerun(proxy, tmp_path):
    hub = FakeHub(["tool", "nocall", "tool", "tool", "tool"])
    generator = _generator(proxy, hub, tmp_path)
    try:
        output = _run(generator, _batch({"fix-git": 4}))
    finally:
        generator.close()
        hub.stop()
    assert [body["config"]["n_attempts"] for body in hub.jobs.values()] == [4, 1]
    assert output["rewards"] == [1.0] * 4 and all(sum(mask) > 0 for mask in output["loss_masks"])


def test_an_ungraded_rollout_is_masked_with_the_group_mean(proxy, tmp_path):
    hub = FakeHub(["tool", "tool", "plain", "noreward"])
    generator = _generator(proxy, hub, tmp_path)
    try:
        output = _run(generator, _batch({"fix-git": 4}))
    finally:
        generator.close()
        hub.stop()
    masked = [i for i, mask in enumerate(output["loss_masks"]) if sum(mask) == 0]
    assert len(masked) == 1
    assert output["rewards"][masked[0]] == pytest.approx(2 / 3)
    (error,) = (tmp_path / "step_1" / "train").glob("*.error")
    assert "VerifierTimeoutError" in error.read_text()


def test_a_group_with_too_few_graded_rollouts_is_not_trained(proxy, tmp_path):
    hub = FakeHub(["tool", "plain", "noreward", "noreward", "tool", "tool"])
    generator = _generator(proxy, hub, tmp_path)
    try:
        output = _run(generator, _batch({"fix-git": 4, "cobol": 2}))
    finally:
        generator.close()
        hub.stop()
    assert all(sum(mask) == 0 for mask in output["loss_masks"][:4])
    assert all(sum(mask) > 0 for mask in output["loss_masks"][4:])
    saved = [json.loads(path.read_text()) for path in (tmp_path / "step_1" / "train").glob("*fix-git*.json")]
    assert sorted(payload["total_reward"] for payload in saved) == [0.0, 1.0]


def test_a_step_hub_graded_nothing_in_stops_the_run(proxy, tmp_path):
    hub = FakeHub(["nocall"] * 4)
    generator = _generator(proxy, hub, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="AgentSetupTimeoutError"):
            _run(generator, _batch({"fix-git": 2}))
    finally:
        generator.close()
        hub.stop()


def test_a_job_hub_refuses_fails_the_step_without_reruns(proxy, tmp_path):
    hub = FakeHub([], refusal="add credits before launching another job")
    generator = _generator(proxy, hub, tmp_path, rerun_delays=(60,))
    try:
        with pytest.raises(RuntimeError, match="HTTP 409.*add credits"):
            _run(generator, _batch({"fix-git": 4, "cobol": 4}), timeout=10)
    finally:
        generator.close()
        hub.stop()
    assert hub.submits == 2


def test_an_agent_that_hangs_up_cancels_its_generation():
    started, cancelled = threading.Event(), threading.Event()

    async def generate(prompt_ids, params, routing_key):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    server = ChatCompletionsProxy(
        generate_fn=generate, tokenizer=_Tokenizer(), model_name="m", max_model_len=4096, default_max_tokens=64
    )
    server.start()
    try:
        key = server.issue("r1")

        async def hang_up():
            import aiohttp

            async with aiohttp.ClientSession() as session:
                request = session.post(
                    f"{server.url_for('r1')}/chat/completions",
                    json=dict(messages=[dict(role="user", content="hi")], stream=True),
                    headers=dict(Authorization=f"Bearer {key}"),
                )
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(request, timeout=0.5)

        asyncio.run(hang_up())
        assert started.wait(5) and cancelled.wait(5)
        assert server.episodes("r1") == []
    finally:
        server.stop()


def test_the_proxy_fills_in_template_arguments_the_agent_left_out():
    seen = []

    class Recording(_Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            seen.append({k: v for k, v in kwargs.items() if k == "enable_thinking"})
            return super().apply_chat_template(messages, **kwargs)

    async def generate(prompt_ids, params, routing_key):
        return dict(token_ids=[ord("x")], finish_reason="stop")

    server = ChatCompletionsProxy(
        generate_fn=generate,
        tokenizer=Recording(),
        model_name="m",
        max_model_len=4096,
        default_max_tokens=64,
        template_kwargs=dict(enable_thinking=False),
    )
    server.start()
    try:
        key = server.issue("r1")

        async def ask(body):
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{server.url_for('r1')}/chat/completions", json=body, headers=dict(Authorization=f"Bearer {key}")
                ) as response:
                    assert response.status == 200

        hi = [dict(role="user", content="hi")]
        asyncio.run(ask(dict(messages=hi)))
        assert seen and all(s == dict(enable_thinking=False) for s in seen)
        seen.clear()
        asyncio.run(ask(dict(messages=hi, chat_template_kwargs=dict(enable_thinking=True))))
        assert seen and all(s == dict(enable_thinking=True) for s in seen)
    finally:
        server.stop()


def test_close_cancels_unfinished_jobs(proxy, tmp_path):
    hub = FakeHub(["hang", "hang"])
    generator = _generator(proxy, hub, tmp_path)

    async def start_step():
        task = asyncio.ensure_future(generator.generate(_batch({"fix-git": 2})))
        while not hub.jobs:
            await asyncio.sleep(0.05)
        return task

    loop = asyncio.new_event_loop()
    task = loop.run_until_complete(start_step())
    deadline = time.monotonic() + 5
    while not generator._active_jobs:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    generator.close()
    task.cancel()
    loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
    loop.close()
    hub.stop()
    assert hub.cancelled == list(hub.jobs)


def test_preflight_names_missing_secrets_and_the_command_to_add_them():
    hub = FakeHub([], secrets=[dict(env_var="OPENAI_API_KEY", configured=False, sample_tasks=["terminal-bench/x"])])
    settings = HubSettings(model_name="m", organization="labs", hub_url=hub.url)
    try:
        with pytest.raises(HubError, match=r"OPENAI_API_KEY \(needed by terminal-bench/x\).*--org labs"):
            asyncio.run(preflight(settings, [("terminal-bench/x", None)], 4))
        hub.secrets = []
        assert "2 tasks" in asyncio.run(preflight(settings, [("a/x", None), ("a/y", None)], 4))
        assert [body["dry_run"] for body in hub.jobs.values()] == [True, True]
        with pytest.raises(HubError, match="not a member"):
            asyncio.run(
                preflight(HubSettings(model_name="m", organization="other", hub_url=hub.url), [("a/x", None)], 1)
            )
        with pytest.raises(HubError, match="no organization 'missing'"):
            asyncio.run(
                preflight(HubSettings(model_name="m", organization="missing", hub_url=hub.url), [("a/x", None)], 1)
            )
    finally:
        hub.stop()


def test_a_missing_key_says_where_to_get_one(monkeypatch, proxy, tmp_path):
    monkeypatch.delenv("HARBOR_API_KEY")
    with pytest.raises(HubError, match="HARBOR_API_KEY"):
        asyncio.run(preflight(HubSettings(model_name="m"), [("a/x", None)], 1))


def test_import_path_agents_are_refused():
    with pytest.raises(HubError, match="registered agents"):
        HubSettings(model_name="m", agent="my_pkg.agent:Agent")


def test_job_config_matches_the_hub_wire_format():
    assert job_config(HubSettings(model_name="Qwen/Qwen3.5-4B"), "terminal-bench/fix-git", 4) == dict(
        tasks=[dict(name="terminal-bench/fix-git")],
        agents=[
            dict(
                name="pi",
                model_name="Qwen/Qwen3.5-4B",
                model_api_format="openai_chat_completions",
                skip_model_parsing=True,
                kwargs=dict(max_turns=10),
            )
        ],
        n_attempts=4,
        n_concurrent_trials=4,
        retry=dict(max_retries=0),
    )


@pytest.mark.parametrize(
    "agent, kwargs",
    [
        ("claude-code", dict(max_turns=4)),
        ("openhands", dict(max_iterations=4)),
        ("codex", {}),
        ("mini-swe-agent", dict(config=dict(model=dict(context_window=32768)))),
    ],
)
def test_an_agent_is_sent_only_the_options_it_has(agent, kwargs):
    settings = HubSettings(model_name="m", agent=agent, max_turns=4, context_window=32768)
    (sent,) = job_config(settings, "org/task", 1)["agents"]
    assert sent["kwargs"] == kwargs


def test_jobs_wait_for_room_under_the_rollout_cap():
    slots, running, seen = _Slots(8), [0], []

    async def job(n):
        async with slots.hold(n):
            running[0] += n
            seen.append((n, running[0]))
            await asyncio.sleep(0.01)
            running[0] -= n

    async def main():
        await asyncio.gather(*(job(4) for _ in range(6)), job(12))

    asyncio.run(main())
    assert max(r for n, r in seen if n == 4) == 8
    assert [r for n, r in seen if n == 12] == [12]  # too big for the cap, so it ran alone


def test_job_config_scales_the_agent_timeout_only_when_asked():
    settings = HubSettings(model_name="m", agent_timeout_multiplier=4.0)
    assert job_config(settings, "a/x", 1)["agent_timeout_multiplier"] == 4.0
    assert "agent_timeout_multiplier" not in job_config(HubSettings(model_name="m"), "a/x", 1)


@pytest.mark.parametrize("target", ["https://evil/v1", "//evil/v1", "/v1/../admin", "v1/chat"])
def test_relay_targets_cannot_leave_the_rollout_url(target):
    with pytest.raises(ValueError):
        relative_target(target)


def test_rows_without_a_hub_task_are_refused(proxy, tmp_path):
    hub = FakeHub([])
    generator = _generator(proxy, hub, tmp_path)
    batch = _batch({"fix-git": 1})
    del batch["env_extras"][0]["harbor_hub_task"]
    try:
        with pytest.raises(HubError, match="harbor_hub_task"):
            _run(generator, batch)
    finally:
        generator.close()
        hub.stop()
