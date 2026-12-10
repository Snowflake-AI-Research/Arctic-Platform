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
"""A client that asks for prompt-prefix sharing refuses a Cortex job that does not report it."""

from __future__ import annotations

import pytest

from arctic_platform.client import ArcticClient
from arctic_platform.client import ArcticClientConfig
from arctic_platform.client.config import CortexConfig
from arctic_platform.client.transports.cortex import CortexTransport
from arctic_platform.client.transports.cortex import check_zorro_advertised

JOB = "job-1"
TRAINING = f"{JOB}:training:0"


def _report(zorro=True) -> dict:
    training_config = {"n_gpus": 1} if zorro is None else {"n_gpus": 1, "zorro": zorro}
    return {"config_status": "resolved", "effective_config": {"training_config": training_config}}


def _job(report=None, *, on_sub_job=True) -> dict:
    sub = {"job_type": "JOB_TYPE_TRAINING", "sub_job_id": TRAINING}
    job = {"status": "JOB_STATE_RUNNING", "sub_jobs": [sub]}
    if report is not None:
        (sub if on_sub_job else job)["config_report"] = report
    return job


@pytest.mark.parametrize("on_sub_job", [True, False])
def test_a_job_reporting_zorro_true_is_accepted(on_sub_job):
    check_zorro_advertised(_job(_report(True), on_sub_job=on_sub_job))


@pytest.mark.parametrize(
    ("job", "match"),
    [
        (_job(), "reports no config"),
        (_job({"config_status": "unavailable"}), "reports zorro=None"),
        (_job(_report(None)), "reports zorro=None"),
        (_job(_report(False)), "reports zorro=False"),
        (_job(_report("true")), "reports zorro='true'"),
        (_job(_report(1)), "reports zorro=1"),
    ],
)
def test_anything_but_an_explicit_true_is_refused(job, match):
    with pytest.raises(RuntimeError, match=match):
        check_zorro_advertised(job)


def _echoed(zorro) -> dict:
    job = _job()
    job["sub_jobs"][0]["training_config"] = {"n_gpus": 1, "zorro": zorro}
    return job


def test_a_server_with_no_report_is_accepted_when_it_echoes_zorro_true():
    check_zorro_advertised(_echoed(True))


@pytest.mark.parametrize("zorro", [False, "true", None])
def test_an_echoed_zorro_other_than_true_is_refused(zorro):
    with pytest.raises(RuntimeError, match="reports zorro="):
        check_zorro_advertised(_echoed(zorro))


def test_an_echoed_training_config_without_zorro_is_refused():
    job = _job()
    job["sub_jobs"][0]["training_config"] = {"n_gpus": 1}
    with pytest.raises(RuntimeError, match="reports no config"):
        check_zorro_advertised(job)


def test_another_sub_jobs_report_does_not_count():
    job = _job()
    job["sub_jobs"].append(
        {"job_type": "JOB_TYPE_SAMPLING", "sub_job_id": f"{JOB}:sampling:0", "config_report": _report(True)}
    )
    with pytest.raises(RuntimeError, match="reports no config"):
        check_zorro_advertised(job)


def test_the_training_sub_jobs_report_wins_over_the_jobs():
    refused = _job(_report(False))
    refused["config_report"] = _report(True)
    with pytest.raises(RuntimeError, match="reports zorro=False"):
        check_zorro_advertised(refused)
    accepted = _job(_report(True))
    accepted["config_report"] = _report(False)
    check_zorro_advertised(accepted)


def _worker_config(**fields) -> ArcticClientConfig:
    backend = CortexConfig(base_url="http://localhost:1")
    return ArcticClientConfig(
        model_name="m", backend=backend, training_gpus=1, training={"ds_worker_config": fields} if fields else {}
    )


def test_prefix_sharing_is_sent_as_the_trainings_zorro_flag():
    [sub] = _worker_config(prefix_sharing=True).to_cortex()
    assert sub["training_config"]["zorro"] is True


@pytest.mark.parametrize("fields", [{}, {"prefix_sharing": False}])
def test_a_job_without_prefix_sharing_sends_no_zorro_field(fields):
    [sub] = _worker_config(**fields).to_cortex()
    assert "zorro" not in sub["training_config"]


@pytest.mark.parametrize("value", ["true", 1, None])
def test_prefix_sharing_must_be_a_bool(value):
    with pytest.raises(ValueError, match="prefix_sharing must be a bool"):
        _worker_config(prefix_sharing=value).to_cortex()


class _Server:
    def __init__(self, job: dict, *earlier: dict) -> None:
        """Answers each GET with the next of ``earlier``, then with ``job`` for good."""
        self.job = job
        self.earlier = list(earlier)
        self.sent: list[tuple[str, str]] = []

    async def __call__(self, method: str, url: str, **kwargs):
        self.sent.append((method, url.rsplit("/", 1)[-1]))
        if url.endswith(":cancel"):
            return {}
        if method == "POST":
            return {"job_id": JOB}
        return self.earlier.pop(0) if self.earlier else self.job

    @property
    def cancels(self) -> int:
        return sum(path.endswith(":cancel") for _, path in self.sent)


def _serve(monkeypatch, job: dict, *earlier: dict) -> _Server:
    server = _Server(job, *earlier)
    monkeypatch.setattr(CortexTransport, "_send", lambda self, *a, **k: server(*a, **k))
    return server


def test_the_transport_refuses_a_server_that_does_not_report_zorro(monkeypatch):
    server = _serve(monkeypatch, _job(_report(None)))
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.start(_worker_config(prefix_sharing=True))
    with pytest.raises(RuntimeError, match="needs a server that supports training_config.zorro"):
        transport.wait_until_ready()
    assert transport.jobs.training is None
    assert server.cancels == 0  # the caller's wait_or_cleanup cancels, not the transport


def test_the_client_cancels_the_job_it_created_when_the_server_does_not_report_zorro(monkeypatch):
    server = _serve(monkeypatch, _job(_report(False)))
    with pytest.raises(RuntimeError, match="reports zorro=False"):
        ArcticClient(_worker_config(prefix_sharing=True))
    assert server.cancels == 1


def test_the_transport_accepts_a_server_that_reports_zorro(monkeypatch):
    _serve(monkeypatch, _job(_report(True)))
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.start(_worker_config(prefix_sharing=True))
    assert transport.wait_until_ready().training == TRAINING


def test_the_report_checked_is_the_one_the_poll_that_saw_the_job_running_read(monkeypatch):
    # A job that dies after it ran is reported as dead by the next call, not as a server without the field.
    dead = {"status": "JOB_STATE_FAILED", "sub_jobs": []}
    _serve(monkeypatch, dead, _job(_report(True)))
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.start(_worker_config(prefix_sharing=True))
    transport.wait_until_ready()


def test_prefix_sharing_and_zorro_train_enable_are_refused_together():
    with pytest.raises(ValueError, match="replaces zorro_train_enable"):
        _worker_config(prefix_sharing=True, zorro_train_enable=True).to_cortex()


def test_a_job_that_did_not_ask_for_zorro_is_not_checked(monkeypatch):
    server = _serve(monkeypatch, _job())
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.start(_worker_config())
    assert transport.wait_until_ready().training == TRAINING
    assert [path for method, path in server.sent if method == "GET"] == [
        JOB,
        JOB,
    ]  # _wait_running and _capture_sub_jobs


def test_the_report_is_read_once_the_job_runs_not_while_it_is_pending(monkeypatch):
    pending = {"status": "JOB_STATE_PENDING", "sub_jobs": [{"job_type": "JOB_TYPE_TRAINING", "sub_job_id": TRAINING}]}
    _serve(monkeypatch, _job(_report(True)), pending, pending)
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.poll_interval = 0
    transport.start(_worker_config(prefix_sharing=True))
    assert transport.wait_until_ready().training == TRAINING


def test_a_reattached_job_is_checked_like_a_created_one(monkeypatch):
    server = _serve(monkeypatch, _job(_report(False)))
    config = _worker_config(prefix_sharing=True)
    config.training_job_id = TRAINING
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.start(config)
    assert ("POST", "jobs") not in server.sent and not any(method == "POST" for method, _ in server.sent)
    with pytest.raises(RuntimeError, match="reports zorro=False"):
        transport.wait_until_ready()


def test_a_zorro_request_is_found_in_the_payload_however_the_config_spelled_it(monkeypatch):
    plain = _worker_config()
    spelled = [{**sub, "training_config": {**sub["training_config"], "zorro": True}} for sub in plain.to_cortex()]
    monkeypatch.setattr(ArcticClientConfig, "to_cortex", lambda self: spelled)
    _serve(monkeypatch, _job(_report(False)))
    transport = CortexTransport(CortexConfig(base_url="http://localhost:1"))
    transport.start(plain)
    with pytest.raises(RuntimeError, match="reports zorro=False"):
        transport.wait_until_ready()


def test_the_refusal_names_the_config_status():
    with pytest.raises(RuntimeError, match=r"config_status='unavailable'"):
        check_zorro_advertised(_job({"config_status": "unavailable"}))


def test_an_unavailable_report_is_told_apart_from_a_server_that_lacks_the_field():
    with pytest.raises(RuntimeError, match="could not build the job's config report"):
        check_zorro_advertised(_job({"config_status": "unavailable"}))
    with pytest.raises(RuntimeError, match="may predate training_config.zorro"):
        check_zorro_advertised(_job(_report(zorro=False)))


def _skyrl_batch(prompt_rows):
    import torch

    prompts = torch.tensor(prompt_rows)
    rows, width = prompts.shape[0], prompts.shape[1] + 3
    input_ids = torch.cat([prompts, torch.ones(rows, 3, dtype=torch.long)], dim=1)
    loss_mask = torch.cat([torch.zeros_like(prompts), torch.ones(rows, 3, dtype=torch.long)], dim=1)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones(rows, width, dtype=torch.long),
        "loss_mask": loss_mask,
        "advantages": torch.ones(rows, width),
        "prompts": prompts,
    }


def test_a_prefix_sharing_request_names_its_prompt_groups_from_identical_prompt_rows():
    from arctic_platform.integrations._cortex_shared import to_cortex_fwd_bwd_payload

    batch = _skyrl_batch([[5, 6], [5, 6], [7, 8], [7, 8], [5, 6]])
    plain = to_cortex_fwd_bwd_payload(dict(batch))
    shared = to_cortex_fwd_bwd_payload(dict(batch), share_prompt_prefixes=True)
    assert "prompt_group_ids" not in plain["context"]
    assert shared["context"]["prompt_group_ids"].tolist() == [0, 0, 1, 1, 0]


def test_a_prefix_sharing_request_keeps_the_groups_the_caller_sent():
    import torch

    from arctic_platform.integrations._cortex_shared import to_cortex_fwd_bwd_payload

    batch = {**_skyrl_batch([[5, 6], [5, 6]]), "prompt_group_ids": torch.tensor([3, 4])}
    out = to_cortex_fwd_bwd_payload(batch, share_prompt_prefixes=True)
    assert out["context"]["prompt_group_ids"].tolist() == [3, 4]


def test_a_prefix_sharing_request_that_names_no_groups_is_refused_before_it_is_sent():
    from arctic_platform.integrations._cortex_shared import to_cortex_fwd_bwd_payload

    batch = _skyrl_batch([[5, 6], [5, 6]])
    batch.pop("prompts")
    with pytest.raises(ValueError, match="must name its groups"):
        to_cortex_fwd_bwd_payload(batch, share_prompt_prefixes=True)
    to_cortex_fwd_bwd_payload(dict(batch))


def test_the_skyrl_shim_asks_for_prompt_groups_only_when_the_job_shares_prefixes(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from arctic_platform.integrations import _cortex_dispatch

    sent = []

    class Client:
        async def fwd_bwd(self, payload):
            sent.append(payload)
            return {}

    for fields, expected in (({"prefix_sharing": True}, [0, 0, 1]), ({}, None)):
        shim = object.__new__(_cortex_dispatch._CortexClientShim)
        shim._client = Client()
        shim._unified_config = SimpleNamespace(training=SimpleNamespace(ds_worker_config=fields or None))
        asyncio.run(shim.fwd_bwd(_skyrl_batch([[5, 6], [5, 6], [7, 8]])))
        got = sent[-1]["context"].get("prompt_group_ids")
        assert (got.tolist() if got is not None else None) == expected


@pytest.mark.parametrize("balance_batch", [True, False, None])
def test_a_prefix_sharing_request_names_its_groups_whatever_the_balancing_switch_says(balance_batch):
    from arctic_platform.integrations._cortex_shared import to_cortex_fwd_bwd_payload

    batch = _skyrl_batch([[5, 6], [5, 6], [7, 8]])
    if balance_batch is not None:
        batch["context"] = {"balance_batch": balance_batch}
    out = to_cortex_fwd_bwd_payload(batch, share_prompt_prefixes=True)
    assert out["context"]["prompt_group_ids"].tolist() == [0, 0, 1]
    assert out["context"].get("balance_batch") is balance_batch or balance_batch is None


def test_prompt_groups_come_from_the_prompts_block_not_from_the_left_aligned_rows():
    import torch

    from arctic_platform.integrations._cortex_shared import to_cortex_fwd_bwd_payload

    # Left-padded rows: the shared prompt [5, 6] sits at columns 1-2 until the payload left-aligns the rows, after
    # which the first three columns of the two rows differ (their responses start at column 2).
    input_ids = torch.tensor([[0, 5, 6, 1, 2], [0, 5, 6, 3, 4], [7, 8, 9, 1, 2]])
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.tensor([[0, 1, 1, 1, 1], [0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]),
        "loss_mask": torch.tensor([[0, 0, 0, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 1, 1]]),
        "advantages": torch.ones(3, 5),
        "prompts": input_ids[:, :3].clone(),
    }
    out = to_cortex_fwd_bwd_payload(batch, share_prompt_prefixes=True)
    assert out["kwargs"]["input_ids"][0].tolist() == [5, 6, 1, 2, 0]
    assert out["context"]["prompt_group_ids"].tolist() == [0, 0, 1]


def _send_through_the_shim(request):
    import asyncio
    from types import SimpleNamespace

    from arctic_platform.integrations import _cortex_dispatch

    sent = []

    class Client:
        async def fwd_bwd(self, payload):
            sent.append(payload)
            return {}

    shim = object.__new__(_cortex_dispatch._CortexClientShim)
    shim._client = Client()
    shim._unified_config = SimpleNamespace(training=SimpleNamespace(ds_worker_config=None))
    asyncio.run(shim.fwd_bwd(request))
    return sent[-1]


def _skyrl_request(frame="unset"):
    import torch

    batch = _skyrl_batch([[5, 6], [7, 8]])
    batch["old_log_probs"] = torch.arange(10, dtype=torch.float32).reshape(2, 5) - 20
    meta = {} if frame == "unset" else {"loss_frame": frame}
    return batch, {"batch": dict(batch), "meta": meta, "processing": {"loss_fn": "verl_grpo"}}


def test_the_skyrl_shim_reads_skyrls_token_aligned_tensors_as_token_aligned():
    # SkyRL puts loss_mask, advantages and old_log_probs on the token each belongs to and declares nothing: the
    # prompt is columns 0-1, the response columns 2-4. Cortex scores the logit at column t against token t + 1.
    batch, request = _skyrl_request()
    context = _send_through_the_shim(request)["context"]
    assert context["loss_mask"].long().tolist() == [[0, 1, 1, 1, 0]] * 2
    assert context["old_log_probs_shifted"].tolist() == [row[1:] + [0.0] for row in batch["old_log_probs"].tolist()]


def test_the_skyrl_shim_leaves_a_frame_the_request_declares():
    batch, request = _skyrl_request("predict_next")
    context = _send_through_the_shim(request)["context"]
    assert context["loss_mask"].long().tolist() == [[0, 0, 1, 1, 1]] * 2
    assert context["old_log_probs_shifted"].tolist() == batch["old_log_probs"].tolist()


def test_the_skyrl_shim_declares_the_frame_on_a_flat_batch_too():
    batch, _ = _skyrl_request()
    context = _send_through_the_shim(dict(batch))["context"]
    assert context["loss_mask"].long().tolist() == [[0, 1, 1, 1, 0]] * 2
