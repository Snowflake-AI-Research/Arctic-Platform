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

"""API-surface tests for ``ArcticRLClientWrapper``.

Full integration is covered by the Golden Run E2E smoke; here we pin
the public shape (inheritance, ``from_config`` signature,
``destroy`` idempotency, ``requires_single_forwarder``) without
instantiating the heavy Arctic RL / Ray runtime.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
from types import SimpleNamespace

import pytest
import torch

# adapter.py imports omegaconf + transformers at module top level.
pytest.importorskip("omegaconf")
pytest.importorskip("transformers")


def _adapter(verl_stub):
    """Import the adapter against the shared verl + arctic_platform.rl stubs."""
    return importlib.import_module("arctic_platform.integrations.verl.adapter")


def test_adapter_inherits_from_verl_remote_backend(verl_stub) -> None:
    adapter = _adapter(verl_stub)
    from verl.remote_backend.base import RemoteBackend

    assert issubclass(
        adapter.ArcticRLClientWrapper, RemoteBackend
    ), "ArcticRLClientWrapper must subclass verl's RemoteBackend so verl's trainer can dispatch through the ABC."


def test_from_config_signature(verl_stub) -> None:
    """``from_config`` is the sole public constructor -- its signature is API surface."""
    adapter = _adapter(verl_stub)

    sig = inspect.signature(adapter.ArcticRLClientWrapper.from_config)
    params = sig.parameters

    assert "main_config" in params
    assert "handle" in params
    assert params["handle"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["handle"].default is None


def test_requires_single_forwarder_returns_true(verl_stub) -> None:
    """Arctic owns its own training/sampling parallelism; the verl worker group
    must be a single forwarder. This is the invariant that
    ``RemoteBackendTrainer._enforce_single_forwarder_if_required`` reads.
    """
    adapter = _adapter(verl_stub)

    wrapper = adapter.ArcticRLClientWrapper.__new__(adapter.ArcticRLClientWrapper)
    assert wrapper.requires_single_forwarder() is True


def test_destroy_is_idempotent(verl_stub) -> None:
    """Second ``destroy()`` call must not raise or re-shutdown the client.

    verl's trainer may call ``destroy()`` on multiple exception paths;
    a second call has to be safe or the trainer leaks async errors on exit.
    """
    adapter = _adapter(verl_stub)

    wrapper = adapter.ArcticRLClientWrapper.__new__(adapter.ArcticRLClientWrapper)

    shutdown_calls = 0

    class _FakeClient:
        async def shutdown(self):
            nonlocal shutdown_calls
            shutdown_calls += 1

    wrapper._client = _FakeClient()

    async def _run():
        await wrapper.destroy()
        await wrapper.destroy()

    asyncio.run(_run())
    assert shutdown_calls == 1, "destroy() must be idempotent; second call should be a no-op."
    assert wrapper._client is None


def _balance_wrapper(adapter, *, balance_batch: bool):
    """A wrapper with the fields the balance stamp reads, and no Ray client."""
    wrapper = adapter.ArcticRLClientWrapper.__new__(adapter.ArcticRLClientWrapper)
    wrapper.balance_batch = balance_batch
    wrapper.prefix_sharing = True
    wrapper.drop_position_ids = True
    wrapper._max_token_len_per_gpu = 128
    wrapper.logits_optimization = "none"
    wrapper.logits_optimization_peak_mem_size_in_gib = 4
    wrapper.logits_compute_in_fp32 = False
    actor = SimpleNamespace(ppo_mini_batch_size=2, ppo_epochs=1)
    wrapper.config = SimpleNamespace(
        data=SimpleNamespace(train_batch_size=2),
        actor_rollout_ref=SimpleNamespace(actor=actor),
    )
    return wrapper


def _two_row_batch(*, same_prompt: bool, dense_prompts: bool) -> dict:
    prompt_a = [7, 7]
    prompt_b = [7, 7] if same_prompt else [8, 8]
    response_a = [1, 2]
    response_b = [3, 4]
    if dense_prompts:
        prompts = torch.tensor([prompt_a, prompt_b], dtype=torch.long)
        responses = torch.tensor([response_a, response_b], dtype=torch.long)
    else:
        prompts = torch.nested.nested_tensor(
            [torch.tensor(prompt_a, dtype=torch.long), torch.tensor(prompt_b, dtype=torch.long)],
            layout=torch.jagged,
        )
        responses = torch.nested.nested_tensor(
            [torch.tensor(response_a, dtype=torch.long), torch.tensor(response_b, dtype=torch.long)],
            layout=torch.jagged,
        )
    return {
        "input_ids": torch.nested.nested_tensor(
            [
                torch.tensor(prompt_a + response_a, dtype=torch.long),
                torch.tensor(prompt_b + response_b, dtype=torch.long),
            ],
            layout=torch.jagged,
        ),
        "prompts": prompts,
        "responses": responses,
        "attention_mask": torch.ones((2, 4), dtype=torch.long),
        "response_mask": torch.ones((2, 2), dtype=torch.long),
        "old_log_probs": torch.zeros((2, 2)),
        "advantages": torch.zeros((2, 2)),
        "temperature": 1.0,
    }


class _RecordingClient:
    def __init__(self):
        self.payloads = []

    async def fwd_no_grad(self, payload, reference_model=False):
        self.payloads.append(payload)
        return {"batch": {"logprobs": torch.zeros((2, 4))}, "metrics": {}}

    async def fwd_bwd(self, payload):
        self.payloads.append(payload)
        return {"metrics": {"loss": 1.0}}

    async def step(self):
        return {"metrics": {}}


def test_logprob_stamps_balance_off_like_skyrl(verl_stub) -> None:
    adapter = _adapter(verl_stub)
    wrapper = _balance_wrapper(adapter, balance_batch=True)
    client = _RecordingClient()
    wrapper._client = client

    async def _run():
        await wrapper.compute_log_prob(
            _two_row_batch(same_prompt=True, dense_prompts=False),
            ref=False,
            calculate_entropy=False,
            rollout_n=2,
            temperature=1.0,
            pad_token_id=0,
        )

    asyncio.run(_run())
    assert client.payloads[0]["meta"]["balance_batch"] is False
    assert "prompt_group_ids" not in client.payloads[0]["meta"]
    assert "zorro_train_enable" not in client.payloads[0]["meta"]
    sent_prompts = client.payloads[0]["batch"]["prompts"]
    assert sent_prompts.ndim == 2 and not sent_prompts.is_nested
    assert torch.equal(sent_prompts, torch.tensor([[7, 7], [7, 7]]))


def test_update_actor_balances_and_leaves_prompt_groups_to_the_server(verl_stub) -> None:
    adapter = _adapter(verl_stub)
    wrapper = _balance_wrapper(adapter, balance_batch=True)
    client = _RecordingClient()
    wrapper._client = client
    actor_config = SimpleNamespace(calculate_entropy=False, use_kl_loss=False, policy_loss=None)

    async def _run(batch):
        await wrapper.update_actor(batch, actor_config=actor_config, pad_token_id=0, rollout_n=2, temperature=1.0)

    for same_prompt in (True, False):
        client.payloads.clear()
        asyncio.run(_run(_two_row_batch(same_prompt=same_prompt, dense_prompts=True)))
        meta = client.payloads[0]["meta"]
        assert meta["balance_batch"] is True
        assert "prompt_group_ids" not in meta
        assert "zorro_train_enable" not in meta


def test_update_actor_densifies_jagged_prompts(verl_stub) -> None:
    adapter = _adapter(verl_stub)
    wrapper = _balance_wrapper(adapter, balance_batch=True)
    client = _RecordingClient()
    wrapper._client = client
    actor_config = SimpleNamespace(calculate_entropy=False, use_kl_loss=False, policy_loss=None)
    batch = _two_row_batch(same_prompt=True, dense_prompts=False)

    async def _run():
        await wrapper.update_actor(batch, actor_config=actor_config, pad_token_id=0, rollout_n=2, temperature=1.0)

    asyncio.run(_run())
    sent_prompts = client.payloads[0]["batch"]["prompts"]
    assert sent_prompts.ndim == 2 and not sent_prompts.is_nested
    assert torch.equal(sent_prompts, torch.tensor([[7, 7], [7, 7]]))


def test_an_update_is_sent_on_the_predict_next_frame(verl_stub) -> None:
    adapter = _adapter(verl_stub)
    actor_config = SimpleNamespace(calculate_entropy=False, use_kl_loss=False, policy_loss=None)
    wrapper = _balance_wrapper(adapter, balance_batch=True)
    wrapper._client = _RecordingClient()
    batch = _two_row_batch(same_prompt=True, dense_prompts=True)
    batch["old_log_probs"] = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    asyncio.run(wrapper.update_actor(batch, actor_config=actor_config, pad_token_id=0, rollout_n=2, temperature=1.0))

    moved = wrapper._client.payloads[0]
    assert moved["meta"]["loss_frame"] == "predict_next"
    assert "old_log_probs" not in moved["batch"]
    # [B, R=2] response tensors were left-padded to the 4 columns, then moved one column left: columns 1-2.
    assert moved["batch"]["response_mask"].tolist() == [[0, 1, 1, 0], [0, 1, 1, 0]]
    assert moved["batch"]["loss_mask"].tolist() == [[0, 1, 1, 0], [0, 1, 1, 0]]
    assert moved["batch"]["old_log_probs_shifted"].tolist() == [[0.0, -1.0, -2.0, 0.0], [0.0, -3.0, -4.0, 0.0]]


def test_update_actor_balance_off_keeps_arrival_order(verl_stub) -> None:
    adapter = _adapter(verl_stub)
    wrapper = _balance_wrapper(adapter, balance_batch=False)
    client = _RecordingClient()
    wrapper._client = client
    actor_config = SimpleNamespace(calculate_entropy=False, use_kl_loss=False, policy_loss=None)

    async def _run():
        await wrapper.update_actor(
            _two_row_batch(same_prompt=False, dense_prompts=True),
            actor_config=actor_config,
            pad_token_id=0,
            rollout_n=2,
            temperature=1.0,
        )

    asyncio.run(_run())
    assert client.payloads[0]["meta"]["balance_batch"] is False
    assert "prompt_group_ids" not in client.payloads[0]["meta"]


@pytest.mark.parametrize("prefix_sharing", [False, True])
def test_zorro_train_enable_sends_prefix_sharing_not_the_zorro_patcher(verl_stub, prefix_sharing) -> None:
    adapter = _adapter(verl_stub)
    wrapper = adapter.ArcticRLClientWrapper.__new__(adapter.ArcticRLClientWrapper)
    wrapper.use_liger = False
    wrapper.prefix_sharing = prefix_sharing
    model = SimpleNamespace(override_config={}, enable_gradient_checkpointing=False)
    wrapper.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(model=model))
    ds_worker_config = wrapper._create_ds_worker_config()
    assert ds_worker_config.get("prefix_sharing", False) is prefix_sharing
    assert not {"zorro_train_enable", "response_len", "max_token_len", "use_unpad"} & ds_worker_config.keys()


def _zorro_train_cfg(enable):
    from omegaconf import OmegaConf

    return OmegaConf.create({"zorro_train": {"enable": enable}})


def test_prefix_sharing_setting_reads_zorro_train_enable_and_refuses_what_the_server_would(verl_stub) -> None:
    setting = _adapter(verl_stub)._prefix_sharing_setting
    ok = dict(logits_optimization="compute", loss_agg_mode="token-mean")
    assert setting(_zorro_train_cfg(False), **ok) is False
    assert setting(_zorro_train_cfg(False), **{**ok, "logits_optimization": "memory"}) is False
    assert setting(_zorro_train_cfg(True), **ok) is True
    assert setting(_zorro_train_cfg(True), **{**ok, "logits_optimization": "none"}) is True
    with pytest.raises(ValueError, match="must be a bool"):
        setting(_zorro_train_cfg("false"), **ok)
    with pytest.raises(ValueError, match="'memory' is not supported"):
        setting(_zorro_train_cfg(True), **{**ok, "logits_optimization": "memory"})
    for mode in ("seq-mean-token-sum", "seq-mean-token-mean"):
        assert setting(_zorro_train_cfg(True), **{**ok, "loss_agg_mode": mode}) is True
    for mode in ("seq-mean-token-sum-norm", "prompt-mean"):
        with pytest.raises(ValueError, match="loss_agg_mode in"):
            setting(_zorro_train_cfg(True), **{**ok, "loss_agg_mode": mode})


def test_compute_from_fp32_inputs_is_refused(verl_stub) -> None:
    from omegaconf import OmegaConf

    adapter = _adapter(verl_stub)
    config = OmegaConf.create(
        {"remote_backend": {"train": {"logits": {"compute_from_fp32_inputs": True}}, "comms": {}}}
    )
    with pytest.raises(ValueError, match="compute_from_fp32_inputs is a ZoRRo patcher setting"):
        adapter.ArcticRLClientWrapper(config)


def test_legacy_load_balancer_false_warns_and_balances(verl_stub, caplog) -> None:
    adapter = _adapter(verl_stub)
    with caplog.at_level("WARNING", logger=adapter.logger.name):
        assert adapter._balance_batch_setting({"load_balancer": False}) is True
    assert "load_balancer is ignored" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger=adapter.logger.name):
        assert adapter._balance_batch_setting({"balance_batch": False}) is False
    assert caplog.text == ""
