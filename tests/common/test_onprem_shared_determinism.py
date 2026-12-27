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

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")
pytest.importorskip("deepspeed")

from arctic_platform.common import deepspeed_worker  # noqa: E402
from arctic_platform.common.utils import debug  # noqa: E402


def test_shared_onprem_controls_apply_before_model_initialization(monkeypatch):
    import transformers.trainer_utils

    calls = []
    monkeypatch.setattr(deepspeed_worker, "configure_full_determinism", lambda config: calls.append("determinism"))
    monkeypatch.setattr(deepspeed_worker, "configure_matmul_precision", lambda config: calls.append("matmul"))
    monkeypatch.setattr(deepspeed_worker, "configure_fp32_precision", lambda config: calls.append("fp32"))
    monkeypatch.setattr(transformers.trainer_utils, "set_seed", lambda seed: calls.append(("seed", seed)))
    config = {"debug": {"full_determinism": True, "fp32_precision": True}, "matmul_precision": "medium"}

    assert deepspeed_worker._configure_training_debug({"training_config": config, "seed": 17}, rank=2) == config
    assert calls == ["determinism", ("seed", 19), "matmul", "fp32"]


def test_legacy_onprem_flag_takes_precedence_over_shared_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(deepspeed_worker, "enable_full_determinism", lambda seed: calls.append(seed))
    monkeypatch.setattr(deepspeed_worker, "configure_full_determinism", lambda config: pytest.fail("legacy mode"))
    monkeypatch.setattr(deepspeed_worker, "configure_matmul_precision", lambda config: None)
    monkeypatch.setattr(deepspeed_worker, "configure_fp32_precision", lambda config: None)
    deepspeed_worker._configure_training_debug(
        {"full_determinism": True, "seed": 17, "training_config": {"debug": {"full_determinism": True}}}, rank=2
    )
    assert calls == [17]


def test_legacy_determinism_retains_warning_mode_seeds_and_npu_settings(monkeypatch):
    calls = []
    fake_npu = SimpleNamespace(
        manual_seed=lambda value: calls.append(("npu", value)),
        manual_seed_all=lambda value: calls.append(("all_npu", value)),
    )
    monkeypatch.setattr(debug, "_is_npu_available", lambda: True)
    monkeypatch.setattr(debug.torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(debug.random, "seed", lambda value: calls.append(("random", value)))
    monkeypatch.setattr(debug.np.random, "seed", lambda value: calls.append(("numpy", value)))
    monkeypatch.setattr(debug.torch, "manual_seed", lambda value: calls.append(("torch", value)))
    monkeypatch.setattr(debug.torch.cuda, "manual_seed", lambda value: calls.append(("cuda", value)))
    monkeypatch.setattr(debug.torch.cuda, "manual_seed_all", lambda value: calls.append(("all_cuda", value)))
    monkeypatch.setattr(
        debug.torch,
        "use_deterministic_algorithms",
        lambda value, warn_only: calls.append(("algorithms", value, warn_only)),
    )
    for key in (
        "PYTHONHASHSEED",
        "CUBLAS_WORKSPACE_CONFIG",
        "NCCL_DETERMINISTIC",
        "FLASH_ATTENTION_DETERMINISTIC",
        "CLOSE_MATMUL_K_SHIFT",
    ):
        monkeypatch.setenv(key, "previous")
    for key in ("deterministic", "benchmark", "enabled"):
        monkeypatch.setattr(debug.torch.backends.cudnn, key, getattr(debug.torch.backends.cudnn, key))

    debug.enable_full_determinism(17)

    assert ("algorithms", True, True) in calls
    assert all((name, 17) in calls for name in ("random", "numpy", "torch", "cuda", "all_cuda", "npu", "all_npu"))
    assert debug.os.environ["NCCL_DETERMINISTIC"] == "true"
    assert debug.os.environ["CLOSE_MATMUL_K_SHIFT"] == "1"
    assert debug.os.environ["PYTHONHASHSEED"] == "17"
    assert debug.torch.backends.cudnn.deterministic
    assert not debug.torch.backends.cudnn.benchmark
    assert not debug.torch.backends.cudnn.enabled


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, {}),
        ({"full_determinism": True, "seed": 17}, {"PYTHONHASHSEED": "17", "CUBLAS_WORKSPACE_CONFIG": ":16:8"}),
        (
            {"training_config": {"debug": {"full_determinism": True}}, "seed": 23},
            {"PYTHONHASHSEED": "23", "FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY": "1"},
        ),
    ],
)
def test_worker_environment_is_set_before_actor_creation(monkeypatch, config, expected):
    options_seen = []
    original = {"num_gpus": 1, "runtime_env": {"env_vars": {"EXISTING": "value"}}}
    snapshot = deepcopy(original)

    class FakeActor:
        def __init__(self):
            async def ip():
                return "127.0.0.1"

            async def initialize(*args):
                return True

            async def applies_action_masks():
                return False

            self.get_ip = SimpleNamespace(remote=ip)
            self.initialize = SimpleNamespace(remote=initialize)
            self.applies_action_masks = SimpleNamespace(remote=applies_action_masks)

    class FakeWorker:
        @staticmethod
        def options(**options):
            options_seen.append(options)
            return SimpleNamespace(remote=lambda *args: FakeActor())

    monkeypatch.setattr(deepspeed_worker, "DeepSpeedWorker", FakeWorker)
    asyncio.run(deepspeed_worker.spawn_and_initialize_workers(2, 29500, config, lambda rank: original))
    assert original == snapshot
    assert len(options_seen) == 2
    for options in options_seen:
        env = options["runtime_env"]["env_vars"]
        assert env["EXISTING"] == "value"
        assert all(env.get(key) == value for key, value in expected.items())
        if not config:
            assert env == {"EXISTING": "value"}
        if config.get("full_determinism"):
            assert "FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY" not in env
