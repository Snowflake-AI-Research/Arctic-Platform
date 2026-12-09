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

"""Fixtures for ``tests/integrations/prime_rl/*``.

CPU only and offline: no Cortex job, no Cortex service. The tests need the pinned prime-rl
(``integrations/prime_rl/README.md``, Install) and are not collected without it.
"""

from __future__ import annotations

import dataclasses
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

if importlib.util.find_spec("prime_rl") is None:
    collect_ignore_glob = ["test_*.py"]

EXAMPLES = Path(__file__).parents[3] / "arctic_platform" / "integrations" / "prime_rl" / "examples"


@pytest.fixture
def cortex_env(monkeypatch):
    """A Cortex connection that is never contacted."""
    monkeypatch.setenv("ARCTIC_CORTEX_HOST", "cortex.invalid")
    monkeypatch.setenv("ARCTIC_CORTEX_DATABASE", "DB")
    monkeypatch.setenv("ARCTIC_CORTEX_SCHEMA", "SCHEMA")
    monkeypatch.setenv("SNOWFLAKE_PAT", "test-pat")


@pytest.fixture
def load_config(cortex_env, tmp_path):
    """Load a launcher config the way the CLI does, from an example TOML or a dict."""
    import tomli_w
    from prime_rl.utils.config import cli

    from arctic_platform.integrations.prime_rl.config import CortexRLConfig

    def load(source: str | dict[str, Any], *args: str) -> CortexRLConfig:
        if isinstance(source, dict):
            path = tmp_path / "config.toml"
            path.write_text(tomli_w.dumps(source))
        else:
            path = EXAMPLES / source
        return cli(CortexRLConfig, args=["@", str(path), "--output-dir", str(tmp_path / "outputs"), *args])

    return load


@pytest.fixture(scope="session")
def worker_module():
    """``worker.py``. It needs only the broadcast markers of ``prime_rl.transports.weights``, whose
    package init imports the trainer's weight transports and, through them, the GPU stack. Where that
    stack does not import, the package is entered without its init for the rest of the session."""
    try:
        from arctic_platform.integrations.prime_rl import worker

        return worker
    except Exception as error:
        native_error = error
    import prime_rl.transports

    name = "prime_rl.transports.weights"
    package = types.ModuleType(name)
    package.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
    package.__path__ = [str(Path(next(iter(prime_rl.transports.__path__))) / "weights")]
    sys.modules[name] = package
    try:
        from arctic_platform.integrations.prime_rl import worker
    except Exception as error:
        pytest.skip(f"worker.py does not import here ({native_error!r}; without the weights init: {error!r})")
    return worker


@pytest.fixture
def example_dict():
    """An example TOML as a dict, to edit before loading."""
    import tomllib

    def read(name: str) -> dict[str, Any]:
        return tomllib.loads((EXAMPLES / name).read_text())

    return read


# A replica of the vLLM response model prime-rl's ``prefill_logprobs`` parses with (vLLM v0.31.0,
# ``vllm/entrypoints/scale_out/token_in_token_out/protocol.py::GenerateResponse`` and
# ``vllm/logprobs.py::Logprob``), for hosts without vLLM. Field names, types and defaults are
# copied from that release; the fields prime-rl never reads are typed loosely.
def _vllm_protocol_replica() -> types.ModuleType:
    from pydantic import BaseModel

    @dataclasses.dataclass
    class Logprob:
        logprob: float
        rank: int | None = None
        decoded_token: str | None = None

    class UsageInfo(BaseModel):
        prompt_tokens: int = 0
        total_tokens: int = 0
        completion_tokens: int | None = 0

    class GenerateResponseChoice(BaseModel):
        index: int
        logprobs: dict[str, Any] | None = None
        finish_reason: str | None = "stop"
        token_ids: list[int] | None = None
        routed_experts: str | None = None
        sampling_mask: list[list[int]] | None = None

    class GenerateResponse(BaseModel):
        request_id: str = "replica"
        model: str | None = None
        created: int | None = None
        choices: list[GenerateResponseChoice]
        usage: UsageInfo | None = None
        prompt_logprobs: list[dict[int, Logprob] | None] | None = None
        prompt_token_id_logprobs: str | None = None
        prompt_token_ids: list[int] | None = None
        mm_placeholders: dict[str, Any] | None = None
        metrics: dict[str, Any] | None = None
        kv_transfer_params: dict[str, Any] | None = None
        ec_transfer_params: dict[str, Any] | None = None

    module = types.ModuleType("vllm.entrypoints.scale_out.token_in_token_out.protocol")
    module.GenerateResponse = GenerateResponse
    module.Logprob = Logprob
    return module


@pytest.fixture
def generate_response_model(monkeypatch):
    """vLLM's ``GenerateResponse``: the installed one, or the replica above."""
    name = "vllm.entrypoints.scale_out.token_in_token_out.protocol"
    try:
        module = __import__(name, fromlist=["GenerateResponse"])
    except ImportError:
        module = _vllm_protocol_replica()
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        parts = name.split(".")
        for index in range(1, len(parts)):
            parent = ".".join(parts[:index])
            if parent not in sys.modules:
                package = types.ModuleType(parent)
                package.__spec__ = importlib.machinery.ModuleSpec(parent, None, is_package=True)
                package.__path__ = []
                monkeypatch.setitem(sys.modules, parent, package)
        monkeypatch.setitem(sys.modules, name, module)
    return module.GenerateResponse
