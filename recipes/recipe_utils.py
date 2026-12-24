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
"""Shared pieces of the SFT and RL recipes: connection, rendering, collation, ops.

The loop pieces live in `arctic_platform.client.training_loop` and are re-exported here.

TODO(resync-recipes): ported from `cortex-client/recipes/`, which the
`jaelee/doc-refresh` branch restructures into `cortex_training/recipes/` (new
layout, YAML recipe configs, PEFT + checkpoint/inference helpers). Re-sync these
two recipes against that layout once it merges.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from arctic_platform.client import CortexConfig
from arctic_platform.client.training_loop import IGNORE_INDEX
from arctic_platform.client.training_loop import LORA_TARGET_MODULES
from arctic_platform.client.training_loop import TrainSequence
from arctic_platform.client.training_loop import client_config
from arctic_platform.client.training_loop import collate
from arctic_platform.client.training_loop import lora_config
from arctic_platform.client.training_loop import reconnect_ids
from arctic_platform.client.training_loop import running_client
from arctic_platform.client.training_loop import sequence_from_rollout
from arctic_platform.client.training_loop import train_step

__all__ = [
    "IGNORE_INDEX",
    "LORA_TARGET_MODULES",
    "TrainSequence",
    "build_renderer",
    "client_config",
    "collate",
    "load_backend",
    "lora_config",
    "reconnect_ids",
    "running_client",
    "sequence_from_conversation",
    "sequence_from_rollout",
    "stop_params_for",
    "train_step",
]

# Connection keys `CortexConfig` understands; anything else in the JSON (verify_ssl,
# poll_interval, ...) belonged to the old client and is ignored.
_BACKEND_KEYS = ("base_url", "host", "pat", "database", "schema", "endpoint", "max_retries")


def load_backend(config_path: str) -> CortexConfig:
    """Read a connection JSON (bare, or under a ``connection`` key) into a `CortexConfig`."""
    parsed = json.loads(Path(config_path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"connection config {config_path} must be a JSON object")
    connection = parsed.get("connection", parsed)
    return CortexConfig(**{key: connection[key] for key in _BACKEND_KEYS if key in connection})


def build_renderer(model_name: str):
    """Return ``(tokenizer, renderer, renderer_name)`` for ``model_name``.

    Uses tinker ``model_info.get_recommended_renderer_name``. These recipe
    helpers only cover models tinker lists; the server itself can host more.
    """
    from tinker_cookbook import model_info
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model_name)
    try:
        renderer_name = model_info.get_recommended_renderer_name(model_name)
    except KeyError as exc:
        raise ValueError(
            f"tinker_cookbook has no recommended renderer for {model_name!r}; "
            "see https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/rendering/#available-renderers"
        ) from exc
    return tokenizer, renderers.get_renderer(renderer_name, tokenizer), renderer_name


def stop_params_for(stop_sequences: Sequence[Any]) -> dict:
    token_ids = [int(stop) for stop in stop_sequences if isinstance(stop, int) and not isinstance(stop, bool)]
    strings = [stop for stop in stop_sequences if isinstance(stop, str)]

    params: dict = {}
    if len(token_ids) > 0:
        params["stop_token_ids"] = token_ids
    if len(strings) > 0:
        params["stop"] = strings
    return params


def sequence_from_conversation(
    messages: Sequence[Any],
    renderer: Any,
    train_on_what: Any,
    max_seq_len: int | None = None,
) -> TrainSequence:
    """Render a chat conversation straight into the server's forward-backward shape.

    ``renderer.build_supervised_example`` tokenizes the whole conversation and
    returns per-token weights aligned with those tokens: ``weights[i] > 0`` marks
    token ``i`` as one the model should learn to produce. It covers every
    assistant turn in one sequence, which is the reason for using a renderer at
    all -- ``apply_chat_template(return_assistant_tokens_mask=True)`` only works
    for templates carrying ``{% generation %}`` markers, and Qwen3's does not
    (HF then returns an all-zero mask).
    """
    model_input, weights = renderer.build_supervised_example(list(messages), train_on_what=train_on_what)
    token_ids = [int(token) for token in model_input.to_ints()]
    token_weights = [float(weight) for weight in weights.tolist()]
    if len(token_ids) != len(token_weights):
        raise ValueError(f"renderer returned {len(token_ids)} tokens but {len(token_weights)} weights")

    if max_seq_len is not None:
        token_ids = token_ids[:max_seq_len]
        token_weights = token_weights[:max_seq_len]
    if len(token_ids) < 2:
        raise ValueError("need at least 2 tokens to build a training sequence")

    labels = [IGNORE_INDEX] * len(token_ids)
    for position in range(len(token_ids) - 1):
        if token_weights[position + 1] > 0.0:
            labels[position] = token_ids[position + 1]
    return TrainSequence(input_ids=token_ids, labels=labels)
