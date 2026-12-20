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

"""CPU unit tests for Muse Glimmer chat and media placeholder integration in Arctic Inference."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from arctic_platform.inference.server.chat import ChatEngine
from arctic_platform.inference.server.chat import ChatInputError
from arctic_platform.inference.server.chat import ChatPrompt
from arctic_platform.inference.server.chat import resolve_chat_model
from arctic_platform.inference.server.media_prompts import _placeholder_ids


def test_muse_glimmer_chat_model_and_effort_mapping():
    for arch in ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM"):
        model = resolve_chat_model(arch)
        assert model is not None
        assert model.reasoning_parser == "muse_glimmer"
        assert model.tool_call_parser == "muse_glimmer"
        assert model.thinking_optional is False
        assert model.template_reasoning_effort("minimal") == "low"
        assert model.template_reasoning_effort("high") == "high"
        assert model.template_reasoning_effort("max") == "xhigh"
        with pytest.raises(ChatInputError) as exc:
            model.template_reasoning_effort("none")
        assert (exc.value.code, exc.value.param) == ("invalid_chat_request", "reasoning_effort")


def test_muse_glimmer_chat_rejects_structured_outputs_and_required_tool_choice():
    model = resolve_chat_model("MuseGlimmerForConditionalGeneration")
    assert model is not None
    engine = ChatEngine.__new__(ChatEngine)
    engine.chat_model = model
    engine.probe = AsyncMock()
    prompt = ChatPrompt(messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(ChatInputError) as exc:
        asyncio.run(engine.render(prompt, structured_outputs={"json": {"type": "object"}}))
    assert (exc.value.code, exc.value.param) == ("invalid_chat_request", "structured_outputs")

    tool_prompt = ChatPrompt(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        tool_choice="required",
    )
    with pytest.raises(ChatInputError) as exc:
        asyncio.run(engine.render(tool_prompt))
    assert (exc.value.code, exc.value.param) == ("invalid_chat_request", "tool_choice")


def test_muse_glimmer_media_placeholder_ids():
    hf_config = SimpleNamespace(model_type="muse_glimmer", image_token_id=200092, video_token_id=200091)
    assert _placeholder_ids(hf_config) == {"image": 200092, "video": 200091}
