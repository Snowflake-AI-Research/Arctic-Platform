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
"""The Anthropic Messages and OpenAI Responses APIs, as chat completions.

The proxy samples and records chat completions. Claude Code speaks Messages and
Codex speaks Responses, so for them the proxy turns each request into a chat
request with :class:`WireFormat.request`, and the finished completion back with
``reply`` or, for a streamed call, ``events``.

The same history must always turn into the same chat messages: the proxy
continues a rollout's tokens only when a request extends the one before.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Claude Code puts a hash of each request in its system prompt, which would make every turn a new conversation.
_BILLING_HEADER = "x-anthropic-billing-header"


@dataclass(frozen=True)
class WireFormat:
    """How one API's requests and replies map to chat completions."""

    path: str
    request: Callable[[dict[str, Any]], dict[str, Any]]
    # Both take the completion and the request it answers. Events are named by their ``type``.
    reply: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    events: Callable[[dict[str, Any], dict[str, Any]], list[dict[str, Any]]]
    error: Callable[[int, str], dict[str, Any]]


def _text(content: Any) -> str:
    """The text of a string or a list of content parts. Parts a text model can't read are named instead."""
    if isinstance(content, str) or content is None:
        return content or ""
    parts = [part if isinstance(part, dict) else dict(text=str(part)) for part in content]
    return "\n".join(part["text"] if "text" in part else f"[{part.get('type', 'unknown')} omitted]" for part in parts)


def _one_system_message(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with the instructions they open with as one system message, the only one templates accept."""
    opening = 0
    while opening < len(messages) and messages[opening]["role"] in ("system", "developer"):
        opening += 1
    system = "\n\n".join(filter(None, (message["content"] for message in messages[:opening])))
    rest = [
        dict(message, role="user") if message["role"] in ("system", "developer") else message
        for message in messages[opening:]
    ]
    return ([dict(role="system", content=system)] if system else []) + rest


def _call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return dict(id=call_id, type="function", function=dict(name=name, arguments=arguments))


def _function(name: str, description: str | None, parameters: dict[str, Any] | None) -> dict[str, Any]:
    parameters = parameters or dict(type="object", properties={})
    return dict(type="function", function=dict(name=name, description=description or "", parameters=parameters))


def _chat_request(body: dict[str, Any], messages: list, tools: list, max_tokens: Any, stop: Any) -> dict[str, Any]:
    chat = dict(messages=_one_system_message(messages), tools=tools, max_tokens=max_tokens, stop=stop)
    chat.update({key: body.get(key) for key in ("model", "temperature", "top_p", "top_k")})
    choice = body.get("tool_choice")
    if (choice.get("type") if isinstance(choice, dict) else choice) == "none":
        chat["tool_choice"] = "none"
    return {key: value for key, value in chat.items() if value is not None}


# Anthropic Messages


def _messages_request(body: dict[str, Any]) -> dict[str, Any]:
    system = body.get("system") or []
    blocks = [dict(text=system)] if isinstance(system, str) else system
    blocks = [block for block in blocks if not block.get("text", "").startswith(_BILLING_HEADER)]
    messages = [dict(role="system", content=_text(blocks))]
    for message in body.get("messages") or []:
        content = message["content"]
        blocks = [dict(type="text", text=content)] if isinstance(content, str) else content
        said = [block for block in blocks if block.get("type") not in ("tool_use", "tool_result", "thinking")]
        if message["role"] == "assistant":
            calls = [
                _call(block["id"], block["name"], json.dumps(block.get("input") or {}))
                for block in blocks
                if block.get("type") == "tool_use"
            ]
            messages.append(dict(role="assistant", content=_text(said), tool_calls=calls))
            continue
        for block in blocks:
            if block.get("type") == "tool_result":
                result = _text(block.get("content"))
                messages.append(dict(role="tool", tool_call_id=block["tool_use_id"], content=result))
        if said:
            messages.append(dict(role=message["role"], content=_text(said)))
    # Tools without a schema, such as web search, run on Anthropic's servers.
    tools = [
        _function(tool["name"], tool.get("description"), tool["input_schema"])
        for tool in body.get("tools") or []
        if "input_schema" in tool
    ]
    return _chat_request(body, messages, tools, body.get("max_tokens"), body.get("stop_sequences") or None)


def _messages_reply(completion: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    (choice,) = completion["choices"]
    message, usage = choice["message"], completion["usage"]
    content = [dict(type="text", text=message["content"])] if message["content"] else []
    for call in message["tool_calls"]:
        arguments = json.loads(call["function"]["arguments"])
        content.append(dict(type="tool_use", id=call["id"], name=call["function"]["name"], input=arguments))
    reasons = dict(tool_calls="tool_use", length="max_tokens")
    return dict(
        id=f"msg_{uuid.uuid4().hex}",
        type="message",
        role="assistant",
        model=completion["model"],
        content=content or [dict(type="text", text="")],
        stop_reason=reasons.get(choice["finish_reason"], "end_turn"),
        stop_sequence=None,
        usage=dict(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"]),
    )


def _messages_events(completion: dict[str, Any], body: dict[str, Any]) -> list[dict[str, Any]]:
    reply = _messages_reply(completion, body)
    start = dict(reply, content=[], stop_reason=None, usage=dict(reply["usage"], output_tokens=0))
    events: list[dict[str, Any]] = [dict(type="message_start", message=start)]
    for index, block in enumerate(reply["content"]):
        if block["type"] == "text":
            opened, delta = dict(block, text=""), dict(type="text_delta", text=block["text"])
        else:
            opened, delta = dict(block, input={}), dict(
                type="input_json_delta", partial_json=json.dumps(block["input"])
            )
        events.append(dict(type="content_block_start", index=index, content_block=opened))
        events.append(dict(type="content_block_delta", index=index, delta=delta))
        events.append(dict(type="content_block_stop", index=index))
    stop = dict(stop_reason=reply["stop_reason"], stop_sequence=None)
    return [*events, dict(type="message_delta", delta=stop, usage=reply["usage"]), dict(type="message_stop")]


def _messages_error(status: int, message: str) -> dict[str, Any]:
    kinds = {400: "invalid_request_error", 401: "authentication_error"}
    return dict(type="error", error=dict(type=kinds.get(status, "api_error"), message=message))


# OpenAI Responses


def _freeform_tools(body: dict[str, Any]) -> set[str]:
    """The tools that take one free text, such as Codex's ``apply_patch``. The model sees a function of ``input``."""
    return {tool["name"] for tool in body.get("tools") or [] if tool.get("type") == "custom"}


def _responses_request(body: dict[str, Any]) -> dict[str, Any]:
    messages = [dict(role="system", content=body.get("instructions") or "")]
    given = body.get("input") or []
    for item in [dict(role="user", content=given)] if isinstance(given, str) else given:
        kind = item.get("type", "message")
        if kind == "message":
            messages.append(dict(role=item["role"], content=_text(item["content"])))
        elif kind in ("function_call", "custom_tool_call"):
            # A turn's text and each of its calls are items of their own.
            if messages[-1]["role"] != "assistant":
                messages.append(dict(role="assistant", content=""))
            arguments = item["arguments"] if kind == "function_call" else json.dumps(dict(input=item["input"]))
            messages[-1].setdefault("tool_calls", []).append(_call(item["call_id"], item["name"], arguments))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            messages.append(dict(role="tool", tool_call_id=item["call_id"], content=_text(item["output"])))
    tools = []
    for tool in body.get("tools") or []:
        if tool.get("type") == "function":
            tools.append(_function(tool["name"], tool.get("description"), tool.get("parameters")))
        elif tool.get("type") == "custom":
            free_text = dict(type="object", properties=dict(input=dict(type="string")), required=["input"])
            tools.append(_function(tool["name"], tool.get("description"), free_text))
    return _chat_request(body, messages, tools, body.get("max_output_tokens"), None)


def _responses_reply(completion: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    (choice,) = completion["choices"]
    message, usage = choice["message"], completion["usage"]
    output: list[dict[str, Any]] = []
    if message["content"]:
        text = dict(type="output_text", text=message["content"], annotations=[])
        item_id = f"msg_{uuid.uuid4().hex}"
        output.append(dict(type="message", id=item_id, role="assistant", status="completed", content=[text]))
    freeform = _freeform_tools(body)
    for call in message["tool_calls"]:
        name, arguments = call["function"]["name"], call["function"]["arguments"]
        item = dict(id=f"fc_{uuid.uuid4().hex}", call_id=call["id"], name=name, status="completed")
        if name in freeform:
            output.append(dict(item, type="custom_tool_call", input=str(json.loads(arguments).get("input", ""))))
        else:
            output.append(dict(item, type="function_call", arguments=arguments))
    return dict(
        id=f"resp_{uuid.uuid4().hex}",
        object="response",
        created_at=completion["created"],
        model=completion["model"],
        # A reply cut off at max_tokens is also "completed": Codex would sample an "incomplete" one again, unchanged.
        status="completed",
        output=output,
        usage=dict(
            input_tokens=usage["prompt_tokens"],
            input_tokens_details=dict(cached_tokens=0),
            output_tokens=usage["completion_tokens"],
            output_tokens_details=dict(reasoning_tokens=0),
            total_tokens=usage["total_tokens"],
        ),
    )


def _responses_events(completion: dict[str, Any], body: dict[str, Any]) -> list[dict[str, Any]]:
    reply = _responses_reply(completion, body)
    events: list[dict[str, Any]] = [
        dict(type="response.created", response=dict(reply, status="in_progress", output=[], usage=None))
    ]
    for index, item in enumerate(reply["output"]):
        events.append(dict(type="response.output_item.added", output_index=index, item=item))
        events.append(dict(type="response.output_item.done", output_index=index, item=item))
    events.append(dict(type="response.completed", response=reply))
    return [dict(event, sequence_number=number) for number, event in enumerate(events)]


def _openai_error(status: int, message: str) -> dict[str, Any]:
    return dict(error=dict(message=message, type="BadRequestError", code=status))


ANTHROPIC_MESSAGES = WireFormat("/v1/messages", _messages_request, _messages_reply, _messages_events, _messages_error)
OPENAI_RESPONSES = WireFormat("/v1/responses", _responses_request, _responses_reply, _responses_events, _openai_error)
