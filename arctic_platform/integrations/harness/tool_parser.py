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
"""Tool calls in a decoded completion, in the format its model writes them.

:func:`find_tool_format` picks the format by rendering a call through the
model's own chat template and reading it back, so a model needs no entry here
unless it writes calls in a new way.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace
from typing import Any

# (name, arguments) of each call.
Calls = list[tuple[str, dict[str, Any]]]


@dataclass(frozen=True)
class ToolFormat:
    """How one family of models writes tool calls."""

    name: str
    # Where the calls start in a completion; what comes before is the reply's text.
    start: re.Pattern[str]
    # The calls in a completion, each argument read as its parameter's JSON schema type. Raises if one is malformed.
    read: Callable[[str, dict[str, dict[str, Any]]], Calls]
    # Text around a reply that the agent should not see: turn markers, and the thinking of models that mark it apart.
    markup: re.Pattern[str]
    # Whether the tokenizer marks calls with special tokens, which decoding usually drops.
    special_tokens: bool = False

    def decode(self, tokenizer: Any, token_ids: list[int]) -> str:
        return tokenizer.decode(token_ids, skip_special_tokens=not self.special_tokens)

    def text(self, completion: str) -> str:
        """A completion's text for the agent, when it was offered no tools."""
        return self.markup.sub("", completion)

    def parse(self, text: str, tools: Any = None) -> tuple[str | None, list[dict[str, Any]]]:
        """Split a completion into ``(content, tool_calls)``, as an OpenAI chat completion has them.

        A completion with a malformed call is returned whole, as content.
        """
        start = self.start.search(text)
        calls: Calls = []
        if start is not None:
            try:
                calls = self.read(text, _schemas(tools))
            except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                calls = []
        content = self.text(text[: start.start()] if calls and start is not None else text)
        tool_calls = [
            dict(
                id=f"chatcmpl-tool-{uuid.uuid4().hex}",
                type="function",
                function=dict(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
            )
            for name, arguments in calls
        ]
        return (content or None) if calls else content, tool_calls


def _schemas(tools: Any) -> dict[str, dict[str, Any]]:
    """Each tool's parameter schemas, by tool name."""
    schemas = {}
    for tool in tools or []:
        function = tool.get("function") or {}
        schemas[str(function.get("name"))] = (function.get("parameters") or {}).get("properties") or {}
    return schemas


def _value(raw: str, schema: dict[str, Any] | None) -> Any:
    """An argument written as bare text, which doesn't say whether ``5`` is a number or a string.

    Its schema does. Without a type there, only an object or a list is decoded.
    """
    kind = (schema or {}).get("type")
    if kind == "string" or (kind is None and raw[:1] not in ("{", "[")):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


# ── Qwen, Nemotron: <tool_call> around JSON (Qwen3) or a <function=...> block (Qwen3.5 on, Nemotron) ─────────────────

_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.DOTALL)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
# One newline on each side is the format's; any other whitespace is the argument's, such as code's indentation.
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _read_qwen(text: str, schemas: dict[str, dict[str, Any]]) -> Calls:
    calls: Calls = []
    for body in _TOOL_CALL.findall(text):
        body = body.strip()
        if body.startswith("{"):
            call = json.loads(body)
            calls.append((call["name"], call.get("arguments") or {}))
            continue
        match = _FUNCTION.search(body)
        if match is None:
            raise ValueError("tool call is neither JSON nor a function block")
        name, parameters = match.groups()
        types = schemas.get(name, {})
        calls.append((name, {key: _value(raw, types.get(key)) for key, raw in _PARAMETER.findall(parameters)}))
    return calls


# ── GLM: <tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value></tool_call> ───────────────────────────────

_GLM_ARGUMENT = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def _read_glm(text: str, schemas: dict[str, dict[str, Any]]) -> Calls:
    calls: Calls = []
    for body in _TOOL_CALL.findall(text):
        name = body.split("<arg_key>", 1)[0].strip()
        if not re.fullmatch(r"[\w.-]+", name):
            raise ValueError(f"tool call has no name: {name!r}")
        types = schemas.get(name, {})
        calls.append((name, {key: _value(raw, types.get(key)) for key, raw in _GLM_ARGUMENT.findall(body)}))
    return calls


# ── DeepSeek: <｜DSML｜ invoke name="..."> with <｜DSML｜ parameter name="..." string="true|false"> ──────────────────

_DSML_CALL = re.compile(r'<｜DSML｜\s*invoke name="([^"]+)">(.*?)</｜DSML｜\s*invoke>', re.DOTALL)
_DSML_PARAMETER = re.compile(
    r'<｜DSML｜\s*parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜\s*parameter>', re.DOTALL
)


def _read_deepseek(text: str, schemas: dict[str, dict[str, Any]]) -> Calls:
    return [
        (
            name,
            {key: raw if string == "true" else json.loads(raw) for key, string, raw in _DSML_PARAMETER.findall(body)},
        )
        for name, body in _DSML_CALL.findall(text)
    ]


# ── Gemma 4: <|tool_call>call:name{key:<|"|>text<|"|>,other:5}<tool_call|> ──────────────────────────────────────────

_GEMMA_CALL = re.compile(r"<\|tool_call>call:([\w.-]+)(\{.*?\})<tool_call\|>", re.DOTALL)
_GEMMA_STRING = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)
_GEMMA_KEY = re.compile(r'([{,]\s*)([^\s{}\[\],:"]+)\s*:')


def _read_gemma(text: str, schemas: dict[str, dict[str, Any]]) -> Calls:
    calls: Calls = []
    for name, body in _GEMMA_CALL.findall(text):
        # The arguments are JSON but for bare keys and the string quotes. Strings are set aside while keys get quotes.
        strings = _GEMMA_STRING.findall(body)
        rest = _GEMMA_STRING.sub('""', body)
        rest = _GEMMA_KEY.sub(r'\1"\2":', rest)
        quoted = iter(json.dumps(string) for string in strings)
        calls.append((name, json.loads(re.sub('""', lambda _: next(quoted), rest))))
    return calls


# ── Inkling: <|message_model|>name<|content_invoke_tool_json|>{"name": ..., "args": ...}<|end_message|> ─────────────

_INKLING_CALL = re.compile(r"<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|\Z)", re.DOTALL)


def _read_inkling(text: str, schemas: dict[str, dict[str, Any]]) -> Calls:
    calls = [json.loads(body) for body in _INKLING_CALL.findall(text)]
    return [(call["name"], call.get("args") or {}) for call in calls]


# ── gpt-oss: to=functions.name<|channel|>commentary json<|message|>{...}<|call|>, or the channel before the name ─────

_GPT_OSS_CALL = re.compile(
    r"to=functions\.([\w.-]+)(?:<\|channel\|>\w+)?\s*(?:<\|constrain\|>)?(?:json)?\s*<\|message\|>(.*?)(?:<\|call\|>|\Z)",
    re.DOTALL,
)


def _read_gpt_oss(text: str, schemas: dict[str, dict[str, Any]]) -> Calls:
    return [(name, json.loads(body)) for name, body in _GPT_OSS_CALL.findall(text)]


QWEN = ToolFormat("qwen", re.compile("<tool_call>"), _read_qwen, re.compile(r"<\|im_end\|>|<\|endoftext\|>"))
TOOL_FORMATS = (
    QWEN,
    ToolFormat("glm", re.compile("<tool_call>"), _read_glm, re.compile(r"<\|(?:endoftext|user|observation)\|>")),
    ToolFormat("deepseek", re.compile(r"\s*<｜DSML｜"), _read_deepseek, re.compile("<｜end▁of▁sentence｜>")),
    ToolFormat(
        "gemma",
        re.compile(r"<\|tool_call>"),
        _read_gemma,
        re.compile(r"<\|channel>.*?(?:<channel\|>|\Z)|<\|tool_response>|<turn\|>|<eos>", re.DOTALL),
    ),
    ToolFormat(
        "inkling",
        re.compile(r"(?:<\|message_model\|>)?[\w.-]*<\|content_invoke_tool_json\|>"),
        _read_inkling,
        re.compile(
            r"<\|content_thinking\|>.*?(?:<\|end_message\|>|\Z)"
            r"|<\|(?:message_model|content_text|end_message|content_model_end_sampling)\|>",
            re.DOTALL,
        ),
    ),
    ToolFormat(
        "gpt-oss",
        re.compile(r"(?:<\|start\|>assistant)?\s*(?:<\|channel\|>commentary\s+)?to=functions\."),
        _read_gpt_oss,
        re.compile(
            r"<\|channel\|>analysis<\|message\|>.*?(?:<\|end\|>|\Z)"
            r"|<\|start\|>assistant|<\|channel\|>\w+|<\|(?:message|end|return|call)\|>",
            re.DOTALL,
        ),
    ),
)

_PROBE_USER = "tool-format-probe"
_PROBE_ARGUMENTS = dict(command='echo "a<b"\nls', count=5, options=dict(all=True, names=["x", "7"]))
_PROBE_TOOL = dict(
    type="function",
    function=dict(
        name="run_probe",
        description="Run a command.",
        parameters=dict(
            type="object",
            properties=dict(command=dict(type="string"), count=dict(type="integer"), options=dict(type="object")),
            required=["command"],
        ),
    ),
)


def find_tool_format(tokenizer: Any, template_kwargs: dict[str, Any] | None = None) -> ToolFormat:
    """The format in which ``tokenizer``'s chat template writes tool calls. Raises ValueError if none here reads it."""
    call = dict(id="call_0", type="function", function=dict(name="run_probe", arguments=_PROBE_ARGUMENTS))
    messages = [
        dict(role="user", content=_PROBE_USER),
        dict(role="assistant", content="", tool_calls=[call]),
    ]
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("its tokenizer has no chat template")
    rendered = tokenizer.apply_chat_template(messages, tools=[_PROBE_TOOL], tokenize=False, **(template_kwargs or {}))
    # What comes before includes the template's own examples of calls.
    reply = rendered.rsplit(_PROBE_USER, 1)[-1]
    reply_ids = tokenizer.encode(reply, add_special_tokens=False)
    for special_tokens in (False, True):
        for tool_format in TOOL_FORMATS:
            tool_format = replace(tool_format, special_tokens=special_tokens)
            _, calls = tool_format.parse(tool_format.decode(tokenizer, reply_ids), [_PROBE_TOOL])
            read = [(call["function"]["name"], json.loads(call["function"]["arguments"])) for call in calls]
            if read == [("run_probe", _PROBE_ARGUMENTS)]:
                return tool_format
    raise ValueError(f"its chat template writes tool calls in a format this proxy can't read: {reply.strip()[:200]!r}")
