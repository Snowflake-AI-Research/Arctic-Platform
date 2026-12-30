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

"""Claude Code's and Codex's APIs reach the model, and the trainer, as the same chat a chat agent would have."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from arctic_platform.integrations.harness.proxy import ChatCompletionsProxy
from arctic_platform.integrations.harness.wire_formats import OPENAI_RESPONSES

_SCHEMA = dict(type="object", properties=dict(command=dict(type="string")), required=["command"])
_CALL = "<tool_call><function=bash><parameter=command>ls</parameter></function></tool_call>"


class _Tokenizer:
    """One token per character, and a template that shows everything it is given."""

    eos_token_id = 0
    chat_template = "x"

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, **kwargs):
        text = f"tools={json.dumps(tools, sort_keys=True)}\n" if tools else ""
        for message in messages:
            text += f"<{message['role']}>{message.get('content') or ''}"
            for call in message.get("tool_calls") or []:
                text += f"[{call['function']['name']} {json.dumps(call['function']['arguments'], sort_keys=True)}]"
            text += "\0"
        return text + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if i or not skip_special_tokens)


@pytest.fixture
def proxy():
    replies = iter([f"Looking.{_CALL}\0", "Done.\0"])

    async def generate(prompt_ids, params, routing_key):
        return dict(token_ids=[ord(char) for char in next(replies)], finish_reason="stop")

    proxy = ChatCompletionsProxy(generate, _Tokenizer(), "m", max_model_len=4000, default_max_tokens=100)
    proxy.start()
    yield proxy
    proxy.stop()


def _post(proxy, path, body, key="r1"):
    request = urllib.request.Request(
        f"{proxy.base_url}/r/{key}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        text = response.read().decode()
    if not body.get("stream"):
        return json.loads(text)
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and "[DONE]" not in line]


def _chat(proxy):
    tools = [dict(type="function", function=dict(name="bash", description="Run it", parameters=_SCHEMA))]
    messages = [dict(role="system", content="Be brief."), dict(role="user", content="List files.")]
    reply = _post(proxy, "/v1/chat/completions", dict(messages=messages, tools=tools))["choices"][0]["message"]
    messages += [reply, dict(role="tool", tool_call_id=reply["tool_calls"][0]["id"], content="a.txt")]
    return _post(proxy, "/v1/chat/completions", dict(messages=messages, tools=tools))


def _claude_code(proxy):
    tools = [
        dict(name="bash", description="Run it", input_schema=_SCHEMA),
        dict(type="web_search_1", name="web_search"),
    ]

    def ask(turn, messages):
        # The header differs on every call.
        system = [
            dict(type="text", text=f"x-anthropic-billing-header: cch={turn};"),
            dict(type="text", text="Be brief."),
        ]
        body = dict(model="m", max_tokens=50, system=system, messages=messages, tools=tools)
        return _post(proxy, "/v1/messages?beta=true", body)

    messages = [dict(role="user", content=[dict(type="text", text="List files.")])]
    reply = ask(1, messages)
    text, call = reply["content"]
    assert (text["text"], call["name"], call["input"]) == ("Looking.", "bash", dict(command="ls"))
    assert reply["stop_reason"] == "tool_use"
    result = dict(type="tool_result", tool_use_id=call["id"], content=[dict(type="text", text="a.txt")])
    last = ask(2, [*messages, dict(role="assistant", content=reply["content"]), dict(role="user", content=[result])])
    assert (last["content"], last["stop_reason"]) == ([dict(type="text", text="Done.")], "end_turn")


def _codex(proxy):
    tools = [
        dict(type="function", name="bash", description="Run it", parameters=_SCHEMA),
        dict(type="web_search"),
    ]

    def ask(items):
        body = dict(model="m", instructions="Be brief.", input=items, tools=tools, stream=True)
        events = _post(proxy, "/v1/responses", body)
        assert (events[0]["type"], events[-1]["type"]) == ("response.created", "response.completed")
        return events[-1]["response"]["output"]

    items = [dict(type="message", role="user", content=[dict(type="input_text", text="List files.")])]
    output = ask(items)
    assert [item["type"] for item in output] == ["message", "function_call"]
    assert json.loads(output[1]["arguments"]) == dict(command="ls")
    result = dict(type="function_call_output", call_id=output[1]["call_id"], output="a.txt")
    (last,) = ask([*items, *output, result])
    assert last["content"][0]["text"] == "Done."


@pytest.mark.parametrize("agent", [_chat, _claude_code, _codex])
def test_every_agent_s_rollout_is_the_same_tokens(proxy, agent):
    agent(proxy)
    first, second = proxy.episodes("r1")
    tools = [dict(type="function", function=dict(name="bash", description="Run it", parameters=_SCHEMA))]
    opening = f"tools={json.dumps(tools, sort_keys=True)}\n<system>Be brief.\0<user>List files.\0<assistant>"
    assert _Tokenizer().decode(first.prompt_token_ids) == opening
    # The second turn continues the first one's sampled tokens, so the rollout trains as one sequence.
    assert second.extended
    assert _Tokenizer().decode(second.prompt_token_ids) == f"{opening}Looking.{_CALL}\0<tool>a.txt\0<assistant>"


def test_claude_code_streams_each_block(proxy):
    body = dict(model="m", max_tokens=50, messages=[dict(role="user", content="List files.")], stream=True)
    body["tools"] = [dict(name="bash", input_schema=_SCHEMA)]
    events = _post(proxy, "/v1/messages", body)
    kinds = [event["type"] for event in events]
    block = ["content_block_start", "content_block_delta", "content_block_stop"]
    assert kinds == ["message_start", *block, *block, "message_delta", "message_stop"]
    assert json.loads(events[5]["delta"]["partial_json"]) == dict(command="ls")
    assert events[-2]["delta"]["stop_reason"] == "tool_use"


def test_codex_s_free_text_tools_come_back_as_it_expects():
    body = dict(input="Fix it.", tools=[dict(type="custom", name="apply_patch", description="Patch")])
    chat = OPENAI_RESPONSES.request(body)
    assert chat["tools"][0]["function"]["parameters"]["required"] == ["input"]
    call = dict(id="c1", function=dict(name="apply_patch", arguments=json.dumps(dict(input="*** Begin"))))
    completion = dict(
        created=1,
        model="m",
        choices=[dict(message=dict(content=None, tool_calls=[call]), finish_reason="tool_calls")],
        usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    (item,) = OPENAI_RESPONSES.reply(completion, body)["output"]
    assert (item["type"], item["input"], item["call_id"]) == ("custom_tool_call", "*** Begin", "c1")
    # Sent back as history, it is the call the model made.
    history = OPENAI_RESPONSES.request(dict(body, input=[dict(role="user", content="Fix it."), item]))["messages"]
    assert history[-1]["tool_calls"] == [dict(call, type="function")]


def test_instructions_make_one_system_message_wherever_they_arrive():
    items = [dict(role="developer", content="B"), dict(role="user", content="hi"), dict(role="developer", content="C")]
    chat = OPENAI_RESPONSES.request(dict(instructions="A", input=items))
    assert [(m["role"], m["content"]) for m in chat["messages"]] == [
        ("system", "A\n\nB"),
        ("user", "hi"),
        ("user", "C"),
    ]


def test_an_error_has_the_shape_the_agent_reads(proxy):
    body = dict(max_tokens=5, messages=[dict(role="user", content="x" * 5000)])
    with pytest.raises(urllib.error.HTTPError) as caught:
        _post(proxy, "/v1/messages", body)
    error = json.loads(caught.value.read())
    assert caught.value.code == 400 and error["type"] == "error"
    assert "maximum context length is 4000 tokens" in error["error"]["message"]
