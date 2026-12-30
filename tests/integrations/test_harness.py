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
"""The chat endpoint, the training row, and the Qwen tool parser. No harness."""

from __future__ import annotations

import json

import pytest

from arctic_platform.integrations.harness.episodes import Episode
from arctic_platform.integrations.harness.episodes import Session
from arctic_platform.integrations.harness.episodes import plan_prompt
from arctic_platform.integrations.harness.episodes import remember
from arctic_platform.integrations.harness.episodes import training_sequences
from arctic_platform.integrations.harness.generator import Grade
from arctic_platform.integrations.harness.generator import _detail_means
from arctic_platform.integrations.harness.generator import rows_for_rollout
from arctic_platform.integrations.harness.generator import trajectory_payload
from arctic_platform.integrations.harness.proxy import ChatCompletionsProxy
from arctic_platform.integrations.harness.proxy import stream_chunks
from arctic_platform.integrations.harness.tool_parser import QWEN
from arctic_platform.integrations.harness.tool_parser import TOOL_FORMATS
from arctic_platform.integrations.harness.tool_parser import find_tool_format


class _Tokenizer:
    eos_token_id = 7


def test_plain_text_has_no_tool_calls():
    assert QWEN.parse("just thinking out loud") == ("just thinking out loud", [])


def test_qwen_xml_and_hermes_json_both_parse():
    xml = (
        "<tool_call><function=terminal><parameter=command>ls</parameter>"
        "<parameter=security_risk>LOW</parameter></function></tool_call>"
    )
    hermes = '<tool_call>{"name": "terminal", "arguments": {"command": "rg foo"}}</tool_call>'
    _, xml_calls = QWEN.parse(xml)
    _, hermes_calls = QWEN.parse(hermes)
    assert json.loads(xml_calls[0]["function"]["arguments"])["command"] == "ls"
    assert json.loads(hermes_calls[0]["function"]["arguments"]) == dict(command="rg foo")
    assert QWEN.parse("<tool_call>{not json}</tool_call>")[1] == []


def test_json_list_parameter_stays_structured():
    text = '<tool_call><function=finish><parameter=locations>[{"file": "src/a.py"}]</parameter></function></tool_call>'
    _, calls = QWEN.parse(text)
    assert json.loads(calls[0]["function"]["arguments"])["locations"] == [dict(file="src/a.py")]


def _tool(**types):
    properties = {name: dict(type=kind) for name, kind in types.items()}
    return dict(type="function", function=dict(name="write", parameters=dict(properties=properties)))


def test_an_argument_is_read_as_its_schema_s_type():
    text = (
        "<tool_call>\n<function=write>\n<parameter=content>\n    [1, 2]\n\n</parameter>\n"
        "<parameter=lines>\n5\n</parameter>\n</function>\n</tool_call>"
    )
    _, (call,) = QWEN.parse(text, [_tool(content="string", lines="integer")])
    # A JSON file is still text, and its indentation and last newline are part of it.
    assert json.loads(call["function"]["arguments"]) == dict(content="    [1, 2]\n", lines=5)


# What each model's chat template renders for one reply with one call.
_REPLIES = {
    "qwen": (
        "Hi.<tool_call>\n<function=write>\n<parameter=content>\na<b\n</parameter>\n<parameter=lines>\n5\n"
        "</parameter>\n</function>\n</tool_call><|im_end|>"
    ),
    "glm": (
        "Hi.<tool_call>write<arg_key>content</arg_key><arg_value>a<b</arg_value><arg_key>lines</arg_key>"
        "<arg_value>5</arg_value></tool_call>"
    ),
    "deepseek": (
        'Hi.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="write">\n<｜DSML｜ parameter name="content" string="true">a<b'
        '</｜DSML｜ parameter>\n<｜DSML｜ parameter name="lines" string="false">5</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
    ),
    "gemma": (
        "<|channel>thought\nHm.<channel|>Hi."
        '<|tool_call>call:write{content:<|"|>a<b<|"|>,lines:5}<tool_call|><|tool_response>'
    ),
    "inkling": (
        "<|content_thinking|>Hm.<|end_message|><|message_model|><|content_text|>Hi.<|end_message|><|message_model|>write"
        '<|content_invoke_tool_json|>{"name":"write","args":{"content":"a<b","lines":5}}<|end_message|>'
    ),
    "gpt-oss": (
        "<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant<|channel|>commentary<|message|>Hi.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.write <|constrain|>json<|message|>"
        '{"content":"a<b","lines":5}<|call|>'
    ),
}


@pytest.mark.parametrize("tool_format", TOOL_FORMATS, ids=lambda tool_format: tool_format.name)
def test_every_format_reads_its_model_s_calls_and_hides_its_markup(tool_format):
    tools = [_tool(content="string", lines="integer")]
    content, (call,) = tool_format.parse(_REPLIES[tool_format.name], tools)
    assert content == "Hi."
    assert call["function"]["name"] == "write"
    assert json.loads(call["function"]["arguments"]) == dict(content="a<b", lines=5)


class _TemplateTokenizer:
    """Renders a call as ``render`` does; ``special`` strings disappear when special tokens are skipped."""

    chat_template = "yes"

    def __init__(self, render, special=()):
        self.render, self.special = render, special

    def apply_chat_template(self, messages, tools=None, tokenize=False, **kwargs):
        user, assistant = messages
        function = assistant["tool_calls"][0]["function"]
        return user["content"] + self.render(function["name"], function["arguments"])

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, token_ids, skip_special_tokens):
        text = "".join(chr(token) for token in token_ids)
        for token in self.special if skip_special_tokens else ():
            text = text.replace(token, "")
        return text


def test_the_format_is_the_one_that_reads_back_the_template_s_own_call():
    def hermes(name, arguments):
        return "<tool_call>" + json.dumps(dict(name=name, arguments=arguments)) + "</tool_call>"

    def inkling(name, arguments):
        call = json.dumps(dict(name=name, args=arguments))
        return f"<|message_model|>{name}<|content_invoke_tool_json|>{call}<|end_message|>"

    plain = find_tool_format(_TemplateTokenizer(hermes))
    assert (plain.name, plain.special_tokens) == ("qwen", False)
    # Qwen4 marks calls with special tokens, which decoding must then keep.
    marked = find_tool_format(_TemplateTokenizer(hermes, special=("<tool_call>", "</tool_call>")))
    assert (marked.name, marked.special_tokens) == ("qwen", True)
    assert find_tool_format(_TemplateTokenizer(inkling)).name == "inkling"
    with pytest.raises(ValueError, match="can't read: 'run_probe"):
        find_tool_format(_TemplateTokenizer(lambda name, arguments: f"{name}({arguments})"))


class _ChatTokenizer(_Tokenizer):
    """Generation prompt ``<a>`` is a prefix of an assistant turn, as in the Qwen template."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False, **kwargs):
        del tools, tokenize, kwargs
        parts = []
        for message in messages:
            content = message.get("content") or ""
            if message["role"] == "assistant":
                parts.append(f"<a>{content}</a>")
            else:
                parts.append(f"<{message['role']}>{content}</{message['role']}>")
        text = "".join(parts)
        if add_generation_prompt:
            text += "<a>"
        return text

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        del ids, skip_special_tokens
        return "ls"


def _body(messages):
    return dict(messages=messages, chat_template_kwargs=dict(enable_thinking=False))


def test_continuation_keeps_the_sampled_tokens():
    tokenizer = _ChatTokenizer()
    session = Session()
    first = _body([dict(role="system", content="s"), dict(role="user", content="hi")])
    prompt, extended = plan_prompt(session, tokenizer, first)
    assert extended is False
    remember(
        session,
        first,
        dict(role="assistant", content="ls", tool_calls=[]),
        prompt,
        [42, 43],
        dict(temperature=1),
        extended,
        [-0.2, -0.3],
    )
    second = _body(
        [
            dict(role="system", content="s"),
            dict(role="user", content="hi"),
            dict(role="assistant", content="rewritten"),
            dict(role="tool", content="out", tool_call_id="call_1"),
        ]
    )
    spliced, extended = plan_prompt(session, tokenizer, second)
    fresh = tokenizer.encode(tokenizer.apply_chat_template(second["messages"], add_generation_prompt=True))
    assert extended is True
    assert spliced[len(prompt) : len(prompt) + 2] == [42, 43]
    assert spliced != fresh
    remember(session, second, dict(role="assistant", content="done"), spliced, [7], {}, extended, None)
    sequences = training_sequences(session.episodes, step_wise=False)
    assert len(sequences) == 1
    _, response, mask = sequences[0]
    assert response[:2] == [42, 43]
    # The end marker and tool turn between the two calls are not trained.
    assert mask == [1, 1] + [0] * (len(response) - 3) + [1]


def test_a_new_system_message_starts_a_new_episode():
    tokenizer = _ChatTokenizer()
    session = Session()
    first = _body([dict(role="user", content="hi")])
    prompt, extended = plan_prompt(session, tokenizer, first)
    remember(session, first, dict(role="assistant", content="ls"), prompt, [42], {}, extended, None)
    other = _body([dict(role="user", content="other task")])
    prompt, extended = plan_prompt(session, tokenizer, other)
    assert extended is False
    assert 42 not in prompt


def test_rows_use_the_grader_and_keep_one_row_per_trajectory():
    episodes = [
        Episode([1, 2], [3], None, {}, False),
        Episode([1, 2, 3, 4], [5], None, {}, False),
    ]
    grade = Grade(reward=2.0, reward_detail=dict(file_reward=1.0, reward=2.0), exhausted=False)
    rows = rows_for_rollout(episodes, grade, _Tokenizer(), step_wise=False)
    assert len(rows) == 1
    assert rows[0]["reward"] == 2.0
    assert rows[0]["response_ids"] == [3, 4, 5]
    assert rows[0]["loss_mask"] == [1, 0, 1]
    split = rows_for_rollout(episodes, grade, _Tokenizer(), step_wise=True)
    assert len(split) == 2
    assert split[0]["response_ids"] == [3]
    assert split[1]["response_ids"] == [5]
    exhausted = Grade(reward=2.0, reward_detail=dict(reward=2.0), exhausted=True)
    assert rows_for_rollout(episodes, exhausted, _Tokenizer(), step_wise=False)[0]["loss_mask"] == [0, 0, 0]


def test_re_rendered_history_that_changed_ids_is_not_trained():
    # The second call re-rendered the first turn as 9 instead of the sampled 3.
    episodes = [
        Episode([1, 2], [3], None, {}, False),
        Episode([1, 2, 9, 4], [5], None, {}, False),
    ]
    grade = Grade(reward=1.0, reward_detail=dict(reward=1.0), exhausted=False)
    rows = rows_for_rollout(episodes, grade, _Tokenizer(), step_wise=False)
    assert rows[0]["response_ids"] == [9, 4, 5]
    assert rows[0]["loss_mask"] == [0, 0, 1]


def test_a_replaced_history_trains_the_context_the_rollout_finished_in():
    episodes = [
        Episode([1, 2], [3], None, {}, False),
        Episode([1, 2, 3, 4], [5], None, {}, True),
        Episode([8], [6], None, {}, False),
        Episode([8, 6, 4], [7], None, {}, True),
    ]
    grade = Grade(reward=1.0, reward_detail=dict(reward=1.0), exhausted=False)
    (row,) = rows_for_rollout(episodes, grade, _Tokenizer(), step_wise=False)
    assert row["prompt_token_ids"] == [8]
    assert row["response_ids"] == [6, 4, 7]
    assert row["loss_mask"] == [1, 0, 1]
    assert len(rows_for_rollout(episodes, grade, _Tokenizer(), step_wise=True)) == 2


def test_a_rollout_with_no_episodes_is_one_masked_token():
    grade = Grade(reward=1.0, reward_detail=dict(reward=1.0), exhausted=False)
    rows = rows_for_rollout([], grade, _Tokenizer(), step_wise=False)
    assert rows[0]["loss_mask"] == [0]
    assert rows[0]["stop_reason"] == "error"


def test_trajectory_keeps_adapter_fields():
    payload = trajectory_payload(
        "inst",
        Grade(reward=2.0, reward_detail=dict(reward=2.0), exhausted=False),
        dict(messages=[dict(content="hi", prompt_token_ids=[1])], locations=[dict(file="a.py")]),
    )
    assert payload["locations"] == [dict(file="a.py")]
    assert payload["messages"] == [dict(content="hi")]
    assert payload["total_reward"] == 2.0
    assert "reward" not in payload


def test_reward_means_follow_the_keys_the_harness_returns():
    means = _detail_means([dict(reward=1.0, passed=1.0), dict(reward=0.0, passed=0.0)])
    assert means == {"reward/passed": 0.5}


def test_each_rollout_gets_its_own_url():
    proxy = ChatCompletionsProxy(
        generate_fn=None,
        tokenizer=None,
        model_name="m",
        max_model_len=8,
        default_max_tokens=4,
    )
    proxy.base_url = "http://127.0.0.1:9"
    assert proxy.url_for("step1-train-0") == "http://127.0.0.1:9/r/step1-train-0/v1"


def test_the_trainers_turn_budget_caps_what_the_agent_asks_for():
    proxy = ChatCompletionsProxy(
        generate_fn=None, tokenizer=None, model_name="m", max_model_len=100, default_max_tokens=16
    )
    assert proxy.sampling_params(dict(max_tokens=32000), prompt_len=10)["max_tokens"] == 16
    assert proxy.sampling_params(dict(max_completion_tokens=8), prompt_len=10)["max_tokens"] == 8
    assert proxy.sampling_params({}, prompt_len=90)["max_tokens"] == 10


def test_stream_chunks_carry_the_whole_message_and_usage():
    completion = dict(
        id="c",
        created=1,
        model="m",
        choices=[
            dict(
                message=dict(role="assistant", content="", tool_calls=[dict(id="t", type="function", function={})]),
                finish_reason="tool_calls",
            )
        ],
        usage=dict(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )
    first, last, usage = stream_chunks(completion, include_usage=True)
    assert first["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
    assert last["choices"][0]["finish_reason"] == "tool_calls"
    assert usage["usage"]["total_tokens"] == 5 and usage["choices"] == []
    assert len(stream_chunks(completion, include_usage=False)) == 2
