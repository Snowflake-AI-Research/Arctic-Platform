import json
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.reasoning import ReasoningParserManager

from arctic_platform.inference.server.chat import (
    ChatOutput,
    RenderedChat,
    resolve_chat_model,
    without_tool_parser,
)
from arctic_platform.inference.server.engine_builder import _validate_muse_spark_sampling


_MARKERS = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
_ANSWER = (
    " to=self<|message|>Let me think.<|eom|>"
    "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>"
)
_TOOL_CALL = (
    " to=self<|message|>Need weather.<|eom|>"
    "<|start|>assistant to=get_weather<|message|>"
    '<atem:function_calls><atem:invoke name="get_weather">'
    '<atem:parameter name="city">Paris</atem:parameter>'
    "</atem:invoke></atem:function_calls><|eot|>"
)
_TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]


@pytest.fixture(scope="module")
def tokenizer():
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [_ANSWER, _TOOL_CALL, "<|start|>assistant"],
        trainers.BpeTrainer(
            vocab_size=512,
            special_tokens=["<unk>", *_MARKERS],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", additional_special_tokens=_MARKERS
    )


@pytest.mark.parametrize("tools,output", [(None, _ANSWER), (_TOOLS, _TOOL_CALL)])
def test_stream_splits_muse_reasoning_and_tool_calls(tokenizer, tools, output):
    model = resolve_chat_model("MuseSparkForConditionalGeneration")
    parser_cls = ParserManager.get_parser(
        tool_parser_name=model.tool_call_parser,
        reasoning_parser_name=model.reasoning_parser,
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    if tools is None:
        parser_cls = without_tool_parser(parser_cls)
    request = ChatCompletionRequest(
        model="test", messages=[{"role": "user", "content": "Hi"}],
        tools=tools, tool_choice="auto" if tools else None,
    )
    parser_cls(tokenizer, request.tools).adjust_request(request)
    assert not request.skip_special_tokens
    prompt = tokenizer.encode("<|start|>assistant", add_special_tokens=False)
    rendered = RenderedChat(
        engine_input={"prompt_token_ids": prompt},
        prompt_tokens=len(prompt),
        request=request,
        new_parser=lambda: parser_cls(tokenizer, request.tools),
        tool_choice=request.tool_choice,
    )
    stream = ChatOutput(rendered, 1)
    tokens = tokenizer.encode(output, add_special_tokens=False)
    events = []
    for index, token in enumerate(tokens):
        text = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        events.extend(stream.events(0, text, [token], index == len(tokens) - 1))

    assert stream.reasoning_tokens() > 0
    assert any(event["type"] == "reasoning_delta" for event in events)
    content = "".join(event["text"] for event in events if event["type"] == "content_delta")
    calls = [event for event in events if event["type"] == "tool_call_delta"]
    if tools is None:
        assert content == "The answer is 4."
        assert calls == []
    else:
        assert content == ""
        assert len(calls) == 1
        assert calls[0]["name"] == "get_weather"
        assert json.loads(calls[0]["arguments"]) == {"city": "Paris"}


def test_muse_reasoner_does_not_open_a_grammar_for_the_answer_channel(tokenizer):
    reasoner = ReasoningParserManager.get_reasoning_parser("musespark")(tokenizer)
    answer = tokenizer.encode("<|start|>assistant to=user<|message|>", add_special_tokens=False)
    assert not reasoner.is_reasoning_end(answer)


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "get_weather"}}]
)
def test_muse_tool_parser_does_not_constrain_forced_calls(tokenizer, choice):
    model = resolve_chat_model("MuseSparkForConditionalGeneration")
    parser = ParserManager.get_parser(
        tool_parser_name=model.tool_call_parser,
        reasoning_parser_name=model.reasoning_parser,
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    request = ChatCompletionRequest(
        model="test", messages=[{"role": "user", "content": "Hi"}], tools=_TOOLS, tool_choice=choice
    )
    parser(tokenizer, request.tools).adjust_request(request)
    assert request.extract_structured_outputs() is None


@pytest.mark.parametrize(
    "architecture,enabled,cuda,rejected",
    [
        ("MuseSparkForConditionalGeneration", True, True, True),
        ("MuseSparkForConditionalGeneration", False, True, False),
        ("MuseSparkForConditionalGeneration", True, False, False),
        ("Qwen3ForCausalLM", True, True, False),
    ],
)
def test_batch_sharded_sampling_is_rejected_only_for_affected_muse_config(
    monkeypatch, architecture, enabled, cuda, rejected
):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: cuda)
    config = SimpleNamespace(
        model_config=SimpleNamespace(architecture=architecture),
        parallel_config=SimpleNamespace(enable_batch_sharded_sampling=enabled),
    )
    if rejected:
        with pytest.raises(ValueError, match="enable_batch_sharded_sampling"):
            _validate_muse_spark_sampling(config)
    else:
        _validate_muse_spark_sampling(config)
