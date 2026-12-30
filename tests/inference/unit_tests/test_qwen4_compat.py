import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen4ExpConfig
from vllm.config.model import ModelConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, Qwen4ExpForConditionalGenerationConfig
from vllm.parser import ParserManager
from vllm.renderers.params import ChatParams

from arctic_platform.inference.server.chat import ChatOutput, RenderedChat
from arctic_platform.inference.vllm.qwen4_compat import ensure_qwen4_compat
from arctic_platform.inference.vllm.qwen4_renderer import Qwen4Renderer


@pytest.fixture(scope="module")
def tokenizer():
    markers = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>"]
    text = "<tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>"
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [text, "Thinking. Answer."],
        trainers.BpeTrainer(
            vocab_size=512,
            special_tokens=["<unk>", *markers],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", additional_special_tokens=markers
    )


def test_registration_uses_existing_model_config_hook():
    from vllm.config import vllm as vllm_config

    ensure_qwen4_compat()
    ensure_qwen4_compat()
    assert MODELS_CONFIG_MAP["Qwen4MoeForConditionalGeneration"] is Qwen4ExpForConditionalGenerationConfig
    assert MODELS_CONFIG_MAP["Qwen4ExpForConditionalGeneration"] is Qwen4ExpForConditionalGenerationConfig
    assert "Qwen4MoeForConditionalGeneration" in vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES


@pytest.mark.parametrize(
    "architecture,mode,expected",
    [
        ("Qwen4MoeForConditionalGeneration", "auto", "qwen4"),
        ("Qwen4MoeForConditionalGeneration", "hf", "hf"),
        ("Qwen4ExpForConditionalGeneration", "auto", "auto"),
    ],
)
def test_tokenizer_mode_only_defaults_for_qwen4_moe(tmp_path, architecture, mode, expected):
    ensure_qwen4_compat()
    config = Qwen4ExpConfig().to_dict()
    config["model_type"] = "qwen4_moe"
    config["architectures"] = [architecture]
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = ModelConfig(
        model=str(tmp_path), tokenizer_mode=mode, max_model_len=1024, skip_tokenizer_init=True
    )
    assert model.tokenizer_mode == expected


def test_render_preserves_tool_part_boundaries_and_order():
    renderer = object.__new__(Qwen4Renderer)
    renderer.model_config = SimpleNamespace(
        enable_prompt_embeds=False,
        allowed_local_media_path="",
        allowed_media_domains=None,
        multimodal_config=None,
        is_multimodal_model=False,
    )
    renderer._apply_chat_template = lambda conversation, params: [1, 2]

    async def render_async(conversation, params):
        return [1, 2]

    renderer._apply_chat_template_async = render_async
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "one", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "two", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "second"},
        {
            "role": "tool",
            "tool_call_id": "a",
            "content": [
                {"type": "text", "text": "one"},
                {"type": "input_text", "text": "two"},
            ],
        },
    ]
    sync = renderer.render_messages(messages, ChatParams())
    asynchronous = asyncio.run(renderer.render_messages_async(messages, ChatParams()))
    assert sync == asynchronous
    conversation, prompt = sync
    assert prompt["prompt_token_ids"] == [1, 2]
    assert [m.get("tool_call_id") for m in conversation[1:]] == ["a", "b"]
    assert conversation[1]["content"] == [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    assert conversation[2]["content"] == [{"type": "text", "text": "second"}]
    assert [m["tool_call_id"] for m in messages[1:]] == ["b", "a"]


def test_reordered_tool_images_follow_the_rendered_order(monkeypatch):
    from vllm.renderers.chat_utils.item_tracker import BaseMultiModalItemTracker

    processor = SimpleNamespace(info=SimpleNamespace(validate_num_input_items=lambda *args, **kwargs: None))
    model_cls = SimpleNamespace(get_placeholder_str=lambda *args: "image")
    monkeypatch.setattr(BaseMultiModalItemTracker, "mm_processor", property(lambda self: processor))
    monkeypatch.setattr(BaseMultiModalItemTracker, "model_cls", property(lambda self: model_cls))
    renderer = object.__new__(Qwen4Renderer)
    renderer.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        enable_prompt_embeds=False,
        allowed_local_media_path="",
        allowed_media_domains=None,
        multimodal_config=None,
        is_multimodal_model=True,
    )
    renderer._apply_chat_template = lambda conversation, params: [1]

    async def render_async(conversation, params):
        return [1]

    renderer._apply_chat_template_async = render_async
    red, blue = Image.new("RGB", (2, 2), "red"), Image.new("RGB", (2, 2), "blue")
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "one", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "two", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": [{"type": "image_pil", "image_pil": blue}]},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "image_pil", "image_pil": red}]},
    ]
    sync = renderer.render_messages(messages, ChatParams())
    assert sync == asyncio.run(renderer.render_messages_async(messages, ChatParams()))
    assert sync[1]["multi_modal_data"]["image"] == [red, blue]
    assert [m["tool_call_id"] for m in sync[0][1:]] == ["a", "b"]


@pytest.mark.parametrize(
    "text,expect_tool",
    [
        ("<function=weather><parameter=city>Paris</parameter></function>", False),
        ("<tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>", True),
    ],
)
def test_stream_parser_requires_tool_control_token(tokenizer, text, expect_tool):
    ensure_qwen4_compat()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    parser = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    request = ChatCompletionRequest(
        model="test", messages=[{"role": "user", "content": "Hi"}], tools=tools, tool_choice="auto"
    )
    kwargs = {"thinking": False}
    parser(tokenizer, request.tools, chat_template_kwargs=kwargs).adjust_request(request)
    assert not request.spaces_between_special_tokens
    rendered = RenderedChat(
        engine_input={"prompt_token_ids": [1]},
        prompt_tokens=1,
        request=request,
        new_parser=lambda: parser(tokenizer, request.tools, chat_template_kwargs=kwargs),
        tool_choice=request.tool_choice,
    )
    output = ChatOutput(rendered, 1)
    ids = tokenizer.encode(text, add_special_tokens=False)
    events = []
    for i, token in enumerate(ids):
        part = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        events.extend(output.events(0, part, [token], i == len(ids) - 1))
    calls = [event for event in events if event["type"] == "tool_call_delta"]
    assert bool(calls) is expect_tool
    if not expect_tool:
        assert "".join(e["text"] for e in events if e["type"] == "content_delta") == text
    else:
        assert calls[0]["name"] == "weather"
        assert json.loads("".join(call["arguments"] for call in calls)) == {"city": "Paris"}


def test_reasoning_parser_preserves_explicit_spacing(tokenizer):
    from arctic_platform.inference.vllm.qwen4_parser import Qwen4Parser

    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "Hi"}],
        spaces_between_special_tokens=True,
    )
    parser = Qwen4Parser(tokenizer, chat_template_kwargs={"thinking": False})
    parser.adjust_request(request)
    assert request.spaces_between_special_tokens is True
    reasoning, content = parser.extract_reasoning("Answer.", request)
    assert reasoning is None
    assert content == "Answer."
