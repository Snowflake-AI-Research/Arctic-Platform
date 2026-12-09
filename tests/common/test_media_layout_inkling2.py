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

"""Inkling 2's ids per image: Hugging Face's for a chat, and what the engine makes of a sampling prompt.

The checkpoint's chat template (``fixtures/inkling2_hf_parity/chat_template.jinja``) renders an image part as
``<|content_image|><|unused_200054|>``; Hugging Face's ``Inkling2Processor.replace_image_token`` repeats the 200054
once per tile. vLLM 0.35.0's Inkling 2 processor replaces each 200005 of a sampling prompt with 200005 then the pads
(``PromptReplacement(target=[200005], replacement=[200005] + [200054] * n)``) and refuses a prompt with fewer
200005 than images. Both are mirrored here without a tokenizer: special tokens map to ids by name (200005 and 200054
their real ids), text to one id per character, the same on both sides.
"""

import os
import re

import jinja2
import pytest

from arctic_platform.common.packing import media_spec_for
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_MARKER_ID
from arctic_platform.common.packing.media_spec import INKLING2_IMAGE_TOKEN_ID
from arctic_platform.common.packing.media_spec import frame_timestamp_text
from arctic_platform.common.packing.media_spec import frames_prompt_ids
from arctic_platform.common.packing.media_spec import inkling2_image_ids

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "inkling2_hf_parity")
TEMPLATE = os.path.join(FIXTURES, "chat_template.jinja")
SPEC = media_spec_for("inkling2")
MARKER, PAD = 200005, 200054
_SPECIAL = re.compile(r"(<\|[a-z_0-9]+\|>)")
_SPECIAL_IDS = {"<|content_image|>": MARKER, "<|unused_200054|>": PAD}


def _render(messages) -> str:
    def raise_exception(message):
        raise jinja2.TemplateError(message)

    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    with open(TEMPLATE) as handle:
        # ``{% generation %}`` only marks assistant tokens for transformers' mask; it renders its body as is.
        source = re.sub(r"{%-? *(end)?generation *-?%}", "", handle.read())
    return env.from_string(source).render(messages=messages, add_generation_prompt=True)


def _encode_text(text: str) -> list:
    return [1000 + ord(char) for char in text]


def _tokenize(text: str) -> list:
    ids = []
    for piece in _SPECIAL.split(text):
        if _SPECIAL.fullmatch(piece):
            ids.append(_SPECIAL_IDS.setdefault(piece, 300000 + len(_SPECIAL_IDS)))
        else:
            ids.extend(_encode_text(piece))
    return ids


def _hf_ids(messages, tiles) -> list:
    """Hugging Face's input ids: the rendered chat, each image's one ``<|unused_200054|>`` repeated per tile."""
    counts = iter(tiles)
    text = re.sub(re.escape("<|unused_200054|>"), lambda match: match.group(0) * next(counts), _render(messages))
    return _tokenize(text)


def _vllm035_expand(prompt_ids, tiles) -> list:
    """vLLM 0.35.0's prompt update for Inkling 2: each 200005 becomes 200005 then its image's pads; fewer 200005
    than images is refused, as ``_validate_mm_placeholders`` does."""
    if prompt_ids.count(MARKER) != len(tiles):
        raise RuntimeError(f"Expected {len(tiles)} prompt placeholders, found {prompt_ids.count(MARKER)}")
    counts = iter(tiles)
    return [t for i in prompt_ids for t in ([MARKER] + [PAD] * next(counts) if i == MARKER else [i])]


def _sampling_prompt(messages) -> list:
    """What a client sends to sample the same chat: the rendered chat with each image its marker alone."""
    marker = SPEC.sampling_placeholder_ids({})["image"]
    ids = _tokenize(_render(messages))
    out = []
    for token in ids:
        if token == PAD:
            assert out and out[-1] == marker
            continue
        out.append(token)
    return out


def _user(*parts):
    return [{"role": "user", "content": list(parts)}]


IMAGE = {"type": "image"}
CHATS = {
    "one_image": (_user(IMAGE), [6]),
    "two_images": (_user(IMAGE, IMAGE), [1, 4]),
    "image_between_text": (_user({"type": "text", "text": "look"}, IMAGE, {"type": "text", "text": "ok?"}), [3]),
}


def test_the_spec_names_the_engine_ids():
    assert (INKLING2_IMAGE_MARKER_ID, INKLING2_IMAGE_TOKEN_ID) == (MARKER, PAD)
    assert SPEC.placeholder_ids({}) == {"image": PAD}
    assert SPEC.sampling_placeholder_ids({}) == {"image": MARKER}


@pytest.mark.parametrize("chat", list(CHATS), ids=list(CHATS))
def test_training_ids_are_hugging_faces_and_each_image_is_its_marker_then_its_pads(chat):
    messages, tiles = CHATS[chat]
    hf = _hf_ids(messages, tiles)
    assert hf.count(MARKER) == len(tiles) and hf.count(PAD) == sum(tiles)
    starts = [i for i, token in enumerate(hf) if token == MARKER]
    for start, count in zip(starts, tiles):
        assert hf[start : start + 1 + count] == inkling2_image_ids(count)
        assert hf[start + 1 + count] != PAD


@pytest.mark.parametrize("chat", list(CHATS), ids=list(CHATS))
def test_the_engine_expands_a_sampling_prompt_to_hugging_faces_ids(chat):
    messages, tiles = CHATS[chat]
    prompt = _sampling_prompt(messages)
    assert prompt.count(MARKER) == len(tiles) and PAD not in prompt
    assert _vllm035_expand(prompt, tiles) == _hf_ids(messages, tiles)


def test_an_image_between_text_parts_sits_between_their_end_messages():
    messages, tiles = CHATS["image_between_text"]
    hf = _hf_ids(messages, tiles)
    start = hf.index(MARKER)
    end_message = _SPECIAL_IDS["<|end_message|>"]
    user = _SPECIAL_IDS["<|message_user|>"]
    assert hf[start - 1] == user and hf[start - 2] == end_message
    assert hf[start + 1 + tiles[0]] == end_message


def test_bare_pads_are_refused_and_pads_after_the_marker_would_double():
    messages, tiles = CHATS["one_image"]
    with pytest.raises(RuntimeError, match="Expected 1 prompt placeholders, found 0"):
        _vllm035_expand([1] + [PAD] * 6 + [2], tiles)
    rendered = _tokenize(_render(messages))
    assert _vllm035_expand(rendered, tiles).count(PAD) == 6 + 1


def test_video_frames_are_each_their_timestamp_then_one_image():
    marker = SPEC.sampling_placeholder_ids({})["image"]
    prompt = frames_prompt_ids([0, 5, 10], 10.0, marker, _encode_text)
    tiles = [2, 2, 2]
    expected = []
    for index, count in zip([0, 5, 10], tiles):
        expected += _encode_text(frame_timestamp_text(index, 10.0)) + inkling2_image_ids(count)
    assert prompt.count(MARKER) == 3 and PAD not in prompt
    assert _vllm035_expand(prompt, tiles) == expected
