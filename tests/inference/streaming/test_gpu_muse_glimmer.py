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

"""Opt-in sampling, chat streaming, and multimodal smoke test for a local Muse Glimmer checkpoint."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from pathlib import Path
from uuid import uuid4

import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get("ARCTIC_RUN_GPU_TESTS") != "1",
        reason="Set ARCTIC_RUN_GPU_TESTS=1 in an authorized GPU environment",
    ),
]


def test_muse_glimmer_sampling_chat_and_multimodal():
    import ray
    import torch
    from PIL import Image
    from transformers import AutoConfig
    from transformers import AutoTokenizer

    from arctic_platform.inference.config import ModelConfig
    from arctic_platform.inference.server.chat import ChatPrompt
    from arctic_platform.inference.server.media_prompts import _PROBE_VIDEO_B64
    from arctic_platform.inference.server.multi_model import Driver

    model = Path(os.environ["ARCTIC_TEST_MODEL_PATH"])
    assert model.is_absolute() and model.is_dir()
    assert AutoConfig.from_pretrained(model).architectures == ["MuseGlimmerForConditionalGeneration"]
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    assert torch.cuda.is_available() and not ray.is_initialized()

    async def run():
        ray.init(address="local", include_dashboard=False, num_cpus=4)
        driver = Driver()
        try:
            config = ModelConfig(
                model=str(model),
                tensor_parallel_size=int(os.environ.get("ARCTIC_TEST_MODEL_TP", "2")),
                max_model_len=4096,
                max_num_seqs=16,
                gpu_memory_utilization=float(os.environ.get("ARCTIC_TEST_GPU_MEMORY_UTILIZATION", "0.65")),
                trust_remote_code=False,
            )
            await asyncio.wait_for(driver.initialize(config, model_id="muse_glimmer", num_replicas=1), 300)
            assert await driver.get_chat_support("muse_glimmer") == {
                "chat_prompt": True,
                "thinking_optional": False,
            }

            messages = [{"role": "user", "content": "What is 29 * 31? Reply with the number."}]
            prompt = ChatPrompt(messages, reasoning_effort="high")
            events = [
                event
                async for event in driver.stream_generate(
                    "muse_glimmer",
                    uuid4().hex,
                    prompt,
                    {"temperature": 0.0, "max_tokens": 256},
                )
            ]
            assert events[-1]["type"] == "completed", events
            [usage] = [event for event in events if event["type"] == "usage"]
            assert usage["completion_tokens"] > 0

            modalities = await driver.media_modalities("muse_glimmer")
            assert modalities["image"] == tokenizer.convert_tokens_to_ids("<|patch|>")
            assert modalities["video"] == tokenizer.convert_tokens_to_ids("<|video|>")

            image = io.BytesIO()
            Image.new("RGB", (56, 56), color="blue").save(image, format="PNG")
            img_msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe."},
                    ],
                }
            ]
            img_toks = tokenizer.apply_chat_template(img_msgs, add_generation_prompt=True, tokenize=True)
            img_toks = img_toks["input_ids"] if hasattr(img_toks, "keys") else img_toks
            [img_res] = await driver.generate(
                {
                    "prompt_token_ids": img_toks,
                    "multi_modal_data": {"image": image.getvalue()},
                },
                {"temperature": 0.0, "max_tokens": 8},
                model_id="muse_glimmer",
            )
            assert 0 < len(img_res["token_ids"]) <= 8
            assert len(img_res["prompt_token_ids"]) > len(img_toks)

            vid_msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": "Describe."},
                    ],
                }
            ]
            vid_toks = tokenizer.apply_chat_template(vid_msgs, add_generation_prompt=True, tokenize=True)
            vid_toks = vid_toks["input_ids"] if hasattr(vid_toks, "keys") else vid_toks
            [vid_res] = await driver.generate(
                {
                    "prompt_token_ids": vid_toks,
                    "multi_modal_data": {"video": base64.b64decode("".join(_PROBE_VIDEO_B64))},
                },
                {"temperature": 0.0, "max_tokens": 8},
                model_id="muse_glimmer",
            )
            assert 0 < len(vid_res["token_ids"]) <= 8
            assert len(vid_res["prompt_token_ids"]) > len(vid_toks)
        finally:
            try:
                await asyncio.wait_for(driver.shutdown(), 60)
            finally:
                ray.shutdown()

    asyncio.run(run())
