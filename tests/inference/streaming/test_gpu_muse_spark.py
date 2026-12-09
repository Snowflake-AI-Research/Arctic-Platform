"""Opt-in sampling smoke test with a local Muse Spark checkpoint."""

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


def test_muse_spark_sampling_and_chat():
    import ray
    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoTokenizer

    from arctic_platform.inference.config import ModelConfig
    from arctic_platform.inference.server.chat import ChatPrompt
    from arctic_platform.inference.server.media_prompts import _PROBE_VIDEO_B64
    from arctic_platform.inference.server.multi_model import Driver

    model = Path(os.environ["ARCTIC_TEST_MODEL_PATH"])
    assert model.is_absolute() and model.is_dir()
    assert AutoConfig.from_pretrained(model).architectures == ["MuseSparkForConditionalGeneration"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    assert torch.cuda.is_available() and not ray.is_initialized()
    raw_prompt = "The capital of France is"
    reference_logprobs = None
    if os.environ.get("ARCTIC_TEST_MUSE_HF_PARITY") == "1":
        from transformers import MuseSparkForConditionalGeneration

        torch.set_num_threads(8)
        reference = MuseSparkForConditionalGeneration.from_pretrained(
            model, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
        with torch.inference_mode():
            logits = reference(**tokenizer(raw_prompt, return_tensors="pt"), use_cache=False).logits[0, -1]
        reference_logprobs = logits.float().log_softmax(dim=-1)
        del reference

    async def run():
        ray.init(address="local", include_dashboard=False, num_cpus=4)
        driver = Driver()
        try:
            config = ModelConfig(
                model=str(model),
                tensor_parallel_size=int(os.environ.get("ARCTIC_TEST_MODEL_TP", "1")),
                max_model_len=512,
                max_num_seqs=4,
                gpu_memory_utilization=float(os.environ.get("ARCTIC_TEST_GPU_MEMORY_UTILIZATION", "0.5")),
                trust_remote_code=False,
            )
            await asyncio.wait_for(driver.initialize(config, model_id="muse", num_replicas=1), 300)
            assert await driver.get_chat_support("muse") == {"chat_prompt": True, "thinking_optional": False}

            [result] = await driver.generate(
                raw_prompt, {"temperature": 0.0, "max_tokens": 8, "logprobs": 1}, model_id="muse"
            )
            assert 0 < len(result["token_ids"]) <= 8
            if reference_logprobs is not None:
                token = result["token_ids"][0]
                observed = result["logprobs"][0][token]["logprob"]
                # BF16 eager and fused matmuls round differently.
                torch.testing.assert_close(
                    torch.tensor(observed), reference_logprobs[token], rtol=0, atol=5e-3
                )

            messages = [{"role": "user", "content": "Hello"}]
            prompt = ChatPrompt(messages, reasoning_effort="high")
            events = [
                event async for event in driver.stream_generate(
                    "muse", uuid4().hex, prompt, {"temperature": 0.0, "max_tokens": 8}
                )
            ]
            assert events[-1]["type"] == "completed", events
            [usage] = [event for event in events if event["type"] == "usage"]
            expected = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, reasoning_effort="high"
            )
            expected = expected["input_ids"] if hasattr(expected, "keys") else expected
            assert usage["prompt_tokens"] == len(expected)
            assert 0 < usage["completion_tokens"] <= 8

            modalities = await driver.media_modalities("muse")
            assert modalities["image"] == tokenizer.convert_tokens_to_ids("<|patch|>")
            if os.environ.get("ARCTIC_TEST_MUSE_REQUIRE_VIDEO") == "1":
                assert "video" in modalities
            if "video" in modalities:
                assert modalities["video"] == tokenizer.convert_tokens_to_ids("<|video|>")
            image = io.BytesIO()
            Image.new("RGB", (56, 56), color="red").save(image, format="PNG")
            image_messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "Describe the image."}],
            }]
            image_tokens = tokenizer.apply_chat_template(image_messages, add_generation_prompt=True, tokenize=True)
            image_tokens = image_tokens["input_ids"] if hasattr(image_tokens, "keys") else image_tokens
            [result] = await driver.generate(
                {"prompt_token_ids": image_tokens, "multi_modal_data": {"image": image.getvalue()}},
                {"temperature": 0.0, "max_tokens": 2},
                model_id="muse",
            )
            assert 0 < len(result["token_ids"]) <= 2
            assert len(result["prompt_token_ids"]) > len(image_tokens)

            if "video" in modalities:
                video_messages = [{
                    "role": "user",
                    "content": [{"type": "video"}, {"type": "text", "text": "Describe the video."}],
                }]
                video_tokens = tokenizer.apply_chat_template(video_messages, add_generation_prompt=True, tokenize=True)
                video_tokens = video_tokens["input_ids"] if hasattr(video_tokens, "keys") else video_tokens
                [result] = await driver.generate(
                    {
                        "prompt_token_ids": video_tokens,
                        "multi_modal_data": {"video": base64.b64decode("".join(_PROBE_VIDEO_B64))},
                    },
                    {"temperature": 0.0, "max_tokens": 2},
                    model_id="muse",
                )
                assert 0 < len(result["token_ids"]) <= 2
                assert len(result["prompt_token_ids"]) > len(video_tokens)
        finally:
            try:
                await asyncio.wait_for(driver.shutdown(), 60)
            finally:
                ray.shutdown()

    asyncio.run(run())
