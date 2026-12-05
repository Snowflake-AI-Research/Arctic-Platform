"""Opt-in Qwen4 sampling and hybrid prefix-cache regression."""

import asyncio
import os
from pathlib import Path

import pytest

from arctic_platform.testing_utils import require_torch_gpu

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.vllm,
    pytest.mark.skipif(os.environ.get("ARCTIC_RUN_GPU_TESTS") != "1", reason="GPU tests are opt-in"),
]


@require_torch_gpu
def test_qwen4_sampling_and_decoded_prefix_reuse():
    from arctic_platform.inference.server.config import ModelConfig
    from arctic_platform.inference.server.worker import InferenceWorker
    import torch

    model = os.environ.get("ARCTIC_QWEN4_MODEL_PATH")
    assert model and Path(model).is_absolute() and Path(model).is_dir()
    assert torch.cuda.device_count() >= 2
    assert os.environ.get("ARCTIC_INFERENCE_ENABLED", "0") == "0"

    async def run():
        config = ModelConfig(
            model=model, tensor_parallel_size=2, max_model_len=4096, max_num_seqs=4,
            gpu_memory_utilization=0.6,
            extra_engine_kwargs={
                "enforce_eager": True, "enable_prefix_caching": True, "max_num_batched_tokens": 1024,
                "kv_cache_memory_bytes": 1024**3, "limit_mm_per_prompt": {"image": 0, "video": 0},
            },
        )
        worker = InferenceWorker.__ray_metadata__.modified_class()
        try:
            await worker.initialize(config.to_engine_kwargs(), model_id="qwen4-test")
            sampled = {"temperature": 0.8, "top_p": 0.9, "seed": 123, "max_tokens": 12, "logprobs": 3}
            first_sample = await worker.generate([100, 101, 102, 103], sampled)
            second_sample = await worker.generate([100, 101, 102, 103], sampled)
            assert first_sample["token_ids"] == second_sample["token_ids"]
            assert first_sample["logprobs"] == second_sample["logprobs"]
            dense = await worker.generate([100, 101, 102, 103], {
                "temperature": 0, "max_tokens": 1, "prompt_logprobs": 2, "dss_prompt_logprobs_format": "dense",
            })
            assert "prompt_logprobs_dense" in dense

            prompt = ([100, 101, 102, 103, 104, 105, 106] * 300)[:2050]
            first = await worker.generate(prompt, {"temperature": 0, "max_tokens": 192, "ignore_eos": True})
            continuation = prompt + first["token_ids"][:150]
            params = {"temperature": 0, "max_tokens": 24, "ignore_eos": True}
            cached = await worker.generate(continuation, params)
            assert cached["prefix_cache_len"] >= 2176
            assert cached["token_ids"] == first["token_ids"][150:174]
            for i in range(12):
                await worker.generate([1000 + i] + prompt[:1700], {
                    "temperature": 0, "max_tokens": 4, "ignore_eos": True,
                })
            after_churn = await worker.generate(continuation, params)
            assert after_churn["token_ids"] == cached["token_ids"]
            assert await worker.llm.reset_prefix_cache()
            fresh = await worker.generate(continuation, params)
            assert fresh["prefix_cache_len"] == 0
            assert fresh["token_ids"] == cached["token_ids"]
        finally:
            worker.shutdown()

    asyncio.run(run())
