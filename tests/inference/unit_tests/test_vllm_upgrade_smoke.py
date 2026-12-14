"""Single-GPU generation parity and sleep/wake across plugin configurations."""

import json
import sys
import uuid
from pathlib import Path

import pytest
import torch

from arctic_platform.testing_utils import (
    TestCasePlus,
    execute_subprocess_async,
    require_torch_gpu,
    torch_assert_close,
)


SMOKE = """
import json
import sys
from vllm import LLM, SamplingParams

kwargs = {}
if sys.argv[1] == "suffix":
    kwargs["speculative_config"] = {
        "method": "suffix", "suffix_speculative_tokens": 3,
    }
llm = LLM(
    model="Qwen/Qwen3-0.6B", max_model_len=256, max_num_seqs=4,
    gpu_memory_utilization=0.2, enforce_eager=True, seed=0,
    enable_sleep_mode=True, **kwargs,
)
params = SamplingParams(temperature=0, max_tokens=16, logprobs=3)
def generate():
    results = llm.generate(["The capital of France is", "2 + 2 ="], params)
    return [
        {
            "tokens": list(result.outputs[0].token_ids),
            "logprobs": [
                scores[token].logprob
                for token, scores in zip(
                    result.outputs[0].token_ids, result.outputs[0].logprobs
                )
            ],
        }
        for result in results
    ]
before = generate()
llm.sleep(level=1)
llm.wake_up()
assert generate() == before
with open(sys.argv[2], "w") as file:
    json.dump(before, file)
print("generation and sleep/wake passed")
"""

KVCACHED_SMOKE = """
from vllm import LLM, SamplingParams
from vllm.v1.core.block_pool import ElasticBlockPool

llm = LLM(
    model="Qwen/Qwen3-0.6B", max_model_len=512, max_num_seqs=2,
    gpu_memory_utilization=0.08, enforce_eager=True, enable_prefix_caching=True,
    enable_sleep_mode=True,
)
pool = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool
assert isinstance(pool, ElasticBlockPool)
prompt = "A quiet garden in spring. " * 80
params = SamplingParams(temperature=0, max_tokens=4)
first, = llm.generate([prompt], params)
second, = llm.generate([prompt], params)
assert first.num_cached_tokens == 0 and second.num_cached_tokens > 0
assert first.outputs[0].token_ids == second.outputs[0].token_ids
assert llm.reset_prefix_cache()
third, = llm.generate([prompt], params)
assert third.num_cached_tokens == 0
llm.sleep(level=1)
llm.wake_up()
fourth, = llm.generate([prompt], params)
assert fourth.outputs[0].token_ids == first.outputs[0].token_ids
"""


@pytest.mark.gpu
@require_torch_gpu
class TestVllmUpgradeSmoke(TestCasePlus):
    def test_kvcached_prefix_reuse_and_reset(self):
        env = self.get_env()
        env.update({
            "VLLM_PLUGINS": "arctic_inference",
            "ARCTIC_INFERENCE_ENABLED": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "ENABLE_KVCACHED": "1",
            "KVCACHED_AUTOPATCH": "1",
            "KVCACHED_IPC_NAME": f"ap_smoke_{uuid.uuid4().hex}",
            "KVCACHED_GPU_UTILIZATION": "0.08",
            "KVCACHED_PAGE_PREALLOC_ENABLED": "false",
        })
        execute_subprocess_async([sys.executable, "-c", KVCACHED_SMOKE], env=env, timeout=300)

    def test_plugin_parity_and_sleep_wake(self):
        output_dir = Path(self.get_auto_remove_tmp_dir())
        outputs = {}
        for mode in ("upstream", "cortex", "suffix"):
            env = self.get_env()
            env.pop("ARCTIC_FP32_LM_HEAD", None)
            env["VLLM_PLUGINS"] = "" if mode == "upstream" else "arctic_inference"
            env["ARCTIC_INFERENCE_ENABLED"] = "1" if mode == "suffix" else "0"
            output = output_dir / f"{mode}.json"
            execute_subprocess_async(
                [sys.executable, "-c", SMOKE, mode, str(output)],
                env=env, timeout=300,
            )
            outputs[mode] = json.loads(output.read_text())

        self.assertEqual(outputs["upstream"], outputs["cortex"])
        for baseline, suffix in zip(outputs["upstream"], outputs["suffix"]):
            self.assertEqual(baseline["tokens"], suffix["tokens"])
            # Speculation batches BF16 matmuls differently from single-token decode.
            torch_assert_close(
                torch.tensor(baseline["logprobs"]),
                torch.tensor(suffix["logprobs"]), rtol=0, atol=2e-6,
            )
