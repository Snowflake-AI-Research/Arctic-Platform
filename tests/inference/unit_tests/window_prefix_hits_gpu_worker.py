# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline V2 TP8/DCP8 worker for the sliding-window prefix-cache test."""

import json
import os
import sys

for key in list(os.environ):
    if key.startswith("VLLM_") and ("_PORT" in key or "_SERVICE_" in key):
        del os.environ[key]

from vllm import LLM, SamplingParams  # noqa: E402


class CacheProbe:
    def cache_probe(self):
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

        groups = []
        for group in self.model_runner.kv_cache_config.kv_cache_groups:
            # vLLM 0.35 names a group's policy by its manager, not by a spec subclass.
            if issubclass(group.manager_cls, SlidingWindowManager):
                groups.append({"kind": group.manager_cls.__name__, "block_size": group.block_size})
        return {"runner": type(self.model_runner).__module__, "windows": groups}


def main():
    model_dir, draft_dir, output, mode = sys.argv[1:]
    llm = LLM(
        model=model_dir, skip_tokenizer_init=True, load_format="dummy", dtype="bfloat16", seed=17,
        max_model_len=65536, max_num_seqs=2, max_num_batched_tokens=512,
        gpu_memory_utilization=0.07, enforce_eager=True, enable_prefix_caching=True,
        prefix_match_unit=640, prefix_cache_retention_interval=None,
        tensor_parallel_size=8, decode_context_parallel_size=8, cp_kv_cache_interleave_size=4,
        distributed_executor_backend="mp",
        speculative_config={"method": "dflash", "model": draft_dir, "num_speculative_tokens": 7,
                            "draft_load_config": {"load_format": "dummy"}},
        additional_config={"arctic_packed_kv_pages": True, "arctic_window_prefix_hits": mode == "enabled"},
        worker_extension_cls="tests.inference.unit_tests.window_prefix_hits_gpu_worker.CacheProbe",
    )
    prompt = list(range(2, 126)) * 42
    sibling = prompt + list(range(2, 18))
    interior_prompt = [127] + prompt[:4480]
    interior_sibling = interior_prompt[:4480] + [1] * 16
    params = SamplingParams(temperature=0, max_tokens=8, logprobs=1, ignore_eos=True)
    results = []
    for ids in (prompt, sibling, interior_prompt, interior_sibling):
        req = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        out = req.outputs[0]
        results.append({
            "tokens": list(out.token_ids),
            "logprobs": [p[t].logprob for t, p in zip(out.token_ids, out.logprobs, strict=True)],
            "cached_tokens": req.num_cached_tokens,
        })
    with open(output, "w") as f:
        json.dump({"probe": llm.collective_rpc("cache_probe"), "results": results}, f)
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
