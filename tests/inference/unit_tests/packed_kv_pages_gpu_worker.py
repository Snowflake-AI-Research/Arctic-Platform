# Copyright 2026 Snowflake Inc.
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

"""Offline V2 TP8/DCP8 worker for the packed KV cache test."""

import json
import os
import sys

for key in list(os.environ):
    if key.startswith("VLLM_") and ("_PORT" in key or "_SERVICE_" in key):
        del os.environ[key]

from vllm import LLM, SamplingParams  # noqa: E402


class CacheProbe:
    def install_graph_probe(self):
        manager = self.model_runner.cudagraph_manager
        original = manager.run_fullgraph
        self._graph_replays = 0

        def run_graph(desc):
            self._graph_replays += 1
            return original(desc)

        manager.run_fullgraph = run_graph

    def cache_probe(self):
        from vllm.v1.kv_cache_interface import iter_layer_specs

        config = self.model_runner.kv_cache_config
        groups = []
        for group in config.kv_cache_groups:
            specs = list(iter_layer_specs(group.kv_cache_spec))
            groups.append({
                "kind": type(specs[0]).__name__,
                "layers": len(group.layer_names),
                "sizes": sorted({(s.page_size_bytes, s.real_page_size_bytes) for s in specs}),
            })
        return {
            "num_blocks": config.num_blocks,
            "groups": groups,
            "runner": type(self.model_runner).__module__,
            "graph_replays": getattr(self, "_graph_replays", 0),
        }


def main():
    model_dir, out, mode = sys.argv[1:]
    graph = mode == "graph"
    graph_options = {
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]},
        "kernel_config": {"enable_jit_warmup": False, "enable_flashinfer_autotune": False},
    } if graph else {}
    llm = LLM(
        model=model_dir, skip_tokenizer_init=True, load_format="dummy", dtype="bfloat16", seed=17,
        max_model_len=65536, max_num_seqs=1, max_num_batched_tokens=512,
        gpu_memory_utilization=0.07 if graph else 0.05, enforce_eager=not graph, enable_prefix_caching=True,
        tensor_parallel_size=8, decode_context_parallel_size=8, cp_kv_cache_interleave_size=4,
        distributed_executor_backend="mp", additional_config={"arctic_packed_kv_pages": mode != "disabled"},
        worker_extension_cls="tests.inference.unit_tests.packed_kv_pages_gpu_worker.CacheProbe", **graph_options,
    )
    if graph:
        llm.collective_rpc("install_graph_probe")
    prompt = list(range(2, 126)) * 42
    params = SamplingParams(temperature=0, max_tokens=4, logprobs=1, ignore_eos=True)
    first = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
    second = llm.generate([{"prompt_token_ids": prompt + list(range(2, 18))}], params, use_tqdm=False)[0]

    def unpack(req):
        output = req.outputs[0]
        return {
            "tokens": list(output.token_ids),
            "logprobs": [p[t].logprob for t, p in zip(output.token_ids, output.logprobs, strict=True)],
            "cached_tokens": req.num_cached_tokens,
        }

    result = {"probe": llm.collective_rpc("cache_probe"), "first": unpack(first), "second": unpack(second)}
    with open(out, "w") as f:
        json.dump(result, f)
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
