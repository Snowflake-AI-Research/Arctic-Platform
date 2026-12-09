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

"""Run a synthetic GLM5Next V2 engine for single-state speculative decoding."""

import json
import sys

from vllm import LLM, SamplingParams
from vllm.plugins import load_general_plugins


class KDAProbe:
    def install_probe(self):
        from arctic_platform.inference.vllm import kda_spec_single_state as single

        counts = self._kda_counts = {"replays": 0, "graph_replays": 0}
        original_replay = single._replay_accepted

        def replay(*args, **kwargs):
            counts["replays"] += 1
            return original_replay(*args, **kwargs)

        single._replay_accepted = replay
        manager = self.model_runner.cudagraph_manager
        if manager is not None:
            original_graph = manager.run_fullgraph

            def graph(desc):
                counts["graph_replays"] += 1
                return original_graph(desc)

            manager.run_fullgraph = graph

    def probe(self):
        from vllm.v1.kv_cache_interface import MambaSpec, iter_layer_specs

        groups = []
        for group in self.model_runner.kv_cache_config.kv_cache_groups:
            specs = list(iter_layer_specs(group.kv_cache_spec))
            if specs and isinstance(specs[0], MambaSpec):
                groups.append([spec.num_speculative_blocks for spec in specs])
        return {"runner": type(self.model_runner).__module__, "groups": groups, **self._kda_counts}


def main():
    model_dir, output, mode = sys.argv[1:]
    load_general_plugins()
    graph = mode == "graph"
    options = {"kernel_config": {"enable_jit_warmup": False, "enable_flashinfer_autotune": False}}
    if graph:
        options["compilation_config"] = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [4, 8, 16],
        }
    llm = LLM(
        model=model_dir, skip_tokenizer_init=True, load_format="dummy", dtype="bfloat16", seed=17,
        max_model_len=1536, max_num_seqs=2, max_num_batched_tokens=1024,
        gpu_memory_utilization=0.1, enforce_eager=not graph, enable_prefix_caching=True,
        async_scheduling=True, disable_log_stats=False,
        speculative_config={"method": "ngram", "num_speculative_tokens": 3,
                            "prompt_lookup_min": 1, "prompt_lookup_max": 3},
        additional_config={"arctic_kda_spec_single_state": mode != "disabled"},
        worker_extension_cls="tests.inference.unit_tests.kda_spec_single_state_gpu_worker.KDAProbe", **options,
    )
    llm.collective_rpc("install_probe")
    greedy = SamplingParams(temperature=0, max_tokens=32, logprobs=1, ignore_eos=True)
    random = SamplingParams(temperature=0.8, seed=17, max_tokens=32, logprobs=1, ignore_eos=True)
    prompt = list(range(2, 126)) * 7
    first = llm.generate([{"prompt_token_ids": prompt}, {"prompt_token_ids": prompt + [2, 3, 4]}],
                         [greedy, random], use_tqdm=False)
    second = llm.generate([{"prompt_token_ids": prompt + [5, 6, 7]}], greedy, use_tqdm=False)

    def rows(requests):
        return [{"tokens": list(r.outputs[0].token_ids),
                 "logprobs": [probs[token].logprob for token, probs in
                              zip(r.outputs[0].token_ids, r.outputs[0].logprobs, strict=True)],
                 "cached_tokens": r.num_cached_tokens} for r in requests]

    metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics() if "spec_decode_num_" in m.name}
    with open(output, "w") as f:
        json.dump({"first": rows(first), "second": rows(second),
                   "metrics": metrics, "probe": llm.collective_rpc("probe")}, f)
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
