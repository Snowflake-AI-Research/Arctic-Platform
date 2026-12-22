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

"""Offline worker for the sparse MLA speculative verification test."""

import json
import sys

from vllm import LLM, SamplingParams
from vllm.plugins import load_general_plugins


class VerifyProbe:
    def install_verify_probe(self):
        from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonMetadataBuilder
        from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute

        original = SparseMLACommonMetadataBuilder.build
        counts = {"verify": 0, "unsafe": 0, "overbound": 0}
        self._verify_probe_counts = counts

        def build(builder, common_prefix_len, common_attn_metadata, fast_build=False):
            metadata = original(builder, common_prefix_len, common_attn_metadata, fast_build)
            phase = common_attn_metadata.is_prefilling
            if metadata.prefill is not None and phase is not None:
                rows = slice(metadata.num_decodes, metadata.num_decodes + metadata.num_prefills)
                if not phase[rows].all():
                    counts["verify"] += 1
                    excess = (common_attn_metadata.seq_lens_cpu_upper_bound[rows]
                              - common_attn_metadata.seq_lens[rows].cpu())
                    counts["overbound"] += int((excess > 0).any())
                    if (metadata.prefill.route != SparseMLAPrefillRoute.SPARSE_MQA
                            or metadata.prefill.topk_mask_workspace is not None):
                        counts["unsafe"] += 1
            return metadata

        SparseMLACommonMetadataBuilder.build = build

    def verify_probe_results(self):
        return {**self._verify_probe_counts, "runner": type(self.model_runner).__module__}


def main():
    model_dir, output, mode = sys.argv[1:]
    load_general_plugins()
    options = {"attention_config": {"sparse_mla_force_mqa": True}} if mode == "forced" else {}
    llm = LLM(
        model=model_dir, skip_tokenizer_init=True, load_format="dummy", dtype="bfloat16", seed=17,
        max_model_len=384, max_num_seqs=2, max_num_batched_tokens=384, gpu_memory_utilization=0.08,
        enforce_eager=True, enable_prefix_caching=False, tensor_parallel_size=2,
        decode_context_parallel_size=2, cp_kv_cache_interleave_size=4,
        distributed_executor_backend="mp", async_scheduling=True, disable_log_stats=False,
        worker_extension_cls="tests.inference.unit_tests.sparse_mla_verify_gpu_worker.VerifyProbe",
        speculative_config={"method": "ngram", "num_speculative_tokens": 3,
                            "prompt_lookup_min": 1, "prompt_lookup_max": 3},
        **options,
    )
    llm.collective_rpc("install_verify_probe")
    prompts = [{"prompt_token_ids": list(range(2, 126)) * 2},
               {"prompt_token_ids": list(range(3, 125)) * 2}]
    params = SamplingParams(temperature=0.8, seed=17, max_tokens=24, logprobs=1, ignore_eos=True)
    outputs = llm.generate(prompts, params, use_tqdm=False)
    rows = [{"tokens": list(r.outputs[0].token_ids),
             "logprobs": [probs[token].logprob for token, probs in zip(r.outputs[0].token_ids, r.outputs[0].logprobs)]}
            for r in outputs]
    metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics() if "spec_decode_num_" in m.name}
    with open(output, "w") as f:
        json.dump({"rows": rows, "probe": llm.collective_rpc("verify_probe_results"), "metrics": metrics}, f)
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
