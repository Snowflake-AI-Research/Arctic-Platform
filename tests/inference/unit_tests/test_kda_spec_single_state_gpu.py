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

"""Compare V2 speculative decoding with and without single-state KDA on CUDA."""

import json
import sys
from pathlib import Path

import pytest
import torch

from arctic_platform.testing_utils import (
    TestCasePlus, execute_subprocess_async, require_torch_gpu, tiny_glm5_next_config, torch_assert_close,
)


@require_torch_gpu
@pytest.mark.vllm
class TestKDASingleStateGPU(TestCasePlus):
    def test_speculative_decode_matches_native(self):
        if torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("FlashMLA sparse requires Hopper or Blackwell GPUs")
        root = Path(self.get_auto_remove_tmp_dir())
        model_dir = root / "model"
        model_dir.mkdir()
        config = tiny_glm5_next_config().to_dict()
        config["architectures"] = ["Glm5NextForCausalLM"]
        config["text_config"].update({
            "vocab_size": 128, "hidden_size": 512, "intermediate_size": 1024,
            "moe_intermediate_size": 256, "num_hidden_layers": 4, "num_attention_heads": 64,
            "num_key_value_heads": 64, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "q_lora_rank": 256, "kv_lora_rank": 512, "qk_rope_head_dim": 0,
            "qk_nope_head_dim": 256, "v_head_dim": 256, "index_n_heads": 32,
            "index_head_dim": 128, "index_topk": 2048, "index_kpool": 4,
            "max_position_embeddings": 1536,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"],
            "mlp_layer_types": ["dense"] * 4, "hc_mult": 4, "mhc": True, "mla_use_nope": True,
            "indexer_rope_interleave": True, "index_kpool_compress": True,
            "index_share_for_mtp_iteration": True, "num_nextn_predict_layers": 1,
            "scoring_func": "sigmoid", "topk_method": "noaux_tc", "first_k_dense_replace": 3,
            "linear_attn_config": {"num_heads": 8, "head_dim": 128, "short_conv_kernel_size": 4,
                                   "gate_lower_bound": -5.0, "kda_layers": [0, 1, 2], "full_attn_layers": [3]},
        })
        (model_dir / "config.json").write_text(json.dumps(config))
        env = {k: v for k, v in self.get_env().items()
               if not (k.startswith("VLLM_") and ("_PORT" in k or "_SERVICE_" in k))}
        env.update(VLLM_PLUGINS="arctic_inference", ARCTIC_INFERENCE_ENABLED="0", HF_HUB_OFFLINE="1",
                   VLLM_WORKER_MULTIPROC_METHOD="spawn")
        worker = Path(__file__).with_name("kda_spec_single_state_gpu_worker.py")
        results = {}
        for mode in ("disabled", "enabled", "graph"):
            output = root / f"{mode}.json"
            execute_subprocess_async([sys.executable, str(worker), str(model_dir), str(output), mode],
                                     env=env, timeout=900)
            results[mode] = json.loads(output.read_text())
        for mode, result in results.items():
            metrics = result["metrics"]
            self.assertGreater(metrics["vllm:spec_decode_num_draft_tokens"],
                               metrics["vllm:spec_decode_num_accepted_tokens"])
            self.assertGreater(metrics["vllm:spec_decode_num_accepted_tokens"], 0)
            probe = result["probe"][0]
            self.assertEqual(probe["runner"], "vllm.v1.worker.gpu.model_runner")
            self.assertTrue(probe["groups"])
            self.assertTrue(all(value == (3 if mode == "disabled" else 0)
                                for group in probe["groups"] for value in group))
            if mode != "disabled":
                self.assertGreater(probe["replays"], 0)
            if mode == "graph":
                self.assertGreater(probe["graph_replays"], 0)
            self.assertGreater(result["second"][0]["cached_tokens"], 0)
            for phase in ("first", "second"):
                for native, actual in zip(results["disabled"][phase], result[phase], strict=True):
                    self.assertEqual(actual["tokens"], native["tokens"])
                    self.assertEqual(actual["cached_tokens"], native["cached_tokens"])
                    # Separate BF16 engine runs can differ by a rounding step.
                    torch_assert_close(torch.tensor(actual["logprobs"]), torch.tensor(native["logprobs"]),
                                       rtol=0, atol=1e-3)
