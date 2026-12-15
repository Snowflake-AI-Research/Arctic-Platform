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

"""Compare native and packed KV pages on a reduced GLM-shaped V2 engine."""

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
class TestPackedKVPagesGPU(TestCasePlus):
    def test_tp8_dcp8_prefix_cache_matches_native(self):
        if torch.cuda.device_count() < 8:
            self.skipTest("TP8/DCP8 requires eight GPUs")
        if any(torch.cuda.get_device_capability(i)[0] not in (9, 10) for i in range(8)):
            self.skipTest("FlashMLA sparse requires Hopper or Blackwell GPUs")
        root = Path(self.get_auto_remove_tmp_dir())
        model_dir = root / "model"
        model_dir.mkdir()
        config = tiny_glm5_next_config().to_dict()
        config["architectures"] = ["Glm5NextForCausalLM"]
        text = config["text_config"]
        attn_layers = [i for i in range(45) if i % 4 == 3]
        kda_layers = [i for i in range(45) if i not in attn_layers]
        text.update({
            "vocab_size": 128, "hidden_size": 512, "intermediate_size": 1024,
            "moe_intermediate_size": 256, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "num_hidden_layers": 45, "num_attention_heads": 64, "num_key_value_heads": 64,
            "q_lora_rank": 256, "kv_lora_rank": 512, "qk_rope_head_dim": 0,
            "qk_nope_head_dim": 256, "qk_head_dim": 256, "v_head_dim": 256,
            "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048, "index_kpool": 4,
            "indexer_types": ["full"] * 45, "indexer_rope_interleave": True,
            "index_kpool_compress": True, "max_position_embeddings": 65536,
            "layer_types": ["deepseek_sparse_attention" if i in attn_layers else "linear_attention" for i in range(45)],
            "mlp_layer_types": ["dense"] * 45, "hc_mult": 4, "mhc": True, "mla_use_nope": True,
            "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4,
                                   "gate_lower_bound": -5.0, "kda_layers": kda_layers,
                                   "full_attn_layers": attn_layers},
        })
        (model_dir / "config.json").write_text(json.dumps(config))
        env = {k: v for k, v in self.get_env().items()
               if not (k.startswith("VLLM_") and ("_PORT" in k or "_SERVICE_" in k))}
        env.update(VLLM_PLUGINS="arctic_inference", ARCTIC_INFERENCE_ENABLED="0", HF_HUB_OFFLINE="1",
                   VLLM_WORKER_MULTIPROC_METHOD="spawn")
        worker = Path(__file__).with_name("packed_kv_pages_gpu_worker.py")
        results = {}
        for mode in ("disabled", "enabled", "graph"):
            output = root / f"{mode}.json"
            execute_subprocess_async([sys.executable, str(worker), str(model_dir), str(output), mode],
                                     env=env, timeout=900)
            results[mode] = json.loads(output.read_text())
        for mode in ("enabled", "graph"):
            for native, packed in zip(results["disabled"]["probe"], results[mode]["probe"], strict=True):
                self.assertEqual(native["runner"], "vllm.v1.worker.gpu.model_runner")
                self.assertEqual(packed["runner"], native["runner"])
                native_mamba = [g for g in native["groups"] if g["kind"] == "MambaSpec"]
                packed_mamba = [g for g in packed["groups"] if g["kind"] == "MambaSpec"]
                self.assertEqual((len(native_mamba), len(packed_mamba)), (4, 3))
                self.assertTrue(all(padded == real for g in packed_mamba for padded, real in g["sizes"]))
                self.assertEqual([g for g in native["groups"] if g["kind"] != "MambaSpec"],
                                 [g for g in packed["groups"] if g["kind"] != "MambaSpec"])
                if mode == "graph":
                    self.assertGreater(packed["graph_replays"], 0)
            for turn in ("first", "second"):
                native, packed = results["disabled"][turn], results[mode][turn]
                self.assertEqual(native["tokens"], packed["tokens"])
                self.assertEqual(native["cached_tokens"], packed["cached_tokens"])
                # Separate BF16 engine runs can differ by a rounding step.
                torch_assert_close(torch.tensor(packed["logprobs"]), torch.tensor(native["logprobs"]),
                                   rtol=0, atol=1e-3)
            self.assertGreater(results[mode]["second"]["cached_tokens"], 0)
