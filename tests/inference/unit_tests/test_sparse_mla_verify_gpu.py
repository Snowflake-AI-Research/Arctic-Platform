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

"""End-to-end V2 speculative decoding with decode context parallelism."""

import json
import sys
from pathlib import Path

import pytest
import torch
from packaging.version import Version
from vllm import __version__ as vllm_version

from arctic_platform.testing_utils import (
    TestCasePlus, execute_subprocess_async, require_torch_gpu, torch_assert_close,
)


def tiny_glm5_next_config():
    """A four-layer GLM-5.3 (``glm5_next``) config small enough for CPU and single-GPU model tests."""
    import pytest

    pytest.importorskip("transformers.models.glm5_next")
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig

    text = Glm5NextTextConfig(
        vocab_size=32,
        pad_token_id=0,
        eos_token_id=1,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=8,
        kv_lora_rank=4,
        qk_rope_head_dim=0,
        qk_nope_head_dim=4,
        v_head_dim=4,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=4,
        index_kpool=2,
        linear_num_heads=2,
        linear_head_dim=4,
        hc_mult=2,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ],
        mlp_layer_types=["dense", "dense", "dense", "sparse"],
    )
    vision = Glm5NextVisionConfig(
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=16,
        projection_intermediate_size=16,
        image_size=14,
        patch_size=14,
    )
    return Glm5NextConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=2,
        video_token_id=3,
        image_start_token_id=4,
        image_end_token_id=5,
        video_start_token_id=6,
        video_end_token_id=7,
    )


@require_torch_gpu
@pytest.mark.vllm
class TestSparseMLAVerifyGPU(TestCasePlus):
    def test_async_verify_matches_forced_sparse(self):
        if Version(vllm_version) < Version("0.34.0"):
            self.skipTest("ModelRunner V2 requires vLLM 0.34")
        if torch.cuda.device_count() < 2:
            self.skipTest("Decode context parallelism requires two GPUs")
        if any(torch.cuda.get_device_capability(i)[0] not in (9, 10) for i in range(2)):
            self.skipTest("FlashMLA sparse requires Hopper or Blackwell GPUs")
        root = Path(self.get_auto_remove_tmp_dir())
        model_dir = root / "model"
        model_dir.mkdir()
        config = tiny_glm5_next_config().to_dict()
        config["architectures"] = ["Glm5NextForCausalLM"]
        config["text_config"].update({
            "vocab_size": 128, "hidden_size": 512, "intermediate_size": 1024,
            "moe_intermediate_size": 256, "num_hidden_layers": 1, "num_attention_heads": 64,
            "num_key_value_heads": 64, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "q_lora_rank": 256, "kv_lora_rank": 512, "qk_rope_head_dim": 0,
            "qk_nope_head_dim": 256, "v_head_dim": 256, "index_n_heads": 32,
            "index_head_dim": 128, "index_topk": 2048, "index_kpool": 4,
            "max_position_embeddings": 512, "layer_types": ["deepseek_sparse_attention"],
            "mlp_layer_types": ["dense"], "hc_mult": 4, "mhc": True, "mla_use_nope": True,
            "indexer_rope_interleave": True, "index_kpool_compress": True,
            "index_share_for_mtp_iteration": True, "num_nextn_predict_layers": 1,
            "scoring_func": "sigmoid", "topk_method": "noaux_tc", "first_k_dense_replace": 3,
        })
        (model_dir / "config.json").write_text(json.dumps(config))
        env = {k: v for k, v in self.get_env().items()
               if not (k.startswith("VLLM_") and ("_PORT" in k or "_SERVICE_" in k))}
        env.update(VLLM_PLUGINS="", HF_HUB_OFFLINE="1",
                   VLLM_WORKER_MULTIPROC_METHOD="spawn")
        worker = Path(__file__).with_name("sparse_mla_verify_gpu_worker.py")
        results = {}
        for mode in ("forced", "patched"):
            output = root / f"{mode}.json"
            execute_subprocess_async([sys.executable, str(worker), str(model_dir), str(output), mode],
                                     env=env, timeout=900)
            results[mode] = json.loads(output.read_text())
        for result in results.values():
            metrics = result["metrics"]
            self.assertGreater(metrics["vllm:spec_decode_num_draft_tokens"],
                               metrics["vllm:spec_decode_num_accepted_tokens"])
            for rank in result["probe"]:
                self.assertEqual(rank["runner"], "vllm.v1.worker.gpu.model_runner")
                self.assertGreater(rank["verify"], 0)
                self.assertGreater(rank["overbound"], 0)
                self.assertEqual(rank["unsafe"], 0)
        for actual, expected in zip(results["patched"]["rows"], results["forced"]["rows"], strict=True):
            self.assertEqual(actual["tokens"], expected["tokens"])
            # BF16 prefill paths can differ by one rounding step.
            torch_assert_close(torch.tensor(actual["logprobs"]), torch.tensor(expected["logprobs"]),
                               rtol=0, atol=1e-3)
