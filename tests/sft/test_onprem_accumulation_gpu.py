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

import sys
from pathlib import Path

import pytest

from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import execute_subprocess_async
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import reserve_free_port


@require_torch_gpu
@pytest.mark.gpu_serial
class TestOnpremAccumulationGPU(TestCasePlus):
    def test_microbatch_split_matches_full_batch(self):
        env = self.get_env()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["WANDB_MODE"] = "disabled"
        env["MASTER_PORT"] = str(reserve_free_port(get_unique_port_number() + 1, span=7))
        root = self.get_auto_remove_tmp_dir()
        result = execute_subprocess_async([sys.executable, __file__, "--parity", str(root)], env=env, timeout=600)
        self.assertIn("ONPREM_MICROBATCH_PARITY_PASS", "\n".join(result.stdout))


def _parity(root):
    import ray
    import torch
    from transformers import Qwen3Config
    from transformers import Qwen3ForCausalLM

    from arctic_platform.client import ArcticSFTClient
    from arctic_platform.client import ArcticSFTClientConfig
    from arctic_platform.client import TrainingConfig
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.common.training_settings import MicroBatchSpec
    from arctic_platform.testing_utils import set_seed
    from arctic_platform.testing_utils import torch_assert_close

    root = Path(root)
    model_dir = root / "model"
    set_seed(3)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=32,
            tie_word_embeddings=False,
        )
    ).save_pretrained(model_dir)
    ray.init(num_gpus=1, num_cpus=8, include_dashboard=False, _temp_dir=str(root / "ray"), log_to_driver=True)
    inputs = torch.tensor([[1, 4, 7, 8, 2, 0], [1, 3, 9, 5, 6, 2]])
    labels = inputs.clone()
    labels[0, -1] = -100
    batch = {
        "batch": {"input_ids": inputs, "attention_mask": (inputs != 0).long(), "labels": labels},
        "meta": {"pad_token_id": 0},
        "processing": {"loss_fn": "sft_ce"},
    }
    observations = []
    try:
        for count in (1, 2):
            config = ArcticSFTClientConfig(
                model_name=str(model_dir),
                dtype="float32",
                seed=7,
                training_gpus=1,
                max_seq_len=32,
                training=TrainingConfig(
                    checkpoint_path=str(root / f"ckpt-{count}"),
                    optimizer=OptimizerSettings(name="torch_adamw", fused=False, lr=0.001),
                    gradient_clipping=0.0,
                    fp32_masters=True,
                    mb_spec=MicroBatchSpec(num_micro_batches=count),
                    ds_config={"zero_allow_untested_optimizer": True, "zero_optimization": {"stage": 2}},
                    attn_implementation="sdpa",
                    activation_checkpointing=False,
                ),
            )
            client = ArcticSFTClient(config)
            try:
                observations.append([client.train_step(batch)["metrics"] for _ in range(2)])
            finally:
                client.shutdown()
    finally:
        ray.shutdown()

    for index in range(2):
        for key in ("loss", "grad_norm"):
            actual = torch.as_tensor(observations[1][index][key])
            expected = torch.as_tensor(observations[0][index][key])
            # The GEMMs use different batch shapes after splitting.
            torch_assert_close(actual, expected, rtol=0, atol=1e-5)
    print("ONPREM_MICROBATCH_PARITY_PASS", flush=True)


if __name__ == "__main__" and "--parity" in sys.argv:
    _parity(sys.argv[-1])
