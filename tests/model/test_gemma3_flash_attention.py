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

# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers import Gemma3Config
from transformers import Gemma3ForConditionalGeneration
from transformers import PreTrainedModel

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loaders.huggingface import load_huggingface
from arctic_platform.testing_utils import require_deepspeed
from arctic_platform.testing_utils import require_flash_attn_3
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close


@pytest.fixture
def gemma3_checkpoint(tmp_path):
    config = Gemma3Config(
        text_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 300,
            "sliding_window": 8,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
        image_token_id=299,
        mm_tokens_per_image=4,
    )
    set_seed(123)
    Gemma3ForConditionalGeneration(config).save_pretrained(tmp_path)
    return str(tmp_path)


def _load(path, attention):
    spec = ModelSpec(model_path_or_name=path, loader="huggingface", attn_implementation=attention)
    return load_huggingface(LoaderContext(spec=spec)).model


@pytest.mark.parametrize("version", [2, 3, 4])
def test_gemma3_flash_uses_text_attention_and_refuses_media(gemma3_checkpoint, monkeypatch, version):
    import transformers.modeling_utils as modeling_utils

    def check_flash(self, flash_attn_version, is_init_check=False):
        if not self._supports_flash_attn:
            raise ValueError("model does not support Flash Attention")
        return True

    monkeypatch.setattr(PreTrainedModel, "_flash_attn_can_dispatch", check_flash)
    monkeypatch.setattr(modeling_utils, "lazy_import_flash_attention", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(
        modeling_utils.FLASH_ATTENTION_COMPATIBILITY_MATRIX[version], "general_availability_check", lambda: True
    )
    model = _load(gemma3_checkpoint, f"flash_attention_{version}")

    assert model.config._attn_implementation == "sdpa"
    assert model.config.text_config._attn_implementation == f"flash_attention_{version}"
    assert model.config.vision_config._attn_implementation == "sdpa"
    for kwargs in (
        {"pixel_values": torch.zeros(1)},
        {"token_type_ids": torch.zeros(1, 1)},
        {"mm_encoder_outputs": {"image": object()}},
    ):
        with pytest.raises(ValueError, match="text-only training"):
            model(input_ids=torch.ones(1, 1, dtype=torch.long), **kwargs)


def test_gemma3_sdpa_keeps_image_inputs(gemma3_checkpoint):
    model = _load(gemma3_checkpoint, "sdpa").eval()
    ids = torch.tensor([[2, 299, 299, 299, 299, 3]])
    with torch.no_grad():
        logits = model(
            input_ids=ids,
            pixel_values=torch.randn(1, 3, 28, 28, dtype=model.dtype),
            token_type_ids=torch.tensor([[0, 1, 1, 1, 1, 0]]),
            use_cache=False,
        ).logits
    assert logits.shape == (1, 6, 300)
    assert torch.isfinite(logits).all()


@require_torch_gpu
@require_flash_attn_3
def test_gemma3_flash_packed_text_and_backward(gemma3_checkpoint):
    model = _load(gemma3_checkpoint, "flash_attention_3").cuda()
    reference = _load(gemma3_checkpoint, "sdpa").cuda()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]], device="cuda")
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], device="cuda")

    with torch.no_grad():
        packed = model(input_ids=ids, position_ids=positions, use_cache=False).logits
        separate = torch.cat(
            [model(input_ids=ids[:, start : start + 4], use_cache=False).logits for start in (0, 4)], dim=1
        )
        reference_logits = reference(input_ids=ids, position_ids=positions, use_cache=False).logits
    torch_assert_close(packed.float(), separate.float(), rtol=0, atol=1e-3)
    torch_assert_close(packed.float(), reference_logits.float(), rtol=0, atol=1e-3)
    loss = model(input_ids=ids, position_ids=positions, use_cache=False).logits.float().square().mean()
    loss.backward()
    reference_loss = reference(input_ids=ids, position_ids=positions, use_cache=False).logits.float().square().mean()
    reference_loss.backward()
    gradient = model.model.language_model.layers[0].self_attn.q_proj.weight.grad
    reference_gradient = reference.model.language_model.layers[0].self_attn.q_proj.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert reference_gradient is not None
    torch_assert_close(gradient.float(), reference_gradient.float(), rtol=0, atol=2e-5)


@require_torch_gpu
@require_flash_attn_3
@require_deepspeed
def test_gemma3_flash_deepspeed_training_step(gemma3_checkpoint, single_rank_group):
    from arctic_platform.common.deepspeed_engine import OptimizerSettings
    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine

    model = _load(gemma3_checkpoint, "flash_attention_3")
    config = build_deepspeed_config(TrainingEngineSpec(dtype="bfloat16", world_size=1, fp32_masters=True))
    engine, _, _ = initialize_training_engine(
        model,
        config,
        optimizer=OptimizerSettings(name="torch_adamw", lr=1e-3),
        ep_size=1,
        mpu=None,
        model_path=gemma3_checkpoint,
        rank=0,
    )
    weight = engine.module.model.language_model.layers[0].self_attn.q_proj.weight
    before = weight.detach().clone()
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]], device=engine.device)
    loss = engine(input_ids=ids, labels=ids, use_cache=False).loss
    engine.backward(loss)
    engine.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, weight)
