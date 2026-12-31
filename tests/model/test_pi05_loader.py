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
"""CPU tests of the ``pi05`` loader on tiny random ``PI05Config`` models.

Config resolution against ``lerobot/pi05_base`` (rev 22c30e5b), the weight rename of a LeRobot checkpoint, spec
refusals, the training forward against the stock one, gradient checkpointing against none, the seeded noise and
timestep draw, LoRA, and the adapter and full-weight exports reloading into a fresh ``PI05ForConditionalGeneration``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re

import pytest
import torch
from safetensors.torch import save_file
from transformers import PI05Config
from transformers import PI05ForConditionalGeneration
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import WeightConverter
from transformers.core_model_loading import rename_source_key

from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model.loaders import pi05 as pi05_loader
from arctic_platform.model.weight_export import PEFT_ADAPTER_DIRNAME
from arctic_platform.model.weight_export import save_hf_pretrained
from arctic_platform.model.weight_export import save_peft_adapters
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal

CHUNK_SIZE = 4
MAX_ACTION_DIM = 6
IMAGE_TOKEN_ID = 299
CAMERAS = 2
TOKENS_PER_IMAGE = 4  # (image_size 16 / patch_size 8) ** 2
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")

# The architecture and objective fields of lerobot/pi05_base's config.json at rev 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0.
PI05_BASE_LEROBOT_CONFIG = {
    "type": "pi05",
    "paligemma_variant": "gemma_2b",
    "action_expert_variant": "gemma_300m",
    "dtype": "float32",
    "chunk_size": 50,
    "n_action_steps": 50,
    "max_action_dim": 32,
    "max_state_dim": 32,
    "num_inference_steps": 10,
    "time_sampling_beta_alpha": 1.5,
    "time_sampling_beta_beta": 1.0,
    "min_period": 0.004,
    "max_period": 4.0,
    "image_resolution": [224, 224],
    "tokenizer_max_length": 200,
}


def tiny_config(**overrides) -> PI05Config:
    """A PI05Config small enough for CPU: 2 VLM layers, 1 SigLIP layer, 2 expert layers, 16x16 images."""
    return PI05Config(
        vlm_config=dict(
            model_type="paligemma",
            text_config=dict(
                model_type="gemma",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                vocab_size=300,
            ),
            vision_config=dict(
                model_type="siglip_vision_model",
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                patch_size=8,
                image_size=16,
                vision_use_head=False,
            ),
            projection_dim=32,
            image_token_id=IMAGE_TOKEN_ID,
        ),
        dit_config=dict(
            model_type="gemma",
            hidden_size=16,
            num_hidden_layers=2,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        ),
        chunk_size=CHUNK_SIZE,
        max_action_dim=MAX_ACTION_DIM,
        **overrides,
    )


def tiny_model(seed: int = 0) -> PI05ForConditionalGeneration:
    """A tiny fp32 model with every weight random (the adaptive norms initialize to zero, which hides paths)."""
    set_seed(seed)
    model = PI05ForConditionalGeneration(tiny_config()).float()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.2 if parameter.ndim > 1 else 0.05)
    return model


def tiny_batch(batch_size: int = 3, seed: int = 1) -> dict[str, torch.Tensor]:
    """Model kwargs of a right-padded batch: two cameras (the last row's second one missing), varied prompt lengths."""
    generator = torch.Generator().manual_seed(seed)
    image_tokens = CAMERAS * TOKENS_PER_IMAGE
    length = image_tokens + 5
    input_ids = torch.randint(0, IMAGE_TOKEN_ID - 1, (batch_size, length), generator=generator)
    input_ids[:, :image_tokens] = IMAGE_TOKEN_ID
    attention_mask = torch.ones(batch_size, length, dtype=torch.long)
    for row in range(1, batch_size):
        attention_mask[row, length - row :] = 0
    pixel_attention_mask = torch.ones(batch_size, CAMERAS, dtype=torch.bool)
    pixel_attention_mask[-1, -1] = False
    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=torch.randn(batch_size, CAMERAS, 3, 16, 16, generator=generator),
        pixel_attention_mask=pixel_attention_mask,
        actions=torch.randn(batch_size, CHUNK_SIZE, MAX_ACTION_DIM, generator=generator),
        noise=torch.randn(batch_size, CHUNK_SIZE, MAX_ACTION_DIM, generator=generator),
        timestep=torch.rand(batch_size, generator=generator),
    )


# Parameters no training loss reaches: the expert reads the VLM's keys and values only, so the last VLM layer's query,
# output projection and MLP, and the VLM's final norm, never touch the loss (as in LeRobot's pi0.5).
UNUSED_PARAMETERS = {
    "model.vlm.language_model.layers.1.self_attn.q_proj.weight",
    "model.vlm.language_model.layers.1.self_attn.o_proj.weight",
    "model.vlm.language_model.layers.1.mlp.gate_proj.weight",
    "model.vlm.language_model.layers.1.mlp.up_proj.weight",
    "model.vlm.language_model.layers.1.mlp.down_proj.weight",
    "model.vlm.language_model.layers.1.post_attention_layernorm.weight",
    "model.vlm.language_model.norm.weight",
}


def training_step(model, batch):
    """Loss, velocity and every parameter gradient of one training forward and backward."""
    model.train()
    model.zero_grad()
    output = model(**batch)
    output.loss.backward()
    grads = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None
    }
    return output, grads


def sample(model, batch):
    """Actions from the flow sampler with a fixed initial noise."""
    model.eval()
    return model.sample_actions(
        input_ids=batch["input_ids"],
        pixel_values=batch["pixel_values"],
        noise=batch["noise"],
        attention_mask=batch["attention_mask"],
        pixel_attention_mask=batch["pixel_attention_mask"],
        num_steps=3,
    )


def to_lerobot_name(name: str) -> str:
    """The LeRobot checkpoint name of a transformers PI05 parameter (inverse of the pi0 rename table)."""
    for prefix, lerobot in (
        ("model.vlm.", "paligemma_with_expert.paligemma.model."),
        ("model.dit.", "paligemma_with_expert.gemma_expert.model."),
        ("embed_action_time.", ""),
    ):
        if name.startswith(prefix):
            return lerobot + name[len(prefix) :]
    return name


def save_lerobot_checkpoint(model, path, lerobot_config: dict | None = None, drop: str | None = None) -> None:
    """``model`` in LeRobot's layout: its names, the VLM embedding stored as the tied lm_head, an expert lm_head."""
    state = {}
    for name, tensor in model.state_dict().items():
        if name == "model.vlm.language_model.embed_tokens.weight":
            state["paligemma_with_expert.paligemma.lm_head.weight"] = tensor.clone()
        elif name != drop:
            state[to_lerobot_name(name)] = tensor.clone()
    vocab = model.config.vlm_config.text_config.vocab_size
    state["paligemma_with_expert.gemma_expert.lm_head.weight"] = torch.randn(
        vocab, model.config.dit_config.hidden_size
    )
    os.makedirs(path, exist_ok=True)
    save_file({name: tensor.contiguous() for name, tensor in state.items()}, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as config_file:
        json.dump(lerobot_config or PI05_BASE_LEROBOT_CONFIG, config_file)


@pytest.fixture
def hf_checkpoint(tmp_path):
    model = tiny_model()
    path = str(tmp_path / "pi05_hf")
    model.save_pretrained(path)
    return path, model


def pi05_spec(path: str, **fields) -> ModelSpec:
    return ModelSpec(model_path_or_name=path, loader="pi05", **{"dtype": "float32", **fields})


# --- config ---


def test_pi05_base_lerobot_config_is_the_default_pi05_config():
    config = pi05_loader.pi05_config_from_lerobot(PI05_BASE_LEROBOT_CONFIG)
    assert config.to_dict() == PI05Config().to_dict()
    text, vision, expert = config.vlm_config.text_config, config.vlm_config.vision_config, config.dit_config
    # gemma_2b and gemma_300m (lerobot policies/pi05 get_gemma_config), and SigLIP so400m/14 at 224.
    assert (text.hidden_size, text.num_hidden_layers, text.intermediate_size) == (2048, 18, 16384)
    assert (text.num_attention_heads, text.num_key_value_heads, text.head_dim) == (8, 1, 256)
    assert (expert.hidden_size, expert.num_hidden_layers, expert.intermediate_size) == (1024, 18, 4096)
    assert (expert.num_attention_heads, expert.num_key_value_heads, expert.head_dim) == (8, 1, 256)
    assert (vision.hidden_size, vision.num_hidden_layers, vision.patch_size, vision.image_size) == (1152, 27, 14, 224)
    assert (config.chunk_size, config.max_action_dim) == (50, 32)


@pytest.mark.parametrize(
    "field, value",
    [
        ("chunk_size", 10),
        ("max_action_dim", 7),
        ("time_sampling_beta_alpha", 1.0),
        ("max_period", 2.0),
        ("paligemma_variant", "gemma_300m"),
        ("action_expert_variant", "gemma_2b"),
        ("image_resolution", [256, 256]),
    ],
)
def test_a_lerobot_config_that_disagrees_with_pi05_config_is_refused(field, value):
    with pytest.raises(ValueError, match=field):
        pi05_loader.pi05_config_from_lerobot({**PI05_BASE_LEROBOT_CONFIG, field: value})


def test_resolve_reads_lerobot_and_transformers_checkpoints_and_refuses_others(tmp_path, hf_checkpoint):
    path, model = hf_checkpoint
    assert pi05_loader.resolve_pi05_config(path).to_dict() == model.config.to_dict()
    lerobot = tmp_path / "lerobot"
    lerobot.mkdir()
    (lerobot / "config.json").write_text(json.dumps(PI05_BASE_LEROBOT_CONFIG))
    assert pi05_loader.resolve_pi05_config(str(lerobot)).to_dict() == PI05Config().to_dict()
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"model_type": "gemma"}))
    with pytest.raises(ValueError, match="not a pi05 checkpoint"):
        pi05_loader.resolve_pi05_config(str(other))


def test_every_pi05_base_weight_lands_on_a_parameter_of_its_shape():
    """The 812 tensors of lerobot/pi05_base (rev 22c30e5b) through transformers' pi0 renames onto PI05Config()."""
    with open(os.path.join(FIXTURES, "pi05_base_weight_shapes.json")) as fixture:
        shapes = json.load(fixture)
    with torch.device("meta"):
        model = PI05ForConditionalGeneration(PI05Config())
    transforms = get_model_conversion_mapping(model)
    renamings = [transform for transform in transforms if not isinstance(transform, WeightConverter)]
    converters = [transform for transform in transforms if isinstance(transform, WeightConverter)]
    state = model.state_dict()
    landed = {}
    for name in shapes:
        target, _ = rename_source_key(name, renamings, converters, model.base_model_prefix, state)
        landed[target] = name
    ignored = [target for target in landed if re.search(r"model\.dit\.embed_tokens", target)]
    assert ignored == ["model.dit.embed_tokens.weight"]  # the expert lm_head, dropped on load
    assert sorted(set(landed) - set(state) - set(ignored)) == []
    assert sorted(set(state) - set(landed)) == []
    assert {target: list(state[target].shape) for target in landed if target in state} == {
        target: shapes[name] for target, name in landed.items() if target in state
    }


# --- weights ---


def test_lerobot_checkpoint_loads_through_the_rename_table(tmp_path):
    source = tiny_model()
    path = str(tmp_path / "lerobot")
    save_lerobot_checkpoint(source, path)
    loaded = pi05_loader.load_pi05_model(path, tiny_config(), dtype=torch.float32, attn_implementation=None)
    expected = source.state_dict()
    assert set(loaded.state_dict()) == set(expected)
    for name, tensor in loaded.state_dict().items():
        torch_assert_equal(tensor, expected[name], msg=name)


def test_a_checkpoint_missing_a_weight_is_refused(tmp_path, caplog):
    path = str(tmp_path / "lerobot")
    save_lerobot_checkpoint(tiny_model(), path, drop="action_out_proj.weight")
    with caplog.at_level(logging.INFO, logger=pi05_loader.__name__):
        with pytest.raises(ValueError, match="missing_keys.*action_out_proj.weight"):
            pi05_loader.load_pi05_model(path, tiny_config(), dtype=torch.float32, attn_implementation=None)
    assert LOAD_LINE.format(missing=1, unexpected="") in caplog.messages


LOAD_LINE = "pi05 loader: resolved=pi05 missing_keys={missing} unexpected_keys=[{unexpected}]"


def test_build_model_logs_and_keeps_its_load_report(hf_checkpoint, caplog):
    path, _ = hf_checkpoint
    with caplog.at_level(logging.INFO, logger=pi05_loader.__name__):
        model = build_model(pi05_spec(path)).model
    assert [message for message in caplog.messages if message.startswith("pi05 loader:")] == [
        LOAD_LINE.format(missing=0, unexpected="")
    ]
    assert model._arctic_load_report == {
        "resolved": "pi05",
        "missing_keys": [],
        "unexpected_keys": [],
        "mismatched_keys": [],
    }


def test_a_lerobot_checkpoint_logs_a_clean_load(tmp_path, caplog):
    # The expert's lm_head in a LeRobot checkpoint is dropped on load, not reported as unexpected.
    path = str(tmp_path / "lerobot")
    save_lerobot_checkpoint(tiny_model(), path)
    with caplog.at_level(logging.INFO, logger=pi05_loader.__name__):
        model = pi05_loader.load_pi05_model(path, tiny_config(), dtype=torch.float32, attn_implementation=None)
    assert LOAD_LINE.format(missing=0, unexpected="") in caplog.messages
    assert model._arctic_load_report["unexpected_keys"] == []


def test_build_model_loads_the_checkpoint_in_the_spec_dtype(hf_checkpoint):
    path, source = hf_checkpoint
    loaded = build_model(pi05_spec(path, dtype="bfloat16"))
    assert loaded.applied_patches == frozenset()
    model = loaded.model
    assert isinstance(model, PI05ForConditionalGeneration)
    assert {parameter.dtype for parameter in model.parameters()} == {torch.bfloat16}
    for name, tensor in model.state_dict().items():
        torch_assert_equal(tensor, source.state_dict()[name].to(torch.bfloat16), msg=name)


# --- spec ---


def test_the_loader_is_selected_by_name_only(hf_checkpoint):
    path, _ = hf_checkpoint
    assert ModelSpec(model_path_or_name=path, loader="pi05").loader == "pi05"


@pytest.mark.parametrize(
    "patches, match",
    [
        ({"liger": True}, "liger"),
        ({"gradient_checkpointing": True, "activation_offload": {}}, "activation_offload"),
        ({"compile": {}}, "compile"),
        ({"tiled_mlp": {"token_chunk_size": 8}}, "tiled_mlp"),
        ({"lm_head": {"fp32": True}}, "lm_head"),
        ({"zorro_train": {}}, "zorro_train"),
        ({"freeze_moe_router": True}, "freeze_moe_router"),
    ],
)
def test_patches_other_than_peft_and_checkpointing_are_refused(hf_checkpoint, patches, match):
    path, _ = hf_checkpoint
    with pytest.raises(ValueError, match=match):
        pi05_spec(path, patches=patches)


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"parallelism": {"sequence_parallel": 2}}, "sequence parallelism"),
        ({"parallelism": {"expert_parallel": 2}}, "expert parallelism"),
        ({"dtype": "float16"}, "dtype"),
        ({"attn_implementation": "flash_attention_2"}, "attn_implementation"),
        ({"patches": {"peft": {"peft_type": "LORA", "task_type": "CAUSAL_LM"}}}, "task_type"),
        ({"patches": {"peft": {"peft_type": "IA3"}}}, "LoRA only"),
        ({"loader_options": {"freeze_vision": True}}, "freeze_vision"),
    ],
)
def test_spec_refusals(hf_checkpoint, fields, match):
    path, _ = hf_checkpoint
    fields = {"dtype": "float32", **fields}
    with pytest.raises(ValueError, match=match):
        ModelSpec(model_path_or_name=path, loader="pi05", **fields)


def test_lora_without_targets_gets_lerobots_targets_and_named_targets_stay(hf_checkpoint):
    path, _ = hf_checkpoint
    spec = pi05_spec(path, patches={"peft": {"peft_type": "LORA", "r": 4}})
    assert spec.patches.peft["target_modules"] == pi05_loader.PI05_DEFAULT_LORA_TARGET_MODULES
    named = pi05_spec(path, patches={"peft": {"peft_type": "LORA", "target_modules": ["q_proj"]}})
    assert named.patches.peft["target_modules"] == ["q_proj"]


# --- training forward ---


def test_training_forward_equals_the_stock_forward():
    stock = tiny_model()
    batch = tiny_batch()
    stock_output, stock_grads = training_step(stock, batch)
    trained = pi05_loader.install_flow_training(copy.deepcopy(stock))
    output, grads = training_step(trained, batch)
    torch_assert_equal(output.loss, stock_output.loss)
    torch_assert_equal(output.logits, stock_output.logits)
    assert set(grads) == set(stock_grads) == {name for name, _ in stock.named_parameters()} - UNUSED_PARAMETERS
    for name, grad in grads.items():
        torch_assert_equal(grad, stock_grads[name], msg=name)
    torch_assert_equal(output[pi05_loader.VELOCITY_TARGET_KEY], batch["noise"] - batch["actions"])
    # The expert read the prefix without growing it: a second forward sees the same prefix.
    torch_assert_equal(training_step(trained, batch)[0].loss, stock_output.loss)


def _attention_calls(model) -> dict[str, int]:
    calls = {}
    for name, module in model.named_modules():
        if name.endswith("self_attn"):
            calls[name] = 0
            module.register_forward_pre_hook(
                lambda _module, _args, name=name: calls.__setitem__(name, calls[name] + 1)
            )
    return calls


@pytest.mark.parametrize("value, recomputed", [(True, {0, 1}), (2, {0})])
def test_gradient_checkpointing_recomputes_layers_and_keeps_loss_and_gradients(value, recomputed):
    stock = tiny_model()
    batch = tiny_batch()
    stock_output, stock_grads = training_step(pi05_loader.install_flow_training(copy.deepcopy(stock)), batch)
    model = pi05_loader.install_flow_training(copy.deepcopy(stock))
    pi05_loader.enable_gradient_checkpointing(model, value)
    calls = _attention_calls(model)
    output, grads = training_step(model, batch)
    # Each checkpointed layer runs twice (forward, then the recompute in backward); the others once.
    assert len(calls) == 5  # 2 Gemma, 1 SigLIP and 2 expert layers
    for name, count in calls.items():
        index = int(re.search(r"\.layers\.(\d+)\.self_attn$", name).group(1))
        assert count == (2 if index in recomputed else 1), name
    # Same math, same order: the recompute reproduces the forward bit for bit on CPU.
    torch_assert_equal(output.loss, stock_output.loss)
    assert set(grads) == set(stock_grads)
    for name, grad in grads.items():
        torch_assert_equal(grad, stock_grads[name], msg=name)


def test_stock_gradient_checkpointing_is_why_the_loader_applies_its_own():
    model = tiny_model()
    model.gradient_checkpointing_enable()
    model.train()
    with pytest.raises(AttributeError, match="get_seq_length"):
        model(**tiny_batch())


def test_build_model_applies_checkpointing_itself(hf_checkpoint):
    path, _ = hf_checkpoint
    loaded = build_model(pi05_spec(path, patches={"gradient_checkpointing": True}))
    assert loaded.applied_patches == frozenset({"gradient_checkpointing"})
    output, grads = training_step(loaded.model, tiny_batch())
    assert torch.isfinite(output.loss)
    assert set(grads) == {name for name, _ in loaded.model.named_parameters()} - UNUSED_PARAMETERS


# --- noise and timestep ---


def test_noise_and_timestep_are_drawn_as_the_stock_forward_draws_them():
    # The stock PI05ForConditionalGeneration.forward draws them itself when they are not given (modeling_pi05.py
    # 586-601): from the same RNG state, the loader's draw gives the stock forward's output bit for bit (fp32 model).
    stock = tiny_model()
    model = pi05_loader.install_flow_training(copy.deepcopy(stock))
    batch = {key: value for key, value in tiny_batch().items() if key not in ("noise", "timestep")}
    set_seed(5)
    stock_output = stock(**batch)
    set_seed(5)
    output = model(**batch)
    torch_assert_equal(output.logits, stock_output.logits)
    torch_assert_equal(output.loss, stock_output.loss)
    set_seed(5)
    noise, timestep = pi05_loader.draw_noise_and_timestep(model.config, batch["actions"].shape[0], torch.device("cpu"))
    torch_assert_equal(output[pi05_loader.VELOCITY_TARGET_KEY], noise - batch["actions"])
    torch_assert_equal(stock(**batch, noise=noise, timestep=timestep).logits, stock_output.logits)
    # Beta(1.5, 1) scaled into [0.001, 1.0).
    assert timestep.shape == (3,) and bool(((timestep >= 0.001) & (timestep < 1.0)).all())


def test_a_seeded_draw_repeats_differs_by_seed_and_leaves_the_global_rng():
    model = pi05_loader.install_flow_training(tiny_model())
    batch = {key: value for key, value in tiny_batch().items() if key not in ("noise", "timestep")}
    seed_kwarg = pi05_loader.NOISE_SEED_KWARG
    set_seed(0)
    state = torch.get_rng_state()
    first = model(**batch, **{seed_kwarg: 11})
    assert torch.equal(torch.get_rng_state(), state)
    again = model(**batch, **{seed_kwarg: 11})
    other = model(**batch, **{seed_kwarg: 12})
    key = pi05_loader.VELOCITY_TARGET_KEY
    torch_assert_equal(first[key], again[key])
    torch_assert_equal(first.logits, again.logits)
    assert not torch.equal(first[key], other[key])


def test_a_seed_without_actions_is_refused():
    model = pi05_loader.install_flow_training(tiny_model())
    batch = {key: value for key, value in tiny_batch().items() if key != "actions"}
    with pytest.raises(ValueError, match="needs actions"):
        model(**batch, **{pi05_loader.NOISE_SEED_KWARG: 1})


def test_bf16_model_takes_fp32_actions_and_keeps_an_fp32_target():
    model = pi05_loader.install_flow_training(tiny_model().to(torch.bfloat16))
    batch = tiny_batch()
    output = model(**batch)
    assert output.logits.dtype == torch.bfloat16
    target = output[pi05_loader.VELOCITY_TARGET_KEY]
    assert target.dtype == torch.float32
    torch_assert_equal(target, batch["noise"] - batch["actions"].to(torch.bfloat16).float())


# --- freezing ---


def test_freezing_options_follow_lerobot(hf_checkpoint):
    path, _ = hf_checkpoint

    def trainable(options):
        model = build_model(pi05_spec(path, loader_options=options)).model
        return {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    everything = trainable({})
    vision = trainable({"freeze_vision_encoder": True})
    expert = trainable({"train_expert_only": True})
    assert everything - vision == {name for name in everything if name.startswith("model.vlm.vision_tower.")}
    assert expert == {name for name in everything if not name.startswith("model.vlm.")}


# --- LoRA and export ---


def _lora_model(path, **patches):
    peft = {"peft_type": "LORA", "r": 4, "lora_alpha": 8}
    loaded = build_model(pi05_spec(path, patches={"peft": peft, **patches}))
    with torch.no_grad():  # LoRA B starts at zero; move it so the adapter changes the actions
        for name, parameter in loaded.model.named_parameters():
            if ".lora_B." in name:
                parameter.normal_(0.0, 0.1)
    return loaded


def test_lora_trains_only_adapters_on_lerobots_targets(hf_checkpoint):
    path, _ = hf_checkpoint
    loaded = _lora_model(path, gradient_checkpointing=True)
    assert loaded.applied_patches == frozenset({"gradient_checkpointing", "peft"})
    model = loaded.model
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    adapted = {re.sub(r"^base_model\.model\.|\.lora_[AB]\.default\.weight$", "", name) for name in trainable}
    assert all(".lora_A." in name or ".lora_B." in name for name in trainable)
    assert adapted == {
        "model.dit.layers.0.self_attn.q_proj",
        "model.dit.layers.0.self_attn.v_proj",
        "model.dit.layers.1.self_attn.q_proj",
        "model.dit.layers.1.self_attn.v_proj",
        "embed_action_time.action_in_proj",
        "embed_action_time.time_mlp_in",
        "embed_action_time.time_mlp_out",
        "action_out_proj",
    }
    output, grads = training_step(model, tiny_batch())
    assert set(grads) == trainable and all(bool(grad.abs().sum() > 0) for grad in grads.values())


def test_saved_adapter_reloads_into_a_fresh_model_and_reproduces_actions(hf_checkpoint, tmp_path):
    path, _ = hf_checkpoint
    model = _lora_model(path).model
    batch = tiny_batch()
    actions = sample(model, batch)
    checkpoint = str(tmp_path / "checkpoint")
    save_peft_adapters(model, checkpoint)
    adapter_dir = os.path.join(checkpoint, PEFT_ADAPTER_DIRNAME)
    with open(os.path.join(adapter_dir, "adapter_config.json")) as adapter_config:
        saved = json.load(adapter_config)
    assert saved["peft_type"] == "LORA" and saved["task_type"] is None
    assert saved["target_modules"] == pi05_loader.PI05_DEFAULT_LORA_TARGET_MODULES
    fresh = pi05_loader.load_pi05_adapter(PI05ForConditionalGeneration.from_pretrained(path), adapter_dir)
    torch_assert_equal(sample(fresh, batch), actions)
    assert not any(parameter.requires_grad for parameter in fresh.parameters())
    base_actions = sample(PI05ForConditionalGeneration.from_pretrained(path), batch)
    assert not torch.equal(base_actions, actions)
    # Resuming: the reloaded adapter trains, the base stays frozen.
    trainable = pi05_loader.load_pi05_adapter(
        PI05ForConditionalGeneration.from_pretrained(path), adapter_dir, is_trainable=True
    )
    assert {name for name, parameter in trainable.named_parameters() if parameter.requires_grad} == {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }


def test_stock_peft_reload_drops_the_action_in_proj_adapter(hf_checkpoint, tmp_path):
    """Why load_pi05_adapter exists: peft 0.21.3 renames adapter keys with transformers' pi0 table on load."""
    from peft import PeftModel

    path, _ = hf_checkpoint
    model = _lora_model(path).model
    save_peft_adapters(model, str(tmp_path))
    with pytest.warns(UserWarning, match=r"missing adapter keys.*embed_action_time\.action_in_proj\.lora_A"):
        stock = PeftModel.from_pretrained(
            PI05ForConditionalGeneration.from_pretrained(path), str(tmp_path / "default")
        )
    batch = tiny_batch()
    assert not torch.equal(sample(stock, batch), sample(model, batch))


def test_an_adapter_that_does_not_fit_is_refused(hf_checkpoint, tmp_path):
    path, _ = hf_checkpoint
    model = build_model(
        pi05_spec(path, patches={"peft": {"peft_type": "LORA", "target_modules": ["action_out_proj"]}})
    )
    save_peft_adapters(model.model, str(tmp_path))
    adapter_dir = str(tmp_path / PEFT_ADAPTER_DIRNAME)
    with open(os.path.join(adapter_dir, "adapter_config.json")) as adapter_config:
        config = json.load(adapter_config)
    config["target_modules"] = ["action_out_proj", "time_mlp_in"]
    with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as adapter_config:
        json.dump(config, adapter_config)
    with pytest.raises(ValueError, match="empty.*time_mlp_in"):
        pi05_loader.load_pi05_adapter(PI05ForConditionalGeneration.from_pretrained(path), adapter_dir)


def test_full_checkpoint_reloads_into_a_fresh_model_and_reproduces_actions(hf_checkpoint, tmp_path):
    path, _ = hf_checkpoint
    model = build_model(pi05_spec(path, patches={"gradient_checkpointing": 2})).model
    batch = tiny_batch()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    training_step(model, batch)
    optimizer.step()
    actions = sample(model, batch)
    output_dir = str(tmp_path / "hf")
    save_hf_pretrained(model, output_dir)
    with open(os.path.join(output_dir, "config.json")) as config_file:
        saved = json.load(config_file)
    assert saved["model_type"] == "pi05" and saved["architectures"] == ["PI05ForConditionalGeneration"]
    fresh = PI05ForConditionalGeneration.from_pretrained(output_dir)
    torch_assert_equal(sample(fresh, batch), actions)
    reloaded = build_model(pi05_spec(output_dir)).model
    torch_assert_equal(sample(reloaded, batch), actions)
    assert not torch.equal(sample(PI05ForConditionalGeneration.from_pretrained(path), batch), actions)


def test_sampling_through_the_training_model_matches_the_stock_model():
    stock = tiny_model()
    batch = tiny_batch()
    trained = pi05_loader.install_flow_training(copy.deepcopy(stock))
    torch_assert_equal(sample(trained, batch), sample(stock, batch))
