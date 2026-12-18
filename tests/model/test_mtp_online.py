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
"""CPU tests of MTP online training: head naming, row alignment, packed rows, the loader, and the export."""

from __future__ import annotations

import inspect
import json

import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import load_file
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from arctic_platform.model import ModelSpec
from arctic_platform.model import ParallelismConfig
from arctic_platform.model import Patches
from arctic_platform.model import build_model
from arctic_platform.model.implementations.mtp.online import MTPOnlineModel
from arctic_platform.model.implementations.mtp.online import build_online_model
from arctic_platform.model.implementations.mtp.online import read_native_mtp_tensors
from arctic_platform.model.implementations.mtp.online import row_supervision
from arctic_platform.model.implementations.mtp.qwen35 import Qwen35MTPHead
from arctic_platform.model.implementations.mtp.qwen35 import from_native_name
from arctic_platform.model.implementations.mtp.qwen35 import to_native_name
from arctic_platform.rl.processors.mtp import _supervised_position_weight

VOCAB = 64
HIDDEN = 32

# The 15 tensors a Qwen3.5-family checkpoint carries for its MTP module.
NATIVE_NAMES = sorted(
    [
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        *(
            f"mtp.layers.0.{name}"
            for name in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            )
        ),
    ]
)

# (token ids, platform loss_mask). The mask is prediction aligned: entry i weights the logits at i that predict token
# i + 1, so a response of tokens [A, B] after two prompt tokens is supervised at [0, 1, 1, 0].
PROMPT_THEN_TWO_TOKEN_RESPONSE = ([10, 11, 12, 13], [0, 1, 1, 0])
PROMPT_THEN_THREE_TOKEN_RESPONSE = ([20, 21, 22, 23, 24], [0, 1, 1, 1, 0])
SHORT_ROW = ([30, 31], [1, 1])
UNSUPERVISED_ROW = ([40, 41, 42, 43], [0, 0, 0, 0])


def packed_window(*rows):
    """One ``[1, T]`` window with ``position_ids`` restarting at every row, as the data plane delivers it."""
    ids = [token for row_ids, _ in rows for token in row_ids]
    mask = [weight for _, row_mask in rows for weight in row_mask]
    positions = [position for row_ids, _ in rows for position in range(len(row_ids))]
    return dict(
        input_ids=torch.tensor([ids]),
        position_ids=torch.tensor([positions]),
        loss_mask=torch.tensor([mask], dtype=torch.float32),
    )


def tiny_target_config():
    return Qwen3_5TextConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        vocab_size=VOCAB,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )


@pytest.fixture(autouse=True)
def reference_linear_attention(monkeypatch):
    """Run the tiny target's linear-attention layers with Hugging Face's reference implementation.

    Hugging Face dispatches to flash-linear-attention's Triton kernels whenever that package is importable, and a
    CPU tensor cannot reach them. Unwrapping the dispatchers keeps these CPU tests independent of the environment.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        monkeypatch.setattr(modeling_qwen3_5, name, inspect.unwrap(getattr(modeling_qwen3_5, name)))


@pytest.fixture
def target():
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(tiny_target_config()).eval()


@pytest.fixture
def target_dir(target, tmp_path):
    path = tmp_path / "target"
    target.save_pretrained(path)
    return path


def make_online(target, target_dir, **kwargs):
    options = dict(dtype=torch.float32, attn_implementation="sdpa", init="random", seed=0)
    options.update(kwargs)
    return build_online_model(target, str(target_dir), **options)


@pytest.fixture
def online(target, target_dir):
    return make_online(target, target_dir).train()


def randomize(head, seed=1):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)


# --- row alignment ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prediction_mask, head_weights",
    [
        ([0, 1, 1, 0], [1, 1]),
        ([1, 1, 1, 0], [1, 1]),  # entry 0 predicts token 1, which no head position predicts
        ([0, 0, 1, 1, 0], [0, 1, 1]),
        ([0, 1, 0], [1]),
    ],
)
def test_row_supervision_weights_head_position_t_by_the_mask_entry_that_predicts_token_t_plus_2(
    prediction_mask, head_weights
):
    result = row_supervision(torch.tensor([prediction_mask], dtype=torch.float32))

    assert result.tolist() == [head_weights]


@pytest.mark.parametrize("prediction_mask", [[1, 1], [1], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
def test_a_row_without_a_supervised_head_position_is_dropped(prediction_mask):
    # Too short, nothing supervised, or only tokens a head position cannot predict (token 1) or that have no logits (the last).
    assert row_supervision(torch.tensor([prediction_mask], dtype=torch.float32)) is None


# --- the head ---------------------------------------------------------------------------------------------------


def test_head_tensors_carry_the_checkpoints_native_names():
    head = Qwen35MTPHead(tiny_target_config())

    assert sorted(head.native_state_dict()) == NATIVE_NAMES
    for name in NATIVE_NAMES:
        assert to_native_name(from_native_name(name)) == name
        assert from_native_name(name) in head.state_dict()


def test_head_does_not_own_an_embedding_table():
    head = Qwen35MTPHead(tiny_target_config())

    assert head.backbone.embed_tokens is None
    assert not any("embed_tokens" in name for name in head.state_dict())


def test_head_is_one_full_attention_layer_whatever_the_target_looks_like():
    config = tiny_target_config()
    assert "linear_attention" in config.layer_types

    head = Qwen35MTPHead(config)

    assert len(head.backbone.layers) == 1
    assert head.backbone.config.layer_types == ["full_attention"]
    assert (
        config.num_hidden_layers == 4 and "linear_attention" in config.layer_types
    )  # the target's config is untouched


def test_head_rejects_a_config_that_is_not_a_qwen35_text_config():
    from transformers import Qwen3Config

    with pytest.raises(ValueError, match="qwen3_5_text"):
        Qwen35MTPHead(Qwen3Config(hidden_size=HIDDEN, vocab_size=VOCAB))


def test_load_native_round_trips_and_is_strict():
    source, other = Qwen35MTPHead(tiny_target_config()), Qwen35MTPHead(tiny_target_config())
    randomize(source)

    other.load_native(source.native_state_dict())

    for name, value in source.state_dict().items():
        assert torch.equal(other.state_dict()[name], value)

    tensors = dict(source.native_state_dict())
    dropped = tensors.pop("mtp.fc.weight")
    with pytest.raises(ValueError, match="missing .*mtp.fc.weight"):
        other.load_native(tensors)
    with pytest.raises(ValueError, match="unexpected .*mtp.extra.weight"):
        other.load_native({**source.native_state_dict(), "mtp.extra.weight": dropped})
    with pytest.raises(ValueError, match="has shape"):
        other.load_native({**source.native_state_dict(), "mtp.fc.weight": dropped[:, :-1]})


# --- the objective ----------------------------------------------------------------------------------------------


def explicit_loss(online, ids, prediction_mask):
    """The objective written position by position: head at t reads (h[t], x[t+1]) and is scored on x[t+2]."""
    with torch.no_grad():
        hidden = online.target_hidden(ids)
    head, lm_head = online.head, online.target.get_output_embeddings().weight
    total, count, hits = 0.0, 0, 0
    for t in range(ids.shape[1] - 2):
        if prediction_mask[t + 1] <= 0.5:
            continue
        # Re-run the whole prefix so each position is computed from a causal prefix only.
        embeds = online.target.get_input_embeddings()(ids[:, 1 : t + 2])
        out = head(embeds, hidden[:, : t + 1], torch.arange(1, t + 2)[None])[0, -1]
        logits = (out @ lm_head.T).float()
        total += torch.nn.functional.cross_entropy(logits[None], ids[:, t + 2]).item()
        hits += int(logits.argmax().item() == ids[0, t + 2].item())
        count += 1
    return total, count, hits


@pytest.mark.parametrize("row", [PROMPT_THEN_TWO_TOKEN_RESPONSE, PROMPT_THEN_THREE_TOKEN_RESPONSE])
def test_loss_matches_an_explicit_position_by_position_computation(online, row):
    randomize(online.head)
    window = packed_window(row)

    out = online(**window)

    total, count, hits = explicit_loss(online, window["input_ids"], row[1])
    num, den = out["mtp_terms"]["ce"]
    hit_num, hit_den = out["mtp_terms"]["accuracy"]
    assert den.item() == hit_den.item() == count
    assert num.item() == pytest.approx(total, rel=1e-4)
    assert hit_num.item() == hits
    assert out["loss"].item() == pytest.approx(total / count, rel=1e-4)


def test_head_output_at_a_position_ignores_later_tokens(online):
    randomize(online.head)
    ids = torch.tensor([[10, 11, 12, 13, 14, 15]])
    changed = ids.clone()
    changed[0, 4:] = torch.tensor([50, 51])

    outs = []
    for row in (ids, changed):
        hidden = online.target_hidden(row)
        embeds = online.target.get_input_embeddings()(row[:, 1:5])
        outs.append(online.head(embeds, hidden[:, :4], torch.arange(1, 5)[None]))

    # Head positions 0 and 1 read tokens up to x[2] and states up to h[1]; changing x[4], x[5] must not move them.
    torch.testing.assert_close(outs[0][:, :2], outs[1][:, :2], rtol=0, atol=1e-6)


def test_a_packed_window_pools_its_rows_additively(online):
    randomize(online.head)
    rows = [PROMPT_THEN_TWO_TOKEN_RESPONSE, SHORT_ROW, PROMPT_THEN_THREE_TOKEN_RESPONSE, UNSUPERVISED_ROW]

    pooled = online(**packed_window(*rows))
    separate = [online(**packed_window(row)) for row in rows]

    for name in ("ce", "accuracy"):
        num = sum(out["mtp_terms"][name][0] for out in separate if out["mtp_terms"])
        den = sum(out["mtp_terms"][name][1] for out in separate if out["mtp_terms"])
        assert pooled["mtp_terms"][name][0].item() == pytest.approx(num.item(), rel=1e-5)
        assert pooled["mtp_terms"][name][1].item() == den.item() == 5  # 2 + 3 supervised head positions
    assert pooled["loss"].item() == pytest.approx(pooled["mtp_terms"]["ce"][0].item() / 5, rel=1e-5)


def test_the_processor_weighs_a_window_by_the_positions_the_model_trains(online):
    window = packed_window(PROMPT_THEN_TWO_TOKEN_RESPONSE, SHORT_ROW, PROMPT_THEN_THREE_TOKEN_RESPONSE)

    weight = _supervised_position_weight(window)

    assert weight == online(**window)["mtp_terms"]["ce"][1].item()


def test_chunking_the_projection_does_not_change_loss_or_gradients(target, target_dir):
    window = packed_window(PROMPT_THEN_THREE_TOKEN_RESPONSE, PROMPT_THEN_TWO_TOKEN_RESPONSE)
    results = []
    for chunk in (1, 3, 4096):
        model = make_online(target, target_dir, objective_chunk_tokens=chunk).train()
        randomize(model.head)
        out = model(**window)
        out["loss"].backward()
        results.append((out["loss"].item(), [p.grad.clone() for p in model.head.parameters()]))

    for loss, grads in results[1:]:
        assert loss == pytest.approx(results[0][0], rel=1e-6)
        for got, want in zip(grads, results[0][1]):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-7)


def test_only_the_head_receives_gradients_and_the_target_stays_in_eval(online):
    randomize(online.head)

    out = online(**packed_window(PROMPT_THEN_THREE_TOKEN_RESPONSE))
    out["loss"].backward()

    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in online.head.parameters() if p.requires_grad)
    assert all(p.grad is None for p in online.target.parameters())
    online.train()
    assert not online.target.training and online.head.training


def test_a_window_without_a_trainable_row_returns_a_zero_that_stays_connected_to_the_head(online):
    out = online(**packed_window(SHORT_ROW, UNSUPERVISED_ROW))

    assert out["loss"].item() == 0.0 and out["mtp_terms"] == {}
    out["loss"].backward()  # every rank still takes part in the backward pass
    assert all(p.grad is not None for p in online.head.parameters())


def test_forward_requires_a_loss_mask(online):
    with pytest.raises(ValueError, match="loss_mask"):
        online(torch.tensor([[1, 2, 3]]))


def test_the_projection_reads_the_targets_lm_head_and_the_head_has_none(online):
    assert not any("lm_head" in name for name, _ in online.head.named_parameters())
    assert online.target.get_output_embeddings().weight.requires_grad is False


# --- export and native initialisation -------------------------------------------------------------------------


def test_save_pretrained_writes_native_tensors_and_the_targets_config(online, target_dir, tmp_path):
    randomize(online.head)

    online.save_pretrained(tmp_path / "export")

    exported = load_file(tmp_path / "export" / "model.safetensors")
    assert sorted(exported) == NATIVE_NAMES
    assert (tmp_path / "export" / "config.json").read_text() == (target_dir / "config.json").read_text()
    for name, value in online.head.native_state_dict().items():
        assert torch.equal(exported[name], value)


def test_save_pretrained_exports_the_state_dict_the_worker_gathers_in_the_heads_dtype(target, target_dir, tmp_path):
    online = make_online(target, target_dir, dtype=torch.bfloat16)
    consolidated = {key: value.float() + 0.5 for key, value in online.state_dict().items()}

    online.save_pretrained(tmp_path, state_dict=consolidated, safe_serialization=True)

    exported = load_file(tmp_path / "model.safetensors")
    assert sorted(exported) == NATIVE_NAMES
    assert all(value.dtype == torch.bfloat16 for value in exported.values())
    expected = consolidated["head.fc.weight"].to(torch.bfloat16)
    assert torch.equal(exported["mtp.fc.weight"], expected)  # the gathered values, not the live parameters
    assert not torch.equal(exported["mtp.fc.weight"], online.head.fc.weight)


def test_save_pretrained_rejects_a_state_dict_that_lacks_head_entries(online, tmp_path):
    truncated = {k: v for k, v in online.state_dict().items() if k != "head.fc.weight"}

    with pytest.raises(ValueError, match="lacks head entries"):
        online.save_pretrained(tmp_path, state_dict=truncated)


def test_an_export_warm_starts_a_new_head(online, target, target_dir, tmp_path):
    randomize(online.head)
    online.save_pretrained(tmp_path / "export")

    restarted = make_online(target, target_dir, init="native", init_from=str(tmp_path / "export"))

    for name, value in online.head.state_dict().items():
        assert torch.equal(restarted.head.state_dict()[name], value)


def add_native_tensors(directory, head, name="model.safetensors"):
    tensors = load_file(directory / name)
    tensors.update(head.native_state_dict())
    save_file(tensors, str(directory / name), metadata={"format": "pt"})


def test_native_init_reads_the_mtp_tensors_of_the_target_checkpoint(target, target_dir):
    reference = Qwen35MTPHead(tiny_target_config())
    randomize(reference)
    add_native_tensors(target_dir, reference)

    online = make_online(target, target_dir, init="native")

    for name, value in reference.state_dict().items():
        assert torch.equal(online.head.state_dict()[name], value)


def test_native_init_without_mtp_tensors_says_how_to_proceed(target, target_dir):
    with pytest.raises(ValueError, match="init_from.*init.*random"):
        make_online(target, target_dir, init="native")


def test_init_from_overrides_the_target_checkpoint(target, target_dir, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    reference = Qwen35MTPHead(tiny_target_config())
    randomize(reference)
    save_file(reference.native_state_dict(), str(base / "model.safetensors"))

    online = make_online(target, target_dir, init="native", init_from=str(base))

    assert torch.equal(online.head.fc.weight, reference.fc.weight)


def test_read_native_mtp_tensors_reads_only_the_shards_that_hold_them(tmp_path):
    reference = Qwen35MTPHead(tiny_target_config())
    save_file({"model.layers.0.weight": torch.zeros(2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file(reference.native_state_dict(), str(tmp_path / "model-00002-of-00002.safetensors"))
    weight_map = {"model.layers.0.weight": "model-00001-of-00002.safetensors"}
    weight_map.update({name: "model-00002-of-00002.safetensors" for name in reference.native_state_dict()})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"not a safetensors file")  # never opened

    assert sorted(read_native_mtp_tensors(str(tmp_path))) == NATIVE_NAMES


def test_read_native_mtp_tensors_is_empty_for_a_checkpoint_without_them(target_dir):
    assert read_native_mtp_tensors(str(target_dir)) == {}


# --- the loader --------------------------------------------------------------------------------------------------


def loader_spec(target_dir, **overrides):
    options = dict(init="random")
    options.update(overrides.pop("loader_options", {}))
    return ModelSpec(
        model_path_or_name=str(target_dir),
        dtype="float32",
        attn_implementation="eager",
        loader="mtp",
        loader_options=options,
        **overrides,
    )


def test_loader_builds_a_frozen_target_with_a_trainable_head(target_dir):
    model = build_model(loader_spec(target_dir)).model

    assert isinstance(model, MTPOnlineModel)
    assert not any(p.requires_grad for p in model.target.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    model.train()
    assert not model.target.training
    assert model.head.training


def test_loader_trains_a_packed_window_through_the_loaded_model(target_dir):
    model = build_model(loader_spec(target_dir)).model.train()

    out = model(**packed_window(PROMPT_THEN_TWO_TOKEN_RESPONSE, PROMPT_THEN_THREE_TOKEN_RESPONSE))
    out["loss"].backward()

    assert torch.isfinite(out["loss"])
    assert all(p.grad is not None for p in model.head.parameters())


def test_loader_starts_from_native_tensors_by_default(target_dir):
    with pytest.raises(ValueError, match="no mtp\\.\\* tensors"):
        build_model(loader_spec(target_dir, loader_options=dict(init="native")))


def test_loader_rejects_unknown_options_and_a_bad_init(target_dir):
    with pytest.raises((ValidationError, ValueError), match="draft_config|Extra inputs"):
        build_model(loader_spec(target_dir, loader_options=dict(draft_config={})))
    with pytest.raises((ValidationError, ValueError), match="init"):
        build_model(loader_spec(target_dir, loader_options=dict(init="pretrained")))


PATCHES = (
    "liger",
    "peft",
    "gradient_checkpointing",
    "activation_offload",
    "compile",
    "tiled_mlp",
    "lm_head",
    "zorro_train",
)


@pytest.mark.parametrize("patch", PATCHES)
def test_loader_rejects_every_generic_model_patch(patch):
    # Some patches need required arguments to construct; the loader only reads whether each one is set.
    from types import SimpleNamespace

    from arctic_platform.model.loaders.mtp import _validate_spec

    patches = SimpleNamespace(**{name: name == patch for name in PATCHES})
    spec = SimpleNamespace(
        dtype="float32", patches=patches, parallelism=SimpleNamespace(sequence_parallel=1, expert_parallel=1)
    )

    with pytest.raises(ValueError, match="generic model patches"):
        _validate_spec(spec)


@pytest.mark.parametrize("patch, value", [("liger", True), ("gradient_checkpointing", True), ("compile", {})])
def test_loader_rejects_generic_model_patches_in_a_real_spec(target_dir, patch, value):
    with pytest.raises((ValidationError, ValueError), match="generic model patches"):
        build_model(loader_spec(target_dir, patches=Patches(**{patch: value})))


@pytest.mark.parametrize("parallelism", [dict(sequence_parallel=2), dict(expert_parallel=2)])
def test_loader_supports_data_parallelism_only(target_dir, parallelism):
    with pytest.raises((ValidationError, ValueError), match="data parallelism only"):
        build_model(loader_spec(target_dir, parallelism=ParallelismConfig(**parallelism)))
