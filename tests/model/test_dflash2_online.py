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
"""CPU tests of DFlash2 online training: mask alignment, packed rows, the loader, and the draft export."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import load_file
from torch import nn
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM

from arctic_platform.model import ModelSpec
from arctic_platform.model import ParallelismConfig
from arctic_platform.model import Patches
from arctic_platform.model import build_model
from arctic_platform.model.implementations.dflash2.online import DFlash2OnlineModel
from arctic_platform.model.implementations.dflash2.online import build_online_model
from arctic_platform.model.implementations.dflash2.online import contract_streams
from arctic_platform.model.implementations.dflash2.online import plain_lm_head
from arctic_platform.model.implementations.dflash2.online import trainable_row_mask
from arctic_platform.rl.processors.dflash2 import _supervised_token_weight

VOCAB = 64
HIDDEN = 32

DRAFT_CONFIG = dict(
    architectures=["DFlash2DraftModel"],
    model_type="qwen3",
    vocab_size=VOCAB,
    hidden_size=HIDDEN,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=128,
    num_target_layers=4,
    dflash_config=dict(
        block_size=4,
        target_layer_ids=[1, 2],
        mask_token_id=3,
        conv_kernel_size=3,
        conv_group_size=4,
        selector_rank=4,
        selector_top_k=4,
    ),
)

# (token ids, platform loss_mask). The mask is prediction aligned: entry i weights the logits at i that predict token
# i + 1, so a response of tokens [A, B] after two prompt tokens is supervised at [0, 1, 1, 0].
PROMPT_THEN_TWO_TOKEN_RESPONSE = ([10, 11, 12, 13], [0, 1, 1, 0])
PROMPT_THEN_THREE_TOKEN_RESPONSE = ([20, 21, 22, 23], [1, 1, 1, 0])
LONGER_ROW_WITH_TWO_TOKEN_RESPONSE = ([40, 41, 42, 43, 44], [0, 0, 1, 1, 0])
# One response token has no successor to serve as a block target, so the row cannot be trained.
PROMPT_THEN_ONE_TOKEN_RESPONSE = ([30, 31, 32], [0, 1, 0])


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
    return Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )


@pytest.fixture
def target():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(tiny_target_config()).eval()


def make_online(target, **kwargs):
    options = dict(dtype=torch.float32, attention_backend="sdpa", num_anchors=4, seed=0)
    options.update(kwargs)
    return build_online_model(target, copy.deepcopy(DRAFT_CONFIG), **options)


@pytest.fixture
def online(target):
    return make_online(target).train()


@pytest.fixture
def seen_by_specforge(online, monkeypatch):
    """Record the ``(input_ids, loss_mask)`` batch that SpecForge's ``OnlineDFlashModel`` is called with."""
    seen = {}
    original = online.online_model.forward

    def spy(input_ids, hidden_states, loss_mask, **kwargs):
        seen["input_ids"] = input_ids.clone()
        seen["loss_mask"] = loss_mask.clone()
        return original(input_ids, hidden_states, loss_mask, **kwargs)

    monkeypatch.setattr(online.online_model, "forward", spy)
    return seen


@pytest.mark.parametrize(
    "prediction_mask, token_mask",
    [
        ([0, 1, 1, 0], [0, 0, 1, 1]),
        ([1, 1, 1, 0], [0, 1, 1, 1]),
        ([0, 0, 1, 1, 0], [0, 0, 0, 1, 1]),
        ([0, 1, 0.75, 0], [0, 0, 1, 0.75]),  # fractional weights are preserved
    ],
)
def test_trainable_row_mask_moves_prediction_alignment_to_token_alignment(prediction_mask, token_mask):
    result = trainable_row_mask(torch.tensor([prediction_mask], dtype=torch.float32))
    assert result.tolist() == [token_mask]


@pytest.mark.parametrize(
    "prediction_mask",
    [
        [0, 1, 0],  # one response token: an anchor with no supervised successor
        [0, 0, 0, 0],
        [1, 0, 1, 0],  # supervised tokens that are never adjacent
        [0, 0.2, 0.2, 0],  # below the 0.5 threshold SpecForge uses to mark a supervised token
        [1, 1],  # the first token of a row is never supervised, so two tokens cannot hold an anchor and a target
    ],
)
def test_trainable_row_mask_is_none_when_no_anchor_has_a_supervised_successor(prediction_mask):
    assert trainable_row_mask(torch.tensor([prediction_mask], dtype=torch.float32)) is None


def test_forward_gives_specforge_the_token_aligned_mask_of_each_packed_row(online, seen_by_specforge):
    window = packed_window(
        PROMPT_THEN_TWO_TOKEN_RESPONSE,
        PROMPT_THEN_ONE_TOKEN_RESPONSE,
        LONGER_ROW_WITH_TWO_TOKEN_RESPONSE,
    )

    online(**window)

    # The one-token row is dropped and the others are right-padded to the longest kept row.
    assert seen_by_specforge["input_ids"].tolist() == [[10, 11, 12, 13, 0], [40, 41, 42, 43, 44]]
    assert seen_by_specforge["loss_mask"].tolist() == [[0, 0, 1, 1, 0], [0, 0, 0, 1, 1]]


def test_forward_supervises_the_final_response_token(online, seen_by_specforge):
    """With the platform mask [0, 1, 1, 0] for response [A, B], B is supervised and the last prompt token is not."""
    online(**packed_window(PROMPT_THEN_TWO_TOKEN_RESPONSE, PROMPT_THEN_THREE_TOKEN_RESPONSE))

    first_row = seen_by_specforge["loss_mask"][0].tolist()
    assert first_row[-1] == 1
    assert first_row[1] == 0


def test_forward_trains_only_the_draft(online):
    out = online(**packed_window(PROMPT_THEN_TWO_TOKEN_RESPONSE, PROMPT_THEN_THREE_TOKEN_RESPONSE))

    assert torch.isfinite(out["loss"])
    assert out["dflash2_terms"]
    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in online.draft.parameters())
    assert all(p.grad is None for p in online.target.parameters())
    assert not any(p.requires_grad for p in online.target.parameters())


def test_forward_returns_a_connected_zero_when_no_row_can_form_a_block(online):
    out = online(**packed_window(PROMPT_THEN_ONE_TOKEN_RESPONSE, ([50, 51, 52], [0, 0, 0])))

    assert out["loss"].item() == 0.0
    assert out["loss"].requires_grad
    assert out["dflash2_terms"] == {}
    out["loss"].backward()


@pytest.mark.parametrize(
    "rows",
    [
        [PROMPT_THEN_TWO_TOKEN_RESPONSE],
        [PROMPT_THEN_TWO_TOKEN_RESPONSE, PROMPT_THEN_ONE_TOKEN_RESPONSE],
        [PROMPT_THEN_ONE_TOKEN_RESPONSE, PROMPT_THEN_THREE_TOKEN_RESPONSE, LONGER_ROW_WITH_TWO_TOKEN_RESPONSE],
        [PROMPT_THEN_ONE_TOKEN_RESPONSE],
    ],
)
def test_reduction_weight_is_the_mass_the_model_trains_on(online, seen_by_specforge, rows):
    """The packed-loss weight and the model must agree on which rows count and what they weigh."""
    window = packed_window(*rows)

    online(**window)

    trained_mass = seen_by_specforge["loss_mask"].sum().item() if seen_by_specforge else 0.0
    assert _supervised_token_weight(window) == pytest.approx(trained_mass)


def test_save_pretrained_writes_the_draft_that_init_from_reloads(target, tmp_path):
    trained = make_online(target, seed=0)
    export_dir = tmp_path / "draft"

    trained.save_pretrained(export_dir)

    assert sorted(path.name for path in export_dir.iterdir()) == ["config.json", "model.safetensors"]
    assert json.loads((export_dir / "config.json").read_text())["architectures"] == ["DFlash2DraftModel"]
    assert not any(key.startswith("target") for key in load_file(export_dir / "model.safetensors"))

    different_init = make_online(target, seed=1)
    assert not all(
        torch.equal(a, b)
        for a, b in zip(trained.draft.state_dict().values(), different_init.draft.state_dict().values())
    )
    reloaded = make_online(target, seed=1, init_from=export_dir)
    for name, value in trained.draft.state_dict().items():
        assert torch.equal(value, reloaded.draft.state_dict()[name]), name


def consolidated_state(online_model):
    """What the DeepSpeed worker hands ``save_pretrained``: full-precision weights keyed by the wrapper module."""
    return {name: value.detach().clone().float() for name, value in online_model.state_dict().items()}


def test_save_pretrained_exports_the_state_dict_the_worker_gathers_not_the_live_parameters(target, tmp_path):
    online = make_online(target, seed=0)
    consolidated = consolidated_state(online)
    with torch.no_grad():  # under ZeRO-3 the live parameters are empty shards
        for parameter in online.draft.parameters():
            parameter.zero_()

    online.save_pretrained(tmp_path, state_dict=consolidated, safe_serialization=True)

    exported = load_file(tmp_path / "model.safetensors")
    prefix = "online_model.draft_model."
    expected = {name.removeprefix(prefix): value for name, value in consolidated.items() if name.startswith(prefix)}
    assert exported.keys() == {name for name in expected if "rotary_emb" not in name}
    for name, value in exported.items():
        assert torch.equal(value, expected[name]), name
    assert any(value.abs().sum() > 0 for value in exported.values())


def test_save_pretrained_writes_the_state_dict_in_the_draft_dtype(target, tmp_path):
    online = make_online(target, dtype=torch.bfloat16)

    online.save_pretrained(tmp_path, state_dict=consolidated_state(online))

    floating = [value for value in load_file(tmp_path / "model.safetensors").values() if value.is_floating_point()]
    assert floating and all(value.dtype == torch.bfloat16 for value in floating)


def test_save_pretrained_rejects_a_state_dict_that_lacks_draft_entries(target, tmp_path):
    online = make_online(target)
    truncated = {
        name: value for name, value in consolidated_state(online).items() if not name.startswith("online_model")
    }

    with pytest.raises(ValueError, match="lacks draft entries"):
        online.save_pretrained(tmp_path, state_dict=truncated)


def test_init_from_rejects_a_checkpoint_that_does_not_match_the_draft(target, tmp_path):
    wider = copy.deepcopy(DRAFT_CONFIG)
    wider["intermediate_size"] = 128
    other = build_online_model(target, wider, dtype=torch.float32, attention_backend="sdpa", num_anchors=4)
    other.save_pretrained(tmp_path)

    with pytest.raises(Exception):
        make_online(target, init_from=tmp_path)


def test_build_rejects_a_draft_vocabulary_that_differs_from_the_target(target):
    config = copy.deepcopy(DRAFT_CONFIG)
    config["vocab_size"] = VOCAB + 8

    with pytest.raises(ValueError, match="does not match the target LM head"):
        build_online_model(target, config, dtype=torch.float32, attention_backend="sdpa")


def test_build_rejects_a_draft_width_that_differs_from_the_target(target):
    config = copy.deepcopy(DRAFT_CONFIG)
    config["hidden_size"] = HIDDEN * 2

    with pytest.raises(ValueError, match="hidden_size=64 does not match the target's 32"):
        build_online_model(target, config, dtype=torch.float32, attention_backend="sdpa")


def test_build_rejects_a_draft_trained_for_a_different_target_depth(target):
    config = copy.deepcopy(DRAFT_CONFIG)
    config["num_target_layers"] = 6

    with pytest.raises(ValueError, match="num_target_layers=6 does not match the target's 4 layers"):
        build_online_model(target, config, dtype=torch.float32, attention_backend="sdpa")


def test_build_rejects_a_captured_layer_the_target_does_not_have_below_its_last(target):
    # Without ``num_target_layers`` the draft config cannot catch this itself; the target can.
    config = copy.deepcopy(DRAFT_CONFIG)
    del config["num_target_layers"]
    config["dflash_config"]["target_layer_ids"] = [1, 3]

    with pytest.raises(ValueError, match="must stay below the target's last layer"):
        build_online_model(target, config, dtype=torch.float32, attention_backend="sdpa")


@pytest.fixture
def target_dir(target, tmp_path):
    path = tmp_path / "target"
    target.save_pretrained(path)
    return path


def loader_spec(target_dir, **overrides):
    options = dict(draft_config=copy.deepcopy(DRAFT_CONFIG), attention_backend="sdpa", num_anchors=4)
    options.update(overrides.pop("loader_options", {}))
    return ModelSpec(
        model_path_or_name=str(target_dir),
        dtype="float32",
        attn_implementation="eager",
        loader="dflash2",
        loader_options=options,
        **overrides,
    )


def test_loader_builds_a_frozen_target_with_a_trainable_draft(target_dir):
    model = build_model(loader_spec(target_dir)).model

    assert isinstance(model, DFlash2OnlineModel)
    assert not any(p.requires_grad for p in model.target.parameters())
    assert all(p.requires_grad for p in model.draft.parameters())
    model.train()
    assert not model.target.training
    assert model.draft.training


def test_loader_trains_a_packed_window_through_the_loaded_model(target_dir):
    model = build_model(loader_spec(target_dir)).model.train()

    out = model(**packed_window(PROMPT_THEN_TWO_TOKEN_RESPONSE, PROMPT_THEN_THREE_TOKEN_RESPONSE))

    assert torch.isfinite(out["loss"])


def test_loader_rejects_an_option_it_does_not_define(target_dir):
    with pytest.raises((ValidationError, ValueError), match="checkpoint_draft"):
        build_model(loader_spec(target_dir, loader_options={"checkpoint_draft": True}))


def test_loader_rejects_a_draft_config_without_required_settings(target_dir):
    broken = copy.deepcopy(DRAFT_CONFIG)
    del broken["dflash_config"]["selector_rank"]

    with pytest.raises((ValidationError, ValueError), match="selector_rank"):
        build_model(loader_spec(target_dir, loader_options={"draft_config": broken}))


def test_loader_rejects_a_draft_that_reads_the_targets_last_layer(target_dir):
    last_layer = copy.deepcopy(DRAFT_CONFIG)
    last_layer["dflash_config"]["target_layer_ids"] = [1, 3]

    with pytest.raises((ValidationError, ValueError), match="last layer"):
        build_model(loader_spec(target_dir, loader_options={"draft_config": last_layer}))


@pytest.mark.parametrize("alpha", [float("nan"), float("inf"), -1.0])
def test_loader_rejects_a_selector_weight_that_is_not_finite_and_non_negative(target_dir, alpha):
    with pytest.raises((ValidationError, ValueError), match="selector_loss_alpha"):
        build_model(loader_spec(target_dir, loader_options={"selector_loss_alpha": alpha}))


@pytest.mark.parametrize("patch", ["gradient_checkpointing", "liger"])
def test_loader_rejects_generic_model_patches(target_dir, patch):
    with pytest.raises((ValidationError, ValueError), match="generic model patches"):
        build_model(loader_spec(target_dir, patches=Patches(**{patch: True})))


def test_loader_does_not_support_sequence_parallelism(target_dir):
    with pytest.raises((ValidationError, ValueError), match="does not support sequence parallelism"):
        build_model(loader_spec(target_dir, parallelism=ParallelismConfig(sequence_parallel=2)))


def test_loader_takes_target_options_only_with_expert_parallelism(target_dir):
    with pytest.raises((ValidationError, ValueError), match="applies only with expert_parallel > 1"):
        loader_spec(target_dir, loader_options=dict(target={"seq_len": 8}))


def test_loader_rejects_expert_parallelism_for_a_family_without_an_expert_parallel_loader(target_dir):
    # A Qwen3 dense target has no expert-parallel loader: the nested lookup falls back to huggingface.
    spec = loader_spec(target_dir, parallelism=ParallelismConfig(expert_parallel=2))
    with pytest.raises(ValueError, match="no expert-parallel loader matches"):
        build_model(spec)


# --- expert-parallel target: one packed forward, hooked layers, mean over the residual streams ----------------------

STREAMS = 4


class _StreamLayer(nn.Module):
    """A decoder layer of a hyper-connection model: ``[B, T, streams, H]`` in and out, with the router's top-k beside."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, streams, **_):
        return streams * self.scale + torch.arange(STREAMS, dtype=streams.dtype).view(1, 1, STREAMS, 1), None


class _LossHead(nn.Linear):
    """A training loader's replacement head: its forward takes labels, so the draft objective cannot call it."""

    def forward(self, hidden, labels=None):
        raise AssertionError("the draft objective must not call the target's own head")


class _StreamBackbone(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList(_StreamLayer(1.0 + 0.5 * i) for i in range(config.num_hidden_layers))


class _StreamTarget(nn.Module):
    """The interface of Arctic's GLM-5.3 target: ``target.model`` is the backbone call, its text decoder is
    ``target.model.language_model``, and the head is the training loader's."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(hidden_size=HIDDEN, num_hidden_layers=4, hc_mult=STREAMS)
        self.model = nn.Module()
        self.model.language_model = _StreamBackbone(self.config)
        self.lm_head = _LossHead(HIDDEN, VOCAB, bias=False)
        self.calls = []
        self.layer_outputs = {}

        def keep(index):
            return lambda _module, _args, output: self.layer_outputs.__setitem__(index, output[0].detach())

        for index, layer in enumerate(self.model.language_model.layers):
            layer.register_forward_hook(keep(index))
        self.model.forward = self._backbone_forward

    def _backbone_forward(self, input_ids, position_ids=None, use_cache=None):
        self.calls.append(dict(input_ids=input_ids.clone(), position_ids=position_ids.clone(), use_cache=use_cache))
        hidden = self.model.language_model.embed_tokens(input_ids)
        streams = hidden.unsqueeze(-2).expand(-1, -1, STREAMS, -1)
        for layer in self.model.language_model.layers:
            streams, _ = layer(streams)
        return SimpleNamespace(last_hidden_state=streams.mean(dim=-2))

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


@pytest.fixture
def stream_target():
    return _StreamTarget().eval()


@pytest.fixture
def packed_online(stream_target):
    return make_online(stream_target, packed_target=True).train()


@pytest.fixture
def hidden_seen_by_specforge(packed_online, monkeypatch):
    seen = {}
    original = packed_online.online_model.forward

    def spy(input_ids, hidden_states, loss_mask, **kwargs):
        seen["hidden_states"] = hidden_states.clone()
        seen["loss_mask"] = loss_mask.clone()
        return original(input_ids, hidden_states, loss_mask, **kwargs)

    monkeypatch.setattr(packed_online.online_model, "forward", spy)
    return seen


def test_contract_streams_is_the_mean_over_the_residual_streams():
    hidden = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    torch.testing.assert_close(contract_streams(hidden, 3), hidden.mean(dim=-2))


def test_contract_streams_leaves_a_model_without_streams_alone():
    hidden = torch.zeros(1, 2, 4)
    assert contract_streams(hidden, None) is hidden


@pytest.mark.parametrize("shape", [(1, 2, 4), (1, 2, 5, 4)])
def test_contract_streams_rejects_a_state_without_the_expected_streams(shape):
    with pytest.raises(ValueError, match="expected hidden states of shape"):
        contract_streams(torch.zeros(shape), 3)


def test_plain_lm_head_shares_the_weight_of_a_head_that_takes_labels(stream_target):
    head = plain_lm_head(stream_target.lm_head)
    assert type(head) is nn.Linear
    assert head.weight is stream_target.lm_head.weight
    assert head(torch.zeros(2, HIDDEN)).shape == (2, VOCAB)


def test_plain_lm_head_keeps_a_plain_linear_head():
    head = nn.Linear(HIDDEN, VOCAB, bias=False)
    assert plain_lm_head(head) is head


def test_packed_target_reads_the_hooked_layers_of_the_whole_window_once(
    packed_online, stream_target, hidden_seen_by_specforge
):
    window = packed_window(PROMPT_THEN_TWO_TOKEN_RESPONSE, PROMPT_THEN_THREE_TOKEN_RESPONSE)
    packed_online(**window)

    assert len(stream_target.calls) == 1
    call = stream_target.calls[0]
    assert torch.equal(call["input_ids"], window["input_ids"])
    assert torch.equal(call["position_ids"], window["position_ids"])
    assert call["use_cache"] is False
    ids = packed_online.draft.target_layer_ids
    expected = torch.cat([stream_target.layer_outputs[i].mean(dim=-2) for i in ids], dim=-1)
    seen = hidden_seen_by_specforge["hidden_states"]
    # Two rows of four tokens each, no padding: the batch is the window split at the position reset.
    torch.testing.assert_close(seen[0], expected[0, :4])
    torch.testing.assert_close(seen[1], expected[0, 4:])


def test_packed_target_pads_a_shorter_row_with_zeros_after_its_own_slice(
    packed_online, stream_target, hidden_seen_by_specforge
):
    window = packed_window(PROMPT_THEN_TWO_TOKEN_RESPONSE, LONGER_ROW_WITH_TWO_TOKEN_RESPONSE)
    packed_online(**window)

    ids = packed_online.draft.target_layer_ids
    expected = torch.cat([stream_target.layer_outputs[i].mean(dim=-2) for i in ids], dim=-1)[0]
    seen = hidden_seen_by_specforge["hidden_states"]
    torch.testing.assert_close(seen[0, :4], expected[:4])
    assert torch.count_nonzero(seen[0, 4:]) == 0
    torch.testing.assert_close(seen[1], expected[4:])


def test_packed_target_still_runs_when_no_row_can_form_a_block(packed_online, stream_target):
    # Every rank of the expert-parallel group must run the same layers, including a rank whose window has no row to train.
    output = packed_online(**packed_window(PROMPT_THEN_ONE_TOKEN_RESPONSE))
    assert len(stream_target.calls) == 1
    assert output["loss"].item() == 0.0 and output["loss"].requires_grad


def test_packed_target_freezes_the_target_and_trains_the_draft(packed_online, stream_target):
    output = packed_online(**packed_window(PROMPT_THEN_THREE_TOKEN_RESPONSE, LONGER_ROW_WITH_TWO_TOKEN_RESPONSE))
    output["loss"].backward()
    assert all(not p.requires_grad for p in stream_target.parameters())
    assert all(p.grad is None for p in stream_target.parameters())
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in packed_online.draft.parameters())


def test_packed_target_removes_its_hooks_after_each_call(packed_online, stream_target):
    packed_online(**packed_window(PROMPT_THEN_THREE_TOKEN_RESPONSE))
    # Only the stub's own recording hook is left on each layer.
    assert all(len(layer._forward_hooks) == 1 for layer in stream_target.model.language_model.layers)


def test_packed_target_removes_its_hooks_when_the_target_fails(packed_online, stream_target, monkeypatch):
    def fail(**_):
        raise RuntimeError("target failed")

    monkeypatch.setattr(stream_target.model, "forward", fail)
    with pytest.raises(RuntimeError, match="target failed"):
        packed_online(**packed_window(PROMPT_THEN_THREE_TOKEN_RESPONSE))
    assert all(len(layer._forward_hooks) == 1 for layer in stream_target.model.language_model.layers)


def test_a_dense_target_is_not_run_as_one_packed_window(online):
    assert online.packed_target is False and online.streams is None


def test_loader_builds_the_expert_parallel_target_with_the_loader_of_its_family(tmp_path, monkeypatch):
    from arctic_platform.model import loader as loader_module
    from arctic_platform.model.loader import LoadedModel
    from arctic_platform.model.loaders import dflash2 as dflash2_loader

    built = {}

    def stub_loader(ctx):
        built["spec"] = ctx.spec
        built["groups"] = ctx.parallel_groups
        return LoadedModel(model=_StreamTarget())

    monkeypatch.setitem(loader_module._LOADERS, "stub_ep", loader_module._LoaderEntry(fn=stub_loader, matches=None))
    monkeypatch.setattr(dflash2_loader, "resolve_loader_name", lambda spec: "stub_ep")

    groups = {"ep_group": object()}
    spec = ModelSpec(
        model_path_or_name=str(tmp_path),
        dtype="float32",
        attn_implementation="stub_attention",
        loader="dflash2",
        parallelism=ParallelismConfig(expert_parallel=2),
        loader_options=dict(
            draft_config=copy.deepcopy(DRAFT_CONFIG),
            attention_backend="sdpa",
            num_anchors=4,
            target={"seq_len": 128},
        ),
    )
    model = build_model(spec, parallel_groups=groups).model

    assert isinstance(model, DFlash2OnlineModel)
    assert model.packed_target is True and model.streams == STREAMS
    target_spec = built["spec"]
    assert target_spec.loader == "stub_ep"
    assert target_spec.attn_implementation == "stub_attention" and target_spec.dtype == "float32"
    assert target_spec.parallelism.expert_parallel == 2
    assert target_spec.loader_options == {"seq_len": 128}
    assert built["groups"] is groups
    assert all(not p.requires_grad for p in model.target.parameters())


# ── A fine-tuned LoRA checkpoint as the frozen target ─────────────────────────────────────────────────────────


@pytest.fixture
def lora_checkpoint(tmp_path):
    """A weights-only LoRA save: the frozen base at the root and the PEFT pack under ``default/``."""
    from peft import LoraConfig
    from peft import get_peft_model

    torch.manual_seed(1)
    base = Qwen3ForCausalLM(tiny_target_config())
    base.save_pretrained(tmp_path)
    adapted = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
    )
    adapted.save_pretrained(tmp_path / "default")
    ids = torch.randint(0, VOCAB, (1, 12))
    with torch.no_grad():
        adapted_logits = adapted.eval()(input_ids=ids).logits
    return SimpleNamespace(path=tmp_path, ids=ids, adapted_logits=adapted_logits)


def _base_logits(checkpoint):
    base = Qwen3ForCausalLM.from_pretrained(checkpoint.path, dtype=torch.float32).eval()
    with torch.no_grad():
        return base(input_ids=checkpoint.ids).logits


def test_a_model_without_an_adapter_pack_has_none(tmp_path):
    from arctic_platform.model.loaders.dflash2 import adapter_pack_of

    assert adapter_pack_of("Qwen/Qwen3-8B") is None
    assert adapter_pack_of(str(tmp_path)) is None


def test_a_dense_lora_checkpoint_is_the_base_with_its_adapter_merged(lora_checkpoint):
    from arctic_platform.model.loaders.dflash2 import _load_dense_target

    target = _load_dense_target(str(lora_checkpoint.path), torch.float32, None).eval()
    with torch.no_grad():
        logits = target(input_ids=lora_checkpoint.ids).logits

    assert not hasattr(target, "peft_config")
    torch.testing.assert_close(logits, lora_checkpoint.adapted_logits, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(logits, _base_logits(lora_checkpoint), atol=1e-3)


def test_the_pack_config_is_restated_as_a_peft_config(lora_checkpoint):
    from arctic_platform.model.loaders.dflash2 import adapter_pack_of
    from arctic_platform.model.loaders.dflash2 import lora_config_of_pack

    config = lora_config_of_pack(adapter_pack_of(str(lora_checkpoint.path)))

    assert config["peft_type"] == "Lora"
    assert (config["r"], config["lora_alpha"]) == (4, 8)
    assert sorted(config["target_modules"]) == ["q_proj", "v_proj"]
    assert "base_model_name_or_path" not in config


def test_a_pack_that_is_not_lora_is_refused(tmp_path):
    from arctic_platform.model.loaders.dflash2 import lora_config_of_pack

    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "PREFIX_TUNING"}))

    with pytest.raises(ValueError, match="only LoRA is supported"):
        lora_config_of_pack(str(tmp_path))


def test_an_expert_parallel_lora_checkpoint_gets_its_adapter_through_the_targets_own_loader(
    lora_checkpoint, monkeypatch
):
    from arctic_platform.model import loader as loader_module
    from arctic_platform.model.loader import LoadedModel
    from arctic_platform.model.loaders import dflash2 as dflash2_loader

    seen = {}

    def stub_loader(ctx):
        seen["peft"] = ctx.spec.patches.peft
        return LoadedModel(model=Qwen3ForCausalLM.from_pretrained(lora_checkpoint.path, dtype=torch.float32))

    monkeypatch.setitem(loader_module._LOADERS, "stub_ep", loader_module._LoaderEntry(fn=stub_loader, matches=None))
    monkeypatch.setattr(dflash2_loader, "resolve_loader_name", lambda spec: "stub_ep")
    spec = ModelSpec(
        model_path_or_name=str(lora_checkpoint.path),
        dtype="float32",
        loader="dflash2",
        parallelism=ParallelismConfig(expert_parallel=2),
        loader_options=dict(draft_config=copy.deepcopy(DRAFT_CONFIG), target={}),
    )
    ctx = SimpleNamespace(spec=spec, parallel_groups={})

    target = dflash2_loader._load_expert_parallel_target(ctx, SimpleNamespace(target={})).eval()
    with torch.no_grad():
        logits = target(input_ids=lora_checkpoint.ids).logits

    from peft import PeftModel

    assert seen["peft"]["peft_type"] == "Lora" and seen["peft"]["r"] == 4
    assert not isinstance(target, PeftModel)
    torch.testing.assert_close(logits, lora_checkpoint.adapted_logits, atol=1e-5, rtol=1e-4)
    assert any("lora_A" in name for name, _ in target.named_parameters())


def _rewrite_pack(lora_checkpoint, rename=lambda key: key, keep=lambda key: True):
    from safetensors.torch import load_file
    from safetensors.torch import save_file

    path = lora_checkpoint.path / "default" / "adapter_model.safetensors"
    tensors = load_file(path)
    save_file({rename(key): value for key, value in tensors.items() if keep(key)}, path, metadata={"format": "pt"})


def test_a_pack_saved_from_the_composite_model_is_applied_to_its_causal_lm(lora_checkpoint):
    from arctic_platform.model.loaders.dflash2 import _load_dense_target

    # The pack names the decoder model.language_model.*, as a composite checkpoint's adapter does.
    _rewrite_pack(lora_checkpoint, rename=lambda key: key.replace("model.layers.", "model.language_model.layers.", 1))

    target = _load_dense_target(str(lora_checkpoint.path), torch.float32, None).eval()
    with torch.no_grad():
        logits = target(input_ids=lora_checkpoint.ids).logits

    torch.testing.assert_close(logits, lora_checkpoint.adapted_logits, atol=1e-5, rtol=1e-4)


def test_a_pack_module_is_found_under_either_naming_of_the_decoder():
    from arctic_platform.model.loaders.dflash2 import _pack_module_in

    causal = {"model.layers.0.mlp.up_proj"}
    composite = {"model.language_model.layers.0.mlp.up_proj"}

    assert _pack_module_in("model.layers.0.mlp.up_proj", causal) == "model.layers.0.mlp.up_proj"
    assert _pack_module_in("model.language_model.layers.0.mlp.up_proj", causal) == "model.layers.0.mlp.up_proj"
    assert _pack_module_in("model.layers.0.mlp.up_proj", composite) == "model.language_model.layers.0.mlp.up_proj"
    assert (
        _pack_module_in("model.language_model.layers.0.mlp.up_proj", composite)
        == "model.language_model.layers.0.mlp.up_proj"
    )


def test_a_pack_missing_part_of_its_adapter_is_refused_rather_than_half_applied(lora_checkpoint):
    from arctic_platform.model.loaders.dflash2 import _load_dense_target

    _rewrite_pack(lora_checkpoint, keep=lambda key: "layers.0." not in key)

    with pytest.raises(ValueError, match="does not fit the target.*LoRA tensors it does not hold"):
        _load_dense_target(str(lora_checkpoint.path), torch.float32, None)


def test_a_pack_naming_a_module_the_target_lacks_is_refused(lora_checkpoint):
    from arctic_platform.model.loaders.dflash2 import _load_dense_target

    _rewrite_pack(lora_checkpoint, rename=lambda key: key.replace("layers.1.", "blocks.1.", 1))

    with pytest.raises(ValueError, match="names a module the target does not have"):
        _load_dense_target(str(lora_checkpoint.path), torch.float32, None)


def test_a_pack_that_does_not_fit_the_target_is_refused(lora_checkpoint):
    from peft import LoraConfig
    from peft import get_peft_model

    from arctic_platform.model.loaders.dflash2 import adapter_pack_of
    from arctic_platform.model.loaders.dflash2 import load_adapter_pack

    other = get_peft_model(
        Qwen3ForCausalLM(tiny_target_config()), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"])
    )

    with pytest.raises(ValueError, match="does not fit the target"):
        load_adapter_pack(other, adapter_pack_of(str(lora_checkpoint.path)))
