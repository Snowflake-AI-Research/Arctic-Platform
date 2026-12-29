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
"""CPU tests of the ``pi05_flow`` processing loss: context routing, refusals, the masked flow-matching MSE against
LeRobot's, packed reduction weights, and ``run_pipeline`` on a tiny ``pi05`` model with padded rows kept."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from arctic_platform.common.packing.pack import pack_microbatch
from arctic_platform.common.packing.pack import pad_packed_microbatch
from arctic_platform.common.packing.windows import window_cu_seqlens
from arctic_platform.common.registry import DECLARED_PER_SAMPLE_KEYS
from arctic_platform.common.utils.batch import BATCH_DIM_CONTEXT_KEYS
from arctic_platform.common.utils.batch import metric_is_summed
from arctic_platform.common.utils.batch import split_dict
from arctic_platform.common.utils.batch import unpack_batch
from arctic_platform.model.loaders import pi05 as pi05_loader
from arctic_platform.rl.processors import REQUIRES_PADDED_ROWS
from arctic_platform.rl.processors import combine_packed_losses
from arctic_platform.rl.processors import pi05_flow
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors import resolve_packed_loss_reduction
from arctic_platform.rl.processors import run_pipeline
from arctic_platform.rl.processors.pi05_flow import PI05_BATCH_DIM_KEYS
from arctic_platform.rl.processors.pi05_flow import PI05FlowLoss
from arctic_platform.rl.processors.pi05_flow import PI05PackedCallError
from arctic_platform.rl.processors.pi05_flow import rebuild_packed_rows
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal
from tests.model.test_pi05_loader import CHUNK_SIZE
from tests.model.test_pi05_loader import MAX_ACTION_DIM
from tests.model.test_pi05_loader import tiny_batch
from tests.model.test_pi05_loader import tiny_model

ACTION_DIM = 4


def context_of(batch: dict, *, action_is_pad: torch.Tensor | None = None, explicit_draw: bool = True) -> dict:
    """A request's ``context``: the model kwargs of ``tiny_batch`` under the pi05_flow names."""
    context = {
        "pi05_observation_images": batch["pixel_values"],
        "pi05_observation_image_mask": batch["pixel_attention_mask"],
        "pi05_actions": batch["actions"],
    }
    if explicit_draw:
        context.update(pi05_noise=batch["noise"], pi05_timestep=batch["timestep"])
    if action_is_pad is not None:
        context["pi05_action_is_pad"] = action_is_pad
    return context


def _valid_context(**options):
    batch = tiny_batch()
    return {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"], **context_of(batch, **options)}


def padded_steps(batch_size: int = 3) -> torch.Tensor:
    """Row 0 has every step; row 1 its last step padded; row 2 all but its first."""
    action_is_pad = torch.zeros(batch_size, CHUNK_SIZE, dtype=torch.bool)
    action_is_pad[1, -1:] = True
    action_is_pad[2, 1:] = True
    return action_is_pad


def lerobot_loss(predicted, target, action_dim):
    """LeRobot 0.4.4 PI05Policy.forward: MSE with reduction none, sliced to the action dimension, mean."""
    return F.mse_loss(target, predicted, reduction="none")[:, :, :action_dim].mean()


class PlainEngine(torch.nn.Module):
    """The model as run_pipeline's engine: no DeepSpeed, a backward that the test drives itself."""

    def __init__(self, model):
        super().__init__()
        self.module = model

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


@pytest.fixture
def model():
    return pi05_loader.install_flow_training(tiny_model())


def test_pi05_flow_is_a_registered_loss_that_keeps_padded_rows():
    loss = resolve_loss("pi05_flow")
    assert isinstance(loss, PI05FlowLoss)
    assert loss.has_capability(REQUIRES_PADDED_ROWS)


def test_constants_mirror_the_loader_and_batch_split():
    assert pi05_flow.NOISE_SEED_KWARG == pi05_loader.NOISE_SEED_KWARG
    assert pi05_flow.VELOCITY_TARGET_KEY == pi05_loader.VELOCITY_TARGET_KEY
    assert pi05_flow.PI05_BATCH_DIM_KEYS <= BATCH_DIM_CONTEXT_KEYS
    assert PI05FlowLoss.per_sample_keys == PI05_BATCH_DIM_KEYS
    assert PI05_BATCH_DIM_KEYS <= DECLARED_PER_SAMPLE_KEYS


def test_forward_callback_routes_context_into_model_kwargs():
    batch = tiny_batch()
    model_kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    output_keys = ["logits", "loss"]
    context = {**model_kwargs, **context_of(batch, action_is_pad=padded_steps())}
    PI05FlowLoss().model_forward_callback(model_kwargs, context, {"action_dim": ACTION_DIM}, output_keys)
    assert set(model_kwargs) == {
        "input_ids",
        "attention_mask",
        "pixel_values",
        "pixel_attention_mask",
        "actions",
        "noise",
        "timestep",
    }
    for key in ("pixel_values", "pixel_attention_mask", "actions", "noise", "timestep"):
        assert model_kwargs[key] is batch[key]
    assert output_keys == ["logits", "loss", pi05_flow.VELOCITY_TARGET_KEY]


def test_a_step_seed_gives_each_microbatch_its_own_seed():
    loss = PI05FlowLoss()
    seeds = []
    for _ in range(2):
        model_kwargs: dict = {}
        loss.model_forward_callback(
            model_kwargs, _valid_context(explicit_draw=False), {"action_dim": 1, "seed": 7}, []
        )
        seeds.append(model_kwargs[pi05_flow.NOISE_SEED_KWARG])
    assert seeds == [pi05_flow.microbatch_seed(7, 0, 0), pi05_flow.microbatch_seed(7, 0, 1)]
    assert len(set(seeds)) == 2
    assert pi05_flow.microbatch_seed(7, 1, 0) not in seeds
    model_kwargs = {}
    PI05FlowLoss().model_forward_callback(model_kwargs, _valid_context(), {"action_dim": 1}, [])
    assert pi05_flow.NOISE_SEED_KWARG not in model_kwargs


@pytest.mark.parametrize(
    "change, config, match",
    [
        ({"state": torch.zeros(3, 32)}, {}, "state"),
        ({"pi05_observation_images": None}, {}, "pi05_observation_images"),
        ({"pi05_actions": None}, {}, "pi05_actions"),
        ({"pi05_observation_images": torch.zeros(3, 3, 16, 16)}, {}, "pi05_observation_images"),
        ({"pi05_observation_image_mask": torch.ones(3, 2)}, {}, "pi05_observation_image_mask"),
        ({"pi05_actions": torch.zeros(3, CHUNK_SIZE, MAX_ACTION_DIM, dtype=torch.long)}, {}, "pi05_actions"),
        ({"pi05_action_is_pad": torch.zeros(3, CHUNK_SIZE)}, {}, "pi05_action_is_pad"),
        ({"pi05_action_is_pad": torch.zeros(3, CHUNK_SIZE + 1, dtype=torch.bool)}, {}, "pi05_action_is_pad"),
        ({"pi05_noise": torch.zeros(3, CHUNK_SIZE, 2)}, {}, "pi05_noise"),
        ({"pi05_timestep": torch.zeros(3, 1)}, {}, "pi05_timestep"),
        ({"pi05_actions": torch.zeros(2, CHUNK_SIZE, MAX_ACTION_DIM), "pi05_noise": None}, {}, "rows disagree"),
        ({"input_ids": torch.zeros(30, dtype=torch.long)}, {}, "input_ids"),
        ({"attention_mask": None}, {}, "attention_mask"),
        ({"attention_mask": torch.ones(3, 2, dtype=torch.long)}, {}, "attention_mask"),
        ({}, {"action_dim": None}, "action_dim"),
        ({}, {"action_dim": True}, "action_dim"),
        ({}, {"action_dim": MAX_ACTION_DIM + 1}, "exceeds"),
        ({}, {"seed": 1.5}, "seed"),
    ],
)
def test_validation_refuses(change, config, match):
    context = {**_valid_context(), **change}
    with pytest.raises(ValueError, match=match):
        PI05FlowLoss().validation_callback(context, {"action_dim": ACTION_DIM, **config})


@pytest.mark.parametrize("attention_mask", [None, torch.ones(3, 2, dtype=torch.long)])
def test_the_forward_callback_refuses_padded_rows_without_their_mask(attention_mask):
    # run_pipeline may skip validation (validate_loss_callback=False), so the forward callback checks on its own.
    context = {**_valid_context(), "attention_mask": attention_mask}
    with pytest.raises(ValueError, match="attention_mask"):
        PI05FlowLoss().model_forward_callback({"input_ids": context["input_ids"]}, context, {"action_dim": 1}, [])


@pytest.mark.parametrize("validate", [True, False])
def test_run_pipeline_refuses_ragged_padded_rows_without_their_mask(model, validate):
    batch = tiny_batch()
    assert not bool(batch["attention_mask"].all())  # ragged rows: without the mask the model reads their padding
    with pytest.raises(ValueError, match="attention_mask"):
        run_pipeline(
            PlainEngine(model),
            (),
            {"input_ids": batch["input_ids"], **context_of(batch)},
            {},
            {"loss_fn": "pi05_flow", "config": {"action_dim": ACTION_DIM}},
            "cpu",
            backward="loss_only",
            pack=False,
            validate_loss_callback=validate,
            return_tensors=True,
        )


def test_validation_accepts_a_full_context():
    PI05FlowLoss().validation_callback(
        {**_valid_context(), "pi05_action_is_pad": padded_steps()}, {"action_dim": ACTION_DIM, "seed": 3}
    )


def test_loss_is_lerobots_loss_without_action_is_pad():
    predicted = torch.randn(3, CHUNK_SIZE, MAX_ACTION_DIM)
    target = torch.randn(3, CHUNK_SIZE, MAX_ACTION_DIM)
    loss, metrics = PI05FlowLoss().loss(
        {"logits": predicted, pi05_flow.VELOCITY_TARGET_KEY: target},
        {},
        {},
        {"action_dim": ACTION_DIM},
        "cpu",
    )
    torch_assert_close(loss, lerobot_loss(predicted, target, ACTION_DIM), rtol=0, atol=1e-7)
    assert metrics == {"action_steps_count": 3 * CHUNK_SIZE}
    assert metric_is_summed("action_steps_count")


def test_loss_averages_over_the_steps_action_is_pad_keeps():
    predicted = torch.randn(3, CHUNK_SIZE, MAX_ACTION_DIM, requires_grad=True)
    target = torch.randn(3, CHUNK_SIZE, MAX_ACTION_DIM)
    action_is_pad = padded_steps()
    loss, metrics = PI05FlowLoss().loss(
        {"logits": predicted, pi05_flow.VELOCITY_TARGET_KEY: target},
        {"pi05_action_is_pad": action_is_pad},
        {},
        {"action_dim": ACTION_DIM},
        "cpu",
    )
    kept = ~action_is_pad
    expected = (predicted - target).square()[:, :, :ACTION_DIM][kept].mean()
    # A few fp32 ulps, relative: a masked sum over the count against a mean of the selected elements.
    torch_assert_close(loss, expected, rtol=1e-6, atol=0)
    assert metrics == {"action_steps_count": int(kept.sum())}
    loss.backward()
    # Padded steps and padded action dimensions get no gradient.
    assert bool((predicted.grad[action_is_pad] == 0).all())
    assert bool((predicted.grad[:, :, ACTION_DIM:] == 0).all())
    assert bool((predicted.grad[kept][:, :ACTION_DIM] != 0).all())


def test_a_fully_padded_microbatch_gives_a_connected_zero():
    predicted = torch.randn(2, CHUNK_SIZE, MAX_ACTION_DIM, requires_grad=True)
    loss, metrics = PI05FlowLoss().loss(
        {"logits": predicted, pi05_flow.VELOCITY_TARGET_KEY: torch.randn(2, CHUNK_SIZE, MAX_ACTION_DIM)},
        {"pi05_action_is_pad": torch.ones(2, CHUNK_SIZE, dtype=torch.bool)},
        {},
        {"action_dim": ACTION_DIM},
        "cpu",
    )
    assert float(loss) == 0.0 and metrics == {"action_steps_count": 0}
    loss.backward()
    assert predicted.grad is not None and bool((predicted.grad == 0).all())


def test_loss_without_the_pi05_model_outputs_is_refused():
    with pytest.raises(ValueError, match="pi05 loader"):
        PI05FlowLoss().loss({"logits": torch.zeros(1, CHUNK_SIZE, 2)}, {}, {}, {"action_dim": 1}, "cpu")


def test_output_callback_drops_objective_tensors():
    outputs = {"logits": 1, "loss": 2, pi05_flow.VELOCITY_TARGET_KEY: 3, "other": 4}
    PI05FlowLoss().output_callback(outputs)
    assert outputs == {"other": 4}


def test_packed_reduction_weights_microbatches_by_their_kept_elements():
    action_is_pad = padded_steps()
    actions = torch.zeros(3, CHUNK_SIZE, MAX_ACTION_DIM)
    microbatches = [
        {"pi05_actions": actions[:2], "pi05_action_is_pad": action_is_pad[:2]},
        {"pi05_actions": actions[2:], "pi05_action_is_pad": action_is_pad[2:]},
    ]
    reduction = PI05FlowLoss().packed_reduction_callback(microbatches, {"action_dim": ACTION_DIM}, "pi05_flow")
    kept = [(CHUNK_SIZE + CHUNK_SIZE - 1) * ACTION_DIM, 1 * ACTION_DIM]
    assert reduction.reporting_weights == tuple(float(count) for count in kept)
    assert reduction.loss_scales == tuple(count / sum(kept) for count in kept)
    unpadded = PI05FlowLoss().packed_reduction_callback([{"pi05_actions": actions}], {"action_dim": 2}, "pi05_flow")
    assert unpadded.reporting_weights == (3.0 * CHUNK_SIZE * 2,)


def _pipeline_loss(model, kwargs, context, config, *, pack, meta=None):
    request = {"kwargs": kwargs, "context": context, "processing": {"loss_fn": "pi05_flow", "config": config}}
    _, batch, request_meta, processing = unpack_batch(request)
    return run_pipeline(
        PlainEngine(model),
        (),
        batch,
        {**request_meta, **(meta or {})},
        processing,
        "cpu",
        backward="loss_only",
        pack=pack,
        return_tensors=True,
    )


@pytest.mark.parametrize("pack", [False, True])
def test_run_pipeline_keeps_rows_padded_and_computes_the_masked_loss(model, pack):
    batch = tiny_batch()
    action_is_pad = padded_steps()
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    result = _pipeline_loss(
        model, kwargs, context_of(batch, action_is_pad=action_is_pad), {"action_dim": ACTION_DIM}, pack=pack
    )
    output = model(**{key: value for key, value in batch.items()})
    predicted, target = output.logits, output[pi05_flow.VELOCITY_TARGET_KEY]
    expected = (predicted - target).square()[:, :, :ACTION_DIM][~action_is_pad].mean()
    # A few fp32 ulps, relative: a masked sum over the count against a mean of the selected elements.
    torch_assert_close(result["loss_tensor"], expected, rtol=1e-6, atol=0)
    assert result["metrics"]["action_steps_count"] == int((~action_is_pad).sum())
    assert not result.get("batch")  # logits, the model's loss and the target are dropped from the response
    # With no action_is_pad, the loss is LeRobot's on the same forward.
    plain = _pipeline_loss(model, kwargs, context_of(batch), {"action_dim": ACTION_DIM}, pack=pack)
    torch_assert_equal(plain["loss_tensor"], lerobot_loss(predicted, target, ACTION_DIM))


def test_gradient_accumulation_microbatches_combine_to_the_whole_batch_loss_and_gradient(model):
    batch = tiny_batch(batch_size=4)
    action_is_pad = torch.zeros(4, CHUNK_SIZE, dtype=torch.bool)
    action_is_pad[1, 2:] = True
    action_is_pad[3, 1:] = True
    config = {"action_dim": ACTION_DIM}
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    context = context_of(batch, action_is_pad=action_is_pad)

    model.zero_grad()
    whole = _pipeline_loss(model, kwargs, context, config, pack=False)
    whole["loss_tensor"].backward()
    whole_grads = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None
    }

    # As the worker does: unpack (context rows move to the batch), split into microbatches, one reduction over them.
    _, rows, meta, processing = unpack_batch({"kwargs": kwargs, "context": context, "processing": {"config": config}})
    microbatches = split_dict(rows, 2)
    reduction = resolve_packed_loss_reduction(
        {"loss_fn": "pi05_flow", "config": config}, [{**meta, **mb} for mb in microbatches]
    )
    model.zero_grad()
    losses = []
    for microbatch, scale in zip(microbatches, reduction.loss_scales):
        result = run_pipeline(
            PlainEngine(model),
            (),
            microbatch,
            meta,
            {"loss_fn": "pi05_flow", "config": config},
            "cpu",
            backward="loss_only",
            pack=False,
            return_tensors=True,
        )
        (result["loss_tensor"] * scale).backward()
        losses.append(result["avg_loss"])
    torch_assert_close(
        torch.tensor(combine_packed_losses(losses, reduction)), whole["loss_tensor"].detach(), rtol=0, atol=1e-6
    )
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            # fp32 summation order differs between one batch and two microbatches.
            torch_assert_close(parameter.grad, whole_grads[name], rtol=0, atol=1e-6, msg=name)


PACK_MULTIPLE = 16


def packed_call(batch: dict, context: dict, *, fold_padding: bool = True) -> dict:
    """The packed ``[1, T]`` call a dss worker sends for ``batch``: Arctic's packing (declared per-sample keys left as rows),
    padded to a multiple of 16 tokens, with the padding folded into the last row's ``cu_seqlens`` segment."""
    attention_mask = batch["attention_mask"]
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    request = {
        "input_ids": batch["input_ids"],
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "context": context,
    }
    # The defaults, as dss calls them: the loss's declared per_sample_keys keep its leaves as rows.
    packed, metadata = pack_microbatch(request)
    packed, metadata = pad_packed_microbatch(packed, metadata, PACK_MULTIPLE)
    # What the dss worker puts on the context: one segment per row, the padding folded into the last.
    cu_seqlens = window_cu_seqlens(metadata, 1, 0) if fold_padding else metadata.cu_seqlens
    return {**packed, "cu_seqlens": cu_seqlens}


def test_packing_leaves_the_pi05_rows_whole_and_pads_with_position_zero():
    batch = tiny_batch()
    context = context_of(batch, action_is_pad=padded_steps())
    call = packed_call(batch, context)
    tokens = int(batch["attention_mask"].sum())
    assert call["input_ids"].shape == (1, PACK_MULTIPLE * -(-tokens // PACK_MULTIPLE))
    assert tokens % PACK_MULTIPLE != 0  # the case has a padded tail
    assert bool((call["position_ids"][0, tokens:] == 0).all())
    assert "attention_mask" not in call
    for key, value in context.items():
        assert call["context"][key] is value
    assert int(call["cu_seqlens"][-1]) == call["input_ids"].shape[1]


def test_packing_with_the_defaults_keeps_an_action_chunk_as_wide_as_the_prompt_whole():
    # dss dispatch packs with the defaults (sp/data_plane.py _pack_group, packed_group_shards). With chunk_size equal
    # to the prompt width, [B, chunk, ...] reads as [B, S, ...]: only the loss's declared per_sample_keys keep it rows.
    batch = tiny_batch()
    rows, width = batch["input_ids"].shape
    context = {
        **context_of(batch, action_is_pad=torch.zeros(rows, width, dtype=torch.bool)),
        "pi05_actions": torch.randn(rows, width, MAX_ACTION_DIM),
        "pi05_noise": torch.randn(rows, width, MAX_ACTION_DIM),
    }
    call = packed_call(batch, context)
    for key, value in context.items():
        assert call["context"][key] is value, key
    assert call["input_ids"].shape[1] != width


def test_a_packed_call_is_rebuilt_into_the_padded_rows():
    batch = tiny_batch()
    call = packed_call(batch, context_of(batch))
    input_ids, attention_mask = rebuild_packed_rows(call["input_ids"], call["position_ids"], call["cu_seqlens"], 3)
    # The longest row is the full width; every row's real tokens and mask come back, the folded tail does not.
    torch_assert_equal(attention_mask, batch["attention_mask"])
    torch_assert_equal(input_ids * attention_mask, batch["input_ids"] * batch["attention_mask"])
    last_segment = int(call["cu_seqlens"][-1] - call["cu_seqlens"][-2])
    assert int(attention_mask[-1].sum()) < last_segment  # cu_seqlens[-1] alone would have kept the padding
    unfolded = packed_call(batch, context_of(batch), fold_padding=False)
    for got, want in zip(
        rebuild_packed_rows(unfolded["input_ids"], unfolded["position_ids"], unfolded["cu_seqlens"], 3),
        (input_ids, attention_mask),
    ):
        torch_assert_equal(got, want)


@pytest.mark.parametrize("fold_padding", [True, False])
def test_run_pipeline_on_a_packed_call_matches_the_padded_call(model, fold_padding):
    batch = tiny_batch()
    action_is_pad = padded_steps()
    config = {"action_dim": ACTION_DIM}
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    padded = _pipeline_loss(model, kwargs, context_of(batch, action_is_pad=action_is_pad), config, pack=False)

    call = packed_call(batch, context_of(batch, action_is_pad=action_is_pad), fold_padding=fold_padding)
    packed_kwargs = {"input_ids": call["input_ids"], "position_ids": call["position_ids"]}
    meta = {"cu_seqlens": call["cu_seqlens"]}
    for pack in (False, True):
        result = _pipeline_loss(model, packed_kwargs, call["context"], config, pack=pack, meta=meta)
        torch_assert_equal(result["loss_tensor"], padded["loss_tensor"])
        assert result["metrics"]["action_steps_count"] == padded["metrics"]["action_steps_count"]


def _packed_context(**change):
    batch = tiny_batch()
    call = packed_call(batch, context_of(batch))
    context = {
        "input_ids": call["input_ids"],
        "position_ids": call["position_ids"],
        "cu_seqlens": call["cu_seqlens"],
        **call["context"],
    }
    context.update(change)
    return context


def _shifted_boundary():
    cu_seqlens = _packed_context()["cu_seqlens"].clone()
    cu_seqlens[1] += 1  # row 0's segment takes row 1's first token
    return cu_seqlens


def _extra_real_row():
    context = _packed_context()
    cu_seqlens = context["cu_seqlens"]
    # Four rows of tokens for three samples: split the last row in two.
    middle = int(cu_seqlens[-2]) + 3
    positions = context["position_ids"].clone()
    positions[0, middle:] = torch.arange(positions.shape[1] - middle)
    return {
        "cu_seqlens": torch.cat([cu_seqlens[:-1], torch.tensor([middle]), cu_seqlens[-1:]]),
        "position_ids": positions,
    }


@pytest.mark.parametrize(
    "change, match",
    [
        ({"cu_seqlens": None}, "no cu_seqlens"),
        ({"position_ids": None}, "position_ids"),
        ({"cu_seqlens": torch.tensor([0, 5])}, "1 cu_seqlens rows for 3 samples"),
        ({"cu_seqlens": torch.tensor([0, 9, 4, 30])}, "must start at 0, not decrease"),
        ({"cu_seqlens": torch.tensor([1.0, 2.0])}, "integer row boundaries"),
        ({"cu_seqlens": "shifted"}, "row 0"),
        ({"extra": "row"}, "4 cu_seqlens rows for 3 samples"),
        ({"sp_size": 2}, "sequence parallelism"),
    ],
)
def test_a_packed_call_without_a_fitting_row_plan_is_refused(change, match):
    if change.get("cu_seqlens") == "shifted":
        change = {"cu_seqlens": _shifted_boundary()}
    if change.get("extra") == "row":
        change = _extra_real_row()
    context = _packed_context(**change)
    if context["cu_seqlens"] is None:
        del context["cu_seqlens"]
    config = {"action_dim": ACTION_DIM}
    with pytest.raises(PI05PackedCallError, match=match):
        PI05FlowLoss().validation_callback(context, config)
    # The forward callback refuses on its own too: run_pipeline may skip validation.
    with pytest.raises(PI05PackedCallError, match=match):
        PI05FlowLoss().model_forward_callback({}, context, config, [])


def test_a_packed_call_under_a_sequence_parallel_group_is_refused(monkeypatch):
    monkeypatch.setattr(pi05_flow, "_get_sequence_parallel_group", lambda: object())
    with pytest.raises(PI05PackedCallError, match="sequence parallelism"):
        PI05FlowLoss().model_forward_callback({}, _packed_context(), {"action_dim": ACTION_DIM}, [])


def test_a_dss_window_without_tail_padding_and_flat_tokens_is_rebuilt():
    """dss at sp 1 pads to a multiple of 1 (no tail, cu_seqlens[-1] == T) and its meta carries input_ids as [T]."""
    batch = tiny_batch()
    attention_mask = batch["attention_mask"]
    request = {
        "input_ids": batch["input_ids"],
        "attention_mask": attention_mask,
        "position_ids": (attention_mask.cumsum(-1) - 1).clamp(min=0),
    }
    packed, metadata = pack_microbatch(request)
    packed, metadata = pad_packed_microbatch(packed, metadata, 1)
    cu_seqlens = window_cu_seqlens(metadata, 1, 0)
    assert int(cu_seqlens[-1]) == packed["input_ids"].shape[1] == int(attention_mask.sum())
    input_ids, rebuilt_mask = rebuild_packed_rows(
        packed["input_ids"].reshape(-1), packed["position_ids"].reshape(-1), cu_seqlens, 3
    )
    torch_assert_equal(rebuilt_mask, attention_mask)
    torch_assert_equal(input_ids * rebuilt_mask, batch["input_ids"] * attention_mask)
