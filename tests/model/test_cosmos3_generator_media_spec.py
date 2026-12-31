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
"""The ``cosmos3_generator`` loader when a media spec is registered for ``cosmos3_omni``. CPU only.

With such a spec the loader hands the reasoner build to the ``huggingface`` loader. These tests register the Qwen-VL
media spec for ``cosmos3_omni`` for their own duration (``media_spec`` fixture) and build the generator with its own
options set: the build succeeds, the ``huggingface`` loader sees only the options it declares, the settings both
loaders share reach the reasoner, and the reasoner equals the one the ``huggingface`` loader and the no-spec path
build. Built on the tiny random checkpoint in the published Cosmos3 Omni layout (``cosmos3_checkpoint``).
"""

from __future__ import annotations

import pytest
import torch

from arctic_platform.common.packing import media_spec as media_spec_module
from arctic_platform.generation import generation_parameters
from arctic_platform.generation import training_to_parameter_name
from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loaders import cosmos3_generator
from arctic_platform.model.loaders import huggingface
from arctic_platform.testing_utils import torch_assert_equal
from tests.model import cosmos3_checkpoint as ckpt

LOADER = "cosmos3_generator"
GENERATION_KEYS = ["moe_gen", "time_embedder", "vae2llm", "llm2vae"]
GROUPS = {"sp_group": None}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return ckpt.write_cosmos3_checkpoint(tmp_path_factory.mktemp("cosmos3") / "nano")


@pytest.fixture
def media_spec(monkeypatch):
    """Register the Qwen-VL media spec for ``cosmos3_omni`` for one test; the registry is restored after it.

    Set whether or not this Arctic Platform registers one, so the test does not depend on the registry.
    """
    monkeypatch.setitem(
        media_spec_module._MEDIA_SPECS, cosmos3_generator.COSMOS3_MODEL_TYPE, media_spec_module.QWEN_VL_MEDIA_SPEC
    )
    yield media_spec_module.QWEN_VL_MEDIA_SPEC


@pytest.fixture
def huggingface_calls(monkeypatch):
    """Every context the ``huggingface`` loader is called with, in order."""
    calls: list[LoaderContext] = []
    load = huggingface.load_huggingface

    def spy(ctx):
        calls.append(ctx)
        return load(ctx)

    monkeypatch.setattr(huggingface, "load_huggingface", spy)
    return calls


def _spec(path, *, loader=LOADER, dtype="bfloat16", attn="sdpa", **kwargs) -> ModelSpec:
    return ModelSpec(model_path_or_name=str(path), dtype=dtype, attn_implementation=attn, loader=loader, **kwargs)


def _generator(path, **kwargs):
    kwargs.setdefault("loader_options", {"trainable_keys": GENERATION_KEYS})
    return build_model(_spec(path, **kwargs), parallel_groups=GROUPS).model


def _tower(model) -> set[str]:
    return {training_to_parameter_name(name) for name in generation_parameters(model)}


def _inputs() -> dict:
    return {"input_ids": torch.tensor([[3, 17, 42, 8, 64, 5, 29]])}


def _assert_same_reasoner(generator, reasoner) -> None:
    parameters = dict(generator.named_parameters())
    reasoner_parameters = dict(reasoner.named_parameters())
    assert set(parameters) == set(reasoner_parameters) | _tower(generator)
    for name, parameter in reasoner_parameters.items():
        assert parameters[name].dtype == parameter.dtype, name
        torch_assert_equal(parameters[name].detach(), parameter.detach(), msg=name)
    with torch.no_grad():
        torch_assert_equal(generator(**_inputs()).logits, reasoner(**_inputs()).logits)


# ---- the hand-off with generator options set -------------------------------------------------------------------


def test_generator_options_build_with_a_registered_media_spec(checkpoint, media_spec, huggingface_calls):
    model = _generator(checkpoint)
    assert len(huggingface_calls) == 1
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == _tower(model)


def test_the_huggingface_loader_sees_only_its_own_options(checkpoint, media_spec, huggingface_calls):
    spec = _spec(checkpoint, loader_options={"trainable_keys": GENERATION_KEYS})
    build_model(spec, parallel_groups=GROUPS)
    (ctx,) = huggingface_calls
    assert ctx.spec.loader == "huggingface"
    assert ctx.spec.loader_options == {}
    assert ctx.parallel_groups is GROUPS
    assert ctx.spec.model_dump(exclude={"loader", "loader_options"}) == spec.model_dump(
        exclude={"loader", "loader_options"}
    )
    # the generator's own spec is not changed by the hand-off
    assert spec.loader == LOADER and spec.loader_options == {"trainable_keys": GENERATION_KEYS}


def test_an_option_both_loaders_declare_keeps_its_value(checkpoint):
    # The generator declares no huggingface option today; a spec carrying one stands in for a future shared option.
    spec = _spec(checkpoint).model_copy(
        update={"loader_options": {"trainable_keys": GENERATION_KEYS, "fp32_parity": False, "fp32_residual": False}}
    )
    ctx = cosmos3_generator.huggingface_context(LoaderContext(spec=spec, parallel_groups=GROUPS))
    assert ctx.spec.loader_options == {"fp32_parity": False, "fp32_residual": False}
    assert huggingface.HuggingfaceOptions.model_validate(ctx.spec.loader_options).fp32_parity is False


@pytest.mark.parametrize(("dtype", "attn"), [("float32", "eager"), ("bfloat16", "sdpa")])
def test_shared_settings_reach_the_reasoner(checkpoint, media_spec, dtype, attn):
    model = _generator(checkpoint, dtype=dtype, attn=attn)
    assert model.config._attn_implementation == attn
    assert model.config.get_text_config()._attn_implementation == attn
    assert {parameter.dtype for parameter in model.parameters()} == {getattr(torch, dtype)}


def test_the_reasoner_equals_the_huggingface_loader_one(checkpoint, media_spec):
    generator = _generator(checkpoint, dtype="float32")
    reasoner = build_model(_spec(checkpoint, loader="huggingface", dtype="float32"), parallel_groups=GROUPS).model
    assert type(reasoner).__name__ == type(generator).__name__
    _assert_same_reasoner(generator, reasoner)


# ---- the no-spec path is unchanged -----------------------------------------------------------------------------


def test_the_registered_spec_build_equals_the_no_spec_build(checkpoint, monkeypatch, huggingface_calls):
    # The no-spec half: no spec for cosmos3_omni whether or not this Arctic Platform registers one (restored after).
    monkeypatch.delitem(media_spec_module._MEDIA_SPECS, cosmos3_generator.COSMOS3_MODEL_TYPE, raising=False)
    assert media_spec_module.media_spec_for(cosmos3_generator.COSMOS3_MODEL_TYPE) is None
    without = _generator(checkpoint, dtype="float32")
    assert huggingface_calls == []
    monkeypatch.setitem(
        media_spec_module._MEDIA_SPECS, cosmos3_generator.COSMOS3_MODEL_TYPE, media_spec_module.QWEN_VL_MEDIA_SPEC
    )
    with_spec = _generator(checkpoint, dtype="float32")
    assert len(huggingface_calls) == 1
    with_parameters = dict(with_spec.named_parameters())
    assert with_parameters.keys() == dict(without.named_parameters()).keys()
    for name, parameter in without.named_parameters():
        other = with_parameters[name]
        torch_assert_equal(other.detach(), parameter.detach(), msg=name)
        assert other.requires_grad == parameter.requires_grad, name
    with torch.no_grad():
        torch_assert_equal(with_spec(**_inputs()).logits, without(**_inputs()).logits)
