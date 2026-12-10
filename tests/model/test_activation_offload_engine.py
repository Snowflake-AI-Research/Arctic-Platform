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

from __future__ import annotations

import types

import pytest
from pydantic import ValidationError

from arctic_platform.model.config import ActivationOffloadPatch
from arctic_platform.model.config import Patches
from arctic_platform.model.patches import activation_offload as offload_patch

_DS_HF = "deepspeed.runtime.activation_checkpointing.hf_tiled_rematerialization"


def test_engine_defaults_to_arctic():
    assert ActivationOffloadPatch().engine == "arctic"
    assert ActivationOffloadPatch(engine="framework").engine == "framework"
    with pytest.raises(ValidationError):
        ActivationOffloadPatch(engine="torch")


def test_old_deepspeed_engine_value_is_rejected():
    with pytest.raises(ValidationError):
        ActivationOffloadPatch(engine="deepspeed")


@pytest.mark.parametrize("gradient_checkpointing", [True, 1])
def test_framework_engine_accepts_per_layer_checkpointing(gradient_checkpointing):
    patches = Patches(gradient_checkpointing=gradient_checkpointing, activation_offload={"engine": "framework"})
    assert patches.activation_offload.engine == "framework"


def test_framework_engine_rejects_periodic_checkpointing():
    with pytest.raises(ValidationError, match="every layer"):
        Patches(gradient_checkpointing=2, activation_offload={"engine": "framework"})
    # The Arctic Platform engine keeps working with periodic checkpointing.
    assert Patches(gradient_checkpointing=2, activation_offload={}).activation_offload.engine == "arctic"


def test_patch_dispatches_on_engine(monkeypatch):
    calls = []
    monkeypatch.setattr(offload_patch, "_enable_framework_offload", lambda model: calls.append("framework"))
    from arctic_platform.model.implementations.gpu import activation_offload as arctic_impl

    monkeypatch.setattr(arctic_impl, "install_activation_offload", lambda *a, **k: calls.append("arctic"))
    model = types.SimpleNamespace(base_model=None)
    for engine in ("framework", "arctic"):
        spec = types.SimpleNamespace(
            patches=types.SimpleNamespace(activation_offload=ActivationOffloadPatch(engine=engine))
        )
        offload_patch.apply_activation_offload(model, types.SimpleNamespace(spec=spec))
    assert calls == ["framework", "arctic"]


def test_deepspeed_engine_replaces_every_layer_checkpoint_function(monkeypatch):
    pytest.importorskip(_DS_HF)
    import deepspeed
    import deepspeed.runtime.activation_checkpointing.checkpointing as ds_ckpt
    from transformers import Qwen3Config
    from transformers import Qwen3ForCausalLM
    from transformers.modeling_layers import GradientCheckpointingLayer

    # The helper sets process-global DeepSpeed checkpointing state; restore it after the test.
    monkeypatch.setattr(ds_ckpt, "_cpu_offload_engine", getattr(ds_ckpt, "_cpu_offload_engine", None), raising=False)
    configured = []
    monkeypatch.setattr(deepspeed.checkpointing, "configure", lambda *a, **k: configured.append(k))
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=64,
    )
    model = Qwen3ForCausalLM(config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    offload_patch._enable_framework_offload(model)
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    assert len(layers) == 2
    assert all(
        m.gradient_checkpointing and m._gradient_checkpointing_func is ds_ckpt.non_reentrant_checkpoint for m in layers
    )
    assert configured and configured[0].get("checkpoint_in_cpu") is True
