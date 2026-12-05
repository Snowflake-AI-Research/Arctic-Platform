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
"""CPU tests for ``meta["pre_scale_grads"]`` and the weights-only HF export of ``DeepSpeedWorker``.

The worker methods are called unbound on a stub holding a tiny module (no Ray, no ZeRO partitioning).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import deepspeed.utils
import torch
from safetensors.torch import load_file

from arctic_platform.common.deepspeed_worker import DeepSpeedWorker
from arctic_platform.testing_utils import torch_assert_close

Worker = DeepSpeedWorker.__ray_metadata__.modified_class


def _stub(model, rank=0):
    return SimpleNamespace(engine=SimpleNamespace(module=model), rank=rank)


def test_scale_held_grads_scales_trainable_params_only(monkeypatch):
    monkeypatch.setattr(deepspeed.utils, "safe_get_local_grad", lambda p: p.grad)
    monkeypatch.setattr(deepspeed.utils, "safe_set_local_grad", lambda p, g: setattr(p, "grad", g))
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 2))
    model[1].requires_grad_(False)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    model[0].bias.grad = None  # a trainable parameter without a gradient yet is skipped

    Worker._scale_held_grads(_stub(model), 0.25)

    torch_assert_close(model[0].weight.grad, torch.full_like(model[0].weight, 0.25))
    assert model[0].bias.grad is None
    torch_assert_close(model[1].weight.grad, torch.ones_like(model[1].weight))  # frozen: untouched


def test_export_hf_weights_writes_sharded_bf16_safetensors(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 4))
    out = tmp_path / "hf"

    returned = Worker.export_hf_weights(_stub(model), str(out), shard_bytes=600)

    assert returned == str(out)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    files = sorted(set(index["weight_map"].values()))
    assert len(files) > 1  # 600-byte shards force a split
    assert set(index["weight_map"]) == {name for name, _ in model.named_parameters()}
    tensors = {}
    for f in files:
        tensors.update(load_file(str(out / f)))
    for name, param in model.named_parameters():
        assert tensors[name].dtype == torch.bfloat16
        torch_assert_close(tensors[name].float(), param.detach().to(torch.bfloat16).float())


def test_export_hf_weights_non_zero_rank_writes_nothing(tmp_path):
    model = torch.nn.Linear(4, 4)
    assert Worker.export_hf_weights(_stub(model, rank=1), str(tmp_path / "hf")) is None
    assert not (tmp_path / "hf").exists()
