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
"""Per-sample leaves through ``pack_microbatch`` / ``pad_packed_microbatch``, the Arctic calls dss dispatch makes
(sp/data_plane.py ``_pack_group`` and ``packed_group_shards``) with their defaults: a leaf a registered loss declares
per-sample (``BaseLoss.per_sample_keys``) stays rows even when its shape reads as ``[B, S]``, and the rest packs as
it did. CPU only."""

from __future__ import annotations

import pytest
import torch

from arctic_platform.common import registry
from arctic_platform.common.packing.layout import PackedLayout
from arctic_platform.common.packing.layout import pack_with_layout
from arctic_platform.common.packing.layout import unshared_groups
from arctic_platform.common.packing.pack import pack_microbatch
from arctic_platform.common.packing.pack import pad_packed_microbatch
from arctic_platform.registry import RegistryValidationError
from arctic_platform.rl.processors import BaseLoss
from arctic_platform.testing_utils import torch_assert_equal

ROWS = 3
SEQ = 4


class _PerRowActionsLoss(BaseLoss):
    """A loss whose batch carries per-row action chunks, as pi0.5's does."""

    name = "_test_per_row_actions"
    per_sample_keys = frozenset({"pi05_actions", "pi05_action_is_pad"})

    def loss(self, model_outputs, batch, meta, config, device):
        raise NotImplementedError


def request(key: str = "pi05_actions") -> dict:
    """Rows of 4, 2 and 3 tokens; ``key`` is ``[B, chunk, dim]`` with ``chunk == S``, so it reads as per-token."""
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])
    return {
        "input_ids": torch.arange(ROWS * SEQ).reshape(ROWS, SEQ),
        "attention_mask": attention_mask,
        "position_ids": (attention_mask.cumsum(-1) - 1).clamp(min=0),
        "context": {
            key: torch.arange(ROWS * SEQ * 2, dtype=torch.float32).reshape(ROWS, SEQ, 2),
            "pi05_action_is_pad": torch.zeros(ROWS, SEQ, dtype=torch.bool),
            "loss_mask": attention_mask.clone(),
        },
    }


def test_the_defaults_keep_a_registered_loss_per_sample_leaves_whole():
    assert _PerRowActionsLoss.per_sample_keys <= registry.DECLARED_PER_SAMPLE_KEYS
    sent = request()
    packed, metadata = pack_microbatch(sent)
    assert metadata.padded_tokens == 9
    assert packed["input_ids"].tolist() == [[0, 1, 2, 3, 4, 5, 8, 9, 10]]
    for key in ("pi05_actions", "pi05_action_is_pad"):
        assert packed["context"][key] is sent["context"][key]
    assert tuple(packed["context"]["loss_mask"].shape) == (1, 9)
    padded, padded_metadata = pad_packed_microbatch(packed, metadata, 4)
    assert padded_metadata.padded_tokens == 12
    for key in ("pi05_actions", "pi05_action_is_pad"):
        assert padded["context"][key] is sent["context"][key]
    assert tuple(padded["context"]["loss_mask"].shape) == (1, 12)
    assert padded["position_ids"][0, 9:].tolist() == [0, 0, 0]


def test_pack_with_layout_keeps_the_declared_leaves_whole_too():
    sent = request()
    groups, shared = unshared_groups(ROWS)
    layout = PackedLayout.build(sent["attention_mask"], groups, shared, sent["position_ids"])
    packed = pack_with_layout(sent, layout, label_shift=0)
    for key in ("pi05_actions", "pi05_action_is_pad"):
        assert packed["context"][key] is sent["context"][key]
    torch_assert_equal(packed["context"]["loss_mask"], pack_microbatch(request())[0]["context"]["loss_mask"])


def test_without_the_declaration_the_defaults_flatten_a_row_leaf(monkeypatch):
    # What the declaration prevents: a [B, S, ...] per-row leaf is taken for per-token.
    monkeypatch.setattr(registry, "DECLARED_PER_SAMPLE_KEYS", set())
    packed, metadata = pack_microbatch(request())
    assert tuple(packed["context"]["pi05_actions"].shape) == (1, 9, 2)
    padded, _ = pad_packed_microbatch(packed, metadata, 4)
    assert tuple(padded["context"]["pi05_actions"].shape) == (1, 12, 2)


def test_named_per_sample_keys_pass_through_and_the_rest_packs_as_before():
    sent = request("chunks")  # declared by no loss
    default, default_metadata = pack_microbatch(request("chunks"))
    assert tuple(default["context"]["chunks"].shape) == (1, 9, 2)
    packed, metadata = pack_microbatch(sent, per_sample_keys=frozenset({"chunks"}))
    assert packed["context"]["chunks"] is sent["context"]["chunks"]
    torch_assert_equal(metadata.cu_seqlens, default_metadata.cu_seqlens)
    for key in ("input_ids", "position_ids"):
        torch_assert_equal(packed[key], default[key])
    torch_assert_equal(packed["context"]["loss_mask"], default["context"]["loss_mask"])

    padded, _ = pad_packed_microbatch(packed, metadata, 4, per_sample_keys=frozenset({"chunks"}))
    default_padded, _ = pad_packed_microbatch(default, default_metadata, 4)
    assert padded["context"]["chunks"] is sent["context"]["chunks"]
    for key in ("input_ids", "position_ids"):
        torch_assert_equal(padded[key], default_padded[key])
    torch_assert_equal(padded["context"]["loss_mask"], default_padded["context"]["loss_mask"])


def test_a_loss_class_declares_per_sample_keys_as_a_frozenset_of_names():
    with pytest.raises(RegistryValidationError, match="per_sample_keys"):

        class _ListedKeys(BaseLoss):
            name = "_test_listed_per_sample_keys"
            per_sample_keys = ["pi05_actions"]  # type: ignore[assignment]

            def loss(self, model_outputs, batch, meta, config, device):
                raise NotImplementedError
