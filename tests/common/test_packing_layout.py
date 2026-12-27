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

"""PackedLayout: gather pack/unpack, sharing-off vs pack_microbatch, prefix attention, lifetime, gates.

Attention numerics run on CPU through ``flash_attn_varlen_reference`` (pure torch, bottom-right causal).
Nothing here imports the model stack; ``tests/model/test_packed_layout_continuation.py`` drives the
Arctic-Platform and Hugging Face attention modules.
"""

import sys
import threading
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import CheckpointError
from torch.utils.checkpoint import checkpoint
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from arctic_platform.common.packing import IGNORE_INDEX
from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.packing import PackedLayout
from arctic_platform.common.packing import cu_seqlens_from_position_ids
from arctic_platform.common.packing import layout as layout_module
from arctic_platform.common.packing import pack_microbatch
from arctic_platform.common.packing import pack_with_layout
from arctic_platform.common.packing import require_identical_prefixes
from arctic_platform.common.packing import require_no_prefix_sharing
from arctic_platform.common.packing import require_prefix_continuation
from arctic_platform.common.packing import shared_prefix_length
from arctic_platform.common.packing import skip_share_if_router_disagree
from arctic_platform.common.packing import using_layout
from arctic_platform.common.packing.layout import LAYOUT_ATTR
from arctic_platform.common.packing.layout import _scoring_positions
from arctic_platform.common.packing.layout import dense_causal_attention
from arctic_platform.common.packing.layout import get_active_packed_layout
from arctic_platform.common.packing.layout import get_stashed_layout
from arctic_platform.common.packing.layout import layout_for_position_ids
from arctic_platform.common.packing.layout import prefix_varlen_args
from arctic_platform.common.packing.layout import register_hf_prefix_attention
from arctic_platform.common.packing.layout import register_native_prefix_attention
from arctic_platform.common.packing.layout import require_dense_attention_layout
from arctic_platform.common.packing.layout import unshared_groups
from arctic_platform.testing_utils import flash_attn_varlen_reference
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

# float64 attention on CPU: different segment lengths change only the softmax reduction order.
F64_ATOL = 1e-12
# The autouse fixture below replaces it; this is the real one.
_INSTALLED_VERSION = layout_module._installed_version
_FA4_VARLEN_BACKWARD_AVAILABLE = layout_module._fa4_varlen_backward_available


@pytest.fixture(autouse=True)
def _reference_flash_attn(monkeypatch):
    """The reference kernel stands in for flash-attn 2.8, FA3 and FA4 here, installed or not."""
    monkeypatch.setattr(
        layout_module, "_installed_version", {"flash_attn": (2, 8), "flash_attn_3": (3, 0), "flash_attn_4": (4, 0)}.get
    )
    monkeypatch.setattr(layout_module, "_fa4_varlen_backward_available", lambda: True)


@register_native_prefix_attention
class FlashAttention(nn.Module):
    """Minimal varlen attention under the name the mixer allowlist accepts for Arctic-Platform flash attention."""

    def __init__(self, hidden=16, heads=4, kv_heads=2, sliding_window=None):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, hidden // heads
        self.q = nn.Linear(hidden, heads * self.head_dim, bias=False)
        self.kv = nn.Linear(hidden, 2 * kv_heads * self.head_dim, bias=False)
        self.sliding_window = sliding_window
        self._flash_attn_version = 2

    def forward(self, hidden, cu_seqlens=None, max_seqlen=None):
        q = self.q(hidden).view(-1, self.heads, self.head_dim)
        k, v = self.kv(hidden).view(-1, 2 * self.kv_heads, self.head_dim).chunk(2, dim=1)
        k, v, cu_q, cu_k, _, _ = prefix_varlen_args(k, v, cu_seqlens, max_seqlen, get_stashed_layout(self))
        window = (-1, -1) if self.sliding_window is None else (self.sliding_window - 1, 0)
        return flash_attn_varlen_reference(q, k, v, cu_q, cu_k, causal=True, window_size=window).flatten(1)


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Stand-in whose class name marks the model as MoE."""


class MoeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = FlashAttention()
        self.moe = Qwen3MoeSparseMoeBlock()


def _rows(lengths, pad=None, left_pad=0):
    width = (pad or max(lengths)) + left_pad
    batch_size = len(lengths)
    ids = torch.zeros(batch_size, width, dtype=torch.long)
    pos = torch.zeros(batch_size, width, dtype=torch.long)
    labels = torch.full((batch_size, width), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros(batch_size, width, dtype=torch.long)
    token = 10
    for row, length in enumerate(lengths):
        start = left_pad
        end = start + length
        mask[row, start:end] = 1
        pos[row, start:end] = torch.arange(length)
        ids[row, start:end] = torch.arange(token, token + length)
        labels[row, start:end] = torch.arange(length)
        token += length
    return {
        "input_ids": ids,
        "position_ids": pos,
        "labels": labels,
        "attention_mask": mask,
    }


def test_pack_with_layout_refuses_media_leaves():
    # A media leaf's leading dimension counts patches or images, so the [B, S] rule could mis-slice it, and a
    # layout does not renumber the row ids of its items.
    batch, layout = _shared_layout(lengths=(4, 4))
    pixels = torch.zeros(2, 4)
    with pytest.raises(MediaBatchError, match="pixel_values"):
        pack_with_layout({**batch, "pixel_values": pixels}, layout, label_shift=0)
    with pytest.raises(MediaBatchError, match="pixel_values"):
        pack_with_layout({**batch, "context": {"pixel_values": pixels}}, layout, label_shift=0)


def _shared_layout(lengths=(4, 4), shared=3, **build_kwargs):
    batch = _rows(list(lengths))
    for row in range(1, len(lengths)):
        batch["input_ids"][row, :shared] = batch["input_ids"][0, :shared]
    batch["labels"][:, :shared] = IGNORE_INDEX
    layout = PackedLayout.build(
        batch["attention_mask"],
        [list(range(len(lengths)))],
        [shared],
        batch["position_ids"],
        input_ids=batch["input_ids"],
        **build_kwargs,
    )
    return batch, layout


def test_sharing_off_matches_pack_microbatch():
    batch = _rows([3, 2, 4], pad=5)
    groups, shared = unshared_groups(3)
    layout = PackedLayout.build(batch["attention_mask"], groups, shared, batch["position_ids"])
    packed_layout = pack_with_layout(batch, layout, label_shift=0)
    packed_base, metadata = pack_microbatch(batch)
    torch_assert_equal(packed_layout["input_ids"], packed_base["input_ids"])
    torch_assert_equal(packed_layout["position_ids"], packed_base["position_ids"])
    torch_assert_equal(layout.cu_seqlens, metadata.cu_seqlens)


def test_row_broadcast_keys_match_pack_microbatch():
    batch = _rows([3, 2, 4], pad=5)
    batch["sampler_kl_weights"] = torch.tensor([0.5, 2.0, 3.0])
    batch["context"] = {"sampler_kl_weights": torch.tensor([1.0, 4.0, 9.0]), "labels": batch["labels"]}
    layout = PackedLayout.build(batch["attention_mask"], *unshared_groups(3), batch["position_ids"])
    packed_layout = pack_with_layout(batch, layout, label_shift=0)
    packed_base, _ = pack_microbatch(batch)
    assert packed_layout.keys() == packed_base.keys()
    for key in ("sampler_kl_weights", "labels", "input_ids"):
        torch_assert_equal(packed_layout[key], packed_base[key], msg=key)
    for key in ("sampler_kl_weights", "labels"):
        torch_assert_equal(packed_layout["context"][key], packed_base["context"][key], msg=key)
    assert packed_layout["sampler_kl_weights"].shape == (1, layout.num_tokens)


def test_row_broadcast_keys_follow_logical_row_under_sharing():
    batch, layout = _shared_layout(lengths=(5, 4))
    batch["sampler_kl_weights"] = torch.tensor([0.5, 2.0])
    packed = pack_with_layout(batch, layout, label_shift=0)
    # Root (3 tokens, gathered from row 0), row 0's continuation (2), row 1's continuation (1).
    torch_assert_equal(packed["sampler_kl_weights"], torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5, 2.0]]))
    torch_assert_equal(packed["sampler_kl_weights"][0], batch["sampler_kl_weights"][layout.logical_row])


def test_pack_with_layout_checks_routed_experts_against_router_replay():
    routed = torch.arange(16).view(2, 4, 2)
    routed[1, :3] = routed[0, :3]
    batch, replayed = _shared_layout(routed_experts=routed)
    packed = pack_with_layout({**batch, "routed_experts": routed}, replayed, label_shift=0)
    torch_assert_equal(packed["routed_experts"][0], replayed.pack(routed))
    with pytest.raises(ValueError, match="carries none"):
        pack_with_layout(batch, replayed, label_shift=0)
    other = routed.clone()
    other[1, 0] += 1
    with pytest.raises(ValueError, match="disagree on a shared prefix cell"):
        pack_with_layout({**batch, "routed_experts": other}, replayed, label_shift=0)

    _, opted_out = _shared_layout(router_replay=False)
    pack_with_layout(batch, opted_out, label_shift=0)
    with pytest.raises(ValueError, match="router_replay=False"):
        pack_with_layout({**batch, "context": {"routed_experts": routed}}, opted_out, label_shift=0)
    _, unstated = _shared_layout()
    with pytest.raises(ValueError, match="were not checked"):
        pack_with_layout({**batch, "routed_experts": routed}, unstated, label_shift=0)
    unshared = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    pack_with_layout({**batch, "routed_experts": routed}, unshared, label_shift=0)


def test_left_padding_is_dropped_on_pack():
    batch = _rows([3, 2], pad=3, left_pad=2)
    groups, shared = unshared_groups(2)
    layout = PackedLayout.build(batch["attention_mask"], groups, shared, batch["position_ids"])
    packed = pack_with_layout(batch, layout, label_shift=0)
    assert packed["input_ids"].shape[-1] == 5
    assert (packed["input_ids"] != 0).all()


def test_shared_prefix_is_written_once():
    batch, layout = _shared_layout()
    packed = pack_with_layout(batch, layout, label_shift=0)
    # root (3) + two continuations (1 each)
    assert packed["input_ids"].shape[-1] == 5
    torch_assert_equal(packed["input_ids"][0, :3], batch["input_ids"][0, :3])
    assert packed["input_ids"][0, 3].item() == batch["input_ids"][0, 3].item()
    assert packed["input_ids"][0, 4].item() == batch["input_ids"][1, 3].item()
    assert layout.num_roots == 1
    assert layout.has_sharing
    torch_assert_equal(layout.cu_seqlens, torch.tensor([0, 3, 4, 5], dtype=torch.int32))
    torch_assert_equal(layout.cu_seqlens_k, torch.tensor([0, 3, 7, 11], dtype=torch.int32))


def test_unpack_restores_shared_prefix_to_every_row():
    batch, layout = _shared_layout()
    restored = layout.unpack(layout.pack(batch["input_ids"]))
    torch_assert_equal(restored, batch["input_ids"])


def test_unpack_accepts_batch_dim_and_single_token():
    batch, layout = _shared_layout()
    packed = layout.pack(batch["input_ids"])
    torch_assert_equal(layout.unpack(packed.unsqueeze(0)), layout.unpack(packed))
    with pytest.raises(ValueError, match="T=5"):
        layout.unpack(packed[:4])

    one = PackedLayout.build(torch.ones(1, 1, dtype=torch.long), [[0]], [0])
    logits = torch.arange(6.0).view(1, 6)  # [T=1, V=6], not [1, T=6]
    torch_assert_equal(one.unpack(logits), logits.view(1, 1, 6))
    # [1, 1, V] with T == 1 reads as a model output [1, T, V] unless told it is [T, 1, V].
    batched = logits.view(1, 1, 6)
    torch_assert_equal(one.unpack(batched), logits.view(1, 1, 6))
    torch_assert_equal(one.unpack(batched, batched=False), logits.view(1, 1, 1, 6))
    with pytest.raises(ValueError, match=r"\[1, T, \.\.\.\]"):
        one.unpack(logits, batched=True)
    torch_assert_equal(layout.unpack(packed, batched=False), layout.unpack(packed))


def test_all_pad_row_gets_no_segment_and_unpacks_as_pad():
    mask = torch.tensor([[1, 1, 1], [0, 0, 0]])
    layout = PackedLayout.build(mask, *unshared_groups(2))
    assert layout.num_segments == 1 and layout.num_tokens == 3
    assert (layout.row_index[1] == -1).all()
    values = torch.tensor([[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]])
    torch_assert_equal(layout.unpack(layout.pack(values), pad_value=-1.0), torch.tensor([[1.0, 2.0, 3.0], [-1.0] * 3]))
    assert pack_with_layout({"attention_mask": mask, "x": values}, layout)["x"].shape == (1, 3)

    ids = torch.tensor([[5, 6, 7, 8], [5, 6, 7, 9], [0, 0, 0, 0]])
    group_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]])
    shared = PackedLayout.build(group_mask, [[0, 1, 2]], [3], input_ids=ids)
    assert shared.has_sharing and shared.num_tokens == 3 + 1 + 1
    lone = PackedLayout.build(group_mask, [[0, 2], [1]], [3, 0], input_ids=ids)
    assert not lone.has_sharing and lone.num_tokens == 8
    empty = PackedLayout.build(torch.zeros(2, 3, dtype=torch.long), [[0, 1]], [2], input_ids=ids[:2, :3])
    assert empty.num_segments == 0 and empty.num_tokens == 0


def test_build_refuses_multi_plane_positions():
    mask = torch.ones(2, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="mrope"):
        PackedLayout.build(mask, *unshared_groups(2), position_ids=torch.zeros(3, 2, 3, dtype=torch.long))


@pytest.mark.parametrize(
    ("groups", "shared", "match"),
    [
        ([[0, 1]], [1, 1], "same length, got 1 and 2"),
        ([[0]], [0], r"partition the batch rows 0\.\.1, got rows \[0\]"),
        ([[0, 1], [1]], [0, 0], r"got rows \[0, 1, 1\]"),
        ([[0, 1], []], [1, 1], r"groups \[1\] are empty"),
        ([[0, 1]], [-1], r"must be >= 0, got -1 for group \[0, 1\]"),
        ([[0], [1]], [5, 0], r"shared length 5 exceeds the valid tokens of group \[0\] \(lengths \[4\]\)"),
        ([[0, 1]], [3], r"at least one continuation token in every row of group \[0, 1\] \(lengths \[4, 3\]\)"),
        # With several rows the prefix check reads the rows first, so it reports the row.
        ([[0, 1]], [9], r"shared length 9 exceeds row 0's 4 valid tokens"),
    ],
)
def test_build_refuses_a_malformed_plan(groups, shared, match):
    batch = _rows([4, 3])
    batch["input_ids"][1, :3] = batch["input_ids"][0, :3]
    with pytest.raises(ValueError, match=match):
        PackedLayout.build(
            batch["attention_mask"], groups, shared, batch["position_ids"], input_ids=batch["input_ids"]
        )


def test_build_refuses_a_missing_input_ids_and_misshapen_position_ids():
    batch = _rows([4, 4])
    with pytest.raises(ValueError, match="input_ids are required when sharing a prefix"):
        PackedLayout.build(batch["attention_mask"], [[0, 1]], [3], batch["position_ids"])
    with pytest.raises(ValueError, match=r"position_ids must be \[B, S\]=\(2, 4\), got \(2, 3\)"):
        PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"][:, :3])


def test_layout_compares_by_identity():
    _, layout = _shared_layout()
    moved = layout.to("cpu")
    assert layout == layout and layout != moved
    assert len({layout, moved}) == 2
    assert moved.origin is layout.origin


def test_pack_gathers_from_one_source_row():
    x = torch.tensor([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], requires_grad=True)
    mask = torch.ones(2, 3, dtype=torch.long)
    ids = torch.tensor([[1, 2, 3], [1, 2, 9]])
    layout = PackedLayout.build(mask, [[0, 1]], [2], torch.arange(3).expand(2, -1), input_ids=ids)
    packed = layout.pack(x)
    packed.sum().backward()
    torch_assert_equal(x.grad, torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]))


def test_identical_prefix_is_required():
    batch = _rows([4, 4], pad=4)
    with pytest.raises(ValueError, match="not token-identical"):
        PackedLayout.build(batch["attention_mask"], [[0, 1]], [3], batch["position_ids"], input_ids=batch["input_ids"])
    with pytest.raises(ValueError, match="not token-identical"):
        require_identical_prefixes(batch["input_ids"], [[0, 1]], [1], batch["attention_mask"])


def test_router_disagreement_skips_share():
    routed = torch.tensor([[1, 2, 3], [1, 9, 3]])
    mask = torch.ones(2, 3, dtype=torch.long)
    assert skip_share_if_router_disagree([[0, 1]], [2], routed, mask) == [0]
    assert skip_share_if_router_disagree([[0, 1]], [1], routed, mask) == [1]


def test_shared_prefix_length_rounds_down_to_chunk():
    assert shared_prefix_length(70, 64) == 64
    assert shared_prefix_length(63, 64) == 0
    assert shared_prefix_length(70, None) == 70


def test_prompt_len_minus_one_keeps_last_prompt_token_in_each_continuation():
    prompt_len = 4
    batch = _rows([6, 7])
    batch["input_ids"][1, :prompt_len] = batch["input_ids"][0, :prompt_len]
    shared = prompt_len - 1
    layout = PackedLayout.build(
        batch["attention_mask"], [[0, 1]], [shared], batch["position_ids"], input_ids=batch["input_ids"]
    )
    torch_assert_equal(layout.cu_seqlens, torch.tensor([0, 3, 6, 10], dtype=torch.int32))
    # Each continuation starts at the last prompt token, whose logits predict the first response token.
    torch_assert_equal(layout.position_ids, torch.tensor([0, 1, 2, 3, 4, 5, 3, 4, 5, 6]))
    torch_assert_equal(layout.src_col[layout.cu_seqlens[1:3].long()], torch.tensor([shared, shared]))
    torch_assert_equal(layout.row_index[:, :shared], torch.tensor([[0, 1, 2], [0, 1, 2]]))
    torch_assert_equal(layout.row_index[:, shared], torch.tensor([3, 6]))


def test_right_padding_sharing_uses_valid_tokens():
    batch = _rows([5, 3], pad=6)
    batch["input_ids"][1, :2] = batch["input_ids"][0, :2]
    layout = PackedLayout.build(
        batch["attention_mask"], [[0, 1]], [2], batch["position_ids"], input_ids=batch["input_ids"]
    )
    torch_assert_equal(layout.cu_seqlens, torch.tensor([0, 2, 5, 6], dtype=torch.int32))
    assert (layout.row_index[0, 5:] == -1).all() and (layout.row_index[1, 3:] == -1).all()
    restored = layout.unpack(layout.pack(batch["input_ids"]))
    torch_assert_equal(restored, batch["input_ids"])


def test_left_padding_sharing_uses_valid_tokens():
    batch = _rows([4, 4], pad=4, left_pad=2)
    batch["input_ids"][1, 2:5] = batch["input_ids"][0, 2:5]
    layout = PackedLayout.build(
        batch["attention_mask"], [[0, 1]], [3], batch["position_ids"], input_ids=batch["input_ids"]
    )
    assert (layout.src_col[:3] == torch.tensor([2, 3, 4])).all()
    restored = layout.unpack(layout.pack(batch["input_ids"]))
    torch_assert_equal(restored, batch["input_ids"])


def test_left_padding_does_not_treat_pad_as_prefix():
    batch = _rows([4, 4], pad=4, left_pad=2)
    with pytest.raises(ValueError, match="not token-identical"):
        PackedLayout.build(batch["attention_mask"], [[0, 1]], [3], batch["position_ids"], input_ids=batch["input_ids"])


def _build_shared(batch, shared=3):
    return PackedLayout.build(
        batch["attention_mask"], [[0, 1]], [shared], batch["position_ids"], input_ids=batch["input_ids"]
    )


def test_prefix_positions_must_match_across_rows():
    batch, _ = _shared_layout(lengths=(5, 4))
    _build_shared(batch)
    require_identical_prefixes(batch["input_ids"], [[0, 1]], [3], batch["attention_mask"], batch["position_ids"])

    # Right padding: row 1's positions start at 1, so the root would carry row 0's RoPE for both rows.
    offset = {**batch, "position_ids": batch["position_ids"].clone()}
    offset["position_ids"][1, :4] += 1
    with pytest.raises(ValueError, match="different position_ids"):
        _build_shared(offset)
    # Only the shared prefix has to agree.
    offset["position_ids"][1, :3] -= 1
    _build_shared(offset)

    # Right-aligned rows with column positions arange(S): equal ids, positions 1.. vs 2..
    mask = torch.tensor([[0, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
    ids = torch.tensor([[0, 7, 8, 9, 5], [0, 0, 7, 8, 9]])
    columns = torch.arange(5).expand(2, -1)
    with pytest.raises(ValueError, match="different position_ids"):
        PackedLayout.build(mask, [[0, 1]], [2], columns, input_ids=ids)
    # The same rows with valid-token positions (cumsum - 1, the dummy-batch convention) share.
    valid_positions = (mask.cumsum(1) - 1).clamp(min=0) * mask
    layout = PackedLayout.build(mask, [[0, 1]], [2], valid_positions, input_ids=ids)
    torch_assert_equal(layout.position_ids, torch.tensor([0, 1, 2, 3, 2]))
    # Left padding with equal positions shares.
    left = _rows([4, 4], pad=4, left_pad=2)
    left["input_ids"][1] = left["input_ids"][0]
    assert _build_shared(left).has_sharing


def test_two_groups_get_one_root_each():
    mask = torch.ones(4, 3, dtype=torch.long)
    pos = torch.arange(3).expand(4, -1)
    ids = torch.arange(3).expand(4, -1).contiguous()
    layout = PackedLayout.build(mask, [[0, 1], [2, 3]], [2, 2], pos, input_ids=ids)
    assert layout.num_roots == 2
    assert layout.num_segments == 6
    assert layout.parent.tolist() == [-1, -1, 0, 0, 1, 1]


def test_require_unweighted_shared():
    mask = torch.ones(2, 4, dtype=torch.long)
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 8, 9]])
    layout = PackedLayout.build(mask, [[0, 1]], [2], torch.arange(4).expand(2, -1), input_ids=ids)
    weights = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=torch.float)
    layout.require_unweighted_shared(weights)
    weights[1, 0] = 1
    with pytest.raises(ValueError, match="shared prefix"):
        layout.require_unweighted_shared(weights)


def test_pack_with_layout_refuses_loss_weight_on_shared_cells():
    batch, layout = _shared_layout(lengths=(5, 4))
    del batch["labels"]
    loss_mask = torch.zeros(2, 5, dtype=torch.long)
    loss_mask[:, 3:] = batch["attention_mask"][:, 3:]
    pack_with_layout({**batch, "loss_mask": loss_mask}, layout)
    # Listed masks, and any other [B, S] key ending in _mask, weight the loss.
    for key in ("loss_mask", "response_mask", "sft_mask", "echo_observation_mask", "kd_mask", "completion_mask"):
        weighted = loss_mask.clone()
        weighted[1, 0] = 1
        with pytest.raises(
            ValueError, match=rf"{key} is nonzero on a shared prefix position \(row 1, column 0, and 0"
        ):
            pack_with_layout({**batch, "context": {key: weighted}}, layout)
    weighted = loss_mask.clone().float()
    weighted[0, 2] = 0.5
    with pytest.raises(ValueError, match="shared prefix"):
        pack_with_layout({**batch, "loss_mask": loss_mask, "logprob_weights_shifted": weighted}, layout)

    unshared = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    pack_with_layout({**batch, "loss_mask": torch.ones(2, 5, dtype=torch.long)}, unshared)


def test_pack_with_layout_checks_loss_weights_with_trailing_dimensions():
    batch, layout = _shared_layout(lengths=(5, 4))
    del batch["labels"]
    loss_mask = torch.zeros(2, 5, 1, dtype=torch.long)
    loss_mask[:, 3:, 0] = batch["attention_mask"][:, 3:]
    pack_with_layout({**batch, "loss_mask": loss_mask}, layout)
    loss_mask[1, 0, 0] = 1
    # The mask is packed with the batch, so a nonzero weight on a shared cell must not pass unchecked.
    with pytest.raises(ValueError, match=r"loss_mask is nonzero on a shared prefix position \(row 1, column 0"):
        pack_with_layout({**batch, "loss_mask": loss_mask}, layout)


def test_pack_with_layout_checks_labels_in_their_scoring_frame():
    batch, layout = _shared_layout(lengths=(5, 4))
    loss_mask = torch.zeros(2, 5, dtype=torch.long)
    loss_mask[:, 3:] = batch["attention_mask"][:, 3:]
    # Valid tokens 0..2 are shared. labels[3] is scored by logit 3 when aligned, by shared logit 2 when shifted.
    labels = batch["labels"]
    assert (labels[:, :3] == IGNORE_INDEX).all() and (labels[:, 3] != IGNORE_INDEX).all()
    pack_with_layout(batch, layout, label_shift=0)
    with pytest.raises(ValueError, match="the logit scoring labels is nonzero on a shared prefix position"):
        pack_with_layout(batch, layout, label_shift=1)
    with pytest.raises(ValueError, match="label_shift"):
        pack_with_layout(batch, layout)
    with pytest.raises(ValueError, match="label_shift must be 0 or 1, got 2"):
        pack_with_layout(batch, layout, label_shift=2)
    shifted = labels.clone()
    shifted[:, 3] = IGNORE_INDEX
    pack_with_layout({**batch, "labels": shifted}, layout, label_shift=1)
    # A row's first valid label has no logit before it.
    shifted[:, 0] = 7
    pack_with_layout({**batch, "labels": shifted}, layout, label_shift=1)
    pack_with_layout({**batch, "labels": torch.full_like(labels, IGNORE_INDEX)}, layout)

    # Labels are checked even when a mask is sent: a mask does not say which labels a loss scores.
    labeled = labels.clone()
    labeled[1, 0] = 7
    with pytest.raises(ValueError, match="shared prefix"):
        pack_with_layout({**batch, "labels": labeled, "loss_mask": loss_mask}, layout, label_shift=0)
    unshared = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    pack_with_layout({**batch, "labels": labeled}, unshared)


def test_pack_with_layout_needs_a_loss_bound_under_sharing():
    batch, layout = _shared_layout(lengths=(5, 4))
    del batch["labels"]
    pack_with_layout(batch, layout)
    with pytest.raises(ValueError, match="loss mask or labels"):
        pack_with_layout(batch, layout, loss=True)
    loss_mask = torch.zeros(2, 5, dtype=torch.long)
    loss_mask[:, 3:] = batch["attention_mask"][:, 3:]
    pack_with_layout({**batch, "loss_mask": loss_mask}, layout, loss=True)
    unshared = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    pack_with_layout(batch, unshared, loss=True)


def test_a_plan_with_sharing_switched_off_packs_rows_in_row_order():
    batch = _rows([4, 3, 5, 4])
    interleaved = PackedLayout.build(batch["attention_mask"], [[0, 2], [1, 3]], [0, 0], batch["position_ids"])
    identity = PackedLayout.build(batch["attention_mask"], *unshared_groups(4), batch["position_ids"])
    assert not interleaved.has_sharing
    torch.testing.assert_close(interleaved.cu_seqlens, identity.cu_seqlens)
    torch.testing.assert_close(interleaved.src_row, identity.src_row)
    torch.testing.assert_close(interleaved.pack(batch["input_ids"]), identity.pack(batch["input_ids"]))


def test_pack_with_layout_refuses_action_masks_and_differing_embeddings_when_sharing():
    batch, layout = _shared_layout()
    unshared = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    action_masks = {"positions": torch.zeros(1, dtype=torch.long), "seq_len": 8}
    pack_with_layout({**batch, "action_masks": action_masks}, unshared, label_shift=0)
    with pytest.raises(ValueError, match="action_masks cannot be packed"):
        pack_with_layout({**batch, "action_masks": action_masks}, layout, label_shift=0)

    embeds = torch.randn(2, 4, 5)
    embeds[1, :3] = embeds[0, :3]
    no_ids = {key: value for key, value in batch.items() if key != "input_ids"}
    pack_with_layout({**no_ids, "inputs_embeds": embeds}, layout, label_shift=0)
    pack_with_layout({**no_ids, "inputs_embeds": torch.randn(2, 4, 5)}, unshared, label_shift=0)
    embeds[1, 1] += 1.0
    with pytest.raises(ValueError, match="inputs_embeds differ across rows on a shared prefix cell"):
        pack_with_layout({**no_ids, "inputs_embeds": embeds}, layout, label_shift=0)


def test_pack_with_layout_puts_position_ids_on_the_batch_device(monkeypatch):
    batch, layout = _shared_layout()
    assert layout.position_ids.device.type == "cpu"
    # The token-identity check reads values, which a meta tensor has none of.
    monkeypatch.setattr(layout_module, "_require_batch_matches_layout", lambda *_: None)
    packed = pack_with_layout({**batch, "input_ids": batch["input_ids"].to("meta")}, layout, label_shift=0)
    assert packed["position_ids"].device.type == "meta"
    # Without input_ids (an inputs_embeds call) the batch's position_ids say where the call runs.
    no_ids = {key: value for key, value in batch.items() if key != "input_ids"}
    packed = pack_with_layout({**no_ids, "position_ids": batch["position_ids"].to("meta")}, layout, label_shift=0)
    assert packed["position_ids"].device.type == "meta"
    # The attention mask is dropped from the packed batch, so it does not decide the device.
    only_mask = {key: value for key, value in no_ids.items() if key != "position_ids"}
    packed = pack_with_layout(
        {**only_mask, "attention_mask": batch["attention_mask"].to("meta")}, layout, label_shift=0
    )
    assert packed["position_ids"].device.type == "cpu"
    assert pack_with_layout(batch, layout, label_shift=0)["position_ids"].device.type == "cpu"


@pytest.mark.parametrize("label_shift", [0, 1])
def test_scoring_positions_moves_labels_onto_the_logits_that_score_them(label_shift):
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        valid = torch.rand(5, 9, generator=generator) > 0.4  # any pattern: left, right or scattered padding
        scored = torch.rand(5, 9, generator=generator) > 0.5
        want = torch.zeros_like(scored)
        for row in range(5):
            cols = valid[row].nonzero().flatten()
            if label_shift == 0:
                want[row] = scored[row]
            else:
                want[row, cols[:-label_shift]] = scored[row, cols[label_shift:]]
        assert torch.equal(_scoring_positions(scored, valid, label_shift), want)


def test_pack_with_layout_writes_positions_where_the_batch_keeps_them():
    batch, layout = _shared_layout(lengths=(5, 4))
    nested = {key: value for key, value in batch.items() if key != "position_ids"}
    nested["context"] = {"position_ids": batch["position_ids"]}
    packed = pack_with_layout(nested, layout, label_shift=0)
    assert "position_ids" not in packed
    torch_assert_equal(packed["context"]["position_ids"], layout.position_ids.unsqueeze(0))


def test_pack_with_layout_checks_every_copy_of_an_identity_key():
    batch, layout = _shared_layout(lengths=(5, 4))
    ids = batch["input_ids"].clone()
    ids[1, 0] += 1
    # The copy the walk meets first is the wrong one; a correct copy after it must not hide it.
    with pytest.raises(ValueError, match=r"input_ids .*\(row 1, column 0, and 0 more\)"):
        pack_with_layout(
            {**batch, "input_ids": ids, "context": {"input_ids": batch["input_ids"]}}, layout, label_shift=0
        )
    with pytest.raises(ValueError, match=r"position_ids .*\(row 0, column 0, and 8 more\)"):
        pack_with_layout(
            {**batch, "position_ids": batch["position_ids"] + 1, "context": {"position_ids": batch["position_ids"]}},
            layout,
            label_shift=0,
        )
    wrong = {"context": {"input_ids": ids}}
    with pytest.raises(ValueError, match=r"input_ids .*\(row 1, column 0, and 0 more\)"):
        pack_with_layout({**batch, **wrong}, layout, label_shift=0)


def test_pack_with_layout_requires_the_batch_it_was_built_from():
    batch, layout = _shared_layout(lengths=(5, 4))
    pack_with_layout(batch, layout, label_shift=0)
    mask = batch["attention_mask"].clone()
    mask[1, 3] = 0
    with pytest.raises(ValueError, match=r"attention_mask .*\(row 1, column 3, and 0 more\)"):
        pack_with_layout({**batch, "attention_mask": mask}, layout, label_shift=0)
    with pytest.raises(ValueError, match=r"position_ids .*\(row 0, column 0, and 8 more\)"):
        pack_with_layout({**batch, "position_ids": batch["position_ids"] + 1}, layout, label_shift=0)
    # Multi-axis (mrope) positions would be replaced by the layout's 1-D positions.
    for positions in (batch["position_ids"].unsqueeze(-1).expand(-1, -1, 3), batch["position_ids"].expand(3, -1, -1)):
        with pytest.raises(ValueError, match=r"position_ids must be \[B, S\]"):
            pack_with_layout({**batch, "position_ids": positions}, layout, label_shift=0)
    ids = batch["input_ids"].clone()
    ids[1, 0] += 1
    with pytest.raises(ValueError, match=r"input_ids .*\(row 1, column 0, and 0 more\)"):
        pack_with_layout({**batch, "input_ids": ids}, layout, label_shift=0)
    # Continuation tokens are each row's own.
    ids = batch["input_ids"].clone()
    ids[1, 3] += 1
    pack_with_layout({**batch, "input_ids": ids}, layout, label_shift=0)


def test_router_replay_must_be_explicit_for_moe():
    _, unstated = _shared_layout()
    assert unstated.router_replay is None
    _, opted_out = _shared_layout(router_replay=False)
    assert opted_out.router_replay is False
    _, replayed = _shared_layout(routed_experts=torch.zeros(2, 4, 2, dtype=torch.long))
    assert replayed.router_replay is True and replayed.has_sharing
    # Replayed routes that differ on the shared prefix turn the group's sharing off inside build.
    disagreeing = torch.zeros(2, 4, 2, dtype=torch.long)
    disagreeing[1, 1, 0] = 5
    _, skipped = _shared_layout(routed_experts=disagreeing)
    assert skipped.router_replay is True and not skipped.has_sharing
    with pytest.raises(ValueError, match="routed_experts were passed with router_replay=False"):
        _shared_layout(routed_experts=torch.zeros(2, 4, 2, dtype=torch.long), router_replay=False)
    with pytest.raises(ValueError, match="needs routed_experts"):
        _shared_layout(router_replay=True)
    with pytest.raises(ValueError, match=r"routed_experts must be \[B, S, \.\.\.\], got \(2, 3, 2\)"):
        _shared_layout(routed_experts=torch.zeros(2, 3, 2, dtype=torch.long))

    with pytest.raises(ValueError, match="MoE model"):
        with using_layout(MoeModel(), unstated):
            pass
    for layout in (opted_out, replayed):
        with using_layout(MoeModel(), layout):
            pass
    with using_layout(FlashAttention(), unstated):
        pass


def test_token_mean_required_when_sharing():
    from arctic_platform.rl.processors.functional import agg_loss

    loss_mat, loss_mask = torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool)
    _, layout = _shared_layout()
    with using_layout(FlashAttention(), layout):
        agg_loss(loss_mat, loss_mask, "token-mean")
        with pytest.raises(ValueError, match="token-mean"):
            agg_loss(loss_mat, loss_mask, "seq-mean-token-sum")
    agg_loss(loss_mat, loss_mask, "seq-mean-token-sum")


def test_sequence_level_importance_sampling_refused_when_sharing():
    from arctic_platform.rl.processors.functional import _compute_sequence_level_ratio_and_advantages

    log_ratio = torch.zeros(6)
    advantages = torch.ones(6)
    loss_mask = torch.ones(6, dtype=torch.bool)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    _, shared = _shared_layout()
    unshared = PackedLayout.build(_rows([4, 4])["attention_mask"], [[0], [1]], [0, 0], _rows([4, 4])["position_ids"])
    assert not unshared.has_sharing
    _compute_sequence_level_ratio_and_advantages(log_ratio, advantages, loss_mask, cu_seqlens)
    with using_layout(FlashAttention(), unshared):
        _compute_sequence_level_ratio_and_advantages(log_ratio, advantages, loss_mask, cu_seqlens)
    with using_layout(FlashAttention(), shared):
        with pytest.raises(ValueError, match="per-sequence sums over packed tokens"):
            _compute_sequence_level_ratio_and_advantages(log_ratio, advantages, loss_mask, cu_seqlens)
    _compute_sequence_level_ratio_and_advantages(log_ratio, advantages, loss_mask, cu_seqlens)


def test_per_sequence_sums_over_cu_seqlens_refused_when_sharing():
    from arctic_platform.rl.processors.functional import _packed_per_sequence_sums

    values = torch.ones(6)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    _, shared = _shared_layout()
    unshared = PackedLayout.build(_rows([4, 4])["attention_mask"], [[0], [1]], [0, 0], _rows([4, 4])["position_ids"])
    _packed_per_sequence_sums(cu_seqlens, values)
    with using_layout(FlashAttention(), unshared):
        _packed_per_sequence_sums(cu_seqlens, values)
    with using_layout(FlashAttention(), shared):
        with pytest.raises(ValueError, match="per-sequence sums over packed tokens"):
            _packed_per_sequence_sums(cu_seqlens, values)
    _packed_per_sequence_sums(cu_seqlens, values)


@pytest.mark.parametrize("how", ["module-compile", "torch-compile-wrapper"])
@pytest.mark.parametrize("sharing", [True, False])
def test_using_layout_refuses_a_compiled_module(how, sharing):
    _, shared = _shared_layout()
    layout = (
        shared
        if sharing
        else PackedLayout.build(_rows([4, 4])["attention_mask"], [[0], [1]], [0, 0], _rows([4, 4])["position_ids"])
    )
    assert layout.has_sharing is sharing
    model = nn.Sequential(FlashAttention(), nn.Linear(2, 2))
    if how == "module-compile":
        model[1].compile()
        target = model
    else:
        target = torch.compile(model)  # lazy: nothing is traced until the first call
    with pytest.raises(ValueError, match="torch.compile'd modules"):
        with using_layout(target, layout):
            pytest.fail("the context must not open")
    assert get_active_packed_layout() is None
    # No layout does not read the stash, so a compiled model may enter with None.
    with using_layout(target, None):
        pass


def test_using_layout_accepts_an_uncompiled_module():
    _, shared = _shared_layout()
    with using_layout(FlashAttention(), shared):
        pass


def test_agg_loss_rejects_seq_mean_under_sharing_layout():
    # rl.processors must load before the verl module, which it imports back.
    # isort: off
    from arctic_platform.rl.processors.functional import agg_loss
    from arctic_platform.integrations.verl.grpo_loss import agg_loss as verl_agg_loss

    # isort: on

    loss_mat, loss_mask = torch.ones(2, 3), torch.ones(2, 3)
    _, layout = _shared_layout()
    with using_layout(FlashAttention(), layout):
        for fn in (agg_loss, verl_agg_loss):
            torch_assert_equal(fn(loss_mat, loss_mask, "token-mean"), torch.tensor(1.0))
            with pytest.raises(ValueError, match="token-mean"):
                fn(loss_mat, loss_mask, "seq-mean-token-sum")
    torch_assert_equal(verl_agg_loss(loss_mat, loss_mask, "seq-mean-token-sum"), torch.tensor(3.0))


def test_cu_seqlens_from_position_ids_uses_active_layout():
    batch, layout = _shared_layout()
    packed = pack_with_layout(batch, layout, label_shift=0)
    # Positions [0, 1, 2, 3, 3] carry no reset at either continuation; only the layout knows the segments.
    assert cu_seqlens_from_position_ids(packed["position_ids"]).tolist() != layout.cu_seqlens.tolist()
    with using_layout(FlashAttention(), layout):
        torch_assert_equal(cu_seqlens_from_position_ids(packed["position_ids"]), layout.cu_seqlens)
        with pytest.raises(ValueError, match="5 packed tokens.*SP >= 2.*pad_packed_microbatch"):
            cu_seqlens_from_position_ids(torch.zeros(1, 8, dtype=torch.long))
        # Same width, another call's positions: not this layout's segments.
        with pytest.raises(ValueError, match="not the active prefix-sharing PackedLayout's own positions"):
            cu_seqlens_from_position_ids(torch.tensor([[0, 1, 0, 1, 2]]))
        with pytest.raises(ValueError, match="position_ids == 0"):
            require_no_prefix_sharing("helper")
    require_no_prefix_sharing("helper")


def test_prefix_varlen_args_refuses_tokens_the_layout_does_not_hold():
    _, layout = _shared_layout()
    k = torch.zeros(layout.num_tokens, 2, 4)
    gathered, *_ = prefix_varlen_args(k, k, None, None, layout)
    assert gathered.shape[0] == layout.kv_index.numel()
    with pytest.raises(ValueError, match=r"expects \[T, H, D\], got \(1, 5, 2, 4\)"):
        prefix_varlen_args(k[None], k[None], None, None, layout)
    total = layout.kv_index.numel()
    with pytest.raises(ValueError, match=f"expects 5 packed K/V tokens, got {total} / {total} .already gathered"):
        prefix_varlen_args(gathered, gathered, None, None, layout)


@pytest.fixture
def uncached_versions():
    """``installed_version`` reads each distribution once per process; a test that fakes the metadata starts clean."""
    layout_module.installed_version.cache_clear()
    yield
    layout_module.installed_version.cache_clear()


def test_installed_version_parses_major_minor(monkeypatch, uncached_versions):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "2.8.3.post1")
    assert _INSTALLED_VERSION("flash_attn") == (2, 8)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "dev")
    layout_module.installed_version.cache_clear()
    with pytest.raises(ValueError, match="cannot parse the installed flash_attn version 'dev'"):
        _INSTALLED_VERSION("flash_attn")


def test_fa4_varlen_backward_is_told_from_the_importable_flash_attn_cute(monkeypatch):
    """flash-attn-4's varlen function takes ``max_seqlen_k``; flash_attn 2.8's bundled copy, a broken or no import does not."""
    import importlib.abc
    import importlib.util
    import types

    parent = types.ModuleType("flash_attn")
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, "flash_attn", parent)

    def serve(varlen):
        cute = types.ModuleType("flash_attn.cute")
        cute.flash_attn_varlen_func = varlen
        monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)

    serve(lambda q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None: None)
    assert _FA4_VARLEN_BACKWARD_AVAILABLE() is True
    serve(lambda q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_k=None: None)
    assert _FA4_VARLEN_BACKWARD_AVAILABLE() is False
    serve(lambda q, k, v, cu_seqlens_q=None, cu_seqlens_k=None: None)
    assert _FA4_VARLEN_BACKWARD_AVAILABLE() is False
    monkeypatch.setitem(sys.modules, "flash_attn.cute", None)
    assert _FA4_VARLEN_BACKWARD_AVAILABLE() is False

    class Broken(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise AttributeError("module 'cutlass.cute.core' has no attribute 'ThrMma'")

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            return importlib.util.spec_from_loader(name, Broken()) if name == "flash_attn.cute" else None

    monkeypatch.delitem(sys.modules, "flash_attn.cute")
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    assert _FA4_VARLEN_BACKWARD_AVAILABLE() is False


def test_installed_version_is_none_for_a_missing_package(monkeypatch, uncached_versions):
    import importlib.metadata

    def missing(_):
        raise importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert _INSTALLED_VERSION("flash_attn_3") is None


def test_unpack_backward_hook_accepts_a_copy_of_the_active_layout():
    x, _, layout, _ = _attention_batch()
    copy = layout.to("cpu")
    assert copy is not layout
    module = FlashAttention().double()
    for entered, unpacked in ((layout, copy), (copy, layout)):
        h = x.clone().requires_grad_(True)
        with using_layout(module, entered):
            out = module(entered.pack(h), entered.cu_seqlens, entered.max_len_q)
            unpacked.unpack(out).sum().backward()
        assert h.grad is not None
    out = module(layout.pack(x.clone().requires_grad_(True)), layout.cu_seqlens, layout.max_len_q)
    with pytest.raises(RuntimeError, match="after its using_layout exited"):
        copy.unpack(out).sum().backward()


def test_reference_kernel_refuses_arguments_it_does_not_model():
    q = torch.zeros(4, 2, 8)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    flash_attn_varlen_reference(q, q, q, cu, cu, causal=True, dropout_p=0.0, deterministic=True)
    with pytest.raises(ValueError, match="dropout_p=0.1"):
        flash_attn_varlen_reference(q, q, q, cu, cu, dropout_p=0.1)
    with pytest.raises(TypeError, match="alibi_slopes"):
        flash_attn_varlen_reference(q, q, q, cu, cu, alibi_slopes=None)


def test_package_exports_the_layout_api():
    import arctic_platform.common.packing as packing

    for name in ("LOSS_WEIGHT_KEYS", "PackedLayout", "pack_with_layout", "unshared_groups", "using_layout"):
        assert getattr(packing, name) is getattr(layout_module, name)
        assert name in packing.__all__


def test_layout_describes_only_the_call_it_packed():
    rows = _rows([4, 3])
    layout = PackedLayout.build(rows["attention_mask"], [[0], [1]], [0, 0], rows["position_ids"])
    assert layout.describes(1, 7)
    assert not layout.describes(2, 7) and not layout.describes(1, 8) and not layout.describes(1, 6)
    assert layout.describes(1, 7, layout.position_ids)
    assert layout.describes(1, 7, layout.position_ids.reshape(1, -1).to(torch.int32))
    assert not layout.describes(1, 7, layout.position_ids + 1)
    assert not layout.describes(1, 7, layout.position_ids[:-1])
    assert layout_module.layout_for_own_positions(layout, layout.position_ids) is layout
    assert layout_module.layout_for_own_positions(layout, layout.position_ids + 1) is None


def test_nested_unshared_context_keeps_sharing_guards():
    from arctic_platform.rl.processors.functional import agg_loss

    batch, outer = _shared_layout()
    packed = pack_with_layout(batch, outer, label_shift=0)
    inner = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    model, other = FlashAttention(), FlashAttention()
    with using_layout(model, outer):
        with using_layout(model, outer):
            torch_assert_equal(cu_seqlens_from_position_ids(packed["position_ids"]), outer.cu_seqlens)
        # A .to() copy is the same call's layout; its segments are returned, not refused.
        with using_layout(model, outer.to("cpu")) as copy:
            torch_assert_equal(cu_seqlens_from_position_ids(packed["position_ids"]), outer.cu_seqlens)
            assert layout_for_position_ids(packed["position_ids"].flatten()) is copy
        with using_layout(other, inner):
            assert get_active_packed_layout() is inner
            with pytest.raises(ValueError, match="position_ids == 0"):
                require_no_prefix_sharing("helper")
            with pytest.raises(ValueError, match="token-mean"):
                agg_loss(torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool), "seq-mean-token-sum")
            # Either layout's segments could be the wrong call's, so neither is returned.
            with pytest.raises(ValueError, match="nested using_layout contexts"):
                cu_seqlens_from_position_ids(packed["position_ids"])
        with using_layout(other, None):
            with pytest.raises(ValueError, match="nested using_layout contexts"):
                cu_seqlens_from_position_ids(packed["position_ids"])
    # An unshared context changes nothing: boundaries are read from the positions, padded or not.
    positions = torch.tensor([[0, 1, 2, 0, 1, 0, 0]])
    expected = cu_seqlens_from_position_ids(positions)
    with using_layout(other, inner):
        require_no_prefix_sharing("helper")
        agg_loss(torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool), "seq-mean-token-sum")
        torch_assert_equal(cu_seqlens_from_position_ids(positions), expected)


def test_unstashed_attention_refuses_to_run_inside_another_sharing_context():
    set_seed(4)
    x, mask, layout, unshared = _attention_batch()
    model, other = FlashAttention().double(), FlashAttention().double()
    hidden = unshared.pack(x)
    segments = (unshared.cu_seqlens, unshared.max_len_q)
    expected = other(hidden, *segments)
    with using_layout(model, layout):
        with pytest.raises(ValueError, match="no PackedLayout stashed"):
            other(hidden, *segments)
        # Wrapped in its own unshared layout, the other model runs as it does on its own.
        with using_layout(other, unshared):
            torch_assert_equal(other(hidden, *segments), expected)
    # An unshared context does not hand its segments to anyone, so it refuses nothing.
    with using_layout(model, unshared):
        torch_assert_equal(other(hidden, *segments), expected)
    torch_assert_equal(other(hidden, *segments), expected)


def test_dense_attention_refuses_only_prefix_sharing():
    _, layout = _shared_layout()
    unshared = PackedLayout.build(torch.ones(2, 4, dtype=torch.long), *unshared_groups(2))
    require_dense_attention_layout("SDPAAttention", None)
    # An unshared layout runs as dense attention does today.
    require_dense_attention_layout("SDPAAttention", unshared)
    with using_layout(FlashAttention(), unshared):
        require_dense_attention_layout("SDPAAttention", None)
    with pytest.raises(ValueError, match="no varlen path"):
        require_dense_attention_layout("SDPAAttention", layout)
    with using_layout(FlashAttention(), layout):
        with pytest.raises(ValueError, match="SDPAAttention ran with no PackedLayout stashed"):
            require_dense_attention_layout("SDPAAttention", None)


def test_using_layout_is_owned_by_one_thread():
    _, layout = _shared_layout()
    model = FlashAttention()
    entered, release = threading.Event(), threading.Event()
    seen = {}

    def hold():
        with using_layout(model, layout):
            entered.set()
            release.wait(timeout=30)

    def read():
        seen["active"] = get_active_packed_layout()

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert entered.wait(timeout=30)
        with pytest.raises(RuntimeError, match="already active on thread"):
            with using_layout(FlashAttention(), None):
                pass
        assert get_active_packed_layout() is layout
        # Reads are not thread-checked: autograd runs backward on its own threads.
        reader = threading.Thread(target=read)
        reader.start()
        reader.join(timeout=30)
        assert seen["active"] is layout
    finally:
        release.set()
        holder.join(timeout=30)
    assert get_active_packed_layout() is None
    with using_layout(model, layout):
        with using_layout(model, layout):
            assert get_active_packed_layout() is layout


def test_require_prefix_continuation_rejects_unsupported_mixers(monkeypatch):
    class Qwen3NextGatedDeltaNet(nn.Module):
        pass

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = FlashAttention()
            self.gdn = Qwen3NextGatedDeltaNet()

    require_prefix_continuation(FlashAttention())
    with pytest.raises(ValueError, match="Qwen3NextGatedDeltaNet"):
        require_prefix_continuation(Model())

    # Native mixers are matched by registered type, not by class name, and not by subclass.
    unregistered = type("FlashAttention", (nn.Module,), {})
    with pytest.raises(ValueError, match="FlashAttention .no prefix-continuation path"):
        require_prefix_continuation(unregistered())
    subclass = type("FlashAttentionVariant", (FlashAttention,), {})
    with pytest.raises(ValueError, match="FlashAttentionVariant"):
        require_prefix_continuation(subclass())

    class Cfg:
        _attn_implementation = "flash_attention_2"

    class Qwen3Attention(nn.Module):
        def __init__(self, impl="flash_attention_2", sliding_window=None):
            super().__init__()
            self.config = Cfg()
            self.config._attn_implementation = impl
            self.sliding_window = sliding_window

    class Qwen2Attention(Qwen3Attention):
        pass

    require_prefix_continuation(Qwen3Attention())
    with pytest.raises(ValueError, match="needs flash"):
        require_prefix_continuation(Qwen3Attention(impl="sdpa"))
    with pytest.raises(ValueError, match="sliding window"):
        require_prefix_continuation(Qwen3Attention(sliding_window=4))
    with pytest.raises(ValueError, match="Qwen2Attention"):
        require_prefix_continuation(Qwen2Attention())
    # Hugging Face attentions opt in by class name.
    monkeypatch.setattr(layout_module, "_HF_PREFIX_ATTENTION", set(layout_module._HF_PREFIX_ATTENTION))
    register_hf_prefix_attention("Qwen2Attention")
    require_prefix_continuation(Qwen2Attention())
    for impl in ("flash_attention_3", "flash_attention_4"):
        require_prefix_continuation(Qwen3Attention(impl=impl))
    with pytest.raises(ValueError, match="needs flash_attention_2, flash_attention_3 or flash_attention_4"):
        require_prefix_continuation(Qwen3Attention(impl="kernels-community/flash-attn"))
    with pytest.raises(ValueError, match="no sequence mixers"):
        require_prefix_continuation(nn.Linear(1, 1))

    for version in (3, 4):
        module = FlashAttention()
        module._flash_attn_version = version
        require_prefix_continuation(module)
    undeclared = FlashAttention()
    undeclared._flash_attn_version = None
    with pytest.raises(ValueError, match="no _flash_attn_version"):
        require_prefix_continuation(undeclared)
    unknown = FlashAttention()
    unknown._flash_attn_version = 5
    with pytest.raises(ValueError, match="flash-attn 5"):
        require_prefix_continuation(unknown)


def test_native_attention_shares_only_inside_a_verified_model(monkeypatch):
    from transformers import PretrainedConfig
    from transformers import PreTrainedModel

    class TinyModel(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.attn = FlashAttention()

    class TinyForCausalLM(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = TinyModel(config)

    class Wrapper(nn.Module):
        """Stands in for ``PeftModel`` and engines: a plain module around the model."""

        def __init__(self, model):
            super().__init__()
            self.base_model = model

    model = TinyForCausalLM(PretrainedConfig())
    for wrapped in (model, Wrapper(model), Wrapper(Wrapper(model))):
        with pytest.raises(ValueError, match="TinyModel .model not yet verified end to end"):
            require_prefix_continuation(wrapped)
    # Harnesses that wrap the layer in a plain module are not models and keep the layer's own check.
    require_prefix_continuation(nn.Sequential(FlashAttention()))
    monkeypatch.setattr(layout_module, "_PREFIX_SHARING_MODELS", {TinyModel})
    for wrapped in (model, Wrapper(model)):
        require_prefix_continuation(wrapped)

    # A registered model beside an unregistered one in the same wrapper does not vouch for its sibling.
    class DraftModel(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.attn = FlashAttention()

    pair = nn.ModuleDict({"target": model, "draft": DraftModel(PretrainedConfig())})
    with pytest.raises(ValueError, match="DraftModel .model not yet verified end to end"):
        require_prefix_continuation(pair)

    # Nor does it vouch for an unregistered model nested inside it (a draft or MTP head).
    class Target(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = TinyModel(config)
            self.draft = DraftModel(config)

    with pytest.raises(ValueError, match="DraftModel .model not yet verified end to end"):
        require_prefix_continuation(Target(PretrainedConfig()))


def test_custom_qwen3_5_moe_is_a_verified_prefix_sharing_model():
    # A plain import: a regression that breaks it must fail this test, not skip it.
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe import modeling_qwen3_5_moe

    assert modeling_qwen3_5_moe.Qwen3_5MoeModel in layout_module._PREFIX_SHARING_MODELS


def test_pack_with_layout_refuses_routed_experts_that_do_not_match_the_layout():
    batch, replayed = _shared_layout(routed_experts=torch.zeros(2, 4, 2, dtype=torch.long))
    routed = torch.zeros(2, 4, 2, dtype=torch.long)
    pack_with_layout({**batch, "routed_experts": routed}, replayed, label_shift=0)
    with pytest.raises(ValueError, match="layout was built with routed_experts but the batch carries none"):
        pack_with_layout(batch, replayed, label_shift=0)
    with pytest.raises(ValueError, match=r"routed_experts must be \[B, S, \.\.\.\]=\(2, 4\), got \(2, 3, 2\)"):
        pack_with_layout({**batch, "routed_experts": routed[:, :3]}, replayed, label_shift=0)
    _, opted_out = _shared_layout(router_replay=False)
    with pytest.raises(
        ValueError, match="batch carries routed_experts but the layout was built with router_replay=False"
    ):
        pack_with_layout({**batch, "routed_experts": routed}, opted_out, label_shift=0)
    _, unstated = _shared_layout()
    with pytest.raises(ValueError, match="PackedLayout.build was not given them"):
        pack_with_layout({**batch, "routed_experts": routed}, unstated, label_shift=0)


def test_moe_models_are_detected_by_class_name_or_config():
    class Block(nn.Module):
        def __init__(self, **config):
            super().__init__()
            self.config = SimpleNamespace(**config)

    assert layout_module.is_moe_model(MoeModel())
    assert layout_module.is_moe_model(Block(num_experts=8))
    assert layout_module.is_moe_model(Block(n_routed_experts=4))
    # Zero experts, a bool and a non-integer do not make a model MoE.
    for config in ({"num_experts": 0}, {"num_experts": True}, {"num_experts": None}, {}):
        assert not layout_module.is_moe_model(Block(**config))


def test_sharing_refuses_state_space_and_conv_mixers():
    """Nemotron-H's Mamba-2 layers sit next to registered flash attention; their names carry no attention needle."""
    _, shared = _shared_layout()
    unshared = PackedLayout.build(torch.ones(2, 4, dtype=torch.long), *unshared_groups(2))

    def hybrid(mixer_name, **attrs):
        mixer = type(mixer_name, (nn.Module,), {})()
        for name, value in attrs.items():
            setattr(mixer, name, value)
        model = nn.Module()
        model.attn = FlashAttention()
        model.mixer = mixer
        return model

    models = {
        "NemotronHMambaLayer": hybrid("NemotronHMambaLayer"),
        "NemotronHMamba2Mixer": hybrid("NemotronHMamba2Mixer"),
        "CausalTokenBlock": hybrid("CausalTokenBlock", conv1d=nn.Conv1d(4, 4, 3, groups=4)),
    }
    for name, model in models.items():
        with pytest.raises(ValueError, match=name):
            with using_layout(model, shared):
                pass
        assert get_active_packed_layout() is None
        with using_layout(model, unshared):
            pass


def test_sharing_refuses_top_left_causal_flash_attn(monkeypatch):
    batch, layout = _shared_layout()
    unshared = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    fa3 = FlashAttention()
    fa3._flash_attn_version = 3

    def installed(**versions):
        monkeypatch.setattr(layout_module, "_installed_version", versions.get)

    installed(flash_attn=(2, 0), flash_attn_3=(3, 0))
    with pytest.raises(ValueError, match="flash_attn >= 2.1"):
        with using_layout(FlashAttention(), layout):
            pass
    assert get_active_packed_layout() is None
    with using_layout(FlashAttention(), unshared):
        pass
    with using_layout(fa3, layout):
        pass

    installed()
    with pytest.raises(ValueError, match="flash_attn package .* not installed"):
        with using_layout(FlashAttention(), layout):
            pass
    with pytest.raises(ValueError, match="flash_attn_3 package .* not installed"):
        with using_layout(fa3, layout):
            pass
    for model in (FlashAttention(), fa3):
        with using_layout(model, unshared):
            pass

    for version in ((2, 1), (2, 8)):
        installed(flash_attn=version)
        with using_layout(FlashAttention(), layout):
            pass
    installed(flash_attn_3=(3, 0))
    with using_layout(fa3, layout):
        pass

    # flash_attn 2.8 bundles an FA4 (flash_attn.cute) with no varlen backward; only the flash-attn-4 package counts.
    fa4 = FlashAttention()
    fa4._flash_attn_version = 4
    installed(flash_attn=(2, 8))
    with pytest.raises(ValueError, match="flash_attn_4 package .* not installed"):
        with using_layout(fa4, layout):
            pass
    installed(flash_attn_4=(4, 0))
    with using_layout(fa4, layout):
        pass
    # Installing flash_attn after flash-attn-4 puts the bundled flash_attn.cute back over it.
    monkeypatch.setattr(layout_module, "_fa4_varlen_backward_available", lambda: False)
    with pytest.raises(ValueError, match="bundled copy"):
        with using_layout(fa4, layout):
            pass
    with using_layout(fa4, unshared):
        pass


def test_using_layout_validates_before_stashing():
    _, layout = _shared_layout()
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match="no sequence mixers"):
        with using_layout(model, layout):
            pass
    assert LAYOUT_ATTR not in model.__dict__
    assert get_active_packed_layout() is None
    groups, shared = unshared_groups(2)
    unshared = PackedLayout.build(torch.ones(2, 3, dtype=torch.long), groups, shared)
    with using_layout(model, unshared):
        assert get_stashed_layout(model) is unshared


def test_nested_using_layout_restores_previous():
    _, outer = _shared_layout()
    _, inner = _shared_layout(lengths=(5, 5))
    model, other, third = FlashAttention(), FlashAttention(), FlashAttention()
    with using_layout(model, outer):
        with using_layout(other, inner):
            assert get_stashed_layout(model) is outer
            assert get_stashed_layout(other.q) is inner
            assert get_active_packed_layout() is inner
            with using_layout(third, inner):
                assert get_stashed_layout(third.kv) is inner
            assert LAYOUT_ATTR not in third.kv.__dict__
            with using_layout(model, outer):
                assert get_stashed_layout(model.kv) is outer
            assert get_stashed_layout(model.kv) is outer
        assert LAYOUT_ATTR not in other.__dict__ and LAYOUT_ATTR not in other.q.__dict__
        assert get_active_packed_layout() is outer
    assert all(LAYOUT_ATTR not in module.__dict__ for module in model.modules())
    assert get_active_packed_layout() is None


def test_nested_using_layout_refuses_another_layout_on_held_modules():
    _, outer = _shared_layout()
    _, inner = _shared_layout(lengths=(5, 5))
    # Built from the same batch but for another call: equal contents do not make it the same layout.
    _, twin = _shared_layout()
    model = FlashAttention()
    shares_q = FlashAttention()
    shares_q.q = model.q
    with using_layout(model, outer):
        # A .to() copy is the same call's layout, so it nests.
        with using_layout(model, outer.to("cpu")) as copy:
            assert get_stashed_layout(model.q) is copy
        assert get_stashed_layout(model.q) is outer
        # The outer call's backward or checkpoint recompute inside the inner context would read the inner layout.
        for nested_model, nested_layout in ((model, inner), (model, twin), (model, None), (shares_q, inner)):
            with pytest.raises(RuntimeError, match="already stashed with another layout"):
                with using_layout(nested_model, nested_layout):
                    pass
            assert get_stashed_layout(model.q) is outer and get_active_packed_layout() is outer
    with using_layout(model, None):
        with pytest.raises(RuntimeError, match="already stashed with another layout"):
            with using_layout(model, outer):
                pass
    assert all(LAYOUT_ATTR not in module.__dict__ for module in model.modules())
    assert get_active_packed_layout() is None


def test_using_layout_refuses_an_out_of_order_exit():
    _, layout = _shared_layout()
    model, other = FlashAttention(), FlashAttention()
    first, second = using_layout(model, layout), using_layout(other, layout)
    first.__enter__()
    second.__enter__()
    with pytest.raises(RuntimeError, match="innermost first"):
        first.__exit__(None, None, None)
    assert get_stashed_layout(other) is layout and LAYOUT_ATTR not in model.__dict__
    second.__exit__(None, None, None)
    assert get_active_packed_layout() is None
    assert all(LAYOUT_ATTR not in module.__dict__ for module in [*model.modules(), *other.modules()])


def test_out_of_order_exit_keeps_the_exception_in_flight():
    _, layout = _shared_layout()
    model, other = FlashAttention(), FlashAttention()
    first, second = using_layout(model, layout), using_layout(other, layout)
    first.__enter__()
    second.__enter__()
    error = KeyError("boom")
    # The exception propagates unchanged (False: not suppressed) instead of an ordering RuntimeError.
    assert first.__exit__(KeyError, error, error.__traceback__) is False
    assert get_stashed_layout(other) is layout and LAYOUT_ATTR not in model.__dict__
    second.__exit__(None, None, None)
    assert get_active_packed_layout() is None


def test_using_layout_restores_after_exception():
    _, outer = _shared_layout()
    _, inner = _shared_layout(lengths=(5, 5))
    model, other = FlashAttention(), FlashAttention()
    with using_layout(model, outer):
        with pytest.raises(RuntimeError, match="boom"):
            with using_layout(other, inner):
                raise RuntimeError("boom")
        assert get_stashed_layout(model) is outer and LAYOUT_ATTR not in other.__dict__
        assert get_active_packed_layout() is outer
    assert get_active_packed_layout() is None


def _attention_batch(left_pad_row=1, prefix=4, lengths=(7, 6, 5), hidden=16):
    """Group rows 0-1 share ``prefix`` tokens (row 1 left-padded); row 2 is a singleton root."""
    width = max(lengths) + 1
    mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for row, length in enumerate(lengths):
        start = 1 if row == left_pad_row else 0
        mask[row, start : start + length] = 1
    x = torch.randn(len(lengths), width, hidden, dtype=torch.float64)
    ids = torch.randint(0, 100, (len(lengths), width))
    cols0 = mask[0].nonzero().flatten()[:prefix]
    cols1 = mask[1].nonzero().flatten()[:prefix]
    x[1, cols1] = x[0, cols0]
    ids[1, cols1] = ids[0, cols0]
    layout = PackedLayout.build(mask, [[0, 1], [2]], [prefix, 0], input_ids=ids)
    unshared = PackedLayout.build(mask, *unshared_groups(len(lengths)))
    return x, mask, layout, unshared


def _per_row(module, x, mask):
    """Each row on its own through ``module``; padding cells stay zero."""
    out = torch.zeros(*x.shape[:2], module.heads * module.head_dim, dtype=x.dtype)
    for row in range(x.shape[0]):
        cols = mask[row].nonzero().flatten()
        cu = torch.tensor([0, cols.numel()], dtype=torch.int32)
        out[row, cols] = module(x[row, cols], cu_seqlens=cu, max_seqlen=cols.numel())
    return out


def _continuation_weights(x, mask, layout):
    """Loss weights on cells owned by exactly one row (shared prefix unweighted)."""
    valid = layout.row_index >= 0
    counts = torch.bincount(layout.row_index[valid], minlength=layout.num_tokens)
    owned = torch.zeros_like(mask, dtype=torch.bool)
    owned[valid] = counts[layout.row_index[valid]] == 1
    return torch.randn(*x.shape[:2], 16, dtype=x.dtype) * owned[..., None]


def _grads(module, x, loss_fn):
    """``loss_fn(module, x, backward=True)`` runs its own backward, inside any layout context it opens."""
    module.zero_grad()
    x = x.clone().requires_grad_(True)
    loss_fn(module, x, backward=True)
    return x.grad, {name: p.grad.clone() for name, p in module.named_parameters()}


def test_prefix_attention_matches_per_row_forward_and_backward():
    set_seed(0)
    x, mask, layout, _ = _attention_batch()
    module = FlashAttention().double()
    weights = _continuation_weights(x, mask, layout)

    def shared_loss(m, h, backward=False):
        with using_layout(m, layout):
            out = layout.unpack(m(layout.pack(h)))
            loss = (out * weights).sum()
            if backward:
                loss.backward()
        return loss, out

    def row_loss(m, h, backward=False):
        out = _per_row(m, h, mask)
        loss = (out * weights).sum()
        if backward:
            loss.backward()
        return loss, out

    (_, out_shared), (_, out_rows) = shared_loss(module, x), row_loss(module, x)
    valid = mask.bool()
    torch_assert_close(out_shared[valid], out_rows[valid], rtol=0, atol=F64_ATOL)

    x_grad, p_grad = _grads(module, x, shared_loss)
    x_grad_ref, p_grad_ref = _grads(module, x, row_loss)
    for name in p_grad:
        torch_assert_close(p_grad[name], p_grad_ref[name], rtol=0, atol=F64_ATOL, msg=name)
    # The root is gathered from row 0, so it holds the sum of both rows' prefix gradients; row 1's prefix gets none.
    root = (layout.row_index[0] >= 0) & (layout.row_index[0] < layout.root_tokens)
    root1 = (layout.row_index[1] >= 0) & (layout.row_index[1] < layout.root_tokens)
    torch_assert_close(x_grad[0, root], x_grad_ref[0, root] + x_grad_ref[1, root1], rtol=0, atol=F64_ATOL)
    torch_assert_equal(x_grad[1, root1], torch.zeros_like(x_grad[1, root1]))
    rest = valid.clone()
    rest[0, root], rest[1, root1] = False, False
    torch_assert_close(x_grad[rest], x_grad_ref[rest], rtol=0, atol=F64_ATOL)


def test_prefix_gather_disabled_does_not_match(monkeypatch):
    set_seed(0)
    x, mask, layout, _ = _attention_batch()
    module = FlashAttention().double()
    reference = _per_row(module, x, mask)

    def no_gather(k, v, cu_seqlens, max_seqlen, layout):
        cu = layout.cu_seqlens.to(torch.int32)
        return k, v, cu, cu, layout.max_len_q, layout.max_len_q

    monkeypatch.setattr(sys.modules[__name__], "prefix_varlen_args", no_gather)
    with using_layout(module, layout):
        broken = layout.unpack(module(layout.pack(x)))
    continuation = layout.row_index >= layout.root_tokens
    assert (broken[continuation] - reference[continuation]).abs().max() > 1e-3


def test_sliding_window_prefix_matches_per_row():
    set_seed(1)
    x, mask, layout, _ = _attention_batch()
    module = FlashAttention(sliding_window=3).double()
    with using_layout(module, layout):
        out = layout.unpack(module(layout.pack(x)))
    torch_assert_close(out[mask.bool()], _per_row(module, x, mask)[mask.bool()], rtol=0, atol=F64_ATOL)


def _checkpoint_grads(module, x, layout, weights, use_reentrant, through_unpack=True, exit_before_backward=False):
    """Input and parameter grads of a weighted loss over ``module``'s output; ``use_reentrant=None`` skips checkpointing."""
    segments = (layout.cu_seqlens, layout.max_len_q)
    packed_weights = layout.pack(weights)
    module.zero_grad()
    h = x.clone().requires_grad_(True)
    with ExitStack() as stack:
        stack.enter_context(using_layout(module, layout))
        packed = layout.pack(h)
        if use_reentrant is None:
            out = module(packed, *segments)
        else:
            out = checkpoint(module, packed, *segments, use_reentrant=use_reentrant)
        loss = (layout.unpack(out) * weights).sum() if through_unpack else (out * packed_weights).sum()
        if exit_before_backward:
            stack.close()
        loss.backward()
    return [h.grad] + [p.grad.clone() for p in module.parameters()]


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpoint_recompute_under_layout_matches_no_checkpoint(use_reentrant):
    set_seed(2)
    x, mask, layout, _ = _attention_batch()
    module = FlashAttention().double()
    weights = _continuation_weights(x, mask, layout)
    expected = _checkpoint_grads(module, x, layout, weights, use_reentrant=None)
    for through_unpack in (True, False):
        got = _checkpoint_grads(module, x, layout, weights, use_reentrant, through_unpack)
        for g, want in zip(got, expected):
            torch_assert_equal(g, want)

    # Backward after the context exits recomputes without the prefix gather. The hook unpack puts on
    # backward refuses that before any recompute runs, whichever checkpoint flavor is in use.
    with pytest.raises(RuntimeError, match="after its using_layout exited"):
        _checkpoint_grads(module, x, layout, weights, use_reentrant, exit_before_backward=True)


def test_checkpoint_after_context_exit_without_unpack():
    """With the loss off ``unpack``, nothing hooks backward: pin what each checkpoint flavor then does."""
    set_seed(2)
    x, mask, layout, _ = _attention_batch()
    module = FlashAttention().double()
    weights = _continuation_weights(x, mask, layout)
    expected = _checkpoint_grads(module, x, layout, weights, use_reentrant=None)
    exited = {"through_unpack": False, "exit_before_backward": True}
    with pytest.raises(CheckpointError):
        _checkpoint_grads(module, x, layout, weights, use_reentrant=False, **exited)
    # Reentrant recompute silently attends without the root: finite grads that do not match.
    got = _checkpoint_grads(module, x, layout, weights, use_reentrant=True, **exited)
    assert all(torch.isfinite(g).all() for g in got)
    assert max((g - want).abs().max().item() for g, want in zip(got, expected)) > 1e-3


def test_unshared_layout_keeps_padded_and_sharded_calls_as_they_are():
    batch, _ = _shared_layout()
    unshared = PackedLayout.build(batch["attention_mask"], *unshared_groups(2), batch["position_ids"])
    # Two pad tokens past the layout (pad_packed_microbatch), and one SP rank's half of the call.
    padded = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 0]])
    shard = padded[:, :5]
    k = torch.randn(10, 2, 4)
    cu = torch.tensor([0, 4, 8, 9, 10], dtype=torch.int32)
    expected = [cu_seqlens_from_position_ids(positions) for positions in (padded, shard)]
    with using_layout(FlashAttention(), unshared):
        for positions, want in zip((padded, shard), expected):
            torch_assert_equal(cu_seqlens_from_position_ids(positions), want)
        got = prefix_varlen_args(k, k, cu, 4, unshared)
    assert got[0] is k and got[2] is cu and got[3] is cu and got[4:] == (4, 4)


def test_unshared_layout_gives_its_segments_for_its_own_positions():
    # Client positions that do not start at 0 read back as one segment of the wrong length.
    mask = torch.ones(2, 3, dtype=torch.long)
    unshared = PackedLayout.build(mask, *unshared_groups(2), torch.tensor([[5, 6, 7], [2, 3, 4]]))
    own = unshared.position_ids.unsqueeze(0)
    other = torch.tensor([[0, 1, 2, 3, 0, 1]])
    expected_other = cu_seqlens_from_position_ids(other)
    assert not torch.equal(cu_seqlens_from_position_ids(own), unshared.cu_seqlens.int())
    with using_layout(FlashAttention(), unshared):
        torch_assert_equal(cu_seqlens_from_position_ids(own), unshared.cu_seqlens.int())
        # Another batch of the same width is not this layout's, so its positions are read.
        torch_assert_equal(cu_seqlens_from_position_ids(other), expected_other)
        # With a second layout active neither can be told apart, so positions are read.
        with using_layout(FlashAttention(), PackedLayout.build(mask, *unshared_groups(2))):
            assert not torch.equal(cu_seqlens_from_position_ids(own), unshared.cu_seqlens.int())


def test_position_id_boundaries_follow_the_callers_stash():
    _, shared = _shared_layout()
    mask = torch.ones(2, 3, dtype=torch.long)
    own = PackedLayout.build(mask, *unshared_groups(2), torch.tensor([[5, 6, 7], [2, 3, 4]]))
    positions = own.position_ids.unsqueeze(0)
    read = cu_seqlens_from_position_ids(positions)
    torch_assert_equal(cu_seqlens_from_position_ids(positions, None), read)
    with using_layout(FlashAttention(), shared):
        with using_layout(FlashAttention(), own):
            with pytest.raises(ValueError, match="nested using_layout"):
                cu_seqlens_from_position_ids(positions)
            torch_assert_equal(cu_seqlens_from_position_ids(positions, own), own.cu_seqlens.int())
        # No stash while another model shares: the positions may be that call's.
        with pytest.raises(ValueError, match="no PackedLayout stashed"):
            cu_seqlens_from_position_ids(positions, None)
        torch_assert_equal(
            cu_seqlens_from_position_ids(shared.position_ids.unsqueeze(0), shared), shared.cu_seqlens.int()
        )


def test_dense_causal_attention_keeps_segments_apart():
    set_seed(0)
    unshared = PackedLayout.build(torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]), *unshared_groups(2))
    q, k, v = (torch.randn(1, 2, unshared.num_tokens, 4, dtype=torch.float64) for _ in range(3))
    rows = torch.cat(
        [
            torch.nn.functional.scaled_dot_product_attention(q[:, :, s:e], k[:, :, s:e], v[:, :, s:e], is_causal=True)
            for s, e in unshared.segment_bounds
        ],
        dim=2,
    )
    got = dense_causal_attention("SDPAAttention", q, k, v, unshared)
    torch_assert_close(got, rows, atol=F64_ATOL, rtol=0)
    assert not torch.allclose(got, torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True))
    # A call the layout does not describe (padded past it, or more than one row) runs one causal rectangle.
    for call in (torch.randn(1, 2, unshared.num_tokens + 1, 4), torch.randn(2, 2, unshared.num_tokens, 4)):
        rectangle = torch.nn.functional.scaled_dot_product_attention(call, call, call, is_causal=True)
        torch_assert_equal(dense_causal_attention("SDPAAttention", call, call, call, unshared), rectangle)
    _, shared = _shared_layout()
    with pytest.raises(ValueError, match="no varlen path"):
        dense_causal_attention("SDPAAttention", q, k, v, shared)


def test_share_off_layout_matches_pack_microbatch_attention():
    set_seed(3)
    x, mask, _, unshared = _attention_batch(left_pad_row=None)
    module = FlashAttention().double()
    positions = (mask.cumsum(1) - 1).clamp(min=0) * mask
    packed, metadata = pack_microbatch({"x": x, "attention_mask": mask, "position_ids": positions})
    with using_layout(module, unshared):
        cu = cu_seqlens_from_position_ids(unshared.pack(positions).unsqueeze(0))
        out = module(unshared.pack(x), cu_seqlens=cu, max_seqlen=int(cu.diff().max()))
    baseline = module(packed["x"][0], cu_seqlens=metadata.cu_seqlens, max_seqlen=int(metadata.cu_seqlens.diff().max()))
    torch_assert_equal(out, baseline)


def _ulysses_registry_entry(ulysses, full_qkv):
    """Shaped like DeepSpeed's ``register_with_transformers`` closure: the core runs on the gathered sequence."""

    def uattn_wrapper(module, query, key, value, attention_mask, *args, **kwargs):
        assert query.shape[2] * 2 == full_qkv[0].shape[2], "the registry entry sees one rank's window"
        return ulysses.attn(module, *full_qkv, None, *args, **kwargs)

    return uattn_wrapper


class _HFAttentionConfig:
    _attn_implementation = "flash_attention_2"


class Qwen3_5Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = _HFAttentionConfig()
        self.sliding_window = None


@pytest.mark.parametrize("subclass", [False, True], ids=["ulysses", "heterogeneous"])
def test_ulysses_prefix_gather_runs_after_the_all_to_all(monkeypatch, subclass):
    ulysses_sp = pytest.importorskip("deepspeed.runtime.sequence_parallel.ulysses_sp")

    _, layout = _shared_layout(lengths=(4, 5), shared=3)
    tokens = layout.num_tokens
    assert tokens == 6
    calls = []

    def core(module, query, key, value, attention_mask, *args, **kwargs):
        calls.append({"q": query.shape[2], "k": key.shape[2], **kwargs})
        return query.transpose(1, 2), None

    cls = ulysses_sp.UlyssesSPAttentionHF
    if subclass:
        cls = type("HeterogeneousUlyssesSPAttentionHF", (cls,), {})
    ulysses = cls.__new__(cls)
    nn.Module.__init__(ulysses)
    ulysses.attn = core
    full = tuple(torch.randn(1, 2, tokens, 4) for _ in range(3))
    entry = _ulysses_registry_entry(ulysses, full)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, "flash_attention_2", entry)
    module = Qwen3_5Attention()
    local = tuple(tensor[:, :, : tokens // 2] for tensor in full)

    if subclass:
        with pytest.raises(ValueError, match="not the subclass HeterogeneousUlyssesSPAttentionHF"):
            with using_layout(module, layout):
                pass
        assert ulysses.attn is core and ALL_ATTENTION_FUNCTIONS["flash_attention_2"] is entry
        return

    with using_layout(module, layout):
        ALL_ATTENTION_FUNCTIONS["flash_attention_2"](module, *local, None, cu_seq_lens_q=torch.tensor([0, 3]))
        assert ulysses.attn is not core
    assert ulysses.attn is core and ALL_ATTENTION_FUNCTIONS["flash_attention_2"] is entry
    assert len(calls) == 1
    assert calls[0]["q"] == tokens and calls[0]["k"] == layout.kv_index.numel()
    torch_assert_equal(calls[0]["cu_seq_lens_q"], layout.cu_seqlens.to(torch.int32))
    torch_assert_equal(calls[0]["cu_seq_lens_k"], layout.cu_seqlens_k.to(torch.int32))


def test_a_registry_entry_closing_over_ulysses_that_is_not_the_verified_wrapper_is_refused():
    ulysses_sp = pytest.importorskip("deepspeed.runtime.sequence_parallel.ulysses_sp")

    ulysses = ulysses_sp.UlyssesSPAttentionHF.__new__(ulysses_sp.UlyssesSPAttentionHF)

    def look_alike(module, query, key, value, attention_mask, *args, **kwargs):
        return ulysses

    with pytest.raises(ValueError, match="not the uattn_wrapper"):
        layout_module._ulysses_attention(look_alike)


@pytest.mark.parametrize("body_raises", [False, True], ids=["clean-exit", "body-raises"])
def test_ulysses_attn_replaced_inside_the_context_raises_without_hiding_the_body_error(monkeypatch, body_raises):
    ulysses_sp = pytest.importorskip("deepspeed.runtime.sequence_parallel.ulysses_sp")

    _, layout = _shared_layout(lengths=(4, 5), shared=3)
    ulysses = ulysses_sp.UlyssesSPAttentionHF.__new__(ulysses_sp.UlyssesSPAttentionHF)
    nn.Module.__init__(ulysses)

    def core(*args, **kwargs):
        return None, None

    ulysses.attn = core
    full = tuple(torch.randn(1, 2, layout.num_tokens, 4) for _ in range(3))
    monkeypatch.setitem(
        ALL_ATTENTION_FUNCTIONS._global_mapping, "flash_attention_2", _ulysses_registry_entry(ulysses, full)
    )
    expected = (KeyError, "body error") if body_raises else (RuntimeError, "DeepSpeed Ulysses attention was replaced")
    with pytest.raises(expected[0], match=expected[1]):
        with using_layout(Qwen3_5Attention(), layout):
            ulysses.attn = lambda *args, **kwargs: (None, None)
            if body_raises:
                raise KeyError("body error")
    assert ulysses.attn is core


def test_ulysses_entry_still_refuses_an_unstashed_module_in_a_sharing_context(monkeypatch):
    ulysses_sp = pytest.importorskip("deepspeed.runtime.sequence_parallel.ulysses_sp")

    _, layout = _shared_layout(lengths=(4, 5), shared=3)
    ulysses = ulysses_sp.UlyssesSPAttentionHF.__new__(ulysses_sp.UlyssesSPAttentionHF)
    nn.Module.__init__(ulysses)
    ulysses.attn = lambda *args, **kwargs: (None, None)
    full = tuple(torch.randn(1, 2, layout.num_tokens, 4) for _ in range(3))
    monkeypatch.setitem(
        ALL_ATTENTION_FUNCTIONS._global_mapping, "flash_attention_2", _ulysses_registry_entry(ulysses, full)
    )
    local = tuple(tensor[:, :, :3] for tensor in full)
    with using_layout(Qwen3_5Attention(), layout):
        with pytest.raises(ValueError, match="no PackedLayout stashed"):
            ALL_ATTENTION_FUNCTIONS["flash_attention_2"](Qwen3_5Attention(), *local, None)
